"""Enrich a results snapshot with news sentiment read by Claude.

Adds, per stock:
  sent_score      float  -1..1, recency- and materiality-weighted news events
  sent_change_7d  float  sent_score less the score of about a week earlier
  sent_events     int    distinct events behind the score
  sent_deep       dict   web research on ~25 stocks a night: score, events with
                         sources, overview, conflicts (score None: nothing held up)
  sent_deep_prior dict   the same from the last 7 days, for stocks not researched
                         tonight. For the report only: never measure it.
  sent_labels     list   how each headline was labelled and whether it counted.
                         For the report only.

sent_deep is never blended into sent_score. Its stocks are chosen because their
news is unusual, so mixing the two would bias any test of the signal.

A stock with no scoreable event keeps sent_score empty (never 0) and
sent_events 0; one whose headlines were never read has none of the fields.
These are signals under measurement: nothing in scripts/scoring.py reads them.

Also writes sentiment_<date>.json beside the snapshot: the strongest readings,
the largest weekly changes and the portfolios' stocks, each with the story
behind it. scripts/email_summary.py shows it in the nightly email.

Off unless SENTIMENT_ENABLED is 1 in the environment (or --force is given).
A failure here never damages the snapshot: it is rewritten only at the end.

Usage:
    python scripts/enrich_sentiment.py output/results_YYYY-MM-DD.json [out]
        [--limit N] [--tickers AAPL,MSFT] [--force] [--deep N | --deep-tickers A,B]
"""
import argparse
import asyncio
import json
import logging
import os
import sys
import time

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from data.provenance import (append_events, attach_enrichment, enrichment_block,
                             make_event, strip_enrichment)
from data.sentiment_engine.cache import DEFAULT_PATH, SentimentStore, headline_key
from data.sentiment_engine.client import AgentClient
from data.sentiment_engine.filings import FilingsClient
from data.sentiment_engine.headline_reader import PROMPT_VERSION, read_headlines
from data.sentiment_engine.orchestrator import research
from data.sentiment_engine.scout import pick_stocks
from data.snapshot_store import (read_snapshot, snapshot_date_from_path,
                                 split_snapshot, sync_snapshot_file, write_snapshot_file)
from models.portfolio_groups import load_portfolios, membership_index
from models.sentiment_score import WINDOW_DAYS, is_scored, score_labels
from scripts.config import (SENTIMENT_CONCURRENCY, SENTIMENT_DEEP_CONCURRENCY,
                            SENTIMENT_DEEP_STOCKS, SENTIMENT_ENABLED,
                            SENTIMENT_HEADLINE_MODEL, SENTIMENT_JUDGE_MODEL,
                            SENTIMENT_NIGHTLY_CAP_USD, SENTIMENT_READER_MODEL,
                            SENTIMENT_TIME_LIMIT_SEC)

logger = logging.getLogger(__name__)

NEW_FIELDS = ('sent_score', 'sent_change_7d', 'sent_events', 'sent_deep',
              'sent_deep_prior', 'sent_labels')
# How long research stays on a stock's report page.
PRIOR_DAYS = 7
NAME = 'sentiment'

REPORT_TOP = 10
# A list of extremes needs more than one story behind each name.
REPORT_MIN_EVENTS = 2


def row_labels(row, labels):
    """The labels as the report needs them. A headline still on the row is
    named by its key alone; a counted one that has left it carries its text."""
    on_row = {headline_key(h) for h in row.get('news_headlines') or []}
    out = []
    for x in labels:
        counted = is_scored(x)
        if x['key'] not in on_row and not counted:
            continue
        out.append({'key': x['key'], 'kind': x['kind'] if x['about'] == 'company' else x['about'],
                    'direction': x['direction'], 'counted': counted,
                    **({} if x['key'] in on_row else {k: x[k] for k in ('date', 'title', 'link')})})
    return out


def score_rows(rows, store, run_date):
    """Write the sent_* fields from stored labels.

    Returns ``({ticker: score}, {ticker: lead event})``.
    """
    week_date, week = store.week_ago_scores(run_date, PROMPT_VERSION)
    scores, leads = {}, {}
    for r in rows:
        for k in NEW_FIELDS:
            r.pop(k, None)
        strip_enrichment(r, NAME)
        labels = store.labels_as_of(r['ticker'], PROMPT_VERSION, run_date, WINDOW_DAYS)
        if not labels:
            continue
        res = score_labels(labels, run_date)
        r['sent_score'] = res['score']
        r['sent_events'] = res['events']
        r['sent_labels'] = row_labels(r, labels)
        prior = week.get(r['ticker'])
        r['sent_change_7d'] = (round(res['score'] - prior, 4)
                               if res['score'] is not None and prior is not None else None)
        attach_enrichment(r, NAME, enrichment_block(
            applied=True, prompt_version=PROMPT_VERSION, headlines_read=len(labels),
            change_from=week_date if prior is not None else None))
        if res['score'] is not None:
            scores[r['ticker']] = res['score']
            leads[r['ticker']] = res['lead']
    return scores, leads


def _entry(row, lead):
    out = {'ticker': row['ticker'], 'company': row.get('company_name') or '',
           'score': row['sent_score'], 'change_7d': row['sent_change_7d'],
           'events': row['sent_events'], 'composite': row.get('_composite_score')}
    if lead:
        out['story'] = {k: lead.get(k) for k in ('title', 'link', 'date', 'kind')}
    return out


def build_report(rows, leads, portfolios=()):
    """The readings worth showing: extremes, weekly changes, portfolio stocks."""
    read = {r['ticker']: r for r in rows if r.get('sent_score') is not None}
    firm = [r for r in read.values() if r['sent_events'] >= REPORT_MIN_EVENTS]

    def top(items, key):
        picked = sorted(items, key=lambda r: (key(r), r['ticker']))[:REPORT_TOP]
        return [_entry(r, leads.get(r['ticker'])) for r in picked]

    changed = [r for r in firm if r['sent_change_7d']]
    members = membership_index(portfolios, rows)
    held = {t: r for t, r in read.items() if t in members}
    return {
        'positive': top([r for r in firm if r['sent_score'] > 0], lambda r: -r['sent_score']),
        'negative': top([r for r in firm if r['sent_score'] < 0], lambda r: r['sent_score']),
        'changes': top(changed, lambda r: -abs(r['sent_change_7d'])),
        'portfolio': top(held.values(), lambda r: -abs(r['sent_score'])),
        'portfolio_read': len(held),
        'deep': [{**_entry(r, None), **{k: r['sent_deep'].get(k) for k in (
                      'why', 'overview', 'conflicts', 'sources', 'events')},
                  'deep_score': r['sent_deep']['score']}
                 for r in sorted((r for r in rows if (r.get('sent_deep') or {}).get('events')),
                                 key=lambda r: (-abs(r['sent_deep']['score'] or 0), r['ticker']))],
    }


def _portfolios():
    try:
        return load_portfolios()['portfolios']
    except (OSError, ValueError, KeyError) as e:
        logger.warning('sentiment: portfolios not read (%s)', e)
        return []


async def _research(rows, scores, store, client, run_date, deep, deep_tickers, portfolio,
                    filings_client, time_limit_s):
    """``(picks, {ticker: result})``, with each result put on its row."""
    by_tk = {r['ticker']: r for r in rows}
    labels = {t: store.labels_as_of(t, PROMPT_VERSION, run_date, WINDOW_DAYS) for t in scores}
    picks = ([(t, 'asked for') for t in deep_tickers if t in by_tk] if deep_tickers else
             pick_stocks(rows, labels, run_date, deep, portfolio=portfolio,
                         last_researched=store.last_researched(run_date)))
    found = await research(
        client, picks, by_tk, labels, store, run_date, filings_client or FilingsClient(),
        reader_model=SENTIMENT_READER_MODEL, judge_model=SENTIMENT_JUDGE_MODEL,
        concurrency=SENTIMENT_DEEP_CONCURRENCY, time_limit_s=time_limit_s)
    for t, result in found.items():
        by_tk[t]['sent_deep'] = result
    return picks, found


async def enrich(rows, store, client, run_date, *, targets=None, deep=0, deep_tickers=None,
                 portfolio=(), filings_client=None):
    """Label new headlines for *targets* (default: all), score all rows, then
    research *deep* stocks on the web (or exactly *deep_tickers*).

    Returns ``(stats, lead event by ticker)``.
    """
    started = time.monotonic()
    try:
        stats = await read_headlines(
            rows if targets is None else targets, store, client, run_date,
            model=SENTIMENT_HEADLINE_MODEL, concurrency=SENTIMENT_CONCURRENCY,
            time_limit_s=SENTIMENT_TIME_LIMIT_SEC)
        # Scores are saved before the slower research, so its trouble can
        # never cost them.
        scores, leads = score_rows(rows, store, run_date)
        store.save_scores(run_date, PROMPT_VERSION, scores)
        picks, found = [], {}
        if deep or deep_tickers:
            try:
                picks, found = await _research(
                    rows, scores, store, client, run_date, deep, deep_tickers, portfolio, filings_client,
                    max(0.0, SENTIMENT_TIME_LIMIT_SEC - (time.monotonic() - started)))
            except Exception:
                # The headline readings must reach the snapshot regardless.
                logger.exception('sentiment: web research failed')
                client.stop('web research failed')
        by_tk = {r['ticker']: r for r in rows}
        for t, result in store.recent_research(run_date, PRIOR_DAYS).items():
            if t in by_tk and 'sent_deep' not in by_tk[t] and result.get('events'):
                by_tk[t]['sent_deep_prior'] = result
    finally:
        await client.aclose()
    # spent_usd and headlines_night cover the run date, reruns included.
    stats.update(stocks_scored=len(scores), headlines_night=store.read_on(run_date, PROMPT_VERSION),
                 deep_done=len(found), deep_missed=sum(t not in found for t, _ in picks),
                 calls=client.calls, failures=client.failures,
                 spent_usd=round(client.spent, 4), stopped=client.stop_reason)
    return stats, leads


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('snapshot')
    ap.add_argument('out', nargs='?')
    ap.add_argument('--limit', type=int, help='read only the first N stocks')
    ap.add_argument('--tickers', help='read only these, comma separated')
    ap.add_argument('--force', action='store_true', help='run even when switched off')
    ap.add_argument('--deep', type=int, default=SENTIMENT_DEEP_STOCKS, help='stocks to research on the web')
    ap.add_argument('--deep-tickers', help='research exactly these, comma separated')
    ap.add_argument('--store', default=DEFAULT_PATH, help='label store (SQLite)')
    ap.add_argument('--cap', type=float, default=SENTIMENT_NIGHTLY_CAP_USD,
                    help='dollar cap for this run date')
    args = ap.parse_args(argv)

    if not (SENTIMENT_ENABLED or args.force):
        print('[enrich_sentiment] SENTIMENT_ENABLED is off; skipping')
        return 0
    data = read_snapshot(args.snapshot)
    _, rows = split_snapshot(data)
    rows = [r for r in rows or [] if isinstance(r, dict) and r.get('ticker')]
    if not rows:
        print('[enrich_sentiment] no rows in the snapshot')
        return 1
    run_date = str((data.get('date') if isinstance(data, dict) else None)
                   or snapshot_date_from_path(args.snapshot))[:10]

    targets = None
    if args.tickers:
        want = {t.strip().upper() for t in args.tickers.split(',') if t.strip()}
        targets = [r for r in rows if r['ticker'] in want]
    elif args.limit:
        targets = rows[:args.limit]

    portfolios = _portfolios()
    store = SentimentStore(args.store)
    try:
        client = AgentClient(args.cap, spent_before=store.spent(run_date),
                             on_cost=lambda usd: store.add_spend(run_date, usd))
        if not client.available:
            print('[enrich_sentiment] no MACRO_ANTHROPIC_API_KEY (or ANTHROPIC_API_KEY); skipping')
            return 1
        stats, leads = asyncio.run(enrich(rows, store, client, run_date, targets=targets, deep=args.deep,
            deep_tickers=[t.strip().upper() for t in (args.deep_tickers or '').split(',') if t.strip()],
            portfolio=membership_index(portfolios, rows),
            filings_client=FilingsClient(os.environ.get('SEC_EMAIL'))))
    finally:
        store.close()

    print('[enrich_sentiment] ' + ', '.join(f'{k}={v}' for k, v in stats.items()))
    out_path = args.out or args.snapshot
    write_snapshot_file(out_path, data)
    sync_snapshot_file(out_path, data=data)
    report = {'run_date': run_date, 'prompt_version': PROMPT_VERSION, 'stocks': len(rows),
              'stats': stats, **build_report(rows, leads, portfolios)}
    report_path = os.path.join(os.path.dirname(out_path) or '.', f'sentiment_{run_date}.json')
    with open(report_path, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    events = []
    if stats['stopped'] or stats['stocks_not_read'] or stats['deep_missed']:
        events.append(make_event('enrichment_skipped', None, NAME, {
            'reason': stats['stopped'] or 'calls_failed',
            'stocks_not_read': stats['stocks_not_read'], 'deep_missed': stats['deep_missed']}))
    append_events(os.path.dirname(out_path) or '.', run_date, 'enrich_sentiment', events)
    # Nothing read although there was something to read: let the run log say so.
    return 1 if stats['stocks_with_new'] and not stats['stocks_read'] else 0


if __name__ == '__main__':
    sys.exit(main())
