"""Runs agents 3 to 6 over the Scout's stocks, several stocks at a time."""
import asyncio
import logging
import time

from data.sentiment_engine.client import RunStopped
from data.sentiment_engine.evidence import domain
from data.sentiment_engine.judge import judge
from data.sentiment_engine.readers import read_articles, read_filings, search_gap
from models.sentiment_score import score_labels

logger = logging.getLogger(__name__)

# Fewer independent sites than this sends the Gap Searcher out.
MIN_SOURCES = 2
# Longest one stock may take; the run's own limit can cut it shorter.
STOCK_TIMEOUT_S = 240


async def research_stock(client, row, labels, run_date, filings_client, *, reader_model, judge_model):
    """One stock's ``sent_deep`` block, or None when it could not be judged.

    ``score`` is None when no event held up: researched, nothing found.
    """
    filings = await asyncio.to_thread(filings_client.recent, row['ticker'], run_date)
    both = await asyncio.gather(
        read_articles(client, row, labels, run_date, model=reader_model),
        read_filings(client, row, filings, run_date, model=reader_model),
        return_exceptions=True)          # neither is left running if the other stops
    for r in both:
        if isinstance(r, BaseException):
            raise r
    (articles, bad_a), (filed, bad_f) = both
    found, rejected, searched = articles + filed, bad_a + bad_f, False
    if len({domain(e['url']) for e in found}) < MIN_SOURCES:
        extra, bad_s = await search_gap(client, row, run_date, model=reader_model)
        known = {e['url'] for e in found}
        found += [e for e in extra if e['url'] not in known]
        rejected, searched = rejected + bad_s, True
    base = {'as_of': run_date, 'candidates': len(found), 'quotes_rejected': rejected,
            'searched': searched}
    if not found:
        return {'score': None, 'events': [], 'overview': '', 'conflicts': [], 'sources': 0, **base}
    verdict = await judge(client, row, found, run_date, model=judge_model)
    if verdict is None:
        return None
    return {'score': score_labels(verdict['events'], run_date, merge=False)['score'], **verdict,
            'sources': len({domain(u) for e in verdict['events'] for u in e['sources']}), **base}


async def research(client, picks, rows_by_ticker, labels_by_ticker, store, run_date,
                   filings_client, *, reader_model, judge_model, concurrency=6, time_limit_s=None):
    """Research *picks* (``[(ticker, reason)]``) into *store*.

    Returns ``{ticker: sent_deep}``. Results already bought for this run date
    are reused, so a resumed night does not pay again.
    """
    done = {t: r for t, r in store.research_on(run_date).items() if t in rows_by_ticker}
    queue = iter([p for p in picks if p[0] not in done])
    deadline = time.monotonic() + time_limit_s if time_limit_s is not None else None

    async def worker():
        for ticker, reason in queue:
            left = deadline - time.monotonic() if deadline is not None else STOCK_TIMEOUT_S
            if left <= 0:
                client.stop('time limit reached')
                return
            try:
                result = await asyncio.wait_for(research_stock(
                    client, rows_by_ticker[ticker], labels_by_ticker.get(ticker, []), run_date,
                    filings_client, reader_model=reader_model, judge_model=judge_model),
                    timeout=min(left, STOCK_TIMEOUT_S))
            except RunStopped:
                return
            except TimeoutError:
                logger.warning('sentiment: %s research took too long', ticker)
                continue
            except Exception:
                # One stock's trouble costs that stock only.
                logger.exception('sentiment: %s research failed', ticker)
                continue
            if result is None:
                logger.warning('sentiment: %s not researched (no judgement)', ticker)
                continue
            result['why'] = reason
            store.save_research(run_date, ticker, result)
            done[ticker] = result

    await asyncio.gather(*(worker() for _ in range(max(1, concurrency))))
    return done
