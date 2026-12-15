"""What the failures change: the historical backtest on today's survivors
against the same months with the companies that have left since.

Reads two builds of scripts/historical_backtest.py made with the same model
(--survivors without --departures, --everyone with) and reports, on the explore
sample only (no return or failure dated in the holdout is read):

  measures   rank IC and top-less-bottom spread per gate and for the composite
             in each universe, and the monthly difference with its own interval
  failures   how many companies of each score fifth went bankrupt within one
             and three years, and the same for each gate's own score
  losses     the composite's spread if every bankrupt stock lost 30%, 55% or
             all of its last price, in place of what the files show
  coverage   the share of exchange departures that have prices, by year

A report, not a tuning tool: nothing here feeds live scoring.

Usage:
  python scripts/compare_universes.py --survivors output/hist_backtest \\
      --everyone output/hist_backtest_all --departures output/delisted
"""
import argparse
import csv
import json
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import historical_backtest as hb  # noqa: E402
from scripts.delisted_identity import NOT_COMPANIES  # noqa: E402

LOSSES = (None, -0.30, -0.55, -1.0)     # None: the price after delisting, where known
FAILURE_YEARS = (1, 3)
COVERED = 0.80


def _after(d, days):
    return (date.fromisoformat(d) + timedelta(days=days)).isoformat()


def load_frames(folder, until=hb.HOLDOUT_START):
    rows = os.path.join(folder, 'rows')
    return {f[:10]: pd.read_parquet(os.path.join(rows, f)) for f in sorted(os.listdir(rows))
            if f.endswith('.parquet') and f[:10] < until}


def all_returns(frames, horizon, prices_dir, departed=None, folder=None):
    out = {}
    for d, df in frames.items():
        if _after(d, horizon) < hb.HOLDOUT_START:
            r = hb.forward_returns(prices_dir, list(df['ticker']), d, horizon, departed, folder)
            if r is not None:
                out[d, horizon] = r
    return out


def compare_measures(a, b, horizon):
    """Per label and stat: each universe's summary and that of b - a."""
    out = {}
    for label in b:
        for stat in ('ic', 'ic_net', 'spread'):
            x, y = a.get(label, {}).get(stat, {}), b[label].get(stat, {})
            both = sorted(set(x) & set(y))
            if both:
                out.setdefault(label, {})[stat] = {
                    'survivors': hb.summarize({d: x[d] for d in both}, horizon),
                    'everyone': hb.summarize({d: y[d] for d in both}, horizon),
                    'change': hb.summarize({d: y[d] - x[d] for d in both}, horizon)}
    return out


def failures_by_fifth(frames, departed, column='score', years=1, since=hb.FULL_SCORE_START):
    """Bankruptcies within *years* of each month by fifth of *column*, pooled
    over months: ``{'rate': [5], 'companies': n, 'bottom_share': x}``, or None.

    A gate is ranked among the rows it has a value for. Ties (many gates score
    0) are split evenly, so a tied block cannot fill one fifth by file order."""
    hits, size, names = np.zeros(5), np.zeros(5), set()
    for d, df in frames.items():
        end = _after(d, round(365.25 * years))
        if d < since or end >= hb.HOLDOUT_START:
            continue
        if column.startswith('s:'):
            df = df[df['v:' + column[2:]].notna()]
        df = df[df[column].notna()]
        if len(df) < hb.MIN_ROWS:
            continue
        failed = np.array([departed.get(t, {}).get('reason') == 'bankrupt'
                           and departed[t]['exit_date'] <= end for t in df['ticker']])
        v = df[column].to_numpy()
        order = np.sort(v)
        lo = np.searchsorted(order, v, 'left') / len(v) * 5
        hi = np.searchsorted(order, v, 'right') / len(v) * 5
        for q in range(5):
            share = np.clip(np.minimum(hi, q + 1) - np.maximum(lo, q), 0, None) / (hi - lo)
            hits[q] += share[failed].sum()
            size[q] += share.sum()
        names |= set(df['ticker'][failed])
    if not names:
        return None
    return {'rate': (hits / size).tolist(), 'companies': len(names),
            'bottom_share': float(hits[0] / hits.sum())}


def with_loss(departed, loss):
    if loss is None:
        return departed
    return {k: {**r, 'delist_return': loss} if r['reason'] == 'bankrupt' else r
            for k, r in departed.items()}


def coverage(folder, departed):
    """``{year: {exits, priced, bankrupt, bankrupt_priced}}`` over exchange
    departures of operating companies. Counts every company, however small, so
    it understates coverage of those above the market-cap floor."""
    out = {}
    with open(os.path.join(folder, 'identity.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if (r['exit_date'] < '2011-06-30' or r['sic'] in NOT_COMPANIES
                    or r['match'] == 'shared' or not r['evidence'].startswith('25')):
                continue
            c = out.setdefault(r['exit_date'][:4], dict.fromkeys(
                ('exits', 'priced', 'bankrupt', 'bankrupt_priced'), 0))
            has = f"CIK{r['cik']}-{r['exit_date'].replace('-', '')}" in departed
            c['exits'] += 1
            c['priced'] += has
            if r['reason'] == 'bankrupt':
                c['bankrupt'] += 1
                c['bankrupt_priced'] += has
    return dict(sorted(out.items()))


def _ci(s, pct=False):
    if not s:
        return f"{'-':>24s}"
    k, f = (100, '+.1f') if pct else (1, '+.3f')
    rng = f"[{s['ci_low'] * k:{f}},{s['ci_high'] * k:{f}}]" if s['ci_low'] is not None else '[n/a]'
    return f"{s['mean'] * k:{f}} {rng:>16s}"


def print_report(rep):
    print(f"{rep['first']} .. {rep['last']}, {rep['months']} month-ends, explore sample; mean rows "
          f"{rep['rows'][0]:.0f} survivors, {rep['rows'][1]:.0f} everyone")
    for h, res in rep['horizons'].items():
        print(f"\n{h}-day returns, rank IC [90% CI]\n  {'':28s} {'survivors':>24s} {'everyone':>24s} "
              f"{'change':>24s}   spread, points")
        for label, s in res.items():
            if 'ic' in s:
                c, p = s['ic'], s.get('spread')
                sp = (f"{p['survivors']['mean'] * 100:+.1f} -> {p['everyone']['mean'] * 100:+.1f}"
                      if p and p['survivors'] else '-')
                print(f"  {label:28s} {_ci(c['survivors'])} {_ci(c['everyone'])} {_ci(c['change'])}   {sp}")
    for y, res in rep['failures'].items():
        print(f"\nBankrupt within {y} year(s), % of companies by fifth (1 = lowest score)\n  {'':28s} "
              + ' '.join(f'{q:>6d}' for q in range(1, 6)) + '   in lowest fifth  companies')
        for label, f in res.items():
            print(f"  {label:28s} " + ' '.join(f'{100 * r:6.2f}' for r in f['rate'])
                  + f"   {f['bottom_share']:15.0%}  {f['companies']:9d}")
    print('\nComposite, 365 days, by the loss given to every bankrupt stock')
    for k, s in rep['losses'].items():
        print(f"  {k:12s} IC {_ci(s['ic'])}   spread {_ci(s['spread'], True)}")
    print('\nDepartures with prices, by exit year')
    for y, c in rep['coverage'].items():
        share = c['priced'] / c['exits']
        print(f"  {y}  {c['priced']:4d} of {c['exits']:4d} {share:4.0%}   bankrupt {c['bankrupt_priced']:3d} of "
              f"{c['bankrupt']:3d}{'' if share >= COVERED else '   provisional'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--survivors', default='output/hist_backtest')
    ap.add_argument('--everyone', default='output/hist_backtest_all')
    ap.add_argument('--departures', default='output/delisted')
    ap.add_argument('--prices-dir', default='output/prices')
    a = ap.parse_args(argv)
    metas = []
    for folder in (a.survivors, a.everyone):
        with open(os.path.join(folder, 'meta.json'), encoding='utf-8') as f:
            metas.append(json.load(f))
    for k in ('params_hash', 'share_scale'):
        if metas[0].get(k) != metas[1].get(k):
            raise SystemExit(f'the two builds differ in {k}; the comparison would mix two changes')
    departed = hb.load_departures(a.departures)
    one, two = load_frames(a.survivors), load_frames(a.everyone)
    dates = sorted(set(one) & set(two))
    if not dates:
        raise SystemExit('no month is in both builds')
    one, two = ({d: f[d] for d in dates} for f in (one, two))
    data = {'departures.csv', 'departed prices'}        # only the second build reads them
    codes = [{tuple(sorted((k, v) for k, v in m['code'][m['built'][d]].items() if k not in data))
              if d in m.get('built', {}) else None for d in dates} for m in metas]
    if codes[0] != codes[1]:
        print('WARNING: the two builds were made by different code; their difference mixes that in.')
    hb.warn_if_stale(a.survivors, dates, None)
    hb.warn_if_stale(a.everyone, dates, a.departures)
    rep = {'first': dates[0], 'last': dates[-1], 'months': len(dates),
           'params_hash': metas[0].get('params_hash'),
           'rows': [float(np.mean([len(x) for x in f.values()])) for f in (one, two)],
           'horizons': {}, 'failures': {}, 'losses': {}, 'coverage': coverage(a.departures, departed)}
    for h in hb.HORIZONS:
        stats = [hb.monthly_stats(f, r, h) for f, r in (
            (one, all_returns(one, h, a.prices_dir)),
            (two, all_returns(two, h, a.prices_dir, departed, a.departures)))]
        rep['horizons'][h] = compare_measures(*stats, h)
    for y in FAILURE_YEARS:
        cols = [('Score', 'score')] + [(g.name, 's:' + g.name) for g in hb.REBUILT]
        got = {n: failures_by_fifth(two, departed, c, y) for n, c in cols}
        rep['failures'][y] = {n: v for n, v in got.items() if v}
    for loss in LOSSES:
        ret = all_returns(two, 365, a.prices_dir, with_loss(departed, loss), a.departures)
        s = hb.measure(two, ret, 365, [hb.REBUILT[0].name]).get('Score', {})
        rep['losses']['as filed' if loss is None else f'{loss:.0%}'] = {
            k: s.get(k) for k in ('ic', 'spread')}
    print_report(rep)
    out = os.path.join(a.everyone, 'comparison.json')
    hb._write_json(out, rep)
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
