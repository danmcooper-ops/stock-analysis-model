"""Does growth model v2 hold up once the companies that left are counted?

growth_hindcast.py --survivorship compares companies listed today with later
departures whose five-year window is complete. Two things were missing: a
like-for-like universe, and the windows a failure cut short. Here a company
counts in fiscal year t only if the historical backtest had a row for it (10-K
filer, over the market-cap floor, still listed) during year t + 1, whether it
is listed today or not, and each window that ends early is labelled:

  complete   all five outcome years on file
  failed     went bankrupt inside the window: the years filed, then zero cash
  bought     acquired inside the window: no outcome, counted but not scored
  other      ended early for another or no known reason: not scored

Scored against the LIVE parameters (models/growth_v2_params.json): the bias
and width of the five-year cash projection, and the base rates a refit on
everyone would give. A report: nothing is written to the model.

Usage (offline; reads what delisted_identity.py facts cached):
  python scripts/growth_departures.py histories --dir output/delisted
  python scripts/growth_departures.py report --dir output/delisted \\
      --rows output/hist_backtest_all --snapshot output/results_2026-12-11.json
"""
import argparse
import gzip
import json
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm, spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import growth_v2  # noqa: E402
from scripts import growth_hindcast as gh  # noqa: E402
from scripts import historical_backtest as hb  # noqa: E402
from scripts.compare_universes import load_frames  # noqa: E402

N_BOOT = 1000


def _history(job):
    key, rec, folder = job
    from data.sec_xbrl_client import SECXBRLClient
    path = os.path.join(folder, 'sec_facts', f"{rec['cik']}.json.gz")
    if not os.path.exists(path):
        return None
    client = SECXBRLClient({key: rec['cik']}, {}, request_delay=0)
    client._request_bytes = lambda *a, **k: None    # never the network
    with gzip.open(path) as f:
        client._cache[key] = json.load(f)
    eh = client.fetch_historical_financials(key)
    return eh and {'ticker': key, 'cik': rec['cik'], 'name': rec['name'], 'delisted': True,
                   'sector': rec['sector'], 'reason': rec['reason'],
                   'exit_date': rec['exit_date'], 'edgar_history': eh}


def cmd_histories(a):
    dep = hb.load_departures(a.dir)
    with ProcessPoolExecutor(a.workers) as ex:
        got = [r for r in ex.map(_history, [(k, r, a.dir) for k, r in dep.items()], chunksize=20) if r]
    path = os.path.join(a.dir, 'departure_histories.jsonl')
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, default=str) + '\n' for r in got)
    os.replace(path + '.tmp', path)
    print(f'{len(got)} of {len(dep)} departures have a history; wrote {path}')


def in_universe(frames):
    """``{ticker: {fiscal years t it counts in}}``: a row during t + 1."""
    out = defaultdict(set)
    for d, f in frames.items():
        for t in f['ticker']:
            out[t].add(int(d[:4]) - 1)
    return out


def cases(rows, years):
    """growth_hindcast's cases inside the universe, plus windows cut short.
    Every case carries ``window`` and, if scored, ``future`` (five years)."""
    out = []
    for r in rows:
        eh, ok = r.get('edgar_history'), years.get(r['ticker'])
        if not ok or not isinstance(eh, dict):
            continue
        fcf = gh.owner_fcf(eh)
        short = {}
        for t in sorted(ok & set(fcf)):
            known = [fcf.get(t + k) for k in range(1, gh.HORIZON + 1)]
            if None not in known:
                continue
            left = r.get('exit_date') and int(r['exit_date'][:4]) <= t + gh.HORIZON + 1
            why = {'bankrupt': 'failed', 'acquired': 'bought'}.get(r.get('reason'), 'other') if left else 'other'
            short[t] = why
        # Years never filed read as zero cash, so build_cases scores the window;
        # only a failure's are kept. Nothing at or before t is touched.
        for t, why in [(None, 'complete'), *short.items()]:
            if t is None:
                got = [c for c in gh.build_cases([r]) if c['origin'] in ok]
            else:
                filled = {**eh}
                for k in ('operating_cf_history', 'capex_history'):
                    filled[k] = {**{str(t + j): 0.0 for j in range(1, gh.HORIZON + 1)
                                    if t + j not in fcf},
                                 **{y: v for y, v in (eh.get(k) or {}).items()
                                    if int(str(y)[:4]) <= t or int(str(y)[:4]) in fcf}}
                got = [c for c in gh.build_cases([{**r, 'edgar_history': filled}]) if c['origin'] == t]
            for c in got:
                out.append({**c, 'window': why, 'gone': bool(r.get('delisted')),
                            'cik': r.get('cik') or r['ticker']})
    return out


def score(c, params):
    """``(log actual / projected cash, PIT)`` of v2's five-year projection."""
    L = growth_v2.long_run_rate(c['named'], c['sector'], c['cap'], params)[0]
    sg = growth_v2.growth_sigma(c['rev_vol'], math.exp(c['log_rev']) if c['log_rev'] is not None else None,
                                L, params)
    m = params['base_sigma']
    vol = c['fcf_vol'] if c['fcf_vol'] is not None else m['vol_default']
    sb = min(max(m['a'] + m['b'] * min(vol, 2.0), m['floor']), m['cap'])
    total = sum(c['future'])
    err = math.log(total / gh._cash_sum(c['base'], [L] * gh.HORIZON)) if total > 0 else -math.inf
    return err, float(norm.cdf(err / math.hypot(gh._dlog_cash_dg(L) * sg, sb))), L


def _stats(x):
    """Columns of *x*: err, pit, realised growth, revenue growth, L."""
    err, pit, g, rev, _ = x.T
    return np.array([np.median(err), np.mean(pit < .05), np.mean((pit >= .25) & (pit <= .75)),
                     np.mean((pit >= .05) & (pit <= .95)), np.median(g),
                     np.nanmedian(rev) if np.isfinite(rev).any() else np.nan])


NAMES = ('bias', 'below_p5', 'cover50', 'cover90', 'fcf_growth', 'rev_growth')


def summary(cs, params, seed=0):
    """Each statistic with a 90% interval that resamples whole companies."""
    vals = np.array([(*score(c, params)[:2], c['realised'],
                      np.nan if c['rev_realised'] is None else c['rev_realised'],
                      score(c, params)[2]) for c in cs], dtype=float)
    by = defaultdict(list)
    for i, c in enumerate(cs):
        by[c['cik']].append(i)
    groups, rng = list(by.values()), np.random.default_rng(seed)
    boot = np.array([_stats(vals[np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])])
                     for _ in range(N_BOOT)])
    # An observed value, never a blend: a total loss has an infinite error.
    lo, hi = np.nanpercentile(boot, [5, 95], axis=0, method='inverted_cdf')
    ics = []
    for t in sorted({c['origin'] for c in cs}):
        m = [i for i, c in enumerate(cs) if c['origin'] == t]
        if len(m) >= 30:
            ics.append(spearmanr(vals[m, 4], vals[m, 2]).statistic)
    return {'cases': len(cs), 'companies': len(groups), 'rank_ic': float(np.mean(ics)) if ics else None,
            **{n: [float(v), float(a), float(b)] for n, v, a, b in zip(NAMES, _stats(vals), lo, hi, strict=True)}}


def stand_ins(every, seed=0):
    """One scored departure, drawn at random, for each window an acquisition
    ended: what the result would be had they gone the way of the companies
    that left later, failures included. A sensitivity, not an estimate."""
    pool = [c for c in every if c['gone'] and c['window'] in ('complete', 'failed')]
    n = sum(c['window'] == 'bought' for c in every)
    return [pool[i] for i in np.random.default_rng(seed).integers(len(pool), size=n)] if pool else []


def cmd_report(a):
    from data.snapshot_store import read_snapshot
    snap = read_snapshot(a.snapshot)['results']
    with open(os.path.join(a.dir, 'departure_histories.jsonl'), encoding='utf-8') as f:
        gone = [json.loads(line) for line in f]
    years = in_universe(load_frames(a.rows))
    every = cases(snap + gone, years)
    params = growth_v2.load_params()
    scored = [c for c in every if c['window'] in ('complete', 'failed')]
    live = {r['ticker'] for r in snap}
    sets = {'listed today': [c for c in scored if c['ticker'] in live],
            'left, window complete': [c for c in scored if c['gone'] and c['window'] == 'complete'],
            'failed inside window': [c for c in scored if c['window'] == 'failed'],
            'everyone, complete only': [c for c in scored if c['window'] == 'complete'],
            'everyone': scored,
            'everyone, bought filled in': scored + stand_ins(every),
            'everyone but financials': [c for c in scored if c['sector'] != 'Financial Services']}
    rep = {'windows': {g: dict(Counter(c['window'] for c in every if c['gone'] == flag))
                       for g, flag in (('listed today', False), ('left', True))},
           'origins': [min(c['origin'] for c in scored), max(c['origin'] for c in scored)],
           'groups': {n: summary(cs, params) for n, cs in sets.items() if len(cs) >= 20}}
    wide = (-1.0, 1.0)
    rates = {n: gh._base_rates(sets[n], bounds=wide) for n in ('listed today', 'everyone')}
    clipped = gh._base_rates(scored)
    rep['base_rates'] = {s or '(none)': {'live': params['base_rates'].get(s), 'listed': rates['listed today'].get(s),
                                         'everyone': rates['everyone'].get(s), 'refit': clipped.get(s)}
                         for s in sorted(params['base_rates'])}
    rep['lambda'] = {n: gh.walk_forward_lambda([c for c in sets[n] if sum(c['future']) > 0])
                     for n in ('listed today', 'everyone')}
    print(f"Fiscal years {rep['origins'][0]}-{rep['origins'][1]}; five-year windows: {rep['windows']}")
    print(f"\n{'':26s}{'cases':>6s}{'cos':>6s}  {'bias (log)':>22s}{'below P5':>10s}{'in 50%':>8s}{'in 90%':>8s}"
          f"{'FCF growth':>12s}{'revenue':>9s}{'rank IC':>9s}")
    for n, s in rep['groups'].items():
        b = s['bias']
        ic = f"{s['rank_ic']:+9.3f}" if s['rank_ic'] is not None else f"{'-':>9s}"
        print(f"{n:26s}{s['cases']:6d}{s['companies']:6d}  {b[0]:+7.3f} [{b[1]:+.3f},{b[2]:+.3f}]{s['below_p5'][0]:9.1%}"
              f"{s['cover50'][0]:8.1%}{s['cover90'][0]:8.1%}{s['fcf_growth'][0]:+12.1%}{s['rev_growth'][0]:+9.1%}{ic}")
    print('\nBase rate by sector: live, then unclipped for companies listed today and for everyone, then a clipped refit')
    for s, r in rep['base_rates'].items():
        print(f'  {s:24s}' + ''.join(f'{v:+9.1%}' if v is not None else f"{'-':>9s}" for v in r.values()))
    for n, d in rep['lambda'].items():
        print(f'\nShrinkage, walk forward, {n}: ' + '; '.join(
            f"{k} error {v['abs']:.3f} IC {v['ic']:+.3f}" for k, v in d.items()))
    hb._write_json(os.path.join(a.dir, 'growth_departures.json'), rep)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('command', choices=('histories', 'report'))
    ap.add_argument('--dir', default='output/delisted')
    ap.add_argument('--rows', default='output/hist_backtest_all')
    ap.add_argument('--snapshot')
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args(argv)
    if a.command == 'report' and not a.snapshot:
        ap.error('report needs --snapshot')
    {'histories': cmd_histories, 'report': cmd_report}[a.command](a)


if __name__ == '__main__':
    main()
