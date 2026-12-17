"""What a code change does to the rebuilt past: before against after.

Rebuilds the same twelve month-ends (2012-2020) with the code at --base and
with the code in this checkout, and reports what moved: companies gained or
lost, scores, each gate, and how well the score ranked the returns that
followed. Run it before merging anything that touches how a number is made.

Nothing from 2022 on is read. Twelve months say what a change does, not whether
it makes the model better: a difference in rank correlation this small is noise
unless it is large and shows in most months.

Each side is kept in output/change_check/<code>/, keyed by the code that built
it (scripts/code_fingerprint.py), so a second run against the same base only
rebuilds the changed side. About 10 minutes a side.

Usage (from any checkout or worktree of the repo):
  python scripts/change_check.py                     # against origin/main
  python scripts/change_check.py --base HEAD~1
  python scripts/change_check.py --months 2016-03-31,2018-06-29
"""
import argparse
import contextlib
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import code_fingerprint as cf  # noqa: E402
from scripts import historical_backtest as hb  # noqa: E402

# Nine months apart, so the 30- and 90-day windows never overlap, and the last
# year-long window ends before the holdout.
MONTHS = ('2012-06-29', '2013-03-29', '2013-12-31', '2014-09-30', '2015-06-30', '2016-03-31',
          '2016-12-30', '2017-09-29', '2018-06-29', '2019-03-29', '2019-12-31', '2020-09-30')
KEEP = 6                # sides kept on disk
MOVED = 0.05            # of a score point; scores are rounded to 0.1
SETTINGS = ('FRED_API_KEY', 'DCF_GROWTH_MODEL')


def _git(*args, cwd=cf.ROOT):
    return subprocess.run(['git', '-C', cwd, *args], capture_output=True, text=True, check=True).stdout.strip()


def data_root():
    """The main checkout: a worktree has the code but not output/ or data/cache/."""
    return os.path.dirname(os.path.abspath(_git('rev-parse', '--path-format=absolute', '--git-common-dir')))


def settings(root):
    """The environment, with what the nightly run takes from .env."""
    env = dict(os.environ)
    with contextlib.suppress(FileNotFoundError), open(os.path.join(root, '.env'), encoding='utf-8') as f:
        for line in f:
            k, eq, v = line.strip().partition('=')
            if eq and k in SETTINGS:
                env.setdefault(k, v.strip().strip('"\''))
    return env


@contextlib.contextmanager
def checkout(ref):
    """A throwaway worktree of *ref*."""
    folder = tempfile.mkdtemp(prefix='change-check-')
    try:
        _git('worktree', 'add', '-q', '--detach', os.path.join(folder, 'tree'), ref)
        yield os.path.join(folder, 'tree')
    finally:
        with contextlib.suppress(subprocess.CalledProcessError):
            _git('worktree', 'remove', '--force', os.path.join(folder, 'tree'))
        shutil.rmtree(folder, ignore_errors=True)


def side_id(parts, env, snapshot):
    return cf._digest(f"{cf.combined(parts)} {env.get('DCF_GROWTH_MODEL', 'v1')} {snapshot}".encode())


def build(tree, out, months, root, env, workers, departures):
    """Rebuild *months* with the code in *tree*, skipping those already there."""
    os.makedirs(os.path.join(out, 'rows'), exist_ok=True)
    for d in months:
        path = os.path.join(out, 'rows', f'{d}.parquet')
        if os.path.exists(path):
            continue
        cmd = [sys.executable, 'scripts/historical_backtest.py', 'build', '--start', d, '--end', d,
               '--results-dir', os.path.join(root, 'output'), '--prices-dir', os.path.join(root, 'output', 'prices'),
               '--facts-dir', os.path.join(root, 'data', 'cache', 'sec_facts'),
               '--issuers', os.path.join(root, 'data', 'cache', 'sec_issuers.csv'),
               '--out', out, '--workers', str(workers)]
        if departures:
            cmd += ['--departures', departures]
        got = subprocess.run(cmd, cwd=tree, capture_output=True, text=True, env={
            **env, 'PYTHONPATH': tree, 'FX_STORE_DIR': os.path.join(root, 'output', 'fx')})
        if not os.path.exists(path):
            raise SystemExit(f'{d} did not build:\n{(got.stderr or got.stdout)[-1500:]}')
        print(f'  {d} built', flush=True)


def prune(folder, keep):
    sides = sorted((e for e in os.scandir(folder) if e.is_dir()), key=lambda e: e.stat().st_mtime)
    for e in sides[:-keep]:
        shutil.rmtree(e.path)


def compare_month(a, b):
    """What moved in one month: ``(summary, per-company score changes)``."""
    a, b = a.set_index('ticker'), b.set_index('ticker')
    both = a.index.intersection(b.index)
    change = b.loc[both, 'score'] - a.loc[both, 'score']
    out = {'rows': len(b), 'gained': len(b.index.difference(a.index)), 'lost': len(a.index.difference(b.index)),
           'moved': int((change.abs() >= MOVED).sum()), 'by3': int((change.abs() >= 3).sum()),
           'rank': float(a.loc[both, 'score'].corr(b.loc[both, 'score'], method='spearman')), 'gates': {}}
    for c in (c for c in b if c.startswith('s:') and c in a):
        x, y = a.loc[both, c], b.loc[both, c]
        n = int(((x - y).abs() >= MOVED).sum() + (x.isna() != y.isna()).sum())
        if n:
            out['gates'][c[2:]] = (n, float((y - x).mean()), int((x.notna() & y.isna()).sum()),
                                   int((x.isna() & y.notna()).sum()))
    return out, change


def ranking(frames, returns, horizon, column='score'):
    """``{month: rank IC of *column*}`` for months with returns."""
    out = {}
    for d, f in frames.items():
        r = returns.get((d, horizon))
        if r is not None:
            v = hb.rank_ic(f[column], f['ticker'].map(r))
            if v is not None:
                out[d] = v
    return out


def report(before, after, returns, names):
    moved, gates, months = {}, {}, {}
    for d in before:
        months[d], change = compare_month(before[d], after[d])
        for t, v in change[change.abs() >= MOVED].items():
            moved.setdefault(t, []).append(v)
        for g, row in months[d]['gates'].items():
            gates.setdefault(g, []).append(row)
    print(f"\n{'month':12s}{'companies':>10s}{'gained':>8s}{'lost':>6s}{'scores moved':>14s}"
          f"{'by 3+':>7s}{'rank corr':>11s}")
    for d, m in months.items():
        print(f"{d:12s}{m['rows']:10d}{m['gained']:8d}{m['lost']:6d}{m['moved']:14d}{m['by3']:7d}{m['rank']:11.3f}")
    if not moved and not any(m['gained'] or m['lost'] for m in months.values()) and not gates:
        print('\nNothing moved in any month.')
        return
    every = np.array([v for vs in moved.values() for v in vs])
    if len(every):
        q = np.percentile(every, [0, 10, 50, 90, 100])
        print(f'\nScores that moved: {len(every)} company-months, {len(moved)} companies; '
              f'lowest {q[0]:+.1f}, 10% {q[1]:+.1f}, median {q[2]:+.1f}, 90% {q[3]:+.1f}, highest {q[4]:+.1f}')
        top = sorted(moved.items(), key=lambda kv: -abs(np.mean(kv[1])))[:12]
        print('Largest, averaged over the months they moved:')
        for t, vs in top:
            print(f'  {names.get(t, t)[:34]:34s} {np.mean(vs):+6.1f}  in {len(vs)} month(s)')
    if gates:
        print(f"\n{'gate':28s}{'changed a month':>16s}{'mean change':>13s}{'now blank':>11s}{'now filled':>12s}")
        for g, xs in sorted(gates.items(), key=lambda kv: -sum(x[0] for x in kv[1])):
            n, mean, blank, filled = (sum(x[i] for x in xs) / len(months) for i in range(4))
            print(f'{g:28s}{n:16.1f}{mean:+13.2f}{blank:11.1f}{filled:12.1f}')
    print(f"\n{'rank correlation of the score with returns':44s}{'before':>8s}{'after':>8s}{'change':>8s}   months better")
    for h in hb.HORIZONS:
        x, y = ranking(before, returns, h), ranking(after, returns, h)
        both = sorted(set(x) & set(y))
        if both:
            diff = [y[d] - x[d] for d in both]
            print(f"{f'{h} days':44s}{np.mean([x[d] for d in both]):+8.3f}{np.mean([y[d] for d in both]):+8.3f}"
                  f"{np.mean(diff):+8.3f}   {sum(v > 0 for v in diff)} of {len(both)}")
    print('Twelve months describe the change; they do not show it is an improvement.')


def check_months(months):
    bad = [d for d in months if (pd.Timestamp(d) + pd.Timedelta(days=max(hb.HORIZONS))).date().isoformat()
           >= hb.HOLDOUT_START]
    if bad:
        raise SystemExit(f"{', '.join(bad)}: returns would run into {hb.HOLDOUT_START}, which is locked")
    off = [d for d in months if d not in hb.month_ends(d[:8] + '01', d)]
    if off:
        raise SystemExit(f"{', '.join(off)}: not a month's last trading day")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--base', default='origin/main', help='the code to compare with (default origin/main)')
    ap.add_argument('--months', default=','.join(MONTHS))
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--survivors', action='store_true', help='leave out the companies that left the market')
    ap.add_argument('--during-nightly', action='store_true', help='run even while the nightly run is on')
    a = ap.parse_args(argv)
    months = a.months.split(',')
    root = data_root()
    check_months(months)
    if os.path.exists(os.path.join(root, 'output', '.run_daily.lock')) and not a.during_nightly:
        raise SystemExit('the nightly run is on; wait for it, or pass --during-nightly')
    departures = os.path.join(root, 'output', 'delisted')
    departures = None if a.survivors or not os.path.exists(os.path.join(departures, 'departures.csv')) else departures
    env, home = settings(root), os.path.join(root, 'output', 'change_check')
    snapshot = max(f for f in os.listdir(os.path.join(root, 'output')) if f.startswith('results_'))[8:18]
    with checkout(a.base) as tree:
        if not os.path.exists(os.path.join(tree, 'scripts', 'historical_backtest.py')):
            raise SystemExit(f'{a.base} has no historical backtest to compare with')
        sides = []
        for folder in (tree, cf.ROOT):
            parts = hb.build_code(departures, root=folder)
            sides.append((folder, parts, os.path.join(home, side_id(parts, env, snapshot))))
        what = cf.changed(sides[0][1], sides[1][1])
        if not what:
            print(f'Nothing that shapes a rebuilt month differs from {a.base}.')
            return
        print(f"{len(what)} functions or settings differ from {a.base}: {', '.join(what[:12])}"
              + (f' and {len(what) - 12} more' if len(what) > 12 else ''))
        for label, (folder, _parts, out) in zip(('before', 'after'), sides, strict=True):
            print(f'{label}:', flush=True)
            build(folder, out, months, root, env, a.workers, departures)
            os.utime(out)
    prune(home, KEEP)
    before, after = ({d: pd.read_parquet(os.path.join(s[2], 'rows', f'{d}.parquet')) for d in months} for s in sides)
    gone = hb.load_departures(departures) if departures else {}
    returns = {}
    for d in months:
        tickers = sorted(set(before[d]['ticker']) | set(after[d]['ticker']))
        for h in hb.HORIZONS:
            r = hb.forward_returns(os.path.join(root, 'output', 'prices'), tickers, d, h, gone, departures)
            if r is not None:
                returns[d, h] = r
    report(before, after, returns, {k: r['name'] for k, r in gone.items()})


if __name__ == '__main__':
    main()
