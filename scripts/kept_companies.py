"""Keep the last known figures of every company the results have ever shown.

    python scripts/kept_companies.py update output/results_YYYY-MM-DD.json \
        [--archive-dir <data/snapshots checkout>]
    python scripts/kept_companies.py rebuild --results-dir output \
        --archive-dir <data/snapshots checkout>
    python scripts/kept_companies.py no-prices --results-dir output \
        --prices-dir output/prices

``update`` notes one night (run_daily.sh, before the render) and builds the
file from every snapshot on hand when there is none. ``no-prices`` prints the
missing companies without a price file, for the prices step to ask Yahoo about:
without one the run cannot tell a company that still trades. See data/kept_companies.py.
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data import kept_companies as kc
from data.snapshot_store import list_snapshot_files, open_snapshot, split_snapshot

_WORKERS = 4
_KEEP = ('ticker', 'listing_aliases', *kc.IDENTITY, *kc.FIGURES)


def _date_of(path):
    m = re.search(r'results_(\d{4}-\d{2}-\d{2})\.json', os.path.basename(path))
    if not m:
        raise SystemExit(f'not a snapshot name: {path}')
    return m.group(1)


def _slim(path):
    """A snapshot's rows cut to the kept fields. Read without the filing
    histories read_snapshot would attach from blobs/: minutes, unused here."""
    with open_snapshot(path) as f:
        _, rows = split_snapshot(json.load(f))
    return [{k: r[k] for k in _KEEP if k in r} for r in rows if isinstance(r, dict)]


def _issuer_map():
    try:
        from data.us_listings import fetch_issuer_map
        return fetch_issuer_map()
    except Exception as e:
        print(f'[kept_companies] no SEC issuer list ({e}); matching by name only')
        return {}


def build(dirs, issuer_map, before=None):
    """The registry from every snapshot in *dirs* (to *before*, inclusive)."""
    files = {}
    for d in dirs:
        if d and os.path.isdir(d):
            for day, path in list_snapshot_files(d):
                if before is None or day <= before:
                    files.setdefault(day, path)
    reg = kc.empty()
    days = sorted(files)
    with ProcessPoolExecutor(max_workers=_WORKERS) as pool:
        for day, rows in zip(days, pool.map(_slim, [files[d] for d in days]), strict=True):
            kc.record(reg, rows, day, issuer_map)
    print(f'[kept_companies] built from {len(days)} snapshot(s): '
          f'{len(reg["companies"])} tickers')
    return reg


def without_prices(results_dir, prices_dir):
    """Missing companies, against the newest snapshot, with no price file."""
    reg = kc.load(kc.registry_path(results_dir))
    files = list_snapshot_files(results_dir)
    if not reg or not files:
        return []
    day, path = files[-1]
    return sorted(t for t in kc.missing(reg, _slim(path), day)
                  if not os.path.exists(os.path.join(prices_dir, f'{t}.parquet')))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    up = sub.add_parser('update')
    up.add_argument('snapshot')
    up.add_argument('--archive-dir')
    rb = sub.add_parser('rebuild')
    rb.add_argument('--results-dir', default='output')
    rb.add_argument('--archive-dir')
    np = sub.add_parser('no-prices')
    np.add_argument('--results-dir', default='output')
    np.add_argument('--prices-dir', default='output/prices')
    a = ap.parse_args(argv)
    if a.cmd == 'no-prices':
        print(' '.join(without_prices(a.results_dir, a.prices_dir)))
        return 0
    issuers = _issuer_map()
    if a.cmd == 'rebuild':
        path = kc.registry_path(a.results_dir)
        reg = build([a.results_dir, a.archive_dir], issuers)
    else:
        results_dir = os.path.dirname(a.snapshot)
        path, day = kc.registry_path(results_dir), _date_of(a.snapshot)
        reg = kc.load(path) or build([results_dir, a.archive_dir], issuers, before=day)
        rows = _slim(a.snapshot)
        kc.record(reg, rows, day, issuers)
        print(f'[kept_companies] {day}: {len(kc.missing(reg, rows, day))} '
              f'compan(ies) known but not in the results')
    kc.save(reg, path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
