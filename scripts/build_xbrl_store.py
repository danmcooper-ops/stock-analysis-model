"""Build and keep the line-item store (data/xbrl_store.py).

    python scripts/build_xbrl_store.py backfill   # once: SEC's bulk companyfacts
    python scripts/build_xbrl_store.py build      # every group, from blobs on disk
    python scripts/build_xbrl_store.py update     # nightly: re-read filers that filed
    python scripts/build_xbrl_store.py report     # coverage, checks, sizes
    python scripts/build_xbrl_store.py compare --sample 300
        # the store's annual figures against the nightly extractor's
    python scripts/build_xbrl_store.py backup     # the Parquet to Supabase Storage

The universe is every company that traded on a US exchange: listed on
Nasdaq/NYSE/CBOE/TXSE today (data/cache/sec_issuers.csv), or a departure
with an exit date (output/delisted/identity.csv). Blobs of other filers are
skipped and counted.

Blobs are read from, in order (a CIK found twice keeps the first):
output/xbrl/raw (the store's own copies: the bulk file's, then each
nightly refresh), the pipeline's cache (data/cache/sec_facts) and the
departures' (output/delisted/sec_facts).

Output (gitignored), each table in 64 groups by CIK (bucket = cik % 64), so
an update rewrites only the groups whose filers changed:
    output/xbrl/{facts,items,checks,companies}/bucket=NN/part.parquet
    output/xbrl/raw/<CIK>.json.gz, coverage.json, build.json
"""
import argparse
import csv
import gzip
import json
import logging
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from data import xbrl_store  # noqa: E402

logger = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'output', 'xbrl')
RAW = os.path.join(OUT, 'raw')
PIPELINE_CACHE = os.path.join(ROOT, 'data', 'cache', 'sec_facts')
SOURCES = (RAW, PIPELINE_CACHE, os.path.join(ROOT, 'output', 'delisted', 'sec_facts'))
BULK_URL = 'https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip'
TABLES = ('facts', 'items', 'checks', 'companies')
ISSUERS = os.path.join(ROOT, 'data', 'cache', 'sec_issuers.csv')
IDENTITY = os.path.join(ROOT, 'output', 'delisted', 'identity.csv')
SUBMISSIONS_LISTED = os.path.join(ROOT, 'output', 'delisted', 'submissions_listed')
EXCHANGES = {'Nasdaq', 'NYSE', 'CBOE', 'TXSE'}
BUCKETS = 64

FACT_SCHEMA = pa.schema([
    ('cik', pa.int32()), ('item', pa.string()), ('tag', pa.string()),
    ('taxonomy', pa.string()), ('unit', pa.string()), ('start', pa.date32()),
    ('end', pa.date32()), ('months', pa.int8()), ('value', pa.float64()),
    ('form', pa.string()), ('accn', pa.string()), ('filed', pa.date32()),
    ('fy', pa.int32()), ('fp', pa.string()),
])
ITEM_SCHEMA = pa.schema([
    ('cik', pa.int32()), ('item', pa.string()), ('fiscal_year', pa.int32()),
    ('fp', pa.string()), ('period_start', pa.date32()), ('period_end', pa.date32()),
    ('value', pa.float64()), ('first_value', pa.float64()),
    ('first_filed', pa.date32()), ('last_filed', pa.date32()),
    ('restated', pa.bool_()), ('source_tag', pa.string()),
    ('derived', pa.bool_()), ('unit', pa.string()),
])
COMPANY_SCHEMA = pa.schema([
    ('cik', pa.int32()), ('name', pa.string()), ('currency', pa.string()),
    ('template', pa.string()), ('sic', pa.string()), ('first_fy', pa.int32()),
    ('last_fy', pa.int32()), ('n_facts', pa.int32()), ('status', pa.string()),
    ('tickers', pa.string()), ('exchange', pa.string()), ('exit_date', pa.string()),
    ('reason', pa.string()), ('relisted_after', pa.string()),
])
CHECK_SCHEMA = pa.schema([
    ('cik', pa.int32()), ('fiscal_year', pa.int32()), ('check', pa.string()),
    ('status', pa.string()), ('miss', pa.float64()),
])


def universe():
    """{cik: {status, tickers, exchange, sic, exit_date, reason}}."""
    out = {}
    with open(ISSUERS, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['exchange'] not in EXCHANGES:
                continue
            c = out.setdefault(int(r['cik']), {'status': 'listed', 'tickers': [],
                                               'exchange': r['exchange']})
            c['tickers'].append(r['ticker'])
    if os.path.exists(IDENTITY):
        with open(IDENTITY, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if not r['exit_date']:
                    continue
                cik = int(r['cik'])
                c = out.get(cik)
                if c is None:
                    out[cik] = {'status': 'departed', 'tickers': [r['ticker']] if r['ticker'] else [],
                                'exchange': None, 'sic': r['sic'] or None,
                                'exit_date': r['exit_date'], 'reason': r['reason']}
                else:
                    # Listed again under the same CIK (a bankruptcy and a relisting).
                    c['relisted_after'] = r['exit_date']
                    c.setdefault('sic', r['sic'] or None)
    return out


def _listed_sic(cik):
    path = os.path.join(SUBMISSIONS_LISTED, f'{cik:010d}.json.gz')
    if not os.path.exists(path):
        return None
    try:
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            return json.load(f).get('sic') or None
    except (OSError, ValueError) as exc:
        logger.debug('submissions %s unreadable: %s', path, exc)
        return None


def blob_paths(uni, limit=None):
    """{cik: path} for every cached blob of a company in the universe."""
    found, skipped = {}, 0
    for src in SOURCES:
        if not os.path.isdir(src):
            continue
        for name in sorted(os.listdir(src)):
            if not name.endswith('.json.gz') or not name[:10].isdigit():
                continue
            cik = int(name[:10])
            if cik not in uni:
                skipped += 1
                continue
            found.setdefault(cik, os.path.join(src, name))
    if limit:
        found = dict(list(found.items())[:limit])
    return found, skipped


def _work(args):
    cik, path, sic = args
    try:
        blob = xbrl_store.load_blob(path)
        return xbrl_store.process(blob, cik, sic=sic)
    except Exception as exc:  # one bad blob must not end the build
        logger.warning('XBRL store: CIK %s failed: %s', cik, exc)
        return None


def _table(rows, schema):
    cols = {f.name: [r.get(f.name) for r in rows] for f in schema}
    return pa.table(cols, schema=schema)


def build(limit=None, workers=6, buckets=None):
    """Write every group, or only *buckets*, from the blobs on disk."""
    t0 = time.time()
    uni = universe()
    paths, skipped = blob_paths(uni, limit)
    print(f'universe {len(uni)} CIKs; blobs on disk {len(paths)}; '
          f'blobs outside the universe skipped {skipped}')
    by_bucket = defaultdict(list)
    for cik, path in paths.items():
        meta = uni[cik]
        sic = meta.get('sic') or (_listed_sic(cik) if meta['status'] == 'listed' else None)
        meta['sic'] = sic
        by_bucket[cik % BUCKETS].append((cik, path, sic))

    todo = sorted(buckets) if buckets is not None else range(BUCKETS)
    failed = n_facts = n_items = n_cos = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for b in todo:
            jobs = by_bucket.get(b, [])
            facts, items, checks, companies = [], [], [], []
            for res in pool.map(_work, jobs, chunksize=8):
                if res is None:
                    failed += 1
                    continue
                f, i, c, co = res
                facts.extend(f)
                items.extend(i)
                checks.extend(c)
                meta = uni[co['cik']]
                co.update({'status': meta['status'], 'tickers': ','.join(meta['tickers']),
                           'exchange': meta.get('exchange'), 'sic': meta.get('sic'),
                           'exit_date': meta.get('exit_date'), 'reason': meta.get('reason'),
                           'relisted_after': meta.get('relisted_after')})
                companies.append(co)
            for name, table in (('facts', _table(facts, FACT_SCHEMA)),
                                ('items', _table(items, ITEM_SCHEMA)),
                                ('checks', _table(checks, CHECK_SCHEMA)),
                                ('companies', _table(companies, COMPANY_SCHEMA))):
                d = os.path.join(OUT, name, f'bucket={b:02d}')
                os.makedirs(d, exist_ok=True)
                tmp = os.path.join(d, 'part.parquet.tmp')
                pq.write_table(table, tmp, compression='zstd')
                os.replace(tmp, os.path.join(d, 'part.parquet'))
            n_facts += len(facts)
            n_items += len(items)
            n_cos += len(companies)
            print(f'  bucket {b:02d}: {len(jobs)} companies, {len(facts):,} facts, '
                  f'{len(items):,} periods ({time.time() - t0:.0f}s)', flush=True)

    meta = {'built': time.strftime('%Y-%m-%d %H:%M'), 'buckets': len(todo),
            'companies': n_cos, 'failed': failed, 'facts': n_facts, 'items': n_items,
            'universe': len(uni), 'skipped_outside_universe': skipped,
            'seconds': round(time.time() - t0)}
    if buckets is None:
        with open(os.path.join(OUT, 'build.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    return meta


def _sec_user_agent():
    from scripts.fetch_delisted import _load_dotenv
    _load_dotenv()
    email = os.environ.get('SEC_EMAIL')
    if not email:
        raise SystemExit('SEC_EMAIL is not set (SEC requires a contact in the User-Agent)')
    return f'StockAnalyzer/1.0 ({email})'


def backfill(keep_zip=False, workers=6):
    """Download SEC's bulk companyfacts once, keep the universe's, build.

    One 1.4 GB file instead of ~9k requests. Each member is written as
    raw/<CIK>.json.gz; the zip is deleted after (``keep_zip`` keeps it).
    """
    import shutil
    import urllib.request
    import zipfile
    os.makedirs(RAW, exist_ok=True)
    tmp_dir = os.path.join(OUT, '_tmp')
    os.makedirs(tmp_dir, exist_ok=True)
    zpath = os.path.join(tmp_dir, 'companyfacts.zip')
    if not os.path.exists(zpath):
        req = urllib.request.Request(BULK_URL, headers={'User-Agent': _sec_user_agent()})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=60) as resp, open(zpath + '.part', 'wb') as out:
            shutil.copyfileobj(resp, out, length=1 << 22)
        os.replace(zpath + '.part', zpath)
        print(f'downloaded {os.path.getsize(zpath) / 2**30:.2f} GiB in {time.time() - t0:.0f}s')
    uni = universe()
    kept = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = os.path.basename(info.filename)
            if not (name.startswith('CIK') and name.endswith('.json')):
                continue
            cik = int(name[3:13])
            if cik not in uni:
                continue
            dest = os.path.join(RAW, f'{cik:010d}.json.gz')
            with z.open(info) as src, gzip.open(dest + '.tmp', 'wb', compresslevel=6) as dst:
                shutil.copyfileobj(src, dst, length=1 << 22)
            os.replace(dest + '.tmp', dest)
            kept += 1
    print(f'kept {kept} of the universe\'s {len(uni)} companies in raw/')
    if not keep_zip:
        os.remove(zpath)
    return build(workers=workers)


def update(workers=6):
    """Re-read every listed filer whose pipeline blob is newer than raw/'s.

    The nightly analysis's refresh_stale_facts() evicts and refetches the
    blobs of filers that filed, so a blob newer than the store's copy is a
    new filing (or a first sight). Departures are frozen. Only the groups
    holding a changed filer are rebuilt.
    """
    import shutil
    os.makedirs(RAW, exist_ok=True)
    uni = universe()
    changed = []
    for name in os.listdir(PIPELINE_CACHE) if os.path.isdir(PIPELINE_CACHE) else ():
        if not name.endswith('.json.gz') or not name[:10].isdigit():
            continue
        cik = int(name[:10])
        if cik not in uni:
            continue
        src, dst = os.path.join(PIPELINE_CACHE, name), os.path.join(RAW, name)
        if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
            continue
        shutil.copy2(src, dst + '.tmp')
        os.replace(dst + '.tmp', dst)
        changed.append(cik)
    buckets = sorted({c % BUCKETS for c in changed})
    print(f'{len(changed)} filer(s) changed; rebuilding {len(buckets)} group(s)')
    if not buckets:
        return {'changed': 0}
    meta = build(workers=workers, buckets=buckets)
    meta['changed'] = len(changed)
    return meta


def backup():
    """Copy the Parquet tables to Supabase Storage (bucket XBRL_STORE_BUCKET).

    raw/ is not copied: SEC's bulk file rebuilds it. Each object is the
    table and group flattened into one name (items__bucket=07.parquet), so
    the bucket lists in one level. Skipped without the Supabase settings.
    """
    from scripts.fetch_delisted import _load_dotenv
    from data.supabase_storage import StorageBucket, _map
    _load_dotenv()
    url, key = os.environ.get('SUPABASE_URL'), os.environ.get('SUPABASE_SERVICE_ROLE_KEY')
    if not url or not key:
        print('backup skipped: SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY not set')
        return {'skipped': True}
    store = StorageBucket(url, key, os.environ.get('XBRL_STORE_BUCKET', 'xbrl-store'), 'v1')
    store.ensure_bucket()
    stored = store.list_objects()
    files = {}
    for table in TABLES:
        for d in sorted(os.listdir(os.path.join(OUT, table))):
            files[f'{table}__{d}.parquet'] = os.path.join(OUT, table, d, 'part.parquet')
    for extra in ('build.json', 'coverage.json'):
        if os.path.exists(os.path.join(OUT, extra)):
            files[extra] = os.path.join(OUT, extra)
    todo = [n for n, p in files.items() if stored.get(n) != os.path.getsize(p)]
    counts = {'files': len(files), 'uploaded': 0, 'unchanged': len(files) - len(todo), 'failed': 0}
    for name, result in _map(lambda n: store.upload(n, files[n]), todo, 4):
        if isinstance(result, Exception):
            counts['failed'] += 1
            logger.warning('xbrl backup: %s failed: %s', name, result)
        else:
            counts['uploaded'] += 1
    print(json.dumps(counts))
    return counts


def _dir_size(path):
    return sum(os.path.getsize(os.path.join(d, n))
               for d, _s, names in os.walk(path) for n in names)


def report():
    """Coverage by item, year and template; check failure rates; sizes."""
    import duckdb
    con = duckdb.connect()
    items = os.path.join(OUT, 'items', '*', '*.parquet')
    con.execute(f"CREATE VIEW items AS SELECT * FROM read_parquet('{items}', hive_partitioning=0)")
    con.execute(f"CREATE VIEW co AS SELECT * FROM read_parquet('{OUT}/companies/*/*.parquet', hive_partitioning=0)")
    con.execute(f"CREATE VIEW ck AS SELECT * FROM read_parquet('{OUT}/checks/*/*.parquet', hive_partitioning=0)")

    # A company-year is in the denominator when it filed an annual report
    # (any FY row); coverage is the share of those with the item.
    rows = con.execute("""
        WITH fy AS (SELECT DISTINCT cik, fiscal_year FROM items WHERE fp = 'FY'),
             have AS (SELECT DISTINCT cik, fiscal_year, item FROM items WHERE fp = 'FY')
        SELECT co.template, co.status, fy.fiscal_year, have.item, count(*) AS n
        FROM fy JOIN co USING (cik) JOIN have USING (cik, fiscal_year)
        GROUP BY ALL""").fetchall()
    denom = con.execute("""
        SELECT co.template, co.status, fy.fiscal_year, count(*) FROM
        (SELECT DISTINCT cik, fiscal_year FROM items WHERE fp = 'FY') fy JOIN co USING (cik)
        GROUP BY ALL""").fetchall()
    den = {(t, s, y): n for t, s, y, n in denom}
    cov = defaultdict(dict)
    for t, s, y, item, n in rows:
        cov[f'{t}/{s}/{item}'][int(y)] = round(n / den[(t, s, y)], 3)

    checks = con.execute("""
        SELECT "check", status, count(*) FROM ck GROUP BY ALL ORDER BY 1, 2""").fetchall()
    ck = defaultdict(dict)
    for c, s, n in checks:
        ck[c][s] = n

    templates = dict(con.execute("SELECT template, count(*) FROM co GROUP BY 1").fetchall())
    status = dict(con.execute("SELECT status, count(*) FROM co GROUP BY 1").fetchall())
    span = con.execute("""
        SELECT status, quantile_cont(last_fy - first_fy + 1, 0.5), avg(last_fy - first_fy + 1)
        FROM co WHERE first_fy IS NOT NULL GROUP BY 1""").fetchall()
    sizes = {name: _dir_size(os.path.join(OUT, name)) if os.path.isdir(os.path.join(OUT, name))
             else 0
             for name in TABLES + ('raw',)}
    out = {'templates': templates, 'status': status,
           'years_per_company': {s: {'median': m, 'mean': round(a, 1)} for s, m, a in span},
           'checks': ck, 'sizes_mb': {k: round(v / 2**20, 1) for k, v in sizes.items()},
           'coverage': cov}
    with open(os.path.join(OUT, 'coverage.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in out.items() if k != 'coverage'}, indent=1))
    key_items = ('revenue', 'net_income', 'total_assets', 'operating_cash_flow')
    print('\ncoverage, industrial listed, FY2012..FY2025:')
    for item in key_items:
        c = cov.get(f'industrial/listed/{item}', {})
        print(f'  {item:20s}', ' '.join(f'{c.get(y, 0):.2f}' for y in range(2012, 2026)))
    print('coverage, industrial departed, FY2010..FY2020:')
    for item in key_items:
        c = cov.get(f'industrial/departed/{item}', {})
        print(f'  {item:20s}', ' '.join(f'{c.get(y, 0):.2f}' for y in range(2010, 2021)))


def compare(sample=300):
    """The store's annual figures against SECXBRLClient's, on listed companies.

    The nightly extractor reads revenue, equity, debt and capex through
    resolvers the store does not yet apply, so a miss there is expected
    and counted apart from a miss on a plain concept.
    """
    import duckdb
    from data.sec_xbrl_client import SECXBRLClient
    client = SECXBRLClient({}, {})
    con = duckdb.connect()
    items = os.path.join(OUT, 'items', '*', '*.parquet')
    cos = con.execute(f"""SELECT cik FROM read_parquet('{OUT}/companies/*/*.parquet', hive_partitioning=0)
                          WHERE status = 'listed' AND template = 'industrial'
                          ORDER BY hash(cik) LIMIT {int(sample)}""").fetchall()
    ciks = [c for (c,) in cos]
    store = defaultdict(dict)
    for cik, item, y, v in con.execute(f"""
            SELECT cik, item, fiscal_year, value FROM read_parquet('{items}', hive_partitioning=0)
            WHERE fp = 'FY' AND cik IN ({','.join(map(str, ciks))})""").fetchall():
        store[(cik, item)][int(y)] = v
    facts = os.path.join(OUT, 'facts', '*', '*.parquet')
    vintages = defaultdict(set)
    for cik, item, v in con.execute(f"""
            SELECT DISTINCT cik, item, value FROM read_parquet('{facts}', hive_partitioning=0)
            WHERE months IN (0, 12) AND cik IN ({','.join(map(str, ciks))})""").fetchall():
        vintages[(cik, item)].add(round(v))
    plain = ('net_income', 'operating_cash_flow', 'total_assets', 'operating_income', 'cash')
    tally = Counter()
    examples = defaultdict(list)
    for cik in ciks:
        path = next((os.path.join(s, f'{cik:010d}.json.gz') for s in SOURCES
                     if os.path.exists(os.path.join(s, f'{cik:010d}.json.gz'))), None)
        blob = xbrl_store.load_blob(path)
        ccy = client.reporting_currency(blob)
        theirs = {c: client._extract_concept_annual(blob, c, units_key=ccy)[0] for c in plain}
        theirs['revenue'] = client._resolve_revenue_annual(blob, units_key=ccy)[0]
        theirs['capex'] = client._extract_concept_annual(blob, 'capex', units_key=ccy)[0]
        for concept, vals in theirs.items():
            mine = store.get((cik, concept), {})
            for y, v in vals.items():
                m = mine.get(int(y))
                if m is None:
                    tally[(concept, 'missing in store')] += 1
                    if len(examples[concept]) < 5:
                        examples[concept].append((cik, y, v, None))
                elif abs(m - v) <= max(1.0, 1e-6 * abs(v)):
                    tally[(concept, 'same')] += 1
                elif round(v) in vintages.get((cik, concept), ()):
                    # The nightly keeps an earlier filed version: it reads a
                    # 10-K's own year and the one before, not the third.
                    tally[(concept, 'earlier version')] += 1
                else:
                    tally[(concept, 'different')] += 1
                    if len(examples[concept]) < 5:
                        examples[concept].append((cik, y, v, m))
            tally[(concept, 'only in store')] += len(set(mine) - {int(k) for k in vals})
    print(f'{len(ciks)} listed industrial companies')
    for concept in plain + ('revenue', 'capex'):
        row = {k[1]: n for k, n in tally.items() if k[0] == concept}
        tot = sum(v for k, v in row.items() if k != 'only in store') or 1
        agree = row.get('same', 0) + row.get('earlier version', 0)
        print(f"  {concept:20s} same or an earlier version {agree / tot:.1%}  {row}")
        for ex in examples[concept][:3]:
            print(f'      e.g. CIK {ex[0]} FY{ex[1]}: nightly {ex[2]}, store {ex[3]}')


def main():
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(message)s')
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--limit', type=int)
    b.add_argument('--workers', type=int, default=6)
    bf = sub.add_parser('backfill')
    bf.add_argument('--keep-zip', action='store_true')
    bf.add_argument('--workers', type=int, default=6)
    u = sub.add_parser('update')
    u.add_argument('--workers', type=int, default=6)
    sub.add_parser('backup')
    sub.add_parser('report')
    c = sub.add_parser('compare')
    c.add_argument('--sample', type=int, default=300)
    a = ap.parse_args()
    if a.cmd == 'build':
        build(a.limit, a.workers)
    elif a.cmd == 'backfill':
        backfill(a.keep_zip, a.workers)
    elif a.cmd == 'update':
        update(a.workers)
    elif a.cmd == 'backup':
        backup()
    elif a.cmd == 'report':
        report()
    else:
        compare(a.sample)


if __name__ == '__main__':
    main()
