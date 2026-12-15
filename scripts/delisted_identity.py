"""Identify the companies that left the market: old ticker, sector, when and why.

scripts/fetch_delisted.py finds 10-K filers that are not listed today, by CIK
only. A backtest also needs the ticker they traded under, the day they left,
and whether they failed or were bought: a take-out pays its deal price, a
bankruptcy costs most of what was left. Everything here is free SEC data.

Steps (each resumes; files under --dir, default output/delisted):
  submissions  one trimmed filing history per departed filer -> submissions/
  fails        SEC fails-to-deliver files -> fails.parquet: the last price of
               each month per (CUSIP, symbol). The one free record of which
               symbol and CUSIP a dead company's shares carried.
  build        identity.csv, and the coverage table by exit year

One row is one departure, not one company: Chesapeake and American Airlines
went bankrupt, wiped out their holders and came back under the same CIK, so
they are listed today and still belong here ('relisted' in the file).

Matching: FTD rows carry no CIK, so a company is matched on its name (current
or former) and the ticker its own filing names carry ('bbby-20230225.htm'),
and the security must stop trading around the exit: that is what separates a
subsidiary from the parent whose shares trade on. A ticker alone never
matches, since tickers are reused, and one security belongs to one departure.
The ticker is the exchange one, not the 'Q' symbol of the bankrupt stub.

Reason, from filings around the exit:
  bankrupt  8-K Item 1.03 in the two years before the exit or the year after,
            unless the company had come out of it and was then sold
  acquired  a merger proxy or tender response in the year before, or 8-K
            items 2.01/3.01 with a change of control (5.01) within 45 days
  other     a Form 25 or 15 and neither of those
  unknown   none of it: the filer just stopped

Usage:
  python scripts/delisted_identity.py submissions --years 2010 2026
  python scripts/delisted_identity.py fails
  python scripts/delisted_identity.py build
  python scripts/delisted_identity.py facts      # companyfacts of the matched ones
"""
import argparse
import csv
import gzip
import io
import json
import os
import re
import sys
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import fetch_delisted as fd  # noqa: E402

SUBMISSIONS_URL = 'https://data.sec.gov/submissions/CIK{cik}.json'
FAILS_PAGE = 'https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data'
FAILS_START = '200907'
KEEP_FORMS = ('10-K', '10-Q', '20-F', '40-F', '25', '15-', '8-K', 'DEFM14', 'PREM14',
              'SC 14D9', 'SC 13E3')
MERGER_FORMS = ('DEFM14', 'PREM14', 'SC 14D9', 'SC 13E3')
FIELDS = ('cik', 'name', 'ticker', 'cusip', 'match', 'exit_date', 'last_trade', 'last_price',
          'reason', 'evidence', 'relisted', 'sic', 'sector', 'first_filing', 'last_filing')

# SIC code ranges -> the model's sector names, first match wins. On 500 sampled
# snapshot companies (2026-12-13) it agreed with Yahoo's sector for about 85% of
# those that have a SIC code; most misses are codes that span two sectors (7370,
# 7389), not errors to tune away.
SIC_SECTORS = [
    (100, 999, 'Consumer Defensive'), (1000, 1099, 'Basic Materials'),
    (1200, 1399, 'Energy'), (1400, 1499, 'Basic Materials'),
    (1520, 1531, 'Consumer Cyclical'), (1540, 1799, 'Industrials'),
    (2000, 2199, 'Consumer Defensive'), (2200, 2399, 'Consumer Cyclical'),
    (2400, 2499, 'Basic Materials'), (2500, 2599, 'Consumer Cyclical'),
    (2600, 2699, 'Basic Materials'), (2700, 2749, 'Communication Services'),
    (2750, 2799, 'Industrials'), (2833, 2836, 'Healthcare'),
    (2840, 2844, 'Consumer Defensive'), (2800, 2899, 'Basic Materials'),
    (2900, 2999, 'Energy'), (3000, 3199, 'Consumer Cyclical'),
    (3200, 3399, 'Basic Materials'), (3400, 3499, 'Industrials'),
    (3533, 3533, 'Energy'), (3570, 3579, 'Technology'), (3500, 3599, 'Industrials'),
    (3630, 3651, 'Consumer Cyclical'), (3661, 3679, 'Technology'),
    (3600, 3699, 'Industrials'), (3710, 3716, 'Consumer Cyclical'),
    (3700, 3799, 'Industrials'), (3826, 3826, 'Healthcare'),
    (3841, 3851, 'Healthcare'), (3812, 3812, 'Industrials'),
    (3800, 3899, 'Technology'), (3900, 3999, 'Consumer Cyclical'),
    (4600, 4619, 'Energy'), (4000, 4799, 'Industrials'), (4800, 4899, 'Communication Services'),
    (4950, 4959, 'Industrials'), (4900, 4999, 'Utilities'),
    (5045, 5045, 'Technology'), (5047, 5047, 'Healthcare'),
    (5122, 5122, 'Healthcare'), (5140, 5159, 'Consumer Defensive'),
    (5171, 5172, 'Energy'), (5000, 5199, 'Industrials'),
    (5331, 5331, 'Consumer Defensive'), (5400, 5499, 'Consumer Defensive'),
    (5912, 5912, 'Healthcare'), (5200, 5999, 'Consumer Cyclical'),
    (6324, 6324, 'Healthcare'), (6500, 6599, 'Real Estate'),
    (6798, 6798, 'Real Estate'), (6792, 6792, 'Energy'), (6000, 6799, 'Financial Services'),
    (7000, 7299, 'Consumer Cyclical'), (7310, 7319, 'Communication Services'),
    (7370, 7379, 'Technology'), (7300, 7399, 'Industrials'),
    (7500, 7699, 'Consumer Cyclical'), (7800, 7841, 'Communication Services'),
    (7900, 7999, 'Consumer Cyclical'), (8000, 8099, 'Healthcare'),
    (8200, 8299, 'Consumer Defensive'), (8731, 8731, 'Healthcare'),
    (8300, 8799, 'Industrials')]

_DROP = set('INC INCORPORATED CORP CORPORATION CO COMPANY LTD LIMITED PLC LLC LP THE COM '
            'COMMON STOCK STK CL CLASS A B C NEW SHS ORD DEL'.split())
_SAME = {'HOLDINGS': 'HLDGS', 'HOLDING': 'HLDGS', 'HLDG': 'HLDGS', 'GROUP': 'GRP',
         'INTERNATIONAL': 'INTL', 'FINANCIAL': 'FINL', 'TECHNOLOGIES': 'TECH',
         'TECHNOLOGY': 'TECH', 'BANCORPORATION': 'BANCORP', 'PHARMACEUTICALS': 'PHARMA',
         'PHARMACEUTICAL': 'PHARMA', 'SYSTEMS': 'SYS', 'SERVICES': 'SVCS', 'AND': '',
         'COMMUNICATIONS': 'COMM', 'INDUSTRIES': 'INDS', 'ENTERTAINMENT': 'ENTMT'}
_NOT_COMMON = re.compile(r'\b(WTS?|WARRANTS?|UNITS?|RTS?|RIGHTS?|PFD|PREF\w*|NOTES?|DEP(OSITARY)?|'
                         r'SR|SER(IES)?|BD|TR PFD|WT EX\w*)\b|%')
_DOC_TICKER = re.compile(r'^([a-z]{1,5})[-_]?(?:10k[-_]?)?(?:20\d{6}|\d{4}20\d\d|\d{8})', re.I)


def sector_for(sic):
    try:
        n = int(sic)
    except (TypeError, ValueError):
        return ''
    return next((s for lo, hi, s in SIC_SECTORS if lo <= n <= hi), '')


def name_key(name):
    """Comparable tokens: case, punctuation, state tags and legal forms removed."""
    s = re.sub(r'/[A-Z]{2,3}/?\s*$', ' ', (name or '').upper())
    s = re.sub(r"[.']", '', s)
    words = re.sub(r'[^A-Z0-9]+', ' ', s).split()
    words = [_SAME.get(w, w) for w in words]
    return tuple(w for w in words if w and w not in _DROP)


def _abbreviates(x, y):
    """MKT for MARKET, PETE for PETROLEUM, or a word cut off by the field."""
    short, long_ = sorted((x, y), key=len)
    if short == long_:
        return True
    if len(short) < 2 or short[0] != long_[0]:
        return False
    rest = iter(long_)
    return all(ch in rest for ch in short)


def names_match(a, b):
    """Whether two keys name one company, allowing FTD's 30-character cut (the
    shorter starts the longer and says enough to be a name) and abbreviations
    (word for word, with one word whole)."""
    if not a or not b:
        return False
    short, long_ = sorted((''.join(a), ''.join(b)), key=len)
    if short == long_ or (len(short) >= 8 and long_.startswith(short)
                          and (a[0] == b[0] or 1 in (len(a), len(b)))):
        return True
    n = min(len(a), len(b))
    return (n >= 2 and abs(len(a) - len(b)) <= 1 and any(x == y and len(x) > 3 for x, y in zip(a, b, strict=False))
            and all(_abbreviates(x, y) for x, y in zip(a, b, strict=False)))


def doc_tickers(filings):
    """Tickers in the company's own 10-K/10-Q file names, most used first."""
    n = Counter()
    for f in filings:
        if f['form'].startswith(('10-K', '10-Q')):
            m = _DOC_TICKER.match(f['doc'])
            if m:
                n[m[1].upper()] += 1
    return [t for t, _ in n.most_common()]


def _filings(r):
    return [{'form': a, 'date': b, 'items': c, 'doc': d} for a, b, c, d in
            zip(r['form'], r['filingDate'], r['items'], r['primaryDocument'], strict=True)
            if a.startswith(KEEP_FORMS)]


def trim(sub, older=()):
    """The parts of a submissions document this script reads, with the filing
    pages in *older* (a busy filer's main page holds its newest 1,000)."""
    rows = [f for page in (sub['filings']['recent'], *older) for f in _filings(page)]
    return {'cik': str(sub['cik']).zfill(10), 'name': sub['name'], 'sic': sub.get('sic') or '',
            'tickers': sub.get('tickers') or [], 'exchanges': sub.get('exchanges') or [],
            'former': [f['name'] for f in sub.get('formerNames') or []], 'filings': rows}


def _day(s):
    return date.fromisoformat(s)


def reason_for(filings, left):
    """``(reason, evidence)`` for leaving on *left* (ISO date, '' if unknown)."""
    reports = [f['date'] for f in filings if f['form'].startswith(('10-K', '10-Q'))]
    anchor = left or (max(reports) if reports else '')
    if not anchor:
        return 'unknown', ''
    d = _day(anchor)

    def around(before, after):
        lo, hi = ((d - timedelta(days=before)).isoformat(), (d + timedelta(days=after)).isoformat())
        return sorted((f for f in filings if lo <= f['date'] <= hi), key=lambda f: f['date'])
    control = next((f['date'] for f in around(45, 45) if f['form'].startswith('8-K')
                    and '5.01' in f['items'].split(',')
                    and {'2.01', '3.01'} & set(f['items'].split(','))), None)
    merger = next((f for f in around(365, 30) if f['form'].startswith(MERGER_FORMS)), None)
    failed = next((f['date'] for f in around(730, 365) if f['form'].startswith('8-K')
                   and '1.03' in f['items'].split(',')), None)
    # Sold after it came out of bankruptcy, or with holders voting on the deal.
    sold = control and (merger or failed and (d - _day(failed)).days > 120)
    if failed and not sold:
        return 'bankrupt', f'8-K 1.03 {failed}'
    if control:
        return 'acquired', f'8-K change of control {control}'
    if merger:
        return 'acquired', f"{merger['form']} {merger['date']}"
    return ('other', '') if left else ('unknown', '')


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

def _fetch(url, email, throttle, tries=4):
    import time
    for i in range(tries):
        throttle()
        req = urllib.request.Request(url, headers={'User-Agent': f'StockAnalyzer/1.0 ({email})'})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if i == tries - 1 or e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if i == tries - 1:
                raise
        time.sleep(5 * 2 ** i)


def _sec():
    from data.throttle import SEC_MIN_INTERVAL, Throttle
    fd._load_dotenv()
    email = os.environ.get('SEC_EMAIL')
    if not email:
        raise SystemExit('SEC_EMAIL is not set (SEC requires a contact in the User-Agent)')
    return email, Throttle(SEC_MIN_INTERVAL)


def _folder(a, listed):
    return os.path.join(a.dir, 'submissions_listed' if listed else 'submissions')


def cmd_submissions(a):
    """Filing histories of departed filers, then of listed ones (for those that
    went bankrupt and came back), each in its own folder."""
    email, throttle = _sec()
    filers = fd.ten_k_filers(range(a.years[0], a.years[1] + 1), email)
    today = fd.listed_ciks(a.issuers)
    for listed in (False, True):
        ciks = sorted(c for c in filers if (c in today) == listed)
        _fetch_submissions(ciks, filers, _folder(a, listed), listed, email, throttle)


def _fetch_submissions(ciks, names, out, older, email, throttle):
    os.makedirs(out, exist_ok=True)
    todo = [c for c in ciks if not os.path.exists(os.path.join(out, f'{c}.json.gz'))]
    print(f'{os.path.basename(out)}: {len(ciks)} filers, {len(todo)} to fetch', flush=True)
    failed = 0
    for i, cik in enumerate(todo, 1):
        try:
            body = _fetch(SUBMISSIONS_URL.format(cik=cik), email, throttle)
            sub = json.loads(body) if body else None
            pages = []
            if older and sub:
                for f in sub['filings']['files']:
                    if f['filingTo'] >= f'{FAILS_START[:4]}-01-01':
                        page = _fetch('https://data.sec.gov/submissions/' + f['name'], email, throttle)
                        pages += [json.loads(page)] if page else []
        except Exception as e:      # one bad filer never ends the sweep
            failed += 1
            print(f'  {cik}: {type(e).__name__}: {e}', file=sys.stderr, flush=True)
            if failed > 50:
                raise SystemExit('too many failures; stopping') from e
            continue
        rec = trim(sub, pages) if sub else {
            'cik': cik, 'name': names[cik], 'sic': '', 'tickers': [], 'exchanges': [],
            'former': [], 'filings': []}
        path = os.path.join(out, f'{cik}.json.gz')
        with gzip.open(path + '.tmp', 'wt', encoding='utf-8') as f:
            json.dump(rec, f)
        os.replace(path + '.tmp', path)
        if i % 1000 == 0:
            print(f'  {i}/{len(todo)}', flush=True)
    print(f'  done, {failed} failed', flush=True)


def read_fails(text):
    """FTD rows with a price: ``{(cusip, symbol, month): (day, price, name)}``."""
    out = {}
    for line in text.splitlines()[1:]:
        p = line.split('|')
        if len(p) != 6 or not p[2]:
            continue
        try:
            price = float(p[5])
        except ValueError:
            continue
        key = (p[1], p[2], p[0][:6])
        if price > 0 and p[0] > out.get(key, ('',))[0]:
            out[key] = (p[0], price, p[4].strip())
    return out


def cmd_fails(a):
    import pandas as pd
    email, throttle = _sec()
    page = _fetch(FAILS_PAGE, email, throttle).decode('utf-8', 'replace')
    links = sorted(set(re.findall(r'href="([^"]*cnsfails(\d{6})[ab][^"]*\.zip)"', page)),
                   key=lambda x: x[1])
    parts = os.path.join(a.dir, 'fails')
    os.makedirs(parts, exist_ok=True)
    for href, month in links:
        path = os.path.join(parts, os.path.basename(href).replace('.zip', '.parquet'))
        if month < FAILS_START or os.path.exists(path):
            continue
        body = _fetch(href if href.startswith('http') else 'https://www.sec.gov' + href,
                      email, throttle)
        if body is None:
            print(f'  missing {href}', flush=True)
            continue
        z = zipfile.ZipFile(io.BytesIO(body))
        got = read_fails(z.read(z.namelist()[0]).decode('latin-1'))
        pd.DataFrame([(*k, *v) for k, v in got.items()],
                     columns=['cusip', 'symbol', 'month', 'day', 'price', 'name']).to_parquet(path + '.tmp')
        os.replace(path + '.tmp', path)
    df = pd.concat([pd.read_parquet(os.path.join(parts, f)) for f in sorted(os.listdir(parts))
                    if f.endswith('.parquet')])
    df = df.sort_values('day').drop_duplicates(['cusip', 'symbol', 'month'], keep='last')
    df.to_parquet(os.path.join(a.dir, 'fails.parquet'))
    print(f'fails: {len(df)} month rows, {df.cusip.nunique()} CUSIPs, {df.day.min()}..{df.day.max()}')


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def securities(df):
    """One record per (CUSIP, symbol) that looks like common stock."""
    g = df.sort_values('day').groupby(['cusip', 'symbol'])
    s = g.agg(first=('day', 'min'), last=('day', 'max'), months=('month', 'nunique'),
              price=('price', 'last'), name=('name', 'last')).reset_index()
    # Over five letters is a settlement placeholder (TPLZZZZ) or a preferred.
    return [r for r in s.to_dict('records') if re.fullmatch(r'[A-Z]{1,5}', r['symbol'])
            and not _NOT_COMMON.search(r['name'].upper())]


def index_securities(secs):
    by_word, by_symbol = defaultdict(list), defaultdict(list)
    for s in secs:
        s['key'] = name_key(s['name'])
        s['first_day'], s['last_day'] = (_day(f'{d[:4]}-{d[4:6]}-{d[6:]}')
                                         for d in (s['first'], s['last']))
        if s['key']:
            by_word[s['key'][0][:2]].append(s)
            by_symbol[s['symbol']].append(s)
    return by_word, by_symbol


def candidates(rec, by_word, by_symbol):
    """``[(rank, security)]`` whose name fits: 2 when the company's own filing
    names carry the ticker too, 1 on the name alone, 0 on the ticker and the
    name's first word."""
    keys = [k for k in map(name_key, [rec['name'], *rec['former']]) if k]
    ticks = doc_tickers(rec['filings'])
    found = {}
    for k in keys:
        for s in by_word.get(k[0][:2], ()):
            if names_match(k, s['key']):
                found[s['cusip'], s['symbol']] = (2 if s['symbol'] in ticks else 1, s)
    for t in ticks:
        for s in by_symbol.get(t, ()):
            if (s['cusip'], t) not in found and any(k[0] == s['key'][0] for k in keys):
                found[s['cusip'], t] = (0, s)
    return list(found.values())


def security_at(cands, left):
    """``(rank, security)`` trading up to *left* and not long after, or None.

    FTD shows a stock only on days it has fails, so its last row can precede
    the exit by months; one still trading 120 days on is somebody else's."""
    d = _day(left)
    live = [(r, s) for r, s in cands if s['first_day'] <= d + timedelta(days=10)
            and d - timedelta(days=365) <= s['last_day'] <= d + timedelta(days=120)]
    return max(live, default=None, key=lambda c: (
        c[0], not _stub(c[1]['symbol']), -abs((c[1]['last_day'] - d).days)))


def _stub(symbol):
    return len(symbol) == 5 and symbol.endswith('Q')


def departures(rec, cands, listed):
    """``[(exit date, form, (rank, security) or None, reason, evidence)]``.

    Form 25 also removes a lone bond or preferred, so the exit is the latest
    one at which the common stock stopped trading. A bankruptcy followed by a
    Form 25 is a departure of its own, whatever the company did next."""
    f25 = sorted((f for f in rec['filings'] if f['form'].startswith('25')), key=lambda f: f['date'])
    out = {}
    filed = sorted(f['date'] for f in rec['filings']
                   if f['form'].startswith('8-K') and '1.03' in f['items'].split(','))
    start = ''
    for day in filed:
        if start and (_day(day) - _day(start)).days <= 730:
            continue
        start = day
        lo, hi = _day(day) - timedelta(days=90), _day(day) + timedelta(days=540)
        for f in f25:
            got = security_at(cands, f['date']) if lo <= _day(f['date']) <= hi else None
            if got and reason_for(rec['filings'], f['date'])[0] == 'bankrupt':
                out[f['date']] = (f['date'], f['form'], got, 'bankrupt', f'8-K 1.03 {day}')
                break
    if listed:
        return list(out.values())
    hits = [(f, security_at(cands, f['date'])) for f in f25]
    f, got = next(((f, g) for f, g in reversed(hits) if g), (None, None))
    if f is None:
        f = f25[-1] if f25 else max((f for f in rec['filings'] if f['form'].startswith('15-')),
                                    key=lambda f: f['date'], default=None)
        got = security_at(cands, f['date']) if f else None
    left, form = (f['date'], f['form']) if f else ('', '')
    if left not in out:
        reason, why = reason_for(rec['filings'], left)
        if reason == 'bankrupt' and any(why.endswith(e[4][-10:]) for e in out.values()):
            return list(out.values())       # the same bankruptcy, already recorded
        out[left] = (left, form, got, reason, why)
    return list(out.values())


def identify(rec, by_word, by_symbol, listed=False):
    dates = [f['date'] for f in rec['filings'] if f['form'].startswith(('10-K', '10-Q'))]
    rows = []
    for left, form, got, reason, why in departures(rec, candidates(rec, by_word, by_symbol), listed):
        rank, s = got or (None, None)
        rows.append({
            'cik': rec['cik'], 'name': rec['name'], 'ticker': s['symbol'] if s else '',
            'cusip': s['cusip'] if s else '',
            'match': ('ticker', 'name', 'name+ticker')[rank] if s else '', 'exit_date': left,
            'last_trade': s['last_day'].isoformat() if s else '',
            'last_price': s['price'] if s else '', 'reason': reason,
            'evidence': '; '.join(x for x in (form, why) if x), 'relisted': int(listed),
            'sic': rec['sic'], 'sector': sector_for(rec['sic']),
            'first_filing': min(dates, default=''), 'last_filing': max(dates, default='')})
    return rows


def one_owner(rows):
    """Clear the security on all but its best claim: a holding company and its
    subsidiaries often share a name, and only one of them had the stock."""
    strength = {'name+ticker': 2, 'name': 1, 'ticker': 0}
    claims = defaultdict(list)
    for r in rows:
        if r['cusip']:
            claims[r['cusip'], r['ticker']].append(r)
    for rs in claims.values():
        rs.sort(key=lambda r: (strength[r['match']], r['evidence'].startswith('25'),
                               -abs((_day(r['exit_date']) - _day(r['last_trade'])).days)), reverse=True)
        for r in rs[1:]:
            r.update(ticker='', cusip='', match='shared', last_trade='', last_price='')
    return rows


def cmd_facts(a):
    """Cache companyfacts for every departure that has a ticker."""
    from data.sec_xbrl_client import SECXBRLClient
    email, throttle = _sec()
    with open(os.path.join(a.dir, 'identity.csv'), encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['cusip'] and r['sic'] not in NOT_COMPANIES
                and r['exit_date'] >= '2011-06-30']
    ciks = {f"CIK{r['cik']}": r['cik'] for r in rows}
    client = SECXBRLClient(ciks, {f"CIK{r['cik']}": r['name'] for r in rows}, email=email,
                           throttle=throttle, facts_cache=os.path.join(a.dir, 'sec_facts'))
    got = 0
    for i, key in enumerate(ciks, 1):
        try:
            got += bool(client.fetch_company_facts(key))
        except Exception as e:      # one bad filer never ends the sweep
            print(f'  {key}: {type(e).__name__}: {e}', file=sys.stderr, flush=True)
        client._cache.pop(key, None)
        if i % 500 == 0:
            print(f'  {i}/{len(ciks)}, {got} with XBRL', flush=True)
    print(f'{len(ciks)} companies, {got} with XBRL facts')


def _records(folder):
    for fn in sorted(os.listdir(folder)):
        if fn.endswith('.json.gz'):
            with gzip.open(os.path.join(folder, fn), 'rt', encoding='utf-8') as f:
                yield json.load(f)


def cmd_build(a):
    import pandas as pd
    by_word, by_symbol = index_securities(securities(
        pd.read_parquet(os.path.join(a.dir, 'fails.parquet'))))
    rows = one_owner([row for listed in (False, True) if os.path.isdir(_folder(a, listed))
                      for rec in _records(_folder(a, listed))
                      for row in identify(rec, by_word, by_symbol, listed)])
    path = os.path.join(a.dir, 'identity.csv')
    with open(path + '.tmp', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + '.tmp', path)
    report(pd.DataFrame(rows))
    print(f'wrote {path}')


NOT_COMPANIES = ('6189', '6221', '6770')   # asset-backed trusts, commodity pools, blank checks


def report(df):
    """Exchange departures (Form 25) of operating companies by exit year."""
    n = len(df)
    df = df[df['evidence'].str.startswith('25') & ~df['sic'].isin(NOT_COMPANIES)
            & (df['exit_date'] >= '2010') & (df['match'] != 'shared')]
    why = ('bankrupt', 'acquired', 'other')
    print(f'{n} departures; {len(df)} from an exchange since 2010 by operating companies')
    print('year  exits  matched   rate  ' + '  '.join(f'{r:>8s} {"rate":>5s}' for r in why))
    for y, g in [*df.groupby(df['exit_date'].str[:4]), ('all ', df)]:
        cells = []
        for r in why:
            x = g[g.reason == r]
            cells.append(f"{len(x):8d} {(x.ticker != '').mean() if len(x) else 0:5.0%}")
        hit = g.ticker != ''
        print(f'{y}  {len(g):5d}  {hit.sum():7d}  {hit.mean():5.0%}  ' + '  '.join(cells))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('command', choices=('submissions', 'fails', 'build', 'facts'))
    ap.add_argument('--dir', default=os.path.join(fd.ROOT, 'output', 'delisted'))
    ap.add_argument('--issuers', default=fd.ISSUERS)
    ap.add_argument('--years', type=int, nargs=2, default=[2010, date.today().year],
                    metavar=('FIRST', 'LAST'))
    a = ap.parse_args(argv)
    os.makedirs(a.dir, exist_ok=True)
    {'submissions': cmd_submissions, 'fails': cmd_fails, 'build': cmd_build,
     'facts': cmd_facts}[a.command](a)


if __name__ == '__main__':
    main()
