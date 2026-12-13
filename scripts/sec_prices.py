"""Daily closes for companies no price vendor keeps, from SEC files alone.

The fails-to-deliver files print the previous day's closing price next to each
security with a failed delivery. That is not every day (about half of them for
a listed stock), but it is most weeks, and it covers the companies that later
went bankrupt better than the rest. What the files lack is rebuilt here:

  close date   the trading day before the settlement date
  splits       a jump between two prices close to a whole split ratio, kept
               only when the filed share count moves by the same ratio
  dividends    per-share amounts declared, from the filer's XBRL facts, dated
               to the quarter's end (the filing has no ex-date)
  bad prints   a price 3x away from both neighbours is dropped

The output has the columns and adjustment of a Yahoo parquet (Close adjusted
for later splits and dividends, plus Dividends and Stock Splits), so the
backtest reads it unchanged. No volume: the files have none.

Steps:
  fetch     every priced row of every file -> <dir>/fails_daily/
  validate  build listed companies the same way and compare with Yahoo

Usage:
  python scripts/sec_prices.py fetch
  python scripts/sec_prices.py validate --sample 300
"""
import argparse
import gzip
import io
import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import delisted_identity as di  # noqa: E402
from scripts import fetch_delisted as fd  # noqa: E402

SPLIT_RATIOS = (1.25, 4 / 3, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 15, 16, 20, 25, 30, 35, 40, 50,
                60, 75, 80, 100)
PRICE_TOLERANCE = 0.12      # a split day also carries an ordinary move
SHARE_TOLERANCE = 0.15      # and the count some issuance
SPIKE = 3.0
DIVIDEND_TAGS = ('CommonStockDividendsPerShareDeclared', 'CommonStockDividendsPerShareCashPaid')
SHARE_TAGS = (('dei', 'EntityCommonStockSharesOutstanding'),
              ('us-gaap', 'CommonStockSharesOutstanding'),
              ('us-gaap', 'WeightedAverageNumberOfSharesOutstandingBasic'))


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

def read_daily(text):
    """Every priced row: ``[(cusip, symbol, settlement day, price)]``."""
    out = []
    for line in text.splitlines()[1:]:
        p = line.split('|')
        if len(p) == 6 and p[2]:
            try:
                price = float(p[5])
            except ValueError:
                continue
            if price > 0:
                out.append((p[1], p[2], p[0], price))
    return out


def cmd_fetch(a):
    email, throttle = di._sec()
    page = di._fetch(di.FAILS_PAGE, email, throttle).decode('utf-8', 'replace')
    links = sorted(set(re.findall(r'href="([^"]*cnsfails(\d{6}[ab])[^"]*\.zip)"', page)),
                   key=lambda x: x[1])
    out = os.path.join(a.dir, 'fails_daily')
    os.makedirs(out, exist_ok=True)
    for href, half in links:
        path = os.path.join(out, f'{half}.parquet')
        if half < di.FAILS_START or os.path.exists(path):
            continue
        body = di._fetch(href if href.startswith('http') else 'https://www.sec.gov' + href,
                         email, throttle)
        if body is None:
            print(f'  missing {href}', flush=True)
            continue
        z = zipfile.ZipFile(io.BytesIO(body))
        df = pd.DataFrame(read_daily(z.read(z.namelist()[0]).decode('latin-1')),
                          columns=['cusip', 'symbol', 'day', 'price'])
        for c in ('cusip', 'symbol', 'day'):
            df[c] = df[c].astype('category')
        df.to_parquet(path + '.tmp')
        os.replace(path + '.tmp', path)
    print(f'{len(os.listdir(out))} files')


def load_daily(folder, pairs):
    """``{(cusip, symbol): Series of price by settlement day}`` for *pairs*."""
    import duckdb
    want = pd.DataFrame(sorted(set(pairs)), columns=['cusip', 'symbol'])     # noqa: F841 (SQL)
    df = duckdb.sql(
        f"""SELECT f.cusip::VARCHAR AS cusip, f.symbol::VARCHAR AS symbol, f.day::VARCHAR AS day,
                   max(f.price) AS price
            FROM read_parquet('{folder.replace("'", "''")}/*.parquet') f
            JOIN want w ON f.cusip::VARCHAR = w.cusip AND f.symbol::VARCHAR = w.symbol
            GROUP BY 1, 2, 3 ORDER BY 3""").df()
    return {k: pd.Series(g['price'].to_numpy(), index=pd.to_datetime(g['day']))
            for k, g in df.groupby(['cusip', 'symbol'])}


# ---------------------------------------------------------------------------
# Building one series
# ---------------------------------------------------------------------------

def to_close_dates(s, sessions):
    """Move each price from its settlement day to the session before it."""
    i = sessions.searchsorted(s.index, side='left') - 1
    ok = i >= 0
    out = pd.Series(s.to_numpy()[ok], index=sessions[i[ok]])
    return out[~out.index.duplicated(keep='last')]


def drop_spikes(s, ratio=SPIKE):
    v = s.to_numpy()
    if len(v) < 3:
        return s
    up, down = v[1:-1] / v[:-2], v[1:-1] / v[2:]
    bad = ((up > ratio) & (down > ratio)) | ((up < 1 / ratio) & (down < 1 / ratio))
    return s[np.concatenate([[True], ~bad, [True]])]


def filed_counts(facts):
    """``{tag: Series of share counts by period end}``, first filed value each
    (a later filing restates old counts for a split since)."""
    out = {}
    for tax, tag in SHARE_TAGS:
        best = {}
        for es in ((facts.get('facts') or {}).get(tax, {}).get(tag, {}).get('units', {})).values():
            for e in es:
                if e.get('val') and e['val'] > 0 and e.get('filed'):
                    if e['end'] not in best or e['filed'] < best[e['end']][0]:
                        best[e['end']] = (e['filed'], float(e['val']))
        if len(best) > 1:
            s = pd.Series({pd.Timestamp(k): v for k, (_, v) in best.items()}).sort_index()
            out[tag] = s
    return out


def shares_moved(counts, before, after, factor):
    """Whether a filed count changed by *factor* across (before, after): True,
    False when the counts say otherwise, None when none brackets the jump."""
    seen = None
    for s in counts.values():
        a = s[(s.index <= before) & (s.index > before - pd.Timedelta(days=200))]
        b = s[(s.index >= after) & (s.index < after + pd.Timedelta(days=200))]
        if len(a) and len(b):
            # The first count after may still be pre-split on an old cover.
            got = [v / a.iloc[-1] / factor for v in b.iloc[:2]]
            if any(abs(g - 1) <= SHARE_TOLERANCE for g in got):
                return True
            seen = False
    return seen


def find_splits(s, counts, new_cusip=()):
    """``{date: factor}``: 2.0 for a 2-for-1, 0.1 for a 1-for-10.

    Needs the filed counts to agree. Without counts to ask, a jump is believed
    only where the CUSIP changed too, which a reverse split forces."""
    out = {}
    idx, v = s.index, s.to_numpy()
    for i in range(1, len(v)):
        jump = v[i - 1] / v[i]
        big = max(jump, 1 / jump)
        if big < 1.18 or (idx[i] - idx[i - 1]).days > 60:
            continue
        near = sorted((r for r in SPLIT_RATIOS if abs(big / r - 1) <= PRICE_TOLERANCE),
                      key=lambda r: abs(big / r - 1))
        reissued = any(abs((idx[i] - d).days) <= 10 for d in new_cusip)
        for r in near:
            factor = r if jump > 1 else 1 / r
            moved = shares_moved(counts, idx[i - 1], idx[i], factor)
            if moved or (moved is None and r >= 2 and reissued):
                out[idx[i]] = factor
                break
    return out


def filed_dividends(facts):
    """Dividends per share by quarter end. A fiscal year reported only as a
    total (no Q4 figure) gives its fourth quarter by subtraction."""
    for tag in DIVIDEND_TAGS:
        q, y = {}, {}
        for es in (((facts.get('facts') or {}).get('us-gaap') or {}).get(tag, {})
                   .get('units', {})).values():
            for e in sorted(es, key=lambda e: e.get('filed') or '', reverse=True):
                if e.get('val') is None or e['val'] < 0 or not e.get('start'):
                    continue
                days = (pd.Timestamp(e['end']) - pd.Timestamp(e['start'])).days
                if 80 <= days <= 100:
                    q[e['end']] = float(e['val'])       # earliest filed wins
                elif 350 <= days <= 380:
                    y[e['end']] = float(e['val'])
        for end, total in y.items():
            t = pd.Timestamp(end)
            own = [v for k, v in q.items() if t - pd.Timedelta(days=300) < pd.Timestamp(k) < t]
            if end not in q and len(own) == 3 and total > sum(own):
                q[end] = total - sum(own)
            elif end not in q and not own:
                q[end] = total
        if q:
            s = pd.Series({pd.Timestamp(k): v for k, v in q.items() if v > 0}, dtype=float)
            return s.sort_index()
    return pd.Series(dtype=float)


def build_series(raw, facts, sessions, new_cusip=()):
    """A Yahoo-shaped frame from raw prices by settlement day, or None."""
    s = drop_spikes(to_close_dates(raw.sort_index(), sessions))
    if len(s) < 2:
        return None
    splits = find_splits(s, filed_counts(facts), new_cusip)
    div = pd.Series(0.0, index=s.index)
    for d, v in filed_dividends(facts).items():
        i = s.index.searchsorted(d)
        if 0 < i < len(s) and (s.index[i] - d).days <= 15:
            div.iloc[i] += v
    df = pd.DataFrame({'Close': s, 'Dividends': div, 'Stock Splits': 0.0})
    close, dv, f = s.to_numpy().copy(), div.to_numpy().copy(), 1.0
    for i in range(len(s) - 1, -1, -1):
        traded = s.iloc[i]
        close[i], dv[i] = traded * f, dv[i]
        if dv[i] > 0 and i > 0 and s.iloc[i - 1] > dv[i]:
            base = s.iloc[i - 1] / splits.get(s.index[i], 1.0)
            f *= max(0.0, 1 - dv[i] / base) or 1.0
        f /= splits.get(s.index[i], 1.0)
    later = np.ones(len(s))         # dividends in today's share basis, as Yahoo has them
    k = 1.0
    for i in range(len(s) - 1, -1, -1):
        later[i] = k
        k /= splits.get(s.index[i], 1.0)
    df['Close'], df['Dividends'] = close, dv * later
    for d, factor in splits.items():
        df.loc[d, 'Stock Splits'] = factor
    df.index.name = 'Date'
    return df


# ---------------------------------------------------------------------------
# Validation against Yahoo
# ---------------------------------------------------------------------------

def _facts(path):
    with gzip.open(path) as f:
        return json.load(f)


def cmd_validate(a):
    """The same build for companies still listed, where Yahoo has the answer."""
    import csv
    with open(a.issuers, encoding='utf-8') as f:
        cik = {r['ticker']: r['cik'].zfill(10) for r in csv.DictReader(f)}
    sessions = pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(
        os.path.join(a.prices_dir, 'SPY.parquet'), columns=['Close']).index).tz_localize(None))
    month = pd.read_parquet(os.path.join(a.dir, 'fails.parquet'))
    secs = di.securities(month)
    by = {}
    for s in secs:
        by.setdefault(s['symbol'], []).append(s)
    names = sorted(t for t in cik if t in by
                   and os.path.exists(os.path.join(a.prices_dir, f'{t}.parquet'))
                   and os.path.exists(os.path.join(a.facts_dir, f'{cik[t]}.json.gz')))
    pick = list(np.random.default_rng(a.seed).permutation(names)[:a.sample])
    daily = load_daily(os.path.join(a.dir, 'fails_daily'),
                       [(s['cusip'], t) for t in pick for s in by[t]])
    res, split_rows = [], []
    for t in pick:
        y = pd.read_parquet(os.path.join(a.prices_dir, f'{t}.parquet')).sort_index()
        y.index = pd.to_datetime(y.index).tz_localize(None)
        y = y[y['Close'] > 0]
        # Same company only: the newest CUSIP and those whose name shares its first word.
        ss = sorted(by[t], key=lambda s: s['last'])
        word = di.name_key(ss[-1]['name'])[:1]
        ss = [s for s in ss if di.name_key(s['name'])[:1] == word and (s['cusip'], t) in daily]
        if not ss or len(y) < 300:
            continue
        raw = pd.concat([daily[s['cusip'], t] for s in ss]).sort_index()
        raw = raw[~raw.index.duplicated(keep='last')]
        raw = raw[raw.index > y.index[0]]
        if len(raw) < 60:
            continue
        df = build_series(raw, _facts(os.path.join(a.facts_dir, f'{cik[t]}.json.gz')), sessions,
                          [daily[s['cusip'], t].index[0] for s in ss[1:]])
        for h in (30, 90, 365):
            for d in pd.date_range('2011-06-30', '2025-10-31', freq='6ME'):
                got = [_ret(x['Close'], d, h) for x in (df, y)]
                if None not in got:
                    res.append((t, d, h, *got))
        ys = y.get('Stock Splits', pd.Series(dtype=float)).fillna(0)
        ys = ys[(ys > 0) & (ys != 1) & (ys.index > df.index[0]) & (ys.index <= df.index[-1])]
        mine = df['Stock Splits'][df['Stock Splits'] > 0]
        split_rows.append((t, len(ys), sum(
            any(abs((d - m).days) <= 12 and abs(f / g - 1) < .05 for m, g in mine.items())
            for d, f in ys.items()), sum(
            not any(abs((d - m).days) <= 12 and abs(f / g - 1) < .05 for m, g in ys.items())
            for d, f in mine.items())))
    r = pd.DataFrame(res, columns=['ticker', 'date', 'h', 'sec', 'yahoo'])
    r['err'] = r.sec - r.yahoo
    print(f'{r.ticker.nunique()} listed companies')
    for h, g in r.groupby('h'):
        e = g.err.abs()
        print(f'{h:4d}d  n={len(g):5d}  rank corr {g.sec.corr(g.yahoo, method="spearman"):.3f}  '
              f'median |err| {e.median():.2%}  p90 {e.quantile(.9):.2%}  over 20 pts {(e > .2).mean():.1%}  '
              f'mean err {g.err.clip(-1, 1).mean():+.2%}')
    k = pd.DataFrame(split_rows, columns=['t', 'yahoo', 'found', 'extra'])
    print(f'splits: Yahoo {k.yahoo.sum()}, found {k.found.sum()}, not in Yahoo {k.extra.sum()}')
    r.to_parquet(os.path.join(a.dir, 'sec_price_validation.parquet'))


def _ret(close, d, h, gap=10):
    """Return from the last close by *d* to the last by *d* + *h* days."""
    out = []
    for t in (d, d + pd.Timedelta(days=h)):
        i = close.index.searchsorted(t, side='right') - 1
        if i < 0 or (t - close.index[i]).days > gap:
            return None
        out.append(close.iloc[i])
    return out[1] / out[0] - 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('command', choices=('fetch', 'validate'))
    ap.add_argument('--dir', default=os.path.join(fd.ROOT, 'output', 'delisted'))
    ap.add_argument('--issuers', default=fd.ISSUERS)
    ap.add_argument('--prices-dir', default='output/prices')
    ap.add_argument('--facts-dir', default='data/cache/sec_facts')
    ap.add_argument('--sample', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    {'fetch': cmd_fetch, 'validate': cmd_validate}[a.command](a)


if __name__ == '__main__':
    main()
