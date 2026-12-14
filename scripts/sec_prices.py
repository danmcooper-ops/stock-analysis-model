"""Daily closes for companies no price vendor keeps, from SEC files alone.

The fails-to-deliver files print the previous day's closing price next to each
security with a failed delivery. That is not every day (about half of them for
a listed stock), but it is most weeks, and it covers the companies that later
went bankrupt better than the rest. What the files lack is rebuilt here:

  close date   the trading day before the settlement date
  splits       a jump between two prices close to a whole split ratio, kept
               only when the filed share count moves by the same ratio
  dividends    per-share amounts declared, from the filer's XBRL facts, dated
               to the quarter's end (the filing has no ex-date); a drop that
               matches a filed payout is that payout (find_payouts)
  bad prints   a price 3x away from both neighbours is dropped, and so is
               everything before a 20x step up that is no split

The output has the columns and adjustment of a Yahoo parquet (Close adjusted
for later splits and dividends, plus Dividends and Stock Splits), so the
backtest reads it unchanged. No volume: the files have none.

Steps:
  fetch     every priced row of every file -> <dir>/fails_daily/
  validate  build listed companies the same way and compare with Yahoo
  build     one parquet per departure in identity.csv -> <dir>/prices/, and
            departures.csv for historical_backtest.py --departures

Usage:
  python scripts/sec_prices.py fetch
  python scripts/sec_prices.py validate --sample 300
  python scripts/sec_prices.py build
"""
import argparse
import csv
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

SPLIT_RATIOS = (1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 35, 40, 50,
                60, 75, 80, 100, 125, 150, 200, 250, 300, 500)
# Ratios under 1.5 are left out: a bad day plus a share sale looks the same,
# and on listed companies they were wrong some 300 times for every few right.
PRICE_TOLERANCE = 0.12      # a split day also carries an ordinary move
SHARE_TOLERANCE = 0.10      # and the count some issuance
REVERSE_TOLERANCE = 0.20    # a reverse split day often a large one
MAX_GAP_DAYS = 20           # between the prices either side of a split
SPIKE = 3.0
PLACEHOLDER = 20.0          # a step this large that no split explains is not trading
MAX_DIVIDEND = 0.5          # of the price; above it the filing has its units wrong
PAYOUT_MIN_SHARE = 0.25     # of the price: a drop this large may be cash paid out
PAYOUT_MIN = 1.0            # dollars a share; under it a match is too easily luck
PAYOUT_TOLERANCE = 0.12     # the day also carries an ordinary move
DIVIDEND_TAGS = ('CommonStockDividendsPerShareDeclared', 'CommonStockDividendsPerShareCashPaid',
                 'DistributionMadeToLimitedPartnerDistributionsPaidPerUnit',
                 'DistributionMadeToLimitedPartnerDistributionsDeclaredPerUnit')
CASH_DIVIDEND_TAGS = ('PaymentsOfDividendsCommonStock', 'PaymentsOfDividends')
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


def drop_placeholders(s, splits):
    """*s* from its last unexplained step up of PLACEHOLDER times or more.

    Around a listing, a merger or a bankruptcy exit the files carry a cent or
    two for shares not yet trading (Avangrid: $0.01, then $36), and the shares
    before a bankruptcy exit are another security. One such step makes a year
    of momentum and volatility meaningless."""
    v = s.to_numpy()
    up = [i for i in range(1, len(v)) if v[i] >= PLACEHOLDER * v[i - 1] and s.index[i] not in splits]
    return s.iloc[up[-1]:] if up else s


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

    A forward split needs the filed counts to move too: a price that falls with
    no count to explain it stays a loss. A reverse split always brings a new
    CUSIP, so without one a jump up is a jump, whatever the counts did (an
    exchange of shares in bankruptcy moves them as well)."""
    out = {}
    idx, v = s.index, s.to_numpy()
    for i in range(1, len(v)):
        jump = v[i - 1] / v[i]
        big = max(jump, 1 / jump)
        if big < 1.35 or (idx[i] - idx[i - 1]).days > MAX_GAP_DAYS:
            continue
        reverse = jump < .6 and any(abs((idx[i] - d).days) <= 10 for d in new_cusip)
        if jump < 1 and not reverse:
            continue
        near = sorted((r for r in SPLIT_RATIOS
                       if abs(big / r - 1) <= (REVERSE_TOLERANCE if reverse else PRICE_TOLERANCE)),
                      key=lambda r: abs(big / r - 1))
        factors = [r if jump > 1 else 1 / r for r in near]
        sure = [f for f in factors if shares_moved(counts, idx[i - 1], idx[i], f)]
        if sure or (reverse and factors):
            out[idx[i]] = (sure or factors)[0]
    return out


def _by_period(facts, tag):
    """``({quarter end: value}, {year end: value})``, first filed value each."""
    q, y = {}, {}
    units = ((facts.get('facts') or {}).get('us-gaap') or {}).get(tag, {}).get('units', {})
    for es in units.values():
        for e in sorted(es, key=lambda e: e.get('filed') or '', reverse=True):
            if e.get('val') is None or e['val'] < 0 or not e.get('start'):
                continue
            end = pd.Timestamp(e['end'])
            days = (end - pd.Timestamp(e['start'])).days
            if 80 <= days <= 100:
                q[end] = float(e['val'])
            elif 350 <= days <= 380:
                y[end] = float(e['val'])
    return q, y


def filed_dividends(facts):
    """Dividends per share by quarter end.

    Quarters come from the first tag that has them. A year's total less its
    known quarters is spread over the missing ones: most filers never state a
    fourth quarter. A year with no per-share figure at all uses the cash paid
    over the average share count."""
    q, y = {}, {}
    for tag in DIVIDEND_TAGS:
        a, b = _by_period(facts, tag)
        q, y = {**a, **q}, {**b, **y}
    shares = _by_period(facts, 'WeightedAverageNumberOfSharesOutstandingBasic')[1]
    for tag in CASH_DIVIDEND_TAGS:
        for end, cash in _by_period(facts, tag)[1].items():
            if end not in y and shares.get(end) and not any(
                    abs((end - k).days) < 300 for k in q):
                y[end] = cash / shares[end]
    for end, total in y.items():
        slots = [end - pd.DateOffset(months=m) for m in (0, 3, 6, 9)]
        known = [[k for k in q if abs((k - x).days) <= 20] for x in slots]
        open_ = [x for x, k in zip(slots, known, strict=True) if not k]
        rest = total - sum(q[k[0]] for k in known if k)
        if open_ and rest > 0.02 * total:
            q.update({pd.Timestamp(x): rest / len(open_) for x in open_})
    paid = {k: v for k, v in q.items() if v > 0}
    return pd.Series(list(paid.values()), dtype=float, index=pd.DatetimeIndex(list(paid))).sort_index()


def _ordinary(a, b, v, spans):
    """Whether *v*, paid over *a*..*b*, is a run of regular payments: in March
    2020 a pipeline partnership's year of them equalled its one-day crash.
    True when a part of the period paid less and none paid it all, or when a
    year within two of it paid at least half as much."""
    if (b - a).days <= 100:
        return False
    parts = [w for x, y, w in spans if a <= x and y <= b and (y - x).days <= 100]
    if parts and max(parts) < 0.8 * v:
        return True
    return any((y - x).days > 300 and 300 < abs((y - b).days) < 800 and w >= 0.5 * v
               for x, y, w in spans)


def filed_payouts(facts):
    """``[(first day, last day, dollars a share)]`` for every distribution in
    the filing, as stated per share or as cash over the filed share count."""
    out = []
    gaap = (facts.get('facts') or {}).get('us-gaap') or {}
    counts = list(filed_counts(facts).values())

    def entries(tags, unit):
        for tag in tags:
            es = [e for e in gaap.get(tag, {}).get('units', {}).get(unit, [])
                  if e.get('val') and e['val'] > 0 and e.get('filed')]
            spans = [(pd.Timestamp(e.get('start') or e['end']), pd.Timestamp(e['end']), float(e['val']))
                     for e in es]
            first = {}          # a year-to-date total repeats what an earlier period paid
            for e in es:
                first[e['val']] = min(first.get(e['val'], e['end']), e['end'])
            for e, (a, b, v) in zip(es, spans, strict=True):
                if e['end'] == first[e['val']] and not _ordinary(a, b, v, spans):
                    yield a, b, v
    # Per-share figures are often dated to the declaration, weeks before.
    for a, b, v in entries(DIVIDEND_TAGS, 'USD/shares'):
        out.append((a - pd.Timedelta(days=45), b + pd.Timedelta(days=45), v))
    for a, b, v in entries((*CASH_DIVIDEND_TAGS, 'PaymentsOfCapitalDistribution'), 'USD'):
        for s in counts:
            near = s[(s.index >= a - pd.Timedelta(days=200)) & (s.index <= b + pd.Timedelta(days=100))]
            out += [(a, b + pd.Timedelta(days=15), v / n) for n in set(near)]
    return out


def find_payouts(s, facts, splits):
    """``{date: dollars a share}``: large drops that are cash handed to
    holders, not losses.

    A company winding up pays out most of its price in one day (HLSS: $16.61
    of $17.18), which MAX_DIVIDEND would reject as a filing in the wrong
    units. The price confirms it here: the drop and the filed amount agree."""
    out, filed = {}, None
    v = s.to_numpy()
    for i in range(1, len(v)):
        drop, day = v[i - 1] - v[i], s.index[i]
        if (drop < max(PAYOUT_MIN, PAYOUT_MIN_SHARE * v[i - 1]) or day in splits
                or (day - s.index[i - 1]).days > MAX_GAP_DAYS):
            continue
        filed = filed_payouts(facts) if filed is None else filed
        fits = [p for a, b, p in filed if a <= day <= b and p < v[i - 1]
                and abs(p / drop - 1) <= PAYOUT_TOLERANCE]
        if fits:
            out[day] = min(fits, key=lambda p: abs(p / drop - 1))
    return out


def _same_payout(days, share):
    """Whether a filed dividend is a payout already counted: at its quarter's
    end, or spread evenly over its year's two to four open quarters."""
    return (days <= 100 and abs(share - 1) <= 0.15) or (
        days <= 400 and any(abs(share - 1 / k) <= 0.02 for k in (2, 3, 4)))


def drop_last_cents(raw):
    """*raw* without a final price at a twentieth or less of the one before: an
    acquired company's shares marked to cents after the deal (Sterling
    Bancshares, $7.70 then $0.05 on its last day)."""
    return raw.iloc[:-1] if len(raw) > 1 and raw.iloc[-1] * PLACEHOLDER <= raw.iloc[-2] else raw


def build_series(raw, facts, sessions, new_cusip=()):
    """A Yahoo-shaped frame from raw prices by settlement day, or None."""
    s = drop_spikes(to_close_dates(raw.sort_index(), sessions))
    if len(s) < 2:
        return None
    splits = find_splits(s, filed_counts(facts), new_cusip)
    s = drop_placeholders(s, splits)
    if len(s) < 2:
        return None
    splits = {d: f for d, f in splits.items() if d > s.index[0]}
    div = pd.Series(0.0, index=s.index)
    payouts = find_payouts(s, facts, splits)
    for d, v in payouts.items():
        div[d] = v
    for d, v in filed_dividends(facts).items():
        if any(_same_payout(abs((d - p).days), v / paid) for p, paid in payouts.items()):
            continue
        i = s.index.searchsorted(d)
        if 0 < i < len(s) and (s.index[i] - d).days <= 15 and v < MAX_DIVIDEND * s.iloc[i - 1]:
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
# Departures
# ---------------------------------------------------------------------------

FILL_SESSIONS = 5           # a price stands in for this many sessions without one
MIN_PRICES = 60
OTC_DAYS = 60               # how soon after the last exchange price the stub must trade
HALTED_PRICE = 10.0         # a bankrupt stock last seen this high never reopened on the exchange
MAX_NAME_GAP = 120          # days a match on the name alone may have gone without a price


def chain(last, cands, floor=None, slack=45):
    """The securities *last* followed on from, oldest first: a reverse split or
    a rename issues a new CUSIP, which starts as the old one stops. *floor* is
    the day an earlier departure ended, when the old shares were wiped out."""
    out, pool = [last], [s for _r, s in cands if s is not last]
    while True:
        cur = out[0]
        prev = [s for s in pool if s['first_day'] < cur['first_day'] and s not in out
                and abs((s['last_day'] - cur['first_day']).days) <= slack
                and (floor is None or s['last_day'] > floor + pd.Timedelta(days=10))]
        if not prev:
            return out
        out.insert(0, max(prev, key=lambda s: (s['symbol'] == cur['symbol'], s['months'])))


def fill_sessions(df, sessions, until):
    """*df* on every session, a price standing for up to FILL_SESSIONS after it.

    Volatility is measured close to close; with the gaps left in, a week's move
    would count as a day's."""
    span = sessions[(sessions >= df.index[0]) & (sessions <= until)]
    out = df.reindex(span)
    out['Close'] = out['Close'].ffill(limit=FILL_SESSIONS)
    out[['Dividends', 'Stock Splits']] = out[['Dividends', 'Stock Splits']].fillna(0.0)
    return out[out['Close'].notna()].rename_axis('Date')


def delisting_return(raw, after):
    """What the first price off the exchange was worth against the last on it,
    or None. *after* is the same CUSIP's later prices, whatever the symbol."""
    late = after[(after.index > raw.index[-1])
                 & (after.index <= raw.index[-1] + pd.Timedelta(days=OTC_DAYS))]
    return float(late.iloc[0] / raw.iloc[-1] - 1) if len(late) else None


def cmd_build(a):
    sessions = _sessions(a.prices_dir)
    out = os.path.join(a.dir, 'prices')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(a.dir, 'identity.csv'), encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['cusip'] and r['sic'] not in di.NOT_COMPANIES
                and r['exit_date'] >= '2011-06-30']
    by_cik = {}
    for r in sorted(rows, key=lambda r: r['exit_date']):
        by_cik.setdefault(r['cik'], []).append(r)
    secs = di.securities(pd.read_parquet(os.path.join(a.dir, 'fails.parquet')))
    by_word, by_symbol = di.index_securities(secs)
    key_of = {(s['cusip'], s['symbol']): s for s in secs}
    by_cusip = {}
    for s in secs:
        by_cusip.setdefault(s['cusip'], []).append(s)
    plans, pairs = [], set()
    for cik, rs in by_cik.items():
        folder = 'submissions_listed' if rs[0]['relisted'] == '1' else 'submissions'
        with gzip.open(os.path.join(a.dir, folder, f'{cik}.json.gz'), 'rt', encoding='utf-8') as f:
            cands = di.candidates(json.load(f), by_word, by_symbol)
        floor = None
        for r in rs:
            last = key_of[r['cusip'], r['ticker']]
            links = chain(last, cands, floor)
            plans.append((r, links, floor))
            pairs |= {(s['cusip'], s['symbol']) for s in links}
            pairs |= {(s['cusip'], s['symbol']) for s in by_cusip[r['cusip']]}
            floor = di._day(r['exit_date'])
    print(f'{len(plans)} departures, {len(pairs)} securities', flush=True)
    daily = load_daily(os.path.join(a.dir, 'fails_daily'), pairs)
    done, why = [], {}
    for r, links, floor in plans:
        left = pd.Timestamp(r['exit_date'])
        parts = [daily[s['cusip'], s['symbol']] for s in links if (s['cusip'], s['symbol']) in daily]
        facts = os.path.join(a.dir, 'sec_facts', f"{r['cik']}.json.gz")
        if not parts or not os.path.exists(facts):
            why['no prices' if not parts else 'no XBRL facts'] = why.get(
                'no prices' if not parts else 'no XBRL facts', 0) + 1
            continue
        raw = pd.concat(parts).sort_index()
        raw = raw[~raw.index.duplicated(keep='last')]
        # A settlement day prices the session before it; two days of grace.
        raw = raw[raw.index <= left + pd.Timedelta(days=4)]
        if r['reason'] == 'acquired':
            raw = drop_last_cents(raw)
        if floor is not None:
            raw = raw[raw.index > pd.Timestamp(floor)]
        df = build_series(raw, _facts(facts), sessions, [p.index[0] for p in parts[1:]]) \
            if len(raw) >= MIN_PRICES else None
        if r['match'] == 'name' and (left - raw.index[-1]).days > MAX_NAME_GAP:
            why['last price too old for a name match'] = why.get(
                'last price too old for a name match', 0) + 1
            continue
        if df is None or len(df) < MIN_PRICES:
            why['under 60 prices'] = why.get('under 60 prices', 0) + 1
            continue
        stub = [daily[s['cusip'], s['symbol']] for s in by_cusip[r['cusip']]
                if s['symbol'] != r['ticker'] and (s['cusip'], s['symbol']) in daily]
        otc = delisting_return(raw, pd.concat(stub).sort_index()) if stub else None
        if otc is None and raw.iloc[-1] >= HALTED_PRICE:
            otc = -1.0          # SVB: last priced at $106, never again
        key = f"CIK{r['cik']}-{r['exit_date'].replace('-', '')}"
        df = fill_sessions(df, sessions, min(left, df.index[-1] + pd.Timedelta(days=7)))
        df.to_parquet(os.path.join(out, f'{key}.parquet'))
        done.append({'key': key, **{k: r[k] for k in (
            'cik', 'ticker', 'name', 'sector', 'sic', 'reason', 'relisted', 'exit_date')},
            'last_date': df.index[-1].date().isoformat(), 'last_close': round(float(raw.iloc[-1]), 4),
            'delist_return': '' if otc is None or r['reason'] != 'bankrupt' else round(otc, 4)})
    # The benchmark sits beside them: a departure's proceeds ride it.
    pd.read_parquet(os.path.join(a.prices_dir, 'SPY.parquet')).to_parquet(os.path.join(out, 'SPY.parquet'))
    path = os.path.join(a.dir, 'departures.csv')
    with open(path + '.tmp', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(done[0]))
        w.writeheader()
        w.writerows(done)
    os.replace(path + '.tmp', path)
    d = pd.DataFrame(done)
    print(f'{len(d)} priced, {why}; by reason {d.reason.value_counts().to_dict()}')
    x = pd.to_numeric(d.delist_return, errors='coerce').dropna()
    x = x[x > -1]
    print(f'bankruptcies with a price after delisting: {len(x)}, return quartiles '
          f'{x.quantile([.25, .5, .75]).round(2).tolist()}')


def _sessions(prices_dir):
    spy = pd.read_parquet(os.path.join(prices_dir, 'SPY.parquet'), columns=['Close'])
    return pd.DatetimeIndex(pd.to_datetime(spy.index).tz_localize(None)).sort_values()


# ---------------------------------------------------------------------------
# Validation against Yahoo
# ---------------------------------------------------------------------------

def _facts(path):
    with gzip.open(path) as f:
        return json.load(f)


def cmd_validate(a):
    """The same build for companies still listed, where Yahoo has the answer."""
    with open(a.issuers, encoding='utf-8') as f:
        cik = {r['ticker']: r['cik'].zfill(10) for r in csv.DictReader(f)}
    sessions = _sessions(a.prices_dir)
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
        facts = _facts(os.path.join(a.facts_dir, f'{cik[t]}.json.gz'))
        if not any(e.get('form') == '10-K' for c in facts['facts'].get('us-gaap', {}).values()
                   for es in c['units'].values() for e in es):
            continue        # the backtest rebuilds 10-K filers only
        df = build_series(raw, facts, sessions,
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
    ap.add_argument('command', choices=('fetch', 'validate', 'build'))
    ap.add_argument('--dir', default=os.path.join(fd.ROOT, 'output', 'delisted'))
    ap.add_argument('--issuers', default=fd.ISSUERS)
    ap.add_argument('--prices-dir', default='output/prices')
    ap.add_argument('--facts-dir', default='data/cache/sec_facts')
    ap.add_argument('--sample', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    {'fetch': cmd_fetch, 'validate': cmd_validate, 'build': cmd_build}[a.command](a)


if __name__ == '__main__':
    main()
