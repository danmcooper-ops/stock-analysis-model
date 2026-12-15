# data/xbrl_store.py
"""The line-item store: every company's statements as standard line items,
annual and quarterly, with every value each filing gave.

Plan: ~/.claude/plans (2026-12-14), "15-year XBRL line-item store". Phase 1
builds it from the companyfacts blobs already on disk; nothing here touches
the network.

One companyfacts blob becomes three tables:

``facts``         one row per (item, period, filing): every vintage. A value
                  restated later is a second row with a later ``filed``, so a
                  backtest can read what was public on a date and a screen
                  the latest figure.
``items``         one row per (item, fiscal period): the latest value, the
                  first value filed, and whether they differ. Quarters are
                  discrete: 10-Q cash flows are year-to-date, so Q2 = 6M − Q1,
                  Q3 = 9M − 6M and Q4 = FY − 9M where SEC gives no 3-month
                  figure, flagged ``derived``.
``checks``        one row per (fiscal year, check): whether the statements
                  agree with themselves (``CHECKS``).

Reading rules, shared with ``SECXBRLClient`` where it has one:

* tags come from ``models/line_items.py``; the first tag with a value for a
  period wins, and fallback tags (``SECXBRLClient._FALLBACK_TAGS``) only fill
  periods no primary tag covers, and never with a negative value;
* a concept is read from US-GAAP, or from IFRS when US-GAAP has none of it;
* money is read in the filer's reporting currency
  (``SECXBRLClient.reporting_currency``), never converted here;
* periods are keyed on their own start and end dates. ``fy``/``fp`` name the
  *filing's* year, so a 10-K's prior-year comparative carries the newest fy;
  a fiscal year's label is the fy of the earliest annual filing that carried
  it, as ``SECXBRLClient._extract_annual_values`` labels it;
* a missing value stays missing, never zero.
"""
import collections
import gzip
import json
import math
from datetime import date

from data.sec_xbrl_client import SECXBRLClient
from models.line_items import (IFRS_TAGS, PER_SHARE_CONCEPTS, SHARE_CONCEPTS,
                               STORE_EXTRA_TAGS, US_GAAP_TAGS)

ANNUAL_FORMS = ('10-K', '20-F', '40-F', '10-KT')
PERIODIC_FORMS = ANNUAL_FORMS + ('10-Q', '10-QT')

# Duration in days → months, the only lengths kept. Anything else (a 4-month
# stub, a 2-year cumulative) is not a fiscal period.
_DURATIONS = ((80, 100, 3), (170, 190, 6), (260, 285, 9), (340, 400, 12))

# Concepts whose fiscal years anchor the calendar: a flow's annual period
# is its fiscal year by construction (SECXBRLClient._FY_END_ANCHORS).
_ANCHORS = ('net_income', 'revenue', 'operating_cash_flow', 'operating_income',
            'pretax_income')

# Each item's tag lists: (us-gaap, ifrs-full).
ITEMS = {c: (US_GAAP_TAGS.get(c, []), IFRS_TAGS.get(c, []))
         for c in list(US_GAAP_TAGS) + [c for c in IFRS_TAGS if c not in US_GAAP_TAGS]}
for _c, _tags in STORE_EXTRA_TAGS.items():
    ITEMS[_c] = (_tags, [])

_FALLBACK = SECXBRLClient._FALLBACK_TAGS
_TIE_MAX = SECXBRLClient._TIE_BREAK_MAX
_client = SECXBRLClient({}, {})


def load_blob(path):
    """A companyfacts blob from a .json.gz (or .json) file."""
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def _d(s):
    try:
        return date.fromisoformat(s)
    except (TypeError, ValueError):
        return None


def _months(start, end):
    if start is None:
        return 0
    days = (end - start).days
    for lo, hi, m in _DURATIONS:
        if lo <= days <= hi:
            return m
    return None


def _unit_for(concept, ccy, units):
    """The unit key to read *concept* in, given the units a tag carries."""
    if concept in SHARE_CONCEPTS:
        return 'shares' if 'shares' in units else None
    if concept in PER_SHARE_CONCEPTS:
        for u in (f'{ccy}/shares', 'USD/shares'):
            if u in units:
                return u
        return None
    return ccy if ccy in units else None


def extract_facts(blob):
    """Every vintage of every item in *blob*: a list of dicts (``facts``).

    Per item, the taxonomy is US-GAAP when any of its US-GAAP tags is there,
    else IFRS. Within it, per (period, filing) the first tag in list order
    wins; fallback tags only fill periods no primary tag has.
    """
    facts = (blob or {}).get('facts') or {}
    ccy = _client.reporting_currency(blob)
    out = []
    for concept, (gaap_tags, ifrs_tags) in ITEMS.items():
        for taxonomy, tags in (('us-gaap', gaap_tags), ('ifrs-full', ifrs_tags)):
            ns = facts.get(taxonomy) or {}
            if not any(t in ns for t in tags):
                continue
            chosen = {}            # (start, end, accn) -> row
            primary_periods = set()
            for tag in tags:
                node = ns.get(tag)
                if not node:
                    continue
                fallback = tag in _FALLBACK
                units = node.get('units') or {}
                unit = _unit_for(concept, ccy, units)
                if unit is None:
                    continue
                for e in units[unit]:
                    form = (e.get('form') or '').replace('/A', '')
                    if form not in PERIODIC_FORMS:
                        continue
                    val, end = e.get('val'), _d(e.get('end'))
                    if val is None or end is None:
                        continue
                    start = _d(e.get('start'))
                    months = _months(start, end)
                    if months is None:
                        continue
                    period = (start, end)
                    if fallback and (period in primary_periods or val < 0):
                        continue
                    key = (start, end, e.get('accn'))
                    if key in chosen:
                        # Revenue: one filing can tag a total and a slice of
                        # it (or a zero) under different aliases; the total
                        # is the largest (SECXBRLClient._TIE_BREAK_MAX).
                        if not (concept in _TIE_MAX and val > chosen[key]['value']):
                            continue
                    if not fallback:
                        primary_periods.add(period)
                    chosen[key] = {
                        'item': concept, 'tag': tag, 'taxonomy': taxonomy,
                        'unit': unit, 'start': start, 'end': end,
                        'months': months, 'value': float(val),
                        'form': e.get('form'), 'accn': e.get('accn'),
                        'filed': _d(e.get('filed')), 'fy': e.get('fy'),
                        'fp': e.get('fp'),
                    }
            out.extend(chosen.values())
            break                  # US-GAAP found it: IFRS is not read
    return out, ccy


def _versions(rows):
    """Latest and first-filed (value, filed, tag) of one period's vintages."""
    rows = sorted(rows, key=lambda r: (r['filed'] or date.min, r['accn'] or ''))
    first, last = rows[0], rows[-1]
    return last, first


def fiscal_years(facts):
    """``[(label, start, end)]``: the filer's fiscal years, oldest first.

    From the 12-month periods of the anchor items in annual filings. The
    label is the fy of the earliest annual filing carrying the period, when
    that fy is the end's year or the one before (Jan/Feb year ends), else
    the end's year. Two periods with one label keep the later, as the
    nightly extractor does.
    """
    first_fy = {}
    for r in facts:
        if (r['item'] in _ANCHORS and r['months'] == 12
                and (r['form'] or '').replace('/A', '') in ANNUAL_FORMS):
            key = (r['start'], r['end'])
            filed = r['filed'] or date.max
            prev = first_fy.get(key)
            if prev is None or filed < prev[0]:
                first_fy[key] = (filed, r['fy'])
    by_label = {}
    for (start, end), (_filed, fy) in first_fy.items():
        label = fy if fy in (end.year, end.year - 1) else end.year
        prev = by_label.get(label)
        if prev is None or end > prev[1]:
            by_label[label] = (start, end)
    years = sorted(((lab, s, e) for lab, (s, e) in by_label.items()), key=lambda x: x[2])
    # Overlapping periods (a fiscal-year change, a 10-KT) keep the later one.
    out = []
    for y in years:
        if out and y[1] < out[-1][2] - _days(20):
            if y[0] == out[-1][0] + 1:
                out.append(y)       # the periods overlap but are a year apart
            continue
        out.append(y)
    return out


def _days(n):
    from datetime import timedelta
    return timedelta(days=n)


def _near(a, b, tol=7):
    return a is not None and b is not None and abs((a - b).days) <= tol


def build_items(facts, cik, ccy):
    """Fiscal-period rows (``items``) from one company's facts."""
    years = fiscal_years(facts)
    if not years:
        return []
    by_item = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in facts:
        by_item[r['item']][(r['start'], r['end'], r['months'])].append(r)

    out = []
    for item, periods in by_item.items():
        latest = {k: _versions(v) for k, v in periods.items()}
        instant = all(k[2] == 0 for k in latest)
        for label, fs, fe in years:
            if instant:
                rows = _instant_rows(latest, fs, fe)
            else:
                rows = _flow_rows(latest, fs, fe)
            for fp, (ps, pe, last_v, first_v, last_r, first_r, derived) in rows.items():
                restated = (not math.isclose(last_v, first_v, rel_tol=1e-6, abs_tol=0.5))
                out.append({
                    'cik': cik, 'item': item, 'fiscal_year': label, 'fp': fp,
                    'period_start': ps, 'period_end': pe, 'value': last_v,
                    'first_value': first_v, 'first_filed': first_r['filed'],
                    'last_filed': last_r['filed'], 'restated': restated,
                    'source_tag': last_r['tag'], 'derived': derived,
                    'unit': last_r['unit'],
                })
    return out


def _instant_rows(latest, fs, fe):
    """Balance-sheet values at the year end and each quarter end."""
    ends = {k[1]: v for k, v in latest.items()}
    out = {}
    hit = _pick(ends, fe)
    if hit:
        last, first = hit
        out['FY'] = (None, last['end'], last['value'], first['value'], last, first, False)
    # Quarter ends: roughly 3, 6 and 9 months after the year start.
    for q, offset in (('Q1', 91), ('Q2', 182), ('Q3', 273)):
        hit = _pick(ends, fs + _days(offset - 1), tol=12)
        if hit:
            last, first = hit
            out[q] = (None, last['end'], last['value'], first['value'], last, first, False)
    if 'FY' in out:
        out['Q4'] = out['FY']
    return out


def _pick(by_end, target, tol=7):
    best = None
    for end, v in by_end.items():
        if _near(end, target, tol) and (best is None or abs((end - target).days)
                                         < abs((best[0] - target).days)):
            best = (end, v)
    return best[1] if best else None


def _flow_rows(latest, fs, fe):
    """The fiscal year and its four discrete quarters for a flow item."""
    def get(months, end_target, tol=12):
        hits = [(k, v) for k, v in latest.items()
                if k[2] == months and _near(k[1], end_target, tol)
                and (months == 3 or _near(k[0], fs, 7))]
        if not hits:
            return None
        hits.sort(key=lambda kv: abs((kv[0][1] - end_target).days))
        return hits[0]

    out = {}
    fy = get(12, fe, tol=7)
    if fy:
        (s, e, _m), (last, first) = fy
        out['FY'] = (s, e, last['value'], first['value'], last, first, False)

    # Quarter q ends about 3q months after the year starts.
    disc = {}       # q -> (start, end, last_v, first_v, last_r, first_r, derived)
    cum = {}        # q -> the year-to-date figure through quarter q
    for q in (1, 2, 3):
        target = fs + _days(round(91.3 * q) - 1)
        hit = get(3, target)
        if hit and _near(hit[0][0], target - _days(90), 14):
            (s, e, _m), (last, first) = hit
            disc[q] = (s, e, last['value'], first['value'], last, first, False)
        if q > 1:
            hit = get(3 * q, target)
            if hit:
                (s, e, _m), (last, first) = hit
                cum[q] = (s, e, last['value'], first['value'], last, first)
    if 1 in disc:
        cum[1] = disc[1][:6]

    # Discrete from year-to-date where no 3-month figure was filed.
    for q in (2, 3):
        if q not in disc and q in cum and (q - 1) in cum:
            c, p = cum[q], cum[q - 1]
            disc[q] = (p[1], c[1], c[2] - p[2], c[3] - p[3],
                       _later(c[4], p[4]), _later(c[5], p[5]), True)
    if 3 not in cum and all(q in disc for q in (1, 2, 3)):
        ys = [disc[q] for q in (1, 2, 3)]
        cum[3] = (fs, ys[2][1], sum(y[2] for y in ys), sum(y[3] for y in ys),
                  _latest_of(y[4] for y in ys), _latest_of(y[5] for y in ys))

    q4 = get(3, fe, tol=7)
    if q4 and _near(q4[0][0], fe - _days(90), 14):
        (s, e, _m), (last, first) = q4
        disc[4] = (s, e, last['value'], first['value'], last, first, False)
    elif 'FY' in out and 3 in cum:
        f, c = out['FY'], cum[3]
        disc[4] = (c[1], f[1], f[2] - c[2], f[3] - c[3],
                   _later(f[4], c[4]), _later(f[5], c[5]), True)

    for q, row in disc.items():
        out[f'Q{q}'] = row
    return out


def _later(a, b):
    return a if (a['filed'] or date.min) >= (b['filed'] or date.min) else b


def _latest_of(rows):
    rows = list(rows)
    best = rows[0]
    for r in rows[1:]:
        best = _later(r, best)
    return best


# --- checks -------------------------------------------------------------

def _fy_values(items):
    v = collections.defaultdict(dict)
    for r in items:
        if r['fp'] == 'FY':
            v[r['fiscal_year']][r['item']] = r['value']
    return v


def _rel_miss(a, b):
    scale = max(abs(a), abs(b), 1.0)
    return abs(a - b) / scale


def run_checks(items, cik):
    """Whether one company's statements agree with themselves.

    Each check is pass / fail / na per fiscal year, with ``miss`` the
    relative size of the gap. Tolerances are loose on purpose: they find
    tagging errors, not rounding.
    """
    fy = _fy_values(items)
    out = []

    def add(year, check, status, miss=None):
        out.append({'cik': cik, 'fiscal_year': year, 'check': check,
                    'status': status, 'miss': miss})

    years = sorted(fy)
    for y in years:
        v = fy[y]
        # Assets = liabilities + equity (or the filer's own total line).
        rhs = v.get('liab_and_equity')
        if rhs is None and v.get('total_liabilities') is not None:
            eq = v.get('equity_incl_nci', v.get('total_equity'))
            if eq is not None:
                rhs = v['total_liabilities'] + eq
        if v.get('total_assets') is not None and rhs is not None:
            m = _rel_miss(v['total_assets'], rhs)
            add(y, 'balance_sheet', 'pass' if m <= 0.005 else 'fail', m)
        else:
            add(y, 'balance_sheet', 'na')
        # Gross profit = revenue − cost of revenue.
        if all(v.get(k) is not None for k in ('gross_profit', 'revenue', 'cost_of_revenue')):
            m = _rel_miss(v['gross_profit'], v['revenue'] - v['cost_of_revenue'])
            add(y, 'gross_profit', 'pass' if m <= 0.01 else 'fail', m)
        else:
            add(y, 'gross_profit', 'na')
        # Diluted EPS × diluted shares ≈ net income (preferred dividends and
        # two-class EPS explain small misses, so 10%).
        ni, eps, sh = v.get('net_income'), v.get('eps_diluted'), v.get('wavg_diluted')
        if ni is not None and eps is not None and sh and abs(eps) >= 0.05:
            m = _rel_miss(ni, eps * sh)
            add(y, 'eps', 'pass' if m <= 0.10 else 'fail', m)
        else:
            add(y, 'eps', 'na')
        # Cash roll: last year's cash + net change (+ FX) = this year's cash.
        # Since 2018 the cash-flow statement rolls cash including restricted
        # cash, so that line is used when both years have it.
        prev = fy.get(y - 1, {})
        key = ('cash_restricted' if v.get('cash_restricted') is not None
               and prev.get('cash_restricted') is not None else 'cash')
        if all(x is not None for x in (prev.get(key), v.get(key), v.get('net_change_cash'))):
            m = _rel_miss(v[key], prev[key] + v['net_change_cash'] + (v.get('fx_effect_cash') or 0))
            add(y, 'cash_roll', 'pass' if m <= 0.01 else 'fail', m)
        else:
            add(y, 'cash_roll', 'na')
        # A ten-fold jump in revenue or assets is a scale error more often
        # than a business.
        jumps = [abs(v[k] / prev[k]) for k in ('revenue', 'total_assets')
                 if v.get(k) and prev.get(k)]
        if jumps:
            worst = max(max(j, 1 / j) if j else math.inf for j in jumps)
            add(y, 'jump', 'fail' if worst > 10 else 'pass', worst)
        else:
            add(y, 'jump', 'na')

    # Quarters: reported quarters must add up to the year; a derived Q4
    # revenue below zero means a quarter was mis-tagged.
    q = collections.defaultdict(dict)
    for r in items:
        if r['item'] == 'revenue' and r['fp'] != 'FY':
            q[r['fiscal_year']][r['fp']] = r
    for y in years:
        qs = q.get(y, {})
        rev = fy[y].get('revenue')
        if rev is None or len(qs) < 4:
            add(y, 'quarters', 'na')
            continue
        if qs['Q4']['derived']:
            add(y, 'quarters', 'fail' if qs['Q4']['value'] < 0 else 'pass',
                None if qs['Q4']['value'] >= 0 else -qs['Q4']['value'] / max(abs(rev), 1))
        else:
            m = _rel_miss(rev, sum(qs[k]['value'] for k in ('Q1', 'Q2', 'Q3', 'Q4')))
            add(y, 'quarters', 'pass' if m <= 0.01 else 'fail', m)

    # A year missing inside a series is a gap, never a zero.
    for item in ('revenue', 'net_income', 'total_assets', 'operating_cash_flow'):
        have = [y for y in years if fy[y].get(item) is not None]
        if not have:
            continue
        for y in years:
            if have[0] < y < have[-1] and fy[y].get(item) is None:
                add(y, f'gap_{item}', 'fail')
    return out


CHECKS = ('balance_sheet', 'gross_profit', 'eps', 'cash_roll', 'jump', 'quarters',
          'gap_revenue', 'gap_net_income', 'gap_total_assets', 'gap_operating_cash_flow')


def template_for(blob, facts, sic=None):
    """industrial / bank / insurer / reit / shell / ifrs: which items apply.

    A lender is a finance SIC (60xx-61xx), or a 6xxx SIC that tags net
    interest income, or with no SIC known, the tag alone. The tag alone is
    not enough where a SIC is known: plenty of industrials tag their net
    interest *cost* under it. Shells are blank-check companies (SIC 6770),
    which have no revenue to cover.
    """
    gaap_rows = [r for r in facts if r['item'] in ('revenue', 'net_income', 'total_assets')]
    if gaap_rows and all(r['taxonomy'] == 'ifrs-full' for r in gaap_rows):
        return 'ifrs'
    s = str(sic or '')
    if s == '6770':
        return 'shell'
    if s == '6798':
        return 'reit'
    if s[:3] in ('631', '632', '633', '635', '636', '639', '641'):
        return 'insurer'
    nii = SECXBRLClient._reports_net_interest_income(blob)
    if s[:2] in ('60', '61') or (nii and (not s or s.startswith('6'))):
        return 'bank'
    return 'industrial'


def _combine(items, cik):
    """Items built from others, per fiscal period, as the nightly reads them.

    ``total_debt``: noncurrent long-term debt + the current-debt total; else
    noncurrent + current maturities + short-term borrowings; else total
    long-term debt + short-term borrowings
    (``SECXBRLClient._resolve_total_debt_annual``). A period none resolves is
    left out: unknown debt is not zero debt.
    ``fcf``: operating cash flow − capital spending (capex is filed as a
    positive outflow).
    """
    by = collections.defaultdict(dict)
    for r in items:
        by[(r['fiscal_year'], r['fp'])][r['item']] = r
    out = []
    for (year, fp), v in by.items():
        def val(k, v=v):
            return v[k]['value'] if k in v else None

        def first(k, v=v):
            return v[k]['first_value'] if k in v else None

        def debt(get):
            nc, cur, total = get('ltd_noncurrent'), get('debt_current_total'), get('ltd_total')
            if nc is not None:
                if cur is not None:
                    return nc + cur
                return nc + (get('ltd_current') or 0) + (get('st_borrowings') or 0)
            if total is not None:
                return total + (get('st_borrowings') or 0)
            return None

        made = {}
        d = debt(val)
        if d is not None:
            parts = [k for k in ('ltd_noncurrent', 'debt_current_total', 'ltd_total',
                                 'ltd_current', 'st_borrowings') if k in v]
            made['total_debt'] = (d, debt(first), parts)
        if 'operating_cash_flow' in v and 'capex' in v:
            made['fcf'] = (val('operating_cash_flow') - val('capex'),
                           first('operating_cash_flow') - first('capex'),
                           ['operating_cash_flow', 'capex'])
        for item, (value, first_value, parts) in made.items():
            src = [v[k] for k in parts]
            base = src[0]
            out.append({
                'cik': cik, 'item': item, 'fiscal_year': year, 'fp': fp,
                'period_start': base['period_start'], 'period_end': base['period_end'],
                'value': value, 'first_value': first_value,
                'first_filed': max(r['first_filed'] for r in src if r['first_filed']),
                'last_filed': max(r['last_filed'] for r in src if r['last_filed']),
                'restated': any(r['restated'] for r in src),
                'source_tag': '+'.join(parts), 'derived': True, 'unit': base['unit'],
            })
    return out


def process(blob, cik, sic=None):
    """``(facts, items, checks, company)`` for one companyfacts blob."""
    facts, ccy = extract_facts(blob)
    for r in facts:
        r['cik'] = cik
    items = build_items(facts, cik, ccy)
    items += _combine(items, cik)
    checks = run_checks(items, cik)
    fys = [r['fiscal_year'] for r in items if r['fp'] == 'FY']
    company = {
        'cik': cik, 'name': (blob or {}).get('entityName'), 'currency': ccy,
        'template': template_for(blob, facts, sic), 'sic': sic,
        'first_fy': min(fys) if fys else None, 'last_fy': max(fys) if fys else None,
        'n_facts': len(facts),
    }
    return facts, items, checks, company


# --- reading the store --------------------------------------------------

# The edgar_history series name of each item, where it is not
# '<item>_history' (SECXBRLClient.fetch_historical_financials's names).
_HISTORY_NAMES = {'net_income': 'earnings_history',
                  'operating_cash_flow': 'operating_cf_history',
                  'ltd_noncurrent': 'debt_noncurrent_history',
                  'debt_current_total': 'debt_current_history'}


def history_name(item):
    return _HISTORY_NAMES.get(item, f'{item}_history')


def edgar_histories(store_dir, status=None, as_filed=False):
    """One row per company in the backtests' shape, from the store's items.

    ``{ticker: 'CIK<cik>', cik, name, delisted, edgar_history}``, the shape
    scripts/fetch_delisted.py wrote to histories.jsonl, so
    scripts/growth_hindcast.py reads it unchanged. ``edgar_history`` holds
    each item's fiscal-year series keyed by year string, plus ``fy_ends``,
    ``reporting_currency`` and ``years_available``. ``status`` is 'listed'
    or 'departed' (None: both); ``as_filed`` takes each year's value as
    first filed instead of the latest.
    """
    import os

    import duckdb
    con = duckdb.connect()
    items = os.path.join(store_dir, 'items', '*', '*.parquet')
    cos = os.path.join(store_dir, 'companies', '*', '*.parquet')
    where = '' if status is None else f"WHERE status = '{status}'"
    meta = {r[0]: r[1:] for r in con.execute(
        f"SELECT cik, name, status, currency, tickers FROM read_parquet('{cos}', hive_partitioning=0) {where}"
    ).fetchall()}
    col = 'first_value' if as_filed else 'value'
    hist = collections.defaultdict(lambda: collections.defaultdict(dict))
    ends = collections.defaultdict(dict)
    for cik, item, year, v, end in con.execute(f"""
            SELECT cik, item, fiscal_year, {col}, period_end
            FROM read_parquet('{items}', hive_partitioning=0) WHERE fp = 'FY'""").fetchall():
        if cik not in meta:
            continue
        hist[cik][history_name(item)][str(year)] = v
        ends[cik].setdefault(str(year), str(end))
    out = []
    for cik, (name, st, ccy, tickers) in meta.items():
        eh = {k: dict(sorted(v.items())) for k, v in hist.get(cik, {}).items()}
        if not eh:
            continue
        eh['fy_ends'] = dict(sorted(ends[cik].items()))
        eh['reporting_currency'] = ccy
        eh['years_available'] = max(len(v) for k, v in eh.items() if k.endswith('_history'))
        out.append({'ticker': f'CIK{cik:010d}', 'cik': f'{cik:010d}', 'name': name,
                    'tickers': tickers, 'sector': None, 'delisted': st == 'departed',
                    'edgar_history': eh})
    return out


# --- the Screener's Statements columns ------------------------------------

# Latest fiscal year amounts: (column key, item, flow?). Flows convert to
# USD at the fiscal year's average rate, balance-sheet items at its closing
# rate (data/fx_store.py), as data/fx_convert.py translates statements.
SCREENER_AMOUNTS = (
    ('st_revenue', 'revenue', True), ('st_gross_profit', 'gross_profit', True),
    ('st_operating_income', 'operating_income', True), ('st_net_income', 'net_income', True),
    ('st_ocf', 'operating_cash_flow', True), ('st_capex', 'capex', True),
    ('st_fcf', 'fcf', True), ('st_cash', 'cash', False),
    ('st_total_assets', 'total_assets', False), ('st_total_debt', 'total_debt', False),
    ('st_equity', 'total_equity', False),
)
SCREENER_KEYS = tuple(k for k, _i, _f in SCREENER_AMOUNTS) + (
    'st_shares', 'st_fy', 'st_years', 'st_rev_growth_yrs', 'st_fcf_pos_yrs',
    'st_first_fcf_pos', 'st_shares_chg_10y', 'st_rev_cagr_15y', 'st_op_margin_chg_5y')
_SCREENER_ITEMS = tuple(i for _k, i, _f in SCREENER_AMOUNTS) + (
    'shares_outstanding', 'wavg_diluted')


def _run_length(fy, ok):
    """Consecutive years ending at *fy* for which ok(year) holds; a missing
    year ends the run."""
    n = 0
    while ok(fy - n):
        n += 1
    return n


def screener_fields(store_dir, ciks, fx=None, splits=None):
    """``{cik: {column: value}}``: the Statements columns for *ciks*.

    Amounts are the latest fiscal year's, in USD (None where the currency
    has no rate); the multi-year measures are in the filer's own currency,
    so they need none. A company with no fiscal year in the store is left
    out.

    Share counts are filed as they stood, so a split in between reads as
    dilution (Apple's 2020 4:1, +172% over ten years). ``splits`` gives
    ``{cik: [(date, ratio), ...]}`` (data/splits.split_events_from_prices);
    the old count, as first filed, is scaled by every split after its date.
    A company without split data gets no 10-year share change rather than
    a wrong one when its count jumped by a split-like multiple.
    """
    import os

    import duckdb
    ciks = sorted({int(c) for c in ciks})
    if not ciks:
        return {}
    con = duckdb.connect()
    items = os.path.join(store_dir, 'items', '*', '*.parquet')
    con.execute('CREATE TEMP TABLE want (cik INTEGER)')
    con.executemany('INSERT INTO want VALUES (?)', [(c,) for c in ciks])
    names = ','.join(f"'{i}'" for i in _SCREENER_ITEMS)
    data = collections.defaultdict(lambda: collections.defaultdict(dict))
    first = collections.defaultdict(dict)
    period = {}
    for cik, item, year, v, v0, ps, pe, unit in con.execute(f"""
            SELECT i.cik, item, fiscal_year, value, first_value, period_start, period_end, unit
            FROM read_parquet('{items}', hive_partitioning=0) i JOIN want USING (cik)
            WHERE fp = 'FY' AND item IN ({names})""").fetchall():
        data[cik][item][year] = v
        if item in ('shares_outstanding', 'wavg_diluted'):
            first[(cik, item)][year] = (v0, pe)
        if item in ('revenue', 'net_income', 'operating_cash_flow'):
            period.setdefault((cik, year), (ps, pe, unit))
    if fx is None:
        from data.fx_store import FXStore
        fx = FXStore()
    out = {}
    for cik, d in data.items():
        years = sorted({y for s in d.values() for y in s})
        if not years:
            continue
        fy = years[-1]
        ps, pe, unit = period.get((cik, fy), (None, None, 'USD'))
        ccy = unit if unit and len(unit) == 3 and unit.isalpha() else 'USD'
        row = {'st_fy': fy, 'st_years': len(years)}
        flow_rate = close_rate = 1.0
        if ccy != 'USD':
            flow_rate = fx.avg_rate(ccy, ps, pe) if ps and pe else None
            close_rate = fx.rate(ccy, pe) if pe else None
        for key, item, flow in SCREENER_AMOUNTS:
            v = d.get(item, {}).get(fy)
            rate = flow_rate if flow else close_rate
            if v is not None and rate is not None:
                row[key] = v * rate
        share_item = 'shares_outstanding' if d.get('shares_outstanding') else 'wavg_diluted'
        shares = d.get(share_item) or {}
        if shares.get(fy):
            row['st_shares'] = shares[fy]
        old = first.get((cik, share_item), {}).get(fy - 10)
        new_end = first.get((cik, share_item), {}).get(fy, (None, None))[1]
        if old and old[0] and shares.get(fy) and new_end:
            events = (splits or {}).get(cik)
            factor = 1.0
            for when, ratio in events or ():
                if old[1] < when <= new_end:
                    factor *= ratio
            chg = shares[fy] / (old[0] * factor) - 1
            # No split data and a jump of 1.8x or more (or a fall below
            # 0.55x): more likely an unseen split than ten years of issuance.
            if events is not None or 1 / 1.8 < chg + 1 < 1.8:
                row['st_shares_chg_10y'] = chg
        rev, fcf, oi = d.get('revenue', {}), d.get('fcf', {}), d.get('operating_income', {})
        if fy in rev:
            row['st_rev_growth_yrs'] = _run_length(
                fy, lambda y, r=rev: y in r and y - 1 in r and r[y] > r[y - 1])
            start = next((y for y in range(fy - 15, fy - 9) if rev.get(y, 0) > 0), None)
            if start is not None and rev[fy] > 0:
                row['st_rev_cagr_15y'] = (rev[fy] / rev[start]) ** (1 / (fy - start)) - 1
            if rev.get(fy) and rev.get(fy - 5) and fy in oi and fy - 5 in oi \
                    and rev[fy] > 0 and rev[fy - 5] > 0:
                row['st_op_margin_chg_5y'] = oi[fy] / rev[fy] - oi[fy - 5] / rev[fy - 5]
        if fy in fcf:
            run = _run_length(fy, lambda y, f=fcf: f.get(y, 0) > 0)
            row['st_fcf_pos_yrs'] = run
            if run:
                row['st_first_fcf_pos'] = fy - run + 1
        out[cik] = row
    return out
