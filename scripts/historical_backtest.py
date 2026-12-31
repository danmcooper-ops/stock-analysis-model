"""Historical gate backtest: rebuild the model's rows for past month-ends from
what was public then, and measure whether each gate ranked later returns.

The live backtest (backtest.py measure) starts in July 2026, a handful of
independent periods. This one goes back to 2011 by running the pipeline's own
Phase-2 analysis, post-processing and scoring on point-in-time inputs:

  statements   SEC companyfacts, only entries whose ``filed`` date is on or
               before the date, through SECXBRLClient's own extraction. A
               value restated later is therefore not seen early.
  prices       the price parquet cut at the date, with the dividend and split
               adjustments of later events undone, so price, shares and
               dividends are all in that day's share basis
  shares       the newest filed count, restated for splits since, and scaled
               where companyfacts cannot see every share class (share_scale)
  rates        the 10-year Treasury that day (FRED DGS10)

Not rebuilt: analyst forecasts (the DCF grows on history alone), insider
ownership and Form 4 buying (both gates are left out), the macro overlay
(neutral), Yahoo's fallback debt (a year that pays interest but reports no debt
is unknown, and what rests on it is left out: unknown_debt_years). Sector and
industry are today's.

Limits: 10-K filers only, and by default companies listed today only, so
failures are missing. --departures adds the companies that have left the
exchange since (scripts/delisted_identity.py, scripts/sec_prices.py): each is
in every month it traded, under a key of its own, and its return runs through
the day it left. Use a separate --out; sector medians move with the universe,
so the months are rebuilt whole, not topped up.

Samples: dates before HOLDOUT_START are for exploring. The holdout is refused
without --holdout, and each look is logged in meta.json: reading it while
still choosing gates would spend it.

Usage:
  python scripts/historical_backtest.py build                # monthly, resumes
  python scripts/historical_backtest.py validate             # against a snapshot
  python scripts/historical_backtest.py report               # explore sample
  python scripts/historical_backtest.py report --holdout
"""
import argparse
import contextlib
import csv
import gzip
import io
import json
import logging
import multiprocessing
import os
import pickle
import shutil
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import (  # noqa: E402
    ERP,
    EV_EBITDA_OUTLIER_MAX,
    EXIT_MULT_DEFAULT_EV_EBITDA,
    EXIT_MULT_MAX,
    EXIT_MULT_MIN,
    MC_WACC_SIGMA,
    MIN_SECTOR_STOCKS,
    SCORE_WEIGHT_GROWTH,
    SCORE_WEIGHT_MOAT,
    SCORE_WEIGHT_OWNERSHIP,
    SCORE_WEIGHT_QUALITY,
    SCORE_WEIGHT_VALUATION,
    SEC_CIK_PREDECESSORS,
    _get_sector_config,
)
from scripts.scoring import GATES, _gate_applicable, _gate_stale, _score_key  # noqa: E402

logger = logging.getLogger(__name__)

START = '2011-06-30'
FULL_SCORE_START = '2016-06-30'   # most history-based gates resolve from here
HOLDOUT_START = '2022-01-01'
HORIZONS = (30, 90, 365)
MCAP_MIN = 3e8                    # the nightly run's --mcap-min
MAX_FILING_AGE_DAYS = 550         # newest annual report older than this: gone dark
MAX_SHARE_AGE_DAYS = 500
SHARE_TOLERANCE = 0.10
MIN_CALIBRATION_GAP_DAYS = 60
MIN_ROWS = 200                    # rows with a value before a month counts
MIN_COVERAGE = 0.50               # and their share of the rows the gate applies to
NOT_REBUILT = ('Ownership: Insider Own', 'Ownership: Insider Buying')
REBUILT = [g for g in GATES if g.name not in NOT_REBUILT]
CATEGORY_WEIGHTS = {
    'Valuation': SCORE_WEIGHT_VALUATION, 'Quality': SCORE_WEIGHT_QUALITY,
    'Moat': SCORE_WEIGHT_MOAT, 'Growth': SCORE_WEIGHT_GROWTH,
    'Ownership': SCORE_WEIGHT_OWNERSHIP}
FACTORS = ('mcap', 'beta_adjusted', 'realized_vol', 'momentum_12_1')
ANNUAL_FORMS = ('10-K', '10-KT', '20-F', '40-F')


# ---------------------------------------------------------------------------
# Point-in-time inputs
# ---------------------------------------------------------------------------

def facts_as_of(facts, as_of):
    """*facts* with every entry filed after *as_of* (YYYY-MM-DD) removed.
    An entry with no filing date is dropped: nothing says it was public."""
    out = {}
    for tax, concepts in (facts.get('facts') or {}).items():
        kept = {}
        for concept, body in concepts.items():
            units = {u: e for u, e in
                     ((u, [x for x in es if x.get('filed') and x['filed'] <= as_of])
                      for u, es in (body.get('units') or {}).items()) if e}
            if units:
                kept[concept] = {**body, 'units': units}
        out[tax] = kept
    return {**facts, 'facts': out}


def newest_annual_report(facts):
    """``(filed, form)`` of the newest annual report, or ``('', '')``."""
    best = ('', '')
    for concept in ('Assets', 'NetIncomeLoss', 'ProfitLoss', 'StockholdersEquity'):
        for concepts in facts['facts'].values():
            for entries in (concepts.get(concept) or {}).get('units', {}).values():
                for e in entries:
                    form = (e.get('form') or '').split('/')[0]
                    if form in ANNUAL_FORMS:
                        best = max(best, (e['filed'], form))
    return best


def prices_as_of(df, as_of):
    """``(frame, price)`` in the share basis of *as_of*, or None.

    The parquets are adjusted for every split and dividend up to today. Later
    splits are multiplied back out, and the close is rescaled so the last bar
    is the price that traded; the series before it stays total-return adjusted
    as of that day, which is what Yahoo would have served then."""
    from scripts.valuation_backtest import raw_closes
    df = df.sort_index()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[np.isfinite(df['Close']) & (df['Close'] > 0)].copy()
    for c in ('Dividends', 'Stock Splits'):
        if c not in df:
            df[c] = 0.0
    df[['Dividends', 'Stock Splits']] = df[['Dividends', 'Stock Splits']].fillna(0.0)
    raw = raw_closes(df)
    ts = pd.Timestamp(as_of)
    cut = df[df.index <= ts].copy()
    if len(cut) < 60 or (ts - cut.index[-1]).days > 7:
        return None
    later = df.loc[df.index > ts, 'Stock Splits']
    split = float(later[later > 0].prod()) if (later > 0).any() else 1.0
    price = float(raw[cut.index[-1]]) * split
    cut['Raw'] = raw[cut.index] * split
    cut['Close'] *= price / cut['Close'].iloc[-1]
    cut['Dividends'] *= split
    if 'Volume' in cut:
        cut['Volume'] /= split
    return cut, price


def _split_factor(splits, since):
    """Share splits since a date. A spin-off's price factor is in the same
    column and moves no share count."""
    from data.splits import is_split_ratio
    s = splits[(splits.index > pd.Timestamp(since)) & (splits > 0)]
    s = s[[is_split_ratio(v) for v in s]]
    return float(s.prod()) if len(s) else 1.0


def share_counts(facts, history, splits, as_of):
    """``{source: count}`` in the basis of *as_of*, freshest per source: the
    filing cover ('cover'), the balance sheet ('balance') and the income
    statement's weighted average ('weighted')."""
    found = {}
    for entries in ((facts['facts'].get('dei') or {})
                    .get('EntityCommonStockSharesOutstanding', {})
                    .get('units', {}).values()):
        for e in entries:
            if e.get('val') and e['val'] > 0 and e['end'] > found.get('cover', ('',))[0]:
                found['cover'] = (e['end'], float(e['val']))
    for source, keys in (('balance', ('shares_history',)),
                         ('weighted', ('wavg_diluted_history', 'wavg_basic_history',
                                       'shares_diluted_history', 'shares_basic_history'))):
        for key in keys:
            h = {str(k): v for k, v in ((history or {}).get(key) or {}).items() if v and v > 0}
            if h:
                k = max(h)
                found[source] = (k[:10] if len(k) >= 10 else f'{k}-12-31', float(h[k]))
                break
    ts = pd.Timestamp(as_of)
    return {s: n * _split_factor(splits, d) for s, (d, n) in found.items()
            if (ts - pd.Timestamp(d)).days <= MAX_SHARE_AGE_DAYS}


def share_scale(counts, true_count):
    """Per source, what turns its count into the company's whole share count
    in the listed class: 1.0 within SHARE_TOLERANCE, else the ratio.

    companyfacts drops figures filed per share class, so Comcast, Blackstone
    and Berkshire (whose filings count A-equivalents, 1,500 B shares each)
    read a fraction of their size. The ratio is measured on snapshots, which
    have Yahoo's all-class count, and held fixed over time (steady_scale)."""
    return {s: (1.0 if abs(true_count / n - 1) <= SHARE_TOLERANCE else true_count / n)
            for s, n in counts.items() if n and true_count and true_count > 0}


def steady_scale(now, before):
    """*now*'s scales, kept only where *before* (an older snapshot's) agrees.

    A share class companyfacts cannot see is missing on both dates; shares
    issued in a merger since the last filing (KMB, RIG in 2026) are missing on
    one, and carrying that ratio back would inflate every past year."""
    out = {}
    for t, scales in now.items():
        old = before.get(t) or {}
        out[t] = {s: (v if s not in old or abs(old[s] / v - 1) <= SHARE_TOLERANCE else 1.0)
                  for s, v in scales.items()}
    return out


def pick_shares(counts, scale):
    """The share count from the best source that *scale* can vouch for. A
    ticker never calibrated (no snapshot row) is taken as filed; one whose
    other sources needed scaling is not guessed at."""
    suspect = any(v != 1.0 for v in (scale or {}).values())
    for s in ('cover', 'balance', 'weighted'):
        if s in counts:
            if scale and s in scale:
                return counts[s] * scale[s]
            if not suspect:
                return counts[s]
    return None


def month_ends(start, end):
    """Last weekday of each month from *start* to *end*."""
    return [d.date().isoformat() for d in pd.bdate_range(start, end, freq='BME')]


# ---------------------------------------------------------------------------
# Rebuilding one date
# ---------------------------------------------------------------------------

class _Offline:
    """Stands in for every live client: nothing available, nothing fetched."""
    available = False

    def __init__(self, **attrs):
        self.__dict__.update(attrs)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        empty = list if name in ('get_combined_news', 'fetch_peers', 'fetch_ticker_news') else dict
        return lambda *a, **k: empty()


_CTX = {}    # set per date before the worker pool forks


def _load_facts(ticker):
    cik = _CTX['cik'].get(ticker)
    raw = _CTX.get('xbrl_raw')
    if raw and cik:
        # The line-item store's copies (scripts/build_xbrl_store.py): SEC's
        # bulk file plus each night's refresh, every listed company and
        # departure. A company it lacks falls through to the caches below.
        key = cik if ticker in _CTX['departed'] else SEC_CIK_PREDECESSORS.get(cik, cik)
        path = os.path.join(raw, f'{key}.json.gz')
        if os.path.exists(path):
            with gzip.open(path) as f:
                return facts_as_of(json.load(f), _CTX['as_of'])
    if ticker in _CTX['departed']:
        path = os.path.join(_CTX['departed_dir'], 'sec_facts', f'{cik}.json.gz')
    else:
        cik = SEC_CIK_PREDECESSORS.get(cik, cik)
        path = os.path.join(_CTX['facts_dir'], f'{cik}.json.gz')
    if not cik or not os.path.exists(path):
        return None
    with gzip.open(path) as f:
        return facts_as_of(json.load(f), _CTX['as_of'])


def _rolled(facts):
    """*facts* with its fiscal years moved to the latest four quarters under
    --rolling, else as filed."""
    if not _CTX.get('rolling'):
        return facts
    from data.rolling_year import roll
    return roll(facts, _sec_client())[0]


def _sec_client():
    from data.sec_xbrl_client import SECXBRLClient
    c = SECXBRLClient(_CTX['cik'], {}, request_delay=0)
    c._request_bytes = lambda *a, **k: None    # never the network
    return c


def _as_of_module():
    """analyze_stock with its clock set to the date being rebuilt."""
    import scripts.analyze_stock as mod
    day = date.fromisoformat(_CTX['as_of'])

    class _Day(date):
        @classmethod
        def today(cls):
            return cls(day.year, day.month, day.day)
    mod.date = _Day
    if not hasattr(mod, '_live_price_metrics'):
        mod._live_price_metrics = mod.price_metrics_from_series
    mod.price_metrics_from_series = (
        lambda ohlcv, close, as_of=None: mod._live_price_metrics(
            ohlcv, close, as_of=pd.Timestamp(day)))
    return mod


def _quiet():
    warnings.filterwarnings('ignore')
    logging.disable(logging.CRITICAL)


def _prepare(job):
    """Phase 1 for one ticker: ``(ticker, reason or 'ok', (sector, EV/EBITDA))``."""
    ticker, ident = job
    try:
        return _prepare_ticker(ticker, ident)
    except Exception as e:
        return ticker, f'error: {type(e).__name__}', str(e)[:200]


# Interest above this share of equity means debt worth counting (5% of equity,
# field_keys.DEBT_TRIVIAL, at a 5% rate). On 22,883 company-years before 2022
# that report their debt it catches 96% of the borrowers, and 96% of those it
# flags are borrowers (2026-12-14).
INTEREST_SHOWS_DEBT = 0.0025
INTEREST_PAID_TAGS = ['InterestPaidNet', 'InterestPaid']
# Values and gates that set enterprise value against equity.
NEEDS_NET_DEBT = (
    'dcf_fv', '_dcf_fv_preblend', '_multiples_fv', 'dcf_sens_range', 'epv_fv', 'epv_growth_fv',
    'mc_p10_fv', 'mc_p90_fv', 'mc_quantiles', 'mc_cv', 'mc_confidence', 'mc_price_pctile',
    'mc_prob_above_price', 'implied_growth', 'implied_vs_estimated', 'implied_growth_z',
    'net_debt', 'nd_ebitda', 'ebit_ev', 'mult_vs_hist', 'net_cash_to_mcap')


def unknown_debt_years(shape, interest_paid):
    """Fiscal years whose blank or assumed-zero debt cannot be believed.

    Live, yfinance's debt settles those (field_keys.debt_by_year). It has no
    history this old, but the filing itself says when a company pays interest.
    A blank year with no interest figure either is doubted when the company
    reports real debt in another year."""
    from models.field_keys import DEBT_TRIVIAL
    bs, inc = shape['balance_sheet'], shape['income_statement']
    debt = bs.loc['Total Debt'].astype(float)
    equity = bs.loc['Stockholders Equity'].astype(float).abs()
    borrows = bool((debt > DEBT_TRIVIAL * equity).any())
    out = set()
    for col in bs.columns:
        if pd.notna(debt[col]) and not (shape.get('debt_assumed_zero') and debt[col] == 0):
            continue
        paid = [abs(float(v)) for v in (inc.loc['Interest Expense', col], interest_paid.get(col.year))
                if pd.notna(v)]
        if max(paid) > INTEREST_SHOWS_DEBT * (equity[col] if pd.notna(equity[col]) else 0) if paid else borrows:
            out.add(col.year)
    return out


def _mark_unknown_debt(sec, facts, shape, info):
    """Blank the debt of *unknown_debt_years* in *shape* and make every other
    blank an explicit 0. Returns the years. Financials are left as they are."""
    from models.field_keys import borrows_to_lend
    if borrows_to_lend(info, shape.get('lender')):
        return set()
    years = unknown_debt_years(shape, sec._extract_annual_values(
        facts, INTEREST_PAID_TAGS, units_key=shape.get('reporting_currency') or 'USD'))
    bs = shape['balance_sheet'].copy()
    bs.loc['Total Debt'] = [np.nan if c.year in years else 0.0 if pd.isna(v) else v
                            for c, v in bs.loc['Total Debt'].items()]
    shape['balance_sheet'] = bs
    if years:
        from models.field_keys import INFO_ZERO_DEBT_WRONG
        info[INFO_ZERO_DEBT_WRONG] = True
    return years


def withhold_net_debt(row):
    """Blank what cannot be known without the newest year's debt and leave its
    gates out of the score, as live does for a figure a filer stopped reporting."""
    for k in NEEDS_NET_DEBT:
        if k in row:
            row[k] = None
    gates = ['nd_ebitda', 'ebit_ev', 'mult_vs_hist', 'mos', 'fv_dispersion']
    if row.get('roic') is None:
        gates += ['spread', 'roic_cv', 'fundamental_growth', 'incremental_roic']
    row['stale_edgar_fields'] = sorted({*(row.get('stale_edgar_fields') or ()), *gates})
    row['debt_unknown'] = True


def _prepare_ticker(ticker, ident):
    _quiet()
    mod, as_of, rf = _as_of_module(), _CTX['as_of'], _CTX['rf']
    gone = _CTX['departed'].get(ticker)
    if gone and gone['exit_date'] <= as_of:
        return ticker, 'had left', None
    if as_of < _CTX['relisted'].get(ticker, ''):
        # Before its bankruptcy the departure's own row stands for this company.
        return ticker, 'replaced by its departure', None
    path = os.path.join(os.path.join(_CTX['departed_dir'], 'prices') if gone
                        else _CTX['prices_dir'], f'{ticker}.parquet')
    got = prices_as_of(pd.read_parquet(path), as_of) if os.path.exists(path) else None
    if got is None:
        return ticker, 'no price', None
    px, price = got
    facts = _load_facts(ticker)
    if not facts:
        return ticker, 'no SEC facts', None
    filed, form = newest_annual_report(facts)
    if form not in ('10-K', '10-KT'):
        return ticker, f'annual form {form or "none yet"}', None
    ts = pd.Timestamp(as_of)
    if (ts - pd.Timestamp(filed)).days > MAX_FILING_AGE_DAYS:
        return ticker, 'stopped filing', None
    sec = _sec_client()
    rolled = _rolled(facts)
    sec._cache[ticker] = rolled
    shape = sec.build_yfinance_shape(ticker)
    if shape is None:
        return ticker, 'no usable statements', None
    sec._cache[ticker] = facts
    counts = share_counts(facts, sec.fetch_historical_financials(ticker),
                          px['Stock Splits'], as_of)
    if _CTX.get('calibrate'):
        return ticker, 'counts', counts
    if gone and len(counts) > 1 and max(counts.values()) > 2 * min(counts.values()):
        return ticker, 'share counts disagree', None    # no Yahoo count to settle it
    shares = pick_shares(counts, _CTX['scale'].get(ticker))
    if not shares:
        return ticker, 'no share count', None
    mcap = shares * price
    if mcap < MCAP_MIN:
        return ticker, 'under the market-cap floor', None

    year = px[px.index > ts - pd.Timedelta(days=365)]
    paid = px['Dividends'][px['Dividends'] > 0]
    paid_1y = paid[paid.index > ts - pd.Timedelta(days=365)]
    info = {**ident, 'quoteType': 'EQUITY', 'currency': 'USD',
            'financialCurrency': 'USD', 'marketCap': mcap,
            'sharesOutstanding': shares, 'currentPrice': price,
            'regularMarketPrice': price, 'fiftyTwoWeekHigh': float(year['Raw'].max()),
            'fiftyTwoWeekLow': float(year['Raw'].min())}
    ni = shape['income_statement'].iloc[:, 0].get('Net Income')
    eps = float(ni) / shares if pd.notna(ni) else None
    if eps is not None:
        info['trailingEps'] = eps
    if len(paid_1y):
        # Yahoo's dividendRate: the last payment times the payments a year.
        n, total = len(paid_1y), float(paid_1y.sum())
        info['dividendRate'] = float(paid_1y.iloc[-1]) * n if n in (1, 2, 4, 12) else total
        if eps and eps > 0:
            info['payoutRatio'] = total / eps
    unknown_debt = _mark_unknown_debt(sec, rolled, shape, info)
    yf_data = {k: shape[k] for k in ('balance_sheet', 'income_statement', 'cash_flow')}
    yf_data.update(info=info, reporting_currency=shape.get('reporting_currency'))
    yf_data, fx = mod._value_at_spot(yf_data, {}, 'sec_xbrl+yfinance', ts.date())
    info = yf_data['info']
    _add_enterprise_value(yf_data, info)

    px.drop(columns='Raw').to_parquet(os.path.join(_CTX['work'], 'prices', f'{ticker}.parquet'))
    with contextlib.redirect_stdout(io.StringIO()):
        from models.ratios import calculate_roic, calculate_wacc
        roic = calculate_roic(yf_data)
        since = ts - pd.DateOffset(years=5)
        close, spy = px['Close'], _CTX['spy']
        re, method, beta = mod.select_cost_of_equity(
            yf_data, rf, _Offline(), ticker, erp=ERP,
            local_prices=close[close.index >= since],
            local_market_prices=spy[spy.index >= since])
        wacc = calculate_wacc(yf_data, re, risk_free_rate=rf)
    if wacc is not None:
        cfg = _get_sector_config(info.get('sector') or '')
        wacc = max(cfg['wacc_floor'], min(cfg['wacc_cap'], wacc))
    with open(os.path.join(_CTX['work'], f'{ticker}.pk'), 'wb') as f:
        pickle.dump(({'roic_data': roic, 'wacc': wacc, 'cost_of_equity': re,
                      're_method': method, 'yf_data': yf_data, 'beta_diag': beta,
                      'data_source': 'sec_xbrl+yfinance', 'fx_meta': fx}, paid, unknown_debt), f)
    return ticker, 'ok', (info.get('sector'), info.get('enterpriseToEbitda'))


def _add_enterprise_value(yf_data, info):
    """EV and EV/EBITDA from the filings; Yahoo's own are not point in time."""
    from models.field_keys import DA_KEYS, OPERATING_INCOME_KEYS, _get
    from models.quality import get_ev_to_equity_bridge
    bridge = get_ev_to_equity_bridge(yf_data)
    if bridge is None:
        return
    info['enterpriseValue'] = info['marketCap'] + bridge
    cf = yf_data['cash_flow']
    ebit = _get(yf_data['income_statement'].iloc[:, 0], OPERATING_INCOME_KEYS)
    da = _get(cf.iloc[:, 0], DA_KEYS) if not cf.empty else None
    if ebit is not None and ebit + (da or 0) > 0:
        info['enterpriseToEbitda'] = info['enterpriseValue'] / (ebit + (da or 0))


def _analyze(batch):
    """Phase 2 for a batch: ``(rows, {ticker: error})``."""
    _quiet()
    from data.culture_client import CultureClient
    from scripts.enrich_xbrl import _compute_one
    mod = _as_of_module()
    # Phase 2 ends with a full collection, meant for once a run. Here it is
    # called per ticker, and that was 45% of a month's build.
    mod.gc = _Offline()
    sec, culture = _sec_client(), CultureClient()
    culture.fetch_glassdoor = lambda *a, **k: {}
    live_history = sec.fetch_historical_financials
    rows, errors = [], {}
    for ticker in batch:
        facts = _rolled(_load_facts(ticker))

        with open(os.path.join(_CTX['work'], f'{ticker}.pk'), 'rb') as f:
            screened, paid, unknown_debt = pickle.load(f)

        def history(t, min_years=10, _facts=facts, _unknown=unknown_debt):
            sec._cache[t] = _facts
            h = live_history(t, min_years)
            if h and _unknown:      # an assumed 0 here would pass Int Coverage as debt-free
                h['total_debt_history'] = {y: v for y, v in (h.get('total_debt_history') or {}).items()
                                           if int(str(y)[:4]) not in _unknown}
            return h
        sec.fetch_historical_financials = history
        # Read now: Phase 2 takes the statements out of *screened*.
        newest_unknown = screened['yf_data']['balance_sheet'].columns[0].year in unknown_debt
        off, log = _Offline(), io.StringIO()
        try:
            with contextlib.redirect_stdout(log):
                got = mod._run_phase2_analysis(
                    [ticker], {ticker: screened}, os.path.join(_CTX['work'], 'prices'),
                    {ticker: 'historical'}, {}, off,
                    _Offline(fetch_dividends=lambda t, _p=paid: _p),
                    off, off, off, off, off, sec, off, culture,
                    _CTX['exit_multiples'], EXIT_MULT_DEFAULT_EV_EBITDA, ERP, 0.0,
                    MC_WACC_SIGMA, 1.0, 0.0, _CTX['rf'], None, {}, io_workers=1)
                for row in got:
                    _compute_one(row, facts, sec)
                    if newest_unknown:
                        withhold_net_debt(row)
            rows.extend(got)
            if not got:
                errors[ticker] = log.getvalue().strip()[-160:]
        except Exception as e:
            errors[ticker] = f'{type(e).__name__}: {e}'[:160]
    return rows, errors


def _pool(workers):
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork'))


def _set_context(env, as_of, work, **extra):
    _CTX.clear()
    _CTX.update(env, as_of=as_of, work=work, **extra)
    spy = prices_as_of(pd.read_parquet(os.path.join(env['prices_dir'], 'SPY.parquet')), as_of)
    if spy is None:
        raise SystemExit(f'SPY has no price at {as_of}')
    os.makedirs(os.path.join(work, 'prices'), exist_ok=True)
    spy[0].drop(columns='Raw').to_parquet(os.path.join(work, 'prices', 'SPY.parquet'))
    _CTX['spy'] = spy[0]['Close']


def calibrate_shares(env, universe, snapshot_rows, as_of, workers):
    """``{ticker: {source: scale}}`` against a snapshot's all-class counts."""
    true = {r['ticker']: r['mcap'] / r['price'] for r in snapshot_rows
            if r.get('mcap') and r.get('price')}
    with tempfile.TemporaryDirectory() as work:
        _set_context(env, as_of, work, calibrate=True, scale={}, rf=0.04)
        with _pool(workers) as ex:
            got = list(ex.map(_prepare, universe, chunksize=8))
    return {t: share_scale(c, true[t]) for t, why, c in got if why == 'counts' and t in true}


def _calibrated(a, env, universe, rows, snap_date):
    """Share scales confirmed on a second, older snapshot."""
    from data.snapshot_store import (list_snapshot_files, read_snapshot,
                                     snapshot_date_from_path)
    path = a.older_snapshot or list_snapshot_files(a.results_dir)[0][1]
    older = str(snapshot_date_from_path(path))
    gap = (date.fromisoformat(snap_date) - date.fromisoformat(older)).days
    if gap < MIN_CALIBRATION_GAP_DAYS:
        raise SystemExit(f'share calibration needs a second snapshot at least '
                         f'{MIN_CALIBRATION_GAP_DAYS} days before {snap_date} '
                         f'(have {older}): pass --older-snapshot')
    return steady_scale(
        calibrate_shares(env, universe, rows, snap_date, a.workers),
        calibrate_shares(env, universe, read_snapshot(path)['results'], older, a.workers))


def rebuild(env, universe, as_of, rf, scale, workers):
    """``(rows, why)``: scored rows for *as_of* and the count of each outcome."""
    import scripts.analyze_stock as mod
    with tempfile.TemporaryDirectory() as work:
        _set_context(env, as_of, work, rf=rf, scale=scale, exit_multiples={})
        with _pool(workers) as ex:
            got = list(ex.map(_prepare, universe, chunksize=8))
        why = pd.Series([g[1] for g in got]).value_counts().to_dict()
        by_sector = {}
        for _t, reason, detail in got:
            if reason == 'ok' and detail[1] and 0 < detail[1] < EV_EBITDA_OUTLIER_MAX:
                by_sector.setdefault(detail[0], []).append(detail[1])
        _CTX['exit_multiples'] = {
            s: max(EXIT_MULT_MIN, min(EXIT_MULT_MAX, sorted(v)[len(v) // 2]))
            for s, v in by_sector.items() if len(v) >= MIN_SECTOR_STOCKS}
        ok = [g[0] for g in got if g[1] == 'ok']
        with _pool(workers) as ex:
            parts = list(ex.map(_analyze, [ok[i:i + 20] for i in range(0, len(ok), 20)]))
    rows = [r for p, _ in parts for r in p]
    failed = {t: e for _, es in parts for t, e in es.items()}
    if failed:
        why['analysis failed'] = len(failed)
        logger.warning('%s: %d ticker(s) failed in analysis, e.g. %s', as_of,
                       len(failed), list(failed.items())[:3])
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mod._run_postprocess(rows, {}, {}, issuer_map=env.get('issuer_map'), prov=None)
    return rows, why


def _number(v):
    return float(v) if (isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
                        and np.isfinite(v)) else np.nan


def to_frame(rows):
    """Compact columns: per gate its score ('s:') and, where the gate applies
    and has data, its value ('v:'); 'a:' says whether it applies and 'x:'
    whether scoring left it out of its category (an old or unknown figure)."""
    out = []
    for r in rows:
        rec = {k: r.get(k) for k in ('ticker', 'sector', 'industry')}
        rec.update({k: _number(r.get(k)) for k in ('price', *FACTORS, 'revenue', 'net_income')})
        for g in REBUILT:
            applies = _gate_applicable(g, r)
            rec['a:' + g.name] = applies
            rec['v:' + g.name] = _number(r.get(g.field)) if applies else np.nan
            rec['s:' + g.name] = _number(r.get(_score_key(g.name)))
            rec['x:' + g.name] = applies and _gate_stale(g, r)
        out.append(rec)
    df = pd.DataFrame(out)
    df['score'] = composite(df)
    return df


def composite(df, drop=()):
    """The live composite over the rebuilt gates less *drop*: a gate with no
    data or that cannot apply counts 0, and one left out ('x:') leaves its
    category's average, as in scoring. Months built before 2026-12-14 have no
    'x:' columns and count those 0."""
    total = weight = pd.Series(0.0, index=df.index)
    for cat, w in CATEGORY_WEIGHTS.items():
        points = mass = pd.Series(0.0, index=df.index)
        for g in REBUILT:
            if g.category != cat or g.name in drop:
                continue
            out = df['x:' + g.name] if 'x:' + g.name in df else pd.Series(False, index=df.index)
            points = points + (df['s:' + g.name].fillna(0) * g.weight).where(~out, 0.0)
            mass = mass + (~out) * g.weight
        has = mass > 0
        total = total + (w * points / mass.where(has)).fillna(0.0)
        weight = weight + w * has
    return total / weight.where(weight > 0)


def rank_ic(x, y):
    from models.inference import _spearman_vec
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < MIN_ROWS or np.unique(x[ok]).size < 3:
        return None
    return _spearman_vec(x[ok], y[ok])


def partial_rank_ic(df, col, ret, controls=FACTORS):
    """Rank IC of *col* net of the ranks of *controls*, on rows with them all."""
    d = df[[col, ret, *controls]].dropna()
    if len(d) < MIN_ROWS or d[col].nunique() < 3:
        return None
    r = d.rank().to_numpy()
    x = np.column_stack([np.ones(len(r)), r[:, 2:]])
    e = r[:, :2] - x @ np.linalg.lstsq(x, r[:, :2], rcond=None)[0]
    return float(np.corrcoef(e.T)[0, 1])


def quintile_spread(x, y):
    """Mean return of the top fifth less the bottom, returns winsorized 1%."""
    d = pd.DataFrame({'x': np.asarray(x, float), 'y': np.asarray(y, float)}).dropna()
    if len(d) < MIN_ROWS or d.x.nunique() < 3:
        return None
    y = d.y.clip(*d.y.quantile([0.01, 0.99]))
    q = pd.qcut(d.x.rank(method='first'), 5, labels=False)
    return float(y[q == 4].mean() - y[q == 0].mean())


def gate_usable(df, name):
    """Enough rows hold a value, and enough of those the gate applies to:
    before a filer has the history a gate needs, its 0 measures XBRL age."""
    have, applies = df['v:' + name].notna().sum(), df['a:' + name].sum()
    return bool(have >= MIN_ROWS and applies and have / applies >= MIN_COVERAGE)


def summarize(series, horizon):
    """Mean of a monthly series with a block-bootstrap CI (blocks of one
    horizon, so overlapping windows are not counted as separate evidence)."""
    from models.inference import bootstrap_mean
    s = pd.Series(series, dtype=float).dropna().sort_index()
    if len(s) < 2:
        return None
    b = bootstrap_mean(s.to_numpy(), max(1, round(horizon / 30)))
    years = s.groupby(s.index.str[:4]).mean()
    return {'months': len(s), 'first': s.index[0], 'last': s.index[-1],
            'mean': float(s.mean()), 'ci_low': b['ci_low'], 'ci_high': b['ci_high'],
            'p_value': b['p_value'], 'positive': float((s > 0).mean()),
            'by_year': {k: float(v) for k, v in years.items()}}


def measure(frames, returns, horizon, gates=None):
    """Per gate and for the composite: rank IC on rows that have data, the IC
    net of size, beta, volatility and momentum, and the quintile spread.

    *frames* is ``{date: frame}``, *returns* ``{(date, horizon): Series}``."""
    return {k: {s: summarize(v, horizon) for s, v in stats.items()}
            for k, stats in monthly_stats(frames, returns, horizon, gates).items()}


def monthly_stats(frames, returns, horizon, gates=None):
    """What :func:`measure` averages: ``{label: {stat: {date: value}}}``."""
    names = gates or [g.name for g in REBUILT]
    cols = {n: 's:' + n for n in names}
    acc = {}

    def add(label, stat, d, v):
        if v is not None:
            acc.setdefault(label, {}).setdefault(stat, {})[d] = v
    for d in sorted(frames):
        r = returns.get((d, horizon))
        if r is None:
            continue
        df = frames[d].assign(_ret=lambda f, _r=r: f['ticker'].map(_r))
        for n, c in cols.items():
            if gate_usable(df, n):
                have = df[df['v:' + n].notna()]
                add(n, 'ic', d, rank_ic(have[c], have['_ret']))
                add(n, 'ic_net', d, partial_rank_ic(have, c, '_ret'))
                add(n, 'spread', d, quintile_spread(have[c], have['_ret']))
        if d >= FULL_SCORE_START:
            growth = tuple(g.name for g in REBUILT if g.category == 'Growth')
            for label, s in (('Score', df['score']),
                             ('Score without Growth', composite(df, growth))):
                df = df.assign(_s=s)
                add(label, 'ic', d, rank_ic(df['_s'], df['_ret']))
                add(label, 'ic_net', d, partial_rank_ic(df, '_s', '_ret'))
                add(label, 'spread', d, quintile_spread(df['_s'], df['_ret']))
    a, b = (acc.get(k, {}).get('ic', {}) for k in ('Score without Growth', 'Score'))
    for d in a:
        if d in b:
            add('Gain from dropping Growth', 'ic', d, a[d] - b[d])
    return acc


# Reached by name only: they never touch a rebuilt row.
NOT_IN_A_ROW = ('scripts/code_fingerprint', 'data/db/', 'data/news_', 'data/portfolio_nav', 'data/snapshot_store', 'data/yf_session',
                'data/claude_narrative', 'data/etf_holdings', 'data/paper_account', 'models/paper_',
                'models/portfolio_', 'models/data_tab_narrative', 'models/etf_lookthrough',
                'models/factor_ic', 'models/inference', 'models/profile_verdict', 'models/sector_forces',
                'scripts/macro_dashboard', 'scripts/portfolio', 'scripts/report_', 'scripts/run_checkpoint',
                'scripts/safe_json', 'scripts/score_history')


def build_code(departures=None, root=None):
    """``{unit: hash}`` of the code, and the departures data, behind a month
    built now by the checkout at *root* (scripts/code_fingerprint.py)."""
    from scripts import code_fingerprint as cf
    root = root or cf.ROOT
    parts = cf.units('scripts.historical_backtest', ('rebuild', 'to_frame', '_calibrated'), root=root,
                     files=[os.path.join(root, 'models', 'growth_v2_params.json')], ignore=NOT_IN_A_ROW)
    if departures:
        with open(os.path.join(departures, 'departures.csv'), 'rb') as f:
            parts['departures.csv'] = cf._digest(f.read())
        folder = os.path.join(departures, 'prices')
        parts['departed prices'] = cf._digest(repr(sorted(
            (e.name, e.stat().st_size) for e in os.scandir(folder) if e.name != 'SPY.parquet')).encode())
    return parts


def stale_months(meta, dates, now):
    """``(stale months, what changed)`` among *dates* against the code *now*.

    The scoring hash does not move when an input is read differently, so a
    build can match it and still be out of date. A month with no record was
    built before 2026-12-14 and counts as stale."""
    from scripts import code_fingerprint as cf
    current, built, codes = cf.combined(now), meta.get('built') or {}, meta.get('code') or {}
    stale = [d for d in dates if built.get(d) != current]
    what = set()
    for d in stale:
        old = codes.get(built.get(d))
        what |= set(cf.changed(old, now)) if old else {'built before the code was recorded'}
    return stale, sorted(what)


def describe_stale(out, stale, total, what, show=8):
    more = f' and {len(what) - show} more' if len(what) > show else ''
    return (f"{out}: {len(stale)} of {total} months were built by different code "
            f"({', '.join(what[:show])}{more})")


def warn_if_stale(out, dates, departures):
    """Say so when the months about to be read predate today's code."""
    try:
        with open(os.path.join(out, 'meta.json'), encoding='utf-8') as f:
            meta = json.load(f)
    except FileNotFoundError:
        meta = {}
    stale, what = stale_months(meta, dates, build_code(departures))
    if stale:
        print(f'WARNING: {describe_stale(out, stale, len(dates), what)}. '
              f'Rebuild with --restart before relying on these numbers.')
    return stale


def check_universe(out, departures):
    """Refuse to read or extend a build in the other mode: without --departures
    every departed company's return would be dropped in silence."""
    rows = os.path.join(out, 'rows')
    first = next((f for f in sorted(os.listdir(rows)) if f.endswith('.parquet')), None)
    if not first:
        return
    built = pd.read_parquet(os.path.join(rows, first), columns=['ticker'])['ticker'].str.startswith('CIK').any()
    if built != bool(departures):
        raise SystemExit(f"{out} was built {'with' if built else 'without'} --departures: "
                         f"{'pass it again' if built else 'use a separate --out'}")


KIND = {'bankrupt': 'performance', 'acquired': 'merger'}


def load_departures(folder):
    """``{key: record}`` from departures.csv, as terminal_returns reads them."""
    with open(os.path.join(folder, 'departures.csv'), encoding='utf-8') as f:
        # A holding-company change is not a departure: the new CIK's row already
        # reads the old one's filings.
        carried = set(SEC_CIK_PREDECESSORS.values())
        return {r['key']: {**r, 'kind': KIND.get(r['reason']),
                           'delist_return': float(r['delist_return']) if r['delist_return'] else None}
                for r in csv.DictReader(f) if r['cik'] not in carried}


def forward_returns(prices_dir, tickers, d, horizon, departed=None, departed_dir=None):
    """Total return from *d* to *d* + *horizon* days per ticker, on the live
    backtest's bar rules, or None while the window is still open. One of the
    *departed* that leaves inside the window is measured to its last price and
    what followed, its proceeds then held in SPY."""
    from data.price_store import window_closes
    end = date.fromisoformat(d) + timedelta(days=horizon)
    departed = departed or {}
    got = window_closes(prices_dir, d, end, [t for t in tickers if t not in departed])
    if not got:
        return None
    r = {t: v['end'] / v['start'] - 1 for t, v in got.items()}
    gone = [t for t in tickers if t in departed]
    if gone:
        from scripts.backtest import terminal_returns
        folder = os.path.join(departed_dir, 'prices')
        stay = [t for t in gone if departed[t]['last_date'] >= end.isoformat()]
        if stay:
            r.update({t: v['end'] / v['start'] - 1
                      for t, v in (window_closes(folder, d, end, stay) or {}).items()})
        start = datetime.fromisoformat(d)
        r.update({t: v['ret'] for t, v in terminal_returns(
            folder, gone, start, start + timedelta(days=horizon), departed).items()})
    return pd.Series(r, dtype=float) if len(r) >= MIN_ROWS else None


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _environment(a):
    with open(a.issuers, encoding='utf-8') as f:
        issuers = {r['ticker']: r for r in csv.DictReader(f)}
    cik = {t: r['cik'].zfill(10) for t, r in issuers.items()}
    departed = load_departures(a.departures) if a.departures else {}
    back = {r['cik']: r['exit_date'] for r in departed.values() if r['relisted'] == '1'}
    return {'prices_dir': a.prices_dir, 'facts_dir': a.facts_dir,
            'xbrl_raw': getattr(a, 'xbrl_raw', None), 'rolling': getattr(a, 'rolling', False),
            'departed_dir': a.departures, 'departed': departed,
            'relisted': {t: back[c] for t, c in cik.items() if c in back},
            'cik': {**cik, **{k: r['cik'] for k, r in departed.items()}}}


def _with_departed(env, universe):
    return universe + [(k, {'sector': r['sector'], 'industry': '', 'country': '',
                            'shortName': r['name']}) for k, r in env['departed'].items()]


def _snapshot(a):
    from data.snapshot_store import (list_snapshot_files, read_snapshot,
                                     snapshot_date_from_path)
    path = a.snapshot or list_snapshot_files(a.results_dir)[-1][1]
    rows = read_snapshot(path)['results']
    universe = [(r['ticker'], {'sector': r.get('sector') or '',
                               'industry': r.get('industry') or '',
                               'country': r.get('country') or '',
                               'shortName': r.get('company_name') or ''}) for r in rows]
    return str(snapshot_date_from_path(path)), rows, universe


def _rates():
    from data.fred_client import FREDClient
    obs = FREDClient(max_age_days=30).fetch_series('DGS10', start=date(2005, 1, 1))
    s = pd.to_numeric(pd.Series({pd.Timestamp(str(k)): v for k, v in obs.items()}),
                      errors='coerce').dropna().sort_index() / 100.0
    if s.empty:
        raise SystemExit('no DGS10 history from FRED')
    return s


def _meta_path(a):
    return os.path.join(a.out, 'meta.json')


def _read_meta(a):
    if os.path.exists(_meta_path(a)):
        with open(_meta_path(a), encoding='utf-8') as f:
            return json.load(f)
    return {}


def _write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def cmd_build(a):
    from scripts.param_set import scoring_fingerprint
    env, (snap_date, rows, universe), rates = _environment(a), _snapshot(a), _rates()
    os.makedirs(os.path.join(a.out, 'rows'), exist_ok=True)
    meta, model = _read_meta(a), scoring_fingerprint()['params_hash']
    if meta and meta.get('params_hash') != model and not a.restart:
        raise SystemExit(f"{a.out} was built with scoring model {meta.get('params_hash')}, "
                         f"now {model}: pass --restart to rebuild every month")
    # Taken now: the checkout can move during a build of hours.
    from scripts import code_fingerprint as cf
    code = build_code(a.departures)
    code_id = cf.combined(code)
    if not a.restart:
        check_universe(a.out, a.departures)
        have = sorted(f[:10] for f in os.listdir(os.path.join(a.out, 'rows')) if f.endswith('.parquet'))
        stale, what = stale_months(meta, have, code)
        if stale and not a.mixed:
            raise SystemExit(f'{describe_stale(a.out, stale, len(have), what)}: pass --restart to '
                             'rebuild every month, or --mixed to add to them anyway')
    if a.restart:
        shutil.rmtree(os.path.join(a.out, 'rows'))
        os.makedirs(os.path.join(a.out, 'rows'))
        meta = {'holdout_reads': meta.get('holdout_reads', [])}
    if 'share_scale' not in meta:
        meta.update(params_hash=model, snapshot=snap_date,
                    share_scale=_calibrated(a, env, universe, rows, snap_date))
        scaled = sum(any(v != 1 for v in s.values()) for s in meta['share_scale'].values())
        print(f"Share counts: {len(meta['share_scale'])} checked, {scaled} rescaled")
        _write_json(_meta_path(a), meta)
    universe = _with_departed(env, universe)     # after the calibration: Yahoo has no counts for them
    dates = month_ends(a.start, a.end or snap_date)
    meta.setdefault('code', {})[code_id] = code
    for i, d in enumerate(dates, 1):
        path = os.path.join(a.out, 'rows', f'{d}.parquet')
        if os.path.exists(path):
            continue
        t0 = time.time()
        got, why = rebuild(env, universe, d, float(rates.asof(pd.Timestamp(d))),
                           meta['share_scale'], a.workers)
        if not got:
            print(f'[{i}/{len(dates)}] {d}: no rows {why}', flush=True)
            continue
        to_frame(got).to_parquet(path + '.tmp')
        os.replace(path + '.tmp', path)
        meta.setdefault('outcomes', {})[d] = why
        meta.setdefault('built', {})[d] = code_id
        _write_json(_meta_path(a), meta)
        print(f'[{i}/{len(dates)}] {d}: {len(got)} rows in {time.time() - t0:.0f}s', flush=True)


def cmd_validate(a):
    """Rebuild a snapshot's own date and compare it with what was recorded."""
    from scripts.scoring import compute_continuous_scores
    env, (snap_date, rows, universe) = _environment(a), _snapshot(a)
    scale = _read_meta(a).get('share_scale') or _calibrated(
        a, env, universe, rows, snap_date)
    rf = next(r['_risk_free_rate'] for r in rows if r.get('_risk_free_rate'))
    got, why = rebuild(env, universe, snap_date, rf, scale, a.workers)
    compute_continuous_scores(rows)     # today's model on both sides
    ours = to_frame(got).set_index('ticker')
    live = to_frame(rows).set_index('ticker').reindex(ours.index)
    ok = live['price'].notna()
    ours, live = ours[ok], live[ok]
    print(f'{snap_date}: {len(ours)} rebuilt rows matched; {why}')
    print(f"  {'':30s} rank corr  within 10 pts")
    for g in REBUILT:
        x, y = ours['s:' + g.name].fillna(0), live['s:' + g.name].fillna(0)
        print(f'  {g.name:30s} {x.corr(y, method="spearman"):+9.3f}  {(abs(x - y) <= 10).mean():8.0%}')
    d = (ours['score'] - live['score']).abs()
    off = (ours['mcap'] / live['mcap'] - 1).abs() > 0.2
    print(f"  {'Score (insider gates left out)':30s} "
          f"{ours['score'].corr(live['score'], method='spearman'):+9.3f}  median gap {d.median():.1f} pts")
    print(f'  market cap off by over 20%: {off.sum()} ({off.mean():.1%})')


def cmd_report(a):
    check_universe(a.out, a.departures)
    meta = _read_meta(a)
    files = sorted(os.listdir(os.path.join(a.out, 'rows')))
    dates = [f[:10] for f in files if f.endswith('.parquet')]
    if a.holdout:
        dates = [d for d in dates if d >= HOLDOUT_START]
        meta.setdefault('holdout_reads', []).append(
            {'on': date.today().isoformat(), 'gates': a.gates or 'all'})
        _write_json(_meta_path(a), meta)
    else:
        # A window that ends inside the holdout has already seen it.
        dates = [d for d in dates if d < HOLDOUT_START]
    warn_if_stale(a.out, dates, a.departures)
    frames = {d: pd.read_parquet(os.path.join(a.out, 'rows', f'{d}.parquet')) for d in dates}
    departed = load_departures(a.departures) if a.departures else {}
    names = [g.name for g in REBUILT if not a.gates or any(
        g.name.lower().startswith(x.strip().lower()) for x in a.gates.split(','))]
    report = {'sample': 'holdout' if a.holdout else 'explore', 'dates': len(dates),
              'params_hash': meta.get('params_hash'), 'horizons': {}}
    print(f"{report['sample'].upper()} sample: {len(dates)} month-ends "
          f"{dates[0] if dates else '-'} .. {dates[-1] if dates else '-'}; "
          f"{'with departed companies' if departed else 'survivors only'}, 10-K filers, no insider gates")
    for h in HORIZONS:
        rets = {}
        for d in dates:
            end = (date.fromisoformat(d) + timedelta(days=h)).isoformat()
            if not a.holdout and end >= HOLDOUT_START:
                continue
            r = forward_returns(a.prices_dir, list(frames[d]['ticker']), d, h, departed, a.departures)
            if r is not None:
                rets[d, h] = r
        res = measure(frames, rets, h, names)
        report['horizons'][h] = res
        _print_horizon(h, res)
    out = os.path.join(a.out, f"report_{report['sample']}.json")
    _write_json(out, report)
    print(f'\nwrote {out}')


def _print_horizon(h, res):
    def ci(s):
        if not s:
            return f"{'-':>24s}"
        rng = (f"[{s['ci_low']:+.3f},{s['ci_high']:+.3f}]" if s['ci_low'] is not None else '[n/a]')
        return f"{s['mean']:+.3f} {rng:>17s}"
    print(f'\n{h}-day returns\n  {"":28s} {"months":>6s}  {"rank IC, 90% CI":>24s}  {">0":>4s}  '
          f'{"net of size/beta/vol/mom":>24s}  {"top-bottom fifth":>16s}')
    for name, s in res.items():
        ic, sp = s.get('ic'), s.get('spread')
        if not ic:
            continue
        spread = f"{sp['mean']:+.2%}" if sp else '-'
        print(f"  {name:28s} {ic['months']:6d}  {ci(ic)}  {ic['positive']:4.0%}  "
              f"{ci(s.get('ic_net'))}  {spread:>16s}")


def main(argv=None):
    logging.basicConfig(level=logging.WARNING)
    from scripts.valuation_backtest import _load_dotenv
    _load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('command', choices=('build', 'validate', 'report'))
    ap.add_argument('--start', default=START)
    ap.add_argument('--end', help='default: the snapshot date')
    ap.add_argument('--snapshot', help='universe and share calibration (default: the newest)')
    ap.add_argument('--older-snapshot', help='second share calibration (default: the oldest)')
    ap.add_argument('--results-dir', default='output')
    ap.add_argument('--prices-dir', default='output/prices')
    ap.add_argument('--facts-dir', default='data/cache/sec_facts')
    ap.add_argument('--xbrl-raw', metavar='DIR',
                    help="read companyfacts from the line-item store's copies first "
                         '(output/xbrl/raw); default: the caches only, as earlier builds')
    ap.add_argument('--rolling', action='store_true',
                    help='score on the latest four quarters instead of the last annual report')
    ap.add_argument('--issuers', default='data/cache/sec_issuers.csv')
    ap.add_argument('--departures', help='folder with departures.csv (default: survivors only)')
    ap.add_argument('--out', default='output/hist_backtest')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--restart', action='store_true', help='discard the months already built')
    ap.add_argument('--mixed', action='store_true', help='add months to a build made by other code')
    ap.add_argument('--gates', help='comma-separated name prefixes, e.g. "Growth"')
    ap.add_argument('--holdout', action='store_true',
                    help=f'measure {HOLDOUT_START[:4]} onward (logged)')
    a = ap.parse_args(argv)
    {'build': cmd_build, 'validate': cmd_validate, 'report': cmd_report}[a.command](a)


if __name__ == '__main__':
    main()
