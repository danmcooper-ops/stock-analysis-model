# scripts/backtest.py
"""
Backtest + calibrate pipeline for the stock analysis model.

Subcommands:
  readiness          How much statistically independent evidence the snapshot
                     corpus holds per horizon, and the calendar dates at which
                     walk-forward calibration and a significance test become
                     possible. Reads snapshot dates only (no prices).
  measure            Run backtest analysis on accumulated snapshots — measures
                     whether the model's ratings predict forward returns.
  annotate           Warm the forward-return sidecar cache.
  calibrate          Walk-forward parameter calibration. Splits snapshots into
                     rolling train/test windows; for each window, sweeps the
                     parameter grid and records out-of-sample performance.
                     Refuses to run until the corpus holds MIN_EFFECTIVE_N
                     independent periods (override with --force).

Examples:
  python scripts/backtest.py readiness --horizons 30,90,180
  python scripts/backtest.py measure --horizons 30,90,180
  python scripts/backtest.py calibrate --objective hit_rate --max-evals 200

All modes consume the same results_YYYY-MM-DD.json snapshots produced by
analyze_stock.py and share the objective functions and snapshot loaders.
Snapshots dated before MIN_CONSISTENT_DATE (2026-07-06, the first snapshot
with the full post-rebalance gate set) or missing any current gate field are
excluded by default (--since).
"""
import sys
import os
import json
import logging
import math
import itertools
from datetime import date, datetime, timedelta
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from data.price_store import (last_valid_dates, parquet_paths, select_window,
                               valid_span, window_closes)
from data.snapshot_store import (SnapshotStore, list_snapshot_files,
                                 parquet_export_is_stale, read_snapshot)
from models.factor_ic import FACTOR_FIELDS, FACTORS, snapshot_factor_ic, summarize
from models.ic_decomposition import (MIN_GROUP_ROWS, decompose, snapshot_components,
                                     within_permutation_test)
from models.inference import (DEFAULT_N_PERM, MIN_BLOCKS, block_length, bootstrap_mean,
                              ic_permutation_test, permutation_p)
from models.montecarlo import QUANTILE_LEVELS, quantile_rank
from models.utils import rank
from scripts.param_set import (default_params, merge_params, scoring_params_hash,
                               validate_params)

logger = logging.getLogger(__name__)


# Rating order (best → worst) for display
RATING_ORDER = ['STRONG_BUY', 'BUY', 'LEAN BUY', 'HOLD', 'PASS']
BENCHMARK = 'SPY'

# Continuous signals evaluated for return predictivity via quartile spread
# (see signal_quartile_accuracy). Each maps a field carried on every stock
# row → a human label. The whole point of the exercise: decide whether a
# signal earns a place in the composite score BEFORE trusting it with real
# position sizing. A signal only belongs in the score if its top quartile
# reliably out-earns its bottom quartile on forward EXCESS return.
SIGNAL_SPECS = [
    ('pp_multiple',     'PP Multiple (profit capture)'),
    ('pool_share_cagr', 'Pool-Share CAGR (5y trajectory)'),
    ('trap_score',      'Value-Trap Score (higher = worse expected)'),
    # DCF Monte Carlo price position (engine #597). Higher = the price sits
    # higher among the simulated fair values (pricier), so a working signal
    # shows a NEGATIVE Q4-Q1 spread. Prices beyond the stored tails clamp to
    # 0.01 / 0.99, so the end quartiles hold ties that rank arbitrarily.
    ('mc_price_pctile', 'MC Price Percentile (higher = pricier)'),
    # Growth the price implies minus the model's estimate, in growth sigmas.
    # Higher = the market prices in more growth than the model expects.
    ('implied_growth_z', 'Implied Growth Gap σ (higher = more priced in)'),
]
# Signals whose meaning depends on the DCF growth model's range width: they
# are measured per model (v1 under their own key, others as `<key>_<model>`).
MC_SIGNALS = frozenset({'mc_price_pctile', 'implied_growth_z'})


def growth_model_of(row):
    """The DCF growth model a row was valued under (dcf_inputs.model, which
    may arrive as a JSON string from the store); 'v1' for every row from
    before it was recorded."""
    di = row.get('dcf_inputs')
    if isinstance(di, str):
        try:
            di = json.loads(di)
        except ValueError:
            di = None
    if not isinstance(di, dict):
        return 'v1'
    model = di.get('model') or 'v1'
    # v2 with the split starting-FCF range (2026-12-19) is measured apart
    # from the narrower v2 before it, so its range check is not pooled.
    v2 = di.get('v2')
    if model == 'v2' and isinstance(v2, dict) and v2.get('base_sigma_low') is not None:
        return 'v2s'
    return model


def growth_models(all_metrics):
    """Models present among measured rows carrying Monte Carlo output, v1 first."""
    seen = {(m.get('_source_stocks') or {}).get(d['ticker'], {}).get('dcf_growth_model') or 'v1'
            for m in all_metrics for d in m.get('details', [])}
    return sorted(seen, key=lambda x: (x != 'v1', x)) or ['v1']


def model_key(key, model):
    return key if model == 'v1' else f'{key}_{model}'

# A snapshot needs at least this many stocks carrying the signal to form
# stable cross-sectional quartiles; thinner snapshots are skipped for that
# signal rather than split into noisy 3-name buckets.
MIN_SIGNAL_PER_SNAPSHOT = 20

# Corpus consistency. The gate set was rebalanced in early July 2026 (three
# new gates, FCF Margin retired, Pool Share swap); 2026-07-06 is the first
# nightly snapshot carrying every current gate field (the 07-03 re-score still
# lacks incremental_roic / margin_vs_hist / mult_vs_hist / pool_share_cagr).
# Earlier snapshots lack up to 13 of the current gate fields, so a re-score
# treats those gates as 0, and the universe was also different (451 S&P/Dow
# names until 2026-04-26). Measuring or calibrating across that boundary
# mixes two models. Everything dated before this is skipped unless --since
# overrides it; snapshot_is_current() still checks the fields themselves.
MIN_CONSISTENT_DATE = date(2026, 7, 6)

# Walk-forward calibration refuses to run below this many statistically
# independent periods (corpus span // horizon + 1). With daily snapshots,
# adjacent windows share ~97% of their return period at a 90d horizon, so
# "18 windows" on a 4-month corpus is one observation, not eighteen.
MIN_EFFECTIVE_N = 8

# Independent periods needed before a mean rank-IC of ~0.03 (typical for a
# value composite, time-series sd ~0.06) clears t = 2. Reported by
# `readiness` as the date the corpus becomes long enough to test.
IC_SIGNIFICANCE_PERIODS = 16

# Fair-value accuracy (DCF FV vs realised price) is only meaningful at a
# multi-year horizon; at 30/90 days it just re-measures the margin of safety.
FV_ACCURACY_MIN_HORIZON = 365



# ===========================================================================
# BACKTEST: Forward return measurement
# ===========================================================================

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

# Set False (CLI --no-store) to read every snapshot from its JSON file even
# when the DuckDB snapshot store holds it.
USE_SNAPSHOT_STORE = True


def _load_snapshot_json(path):
    """One snapshot file as ``{'date': ..., 'results': [...]}``.

    Goes through read_snapshot because --results-dir is routinely pointed at
    the data/snapshots worktree (the weekly backtest does exactly that), and
    that archive holds the gzipped ``results_<date>.json.gz`` form.
    """
    return read_snapshot(path)


def load_corpus(results_dir='output', dates=None, use_store=None, parquet_dir=None):
    """Load canonical snapshots as ``[{'date':..., 'results':[...]}, ...]``.

    Non-canonical names (results_<date>_replay.json) are re-scored copies of
    an earlier observation and are always skipped.

    Each snapshot comes, per date, from its Parquet export when one exists
    and is not older than the snapshot file it derives from
    (``<results_dir>/parquet/results_<date>.parquet`` or *parquet_dir*, see
    data/db/parquet.py), else from ``output/snapshots.duckdb`` when that
    store holds its date, else from the JSON file, so a partially backfilled
    corpus still helps. An export that a re-score or an enrich step has left
    behind is ignored, not trusted: it would serve the ratings from before the
    re-score together with the pre-re-score ``provenance.scoring.params_hash``,
    hiding the model mix from model_regimes. The Parquet path carries the same slim
    ``edgar_history`` as the store; the database is never read here.  The store drops the 52
    ``edgar_history`` series no scoring path reads (see
    data/snapshot_store.DEFAULT_PROJECTIONS), which is most of a ~66 MB
    snapshot, so a corpus of N snapshots costs a fraction of the RSS that
    parsing the files does.  Set *use_store* False to force the JSON path.

    Args:
        results_dir: directory holding the snapshots (and the store).
        dates: restrict to these ``date`` objects (default: every snapshot).
    """
    if use_store is None:
        use_store = USE_SNAPSHOT_STORE
    by_date = dict(list_snapshot_files(results_dir))
    if dates is not None:
        wanted = [d.isoformat() if hasattr(d, 'isoformat') else str(d)[:10]
                  for d in dates]
        by_date = {d: p for d, p in by_date.items() if d in wanted}

    store = SnapshotStore.for_results_dir(results_dir, allow_db=False) if use_store else None
    pq_dir = parquet_dir or os.path.join(results_dir, 'parquet')
    snapshots, n_store, n_parquet, n_stale = [], 0, 0, 0
    try:
        for d in sorted(by_date):
            snap = None
            pq_file = os.path.join(pq_dir, f'results_{d}.parquet')
            if use_store and os.path.exists(pq_file):
                if parquet_export_is_stale(pq_file, by_date[d]):
                    logger.warning("%s: the Parquet export is older than %s — "
                                   "ignoring it and reading the store/JSON; "
                                   "rebuild it with "
                                   "data.db.parquet.export_dir(replace=True)",
                                   d, by_date[d])
                    n_stale += 1
                else:
                    try:
                        from data.db.parquet import read_snapshot_parquet
                        snap = read_snapshot_parquet(pq_file)
                        n_parquet += 1
                    except Exception as e:
                        logger.warning("parquet export %s unreadable (%s); trying the store/JSON", pq_file, e)
                        snap = None
            if snap is None and store is not None and store.has_date(d):
                try:
                    snap = dict(store.run_meta(d) or {})
                    snap['results'] = store.rows(d)
                    n_store += 1
                except Exception as e:
                    logger.warning("snapshot store read failed for %s (%s); "
                                   "parsing JSON", d, e)
                    snap = None
            snapshots.append(snap if snap is not None
                             else _load_snapshot_json(by_date[d]))
    finally:
        if store is not None:
            store.close()
    if n_parquet:
        print(f"[backtest] {n_parquet}/{len(snapshots)} snapshot(s) read from "
              f"Parquet exports")
    if n_stale:
        print(f"[backtest] {n_stale} stale Parquet export(s) ignored (older "
              f"than their snapshot)")
    if n_store:
        print(f"[backtest] {n_store}/{len(snapshots)} snapshot(s) read from "
              f"the snapshot store")
    return snapshots


def load_results(results_dir='output'):
    """Every canonical snapshot, sorted by date (see :func:`load_corpus`)."""
    return load_corpus(results_dir)


# ---------------------------------------------------------------------------
# Forward return computation
# ---------------------------------------------------------------------------

# Maximum calendar-day distance allowed when snapping a target date to the
# nearest available price bar.  Beyond this, the data doesn't actually cover
# the requested window (stale parquet, not-yet-elapsed horizon) and the
# observation must be dropped rather than silently measured over the wrong
# span (or recorded as a fake 0.0 when both ends snap to the same last bar).
MAX_SNAP_GAP_DAYS = 7

# A forward return is dropped as bad price data only when BOTH hold: the start
# bar disagrees with the price the snapshot itself recorded by more than this
# factor, AND the return is extreme (above RET_IMPLAUSIBLE_HIGH or below
# RET_IMPLAUSIBLE_LOW). Disagreement alone is not evidence: a split-adjusted
# parquet keeps start and end on one basis, so CFNB (50x) and TOP (5x) carry
# valid returns. On 2026-09-13 GRKZF's parquet held a $0.001 close for
# 2026-08-14 against a recorded $23.35 -- a +1,552,400% "return" that swamped
# every mean it entered (the PASS bucket +1,440%, Consumer Cyclical +196%).
START_PRICE_MAX_RATIO = 5.0
# consensus_comparison clips model-vs-analyst biases to these percentiles
# before averaging (the median is reported unclipped).
BIAS_WINSOR_PCT = 1
RET_IMPLAUSIBLE_HIGH = 1.0
RET_IMPLAUSIBLE_LOW = -0.9

# A return sidecar is reused as-is only when it priced at least this share of
# the snapshot's tickers. Below it, the missing tickers are re-fetched and
# merged in on every run (the priced ones stay frozen). Matured returns are
# immutable, so a sidecar written on a night when a third of the price
# downloads failed would otherwise measure that date on two thirds of the
# universe forever. Delistings keep a sidecar a little short of 1.0 for good,
# so the floor sits below the ~5% a 90-day window loses to them.
MIN_RETURN_COVERAGE = 0.90

# Sidecar format. 2 = delisted names measured to their last close (see
# terminal_returns). 3 = the window the returns were measured over is recorded
# (``eval_date`` + ``bench_last_bar``), so a truncated freeze is auditable and
# repairable. A sidecar written by an older method is topped up once: only its
# missing tickers are fetched, its frozen returns stay — EXCEPT that a sidecar
# which cannot prove its eval date had traded is recomputed outright, since its
# frozen returns may cover a short window (see sidecar_window_settled).
# 4 = the bar rules in data.price_store.select_window: valid closes only (a
# NaN-close row is not a bar), an as-of start, an end each ticker's own series
# reaches, and no spike or dead-quote window. Method-3 files froze all four
# faults (VSCO measured to a bar two days short, GRKZF's $0.001 print as
# -99.99%, LendingClub's forward-filled Tiingo series as 0%), so a settled
# older sidecar is recomputed outright, once, rather than topped up. A ticker
# that was trading at the snapshot but whose series has not reached the eval
# date yet is listed in ``pending`` and keeps the sidecar open until it does.
SIDECAR_METHOD = 4

# Delistings (survivorship). A ticker Yahoo dropped is measured from Tiingo's
# history (scripts/backtest_cloud.py backfill-prices), and one whose series
# ends inside the window is a confirmed delisting listed in
# <prices_dir>/_backfill.json. Its return runs to the last close, and the
# proceeds are reinvested in the benchmark until the eval date (CRSP style),
# so a take-out counts as its deal price rather than vanishing. On the
# 2026-07..09 corpus the dropped names were overwhelmingly acquisitions
# (EA, TMHC, NFBK, LEG, TWO, NSA, AVB...). A last close that collapsed —
# below DELIST_PERF_RATIO of the start price or below DELIST_PERF_MIN_PRICE —
# is treated as a performance delisting and takes Shumway's (1997) -30%
# delisting return on top, since the last print of a failing stock overstates
# what holders recovered.
BACKFILL_MANIFEST = '_backfill.json'
DELIST_PERF_RATIO = 0.5
DELIST_PERF_MIN_PRICE = 1.0
DELIST_PERF_RETURN = -0.30


def implausible_forward_return(snapshot_price, fwd):
    """True when *fwd* (a ``_fwd`` entry) is almost surely a bad price bar."""
    start = (fwd or {}).get('start_price')
    ret = (fwd or {}).get('ret')
    if not isinstance(snapshot_price, (int, float)) or isinstance(snapshot_price, bool):
        return False
    if not (start and snapshot_price and start > 0 and snapshot_price > 0
            and isinstance(ret, (int, float))):
        return False
    ratio = max(snapshot_price / start, start / snapshot_price)
    return (ratio > START_PRICE_MAX_RATIO
            and (ret > RET_IMPLAUSIBLE_HIGH or ret < RET_IMPLAUSIBLE_LOW))


def _fallback_period(run_dt):
    """Smallest yfinance period string that reaches back to run_dt."""
    import pandas as pd
    days_back = (pd.Timestamp.now() - run_dt).days
    for days, period in ((300, '1y'), (650, '2y'), (1750, '5y')):
        if days_back <= days:
            return period
    return 'max'


def fetch_forward_returns(tickers, run_date_str, horizon_days, yf_client,
                          prices_dir=None):
    """
    Compute forward returns for each ticker + SPY from run_date to
    run_date + horizon_days.

    When *prices_dir* is supplied and a per-ticker Parquet file exists there,
    it is used directly (fast, no network).  Falls back to yf_client for any
    ticker not found locally.

    The local parquets are read in ONE DuckDB scan
    (``data.price_store.window_closes``) rather than one open per ticker;
    only tickers it could not answer for fall through to the per-ticker
    pandas/yfinance path below.  Both paths select the same bars and
    apply the same rules (``data.price_store.select_window``): valid closes
    only, an as-of start, an end the series itself reaches, and no spike or
    dead-quote window.

    Returns:
        dict: {ticker: {'ret': float, 'start': float, 'end': float}}
        None for tickers where data is unavailable.
    """
    import pandas as pd

    run_dt  = pd.Timestamp(run_date_str)
    eval_dt = run_dt + pd.Timedelta(days=horizon_days)
    returns = {}

    all_tickers = list(set(tickers + [BENCHMARK]))

    # --- Bulk local-parquet path: one scan for every ticker at once ---
    if prices_dir:
        try:
            bulk = window_closes(prices_dir, run_dt.date(), eval_dt.date(),
                                 tickers=all_tickers,
                                 max_gap_days=MAX_SNAP_GAP_DAYS)
        except Exception as e:
            logger.warning("bulk price query failed (%s); reading per ticker", e)
            bulk = None
        if bulk is not None:
            for ticker, px in bulk.items():
                start_price, end_price = px['start'], px['end']
                ret = (end_price - start_price) / start_price
                if math.isfinite(ret):
                    returns[ticker] = {'ret': ret, 'start': start_price,
                                       'end': end_price}
            # Confirmed delistings inside the window: measured to the last
            # close instead of dropped (survivorship, see terminal_returns).
            delisted = load_backfill_manifest(prices_dir)['delisted']
            gone = [t for t in all_tickers if t not in returns and t in delisted]
            if gone:
                try:
                    returns.update(terminal_returns(prices_dir, gone, run_dt,
                                                    eval_dt, delisted))
                except Exception as e:
                    logger.warning("delisting returns failed for %s +%dd (%s)",
                                   run_date_str, horizon_days, e)
            # A ticker with a parquet on disk is settled by the scan, answered
            # or not — the per-ticker path would re-read the same file and
            # reach the same verdict. Only tickers with no local file fall
            # through to yfinance, which is what the per-ticker path did.
            local = {os.path.basename(p)[:-len('.parquet')]
                     for p in parquet_paths(prices_dir, all_tickers)}
            all_tickers = [t for t in all_tickers
                           if t not in returns and t not in local]

    for ticker in all_tickers:
        try:
            hist = None

            # --- Local parquet path (preferred) ---
            if prices_dir:
                parquet = os.path.join(prices_dir, f"{ticker}.parquet")
                if os.path.exists(parquet):
                    df = pd.read_parquet(parquet)[['Close']].sort_index()
                    df.index = pd.to_datetime(df.index).tz_localize(None)
                    hist = df['Close']

            # --- Live yfinance fallback (skipped with no client: the
            # cloud backtest downloads every price first and measures
            # offline, so a delisted name is not re-fetched every week) ---
            if hist is None:
                if yf_client is None:
                    continue
                hist = yf_client.fetch_history(
                    ticker, period=_fallback_period(run_dt))
                if hist is None or len(hist) < 10:
                    continue

            # Normalise index timezone
            if hasattr(hist.index, 'tz') and hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)

            # The same bar rules as the bulk scan (data.price_store
            # .select_window): valid closes only, an as-of start, the end
            # within MAX_SNAP_GAP_DAYS and reached by the series itself, no
            # spike or dead-quote window.
            px = select_window(hist, run_dt, eval_dt,
                               max_gap_days=MAX_SNAP_GAP_DAYS)
            if px is None:
                continue
            start_price, end_price = px['start'], px['end']
            ret = (end_price - start_price) / start_price
            if math.isfinite(ret):
                returns[ticker] = {
                    'ret':   ret,
                    'start': start_price,
                    'end':   end_price,
                }
        except Exception as e:
            logger.debug('%s: forward return %s +%dd failed (%s)',
                         ticker, run_date_str, horizon_days, e)
            continue

    return returns


# ---------------------------------------------------------------------------
# Forward-return annotation (shared by measure + calibrate)
# ---------------------------------------------------------------------------

def is_matured(run_date_str, horizon_days, today=None):
    """True if a snapshot's forward-return window has fully elapsed.

    A (snapshot, horizon) pair is matured when ``run_date + horizon <= today``.
    Immature pairs MUST NOT be fetched: fetch_forward_returns uses a
    nearest-date lookup that would silently return the last available price
    (a truncated, wrong "forward return") for a future eval date.
    """
    today = today or date.today()
    run_dt = date.fromisoformat(str(run_date_str)[:10])
    return run_dt + timedelta(days=horizon_days) <= today


# Whether the market has actually traded through a pair's eval date.
#
# is_matured() only says the CALENDAR has passed. It does not say the prices
# have: measuring the moment a horizon matures picks up whatever bar is nearest
# within MAX_SNAP_GAP_DAYS, and when the eval date is a Sunday that is the
# Friday before — a 28-day window recorded as a 30-day return, then frozen
# forever by the sidecar. The weekly routine runs on Sundays, so the newest
# matured date's eval date IS a Sunday every single week. A pair whose
# benchmark has not reached the eval date is therefore deferred, not measured.
SETTLED, UNSETTLED, UNKNOWN = 'settled', 'unsettled', 'unknown'

_BAR_CACHE = {}


def _last_bar_date(prices_dir, ticker):
    """Last valid-close date in ``<prices_dir>/<ticker>.parquet``, or None.

    A trailing NaN-close row (an unfinished session) is not a bar: counting
    it once declared 2026-07-08 +90d settled with no benchmark close to
    measure it by. Caches on the file's mtime: the
    benchmark is asked for once per (snapshot, horizon) across a whole corpus.
    """
    if not prices_dir:
        return None
    path = os.path.join(prices_dir, f'{ticker}.parquet')
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    hit = _BAR_CACHE.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    last = None
    try:
        span = valid_span(path)
        if span:
            last = span[1]
    except Exception as e:
        logger.warning('unreadable price index %s (%s)', path, e)
    _BAR_CACHE[path] = (mtime, last)
    return last


def eval_date_for(run_date_str, horizon_days):
    """The target date a (snapshot, horizon) pair is measured to."""
    return (date.fromisoformat(str(run_date_str)[:10])
            + timedelta(days=horizon_days))


def benchmark_settlement(prices_dir, run_date_str, horizon_days,
                         benchmark=BENCHMARK):
    """``(state, last_bar)``: has the benchmark traded through the eval date?

    SETTLED    the benchmark has a bar on or after the eval date, so the
               nearest-bar search has seen both sides of the target and the
               measurement may be frozen.
    UNSETTLED  its bars stop short: the window would be truncated (and the
               truncation frozen), so the pair is deferred to a later run.
    UNKNOWN    no local benchmark parquet to judge by — behave as before.
    """
    last = _last_bar_date(prices_dir, benchmark)
    if last is None:
        return UNKNOWN, None
    target = eval_date_for(run_date_str, horizon_days)
    return (SETTLED if last >= target else UNSETTLED), last


def sidecar_window_settled(cached):
    """True when a sidecar records that its own eval date had traded.

    Sidecars written before SIDECAR_METHOD 3 carry no such record, so their
    frozen returns cannot be told apart from a window truncated back to the
    last bar that existed when they were written.
    """
    cached = cached or {}
    ev, last = cached.get('eval_date'), cached.get('bench_last_bar')
    if not ev or not last:
        return False
    return str(last)[:10] >= str(ev)[:10]


def sidecar_window_ok(cached):
    """Whether *cached* may be trusted not to hold a truncated window.

    True when it records a settled eval date, and also when it records that no
    local price corpus existed to judge by (``window_unverified``). The guard
    is a property of the local parquets — proving settlement through a live
    client would cost a benchmark fetch on every reuse, which is exactly what
    the sidecar exists to avoid — so a run with no ``--prices-dir`` keeps the
    behaviour it always had. The weekly routine always passes one, so there the
    guard always applies.
    """
    cached = cached or {}
    return bool(cached.get('window_unverified')) or sidecar_window_settled(cached)


_MANIFEST_CACHE = {}


def load_backfill_manifest(prices_dir):
    """``{'delisted': {ticker: {last_date, last_close, source}}, 'backfilled': [..]}``
    from ``<prices_dir>/_backfill.json``; empty when absent or unreadable."""
    empty = {'delisted': {}, 'backfilled': []}
    if not prices_dir:
        return empty
    path = os.path.join(prices_dir, BACKFILL_MANIFEST)
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return empty
    hit = _MANIFEST_CACHE.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        with open(path, encoding='utf-8') as f:
            body = json.load(f)
        man = {'delisted': dict(body.get('delisted') or {}),
               'backfilled': list(body.get('backfilled') or [])}
    except (OSError, ValueError) as e:
        logger.warning('unreadable backfill manifest %s (%s); ignoring it', path, e)
        man = empty
    _MANIFEST_CACHE[path] = (mtime, man)
    return man


def delisting_kind(start, last_close):
    """'performance' for a collapsed last print, else 'merger'."""
    if last_close < DELIST_PERF_MIN_PRICE or last_close < DELIST_PERF_RATIO * start:
        return 'performance'
    return 'merger'


def terminal_returns(prices_dir, tickers, run_dt, eval_dt, delisted):
    """Forward returns for confirmed delistings inside ``(run_dt, eval_dt)``.

    For each ticker in *delisted* whose last trading day falls on/after the
    snapshot and before the eval date (the bulk path, which requires a series
    to reach the eval date, answers none of them): start = the snapshot's
    as-of bar, end =
    the last close (Shumway haircut for a performance delisting), and the
    proceeds ride the benchmark from the delisting to the eval date.

    Returns ``{ticker: {'ret', 'start', 'end', 'delisted': {'date', 'kind'}}}``.
    """
    out = {}
    run_d, eval_d = run_dt.date(), eval_dt.date()
    groups = defaultdict(list)          # last_date -> tickers
    for t in tickers:
        info = delisted.get(t)
        if not info or not info.get('last_date'):
            continue
        last = date.fromisoformat(str(info['last_date'])[:10])
        if run_d <= last < eval_d:
            groups[last].append(t)
    if not groups:
        return out
    for last, group in sorted(groups.items()):
        px = window_closes(prices_dir, run_d, last, tickers=group,
                           max_gap_days=MAX_SNAP_GAP_DAYS) or {}
        bench = window_closes(prices_dir, last, eval_d, tickers=[BENCHMARK],
                              max_gap_days=MAX_SNAP_GAP_DAYS) or {}
        b = bench.get(BENCHMARK)
        if not b:
            logger.warning('%s: no %s bars around %s — delisted %s left unmeasured',
                           run_d, BENCHMARK, last, ', '.join(sorted(group)))
            continue
        carry = b['end'] / b['start']
        for t in group:
            p = px.get(t)
            if not p:
                continue
            start, last_close = p['start'], p['end']
            # A departure whose reason or first price off the exchange is on
            # file (scripts/sec_prices.py) uses them; the rest are inferred.
            kind = delisted[t].get('kind') or delisting_kind(start, last_close)
            haircut = delisted[t].get('delist_return')
            if haircut is None:
                haircut = DELIST_PERF_RETURN if kind == 'performance' else 0.0
            end_value = last_close * (1 + haircut)
            ret = end_value / start * carry - 1
            if math.isfinite(ret):
                out[t] = {'ret': ret, 'start': start, 'end': end_value,
                          'delisted': {'date': last.isoformat(), 'kind': kind}}
    return out


def _returns_sidecar_path(cache_dir, run_date_str, horizon_days):
    return os.path.join(cache_dir, f"{run_date_str}_h{horizon_days}.json")


def _read_sidecar(path, run_date, h, today):
    """A matured sidecar's parsed body, or None (absent, unreadable, immature)."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding='utf-8') as f:
            cached = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning('%s +%dd: unreadable return sidecar %s (%s); recomputing',
                       run_date, h, path, e)
        return None
    if not is_matured(cached.get('run_date', run_date),
                      cached.get('horizon_days', h), today):
        return None
    return cached


def sidecar_is_complete(cached, tickers=(), manifest=None):
    """True when a sidecar may be reused without re-fetching anything.

    It must carry a benchmark return, a recorded coverage at or above
    MIN_RETURN_COVERAGE, and the current SIDECAR_METHOD. A sidecar written
    before coverage was recorded, or by an older method (before delisted
    names were measured), is incomplete: its missing tickers are filled in
    once and the file is rewritten. So is one missing a ticker that the price
    backfill has since resolved (*manifest*, see load_backfill_manifest):
    a delisting confirmed after the sidecar was frozen must still count.

    It must also record that its eval date had actually traded
    (:func:`sidecar_window_settled`); one that cannot prove it may hold a
    window truncated back to whatever bar existed when it was written. And
    it must have no ``pending`` tickers: names trading at the snapshot whose
    series had not reached the eval date when it was written.
    """
    cov = cached.get('coverage')
    if not (isinstance(cached.get('spy_return'), (int, float))
            and isinstance(cov, (int, float)) and cov >= MIN_RETURN_COVERAGE
            and cached.get('method', 1) >= SIDECAR_METHOD
            and sidecar_window_ok(cached)
            and not cached.get('pending')):
        return False
    if manifest:
        have = cached.get('tickers') or {}
        resolved = set(manifest.get('delisted') or ()) | set(manifest.get('backfilled') or ())
        if any(t not in have and t in resolved for t in tickers):
            return False
    return True


def pending_tickers(prices_dir, unpriced, run_date_str, horizon_days):
    """The *unpriced* tickers still worth retrying, sorted.

    A ticker counts when its series held a valid close on or after the
    snapshot date (it was trading) but stops before the eval date: the
    window is not yet measurable, and freezing the sidecar without it would
    leave it out for good. A file that ended before the snapshot, or has no
    valid close at all, is final and not pending.
    """
    if not prices_dir or not unpriced:
        return []
    last = last_valid_dates(prices_dir, unpriced) or {}
    run_d = date.fromisoformat(str(run_date_str)[:10])
    eval_d = eval_date_for(run_date_str, horizon_days)
    return sorted(t for t, d in last.items() if run_d <= d < eval_d)


def annotate_snapshot_returns(snapshot, horizons, yf_client, prices_dir=None,
                              cache_dir='output/returns', today=None):
    """Annotate one snapshot's rows in place with forward returns per horizon.

    For each MATURED horizon ``h`` (run_date + h <= today), every row that has
    price data gets::

        row['_fwd'][h] = {'excess_return', 'ret', 'end_price', 'spy_return'}

    Immature horizons are skipped entirely (no key written) so callers can
    distinguish "not matured yet" from "no price data".  Forward returns depend
    only on (date, horizon, ticker) — never on scoring params — so this is
    computed once per snapshot, outside any parameter sweep.

    Cache-aware: reads/writes a per-(date, horizon) sidecar JSON at
    ``cache_dir/{date}_h{horizon}.json``.  Matured historical returns are
    immutable, so a complete sidecar (see :func:`sidecar_is_complete`) is
    reused without refetching.  An incomplete one keeps every return it holds
    and only its missing tickers are fetched and merged in.  Only matured
    pairs are ever written, and any sidecar is re-validated against
    is_matured on read (a stale immature file is ignored).

    Excess returns need the benchmark: a (date, horizon) whose SPY return
    cannot be computed is left unannotated and uncached (``None`` in the
    result), never measured against an assumed 0%.

    Per-horizon counts land in ``snapshot['_fwd_stats'][h]`` (requested,
    priced, implausible, coverage, cached) for the measure summary.

    Returns:
        dict {horizon: n_rows_annotated}, with ``None`` for immature horizons
        and for horizons with no benchmark return.
    """
    today = today or date.today()
    run_date = snapshot.get('date')
    rows = snapshot.get('results', [])
    out = {}
    if not run_date or not rows:
        return {h: None for h in horizons}
    tickers = sorted({r['ticker'] for r in rows if r.get('ticker')})
    stats_by_h = snapshot.setdefault('_fwd_stats', {})

    for h in horizons:
        if not is_matured(run_date, h, today):
            out[h] = None
            continue

        # The calendar has passed; has the market? Freezing a pair whose
        # benchmark has not reached the eval date would freeze a short window.
        settlement, bench_last = benchmark_settlement(prices_dir, run_date, h)
        if settlement == UNSETTLED:
            logger.info('%s +%dd: %s bars end %s, before the %s eval date — '
                        'deferred, nothing measured or frozen', run_date, h,
                        BENCHMARK, bench_last, eval_date_for(run_date, h))
            stats_by_h[h] = {'requested': len(tickers), 'priced': 0,
                             'implausible': 0, 'coverage': 0.0, 'cached': False,
                             'unsettled': True,
                             'bench_last_bar': bench_last.isoformat()}
            out[h] = None
            continue

        path = _returns_sidecar_path(cache_dir, run_date, h) if cache_dir else None
        cached = _read_sidecar(path, run_date, h, today) if path else None
        from_cache = cached is not None and sidecar_is_complete(
            cached, tickers, load_backfill_manifest(prices_dir))

        # The method a rewritten file may claim: one carried over from an older
        # method without a recompute (nothing to judge settlement by) keeps
        # its old number, so a later run with local prices still recomputes it.
        write_method = SIDECAR_METHOD
        if from_cache:
            ticker_returns = cached.get('tickers', {})
            spy_ret = cached['spy_return']
        else:
            # Keep every return an earlier run froze; fetch only the rest —
            # unless the sidecar cannot prove its eval date had traded, in
            # which case its returns may cover a truncated window and the pair
            # is recomputed outright. Only done when the benchmark says the
            # window is now settled, so a repair never trades a frozen
            # measurement for a worse one.
            stale_method = (cached is not None
                            and cached.get('method', 1) < SIDECAR_METHOD)
            if cached is None:
                reuse = False
            elif sidecar_window_ok(cached) and not stale_method:
                reuse = True
            elif settlement == SETTLED:
                reuse = False
                if stale_method:
                    logger.info('%s +%dd: sidecar written by method %s; '
                                'recomputing it under method %d (%s)', run_date, h,
                                cached.get('method', 1), SIDECAR_METHOD, path)
                else:
                    logger.warning('%s +%dd: sidecar records no settled eval date; '
                                   'recomputing it rather than topping it up (%s)',
                                   run_date, h, path)
            else:
                reuse = True        # nothing to judge by; keep what we have
                if stale_method:
                    write_method = cached.get('method', 1)
            known = dict((cached or {}).get('tickers') or {}) if reuse else {}
            wanted = [t for t in tickers if t not in known]
            raw = fetch_forward_returns(wanted, run_date, h, yf_client,
                                        prices_dir=prices_dir)
            # ONE benchmark for the whole cross-section. The benchmark return
            # is a property of the (date, horizon), not of a row: a top-up
            # used to measure its new rows against a freshly fetched SPY while
            # the frozen rows kept an older one, leaving two benchmarks inside
            # one snapshot and making each row's excess_return incomparable.
            # A settled sidecar's frozen value is the immutable truth and the
            # new rows join it; otherwise the fresh one governs every row.
            fresh = (raw.get(BENCHMARK) or {}).get('ret')
            pinned = cached.get('spy_return') if (reuse and cached) else None
            if isinstance(pinned, (int, float)):
                spy_ret = pinned
            elif isinstance(fresh, (int, float)):
                spy_ret = fresh
            else:
                logger.warning('%s +%dd: no %s return (price data missing or '
                               'short) — horizon left unmeasured, nothing cached',
                               run_date, h, BENCHMARK)
                stats_by_h[h] = {'requested': len(tickers), 'priced': 0,
                                 'implausible': 0, 'coverage': 0.0,
                                 'cached': False, 'no_benchmark': True}
                out[h] = None
                continue
            ticker_returns = known
            for t, v in raw.items():
                if t == BENCHMARK:
                    continue
                ticker_returns[t] = {
                    'excess_return': v['ret'] - spy_ret,
                    'ret': v['ret'],
                    'start_price': v['start'],
                    'end_price': v['end'],
                    'spy_return': spy_ret,
                }
                if v.get('delisted'):
                    ticker_returns[t]['delisted'] = v['delisted']
            # Re-derive every carried-over entry against the pinned benchmark
            # too, so a file an older top-up left holding two SPY returns is
            # repaired the first time it is opened.
            for v in ticker_returns.values():
                if isinstance(v.get('ret'), (int, float)):
                    v['spy_return'] = spy_ret
                    v['excess_return'] = v['ret'] - spy_ret

        n_priced = sum(1 for t in tickers if t in ticker_returns)
        coverage = n_priced / len(tickers) if tickers else 0.0
        pending = pending_tickers(prices_dir, [t for t in tickers
                                               if t not in ticker_returns],
                                  run_date, h)

        # Persist anything non-empty, with its coverage: the priced returns
        # are frozen from now on, and a sidecar below MIN_RETURN_COVERAGE is
        # topped up on the next run rather than reused as-is. An empty set
        # means the price data didn't reach the eval date — nothing to freeze.
        # A top-up that found nothing new leaves the file alone, so a pair
        # held below the floor by delistings does not churn the archive weekly.
        changed = (cached is None or 'coverage' not in cached
                   or n_priced != cached.get('n_priced')
                   or cached.get('method', 1) != write_method
                   # a file with no window record gets one, once
                   or (bench_last is not None
                       and not sidecar_window_settled(cached))
                   or pending != sorted(cached.get('pending') or []))
        if path and ticker_returns and not from_cache and changed:
            try:
                os.makedirs(cache_dir, exist_ok=True)
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump({
                        'run_date': run_date,
                        'horizon_days': h,
                        # The window these returns actually cover. bench_last
                        # >= eval_date is what makes the freeze trustworthy.
                        'eval_date': eval_date_for(run_date, h).isoformat(),
                        'bench_last_bar': (bench_last.isoformat()
                                           if bench_last else None),
                        # No local benchmark parquet to judge settlement by;
                        # see sidecar_window_ok.
                        'window_unverified': bench_last is None,
                        'computed_at': (cached or {}).get('computed_at', today.isoformat()),
                        'updated_at': today.isoformat(),
                        'method': write_method,
                        'spy_return': spy_ret,
                        'n_requested': len(tickers),
                        'n_priced': n_priced,
                        'coverage': round(coverage, 6),
                        'pending': pending,
                        'tickers': ticker_returns,
                    }, f, sort_keys=True)
            except OSError as e:
                logger.warning('%s +%dd: could not write return sidecar %s (%s)',
                               run_date, h, path, e)
        if coverage < MIN_RETURN_COVERAGE:
            logger.warning('%s +%dd: forward returns for %d of %d ticker(s) '
                           '(%.1f%%, floor %.0f%%)', run_date, h, n_priced,
                           len(tickers), 100 * coverage, 100 * MIN_RETURN_COVERAGE)

        # 3. Annotate rows in place (horizon-keyed). Applied here rather than
        # when computing, so returns cached before the guard existed are
        # filtered too.
        n = 0
        dropped = []
        for r in rows:
            t = r.get('ticker')
            fr = ticker_returns.get(t) if t else None
            if fr is None:
                continue
            if implausible_forward_return(r.get('price'), fr):
                dropped.append(t)
                continue
            r.setdefault('_fwd', {})[h] = fr
            n += 1
        if dropped:
            logger.warning('%s +%dd: dropped %d forward return(s) with a start bar >%gx off '
                           'the snapshot price and an extreme return: %s', run_date, h,
                           len(dropped), START_PRICE_MAX_RATIO, ', '.join(sorted(dropped)))
        stats_by_h[h] = {'requested': len(tickers), 'priced': n_priced,
                         'implausible': len(dropped), 'coverage': round(coverage, 4),
                         'cached': from_cache,
                         'pending': len(cached.get('pending') or []) if from_cache
                         else len(pending)}
        out[h] = n

    return out


# ---------------------------------------------------------------------------
# Corpus consistency + readiness (shared by measure / calibrate / readiness)
# ---------------------------------------------------------------------------

def _spearman(xs, ys):
    """Spearman rho via the tie-averaged rank() (same formula as gates_corr)."""
    n = len(xs)
    if n < 2:
        return 0.0
    rank_x = rank(xs)
    rank_y = rank(ys)
    d_sq = sum((a - b) ** 2 for a, b in zip(rank_x, rank_y, strict=False))
    return 1 - (6 * d_sq) / (n * (n ** 2 - 1))


def snapshot_is_current(snapshot):
    """(ok, missing_fields): does the snapshot carry every current gate field?

    A field counts as present when ANY row has a non-None value — many gates
    are legitimately sparse (sector-inapplicable, short histories), so a
    per-row check would reject everything. A field absent from every row means
    the snapshot predates that gate: a re-score would silently score it 0 and
    the stored composite came from a different model.
    """
    from scripts.scoring import GATES
    rows = snapshot.get('results') or []
    fields = sorted({g.field for g in GATES})
    missing = [f for f in fields
               if not any(r.get(f) is not None for r in rows)]
    return (not missing), missing


def parse_since(value):
    """CLI --since: None/'' → MIN_CONSISTENT_DATE; 'none' → no floor; else a date."""
    if value is None or value == '':
        return MIN_CONSISTENT_DATE
    if str(value).lower() == 'none':
        return None
    return date.fromisoformat(str(value)[:10])


def filter_snapshot_dates(snapshot_dates, since=MIN_CONSISTENT_DATE):
    """Drop snapshot dates before *since* (None = keep all)."""
    if since is None:
        return list(snapshot_dates)
    return [d for d in snapshot_dates if d >= since]


def _filter_consistent_snapshots(snapshots, since=MIN_CONSISTENT_DATE):
    """Split loaded snapshots into (kept, [(date, reason), ...]).

    Drops snapshots dated before *since* and snapshots that fail
    snapshot_is_current, so measure/calibrate operate on ONE model.
    """
    kept, skipped = [], []
    for snap in snapshots:
        ds = str(snap.get('date') or '')[:10]
        try:
            d = date.fromisoformat(ds)
        except ValueError:
            skipped.append((ds or '?', 'no parseable date'))
            continue
        if since is not None and d < since:
            skipped.append((ds, f'dated before {since} (--since)'))
            continue
        ok, missing = snapshot_is_current(snap)
        if not ok:
            shown = ', '.join(missing[:4]) + (' …' if len(missing) > 4 else '')
            skipped.append((ds, f'missing gate fields: {shown}'))
            continue
        kept.append(snap)
    return kept, skipped


def readiness_report(snapshot_dates, horizons, today=None, train_size=3,
                     test_size=1, min_effective_n=MIN_EFFECTIVE_N,
                     ic_periods=IC_SIGNIFICANCE_PERIODS):
    """Per-horizon evidence census from snapshot DATES alone.

    For each horizon h the dict holds:
      n_snapshots / n_matured  snapshots, and those with run_date + h <= today
      span_days                first → last matured snapshot
      effective_n              span_days // h + 1: independent periods — the
                               number that matters, not the window count
      spaced_matured           matured dates spaced >= h apart; de-overlapped
                               walk-forward needs train_size + test_size
      date_walk_forward        when the (train+test)-th spaced date matures
      date_calibrate           when effective_n reaches min_effective_n
      date_ic_test             when effective_n reaches ic_periods
    Milestone dates assume snapshots keep arriving and are None once reached.
    """
    today = today or date.today()
    dates = sorted(snapshot_dates)
    first = dates[0] if dates else None
    out = {}
    for h in horizons:
        matured = [d for d in dates if is_matured(d.isoformat(), h, today)]
        span = (matured[-1] - matured[0]).days if matured else 0
        eff = (span // h + 1) if matured else 0
        spaced = _spaced_dates(dates, h)
        spaced_matured = [d for d in spaced
                          if is_matured(d.isoformat(), h, today)]
        need_spaced = train_size + test_size

        def when(k, _h=h):
            # The k-th spaced date sits at first + (k-1)*h and matures h later.
            return (first + timedelta(days=k * _h)) if first else None

        out[h] = {
            'n_snapshots': len(dates),
            'n_matured': len(matured),
            'span_days': span,
            'effective_n': eff,
            'spaced_matured': len(spaced_matured),
            'spaced_needed': need_spaced,
            'date_walk_forward': (None if len(spaced_matured) >= need_spaced
                                  else when(need_spaced)),
            'date_calibrate': (None if eff >= min_effective_n
                               else when(min_effective_n)),
            'date_ic_test': None if eff >= ic_periods else when(ic_periods),
        }
    return out


def print_readiness(report):
    """Console table for readiness_report output."""
    def ds(v):
        return 'ready' if v is None else v.isoformat()
    print(f"\n  {'Horizon':<8s} {'Matured':>8s} {'Span d':>7s} {'Eff n':>6s} "
          f"{'Spaced':>9s} {'Walk-fwd':>12s} "
          f"{'Calibrate':>12s} {'IC test':>12s}")
    print(f"  {'':<8s} {'':>8s} {'':>7s} {'':>6s} {'(need)':>9s} "
          f"{'ready':>12s} {'(eff n>=%d)' % MIN_EFFECTIVE_N:>12s} "
          f"{'(eff n>=%d)' % IC_SIGNIFICANCE_PERIODS:>12s}")
    print(f"  {'-' * 80}")
    for h in sorted(report):
        r = report[h]
        print(f"  {h:<8d} {r['n_matured']:>8d} {r['span_days']:>7d} "
              f"{r['effective_n']:>6d} "
              f"{'%d (%d)' % (r['spaced_matured'], r['spaced_needed']):>9s} "
              f"{ds(r['date_walk_forward']):>12s} "
              f"{ds(r['date_calibrate']):>12s} {ds(r['date_ic_test']):>12s}")
    print("  Eff n = span // horizon + 1: daily snapshots over one horizon are "
          "ONE observation, whatever the window count.")


def composite_ic_summary(all_metrics):
    """Per-snapshot Spearman IC of _composite_score vs forward EXCESS return.

    Fama–MacBeth style: one IC per (snapshot, horizon), then the mean, the
    share positive, and a t-stat on the EFFECTIVE independent sample
    (span // horizon + 1) rather than the snapshot count — daily snapshots
    over one horizon are one observation. ``bootstrap`` is a stationary block
    bootstrap of the IC series (``models.inference.bootstrap_mean``; blocks of
    one horizon's snapshots): a 90% CI and a two-sided p for the mean, seeded
    per horizon so a summary is reproducible. Returns {horizon: {...}}; empty
    when no (snapshot, horizon) has >= 10 usable rows.
    """
    by_h = defaultdict(list)   # horizon -> [(run_date, ic)]
    for m in all_metrics:
        xs, ys = [], []
        for d in m['details']:
            s, ex = d.get('_composite_score'), d.get('excess_return')
            if (isinstance(s, (int, float)) and not isinstance(s, bool)
                    and isinstance(ex, (int, float)) and math.isfinite(s)
                    and math.isfinite(ex)):
                xs.append(float(s))
                ys.append(float(ex))
        if len(xs) >= 10:
            by_h[m['horizon']].append((m['run_date'], _spearman(xs, ys)))
    out = {}
    for h, pairs in by_h.items():
        pairs.sort()
        ics = np.array([ic for _, ic in pairs])
        d0 = date.fromisoformat(str(pairs[0][0])[:10])
        d1 = date.fromisoformat(str(pairs[-1][0])[:10])
        eff = (d1 - d0).days // h + 1
        dates = [date.fromisoformat(str(d)[:10]) for d, _ in pairs]
        mean = float(np.mean(ics))
        sd = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
        out[h] = {
            'n_snapshots': len(ics),
            'mean_ic': mean,
            'median_ic': float(np.median(ics)),
            'frac_positive': float(np.mean(ics > 0)),
            'effective_n': eff,
            't_stat_effective': (mean / sd * math.sqrt(eff)) if sd > 0 else None,
            'first': pairs[0][0],
            'last': pairs[-1][0],
            'bootstrap': bootstrap_mean(ics, block_length(dates, h), seed=h),
        }
    return out


def _ic_panels(all_metrics):
    """{horizon: [(tickers, scores, excess), ...]} in date order, for the
    permutation test. Same row filter and 10-row floor as composite_ic_summary."""
    by_h = defaultdict(list)
    for m in sorted(all_metrics, key=lambda m: str(m['run_date'])):
        tk, xs, ys = [], [], []
        for d in m['details']:
            s, ex, t = d.get('_composite_score'), d.get('excess_return'), d.get('ticker')
            if (t and isinstance(s, (int, float)) and not isinstance(s, bool)
                    and isinstance(ex, (int, float)) and math.isfinite(s)
                    and math.isfinite(ex)):
                tk.append(t)
                xs.append(float(s))
                ys.append(float(ex))
        if len(xs) >= 10:
            by_h[m['horizon']].append((tk, xs, ys))
    return by_h


def composite_ic_permutation(all_metrics, n_perm=DEFAULT_N_PERM, seed=0):
    """{horizon: ticker-permutation test of the mean composite IC}.

    Answers "how often would scores carrying no information post this mean
    IC on these very return paths?" (``models.inference.ic_permutation_test``:
    one permutation of tickers across every snapshot, so the overlap between
    daily snapshots stays in the null). Empty when ``n_perm`` is 0.
    """
    if not n_perm:
        return {}
    out = {}
    for h, panels in _ic_panels(all_metrics).items():
        res = ic_permutation_test(panels, n_perm=n_perm, seed=seed + h)
        if res:
            out[h] = res
    return out


def sector_ic_breakdown(all_metrics, n_perm=0, seed=0):
    """{horizon: where the composite IC comes from} (``models.ic_decomposition``).

    Splits each snapshot's IC into ranking within sectors and industries,
    the sector tilt on its own, and the IC a sector-neutralised score would
    have earned on the same raw returns; then bootstraps each series, averages
    it per independent period and per sector. ``n_perm`` > 0 adds a
    same-sector ticker-permutation test of the within-sector IC. Rows need a
    finite score and excess return, as in ``composite_ic_summary``.
    """
    by_h = defaultdict(list)
    for m in sorted(all_metrics, key=lambda m: str(m['run_date'])):
        tk, sec, ind, xs, ys = [], [], [], [], []
        for d in m['details']:
            s, ex = d.get('_composite_score'), d.get('excess_return')
            if (isinstance(s, (int, float)) and not isinstance(s, bool)
                    and isinstance(ex, (int, float)) and math.isfinite(s)
                    and math.isfinite(ex)):
                tk.append(d.get('ticker'))
                sec.append(d.get('sector'))
                ind.append(d.get('industry'))
                xs.append(float(s))
                ys.append(float(ex))
        by_h[m['horizon']].append((m['run_date'], tk, sec, ind, xs, ys))
    out = {}
    for h, snaps in by_h.items():
        res = decompose([(d, snapshot_components(sec, ind, xs, ys))
                         for d, _, sec, ind, xs, ys in snaps], h)
        if not res:
            continue
        if n_perm:
            res['within_permutation'] = within_permutation_test(
                [(tk, sec, xs, ys) for _, tk, sec, _, xs, ys in snaps if len(xs) >= 10],
                n_perm=n_perm, seed=seed + h)
        out[h] = res
    return out


_SECTOR_IC_LABELS = (
    ('total', 'Total (headline)'),
    ('within_sector', 'Within sector'),
    ('within_industry', 'Within industry'),
    ('between_sector', 'Between sectors'),
    ('sector_neutral', 'Sector-neutral score'),
    ('neutral_minus_total', 'Neutral - total'),
)


def print_sector_ic(sic):
    """stdout: ``sector_ic_breakdown``'s components, periods and sectors."""
    if not sic:
        return
    print("\n  Composite IC by source (within vs between sectors), "
          "block-bootstrap 90% CI:")
    for h in sorted(sic, key=int):
        res = sic[h]
        periods = res['by_period']
        _print_ic_components(h, res, _SECTOR_IC_LABELS)
        perm = res.get('within_permutation')
        if perm:
            print(f"       within-sector permutation: p {perm['p_value']:.3f} "
                  f"(null p95 {perm['null_p95']:+.3f}, {perm['n_perm']} runs)")
        print("       periods: " + ', '.join(
            f"P{p['period']} {p['first']}..{p['last']} ({p['n_snapshots']})" for p in periods))
        if res['per_sector']:
            print(f"       {'Sector (within IC)':<24s} {'IC':>7s} {'90% CI':>19s}")
            for g, b in sorted(res['per_sector'].items(), key=lambda kv: kv[1]['mean']):
                ok = b.get('ci_low') is not None
                ci = f"[{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]" if ok else f"{'n/a':>16s}"
                print(f"       {g[:24]:<24s} {b['mean']:>+7.3f} {ci:>19s}")
    print(f"  (groups under {MIN_GROUP_ROWS} rows are left out; Neutral - total is the "
          "paired gain from removing the sector tilt, on the same raw returns)")


def factor_ic_breakdown(all_metrics):
    """{horizon: the composite IC net of common factors} (``models.factor_ic``).

    Partial rank IC given beta, size, volatility and momentum (then sector
    too), beside the raw IC on the same rows. Rows need a finite score, excess
    return and every factor; ``row_share`` says how many that keeps.
    """
    def num(v):
        return (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool)
                else math.nan)

    by_h = defaultdict(list)
    for m in sorted(all_metrics, key=lambda m: str(m['run_date'])):
        rows = m['details']
        by_h[m['horizon']].append((m['run_date'], snapshot_factor_ic(
            [d.get('sector') for d in rows],
            [num(d.get('_composite_score')) for d in rows],
            [num(d.get('excess_return')) for d in rows],
            {k: [num(d.get(k)) for d in rows] for k in FACTOR_FIELDS})))
    out = {}
    for h, snaps in by_h.items():
        res = summarize(snaps, h)
        if res:
            out[h] = res
    return out


_FACTOR_IC_LABELS = (
    ('raw', 'Raw (same rows)'),
    ('ex_volatility', 'Net of volatility'),
    ('factor_neutral', 'Net of all factors'),
    ('factor_sector_neutral', '  and of sector'),
    ('neutral_minus_raw', 'Net - raw'),
)


def _print_ic_components(h, res, labels):
    """One horizon's component table: mean, bootstrap CI, p, per-period means."""
    comps, periods = res['components'], res['by_period']
    print(f"\n  {int(h)}d  {'Component':<22s} {'Mean':>8s} {'90% CI':>19s} "
          f"{'p':>6s} " + ' '.join(f"{'P' + str(p['period']):>7s}" for p in periods))
    for key, label in labels:
        b = comps.get(key)
        if not b:
            continue
        ok = b.get('ci_low') is not None
        ci = f"[{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]" if ok else f"{'n/a':>16s}"
        p = f"{b['p_value']:.3f}" if ok else 'n/a'
        per = ' '.join(f"{p_[key]:>+7.3f}" if p_.get(key) is not None else f"{'':>7s}"
                       for p_ in periods)
        print(f"       {label:<22s} {b['mean']:>+8.3f} {ci:>19s} {p:>6s} {per}")


def print_factor_ic(fic):
    """stdout: ``factor_ic_breakdown``'s components, periods and factor tilts."""
    if not fic:
        return
    print("\n  Composite IC net of common factors (partial rank IC), "
          "block-bootstrap 90% CI:")
    for h in sorted(fic, key=int):
        res = fic[h]
        _print_ic_components(h, res, _FACTOR_IC_LABELS)
        print(f"       {'Factor':<22s} {'own IC':>8s} {'corr with score':>19s}")
        for key, label in FACTORS:
            f = res['factors'][key]
            own, tilt = (f"{v:+.3f}" if v is not None else 'n/a'
                         for v in (f['ic'], f['score_corr']))
            print(f"       {label:<22s} {own:>8s} {tilt:>19s}")
        print(f"       rows with every factor: {res['row_share']:.0%} of scored rows")
    print("  (Net of all factors is the part of the IC that beta, size, volatility "
          "and momentum do not explain)")


# Top and bottom of the rating ladder for the per-snapshot spread.
SPREAD_TOP = ('BUY', 'LEAN BUY')
SPREAD_BOTTOM = ('PASS',)
MIN_BUCKET_ROWS = 5


def rating_bucket_inference(all_metrics):
    """Block-bootstrap CIs for each rating's per-snapshot mean excess return.

    ``aggregate_buckets`` pools rows across snapshots, so its mean leans on
    the snapshots with the most rows and carries no error bar. Here each
    snapshot contributes one mean per rating (at least MIN_BUCKET_ROWS rows),
    and the series is bootstrapped in horizon-long blocks like the IC.
    ``spread`` is the per-snapshot mean of SPREAD_TOP less that of
    SPREAD_BOTTOM: does the top of the ladder beat the bottom by more than
    noise? Returns {horizon: {rating: bootstrap, ..., 'spread': bootstrap}}.
    """
    series = defaultdict(lambda: defaultdict(list))   # h -> key -> [(date, v)]
    for m in all_metrics:
        rows = defaultdict(list)
        for d in m['details']:
            ex = d.get('excess_return')
            if isinstance(ex, (int, float)) and math.isfinite(ex):
                rows[d.get('rating')].append(ex)
        dt = date.fromisoformat(str(m['run_date'])[:10])
        for rating in RATING_ORDER:
            if len(rows.get(rating, ())) >= MIN_BUCKET_ROWS:
                series[m['horizon']][rating].append((dt, float(np.mean(rows[rating]))))
        top = [x for r in SPREAD_TOP for x in rows.get(r, ())]
        bot = [x for r in SPREAD_BOTTOM for x in rows.get(r, ())]
        if len(top) >= MIN_BUCKET_ROWS and len(bot) >= MIN_BUCKET_ROWS:
            series[m['horizon']]['spread'].append(
                (dt, float(np.mean(top)) - float(np.mean(bot))))
    out = {}
    for h, by_key in series.items():
        out[h] = {}
        for key, pts in by_key.items():
            pts.sort()
            res = bootstrap_mean([v for _, v in pts],
                                 block_length([d for d, _ in pts], h), seed=h)
            if res:
                res['n_snapshots'] = len(pts)
                out[h][key] = res
    return out


def print_rating_inference(inf):
    if not inf:
        return
    top, bot = '+'.join(SPREAD_TOP), '+'.join(SPREAD_BOTTOM)
    print("\n  Per-snapshot mean excess return by rating, block-bootstrap 90% CI:")
    print(f"  {'Horizon':<8s} {'Bucket':<22s} {'Snaps':>6s} {'Mean':>8s} "
          f"{'90% CI':>19s} {'p':>6s} {'Blocks':>7s}")
    for h in sorted(inf, key=int):
        for key in [*RATING_ORDER, 'spread']:
            b = inf[h].get(key)
            if not b:
                continue
            label = f'{top} - {bot}' if key == 'spread' else key
            if b.get('ci_low') is None:
                ci, p = f"{'n/a':>19s}", f"{'n/a':>6s}"
            else:
                ci = f"[{b['ci_low']:>+7.2%}, {b['ci_high']:>+7.2%}]"
                p = f"{b['p_value']:>6.3f}"
            print(f"  {int(h):<8d} {label:<22s} {b['n_snapshots']:>6d} {b['mean']:>+8.2%} "
                  f"{ci} {p} {b['n_blocks']:>7d}")
    print(f"  (no CI under {MIN_BLOCKS} blocks, the independent periods; a CI "
          "over fewer than ~10 understates the uncertainty)")


def print_composite_ic(ic, perm=None):
    if not ic:
        return
    perm = perm or {}
    print("\n  Composite-score rank IC vs forward excess return (one IC per snapshot):")
    print(f"  {'Horizon':<8s} {'Snaps':>6s} {'Mean IC':>8s} {'Med IC':>8s} "
          f"{'IC>0':>6s} {'Eff n':>6s} {'t(eff)':>7s} {'90% CI (boot)':>17s} "
          f"{'p boot':>7s} {'p perm':>7s}")
    for h in sorted(ic):
        s = ic[h]
        t = (f"{s['t_stat_effective']:.2f}"
             if s['t_stat_effective'] is not None else 'n/a')
        b = s.get('bootstrap')
        ok = b and b.get('ci_low') is not None
        ci = f"[{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]" if ok else 'n/a'
        pb = f"{b['p_value']:.3f}" if ok else 'n/a'
        pp = perm.get(h) or perm.get(str(h))
        pp = f"{pp['p_value']:.3f}" if pp else 'n/a'
        print(f"  {h:<8d} {s['n_snapshots']:>6d} {s['mean_ic']:>+8.3f} "
              f"{s['median_ic']:>+8.3f} {s['frac_positive']:>6.0%} "
              f"{s['effective_n']:>6d} {t:>7s} {ci:>17s} {pb:>7s} {pp:>7s}")
    print("  (t uses effective n = span // horizon + 1; |t| >= 2 is the bar "
          "for calling the signal real. p boot: block bootstrap, two-sided. "
          "p perm: ticker permutation, one-sided: how often scores carrying no "
          "information post an IC this high)")


def aggregate_buckets(all_metrics):
    """{horizon: {rating: {n, mean_excess, median_excess, hit_rate}}}."""
    acc = defaultdict(lambda: defaultdict(list))
    for m in all_metrics:
        for d in m['details']:
            ex = d.get('excess_return')
            if isinstance(ex, (int, float)) and math.isfinite(ex):
                acc[m['horizon']][d.get('rating')].append(ex)
    out = {}
    for h, by_rating in acc.items():
        out[h] = {}
        for rating in RATING_ORDER:
            v = by_rating.get(rating)
            if not v:
                continue
            arr = np.array(v)
            out[h][rating] = {
                'n': len(arr),
                'mean_excess': float(np.mean(arr)),
                'median_excess': float(np.median(arr)),
                'hit_rate': float(np.mean(arr > 0)),
            }
    return out


# ---------------------------------------------------------------------------
# Single-run analysis
# ---------------------------------------------------------------------------

def analyze_run(run, horizon_days, yf_client, prices_dir=None,
                cache_dir='output/returns', today=None):
    """
    Analyze one snapshot at one horizon.

    Forward returns come from the shared ``annotate_snapshot_returns`` helper
    (same code path + sidecar cache as calibrate), which also enforces the
    maturity guard — an immature (snapshot, horizon) yields no annotated rows
    rather than silently-truncated returns.

    Returns dict with:
        run_date, horizon, spy_return,
        buckets: {rating: {mean, median, count, alpha, hit_rate}},
        gates_corr: Spearman rho between gates_passed and return,
        fv_metrics: {mae, signed_error, within_20, n},
        details: [{ticker, rating, gates, fv, price, end_price, ret, excess}]
    """
    run_date = run.get('date')
    stocks = run.get('results', [])
    if not run_date or not stocks:
        return None

    annotate_snapshot_returns(run, [horizon_days], yf_client,
                              prices_dir=prices_dir, cache_dir=cache_dir,
                              today=today)

    # The benchmark return is a property of the (date, horizon), not of a row:
    # annotate_snapshot_returns pins one across the whole cross-section. Taking
    # whichever row came first used to hide a sidecar holding two of them, so
    # disagreement is now reported and resolved deterministically.
    seen = Counter(fwd['spy_return'] for s in stocks
                   if (fwd := (s.get('_fwd') or {}).get(horizon_days))
                   and isinstance(fwd.get('spy_return'), (int, float)))
    if len(seen) > 1:
        logger.warning('%s +%dd: %d different %s returns across the annotated '
                       'rows (%s) — using the most common; the return sidecar '
                       'is inconsistent', run_date, horizon_days, len(seen),
                       BENCHMARK, sorted(seen))
    spy_ret = seen.most_common(1)[0][0] if seen else 0.0

    # Build detail rows
    details = []
    bucket_returns = defaultdict(list)  # rating -> list of returns
    gates_vals = []
    return_vals = []
    fv_preds = []
    fv_actuals = []

    for s in stocks:
        fwd = (s.get('_fwd') or {}).get(horizon_days)
        if not fwd:
            continue

        ticker = s.get('ticker')
        rating = s.get('rating', 'UNKNOWN')
        gates = s.get('_gates_passed_num', 0)
        fv = s.get('dcf_fv')
        ret = fwd['ret']
        end_price = fwd['end_price']
        excess = fwd['excess_return']

        detail = {
            'ticker': ticker,
            'rating': rating,
            'gates_passed': s.get('_gates_passed', 'N/A'),
            'gates_num': gates,
            '_composite_score': s.get('_composite_score'),
            'dcf_fv': fv,
            'start_price': fwd.get('start_price'),
            'end_price': end_price,
            'return': ret,
            'spy_return': spy_ret,
            'excess_return': excess,
            'delisted': (fwd.get('delisted') or {}).get('kind'),
            'sector': s.get('sector'),
            'industry': s.get('industry'),
            **{k: s.get(k) for k in FACTOR_FIELDS},
        }
        details.append(detail)

        bucket_returns[rating].append(ret)

        if isinstance(gates, (int, float)) and gates >= 0:
            gates_vals.append(gates)
            return_vals.append(ret)

        # FV accuracy only at a multi-year horizon (see FV_ACCURACY_MIN_HORIZON).
        if (horizon_days >= FV_ACCURACY_MIN_HORIZON
                and fv and fv > 0 and end_price > 0):
            fv_preds.append(fv)
            fv_actuals.append(end_price)

    if not details:
        return None

    # --- Attrition. Delisted names are measured to their last close
    # (terminal_returns) and counted here by rating and kind, so the share of
    # each bucket that left the market stays visible. What is still unpriced
    # is a data gap (no price anywhere), or a row for a ticker that had
    # already delisted before the snapshot (a stale row, not a holding).
    delisted_man = load_backfill_manifest(prices_dir)['delisted']
    unpriced = defaultdict(int)
    delisted_by = defaultdict(lambda: defaultdict(int))
    gone_before = 0
    for s in stocks:
        t = s.get('ticker')
        if not t:
            continue
        fwd = (s.get('_fwd') or {}).get(horizon_days)
        if fwd:
            if fwd.get('delisted'):
                delisted_by[s.get('rating', 'UNKNOWN')][fwd['delisted'].get('kind', '?')] += 1
            continue
        info = delisted_man.get(t)
        if info and str(info.get('last_date', ''))[:10] < str(run_date)[:10]:
            gone_before += 1
        else:
            unpriced[s.get('rating', 'UNKNOWN')] += 1
    fwd_stats = (run.get('_fwd_stats') or {}).get(horizon_days) or {}
    coverage = {
        'rows': sum(1 for s in stocks if s.get('ticker')),
        'measured': len(details),
        'priced': fwd_stats.get('priced'),
        'implausible': fwd_stats.get('implausible'),
        'coverage': fwd_stats.get('coverage'),
        'from_cache': fwd_stats.get('cached'),
        'delisted_by_rating': {r: dict(sorted(k.items()))
                               for r, k in sorted(delisted_by.items())},
        'gone_before_snapshot': gone_before,
        'unpriced_by_rating': dict(sorted(unpriced.items())),
    }

    # --- Rating bucket stats ---
    buckets = {}
    for rating in RATING_ORDER:
        rets = bucket_returns.get(rating, [])
        if not rets:
            continue
        arr = np.array(rets)
        buckets[rating] = {
            'mean': float(np.mean(arr)),
            'median': float(np.median(arr)),
            'count': len(rets),
            'alpha': float(np.mean(arr)) - spy_ret,
            'hit_rate': float(np.sum(arr > spy_ret) / len(arr)),
        }

    # --- Gates-passed correlation ---
    gates_corr = None
    if len(gates_vals) >= 5:
        n = len(gates_vals)
        rank_g = rank(gates_vals)
        rank_r = rank(return_vals)
        d_sq = sum((rg - rr) ** 2 for rg, rr in zip(rank_g, rank_r, strict=False))
        gates_corr = 1 - (6 * d_sq) / (n * (n ** 2 - 1)) if n > 1 else 0.0

    # --- FV accuracy ---
    fv_metrics = None
    if len(fv_preds) >= 5:
        preds = np.array(fv_preds)
        acts = np.array(fv_actuals)
        pct_err = (preds - acts) / acts
        fv_metrics = {
            'mae': float(np.mean(np.abs(pct_err))),
            'signed_error': float(np.mean(pct_err)),
            'within_20': float(np.sum(np.abs(pct_err) <= 0.20) / len(pct_err)),
            'n': len(pct_err),
        }

    # Store source stock data for enhanced analytics (sector, MoS, targets)
    source_stocks = {}
    for s in stocks:
        t = s.get('ticker')
        if t:
            source_stocks[t] = {
                'sector': s.get('sector'),
                'dcf_fv': s.get('dcf_fv'),
                'target_mean': s.get('target_mean'),
                'rating': s.get('rating'),
                # Profit-pool signals under evaluation (see signal_quartile_
                # accuracy). pp_multiple = disproportionate profit capture;
                # pool_share_cagr = 5y trajectory of sector-profit-pool share.
                'pp_multiple': s.get('pp_multiple'),
                'pool_share_cagr': s.get('pool_share_cagr'),
                # Value-trap overlay under evaluation, plus the cohort /
                # incrementality inputs filter_metrics_to_cohort reads:
                # mos defines the cheap cohort, beneish/altman identify rows
                # the existing rating caps already veto.
                'trap_score': s.get('trap_score'),
                'trap_score_ex_momentum': s.get('trap_score_ex_momentum'),
                'mos': s.get('mos'),
                'beneish_flag': s.get('beneish_flag'),
                'altman_z_zone': s.get('altman_z_zone'),
                # DCF Monte Carlo diagnostics (signals above + mc_band_coverage).
                'mc_price_pctile': s.get('mc_price_pctile'),
                'implied_growth_z': s.get('implied_growth_z'),
                'mc_quantiles': s.get('mc_quantiles'),
                'mc_drivers': s.get('mc_drivers'),
                'mc_growth_sigma': s.get('mc_growth_sigma'),
                'mc_growth_sigma_evidence': s.get('mc_growth_sigma_evidence'),
                # The DCF growth model the row was valued under: v1 and v2
                # ranges differ ~3x, so the MC checks never pool them.
                'dcf_growth_model': growth_model_of(s),
            }

    return {
        'run_date': run_date,
        'horizon': horizon_days,
        'n_stocks': len(details),
        'spy_return': spy_ret,
        'buckets': buckets,
        'gates_corr': gates_corr,
        'fv_metrics': fv_metrics,
        'details': details,
        'coverage': coverage,
        '_source_stocks': source_stocks,
    }


# ---------------------------------------------------------------------------
# Full backtest across all snapshots and horizons
# ---------------------------------------------------------------------------

# Snapshots written before provenance.scoring existed (2026-09-27). The
# scoring model changed inside that span more than once (gate N/A masking on
# 2026-09-16, the debt-free Int Coverage rule on 2026-09-22), so this regime is
# itself a blend; the re-scored view (build_measure_summary) is the one that
# holds a single model across the whole corpus.
UNFINGERPRINTED = 'pre-fingerprint'


def snapshot_params_hash(snapshot):
    """The scoring model that rated *snapshot* (``provenance.scoring``)."""
    prov = snapshot.get('provenance') if isinstance(snapshot, dict) else None
    scoring = prov.get('scoring') if isinstance(prov, dict) else None
    h = scoring.get('params_hash') if isinstance(scoring, dict) else None
    return h or UNFINGERPRINTED


def run_backtest(results_dir, horizons, yf_client, prices_dir=None,
                 since=MIN_CONSISTENT_DATE, cache_dir='output/returns',
                 report=None):
    """Run backtest for all snapshots × horizons. Returns list of result dicts.

    Snapshots dated before *since* (None = no floor) or missing any current
    gate field are skipped and listed, so the measured corpus is one model.
    Pass a dict as *report* to receive that bookkeeping (``loaded``,
    ``usable``, ``skipped`` as [date, reason] pairs, and ``unmeasured`` —
    matured (date, horizon) pairs that produced no metrics) for the summary.
    """
    report = report if report is not None else {}
    all_results = load_results(results_dir)
    if not all_results:
        print("No results files found in", results_dir)
        report.update(loaded=0, usable=0, skipped=[], unmeasured=[],
                      deferred=[])
        return []

    kept, skipped_snaps = _filter_consistent_snapshots(all_results, since)
    report.update(loaded=len(all_results), usable=len(kept),
                  skipped=[[d, why] for d, why in skipped_snaps], unmeasured=[],
                  deferred=[])
    # The annotated snapshots themselves, for the re-scored view. Private: not
    # serialized into the summary.
    report['_kept'] = kept
    print(f"Loaded {len(all_results)} snapshot(s): {len(kept)} usable, "
          f"{len(skipped_snaps)} skipped (dated before {since} or missing "
          f"current gate fields).")
    for r in kept:
        print(f"  {r.get('date', '?')}: {r.get('count', 0)} stocks")
    for d, why in skipped_snaps:
        print(f"  {d}: skipped — {why}")

    metrics = []
    skipped = 0

    for run in kept:
        run_date_str = run.get('date')
        if not run_date_str:
            continue
        run_dt = datetime.strptime(run_date_str, '%Y-%m-%d')

        for h in horizons:
            eval_dt = run_dt + timedelta(days=h)
            if eval_dt > datetime.now():
                skipped += 1
                print(f"  {run_date_str} + {h}d → {eval_dt.date()}: skipped (future)")
                continue

            print(f"\n  Analyzing {run_date_str} + {h}d → {eval_dt.date()} ...")
            result = analyze_run(run, h, yf_client, prices_dir=prices_dir,
                                 cache_dir=cache_dir)
            if result:
                result['params_hash'] = snapshot_params_hash(run)
                metrics.append(result)
            else:
                stats = (run.get('_fwd_stats') or {}).get(h) or {}
                if stats.get('unsettled'):
                    # Matured by the calendar, but the benchmark has not traded
                    # through the eval date yet. Measuring now would freeze a
                    # short window; it is measured on a later run instead.
                    report['deferred'].append({
                        'run_date': run_date_str, 'horizon': h,
                        'reason': (f"{BENCHMARK} bars end "
                                   f"{stats.get('bench_last_bar')}, before the "
                                   f"{eval_date_for(run_date_str, h)} eval date")})
                else:
                    report['unmeasured'].append({
                        'run_date': run_date_str, 'horizon': h,
                        'reason': ('no benchmark return' if stats.get('no_benchmark')
                                   else 'no forward returns')})

    if skipped and not metrics:
        print(f"\nAll {skipped} snapshot-horizon pairs have evaluation dates in the future.")
        print("Continue running analyze_stock.py over time — the backtest will activate")
        print("once enough time has passed for forward returns to be measured.")

    return metrics


# ---------------------------------------------------------------------------
# Excel output
# ---------------------------------------------------------------------------

def build_backtest_excel(all_metrics, filename):
    """Write backtest results to a styled Excel workbook."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    gray = PatternFill(start_color='D9D9D9', end_color='D9D9D9', fill_type='solid')
    white = PatternFill(start_color='FFFFFF', end_color='FFFFFF', fill_type='solid')
    hdr_font = Font(bold=True, color='000000', size=11)
    hdr_align = Alignment(horizontal='center', vertical='center', wrap_text=True)
    data_font = Font(color='000000')
    green_fill = PatternFill(start_color='C6EFCE', end_color='C6EFCE', fill_type='solid')
    red_fill = PatternFill(start_color='FFC7CE', end_color='FFC7CE', fill_type='solid')

    def write_header(ws, headers):
        for ci, h in enumerate(headers, 1):
            cell = ws.cell(row=1, column=ci, value=h)
            cell.font = hdr_font
            cell.fill = gray
            cell.alignment = hdr_align

    def style_row(ws, row, n_cols, frozen=1):
        for ci in range(1, n_cols + 1):
            cell = ws.cell(row=row, column=ci)
            if ci <= frozen:
                cell.fill = gray
                cell.font = Font(bold=True, color='000000')
            else:
                cell.fill = white
                cell.font = data_font

    def auto_width(ws, headers):
        for ci, h in enumerate(headers, 1):
            ws.column_dimensions[get_column_letter(ci)].width = max(len(h) + 3, 12)

    # ---- Summary tab ----
    ws = wb.active
    ws.title = 'Summary'
    summary_headers = [
        'Snapshot', 'Horizon (d)', '# Stocks', 'SPY Return',
        'BUY Mean', 'BUY Alpha', 'BUY Hit Rate', 'BUY #',
        'LEAN BUY Mean', 'LEAN BUY Alpha', 'LEAN BUY #',
        'HOLD Mean', 'HOLD Alpha', 'HOLD #',
        'PASS Mean', 'PASS Alpha', 'PASS #',
        'Gates ρ', 'FV MAE', 'FV Bias', 'FV ±20%',
    ]
    write_header(ws, summary_headers)

    for ri, m in enumerate(all_metrics, 2):
        b = m['buckets']
        fv = m.get('fv_metrics') or {}
        row_data = [
            m['run_date'], m['horizon'], m['n_stocks'],
            m['spy_return'],
            # BUY
            b.get('BUY', {}).get('mean'),
            b.get('BUY', {}).get('alpha'),
            b.get('BUY', {}).get('hit_rate'),
            b.get('BUY', {}).get('count'),
            # LEAN BUY
            b.get('LEAN BUY', {}).get('mean'),
            b.get('LEAN BUY', {}).get('alpha'),
            b.get('LEAN BUY', {}).get('count'),
            # HOLD
            b.get('HOLD', {}).get('mean'),
            b.get('HOLD', {}).get('alpha'),
            b.get('HOLD', {}).get('count'),
            # PASS
            b.get('PASS', {}).get('mean'),
            b.get('PASS', {}).get('alpha'),
            b.get('PASS', {}).get('count'),
            # Correlation & FV
            m.get('gates_corr'),
            fv.get('mae'), fv.get('signed_error'), fv.get('within_20'),
        ]
        for ci, val in enumerate(row_data, 1):
            ws.cell(row=ri, column=ci, value=val)
        style_row(ws, ri, len(summary_headers), frozen=2)

        # Format percentages
        for ci in [4, 5, 6, 7, 9, 10, 12, 13, 15, 16, 19, 20, 21]:
            cell = ws.cell(row=ri, column=ci)
            if cell.value is not None:
                cell.number_format = '0.0%'
        ws.cell(row=ri, column=18).number_format = '0.000'

    auto_width(ws, summary_headers)
    ws.freeze_panes = 'C2'
    ws.row_dimensions[1].height = 13

    # ---- Detail tab ----
    ws2 = wb.create_sheet('Detail')
    detail_headers = [
        'Snapshot', 'Horizon (d)', 'Ticker', 'Rating', 'Gates Passed',
        'DCF Fair Value', 'Start Price', 'End Price',
        'Return', 'SPY Return', 'Excess Return',
    ]
    write_header(ws2, detail_headers)

    row_num = 2
    for m in all_metrics:
        for d in m['details']:
            row_data = [
                m['run_date'], m['horizon'], d['ticker'], d['rating'],
                d['gates_passed'], d.get('dcf_fv'), d['start_price'],
                d['end_price'], d['return'], d['spy_return'],
                d['excess_return'],
            ]
            for ci, val in enumerate(row_data, 1):
                ws2.cell(row=row_num, column=ci, value=val)
            style_row(ws2, row_num, len(detail_headers), frozen=3)

            # Format
            for ci in [6, 7, 8]:
                ws2.cell(row=row_num, column=ci).number_format = '"$"#,##0.00'
            for ci in [9, 10, 11]:
                ws2.cell(row=row_num, column=ci).number_format = '0.0%'

            # Color excess return
            cell = ws2.cell(row=row_num, column=11)
            if cell.value is not None:
                cell.fill = green_fill if cell.value > 0 else red_fill

            row_num += 1

    auto_width(ws2, detail_headers)
    ws2.freeze_panes = 'D2'
    for r in range(1, row_num):
        ws2.row_dimensions[r].height = 13

    # ---- Stats tab (aggregated across all snapshots) ----
    ws3 = wb.create_sheet('Stats')
    ws3.cell(row=1, column=1, value='Aggregated Rating Performance')
    ws3.cell(row=1, column=1).font = Font(bold=True, size=13)

    stats_headers = ['Rating', 'Total Obs', 'Mean Return', 'Median Return',
                     'Mean Alpha', 'Hit Rate', 'Avg Gates']
    for ci, h in enumerate(stats_headers, 1):
        cell = ws3.cell(row=3, column=ci, value=h)
        cell.font = hdr_font
        cell.fill = gray
        cell.alignment = hdr_align

    # Aggregate across all runs
    agg = defaultdict(lambda: {'returns': [], 'alphas': [], 'hits': 0, 'n': 0})
    all_gates = []
    all_returns = []

    for m in all_metrics:
        spy_ret = m['spy_return']
        for d in m['details']:
            rating = d['rating']
            agg[rating]['returns'].append(d['return'])
            agg[rating]['alphas'].append(d['excess_return'])
            if d['return'] > spy_ret:
                agg[rating]['hits'] += 1
            agg[rating]['n'] += 1
            if d.get('gates_num', -1) >= 0:
                all_gates.append(d['gates_num'])
                all_returns.append(d['return'])

    ri = 4
    for rating in RATING_ORDER:
        a = agg.get(rating)
        if not a or not a['returns']:
            continue
        rets = np.array(a['returns'])
        alps = np.array(a['alphas'])
        ws3.cell(row=ri, column=1, value=rating)
        ws3.cell(row=ri, column=2, value=a['n'])
        ws3.cell(row=ri, column=3, value=float(np.mean(rets)))
        ws3.cell(row=ri, column=4, value=float(np.median(rets)))
        ws3.cell(row=ri, column=5, value=float(np.mean(alps)))
        ws3.cell(row=ri, column=6, value=a['hits'] / a['n'] if a['n'] else 0)
        ws3.cell(row=ri, column=7, value='')
        style_row(ws3, ri, 7, frozen=1)
        for ci in [3, 4, 5, 6]:
            ws3.cell(row=ri, column=ci).number_format = '0.0%'
        ri += 1

    # Gates-passed correlation (aggregated)
    ri += 1
    ws3.cell(row=ri, column=1, value='Gates-Passed Correlation')
    ws3.cell(row=ri, column=1).font = Font(bold=True, size=13)
    ri += 1
    if len(all_gates) >= 5:
        n = len(all_gates)
        rank_g = rank(all_gates)
        rank_r = rank(all_returns)
        d_sq = sum((rg - rr) ** 2 for rg, rr in zip(rank_g, rank_r, strict=False))
        agg_rho = 1 - (6 * d_sq) / (n * (n ** 2 - 1)) if n > 1 else 0.0
        ws3.cell(row=ri, column=1, value='Spearman ρ (gates vs return)')
        ws3.cell(row=ri, column=2, value=round(agg_rho, 4))
        ws3.cell(row=ri, column=2).number_format = '0.0000'
        ri += 1
        ws3.cell(row=ri, column=1, value='Observations')
        ws3.cell(row=ri, column=2, value=n)
    else:
        ws3.cell(row=ri, column=1, value='Not enough data yet')

    # FV accuracy (aggregated)
    ri += 2
    ws3.cell(row=ri, column=1, value='Fair Value Accuracy')
    ws3.cell(row=ri, column=1).font = Font(bold=True, size=13)
    ri += 1
    all_fv_preds = []
    all_fv_acts = []
    for m in all_metrics:
        for d in m['details']:
            fv = d.get('dcf_fv')
            ep = d.get('end_price')
            if fv and fv > 0 and ep and ep > 0:
                all_fv_preds.append(fv)
                all_fv_acts.append(ep)

    if len(all_fv_preds) >= 5:
        preds = np.array(all_fv_preds)
        acts = np.array(all_fv_acts)
        pct_err = (preds - acts) / acts
        metrics_labels = [
            ('Mean Absolute Error', float(np.mean(np.abs(pct_err)))),
            ('Mean Signed Error (bias)', float(np.mean(pct_err))),
            ('Within ±20%', float(np.sum(np.abs(pct_err) <= 0.20) / len(pct_err))),
            ('Observations', len(pct_err)),
        ]
        for label, val in metrics_labels:
            ws3.cell(row=ri, column=1, value=label)
            ws3.cell(row=ri, column=2, value=val)
            if isinstance(val, float):
                ws3.cell(row=ri, column=2).number_format = '0.0%'
            ri += 1
    elif any(m['horizon'] >= FV_ACCURACY_MIN_HORIZON for m in all_metrics):
        ws3.cell(row=ri, column=1, value='Not enough data yet')
    else:
        ws3.cell(row=ri, column=1,
                 value=f'Not measured below a {FV_ACCURACY_MIN_HORIZON}d '
                       'horizon (FV is a multi-year anchor; at 30/90d this '
                       'would only re-measure the margin of safety)')

    auto_width(ws3, stats_headers)
    ws3.column_dimensions['A'].width = 30
    ws3.freeze_panes = 'A4'
    for r in range(1, ri + 1):
        ws3.row_dimensions[r].height = 13

    # ---- Sector Accuracy tab ----
    ws4 = wb.create_sheet('Sector Accuracy')
    sec_acc = sector_accuracy(all_metrics)
    sec_headers = ['Sector', 'Count', 'Mean Return', 'Mean Alpha', 'Hit Rate']
    write_header(ws4, sec_headers)

    ri = 2
    for sector in sorted(sec_acc, key=lambda s: sec_acc[s]['mean_alpha'], reverse=True):
        sa = sec_acc[sector]
        ws4.cell(row=ri, column=1, value=sector)
        ws4.cell(row=ri, column=2, value=sa['count'])
        ws4.cell(row=ri, column=3, value=sa['mean_return'])
        ws4.cell(row=ri, column=4, value=sa['mean_alpha'])
        ws4.cell(row=ri, column=5, value=sa['hit_rate'])
        style_row(ws4, ri, 5, frozen=1)
        for ci in [3, 4, 5]:
            ws4.cell(row=ri, column=ci).number_format = '0.0%'
        ri += 1

    auto_width(ws4, sec_headers)
    ws4.column_dimensions['A'].width = 25
    ws4.freeze_panes = 'B2'
    for r in range(1, ri):
        ws4.row_dimensions[r].height = 13

    # ---- MoS Buckets tab ----
    ws5 = wb.create_sheet('MoS Buckets')
    mos_acc = mos_bucket_accuracy(all_metrics)
    mos_headers = ['MoS Bucket', 'Count', 'Mean Return', 'Hit Rate']
    write_header(ws5, mos_headers)

    ri = 2
    for bucket in ['>30%', '10-30%', '0-10%', 'Negative']:
        if bucket in mos_acc:
            ma = mos_acc[bucket]
            ws5.cell(row=ri, column=1, value=bucket)
            ws5.cell(row=ri, column=2, value=ma['count'])
            ws5.cell(row=ri, column=3, value=ma['mean_return'])
            ws5.cell(row=ri, column=4, value=ma['hit_rate'])
            style_row(ws5, ri, 4, frozen=1)
            for ci in [3, 4]:
                ws5.cell(row=ri, column=ci).number_format = '0.0%'
            ri += 1

    auto_width(ws5, mos_headers)
    ws5.freeze_panes = 'B2'
    for r in range(1, ri):
        ws5.row_dimensions[r].height = 13

    # ---- Consensus tab ----
    ws6 = wb.create_sheet('Consensus')
    ws6.cell(row=1, column=1, value='Model vs Analyst Targets')
    ws6.cell(row=1, column=1).font = Font(bold=True, size=13)

    consensus = consensus_comparison(all_metrics)
    buy_hit = strong_buy_hit_rate(all_metrics)

    ri = 3
    if buy_hit is not None:
        ws6.cell(row=ri, column=1, value='BUY Hit Rate (beat SPY)')
        ws6.cell(row=ri, column=1).font = hdr_font
        ws6.cell(row=ri, column=2, value=buy_hit)
        ws6.cell(row=ri, column=2).number_format = '0.0%'
        ri += 2

    if consensus:
        ws6.cell(row=ri, column=1, value='Metric')
        ws6.cell(row=ri, column=1).font = hdr_font
        ws6.cell(row=ri, column=1).fill = gray
        ws6.cell(row=ri, column=2, value='Value')
        ws6.cell(row=ri, column=2).font = hdr_font
        ws6.cell(row=ri, column=2).fill = gray
        ri += 1
        metrics_data = [
            ('Mean Bias (Model/Target − 1, winsorized 1/99)', consensus['mean_bias']),
            ('Mean Bias, raw', consensus['mean_bias_raw']),
            ('Median Bias', consensus['median_bias']),
            ('# Stocks Compared', consensus['n_stocks']),
        ]
        for label, val in metrics_data:
            ws6.cell(row=ri, column=1, value=label)
            ws6.cell(row=ri, column=2, value=val)
            if isinstance(val, float):
                ws6.cell(row=ri, column=2).number_format = '0.0%'
            style_row(ws6, ri, 2, frozen=1)
            ri += 1
    else:
        ws6.cell(row=ri, column=1, value='Not enough data for consensus comparison')

    ws6.column_dimensions['A'].width = 35
    ws6.column_dimensions['B'].width = 15
    for r in range(1, ri + 1):
        ws6.row_dimensions[r].height = 13

    # ---- Signal Quartiles tab ----
    ws7 = wb.create_sheet('Signal Quartiles')
    ws7.cell(row=1, column=1,
             value='Forward Alpha by Signal Quartile '
                   '(Q1 = lowest signal, Q4 = highest)')
    ws7.cell(row=1, column=1).font = Font(bold=True, size=13)
    ws7.cell(row=2, column=1,
             value='A signal earns a place in the composite score only if '
                   'Q4 reliably out-earns Q1 on forward excess return. '
                   'Obs are NOT independent (overlapping daily snapshots) — '
                   'weigh the per-snapshot ρ sign-consistency, not the raw n.')
    ws7.cell(row=2, column=1).font = Font(italic=True, size=10, color='555555')

    sig_headers = ['Signal', 'Quartile', 'Mean Alpha', 'Median Alpha',
                   'Hit Rate', 'Count', 'Q4−Q1 Spread', 'Mean Snap ρ',
                   'ρ>0 Frac', 'Snapshots']
    for ci, h in enumerate(sig_headers, 1):
        cell = ws7.cell(row=4, column=ci, value=h)
        cell.font = hdr_font
        cell.fill = gray
        cell.alignment = hdr_align

    ri = 5
    xl_specs = [(key, label, None) for key, label in SIGNAL_SPECS if key not in MC_SIGNALS]
    for model in growth_models(all_metrics):
        xl_specs += [(key, label + ('' if model == 'v1' else f' — growth model {model}'), model)
                     for key, label in SIGNAL_SPECS if key in MC_SIGNALS]
    for key, label, model in xl_specs:
        sq = signal_quartile_accuracy(all_metrics, key, model=model)
        if sq is None:
            ws7.cell(row=ri, column=1, value=label)
            ws7.cell(row=ri, column=2, value='not enough data yet')
            style_row(ws7, ri, len(sig_headers), frozen=1)
            ri += 1
            continue
        first = True
        for q in (1, 2, 3, 4):
            qd = sq['quartiles'].get(q)
            if not qd:
                continue
            ws7.cell(row=ri, column=1, value=label if first else '')
            ws7.cell(row=ri, column=2, value='Q%d' % q)
            ws7.cell(row=ri, column=3, value=qd['mean_alpha'])
            ws7.cell(row=ri, column=4, value=qd['median_alpha'])
            ws7.cell(row=ri, column=5, value=qd['hit_rate'])
            ws7.cell(row=ri, column=6, value=qd['count'])
            if first:
                ws7.cell(row=ri, column=7, value=sq['spread'])
                ws7.cell(row=ri, column=8, value=sq['mean_rho'])
                ws7.cell(row=ri, column=9, value=sq['rho_pos_frac'])
                ws7.cell(row=ri, column=10, value=sq['n_snapshots'])
            style_row(ws7, ri, len(sig_headers), frozen=1)
            for ci in (3, 4, 5, 7, 9):
                c = ws7.cell(row=ri, column=ci)
                if c.value is not None:
                    c.number_format = '0.0%'
            ws7.cell(row=ri, column=8).number_format = '0.000'
            # Color the spread green/red on the signal's first row.
            if first and sq['spread'] is not None:
                sc = ws7.cell(row=ri, column=7)
                sc.fill = green_fill if sq['spread'] > 0 else red_fill
            first = False
            ri += 1

    auto_width(ws7, sig_headers)
    ws7.column_dimensions['A'].width = 32
    ws7.freeze_panes = 'C5'
    for r in range(1, ri + 1):
        ws7.row_dimensions[r].height = 13


    wb.save(filename)
    return filename


# ---------------------------------------------------------------------------
# Enhanced analytics
# ---------------------------------------------------------------------------

def sector_accuracy(all_metrics):
    """Compute per-sector return and hit rate stats across all runs.

    Returns dict: {sector: {'mean_return': float, 'hit_rate': float,
                             'count': int, 'mean_alpha': float}}
    """
    sector_data = defaultdict(lambda: {'returns': [], 'alphas': []})

    for m in all_metrics:
        stocks = m.get('_source_stocks', {})
        for d in m['details']:
            ticker = d['ticker']
            stock_info = stocks.get(ticker, {})
            sector = stock_info.get('sector') or 'Unknown'
            sector_data[sector]['returns'].append(d['return'])
            sector_data[sector]['alphas'].append(d['excess_return'])

    result = {}
    for sector, data in sector_data.items():
        rets = np.array(data['returns'])
        alps = np.array(data['alphas'])
        result[sector] = {
            'mean_return': float(np.mean(rets)),
            'hit_rate': float(np.sum(alps > 0) / len(alps)) if len(alps) > 0 else 0,
            'count': len(rets),
            'mean_alpha': float(np.mean(alps)),
        }
    return result


def mos_bucket_accuracy(all_metrics):
    """Compute accuracy by margin-of-safety buckets.

    Buckets: >30%, 10-30%, 0-10%, negative.
    Returns dict: {bucket_label: {'mean_return': float, 'hit_rate': float, 'count': int}}
    """
    buckets = {
        '>30%': {'returns': [], 'alphas': []},
        '10-30%': {'returns': [], 'alphas': []},
        '0-10%': {'returns': [], 'alphas': []},
        'Negative': {'returns': [], 'alphas': []},
    }

    for m in all_metrics:
        stocks = m.get('_source_stocks', {})
        for d in m['details']:
            ticker = d['ticker']
            stock_info = stocks.get(ticker, {})
            fv = stock_info.get('dcf_fv') or d.get('dcf_fv')
            price = d.get('start_price')
            if fv and fv > 0 and price and price > 0:
                mos = (fv - price) / fv
                if mos > 0.30:
                    key = '>30%'
                elif mos > 0.10:
                    key = '10-30%'
                elif mos >= 0:
                    key = '0-10%'
                else:
                    key = 'Negative'
                buckets[key]['returns'].append(d['return'])
                buckets[key]['alphas'].append(d['excess_return'])

    result = {}
    for label, data in buckets.items():
        if data['returns']:
            rets = np.array(data['returns'])
            alps = np.array(data['alphas'])
            result[label] = {
                'mean_return': float(np.mean(rets)),
                'hit_rate': float(np.sum(alps > 0) / len(alps)) if len(alps) > 0 else 0,
                'count': len(rets),
            }
    return result


def strong_buy_hit_rate(all_metrics):
    """What percentage of BUY-rated stocks actually outperformed SPY?

    Returns float (0-1) or None if no BUY stocks.
    """
    buy_alphas = []
    for m in all_metrics:
        for d in m['details']:
            if d['rating'] == 'BUY':
                buy_alphas.append(d['excess_return'])
    if not buy_alphas:
        return None
    return sum(1 for a in buy_alphas if a > 0) / len(buy_alphas)


def consensus_comparison(all_metrics):
    """Compare model fair values vs analyst target prices.

    Returns dict with: mean_bias (winsorized at the 1st/99th percentile),
    mean_bias_raw, median_bias, n_stocks.
    """
    biases = []
    for m in all_metrics:
        stocks = m.get('_source_stocks', {})
        for d in m['details']:
            ticker = d['ticker']
            stock_info = stocks.get(ticker, {})
            model_fv = stock_info.get('dcf_fv') or d.get('dcf_fv')
            target_mean = stock_info.get('target_mean')
            if model_fv and model_fv > 0 and target_mean and target_mean > 0:
                biases.append(model_fv / target_mean - 1)
    if not biases:
        return None
    arr = np.array(biases)
    # A handful of broken fair values (a local-currency DCF priced against a
    # USD ADR sits at +1,000% and beyond) dominate a raw mean: on the
    # 2026-09-13 corpus the mean bias read +27.8% against a -12.1% median.
    # Winsorize at the 1st/99th percentile so the headline mean describes the
    # typical stock; the median is exact and the raw mean stays reported.
    lo, hi = np.percentile(arr, [BIAS_WINSOR_PCT, 100 - BIAS_WINSOR_PCT])
    return {
        'mean_bias': float(np.mean(np.clip(arr, lo, hi))),
        'mean_bias_raw': float(np.mean(arr)),
        'median_bias': float(np.median(arr)),
        'n_stocks': len(arr),
    }


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def signal_quartile_accuracy(all_metrics, signal_key,
                             min_per_snapshot=MIN_SIGNAL_PER_SNAPSHOT, model=None):
    """Forward EXCESS return by quartile of a continuous signal.

    Method (deliberately conservative about the daily-snapshot data shape):

      1. Rank stocks into quartiles CROSS-SECTIONALLY within each snapshot
         (Q1 = lowest signal value, Q4 = highest), so a single day's market
         backdrop can't tilt the split and every snapshot contributes a
         balanced four-way partition. Excess return (vs SPY) is the outcome,
         so the market move is already stripped out.
      2. Pool each quartile's excess returns across all evaluable snapshots.
      3. Report the Q4−Q1 spread — the money question. A signal worth adding
         to the composite score shows a positive, monotone-ish spread.

    Independence caveat: consecutive daily snapshots hold nearly the same
    universe over overlapping windows, so the pooled observations are highly
    autocorrelated — n_obs OVERSTATES the true sample size. To counter that,
    we also compute a Fama–MacBeth-style average of PER-SNAPSHOT Spearman
    rank correlations (signal vs excess return) plus the fraction of
    snapshots where that correlation is positive: a sign-consistency check
    that treats each snapshot as one observation, not each stock.

    `model` keeps only rows valued under that DCF growth model (the MC
    signals' scale depends on it); None keeps every row.

    Returns None if no snapshot carries >= min_per_snapshot signal values,
    else a dict:
        quartiles:    {1..4: {mean_alpha, median_alpha, hit_rate, count}}
        spread:       Q4 mean_alpha − Q1 mean_alpha (or None)
        mean_rho:     mean per-snapshot Spearman rho (or None)
        rho_pos_frac: fraction of snapshots with rho > 0 (or None)
        n_snapshots:  distinct snapshots contributing
        n_obs:        total (non-independent) stock-observations
    """
    quartile_alphas = {1: [], 2: [], 3: [], 4: []}
    per_snap_rho = []
    n_snapshots = 0
    n_obs = 0

    for m in all_metrics:
        stocks = m.get('_source_stocks', {})
        obs = []  # (signal_value, excess_return)
        for d in m['details']:
            info = stocks.get(d['ticker'], {})
            if model is not None and (info.get('dcf_growth_model') or 'v1') != model:
                continue
            sig = info.get(signal_key)
            ex = d['excess_return']
            # Guard against non-finite inputs: a NaN Close in a parquet file
            # propagates ticker → ret → excess_return, and a single NaN poisons
            # np.mean for the whole quartile. Require both signal and outcome
            # finite. (This NaN leak also affects the sector/MoS stats above;
            # tracked separately.)
            if (isinstance(sig, bool) or not isinstance(sig, (int, float))
                    or not np.isfinite(sig)
                    or not isinstance(ex, (int, float)) or not np.isfinite(ex)):
                continue
            obs.append((float(sig), float(ex)))

        if len(obs) < min_per_snapshot:
            continue

        n_snapshots += 1
        n_obs += len(obs)
        sigs = [o[0] for o in obs]
        exs = [o[1] for o in obs]
        n = len(obs)

        # Cross-sectional quartile via 0-based ordinal rank. argsort-of-
        # argsort breaks ties arbitrarily; acceptable for near-continuous
        # ratios where exact ties are rare.
        ordinal = np.argsort(np.argsort(sigs))
        for i, ex in enumerate(exs):
            q = min(int(ordinal[i] / n * 4), 3)
            quartile_alphas[q + 1].append(ex)

        # Per-snapshot Spearman (reuse the file's tie-averaged rank()).
        rank_s = rank(sigs)
        rank_e = rank(exs)
        d_sq = sum((rs - re) ** 2 for rs, re in zip(rank_s, rank_e, strict=False))
        per_snap_rho.append(1 - (6 * d_sq) / (n * (n ** 2 - 1)) if n > 1 else 0.0)

    if n_snapshots == 0:
        return None

    quartiles = {}
    for q in (1, 2, 3, 4):
        arr = np.array(quartile_alphas[q])
        if len(arr) == 0:
            continue
        quartiles[q] = {
            'mean_alpha': float(np.mean(arr)),
            'median_alpha': float(np.median(arr)),
            'hit_rate': float(np.sum(arr > 0) / len(arr)),
            'count': len(arr),
        }

    q4 = quartiles.get(4, {}).get('mean_alpha')
    q1 = quartiles.get(1, {}).get('mean_alpha')
    spread = (q4 - q1) if (q4 is not None and q1 is not None) else None

    return {
        'quartiles': quartiles,
        'spread': spread,
        'mean_rho': float(np.mean(per_snap_rho)) if per_snap_rho else None,
        'rho_pos_frac': (float(np.mean([1.0 if r > 0 else 0.0
                                        for r in per_snap_rho]))
                         if per_snap_rho else None),
        'n_snapshots': n_snapshots,
        'n_obs': n_obs,
    }


def filter_metrics_to_cohort(all_metrics, cohort_key='mos',
                             top_quartile=True, exclude_capped=False):
    """Restrict each snapshot's details to a cross-sectional cohort.

    The value-trap question is conditional: an unconditional trap read mixes
    expensive decliners (which the model already avoids) into the sample.
    This filter keeps, per snapshot, only the top quartile by `cohort_key`
    (default `mos` — the statistically-cheap cohort), so a downstream
    signal_quartile_accuracy call measures the signal WITHIN the names the
    model would actually consider buying.

    exclude_capped additionally drops rows already vetoed by the existing
    distress caps (beneish_flag / altman distress) — the incrementality
    check: a trap signal that only re-flags those adds nothing over
    _rating_cap_for_row.

    Returns a new all_metrics list with the same dict shape (details filtered,
    _source_stocks passed through untouched); snapshots whose cohort would be
    empty are dropped.
    """
    out = []
    for m in all_metrics:
        stocks = m.get('_source_stocks', {})
        rows = []
        for d in m['details']:
            info = stocks.get(d['ticker'], {})
            cv = info.get(cohort_key)
            if isinstance(cv, bool) or not isinstance(cv, (int, float)) \
                    or not np.isfinite(cv):
                continue
            if exclude_capped and (
                    info.get('beneish_flag') is True
                    or info.get('altman_z_zone') == 'distress'):
                continue
            rows.append((float(cv), d))
        if len(rows) < 4:
            continue
        rows.sort(key=lambda x: x[0])
        cut = int(len(rows) * 0.75)
        kept = [d for _, d in (rows[cut:] if top_quartile else rows[:cut])]
        if not kept:
            continue
        fm = dict(m)
        fm['details'] = kept
        out.append(fm)
    return out


def print_summary(all_metrics, perm=None, sector_ic=None, factor_ic=None):
    """Print a concise console summary of backtest results.

    ``perm`` is ``composite_ic_permutation``'s result, printed beside the IC;
    ``sector_ic`` is ``sector_ic_breakdown``'s and ``factor_ic``
    ``factor_ic_breakdown``'s, printed after it.
    """
    if not all_metrics:
        return

    print(f"\n{'='*70}")
    print("BACKTEST RESULTS")
    print(f"{'='*70}")

    for m in all_metrics:
        b = m['buckets']
        print(f"\n{m['run_date']} + {m['horizon']}d  ({m['n_stocks']} stocks, SPY {m['spy_return']:+.1%})")
        print(f"  {'Rating':<12s} {'Mean':>8s} {'Alpha':>8s} {'Hit%':>6s} {'#':>4s}")
        print(f"  {'-'*40}")
        for rating in RATING_ORDER:
            if rating in b:
                r = b[rating]
                print(f"  {rating:<12s} {r['mean']:>+7.1%} {r['alpha']:>+7.1%}"
                      f" {r['hit_rate']:>5.0%} {r['count']:>4d}")

        if m.get('gates_corr') is not None:
            print(f"  Gates ρ: {m['gates_corr']:.3f}")
        fv = m.get('fv_metrics')
        if fv:
            print(f"  FV MAE: {fv['mae']:.1%}  Bias: {fv['signed_error']:+.1%}"
                  f"  ±20%: {fv['within_20']:.0%}")

    # --- Enhanced analytics (aggregated across all runs) ---
    print(f"\n{'='*70}")
    print("ENHANCED ANALYTICS")
    print(f"{'='*70}")

    # Does the composite score rank future winners above losers? Per-snapshot
    # IC with a t-stat on the effective (independent) sample — the headline
    # number for "is the model working".
    print_composite_ic(composite_ic_summary(all_metrics), perm)
    print_sector_ic(sector_ic)
    print_factor_ic(factor_ic)
    print_rating_inference(rating_bucket_inference(all_metrics))

    # Strong BUY hit rate
    buy_hit = strong_buy_hit_rate(all_metrics)
    if buy_hit is not None:
        print(f"\n  BUY Hit Rate (beat SPY): {buy_hit:.0%}")

    # Sector accuracy
    sec_acc = sector_accuracy(all_metrics)
    if sec_acc:
        print(f"\n  {'Sector':<25s} {'Mean Ret':>9s} {'Alpha':>8s} {'Hit%':>6s} {'#':>4s}")
        print(f"  {'-'*54}")
        for sector in sorted(sec_acc, key=lambda s: sec_acc[s]['mean_alpha'], reverse=True):
            sa = sec_acc[sector]
            print(f"  {sector:<25s} {sa['mean_return']:>+8.1%} {sa['mean_alpha']:>+7.1%}"
                  f" {sa['hit_rate']:>5.0%} {sa['count']:>4d}")

    # MoS bucket accuracy
    mos_acc = mos_bucket_accuracy(all_metrics)
    if mos_acc:
        print(f"\n  {'MoS Bucket':<12s} {'Mean Ret':>9s} {'Hit%':>6s} {'#':>4s}")
        print(f"  {'-'*33}")
        for bucket in ['>30%', '10-30%', '0-10%', 'Negative']:
            if bucket in mos_acc:
                ma = mos_acc[bucket]
                print(f"  {bucket:<12s} {ma['mean_return']:>+8.1%}"
                      f" {ma['hit_rate']:>5.0%} {ma['count']:>4d}")

    # Consensus comparison
    consensus = consensus_comparison(all_metrics)
    if consensus:
        print(f"\n  Model vs Analyst Targets ({consensus['n_stocks']} stocks):")
        print(f"    Mean bias:   {consensus['mean_bias']:+.1%}  (winsorized 1/99; raw {consensus['mean_bias_raw']:+.1%})")
        print(f"    Median bias: {consensus['median_bias']:+.1%}")


    # --- Signal quartile spreads (does the signal predict excess return?) ---
    print_signal_tables(all_metrics,
                        'SIGNAL QUARTILE SPREADS  (forward alpha by signal quartile)')
    for model in growth_models(all_metrics):
        print_mc_band_coverage(mc_band_coverage(all_metrics, model), model)


def print_signal_tables(all_metrics, title,
                        min_per_snapshot=MIN_SIGNAL_PER_SNAPSHOT):
    """Quartile table per SIGNAL_SPECS entry — shared by the unconditional
    print_summary block and the conditional cohort runs from the CLI."""
    print(f"\n  {'-'*60}")
    print(f"  {title}")
    print(f"  {'-'*60}")
    specs = [(key, label, None) for key, label in SIGNAL_SPECS if key not in MC_SIGNALS]
    for model in growth_models(all_metrics):
        specs += [(key, label + ('' if model == 'v1' else f' — growth model {model}'), model)
                  for key, label in SIGNAL_SPECS if key in MC_SIGNALS]
    for key, label, model in specs:
        sq = signal_quartile_accuracy(all_metrics, key,
                                      min_per_snapshot=min_per_snapshot, model=model)
        if sq is None:
            print(f"\n  {label}: not enough data yet "
                  f"(no snapshot has ≥{min_per_snapshot} signal "
                  f"values with a measured forward return)")
            continue
        print(f"\n  {label}  "
              f"({sq['n_snapshots']} snapshots, {sq['n_obs']} obs — "
              f"NOT independent)")
        print(f"    {'Quartile':<10s} {'Mean α':>9s} {'Median α':>10s}"
              f" {'Hit%':>6s} {'#':>6s}")
        for q in (1, 2, 3, 4):
            qd = sq['quartiles'].get(q)
            if not qd:
                continue
            tag = 'Q%d%s' % (q, ' (lo)' if q == 1 else ' (hi)' if q == 4 else '')
            print(f"    {tag:<10s} {qd['mean_alpha']:>+8.1%}"
                  f" {qd['median_alpha']:>+9.1%} {qd['hit_rate']:>5.0%}"
                  f" {qd['count']:>6d}")
        if sq['spread'] is not None:
            print(f"    Q4−Q1 spread: {sq['spread']:>+7.1%}"
                  f"   mean per-snapshot ρ: {sq['mean_rho']:+.3f}"
                  f"   ρ>0 in {sq['rho_pos_frac']:.0%} of snapshots")


# ---------------------------------------------------------------------------
# DCF Monte Carlo range check
# ---------------------------------------------------------------------------

# Index of each band edge in a row's mc_quantiles (QUANTILE_LEVELS).
_MC_Q = {lvl: QUANTILE_LEVELS.index(lvl) for lvl in (0.05, 0.25, 0.5, 0.75, 0.95)}
MC_BANDS = (('50', 0.25, 0.75), ('90', 0.05, 0.95))


def _as_json(v):
    """Snapshot-store rows can carry nested values as JSON text."""
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return None
    return v


def _finite(x):
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(x))


def evidence_width_factor(info):
    """Approximate band-width multiplier had the evidence growth sigma been on.

    The growth sigma moves only the growth input, so only growth's part of the
    fair-value variance scales, by (evidence / current)**2. Growth's part is
    its Sobol share (mc_drivers['growth'], total effects normalised to sum 1):
    k = sqrt(1 - s + s * r**2). Interactions make this an approximation, good
    enough to ask whether the wider band covers outcomes better. None when the
    row lacks either sigma or the driver shares.
    """
    sig, ev = info.get('mc_growth_sigma'), info.get('mc_growth_sigma_evidence')
    drv = _as_json(info.get('mc_drivers'))
    share = drv.get('growth') if isinstance(drv, dict) else None
    if not (_finite(sig) and _finite(ev) and _finite(share)) or sig <= 0:
        return None
    share = min(max(float(share), 0.0), 1.0)
    return math.sqrt(max(0.0, 1.0 - share + share * (ev / sig) ** 2))


def _widened(q, k):
    """The quantile vector stretched about its median by k (floored at 0,
    where the simulation clamps insolvent draws)."""
    med = q[_MC_Q[0.5]]
    return [max(0.0, med + k * (v - med)) for v in q]


def mc_band_coverage(all_metrics, model='v1'):
    """How the DCF Monte Carlo fair-value range lines up with later prices.

    Only rows valued under DCF growth model `model` (v2's ranges are ~3x
    v1's, so pooling them would read as a coverage change that is only a
    model change). The evidence-sigma widening is a v1 question (v2 fits its
    own sigma), so it is skipped for other models.

    Per horizon, over every measured row carrying mc_quantiles:

      start_in / end_in: share of start and end prices inside the middle 50%
          and 90% of the simulated fair values. The band describes FAIR
          value, not a price forecast, so end_in is only comparable to the
          nominal 50% / 90% at long horizons (FV_ACCURACY_MIN_HORIZON and
          up), where prices have had time to reach fair value. At short
          horizons read the change from start_in to end_in.
      toward_median: share of rows whose price percentile moved closer to
          the median (a percentile pinned at a tail on both dates counts as
          not moved); mean_pull is the mean drop in |percentile - 0.5|.
      evidence: the same band shares with each row's band widened by
          evidence_width_factor, i.e. as if MC_GROWTH_SIGMA_EVIDENCE were on
          (rows recorded before that sigma existed are left out of it).

    Consecutive daily snapshots overlap, so n_obs overstates the independent
    sample (as for signal_quartile_accuracy).
    """
    acc = defaultdict(lambda: {'n': 0, 'snaps': set(), 'start': Counter(),
                               'end': Counter(), 'toward': 0, 'pull': 0.0,
                               'ev_n': 0, 'ev_start': Counter(),
                               'ev_end': Counter(), 'ev_k': []})
    for m in all_metrics:
        stocks = m.get('_source_stocks', {})
        for d in m['details']:
            info = stocks.get(d['ticker'], {})
            if (info.get('dcf_growth_model') or 'v1') != model:
                continue
            q = _as_json(info.get('mc_quantiles'))
            p0, p1 = d.get('start_price'), d.get('end_price')
            if (not isinstance(q, list) or len(q) != len(QUANTILE_LEVELS)
                    or not all(_finite(v) for v in q)
                    or not (_finite(p0) and _finite(p1)) or p0 <= 0 or p1 <= 0):
                continue
            a = acc[m['horizon']]
            a['n'] += 1
            a['snaps'].add(m['run_date'])
            for name, lo, hi in MC_BANDS:
                lo_v, hi_v = q[_MC_Q[lo]], q[_MC_Q[hi]]
                a['start'][name] += lo_v <= p0 <= hi_v
                a['end'][name] += lo_v <= p1 <= hi_v
            r0, r1 = quantile_rank(q, p0), quantile_rank(q, p1)
            dist0, dist1 = abs(r0 - 0.5), abs(r1 - 0.5)
            a['toward'] += dist1 < dist0
            a['pull'] += dist0 - dist1
            k = evidence_width_factor(info) if model == 'v1' else None
            if k is not None:
                w = _widened(q, k)
                a['ev_n'] += 1
                a['ev_k'].append(k)
                for name, lo, hi in MC_BANDS:
                    lo_v, hi_v = w[_MC_Q[lo]], w[_MC_Q[hi]]
                    a['ev_start'][name] += lo_v <= p0 <= hi_v
                    a['ev_end'][name] += lo_v <= p1 <= hi_v

    out = {}
    for h in sorted(acc):
        a = acc[h]
        n, en = a['n'], a['ev_n']
        out[h] = {
            'n_obs': n,
            'n_snapshots': len(a['snaps']),
            'nominal': {name: hi - lo for name, lo, hi in MC_BANDS},
            'comparable_to_nominal': h >= FV_ACCURACY_MIN_HORIZON,
            'start_in': {b: a['start'][b] / n for b, _, _ in MC_BANDS},
            'end_in': {b: a['end'][b] / n for b, _, _ in MC_BANDS},
            'toward_median': a['toward'] / n,
            'mean_pull': a['pull'] / n,
            'evidence': ({
                'n_obs': en,
                'median_width_factor': float(np.median(a['ev_k'])),
                'start_in': {b: a['ev_start'][b] / en for b, _, _ in MC_BANDS},
                'end_in': {b: a['ev_end'][b] / en for b, _, _ in MC_BANDS},
            } if en else None),
        }
    return out


def print_mc_band_coverage(cov, model='v1'):
    tag = '' if model == 'v1' else f' — growth model {model}'
    print(f"\n  {'-'*60}")
    print(f"  DCF MONTE CARLO RANGE CHECK{tag}  (prices inside the fair-value bands)")
    print(f"  {'-'*60}")
    if not cov:
        print("\n  Not enough data yet (no measured row carries mc_quantiles;"
              " recorded from 2026-11-13)")
        return
    for h, c in cov.items():
        note = '' if c['comparable_to_nominal'] else \
            '  (short horizon: compare end with start, not with nominal)'
        print(f"\n  +{h}d  ({c['n_snapshots']} snapshots, {c['n_obs']} obs — "
              f"NOT independent){note}")
        print(f"    {'Band':<16s} {'Nominal':>8s} {'Start in':>9s} {'End in':>8s}")
        for b, _, _ in MC_BANDS:
            print(f"    {'Middle ' + b + '%':<16s} {c['nominal'][b]:>8.0%}"
                  f" {c['start_in'][b]:>9.0%} {c['end_in'][b]:>8.0%}")
        ev = c['evidence']
        if ev:
            for b, _, _ in MC_BANDS:
                print(f"    {'  evidence ' + b + '%':<16s} {'':>8s}"
                      f" {ev['start_in'][b]:>9.0%} {ev['end_in'][b]:>8.0%}")
            print(f"    evidence sigma: {ev['n_obs']} obs, median band "
                  f"{ev['median_width_factor']:.2f}x wider (approximate)")
        print(f"    Moved toward the median: {c['toward_median']:.0%}"
              f"   mean pull {c['mean_pull']:+.3f}")


def signal_summary(all_metrics):
    """signal_quartile_accuracy per SIGNAL_SPECS entry, per horizon."""
    out = {}
    models = growth_models(all_metrics)
    for h in sorted({m['horizon'] for m in all_metrics}):
        hm = [m for m in all_metrics if m['horizon'] == h]
        out[str(h)] = {key: signal_quartile_accuracy(hm, key)
                       for key, _ in SIGNAL_SPECS if key not in MC_SIGNALS}
        for model in models:
            for key, _ in SIGNAL_SPECS:
                if key in MC_SIGNALS:
                    out[str(h)][model_key(key, model)] = signal_quartile_accuracy(hm, key, model=model)
    return out


# ===========================================================================
# CALIBRATE: Walk-forward parameter optimization
# ===========================================================================

# ---------------------------------------------------------------------------
# Window splitting
# ---------------------------------------------------------------------------

def _spaced_dates(dates, spacing_days):
    """Greedily thin a sorted date list so consecutive picks are >= spacing apart.

    Used to de-overlap walk-forward windows: two snapshots less than one
    horizon apart have forward-return windows covering almost the same market
    period, so they are not independent observations.
    """
    picked = []
    for d in sorted(dates):
        if not picked or (d - picked[-1]).days >= spacing_days:
            picked.append(d)
    return picked


def generate_windows(snapshot_dates, train_size=3, test_size=1, step=1):
    """Generate rolling train / test windows from sorted snapshot dates.

    Args:
        snapshot_dates: Sorted list of date objects with available snapshots.
        train_size: Number of snapshots in each training window.
        test_size: Number of snapshots in each test window.
        step: How many snapshots to advance between windows.

    Returns:
        List of ``{'train_dates': [...], 'test_dates': [...]}`` dicts.
        Empty list if there aren't enough snapshots.
    """
    total_needed = train_size + test_size
    if len(snapshot_dates) < total_needed:
        return []

    windows = []
    i = 0
    while i + total_needed <= len(snapshot_dates):
        train = snapshot_dates[i:i + train_size]
        test = snapshot_dates[i + train_size:i + total_needed]
        windows.append({'train_dates': train, 'test_dates': test})
        i += step
    return windows


# ---------------------------------------------------------------------------
# Objective functions
# ---------------------------------------------------------------------------

def compute_objective(backtest_metrics, objective='hit_rate'):
    """Compute a scalar objective from backtest metrics.

    Args:
        backtest_metrics: List of per-snapshot metric dicts from
            ``run_backtest()`` or compatible structure.
        objective: 'hit_rate' | 'alpha' | 'information_ratio' | 'composite'

    Returns:
        float: Objective value (higher is better).  Returns 0.0 if
        insufficient data.
    """
    fn = {
        'rank_ic': rank_ic_objective,
        'hit_rate': hit_rate_objective,
        'alpha': alpha_objective,
        'information_ratio': information_ratio_objective,
        'composite': composite_objective,
    }.get(objective, rank_ic_objective)
    return fn(backtest_metrics)


def rank_ic_objective(metrics):
    """Mean per-snapshot Spearman rank IC between ``_composite_score`` and
    forward excess return.

    Computed across the FULL population of each snapshot (every row that has
    both a composite score and a forward excess return), not just BUY-rated
    names.  With only ~2 BUY per snapshot the BUY-only objectives are
    near-degenerate; rank IC uses ~2,000 rows/snapshot, so it actually
    discriminates between candidate parameter sets.

    One IC per (snapshot, horizon) entry, then the mean (Fama–MacBeth): a
    single correlation pooled across days would let the highest-dispersion
    days dominate.  Entries with fewer than 10 usable rows are skipped; 0.0
    when none remain.  Higher = the model's score ranks future winners above
    losers.  Same Spearman formula as ``analyze_run``'s gates_corr.
    """
    ics = []
    for m in metrics:
        scores, excess = [], []
        for detail in m.get('details', []):
            s = detail.get('_composite_score')
            er = detail.get('excess_return')
            if (s is not None and er is not None
                    and math.isfinite(s) and math.isfinite(er)):
                scores.append(s)
                excess.append(er)
        if len(scores) >= 10:
            ics.append(_spearman(scores, excess))
    return float(np.mean(ics)) if ics else 0.0


def hit_rate_objective(metrics):
    """Fraction of BUY-rated stocks that outperformed SPY.

    Aggregates across all snapshots in *metrics*.  Rows with no
    ``excess_return`` (i.e. snapshots not yet annotated with forward
    returns) are skipped — they contribute neither to numerator nor
    denominator.
    """
    beats = 0
    total = 0
    for m in metrics:
        for detail in m.get('details', []):
            if detail.get('rating') != 'BUY':
                continue
            er = detail.get('excess_return')
            if er is None:
                continue
            total += 1
            if er > 0:
                beats += 1
    return beats / total if total > 0 else 0.0


def alpha_objective(metrics):
    """Mean excess return of BUY-rated stocks across all snapshots."""
    excess = []
    for m in metrics:
        for detail in m.get('details', []):
            if detail.get('rating') == 'BUY':
                er = detail.get('excess_return')
                if er is not None:
                    excess.append(er)
    return float(np.mean(excess)) if excess else 0.0


def information_ratio_objective(metrics):
    """Alpha / tracking error for the BUY bucket."""
    excess = []
    for m in metrics:
        for detail in m.get('details', []):
            if detail.get('rating') == 'BUY':
                er = detail.get('excess_return')
                if er is not None:
                    excess.append(er)
    if len(excess) < 3:
        return 0.0
    mu = float(np.mean(excess))
    sigma = float(np.std(excess, ddof=1))
    return mu / sigma if sigma > 0 else 0.0


def composite_objective(metrics):
    """Blended rating-bucket objective: 0.6 * hit_rate + 0.4 * norm_alpha.

    The former fair-value-accuracy term (DCF FV within ±20% of the horizon-end
    price) was dropped: at 30/90 days it measures the margin of safety, not
    FV accuracy (see FV_ACCURACY_MIN_HORIZON).
    """
    hr = hit_rate_objective(metrics)
    alpha = alpha_objective(metrics)
    # Normalise alpha to [0, 1] (cap at 10%)
    norm_alpha = max(0.0, min(1.0, alpha / 0.10))
    return 0.6 * hr + 0.4 * norm_alpha


# ---------------------------------------------------------------------------
# Parameter search space
# ---------------------------------------------------------------------------

# Calibration re-scores snapshots with FROZEN fair values (no DCF re-run), so
# the objective can only respond to parameters consumed by the scoring layer:
# the score_weight_* category weights (growth derived as the residual,
# ownership held at its default). Sweeping anything else is a no-op — two
# candidates differing only in e.g. erp produce bit-identical objectives.
# The trimmed space is small enough to enumerate EXHAUSTIVELY (7x7x7 = 343
# raw combos, fewer after the growth>=0.05 constraint), so results carry no
# sampling-seed noise.
SEARCH_SPACE = {
    # Scoring weights (3 free; growth = 1 - sum - ownership_default)
    'score_weight_valuation': (0.15, 0.45, 0.05),
    'score_weight_quality':   (0.10, 0.40, 0.05),
    'score_weight_moat':      (0.10, 0.40, 0.05),
}

# Parameters that shape FAIR VALUES, not scores. Calibrating these requires a
# full valuation re-run per candidate (hours each), not the lightweight
# re-scoring above — kept here for reference so nobody re-adds them to
# SEARCH_SPACE and silently sweeps dead dimensions again.
# Rating thresholds ARE live under re-scoring (rating_from_composite reads
# them), but they only move rating-bucket objectives (hit_rate/alpha/...) —
# rank_ic correlates the raw composite score and cannot see them. They also
# multiply the grid ~12x, so they are opt-in via calibrate --include-thresholds
# rather than part of the default exhaustive sweep. (Ported from main's
# independently-developed calibrate.py.)
THRESHOLD_SPACE = {
    'rating_threshold_buy':  (52, 67, 5),
    'rating_threshold_lean': (34, 44, 5),
}

LIVE_RUN_ONLY_SPACE = {
    'erp': (0.04, 0.07, 0.005),
    'blend_trigger':    (1.2, 2.0, 0.1),
    'blend_dcf_weight': (0.40, 0.80, 0.05),
    'growth_weight_analyst_lt':  (0.15, 0.45, 0.05),
    'growth_weight_fundamental': (0.10, 0.35, 0.05),
    'analyst_haircut':          (0.60, 1.00, 0.05),
    'margin_trend_sensitivity': (0.0, 1.0, 0.25),
}


def _grid_axes(search_space):
    """Build per-parameter value lists for the search space.

    Returns (keys, ranges, total) where total = product of len(ranges[i]).
    Caller can iterate combinations on demand without materializing the
    full Cartesian product, which can easily exceed available RAM
    (the default SEARCH_SPACE has ~370M combos).
    """
    keys = sorted(search_space.keys())
    ranges = []
    total = 1
    for k in keys:
        lo, hi, step = search_space[k]
        vals = np.arange(lo, hi + step * 0.5, step)
        vals = [round(float(v), 6) for v in vals]
        ranges.append(vals)
        total *= len(vals)
    return keys, ranges, total


def _generate_grid(search_space):
    """Generate all combinations from the search space.

    WARNING: materializes the full Cartesian product.  For the default
    SEARCH_SPACE this is ~370M dicts (~370 GB peak memory).  Only safe
    for trimmed search spaces (used in tests).  Production sweeps go
    through grid_search() which samples indices via ``_grid_axes``.

    Returns:
        list[dict]: Every parameter combination as a dict.
    """
    keys, ranges, _ = _grid_axes(search_space)
    grid = []
    for combo in itertools.product(*ranges):
        d = dict(zip(keys, combo, strict=False))
        grid.append(d)
    return grid


def _apply_derived_params(candidate):
    """Compute derived parameters and merge with defaults.

    - ``score_weight_growth`` = 1.0 - sum of other three scoring weights
      (only computed when at least one scoring weight is in the candidate)
    - ``blend_mult_weight`` = 1.0 - ``blend_dcf_weight``

    Returns:
        dict: Full ParamSet (defaults + candidate + derived), or None
        if constraints violated.
    """
    derived = dict(candidate)

    # Derive score_weight_growth only when scoring weights are being tuned.
    # Ownership weight is fixed at its default; growth absorbs the remainder.
    sw_keys = ('score_weight_valuation', 'score_weight_quality', 'score_weight_moat')
    if any(k in candidate for k in sw_keys):
        defs = default_params()
        sw_sum = (candidate.get('score_weight_valuation', defs['score_weight_valuation'])
                  + candidate.get('score_weight_quality', defs['score_weight_quality'])
                  + candidate.get('score_weight_moat', defs['score_weight_moat'])
                  + candidate.get('score_weight_ownership', defs['score_weight_ownership']))
        sw_growth = round(1.0 - sw_sum, 4)
        if sw_growth < 0.05:
            return None  # Constraint violation
        derived['score_weight_growth'] = sw_growth

    # Derive blend_mult_weight
    if 'blend_dcf_weight' in derived:
        derived['blend_mult_weight'] = round(1.0 - derived['blend_dcf_weight'], 4)

    try:
        params = merge_params(derived)
    except ValueError:
        return None

    errors = validate_params(params)
    if errors:
        return None
    return params


def _sample_grid(full_grid, n, seed=42):
    """Stratified random sampling from a materialized grid.

    Uses numpy to select *n* samples that are approximately
    evenly distributed across the grid.  Only used when the caller has
    already chosen to materialize the full grid; grid_search() prefers
    ``_sample_grid_from_space`` to avoid the materialization.
    """
    rng = np.random.default_rng(seed)
    if n >= len(full_grid):
        return full_grid
    indices = rng.choice(len(full_grid), size=n, replace=False)
    return [full_grid[i] for i in sorted(indices)]


def _sample_grid_from_space(search_space, n, seed=42):
    """Sample *n* parameter combos directly from the search space without
    materializing the full Cartesian product.

    For a default SEARCH_SPACE with ~370M combos, this uses ~n * 1KB of
    memory instead of ~370 GB.  Picks *n* random integer indices from
    [0, total) without replacement, then decodes each to a combo dict.
    """
    keys, ranges, total = _grid_axes(search_space)
    rng = np.random.default_rng(seed)
    if n >= total:
        # Tiny grid — just enumerate everything
        return [dict(zip(keys, combo, strict=False)) for combo in itertools.product(*ranges)]
    indices = sorted(rng.choice(total, size=n, replace=False).tolist())
    sizes = [len(r) for r in ranges]
    combos = []
    for idx in indices:
        combo = []
        for r, s in zip(ranges, sizes, strict=False):
            combo.append(r[idx % s])
            idx //= s
        combos.append(dict(zip(keys, combo, strict=False)))
    return combos


def grid_search(evaluate_fn, search_space=None, max_evaluations=500):
    """Search over parameter space to maximise the objective.

    If the full grid exceeds *max_evaluations*, samples a subset
    *without materializing the full Cartesian product* — the default
    SEARCH_SPACE has ~370M combos, which would exhaust system memory.

    Args:
        evaluate_fn: Callable(params_dict) -> float (objective value).
        search_space: ``{name: (min, max, step)}``.  Defaults to
            module-level ``SEARCH_SPACE``.
        max_evaluations: Cap on evaluations.

    Returns:
        List of ``{'params': dict, 'objective': float}`` sorted by
        objective descending.
    """
    if search_space is None:
        search_space = SEARCH_SPACE

    raw_grid = _sample_grid_from_space(search_space, max_evaluations)

    results = []
    for candidate in raw_grid:
        params = _apply_derived_params(candidate)
        if params is None:
            continue
        obj = evaluate_fn(params)
        results.append({'params': params, 'objective': obj})

    results.sort(key=lambda x: x['objective'], reverse=True)
    return results


# ---------------------------------------------------------------------------
# Overfitting prevention
# ---------------------------------------------------------------------------

def regularized_objective(base_obj, params, lambda_reg=0.05):
    """Penalise large deviations from default parameter values.

    Args:
        base_obj: Raw objective value (higher is better).
        params: Candidate ParamSet dict.
        lambda_reg: Regularisation strength.

    Returns:
        float: Penalised objective.
    """
    defaults = default_params()
    deviation = 0.0
    for k, v in params.items():
        dv = defaults.get(k)
        if dv is not None and isinstance(v, (int, float)) and isinstance(dv, (int, float)):
            # Normalise by default value to make deviations comparable
            denom = abs(dv) if dv != 0 else 1.0
            deviation += ((v - dv) / denom) ** 2
    return base_obj - lambda_reg * deviation


def _calibrated_weights(params):
    """Reduce a full ParamSet to the block calibration actually swept.

    Only the five score_weight_* values respond to the frozen-fair-value
    re-scoring; reporting the rest as 'recommended' would present untouched
    defaults (or sampler noise, pre-trim) as calibrated output.
    """
    keys = list(SEARCH_SPACE) + ['score_weight_growth', 'score_weight_ownership']
    return {k: params[k] for k in sorted(keys) if k in params}


def compute_stability(window_results):
    """Measure how much each parameter varies across windows.

    Args:
        window_results: List of window dicts with 'best_params'.

    Returns:
        dict: ``{param_name: std_dev}`` for each parameter.
    """
    if not window_results:
        return {}

    all_params = [w['best_params'] for w in window_results if 'best_params' in w]
    if not all_params:
        return {}

    stability = {}
    for key in all_params[0]:
        vals = [p[key] for p in all_params if isinstance(p.get(key), (int, float))]
        if len(vals) >= 2:
            stability[key] = float(np.std(vals, ddof=1))
    return stability


# ---------------------------------------------------------------------------
# Walk-forward calibration loop
# ---------------------------------------------------------------------------

def _calib_stub(today, objective, horizons, matured_counts, error, **extra):
    """Result dict for a calibration that refused to run (n_windows = 0)."""
    out = {
        'date': today.isoformat(),
        'objective': objective,
        'horizon_days': horizons,
        'matured_counts': matured_counts,
        'n_windows': 0,
        'windows': [],
        'overall': {'error': error},
        'recommended_params': _calibrated_weights(default_params()),
    }
    out.update(extra)
    return out


def walk_forward_calibrate(results_dir='output', horizons=None,
                           train_size=3, test_size=1, step=1,
                           objective='rank_ic', max_evaluations=400,
                           lambda_reg=0.05, yf_client=None,
                           prices_dir='output/prices', cache_dir='output/returns',
                           today=None,
                           search_space=None,
                           since=MIN_CONSISTENT_DATE,
                           min_effective_n=MIN_EFFECTIVE_N,
                           force=False, null_runs=0, null_seed=0):
    """Run the full walk-forward calibration.

    Pipeline:
      1. Load every snapshot once; drop those dated before *since* or missing
         any current gate field (one model per corpus).
      2. Census snapshot maturity per horizon; refuse loudly if a horizon has
         zero matured snapshots (forward returns can't exist yet).
      3. Refuse when the corpus holds fewer than *min_effective_n* independent
         periods (span // horizon + 1) unless *force* — on one market episode
         the sweep can only fit noise.
      4. Annotate forward returns once (cache-aware, shared by reference
         across windows) — returns are param-independent.
      5. For each rolling window whose TEST date is matured:
         a. sweep candidate ParamSets on the train window
         b. select the best, measure it out-of-sample on the test window
      6. With *null_runs* > 0, replay steps 5a-b that many times on returns
         permuted across tickers (``_null_calibration``): how good does the
         sweep look when there is nothing to find?

    Args:
        results_dir: Directory containing results_YYYY-MM-DD.json files.
        horizons: Forward-return horizons in days.  Defaults to [30].
        train_size/test_size/step: Walk-forward window geometry.
        objective: Objective function name (default 'rank_ic').
        max_evaluations: Max parameter combinations per window.
        lambda_reg: Regularisation strength (0 = disabled).
        yf_client: Optional YFinanceClient (constructed lazily on cache miss).
        prices_dir: Local parquet price dir for forward-return fetches.
        cache_dir: Sidecar dir for cached forward returns.
        today: Override "today" (for testing maturity logic).
        search_space: Override SEARCH_SPACE.
        since: Date floor for snapshots (None = no floor).
        min_effective_n: Independent-period floor below which the run refuses.
        force: Run anyway below the floor (result is flagged 'forced').
        null_runs: Permuted replays for the null calibration (0 = skip; each
            costs a full sweep).
        null_seed: Seed of the first permutation.

    Returns:
        dict with 'windows', 'overall', 'recommended_params', 'matured_counts'.
    """
    if horizons is None:
        horizons = [30]
    today = today or date.today()

    # 1. Load once, keep only a consistent corpus.
    all_dates = _discover_snapshot_dates(results_dir)
    since_dates = filter_snapshot_dates(all_dates, since)
    n_before_since = len(all_dates) - len(since_dates)
    if n_before_since:
        print(f"[calibrate] skipping {n_before_since} snapshot(s) dated before "
              f"{since} (--since)")
    snaps_by_date = {}
    skipped_inconsistent = []
    for d in since_dates:
        loaded = _load_snapshots(results_dir, [d])
        if not loaded:
            continue
        ok, missing = snapshot_is_current(loaded[0])
        if ok:
            snaps_by_date[d] = loaded[0]
        else:
            skipped_inconsistent.append(d.isoformat())
            print(f"[calibrate] skipping {d}: missing current gate fields "
                  f"({', '.join(missing[:4])}{' …' if len(missing) > 4 else ''})")
    snapshot_dates = sorted(snaps_by_date)
    corpus = {
        'since': since.isoformat() if since else None,
        'n_snapshots_before_since': n_before_since,
        'n_snapshots_skipped_inconsistent': len(skipped_inconsistent),
        'skipped_inconsistent': skipped_inconsistent,
    }

    # 2. Per-horizon maturity census (loud guard — never silently score 0.0).
    matured_counts = {
        h: sum(1 for d in snapshot_dates if is_matured(d.isoformat(), h, today))
        for h in horizons
    }
    usable_horizons = [h for h in horizons if matured_counts[h] > 0]
    if not usable_horizons:
        earliest = snapshot_dates[0].isoformat() if snapshot_dates else 'none'
        msg = (f"No matured snapshots for horizon(s) {horizons} as of {today}. "
               f"A (snapshot, horizon) pair matures when snapshot_date + horizon "
               f"<= today; earliest usable snapshot is {earliest}. "
               f"Nothing to calibrate — refusing to emit a 0.0 result.")
        print(f"[calibrate] {msg}")
        return _calib_stub(today, objective, horizons, matured_counts, msg,
                           **corpus)
    if set(usable_horizons) != set(horizons):
        dropped = [h for h in horizons if h not in usable_horizons]
        print(f"[calibrate] dropping immature horizon(s) {dropped} "
              f"(0 matured snapshots); using {usable_horizons}")
    horizons = usable_horizons

    # Window spacing: daily snapshots produce return windows that overlap by
    # (horizon - 1) days, so adjacent walk-forward "test" sets are ~99% the
    # same market period as their train sets — not independent evidence. Prefer
    # snapshot dates spaced >= the horizon apart (true de-overlap). Until
    # enough spaced matured snapshots exist, fall back to the overlapped set
    # with a LOUD warning and report the effective independent sample size
    # (span / horizon) so nobody mistakes 12 overlapping windows for 12
    # observations.
    spacing = max(horizons)
    spaced_dates = _spaced_dates(snapshot_dates, spacing)
    spaced_matured = [d for d in spaced_dates
                      if any(is_matured(d.isoformat(), h, today) for h in horizons)]
    overlapped_fallback = len(spaced_matured) < (train_size + test_size)
    if overlapped_fallback:
        dates_for_windows = snapshot_dates
        matured_all = [d for d in snapshot_dates
                       if any(is_matured(d.isoformat(), h, today) for h in horizons)]
        span_days = (max(matured_all) - min(matured_all)).days if matured_all else 0
        effective_n = max(1, span_days // spacing + 1)
        print(f"[calibrate] WARNING: only {len(spaced_matured)} matured snapshots "
              f"spaced >= {spacing}d apart (need {train_size + test_size}). Falling "
              f"back to OVERLAPPED daily windows — test sets share most of their "
              f"return period with training data. Effective independent sample "
              f"size ~{effective_n}, regardless of window count.")
    else:
        dates_for_windows = spaced_dates
        effective_n = len(spaced_matured)
        print(f"[calibrate] using {len(spaced_dates)} snapshot dates spaced "
              f">= {spacing}d apart ({len(spaced_matured)} matured) — "
              f"de-overlapped walk-forward.")

    # 3. Evidence floor. Below min_effective_n the sweep is fitting one market
    # episode; the majority-vote "recommendation" would be noise dressed as a
    # result. `readiness` reports the date this clears.
    if effective_n < min_effective_n and not force:
        msg = (f"only ~{effective_n} independent period(s) at horizon(s) "
               f"{horizons} (need {min_effective_n}); a sweep on this corpus "
               f"would fit noise. Run `backtest.py readiness` for the date "
               f"this clears, or pass --force to run anyway.")
        print(f"[calibrate] REFUSED: {msg}")
        return _calib_stub(today, objective, horizons, matured_counts, msg,
                           effective_independent_obs=effective_n,
                           min_effective_n=min_effective_n,
                           refused=True, **corpus)

    windows = generate_windows(dates_for_windows, train_size, test_size, step)
    if not windows:
        return _calib_stub(today, objective, horizons, matured_counts,
                           'Insufficient snapshots for walk-forward',
                           effective_independent_obs=effective_n, **corpus)

    # 4. Annotate returns once, shared by reference across windows.
    if yf_client is None:
        from data.yfinance_client import YFinanceClient
        yf_client = YFinanceClient()
    pdir = prices_dir if (prices_dir and os.path.isdir(prices_dir)) else None

    annotated_rows = 0
    for snap in snaps_by_date.values():
        res = annotate_snapshot_returns(snap, horizons, yf_client,
                                        prices_dir=pdir, cache_dir=cache_dir,
                                        today=today)
        annotated_rows += sum(n for n in res.values() if n)

    # Coverage guard: dates can be matured while the PRICE data doesn't reach
    # the eval date (e.g. stale parquet). Without usable forward returns every
    # objective is 0.0 and "calibration" is meaningless — refuse loudly rather
    # than emit a noise result.
    if annotated_rows == 0:
        msg = (f"0 usable forward-return rows for horizon(s) {horizons}. "
               f"{matured_counts} snapshots matured by date, but no price series "
               f"reaches the eval date — local prices are likely stale "
               f"(refresh output/prices). Refusing to emit a 0.0 result.")
        print(f"[calibrate] {msg}")
        return _calib_stub(today, objective, horizons, matured_counts, msg,
                           annotated_rows=0,
                           effective_independent_obs=effective_n, **corpus)

    # 5. Walk forward over windows with a matured test date.
    # A function so the null calibration (step 6) can replay the identical
    # sweep on permuted returns.
    def run_windows():
        window_results = []
        skipped_immature = 0
        for win in windows:
            test_matured = any(
                is_matured(td.isoformat(), h, today)
                for td in win['test_dates'] for h in horizons
            )
            if not test_matured:
                skipped_immature += 1
                continue

            train_results = [snaps_by_date[d] for d in win['train_dates']
                             if d in snaps_by_date]
            test_results = [snaps_by_date[d] for d in win['test_dates']
                            if d in snaps_by_date]

            def evaluate(params, _train=train_results):
                metrics = _evaluate_params_on_snapshots(_train, params, horizons)
                raw = compute_objective(metrics, objective)
                if lambda_reg > 0:
                    return regularized_objective(raw, params, lambda_reg)
                return raw

            search_results = grid_search(evaluate, search_space=search_space,
                                         max_evaluations=max_evaluations)
            if not search_results:
                continue

            best = search_results[0]
            best_params = best['params']
            train_obj = best['objective']

            test_metrics = _evaluate_params_on_snapshots(test_results, best_params,
                                                         horizons)
            test_obj = compute_objective(test_metrics, objective)

            window_results.append({
                'train_dates': [d.isoformat() for d in win['train_dates']],
                'test_dates': [d.isoformat() for d in win['test_dates']],
                # Serialize only the swept weight block — the full ParamSet would
                # imply the other ~30 params were calibrated when they were not.
                'best_params': _calibrated_weights(best_params),
                'train_objective': round(train_obj, 4),
                'test_objective': round(test_obj, 4),
            })
        return window_results, skipped_immature

    window_results, skipped_immature = run_windows()

    # Aggregate results
    stability = compute_stability(window_results)
    train_objs = [w['train_objective'] for w in window_results]
    test_objs = [w['test_objective'] for w in window_results]

    # Recommended params: majority vote across windows (the set selected most
    # often), tie-broken by mean test objective. Never max-test — picking the
    # single window whose params scored best out-of-sample is selection ON the
    # test data and rewards noise.
    if window_results:
        from collections import Counter, defaultdict as _dd

        def key_of(p):
            return tuple(sorted(p.items()))
        votes = Counter(key_of(w['best_params']) for w in window_results)
        test_by_key = _dd(list)
        for w in window_results:
            test_by_key[key_of(w['best_params'])].append(w['test_objective'])
        best_key = max(votes, key=lambda k: (votes[k],
                                             float(np.mean(test_by_key[k]))))
        recommended = dict(best_key)
        recommendation_basis = {
            'rule': 'majority vote across windows, tie-break mean test objective',
            'windows_won': votes[best_key],
            'windows_total': len(window_results),
            'mean_test_objective_of_winner': round(float(np.mean(test_by_key[best_key])), 4),
        }
    else:
        recommended = _calibrated_weights(default_params())
        recommendation_basis = {'rule': 'defaults (no windows)'}

    overall = {
        'mean_train_objective': round(float(np.mean(train_objs)), 4) if train_objs else None,
        'mean_test_objective': round(float(np.mean(test_objs)), 4) if test_objs else None,
        'overfit_gap': round(
            float(np.mean(train_objs)) - float(np.mean(test_objs)), 4
        ) if train_objs and test_objs else None,
        'param_stability': {k: round(v, 6) for k, v in stability.items()},
    }

    null = None
    if null_runs and window_results:
        null = _null_calibration(snaps_by_date, run_windows, null_runs, null_seed,
                                 overall)

    return {
        'date': today.isoformat(),
        'objective': objective,
        'horizon_days': horizons,
        'matured_counts': matured_counts,
        **corpus,
        'annotated_rows': annotated_rows,
        'window_spacing_days': spacing,
        'overlapped_fallback': overlapped_fallback,
        'effective_independent_obs': effective_n,
        'min_effective_n': min_effective_n,
        'forced': bool(force and effective_n < min_effective_n),
        'n_windows': len(window_results),
        'n_windows_skipped_immature': skipped_immature,
        'n_evaluations_per_window': max_evaluations,
        'calibrated_keys': sorted(SEARCH_SPACE) + ['score_weight_growth',
                                                   'score_weight_ownership'],
        'windows': window_results,
        'overall': overall,
        'recommended_params': recommended,
        'recommendation_basis': recommendation_basis,
        'null': null,
    }


def _permute_forward_returns(snaps_by_date, rng):
    """Re-pair every row's ``_fwd`` with another ticker's, one permutation for
    every snapshot (as ``models.inference.ic_permutation_test`` does), so each
    return path stays intact. Returns what ``_restore_forward_returns`` needs."""
    universe = sorted({r.get('ticker') for snap in snaps_by_date.values()
                       for r in snap.get('results', []) if r.get('ticker')})
    partner = dict(zip(universe, (universe[k] for k in rng.permutation(len(universe))),
                       strict=True))
    saved = []
    for snap in snaps_by_date.values():
        rows = snap.get('results', [])
        orig = [r.get('_fwd') for r in rows]
        saved.append((rows, orig))
        by_tk = {r.get('ticker'): f for r, f in zip(rows, orig, strict=True)}
        for r in rows:
            r['_fwd'] = by_tk.get(partner.get(r.get('ticker')))
    return saved


def _restore_forward_returns(saved):
    for rows, orig in saved:
        for r, f in zip(rows, orig, strict=True):
            r['_fwd'] = f


def _null_calibration(snaps_by_date, run_windows, n_runs, seed, overall):
    """Walk-forward calibration replayed on ticker-permuted forward returns.

    The real sweep picks the best of hundreds of weight sets on each train
    window, so its train objective is biased up however little the gates
    know. Re-running the identical sweep on returns that carry no relation to
    the scores measures that bias: the real train objective has to beat the
    null's, and the real test objective has to beat a null test objective
    centred near zero. One-sided p-values with the +1 correction.
    """
    rng = np.random.default_rng(seed)
    train, test = [], []
    for k in range(int(n_runs)):
        saved = _permute_forward_returns(snaps_by_date, rng)
        try:
            wins, _ = run_windows()
        finally:
            _restore_forward_returns(saved)
        if wins:
            train.append(float(np.mean([w['train_objective'] for w in wins])))
            test.append(float(np.mean([w['test_objective'] for w in wins])))
        print(f"[calibrate] null run {k + 1}/{n_runs}: "
              f"train {train[-1] if wins else float('nan'):.4f}, "
              f"test {test[-1] if wins else float('nan'):.4f}")

    def dist(v):
        if not v:
            return None
        a = np.asarray(v)
        return {'mean': round(float(a.mean()), 4),
                'p95': round(float(np.quantile(a, 0.95)), 4),
                'max': round(float(a.max()), 4)}

    return {
        'runs': len(train),
        'seed': seed,
        'train_objective': dist(train),
        'test_objective': dist(test),
        'p_train': permutation_p(overall.get('mean_train_objective'), train),
        'p_test': permutation_p(overall.get('mean_test_objective'), test),
        'note': ('returns permuted across tickers (one permutation per run for '
                 'every snapshot); p = share of null runs matching or beating '
                 'the real objective'),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _discover_snapshot_dates(results_dir):
    """Sorted dates of every canonical results_YYYY-MM-DD.json."""
    return [date.fromisoformat(d) for d, _ in list_snapshot_files(results_dir)]


def _load_snapshots(results_dir, dates):
    """Load the given snapshot dates (store-backed, see :func:`load_corpus`).

    Returns:
        list[dict]: Each dict is the full snapshot with 'date' and 'results'.
    """
    return load_corpus(results_dir, dates=dates)


def _evaluate_params_on_snapshots(snapshots, params, horizons):
    """Re-score snapshot results with *params* and compute backtest metrics.

    This performs a lightweight re-scoring (updating composite scores and
    ratings based on new category weights) rather than a full DCF re-run.
    The fair values from the original snapshot are preserved; only the
    scoring/rating layer changes.

    Mutates each snapshot's ``results`` rows in place (no deepcopy): this is
    the hot path of walk_forward_calibrate, and a deepcopy here costs ~50ms
    per snapshot and ~3GB peak RSS across a typical sweep.

    Returns:
        list[dict]: Backtest-compatible metric dicts, one per snapshot×horizon.
    """
    from scripts.scoring import compute_continuous_scores, apply_rating_caps

    metrics = []
    for snap in snapshots:
        results = snap.get('results', [])
        run_date = snap.get('date', '')

        # Re-score with candidate params (only changes composite weights),
        # then derive the rating exactly as the live pipeline does: composite
        # thresholds, plus the investability caps (Beneish, Altman distress,
        # liquidity, thin EDGAR history, ...) when the params enable them
        # (`rating_caps_enabled`, off by default since 2026-10-18 — pass it
        # True to measure the capped model). apply_rating_caps recomputes
        # the rating from scratch on every call, so no reset between
        # candidates is needed. Rating-bucket objectives (hit_rate / alpha /
        # information_ratio / composite) must see the rating the pipeline
        # actually emits.
        compute_continuous_scores(results, params=params)
        apply_rating_caps(results, params=params)

        # Build a lightweight metric dict compatible with objective functions.
        # Forward returns are horizon-keyed under r['_fwd'][h], pre-computed
        # once by annotate_snapshot_returns (None when the horizon is immature
        # or the ticker had no price data).
        for h in horizons:
            details = []
            for r in results:
                fwd = (r.get('_fwd') or {}).get(h)
                details.append({
                    'ticker': r.get('ticker'),
                    'rating': r.get('rating'),
                    'dcf_fv': r.get('dcf_fv'),
                    'price': r.get('price'),
                    'mos': r.get('mos'),
                    '_composite_score': r.get('_composite_score'),
                    'excess_return': fwd['excess_return'] if fwd else None,
                    'end_price': fwd['end_price'] if fwd else None,
                    'sector': r.get('sector'),
                    'industry': r.get('industry'),
                    **{k: r.get(k) for k in FACTOR_FIELDS},
                })
            metrics.append({
                'run_date': run_date,
                'horizon': h,
                'details': details,
            })
    return metrics


# ===========================================================================
# CLI: Subcommand dispatch
# ===========================================================================

def _cli_measure(args):
    """Run backtest analysis on accumulated snapshots."""
    # Override the evaluated-signal set if requested. Labels default to the
    # raw field name for ad-hoc signals not in SIGNAL_SPECS.
    if getattr(args, 'signals', None):
        _known = dict(SIGNAL_SPECS)
        SIGNAL_SPECS[:] = [(k.strip(), _known.get(k.strip(), k.strip()))
                           for k in args.signals.split(',') if k.strip()]

    horizons = [int(h.strip()) for h in args.horizons.split(',')]
    since = parse_since(args.since)

    yf_client = _cli_yf_client(args)

    prices_dir = args.prices_dir if os.path.isdir(args.prices_dir) else None
    if prices_dir:
        print(f"Using local price files from: {prices_dir}")

    report = {}
    all_metrics = run_backtest(args.results_dir, horizons, yf_client,
                               prices_dir=prices_dir, since=since,
                               cache_dir=args.cache_dir, report=report)

    if all_metrics:
        n_perm = getattr(args, 'n_perm', DEFAULT_N_PERM)
        perm = composite_ic_permutation(all_metrics, n_perm=n_perm)
        sector_ic = sector_ic_breakdown(all_metrics, n_perm=n_perm)
        factor_ic = factor_ic_breakdown(all_metrics)
        print_summary(all_metrics, perm, sector_ic, factor_ic)

        # Evidence census: how much of this is statistically independent, and
        # when the corpus becomes long enough to calibrate / test.
        dates = filter_snapshot_dates(_discover_snapshot_dates(args.results_dir),
                                      since)
        readiness = readiness_report(dates, horizons)
        print(f"\n  {'-'*60}\n  READINESS (independent evidence per horizon)\n  {'-'*60}")
        print_readiness(readiness)

        if getattr(args, 'cohort', None):
            coh = filter_metrics_to_cohort(all_metrics, cohort_key=args.cohort)
            print_signal_tables(
                coh,
                f'COHORT SPREADS — within top-quartile {args.cohort}',
                min_per_snapshot=10)
            if args.exclude_capped:
                coh2 = filter_metrics_to_cohort(all_metrics,
                                                cohort_key=args.cohort,
                                                exclude_capped=True)
                print_signal_tables(
                    coh2,
                    f'COHORT SPREADS — top-quartile {args.cohort}, '
                    'EXCL. beneish/altman-capped',
                    min_per_snapshot=10)

        out_dir = args.output_dir
        os.makedirs(out_dir, exist_ok=True)
        # --stamp names the files after the run date, so a run that crosses
        # midnight still files under the day it started.
        stamp = args.stamp or date.today().isoformat()
        xlsx = os.path.join(out_dir, f'backtest_{stamp}.xlsx')
        build_backtest_excel(all_metrics, xlsx)
        print(f"\nExcel: {xlsx}")

        # Compact machine-readable summary (committed alongside the snapshots
        # by the weekly routine so the evidence trail is versioned).
        summary_path = os.path.join(out_dir, f'backtest_summary_{stamp}.json')
        # Last, because re-scoring rewrites the rows' ratings in place.
        rescored = None
        try:
            rescored = rescored_current_view(report.get('_kept') or [], horizons,
                                             n_perm=getattr(args, 'n_perm', DEFAULT_N_PERM))
        except Exception as e:
            logger.warning('re-scored view failed (%s); summary carries as-recorded only', e)
        summary = build_measure_summary(all_metrics, horizons, since, stamp,
                                        readiness, report, rescored=rescored,
                                        permutation=perm, sector_ic=sector_ic,
                                        factor_ic=factor_ic)
        print_regimes_and_rescored(summary['regimes'], rescored)
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"Summary: {summary_path}")
        for d in summary.get('deferred', []):
            print(f"\n  DEFERRED: {d['run_date']} +{d['horizon']}d — {d['reason']}."
                  f" It is measured once the benchmark settles.")
        low = [c for c in summary['coverage']
               if c['coverage'] is not None and c['coverage'] < MIN_RETURN_COVERAGE]
        if low:
            print(f"\n  WARNING: {len(low)} (date, horizon) pair(s) priced below "
                  f"{MIN_RETURN_COVERAGE:.0%} of their tickers: "
                  + ', '.join(f"{c['run_date']}+{c['horizon']}d "
                              f"{c['coverage']:.1%}" for c in low))
    else:
        print("\nNo backtest results to report yet.")
        print("As you accumulate snapshots over time, the backtest will activate.")


def _git_head():
    """The commit the backtest ran from, or None outside a git checkout."""
    import subprocess
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        return subprocess.check_output(
            ['git', '-C', repo, 'rev-parse', 'HEAD'], text=True,
            stderr=subprocess.DEVNULL, timeout=10).strip() or None
    except (OSError, subprocess.SubprocessError) as e:
        logger.debug('git rev-parse failed (%s)', e)
        return None


def model_regimes(all_metrics):
    """As-recorded metrics grouped by the scoring model that rated them.

    ``[{params_hash, first, last, snapshots, composite_ic, rating_buckets}]``,
    oldest regime first. More than one entry means the weekly headline pools
    ratings from different models.
    """
    by_hash = defaultdict(list)
    for m in all_metrics:
        by_hash[m.get('params_hash') or UNFINGERPRINTED].append(m)
    out = []
    for h, ms in by_hash.items():
        dates = sorted({m['run_date'] for m in ms})
        out.append({
            'params_hash': h, 'first': dates[0], 'last': dates[-1],
            'snapshots': len(dates),
            'composite_ic': {str(k): v for k, v in composite_ic_summary(ms).items()},
            'rating_buckets': {str(k): v for k, v in aggregate_buckets(ms).items()},
        })
    return sorted(out, key=lambda r: (r['first'], r['params_hash']))


def rescored_current_view(snapshots, horizons, n_perm=0):
    """Today's scoring model re-applied to every usable snapshot.

    The as-recorded headline measures whatever model rated each day, so after
    a weight change it pools two models. This view re-scores every snapshot's
    stored fields with ``default_params()`` (the calibrate path, so ratings
    match what the live pipeline would emit) and measures one model across
    the whole corpus. Caveat: if the current weights were chosen by
    calibrating on this corpus, the view is in-sample — walk-forward
    calibrate is the out-of-sample test.

    Mutates the rows' rating/_composite_score in place (like calibrate), so
    call it only after the as-recorded metrics have been computed. ``n_perm``
    > 0 adds the ticker-permutation test of its IC.
    """
    metrics = _evaluate_params_on_snapshots(snapshots, default_params(), horizons)
    metrics = [m for m in metrics
               if any(d.get('excess_return') is not None for d in m['details'])]
    return {
        'params_hash': scoring_params_hash(),
        'snapshots': len({m['run_date'] for m in metrics}),
        'composite_ic': {str(h): v for h, v in composite_ic_summary(metrics).items()},
        'rating_buckets': {str(h): v for h, v in aggregate_buckets(metrics).items()},
        'rating_bucket_inference': {str(h): v for h, v in
                                    rating_bucket_inference(metrics).items()},
        'composite_ic_permutation': {str(h): v for h, v in
                                     composite_ic_permutation(metrics, n_perm).items()},
        'sector_ic': {str(h): v for h, v in
                      sector_ic_breakdown(metrics, n_perm).items()},
        'factor_ic': {str(h): v for h, v in factor_ic_breakdown(metrics).items()},
        'note': ('current weights and gates re-applied to every snapshot; '
                 'in-sample if those weights were calibrated on this corpus'),
    }


def build_measure_summary(all_metrics, horizons, since, stamp, readiness,
                          report=None, rescored=None, permutation=None,
                          sector_ic=None, factor_ic=None):
    """The versioned ``backtest_summary_<stamp>.json`` body.

    Beyond the headline IC and rating buckets it carries what is needed to
    compare one week with the next without reading stdout: the code it ran
    from, the snapshots skipped (and why), the matured (date, horizon) pairs
    that produced nothing, and per pair how much of the snapshot was priced
    and which ratings the unpriced names held. ``composite_ic`` carries each
    horizon's block-bootstrap CI, ``composite_ic_permutation`` the ticker
    permutation test (``permutation``, from ``composite_ic_permutation``),
    ``rating_bucket_inference`` per-snapshot bucket means with CIs, and
    ``sector_ic`` the within/between-sector split (``sector_ic_breakdown``;
    computed here without its permutation test when not passed), and
    ``factor_ic`` the IC net of common factors (``factor_ic_breakdown``).
    """
    if sector_ic is None:
        sector_ic = sector_ic_breakdown(all_metrics)
    if factor_ic is None:
        factor_ic = factor_ic_breakdown(all_metrics)
    report = report or {}
    coverage = [dict({'run_date': m['run_date'], 'horizon': m['horizon']},
                     **(m.get('coverage') or {}))
                for m in sorted(all_metrics,
                                key=lambda m: (m['horizon'], m['run_date']))]
    return {
        'date': stamp,
        'horizons': horizons,
        'since': since.isoformat() if since else None,
        'provenance': {
            'git_sha': _git_head(),
            'current_params_hash': scoring_params_hash(),
            'min_return_coverage': MIN_RETURN_COVERAGE,
            'snapshots_loaded': report.get('loaded'),
            'snapshots_usable': report.get('usable'),
        },
        'snapshots': sorted({m['run_date'] for m in all_metrics}),
        'skipped_snapshots': report.get('skipped', []),
        'unmeasured': report.get('unmeasured', []),
        'deferred': report.get('deferred', []),
        'coverage': coverage,
        'readiness': {str(h): {k: (v.isoformat() if isinstance(v, date) else v)
                               for k, v in r.items()}
                      for h, r in readiness.items()},
        'composite_ic': {str(h): v for h, v in
                         composite_ic_summary(all_metrics).items()},
        'rating_buckets': {str(h): v for h, v in
                           aggregate_buckets(all_metrics).items()},
        'rating_bucket_inference': {str(h): v for h, v in
                                    rating_bucket_inference(all_metrics).items()},
        'composite_ic_permutation': {str(h): v for h, v in
                                     (permutation or {}).items()},
        'sector_ic': {str(h): v for h, v in sector_ic.items()},
        'factor_ic': {str(h): v for h, v in factor_ic.items()},
        'signals': signal_summary(all_metrics),
        'mc_band': {str(h): v for h, v in mc_band_coverage(all_metrics).items()},
        # Other DCF growth models' range checks, apart from v1's (mc_band_v2 …).
        **{model_key('mc_band', mdl): {str(h): v for h, v in mc_band_coverage(all_metrics, mdl).items()}
           for mdl in growth_models(all_metrics) if mdl != 'v1'},
        'regimes': model_regimes(all_metrics),
        'rescored_current': rescored,
    }


def _ic_ci_text(v):
    """' (t_eff 1.23, 90% CI [-0.010, +0.050])' for a composite_ic entry."""
    parts = []
    if v.get('t_stat_effective') is not None:
        parts.append(f"t_eff {v['t_stat_effective']:.2f}")
    b = v.get('bootstrap')
    if b and b.get('ci_low') is not None:
        parts.append(f"90% CI [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]")
    return f" ({', '.join(parts)})" if parts else ''


def print_regimes_and_rescored(regimes, rescored):
    """stdout: the as-recorded IC per scoring model, then the re-scored view."""
    print(f"\n  {'-'*60}\n  SCORING MODELS IN THE CORPUS (as-recorded ratings)\n  {'-'*60}")
    for r in regimes:
        ics = ', '.join(f"{h}d IC {v['mean_ic']:+.3f}{_ic_ci_text(v)}"
                        for h, v in sorted(r['composite_ic'].items(), key=lambda kv: int(kv[0])))
        print(f"  {r['params_hash']:<16s} {r['first']} .. {r['last']}  "
              f"{r['snapshots']:>3d} snapshot(s)  {ics or 'no matured pairs'}")
    if len(regimes) > 1:
        print("  NOTE: the headline above pools ratings from these models.")
    if not rescored:
        return
    print(f"\n  {'-'*60}\n  CURRENT MODEL ({rescored['params_hash']}) RE-SCORED OVER "
          f"{rescored['snapshots']} SNAPSHOT(S)\n  {'-'*60}")
    print(f"  ({rescored['note']})")
    print_composite_ic({int(h): v for h, v in rescored['composite_ic'].items()},
                       rescored.get('composite_ic_permutation'))
    print_sector_ic(rescored.get('sector_ic'))
    print_factor_ic(rescored.get('factor_ic'))
    print_rating_inference(rescored.get('rating_bucket_inference'))
    for h, by_rating in sorted(rescored['rating_buckets'].items(), key=lambda kv: int(kv[0])):
        print(f"\n  {h}d  {'Rating':<10s} {'n':>7s} {'Mean ex':>9s} {'Median ex':>10s} {'Beat SPY':>9s}")
        for rating, v in by_rating.items():
            print(f"       {rating:<10s} {v['n']:>7d} {v['mean_excess']:>+9.2%} "
                  f"{v['median_excess']:>+10.2%} {v['hit_rate']:>9.0%}")


def _cli_yf_client(args):
    """The live-price fallback client, or None under --local-prices-only."""
    if getattr(args, 'local_prices_only', False):
        print("Local prices only: tickers without a parquet go unmeasured.")
        return None
    from data.yfinance_client import YFinanceClient
    return YFinanceClient()


def _cli_readiness(args):
    """Evidence census from snapshot dates only (no prices, no loading)."""
    horizons = [int(h) for h in args.horizons.split(',')]
    since = parse_since(args.since)
    all_dates = _discover_snapshot_dates(args.results_dir)
    dates = filter_snapshot_dates(all_dates, since)
    today = date.today()
    span = (f" ({dates[0].isoformat()} → {dates[-1].isoformat()})"
            if dates else '')
    print(f"Snapshots: {len(all_dates)} total, {len(dates)} on/after "
          f"{since or 'the beginning'}{span}   today {today}")
    if not dates:
        print("Nothing to assess.")
        return
    print_readiness(readiness_report(dates, horizons, today=today,
                                     train_size=args.train_size,
                                     test_size=args.test_size))


def _cli_calibrate(args):
    """Run walk-forward parameter calibration."""
    horizons = [int(h) for h in args.horizons.split(',')]

    space = None
    if getattr(args, 'include_thresholds', False):
        space = dict(SEARCH_SPACE)
        space.update(THRESHOLD_SPACE)
        if args.objective == 'rank_ic':
            print("[calibrate] NOTE: rating thresholds cannot affect rank_ic "
                  "(it reads the raw composite score); use a rating-bucket "
                  "objective (hit_rate/alpha/composite) to calibrate them.")

    result = walk_forward_calibrate(
        results_dir=args.results_dir,
        horizons=horizons,
        train_size=args.train_size,
        test_size=args.test_size,
        objective=args.objective,
        max_evaluations=args.max_evals,
        lambda_reg=args.lambda_reg,
        prices_dir=args.prices_dir,
        search_space=space,
        since=parse_since(args.since),
        min_effective_n=args.min_effective_n,
        force=args.force,
        null_runs=getattr(args, 'null_runs', 0),
    )

    overall = result.get('overall', {})
    # Refuse to write a meaningless 0.0 result when no horizon is matured, or
    # a noise result when the corpus is too short.
    if result.get('n_windows', 0) == 0:
        print(f"\nNo calibration performed: {overall.get('error', 'no usable windows')}")
        print(f"Matured snapshots by horizon: {result.get('matured_counts')}")
        if result.get('n_snapshots_skipped_inconsistent'):
            print(f"Skipped (missing gate fields): {result['skipped_inconsistent']}")
        return

    # Default filename embeds the horizon so per-horizon runs (30d, 90d)
    # don't clobber each other.
    hz_tag = '-'.join(str(h) for h in result.get('horizon_days', horizons))
    out_path = args.output or os.path.join(
        args.results_dir,
        f'calibration_h{hz_tag}_{date.today().isoformat()}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, default=str)
    print(f'Calibration results written to {out_path}')

    print(f"\nObjective:            {result.get('objective')}")
    print(f"Horizon(s):           {result.get('horizon_days')}")
    print(f"Corpus:               since {result.get('since')}; "
          f"{result.get('n_snapshots_before_since', 0)} before --since, "
          f"{result.get('n_snapshots_skipped_inconsistent', 0)} missing gate fields")
    print(f"Matured by horizon:   {result.get('matured_counts')}")
    if result.get('forced'):
        print(f"FORCED:               effective n {result.get('effective_independent_obs')}"
              f" < {result.get('min_effective_n')} — treat as exploratory only")
    print("Window mode:          "
          + ("OVERLAPPED fallback — effective independent obs "
             f"~{result.get('effective_independent_obs')}"
             if result.get('overlapped_fallback')
             else f"de-overlapped (spacing {result.get('window_spacing_days')}d)"))
    print(f"Windows:              {result['n_windows']}"
          f" (skipped immature: {result.get('n_windows_skipped_immature', 0)})")
    print(f"Mean train objective: {overall.get('mean_train_objective')}")
    print(f"Mean test objective:  {overall.get('mean_test_objective')}")
    print(f"Overfit gap:          {overall.get('overfit_gap')}")
    null = result.get('null')
    if null:
        nt, ns = null.get('train_objective') or {}, null.get('test_objective') or {}
        print(f"Null ({null['runs']} permuted runs): train mean {nt.get('mean')} "
              f"p95 {nt.get('p95')} -> p {null.get('p_train')}; "
              f"test mean {ns.get('mean')} p95 {ns.get('p95')} -> p {null.get('p_test')}")
    rb = result.get('recommendation_basis', {})
    print(f"Recommended weights:  {result.get('recommended_params')}")
    print(f"  basis: {rb.get('rule')} "
          f"(won {rb.get('windows_won')}/{rb.get('windows_total')} windows, "
          f"mean test {rb.get('mean_test_objective_of_winner')})")


def _cli_annotate(args):
    """Warm the forward-return sidecar cache for all snapshots x horizons."""
    horizons = [int(h) for h in args.horizons.split(',')]
    yf_client = _cli_yf_client(args)
    pdir = args.prices_dir if os.path.isdir(args.prices_dir) else None
    if pdir:
        print(f"Using local price files from: {pdir}")

    dates = _discover_snapshot_dates(args.results_dir)
    today = date.today()
    matured_counts = {
        h: sum(1 for d in dates if is_matured(d.isoformat(), h, today))
        for h in horizons
    }
    print(f"Snapshots: {len(dates)}   Matured by horizon: {matured_counts}")
    for h in horizons:
        if matured_counts[h] == 0:
            print(f"[annotate] horizon {h}d: 0 matured snapshots — skipping "
                  f"(nothing to compute yet).")

    total = 0
    for d in dates:
        loaded = _load_snapshots(args.results_dir, [d])
        if not loaded:
            continue
        res = annotate_snapshot_returns(loaded[0], horizons, yf_client,
                                        prices_dir=pdir,
                                        cache_dir=args.cache_dir, today=today)
        done = {h: n for h, n in res.items() if n is not None}
        if done:
            total += len(done)
            print(f"  {d.isoformat()}: annotated {done}")
    print(f"\nCache warmed under {args.cache_dir} ({total} matured (date,horizon) pairs).")


# The subcommands, and the flags argparse accepts BEFORE one. The legacy shim
# needs both: a leading top-level flag is not a missing subcommand. Any new
# top-level flag must be added here too (test_backtest.py::TestLegacyCliShim
# walks every argv form against this list).
CLI_SUBCOMMANDS = ('readiness', 'measure', 'calibrate', 'annotate')
CLI_TOP_LEVEL_FLAGS = ('--no-store',)


def apply_legacy_cli_shim(argv, subcommands=CLI_SUBCOMMANDS,
                          top_level_flags=CLI_TOP_LEVEL_FLAGS):
    """Return *argv* with ``measure`` inserted when no subcommand was given.

    Before the subcommand split this script was invoked as
    ``backtest.py --results-dir ...``; those invocations still work.

    The subcommand is located after skipping any top-level flags, so
    ``backtest.py --no-store measure`` reads as an explicit ``measure``. Keying
    on ``argv[1]`` alone (as this did until the ``--no-store`` flag landed) saw
    the flag as a missing subcommand and rewrote argv to
    ``measure --no-store measure``, which argparse rejects — i.e. every
    ``--no-store`` invocation failed. A legacy invocation that carries a
    top-level flag gets ``measure`` inserted AFTER it, where the parser expects
    the subcommand.
    """
    argv = list(argv)
    rest = [a for a in argv[1:] if a not in top_level_flags]
    if rest and (rest[0] in subcommands or rest[0] in ('-h', '--help')):
        return argv                      # explicit subcommand (or help)
    if rest and not rest[0].startswith('-'):
        return argv                      # unknown positional — argparse reports it
    print("[backtest] no subcommand given — defaulting to 'measure' "
          "(legacy CLI compatibility)")
    i = 1
    while i < len(argv) and argv[i] in top_level_flags:
        i += 1
    argv.insert(i, 'measure')
    return argv


if __name__ == '__main__':
    import argparse

    sys.argv = apply_legacy_cli_shim(sys.argv)

    parser = argparse.ArgumentParser(
        description='Backtest + calibrate the stock model. Subcommands share '
                    'the same results_*.json snapshots and objective functions.')
    parser.add_argument('--no-store', action='store_true',
                        help='Parse every snapshot from its JSON file instead '
                             'of reading output/snapshots.duckdb (the store '
                             'holds the same scoring fields and far less RAM; '
                             'use this to compare the two paths).')
    sub = parser.add_subparsers(dest='command', required=True,
                                metavar='{readiness,measure,calibrate,annotate}')
    _since_help = ('Ignore snapshots dated before this (YYYY-MM-DD). Default: '
                   f'{MIN_CONSISTENT_DATE} (first snapshot with the full '
                   'post-rebalance gate set — earlier ones lack current gate '
                   'fields). Pass "none" to disable.')

    # ---- readiness ----
    p_ready = sub.add_parser(
        'readiness',
        help='How much independent evidence the corpus holds, and when '
             'calibration / a significance test become possible.',
        description='Reads snapshot DATES only. Reports, per horizon, matured '
                    'snapshots, effective independent periods (span // horizon '
                    '+ 1), de-overlapped walk-forward readiness, and the '
                    'calendar dates at which each milestone arrives.')
    p_ready.add_argument('--results-dir', default='output')
    p_ready.add_argument('--horizons', default='30,90,180')
    p_ready.add_argument('--since', default=None, help=_since_help)
    p_ready.add_argument('--train-size', type=int, default=3)
    p_ready.add_argument('--test-size', type=int, default=1)
    p_ready.set_defaults(func=_cli_readiness)

    # ---- measure ----
    p_measure = sub.add_parser(
        'measure',
        help='Run backtest analysis on accumulated snapshots.',
        description='Loads results_*.json snapshots, computes forward returns '
                    'over the given horizons, and writes a styled Excel report.')
    p_measure.add_argument('--results-dir', default='output',
                           help='Directory containing results_*.json files')
    p_measure.add_argument('--horizons', default='30,90,180',
                           help='Comma-separated horizon days (default: 30,90,180)')
    p_measure.add_argument('--prices-dir', default='output/prices',
                           help='Directory of per-ticker Parquet price files '
                                '(default: output/prices)')
    p_measure.add_argument('--signals', default=None,
                           help='Comma-separated signal field names to evaluate '
                                'by quartile (default: SIGNAL_SPECS). Any field '
                                'present on the stock rows works.')
    p_measure.add_argument('--cohort', default=None, metavar='FIELD',
                           help='Also evaluate each signal WITHIN the per-snapshot '
                                'top quartile of this field (e.g. --cohort mos).')
    p_measure.add_argument('--exclude-capped', action='store_true',
                           help='With --cohort: drop rows already vetoed by the '
                                'beneish/altman-distress rating caps.')
    p_measure.add_argument('--since', default=None, help=_since_help)
    p_measure.add_argument('--cache-dir', default='output/returns',
                           help='Forward-return sidecar cache (default: output/returns)')
    p_measure.add_argument('--output-dir', default='output',
                           help='Where backtest_<stamp>.xlsx and backtest_summary_<stamp>.json go')
    p_measure.add_argument('--stamp', default=None, metavar='YYYY-MM-DD',
                           type=lambda v: date.fromisoformat(v).isoformat(),
                           help='Date in the output file names (default: today)')
    p_measure.add_argument('--local-prices-only', action='store_true',
                           help='Measure from --prices-dir only; never fetch a missing ticker '
                                'from yfinance (the cloud routine downloads every '
                                'price first).')
    p_measure.add_argument('--n-perm', type=int, default=DEFAULT_N_PERM,
                           help='Ticker permutations for the IC significance test '
                                f'(default: {DEFAULT_N_PERM}; 0 skips it)')
    p_measure.set_defaults(func=_cli_measure)

    # ---- calibrate ----
    p_cal = sub.add_parser(
        'calibrate',
        help='Walk-forward parameter calibration over rolling train/test windows.',
        description='Splits snapshots into rolling train/test windows; for each '
                    'window, sweeps the parameter grid using the chosen objective '
                    'and records out-of-sample performance.')
    p_cal.add_argument('--results-dir', default='output',
                       help='Directory with results_*.json files')
    p_cal.add_argument('--horizons', default='30',
                       help='Comma-separated forward return horizons in days '
                            '(default: 30 — the only matured horizon for current data)')
    p_cal.add_argument('--train-size', type=int, default=3)
    p_cal.add_argument('--test-size', type=int, default=1)
    p_cal.add_argument('--objective', default='rank_ic',
                       choices=['rank_ic', 'hit_rate', 'alpha',
                                'information_ratio', 'composite'],
                       help='Objective to maximise (default: rank_ic — '
                            'full-population Spearman IC, robust to thin BUY counts)')
    p_cal.add_argument('--max-evals', type=int, default=400,
                       help='Cap on parameter combos per window. The trimmed '
                            'score-weight grid has ~343 raw combos, so the '
                            'default enumerates it exhaustively (no sampling).')
    p_cal.add_argument('--lambda-reg', type=float, default=0.05)
    p_cal.add_argument('--prices-dir', default='output/prices',
                       help='Directory of per-ticker Parquet price files '
                            '(default: output/prices)')
    p_cal.add_argument('--include-thresholds', action='store_true',
                       help='Also sweep rating_threshold_buy/lean (grid ~12x '
                            'larger, sampled above --max-evals). Only rating-'
                            'bucket objectives can see thresholds.')
    p_cal.add_argument('--output', default=None,
                       help='Output JSON path (default: output/calibration_DATE.json)')
    p_cal.add_argument('--since', default=None, help=_since_help)
    p_cal.add_argument('--min-effective-n', type=int, default=MIN_EFFECTIVE_N,
                       help='Refuse below this many independent periods '
                            f'(span // horizon + 1). Default {MIN_EFFECTIVE_N}.')
    p_cal.add_argument('--null-runs', type=int, default=0, metavar='N',
                       help='Replay the sweep N times on ticker-permuted returns '
                            'and report p-values for the train and test '
                            'objectives (each run costs a full sweep; default 0)')
    p_cal.add_argument('--force', action='store_true',
                       help='Run even below --min-effective-n (result is '
                            'flagged "forced": exploratory only).')
    p_cal.set_defaults(func=_cli_calibrate)

    # ---- annotate ----
    p_ann = sub.add_parser(
        'annotate',
        help='Warm the forward-return sidecar cache (no calibration).',
        description='Computes forward returns for every matured (snapshot, '
                    'horizon) pair and caches them under output/returns/, so '
                    'calibrate/measure runs reuse them without refetching.')
    p_ann.add_argument('--results-dir', default='output',
                       help='Directory with results_*.json files')
    p_ann.add_argument('--horizons', default='30',
                       help='Comma-separated horizon days (default: 30)')
    p_ann.add_argument('--prices-dir', default='output/prices',
                       help='Directory of per-ticker Parquet price files')
    p_ann.add_argument('--cache-dir', default='output/returns',
                       help='Sidecar cache directory (default: output/returns)')
    p_ann.add_argument('--local-prices-only', action='store_true',
                       help='Read --prices-dir only; never fetch a missing ticker '
                            'from yfinance.')
    p_ann.set_defaults(func=_cli_annotate)


    args = parser.parse_args()
    if args.no_store:
        # Module level under __main__, so this rebinds the global the loaders read.
        USE_SNAPSHOT_STORE = False
        print('[backtest] --no-store: reading snapshots from JSON files')
    args.func(args)
