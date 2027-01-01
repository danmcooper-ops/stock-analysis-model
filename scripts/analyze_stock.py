# scripts/analyze_stock.py
import collections
import gc
from concurrent.futures import ThreadPoolExecutor
import sys
import os
import io
import json
import logging
import re
import threading
import time
import warnings
from datetime import date
from statistics import median as _median
import numpy as np
import pandas as pd
from urllib.request import urlopen, Request
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load .env from project root (simple key=value parser, no dependency needed)
_env_path = os.path.join(os.path.dirname(__file__), '..', '.env')
if os.path.exists(_env_path):
    try:
        with open(_env_path, encoding='utf-8') as _f:
            for _line in _f:
                _line = _line.strip()
                if _line and not _line.startswith('#') and '=' in _line:
                    _k, _v = _line.split('=', 1)
                    os.environ.setdefault(_k.strip(), _v.strip())
    except (OSError, UnicodeDecodeError) as _e:
        print(f"[WARN] Could not read .env ({_e}); continuing with process env only.",
              file=sys.stderr)

from data.screen_skip_cache import ScreenSkipCache
from data.throttle import SEC_MIN_INTERVAL, Throttle
from data.yfinance_client import (YFinanceClient, EmptyYahooResponseError,
                                  YahooRateLimitError, probe_yahoo,
                                  MCAP_MAX_PLAUSIBLE)
from data.treasury_rate import fetch_risk_free_rate
from data.coverage import coverage_check, format_coverage
from data.issuers import collapse_duplicate_listings, one_listing_per_issuer
from models.capm import (calculate_beta, r2_diagnostic, ggm_implied_re, buildup_re,
                         weekly_returns, rolling_betas, ROLLING_BETA_WINDOWS)
from models.dcf import (two_stage_ev_valuation, fair_value_leg, dcf_sensitivity,
                        two_stage_ev_exit_multiple_valuation, monte_carlo_dcf,
                        reverse_dcf, blend_fair_value_legs)
from models.ratios import (compute_ratios, calculate_roic, calculate_wacc,
                           calculate_fundamental_growth, compute_dupont,
                           through_cycle_tax_rate)
from models.quality import (calculate_earnings_quality, calculate_piotroski_f,
                            calculate_revenue_cagr, calculate_interest_coverage,
                            calculate_net_debt_ebitda, calculate_ebitda, get_net_debt,
                            get_ev_to_equity_bridge,
                            calculate_altman_z, calculate_beneish_m)
from models.market import compute_relative_multiples, compute_analyst_consensus, extract_next_earnings
from models import growth_v2
from models.montecarlo import evidence_growth_sigma, growth_sigma, quantile_rank, seed_from_ticker
from models.ddm import (ddm_eligibility, estimate_ddm_growth, two_stage_ddm_valuation,
                         ddm_h_model_valuation, monte_carlo_ddm)
from models.epv import earnings_power_value_valuation, epv_with_growth_premium
from models.rim import (residual_income_model_valuation,
                        retention_from_shareholder_returns)
from models.nav import tangible_equity_per_share
from models.portfolio import position_sizes, concentration_analysis
from models.sector_pool import industry_concentration, is_balance_sheet_financial
from models.utils import rank
from models.field_keys import (OPERATING_CF_KEYS, CAPEX_KEYS, _get,
                               CASH_KEYS, NET_INCOME_KEYS, EQUITY_KEYS,
                               INFO_ANNUAL_DEBT, INFO_DEBT_HISTORY, INFO_LENDER,
                               INFO_PARTIAL_DEBT, INFO_PARTIAL_TAGGED, INFO_ZERO_DEBT_WRONG, annual_debt_history, borrows_to_lend,
                               annual_debt_ex_leases,
                               get_total_debt)
from scripts.report_excel import build_excel
from scripts.report_html import build_html
from data.macro_client import MacroClient
from models.macro import (assess_macro_regime, compute_macro_adjustments,
                          print_macro_summary, generate_sector_signals,
                          compute_sector_rs_from_local)
from models.narrative import generate_stock_narrative, generate_financial_summary
from data.news_client import NewsClient
from data.news_relevance import order_headlines
from data.news_tags import tag_headline
from data.tiingo_client import TiingoClient
from data.sec_legal_client import SECLegalClient
from data.finnhub_supply_client import FinnhubSupplyClient
from data.sec_supply_client import SECSupplyClient
from data.sec_xbrl_client import SECXBRLClient
from data.splits import adjust_for_ticker, pending_spin_off
from data.fx_convert import (FLOW, STOCK, convert_statement_df, get_spot_fx_rate,
                             newest_period_end, rebase_statements,
                             spot_rebase_factors)
from data.sec_insider_client import SECInsiderClient
from data.provenance import ProvenanceRecorder
from data import kept_companies
from data.price_store import after_last_invalid, mass_stop, stopped_trading
from data.snapshot_store import (SnapshotStore, prior_snapshot_file, read_snapshot,
                                 sync_snapshot_file, write_snapshot_file)
from data.culture_client import CultureClient

from scripts.config import (ERP, TERMINAL_GROWTH_RATE, PHASE2_IO_WORKERS,
                            SHARES_MAX_SPAN_YEARS, STALE_LAG_YEARS,
                            PHASE1_LOCAL_PRICE_MAX_AGE_DAYS, SEC_CIK_PREDECESSORS,
                            CARRY_FORWARD_MAX_PRICE_LAG_BARS,
                            CARRY_FORWARD_STOPPED_MAX_SHARE,
                            CARRY_FORWARD_STOPPED_GUARD_FLOOR,
                            PHASE1_IO_WORKERS, PHASE1_PREFETCH_WINDOW_MULT,
                            PHASE1_EMPTY_RATE_ALARM, PHASE1_EMPTY_ALARM_MIN_CALLS,
                            YF_REQUEST_DELAY, YF_REQUEST_DELAY_MAX,
                            YF_THROTTLE_PENALTY, YF_THROTTLE_RELAX,
                            YF_RATE_LIMIT_PAUSE, YF_RATE_LIMIT_PAUSE_MAX,
                            YF_RATE_LIMIT_BUDGET, YF_RATE_LIMIT_PROBE_INTERVAL,
                            YF_STARTUP_COOLDOWN_SEC, YF_STARTUP_PROBE_INTERVAL_SEC,
                            NEWS_REQUEST_DELAY, NEWS_REQUEST_DELAY_MAX,
                            NEWS_THROTTLE_PENALTY, NEWS_THROTTLE_RELAX,
                            NEWS_RATE_LIMIT_BREAKER, NEWS_MAX_SECTOR_ITEMS,
                            NEWS_MAX_TOTAL,
                            RIM_SPREAD_PERSISTENCE, RIM_MAX_BOOK_GROWTH,
                            GROWTH_WEIGHT_FCF, GROWTH_WEIGHT_REV,
                            GROWTH_WEIGHT_ANALYST_ST, GROWTH_WEIGHT_ANALYST_LT,
                            GROWTH_WEIGHT_EARNINGS_G, GROWTH_WEIGHT_FUNDAMENTAL,
                            SURPRISE_THRESHOLD, SURPRISE_UPLIFT,
                            MARGIN_TREND_SENSITIVITY,
                            BETA_MIN, BETA_MAX, RE_MIN, RE_MAX, RE_CAP_SPREAD,
                            BETA_PRIOR_MEAN, BETA_PRIOR_SD,
                            CAPEX_DA_THRESHOLD, EXCESS_CAPEX_ADDBACK,
                            YIELD_CEILING_MULT, YIELD_CEILING_WINDOW,
                            DCF_UNLEVER_INTEREST, DCF_DEFAULT_TAX_RATE, DCF_MAX_TAX_RATE,
                            HYPER_GROWTH_CAP, ANALYST_HAIRCUT, FALLBACK_GROWTH, DCF_GROWTH_MODEL,
                            DCF_YEARS, DCF_STAGE1,
                            EXIT_MULT_DIVERGENCE_THRESHOLD,
                            EXIT_MULT_DEFAULT_EV_EBITDA,
                            EXIT_MULT_MIN, EXIT_MULT_MAX,
                            MC_ITERATIONS, MC_GROWTH_SIGMA_RATIO, MC_GROWTH_SIGMA_FLOOR,
                            MC_GROWTH_SIGMA_CAP, MC_GROWTH_SIGMA_HISTORY_YEARS,
                            MC_GROWTH_SIGMA_EVIDENCE,
                            MC_WACC_SIGMA, MC_ERP_SIGMA, MC_DISCOUNT_SIGMA_MAX,
                            MC_TERMINAL_GROWTH_SIGMA, MC_EXIT_MULT_SIGMA_RATIO,
                            MC_HIGH_DIVERGENCE_SIGMA_MULT, MC_WACC_TG_CORRELATION,
                            DDM_HIGH_GROWTH_YEARS, DDM_BLEND_WEIGHT,
                            DCF_BLEND_WEIGHT_WITH_DDM, DDM_DIVERGENCE_THRESHOLD,
                            BLEND_TRIGGER, BLEND_DCF_WEIGHT, BLEND_MULT_WEIGHT,
                            EV_EBITDA_OUTLIER_MAX, MIN_SECTOR_STOCKS,
                            MIN_MORNINGSTAR_SAMPLE,
                            _get_sector_config)
from scripts.scoring import (_mc_confidence_label, latest_reported_year, score_and_rate,
                             _print_validation_stats)

logger = logging.getLogger('analyze_stock')


# ---------------------------------------------------------------------------
# Local price file helpers
# ---------------------------------------------------------------------------

_FOUNDER_OVERRIDES_CACHE = None
_WIKIDATA_FOUNDERS_CACHE = None
_HONORIFICS = ('mr.', 'mrs.', 'ms.', 'miss', 'dr.', 'prof.', 'sir')

# Founder-led detection requires the founder to hold a CURRENT executive role
# (see data/founder_overrides.json for the definition). These token sets gate
# both detection layers so retired / board-only founders don't trip the flag.
#   - _FOUNDER_NONEXEC_MARKERS: if present, the role is honorary/board-only and
#     never counts (Chairman Emeritus, Founder & Director, retired, advisor).
#   - _EXEC_TITLE_TOKENS: at least one must be present for the role to count.
# Order matters: a title is executive only if it has an exec token AND no
# non-exec marker (so "Non-Executive Chairman" and "Chairman Emeritus" fail).
_FOUNDER_NONEXEC_MARKERS = ('emeritus', 'retired', 'former', 'non-executive',
                            'non executive', 'advisor', 'advisory')
# Descriptive exec phrases matched as substrings; "chief " covers every C-suite
# (Chief Executive/Operating/Technology/... Officer).
_EXEC_TITLE_PHRASES = ('chief ', 'president', 'executive chair', 'managing partner')
# Acronyms matched on word boundaries — a naive substring would mis-fire (e.g.
# "cto" lives inside "dire-cto-r", which would wrongly flag "Founder & Director").
_EXEC_TITLE_ABBR_RE = re.compile(r'\b(?:ceo|coo|cto|cfo)\b')


def _is_executive_title(title):
    """True if an officer title denotes a CURRENT executive role.

    Counts CEO / President / C-suite / COO / CTO / Executive Chair. Excludes
    honorary or board-only roles (Chairman Emeritus, Founder & Director, retired,
    advisor, non-executive) and a bare "Chairman" with no executive qualifier.
    """
    t = (title or '').lower()
    if not t:
        return False
    if any(x in t for x in _FOUNDER_NONEXEC_MARKERS):
        return False
    if any(x in t for x in _EXEC_TITLE_PHRASES):
        return True
    return bool(_EXEC_TITLE_ABBR_RE.search(t))


def _flow_to_annual(history):
    # The current EDGAR client returns one value per fiscal year keyed by
    # integer year (or its string form after JSON round-trip). Legacy
    # snapshots used date-string keys ("YYYY-MM-DD") with mixed quarterly
    # + annual entries — for those, sum 4-quarter years and pass through
    # annual-only years; mixed-period legacy years are dropped (the old
    # behavior, retained for backwards compatibility with stored data).
    if not history:
        return {}
    by_year = {}
    for k, v in history.items():
        if v is None:
            continue
        ks = str(k)
        try:
            yr = int(ks[:4])
        except (TypeError, ValueError):
            continue
        is_annual_key = isinstance(k, int) or (len(ks) == 4 and ks.isdigit())
        by_year.setdefault(yr, []).append((is_annual_key, v))
    # If any year has 4 quarterly entries the series is quarterly-keyed;
    # in that case a year with <4 entries is a partial fiscal year (most
    # often the in-progress current year or a 2019 backfill cutoff) and
    # must be dropped. Treating a single quarter as a full-year value
    # produced absurdly negative 5Y CAGRs (e.g. CRCT -34% vs -7% on 3Y).
    has_quarterly = any(
        len([v for ak, v in entries if not ak]) == 4
        for entries in by_year.values()
    )
    annual = {}
    for yr, entries in by_year.items():
        annual_keyed = [v for ak, v in entries if ak]
        if annual_keyed:
            annual[yr] = annual_keyed[-1]
            continue
        vals = [v for _, v in entries]
        if len(vals) == 4:
            annual[yr] = sum(vals)
        elif len(vals) == 1 and not has_quarterly:
            annual[yr] = vals[0]
    return annual


def _stock_to_annual(history):
    # Point-in-time concepts (e.g. shares outstanding): keep the latest
    # observation in each calendar year.
    if not history:
        return {}
    latest = {}
    for period_end, val in history.items():
        if val is None:
            continue
        try:
            yr = int(str(period_end)[:4])
        except (TypeError, ValueError):
            continue
        if yr not in latest or str(period_end) > latest[yr][0]:
            latest[yr] = (str(period_end), val)
    return {yr: pv[1] for yr, pv in latest.items()}


def _shares_cagr_5y(sh_hist, wavg_hists, is_stale):
    """``(annual share-count change, stale)`` over five years.

    Period-end counts first. They are a balance-sheet instant many filers tag
    for only a few years or stop tagging (EEFT after 2020), so the weighted
    averages under the EPS denominators, basic before diluted, take over when
    they are missing, stale or have no count five years back. Failing that, a
    period-end gap of up to SHARES_MAX_SPAN_YEARS is annualized over the years it really
    covers: read as five, AZO's 2016-2026 showed -10.8% a year for -5.6%.
    """
    series = [{y: v for y, v in (h or {}).items() if v and v > 0}
              for h in (sh_hist, *wavg_hists)]
    fresh = [h for h in series if h and not is_stale(max(h))]
    for h in fresh:
        y1 = max(h)
        if y1 - 5 in h:
            return (h[y1] / h[y1 - 5]) ** (1 / 5) - 1, False
    period_end = series[0]
    if period_end and not is_stale(max(period_end)):
        y1 = max(period_end)
        older = [y for y in period_end if 5 < y1 - y <= SHARES_MAX_SPAN_YEARS]
        if older:
            y0 = max(older)
            return (period_end[y1] / period_end[y0]) ** (1 / (y1 - y0)) - 1, False
    stale = any(h and is_stale(max(h)) and len(h) >= 6 for h in series)
    return None, stale


def derive_edgar_metrics(edgar_history):
    """Derive multi-year CAGRs, margin-trend and decline signals from EDGAR history.

    Returns a fixed-key dict (every key present; None when insufficient
    data): the growth/margin fields (rev_cagr_5y/10y, fcf_cagr_5y/10y,
    gross_margin_avg_5y, gross_margin_trend, dividend_cagr_5y,
    shares_cagr_5y, rev_growth_vol, op_margin_avg_10y+years, fcf_edgar,
    int_cov_edgar) plus the value-trap decline detectors (rev_down_years,
    net_debt_slope_3y, div_fcf_ratio_3y, fcf_neg_years_5y).

    A scored field whose newest usable year is STALE_LAG_YEARS or more behind
    the filer's latest fiscal year is None and named in
    ``stale_edgar_fields``: the filer stopped tagging the line, so the number
    describes an old company (INTU's gross-margin trend ended in 2017).

    Shared between the live analyze_stock pipeline and rescore_and_render
    so a snapshot whose edgar_history was populated after the fact (e.g.
    via backfill_edgar_hist) can refresh its derived growth signals
    without re-running the full 3–6 hr analysis.
    """
    out = dict(rev_cagr_5y=None, rev_cagr_10y=None,
               fcf_cagr_5y=None, fcf_cagr_10y=None,
               gross_margin_avg_5y=None, gross_margin_trend=None,
               dividend_cagr_5y=None, shares_cagr_5y=None,
               fcf_edgar=None, rev_growth_vol=None,
               op_margin_avg_10y=None, op_margin_hist_years=0,
               int_cov_edgar=None,
               # Value-trap decline detectors (consumed by
               # scoring.compute_trap_signals; None = insufficient history,
               # which the trap overlay treats as skip, never as bad):
               rev_down_years=None, net_debt_slope_3y=None,
               div_fcf_ratio_3y=None, fcf_neg_years_5y=None,
               stale_edgar_fields=[])
    if not edgar_history:
        return out

    rev_hist = _flow_to_annual(edgar_history.get('revenue_history', {}))
    ocf_hist = _flow_to_annual(edgar_history.get('operating_cf_history', {}))
    cap_hist = _flow_to_annual(edgar_history.get('capex_history', {}))
    gp_hist  = _flow_to_annual(edgar_history.get('gross_profit_history', {}))
    div_hist = _flow_to_annual(edgar_history.get('dividends_paid_history', {}))
    sh_hist  = _stock_to_annual(edgar_history.get('shares_history', {}))
    op_hist  = _flow_to_annual(edgar_history.get('operating_income_history', {}))
    ie_hist  = _flow_to_annual(edgar_history.get('interest_expense_history', {}))

    latest_fy = latest_reported_year(edgar_history)

    def _stale(year):
        return latest_fy is not None and latest_fy - year >= STALE_LAG_YEARS

    def _drop_stale(year, *fields):
        """Blank *fields* resting on *year* when it is stale."""
        if not _stale(year):
            return
        for f in fields:
            if out[f] is not None:
                out[f] = None
                out['stale_edgar_fields'].append(f)

    if rev_hist:
        sy = sorted(rev_hist.keys())
        # Revenue-growth volatility: the population std of YoY revenue growth
        # rates. A "business predictability" signal (lower = steadier top line)
        # that is growth-neutral by construction — it measures the variability
        # of growth, not its level, so a fast, steady compounder scores well
        # while a lumpy/cyclical one does not. Used by the Quality: Rev
        # Volatility gate that replaced the leverage-distortable ROE gate.
        _rv = [rev_hist[y] for y in sy if rev_hist.get(y) and rev_hist[y] > 0]
        if len(_rv) >= 4:
            _gr = [(_rv[i] - _rv[i - 1]) / _rv[i - 1] for i in range(1, len(_rv))]
            if len(_gr) >= 3:
                _gm = sum(_gr) / len(_gr)
                out['rev_growth_vol'] = (sum((x - _gm) ** 2 for x in _gr) / len(_gr)) ** 0.5
        newest_rev = rev_hist[sy[-1]] if sy else None
        if newest_rev and newest_rev > 0:
            # Year-keyed, not position-keyed: a hole in the filing history
            # must not stretch a "5-year" CAGR over 7 or 8 years.
            yr5 = rev_hist.get(sy[-1] - 5)
            if yr5 and yr5 > 0:
                out['rev_cagr_5y'] = (newest_rev / yr5) ** (1 / 5) - 1
            yr10 = rev_hist.get(sy[-1] - 10)
            if yr10 and yr10 > 0:
                out['rev_cagr_10y'] = (newest_rev / yr10) ** (1 / 10) - 1
        _drop_stale(sy[-1], 'rev_growth_vol', 'rev_cagr_5y', 'rev_cagr_10y')
        # Consecutive YoY revenue declines ending at the latest fiscal year —
        # the "still shrinking NOW" complement to the CAGRs (a −2% 5y CAGR
        # can hide a business that already re-based and is growing again;
        # three straight down-years cannot). Adjacent fiscal years only, so
        # a gap in the filing history breaks the streak rather than bridging
        # two non-consecutive declines.
        if len(sy) >= 3:
            streak = 0
            for i in range(len(sy) - 1, 0, -1):
                prev_rev = rev_hist.get(sy[i - 1])
                cur_rev = rev_hist.get(sy[i])
                if (sy[i] - sy[i - 1] == 1 and prev_rev and prev_rev > 0
                        and cur_rev is not None and cur_rev < prev_rev):
                    streak += 1
                else:
                    break
            out['rev_down_years'] = streak

    if ocf_hist:
        common_years = sorted(set(ocf_hist) & set(cap_hist)) if cap_hist else sorted(ocf_hist)
        fcf_hist = {yr: ocf_hist[yr] - abs(cap_hist.get(yr, 0)) for yr in common_years}
        fcf_vals = [fcf_hist[yr] for yr in sorted(fcf_hist) if fcf_hist[yr] is not None]
        # Point-in-time FCF (latest fiscal year with BOTH operating cash flow
        # and capex) — used as a fallback for the `fcf` field when yfinance
        # has no cash-flow statement, which is common across the expanded
        # EDGAR universe. edgar_history is already USD-normalized to the same
        # basis as the row's revenue/mcap, so the downstream fcf_margin and
        # pfcf ratios stay FX-consistent. Requiring capex (via common_years)
        # avoids overstating FCF as bare OCF.
        # Only when capex is tagged for the latest OCF year: otherwise the
        # last common year is an older one and the figure is stale.
        if cap_hist and common_years and common_years[-1] == max(ocf_hist):
            out['fcf_edgar'] = fcf_hist[common_years[-1]]
        if fcf_vals:
            # Year-keyed CAGRs (see the revenue block above).
            latest_y = common_years[-1]
            latest_v = fcf_hist[latest_y]
            v5 = fcf_hist.get(latest_y - 5)
            if v5 is not None and v5 > 0 and latest_v is not None and latest_v > 0:
                out['fcf_cagr_5y'] = (latest_v / v5) ** (1 / 5) - 1
            v10 = fcf_hist.get(latest_y - 10)
            if v10 is not None and v10 > 0 and latest_v is not None and latest_v > 0:
                out['fcf_cagr_10y'] = (latest_v / v10) ** (1 / 10) - 1
            _drop_stale(latest_y, 'fcf_cagr_5y', 'fcf_cagr_10y')
        # Negative-FCF years among the last ≤5 — chronic cash burn reads
        # differently from one bad year, and the CAGR fields are None for any
        # series that starts or ends negative, which is exactly the cohort a
        # trap detector cares about.
        if len(fcf_vals) >= 3:
            out['fcf_neg_years_5y'] = sum(1 for v in fcf_vals[-5:] if v < 0)
        # Dividends paid vs FCF over the trailing 3 common years — the
        # "unsustainable yield" trap bait. dividends_paid is a cash OUTFLOW
        # (typically negative in filings), hence the abs(). A payer whose 3y
        # FCF sum is non-positive gets the 9.99 cap (JSON-safe stand-in for
        # infinity); a genuine non-payer is 0.0 — zero payout-bait risk — so
        # the axis stays PRESENT for non-payers rather than skipping.
        if div_hist:
            common_dy = sorted(set(div_hist) & set(fcf_hist))[-3:]
            if len(common_dy) >= 2:
                div_sum = sum(abs(div_hist[y] or 0) for y in common_dy)
                fcf_sum = sum(fcf_hist[y] for y in common_dy)
                if div_sum <= 0:
                    out['div_fcf_ratio_3y'] = 0.0
                elif fcf_sum <= 0:
                    out['div_fcf_ratio_3y'] = 9.99
                else:
                    out['div_fcf_ratio_3y'] = min(div_sum / fcf_sum, 9.99)

    if gp_hist and rev_hist:
        all_gy = sorted(set(gp_hist) & set(rev_hist))
        # Five recent years, one hole allowed, not the last five on file:
        # PRSU's "trend" ran 2014-2018 and then 2025, across a change of cost
        # line, and scored 100.
        common_gy = [y for y in all_gy if y >= all_gy[-1] - 5][-5:] if all_gy else []
        margins = [gp_hist[yr] / rev_hist[yr] for yr in common_gy
                   if rev_hist.get(yr) and rev_hist[yr] > 0]
        if len(margins) >= 3:
            out['gross_margin_avg_5y'] = sum(margins) / len(margins)
            n = len(margins)
            xs = list(range(n))
            x_mean = sum(xs) / n
            y_mean = sum(margins) / n
            denom = sum((x - x_mean) ** 2 for x in xs)
            if denom:
                out['gross_margin_trend'] = sum(
                    (xs[i] - x_mean) * (margins[i] - y_mean) for i in range(n)
                ) / denom
            _drop_stale(common_gy[-1], 'gross_margin_avg_5y', 'gross_margin_trend')
        elif len(all_gy) >= 3:
            # Enough years on file, too few of them recent: old, not missing.
            out['stale_edgar_fields'].append('gross_margin_trend')

    # A cost line that leaves costs out gives no margin to score
    # (SECXBRLClient._partial_cost_years). When it is the latest year's, the
    # years before it rest on the same line, so the trend goes too. Either way
    # that is not evidence of a bad margin: the gate is left out like a stale one.
    partial = {int(y) for y in edgar_history.get('gross_profit_partial_years') or ()}
    if latest_fy in partial:
        out['gross_margin_avg_5y'] = out['gross_margin_trend'] = None
    if (partial and out['gross_margin_trend'] is None
            and 'gross_margin_trend' not in out['stale_edgar_fields']):
        out['stale_edgar_fields'].append('gross_margin_trend')

    if op_hist and rev_hist:
        # Normalized (through-cycle) operating margin: mean of op-income /
        # revenue over the last ≤10 common years. Feeds the Quality: Margin
        # vs Hist over-earning guard and the normalized-EBIT EPV input. The
        # margin is unitless, so EDGAR's USD normalization is irrelevant here.
        common_oy = sorted(set(op_hist) & set(rev_hist))[-10:]
        op_margins = [op_hist[yr] / rev_hist[yr] for yr in common_oy
                      if rev_hist.get(yr) and rev_hist[yr] > 0
                      and op_hist.get(yr) is not None]
        if len(op_margins) >= 2:
            out['op_margin_avg_10y'] = sum(op_margins) / len(op_margins)
            out['op_margin_hist_years'] = len(op_margins)

    if op_hist and ie_hist:
        # EBIT / interest expense straight from the filing — the fallback for
        # the ~37% of non-financial rows where yfinance surfaces no income
        # statement (AAPL and MSFT among them), leaving Quality: Int Coverage
        # N/A. Missing-data N/A still counts against the applicable-gate
        # denominator, so those rows were being scored as a failed leverage
        # test on absent data rather than bad fundamentals.
        # Same latest-fiscal-year basis and the same truthiness guards as
        # calculate_interest_coverage, so the two sources agree where both
        # resolve (HON: 6.05 either way). Negative EBIT propagates a negative
        # ratio — a real "cannot cover interest" read the gate should fail,
        # not suppress. Consumed via the fallback in prepare_scoring_fields.
        common_iy = sorted(set(op_hist) & set(ie_hist))
        if common_iy:
            _oi, _ie = op_hist.get(common_iy[-1]), ie_hist.get(common_iy[-1])
            if _oi and _ie and _ie > 0:
                out['int_cov_edgar'] = _oi / _ie
            _drop_stale(common_iy[-1], 'int_cov_edgar')

    wavg_hists = [_flow_to_annual(edgar_history.get(k, {}))
                  for k in ('wavg_basic_history', 'wavg_diluted_history')]

    if div_hist:
        # Per share, not total dollars: buybacks shrink the total a growing
        # dividend costs, and share issues inflate it (the total had the wrong
        # sign for 119 of 1,042 payers checked on 2026-12-11). Weighted
        # counts are split-restated with the rest of the history
        # (data/splits.py). Year-keyed, with one share series at both ends.
        y1 = max(div_hist)
        d0, d1 = abs(div_hist.get(y1 - 5) or 0), abs(div_hist[y1] or 0)
        if d0 > 0 and d1 > 0 and not _stale(y1):
            for w_hist in (*wavg_hists, sh_hist):
                s0, s1 = w_hist.get(y1 - 5) or 0, w_hist.get(y1) or 0
                if s0 > 0 and s1 > 0:
                    out['dividend_cagr_5y'] = ((d1 / s1) / (d0 / s0)) ** (1 / 5) - 1
                    break

    out['shares_cagr_5y'], _shares_stale = _shares_cagr_5y(sh_hist, wavg_hists, _stale)
    if _shares_stale:
        out['stale_edgar_fields'].append('shares_cagr_5y')

    # Net-debt trajectory over the last 4 common years, expressed as the
    # per-year build as a fraction of latest revenue — a slope, not a CAGR,
    # because net debt legitimately crosses zero and a ratio of signed values
    # is meaningless. +0.05 means the company adds net debt worth 5% of
    # revenue every year. Point-in-time concepts, so _stock_to_annual.
    # Consumed by the trap overlay only when leverage is already elevated
    # (rising debt is trap fuel, not a startup drawing a revolver once).
    td_hist = _stock_to_annual(edgar_history.get('total_debt_history', {}))
    ch_hist = _stock_to_annual(edgar_history.get('cash_history', {}))
    if td_hist and ch_hist and rev_hist:
        common_ny = sorted(set(td_hist) & set(ch_hist))[-4:]
        rev_sy = sorted(rev_hist.keys())
        rev_last = rev_hist.get(rev_sy[-1]) if rev_sy else None
        if len(common_ny) >= 4 and rev_last and rev_last > 0:
            nd_first = td_hist[common_ny[0]] - ch_hist[common_ny[0]]
            nd_last = td_hist[common_ny[-1]] - ch_hist[common_ny[-1]]
            span = common_ny[-1] - common_ny[0]
            if span > 0:
                out['net_debt_slope_3y'] = (nd_last - nd_first) / (span * rev_last)

    return out


def _select_epv_ebit(point_ebit, yf_revenue, op_margin_avg_10y,
                     op_margin_hist_years):
    """Choose the EBIT that EPV capitalizes: normalized when history allows.

    At cyclical margin peaks every FV model eats the same inflated point-in-
    time earnings, so FV Dispersion stays tight exactly when it shouldn't.
    With >=5y of EDGAR margin history, capitalize the ~10y-average operating
    margin applied to CURRENT revenue instead. The margin is unitless; it must
    multiply the yfinance income-statement revenue (quote currency), never
    EDGAR's USD-normalized revenue, so the result stays unit-consistent with
    the point-EBIT path.

    Returns (ebit_used, source) with source 'normalized' | 'point' | None.
    """
    can_normalize = (op_margin_avg_10y is not None
                     and (op_margin_hist_years or 0) >= 5
                     and yf_revenue is not None and yf_revenue > 0)
    if can_normalize:
        # Prefer the through-cycle figure even when point EBIT is missing —
        # dropping EPV entirely would starve the consensus fallback of exactly
        # the sparse-data names it exists to value.
        return op_margin_avg_10y * yf_revenue, 'normalized'
    if point_ebit is None:
        return None, None
    return point_ebit, 'point'


def _mc_discount_sigmas(beta_diag, erp, floor, wacc=None, cost_of_equity=None):
    """Monte Carlo sigmas for (WACC, cost of equity): how uncertain the
    discount rate's ESTIMATE is, not how volatile the stock is.

    Re = rf + beta * ERP, so its estimation error combines beta's posterior
    standard error (the shrinkage weight times the regression SE; the prior
    SD when no SE exists, e.g. Yahoo's beta) times ERP with the ERP's own
    uncertainty times beta. WACC carries Re's error scaled by WACC / Re, an
    upper bound on E/V (the after-tax cost of debt sits below Re). Both are
    floored at `floor` (MC_WACC_SIGMA plus the macro adjustment) and capped
    at MC_DISCOUNT_SIGMA_MAX. Without a CAPM beta (GGM / build-up cost of
    equity) both are the floor.
    """
    beta = (beta_diag or {}).get('shrunk_beta')
    if not isinstance(beta, (int, float)) or not np.isfinite(beta) or beta <= 0:
        return floor, floor
    se, w = beta_diag.get('se_beta'), beta_diag.get('shrink_weight')
    if isinstance(se, (int, float)) and np.isfinite(se) and se >= 0:
        w = w if isinstance(w, (int, float)) and 0 <= w <= 1 else 1.0
        beta_sd = np.sqrt(w) * se
    else:
        beta_sd = BETA_PRIOR_SD
    re_sigma = float(np.hypot(beta_sd * erp, beta * MC_ERP_SIGMA))
    scale = 1.0
    if wacc and cost_of_equity and cost_of_equity > 0:
        scale = min(1.0, max(0.0, wacc / cost_of_equity))
    clamp = lambda s: min(max(s, floor), max(MC_DISCOUNT_SIGMA_MAX, floor))  # noqa: E731
    return clamp(re_sigma * scale), clamp(re_sigma)


def _rescale_fv_band(row, ratio):
    """Scale every FV-denominated uncertainty field by `ratio` after a blend.

    When a blend rewrites dcf_fv, the sensitivity range AND the Monte Carlo
    percentiles must move with it — otherwise the reported bear/bull band and
    P10/P90 bracket a fair value that no longer exists (a blended FV could sit
    outside its own band). mc_cv is a ratio and is left untouched.
    """
    if ratio is None or ratio == 1.0:
        return
    sens = row.get('dcf_sens_range')
    if sens and len(sens) == 2 and all(isinstance(x, (int, float)) for x in sens):
        row['dcf_sens_range'] = (sens[0] * ratio, sens[1] * ratio)
    for key in ('mc_p10_fv', 'mc_p90_fv'):
        v = row.get(key)
        if isinstance(v, (int, float)):
            row[key] = v * ratio
    q = row.get('mc_quantiles')
    if isinstance(q, (list, tuple)) and all(isinstance(x, (int, float)) for x in q):
        row['mc_quantiles'] = [x * ratio for x in q]


def _set_mc_price_position(row):
    """Where the price sits in the simulated fair values, after any blend.

    mc_price_pctile: the price's percentile among the simulated fair values
    (0.01 / 0.99 = at or beyond the outermost stored quantile), so
    mc_prob_above_price = 1 - pctile is the share of scenarios worth more than
    the price. implied_growth_z: how many growth sigmas the growth the price
    implies (reverse DCF) sits from the estimate.
    """
    pct = quantile_rank(row.get('mc_quantiles'), row.get('price'))
    row['mc_price_pctile'] = pct
    row['mc_prob_above_price'] = (1.0 - pct) if pct is not None else None
    gap, sigma = row.get('implied_vs_estimated'), row.get('mc_growth_sigma')
    row['implied_growth_z'] = (gap / sigma if isinstance(gap, (int, float))
                               and isinstance(sigma, (int, float)) and sigma > 0 else None)


def _load_founder_overrides():
    """Load and cache the curated founder-led overrides from
    data/founder_overrides.json. Returns a dict {ticker: bool}; underscored
    keys (e.g. _doc) are filtered out. Missing or malformed file → empty dict.
    """
    global _FOUNDER_OVERRIDES_CACHE
    if _FOUNDER_OVERRIDES_CACHE is not None:
        return _FOUNDER_OVERRIDES_CACHE
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                        'data', 'founder_overrides.json')
    try:
        with open(path, encoding='utf-8') as _f:
            raw = json.load(_f)
        out = {k: bool(v) for k, v in raw.items()
               if not k.startswith('_') and isinstance(v, bool)}
    except Exception as e:
        logger.warning(f"founder_overrides.json unreadable ({e}) — founder overrides disabled this run")
        out = {}
    _FOUNDER_OVERRIDES_CACHE = out
    return out


def _load_wikidata_founders():
    """Load and cache Wikidata-derived founder names from
    data/wikidata_founders.json. Returns {ticker: [founder_name, ...]}.
    Missing file → empty dict. Build/refresh via build_wikidata_founders.py.
    """
    global _WIKIDATA_FOUNDERS_CACHE
    if _WIKIDATA_FOUNDERS_CACHE is not None:
        return _WIKIDATA_FOUNDERS_CACHE
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                        'data', 'wikidata_founders.json')
    try:
        with open(path, encoding='utf-8') as _f:
            raw = json.load(_f)
        out = {k: list(v) for k, v in raw.items() if not k.startswith('_')}
    except Exception as e:
        logger.warning(f"wikidata_founders.json unreadable ({e}) — founder detection degraded this run")
        out = {}
    _WIKIDATA_FOUNDERS_CACHE = out
    return out


def _normalize_name(name):
    """Lowercase, strip honorifics, split into a set of word tokens."""
    if not name:
        return set()
    parts = name.lower().split()
    parts = [p.strip('.,') for p in parts if p.lower() not in _HONORIFICS]
    return set(p for p in parts if p)


def _wikidata_founder_match(ticker, officers):
    """Return the officer dict for a Wikidata-listed founder of *ticker* who
    currently holds an EXECUTIVE role, else None.

    Match logic: all words in the founder's normalized name must appear in some
    officer's normalized name, AND that officer's title must be executive (see
    _is_executive_title). Catches "Mark Zuckerberg" vs "Mr. Mark Elliot
    Zuckerberg"; falls through on nickname divergence like "Larry Ellison" vs
    "Lawrence J. Ellison" (manual override handles those). The executive gate
    stops board-only founders (e.g. a Chairman Emeritus listed as an officer)
    from tripping the flag.
    """
    founders = _load_wikidata_founders().get(ticker, [])
    if not founders or not officers:
        return None
    for fn in founders:
        fwords = _normalize_name(fn)
        if not fwords:
            continue
        for o in officers:
            ow = _normalize_name(o.get('name', ''))
            if ow and fwords.issubset(ow) and _is_executive_title(o.get('title')):
                return o
    return None


def _sec_reporting_officers(insider_data):
    """Officer roster derived from SEC Form 4 filings (see SECInsiderClient).

    Returns a list of {name, title} for reporting persons flagged isOfficer.
    Supplements yfinance's comp-table companyOfficers list, which omits roles
    like Executive Chairman — the source gap behind founder-led false negatives.
    """
    if not insider_data:
        return []
    return insider_data.get('reporting_officers') or []


def _load_local_prices(ticker, prices_dir):
    """Load Close price series from local Parquet file. Returns pd.Series or None."""
    if not prices_dir:
        return None
    path = os.path.join(prices_dir, f"{ticker}.parquet")
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_parquet(path)[['Close']].sort_index()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return after_last_invalid(df['Close'])
    except Exception as e:
        logger.warning(f"local prices: unreadable Parquet for {ticker} ({e})")
        return None


def _fresh_local_prices(ticker, prices_dir, as_of,
                        max_age_days=PHASE1_LOCAL_PRICE_MAX_AGE_DAYS,
                        min_obs=60):
    """A 5y Close series from the local Parquet, or None.

    Phase 1's beta regression is the second yfinance round trip of the run,
    and the nightly pipeline has already downloaded those same closes into
    output/prices right before the analysis (run.sh step 03). Returning them
    here avoids a throttled fetch; None means the caller goes to the network
    exactly as before.

    Only a file fresh enough to stand in for a live fetch qualifies, and the
    series is sliced to the same ~5y window yfinance's period="5y" returns —
    the parquets hold full history, and a longer window would move the
    headline beta (which is stock_ret[-260:]) for names whose 5y window is
    slightly short.
    """
    if not prices_dir or as_of is None:
        return None
    series = _load_local_prices(ticker, prices_dir)
    if series is None or len(series) <= min_obs:
        return None
    try:
        last = series.index[-1].date()
    except Exception:
        return None
    # Staleness is measured against the RUN date, not today: a long run
    # crosses midnight and would otherwise start rejecting its own parquets.
    age = (as_of - last).days
    if age < 0 or age > max_age_days:
        return None
    cutoff = pd.Timestamp(last) - pd.DateOffset(years=5)
    window = series[series.index >= cutoff]
    return window if len(window) > min_obs else None


def stopped_trading_carry_forwards(tickers, prices_dir, as_of,
                                   max_lag_bars=CARRY_FORWARD_MAX_PRICE_LAG_BARS,
                                   spy_max_age_days=PHASE1_LOCAL_PRICE_MAX_AGE_DAYS):
    """Carry-forward tickers whose local price history shows they stopped
    trading: ``{ticker: (last_bar_iso, lag_bars)}``.

    Yahoo keeps answering ``.info`` for a delisted symbol with its last quote,
    and carry-forward bypasses the mcap/spread filters, so nothing else in
    Phase 1 notices an acquired company — it was re-rated on a frozen price
    for weeks (JHG at $51.95 from 2026-07-02 to 08-04). The run's parquets
    are the evidence: run.sh step 03 re-fetches every prior-snapshot ticker
    right before the analysis, so a file still more than *max_lag_bars* SPY
    trading days behind SPY's own last bar means Yahoo has no bars for it.

    Lag is counted in SPY bars, not calendar days, and against SPY's last bar
    rather than the run date, so a night whose download failed wholesale
    (every file one day behind, SPY included) drops nothing. Everything is as
    of *as_of*: a ``--run-date`` re-run ignores later bars. Returns {} — the
    rule is off — when SPY's parquet is missing or older than
    *spy_max_age_days*, or the price store cannot answer; a ticker with no
    parquet is never dropped, since absence says nothing about trading.
    """
    return stopped_trading(prices_dir, tickers, as_of,
                           max_lag_bars=max_lag_bars,
                           spy_max_age_days=spy_max_age_days)


def _drop_stopped_carry_forwards(carry_set, prices_dir, as_of, prov=None,
                                 max_share=CARRY_FORWARD_STOPPED_MAX_SHARE,
                                 guard_floor=CARRY_FORWARD_STOPPED_GUARD_FLOOR):
    """The carry-forward tickers to drop from this run as no longer trading.

    Wraps :func:`stopped_trading_carry_forwards` with the run's side effects:
    one WARNING per dropped ticker (last bar, lag) and a provenance event, so
    a drop is visible in the log and the snapshot. When more than
    ``max(guard_floor, max_share * carry-forwards)`` read as stopped, that is
    a failed price refresh, not a wave of delistings — nothing is dropped.
    Never raises: a failure keeps every carry-forward, as before the rule.
    """
    try:
        stopped = stopped_trading_carry_forwards(carry_set, prices_dir, as_of)
    except Exception as e:
        logger.warning("carry-forward stopped-trading check failed (%s); "
                       "keeping every carry-forward ticker", e)
        return set()
    if not stopped:
        return set()
    if mass_stop(len(stopped), len(carry_set), max_share, guard_floor):
        logger.warning("carry-forward: %d of %d ticker(s) read as stopped trading "
                       "— treating it as a failed price refresh and dropping none",
                       len(stopped), len(carry_set))
        return set()
    for tk, (last_bar, lag) in sorted(stopped.items()):
        logger.warning("%s: dropped from carry-forward — last price bar %s is "
                       "%d SPY trading days old (stopped trading)",
                       tk, last_bar, lag)
        if prov is not None:
            prov.record_event('carry_forward_stopped', tk, 'prices',
                              {'last_bar': last_bar, 'lag_bars': lag})
    print(f"Carry-forward: dropped {len(stopped)} ticker(s) whose price data "
          f"stopped: {', '.join(sorted(stopped))}")
    return set(stopped)


def _reentry_carry_forwards(prior_path, prior_rows, prices_dir, as_of, prov=None):
    """Companies the results have shown before, missing from the prior
    snapshot, whose prices are current: they rejoin the carry-forward set.

    Before this, one failed night (no WACC, a fetch outage) lost a company
    for good unless it cleared the new-entrant filters again. A company that
    stopped trading stays out, and is not shown anywhere.
    Never raises: a failure re-enters nobody, as before the rule.
    """
    try:
        reg = kept_companies.load(
            kept_companies.registry_path(os.path.dirname(prior_path)))
        back = kept_companies.reentry_tickers(
            reg, prior_rows, as_of.isoformat(),
            lambda tk: _fresh_local_prices(tk, prices_dir, as_of) is not None)
    except Exception as e:
        logger.warning("kept companies: re-entry check failed (%s); none re-entered", e)
        return set()
    if back:
        print(f"Kept companies: {len(back)} still trading but missing from the last "
              f"results, analysed again: {', '.join(back)}")
        if prov is not None:
            for tk in back:
                prov.record_event('kept_company_reentry', tk, 'prices')
    return set(back)


def _load_local_ohlcv(ticker, prices_dir):
    """Load Close + Volume from local Parquet. Returns DataFrame or None.

    Most files carry full OHLCV (written by download_prices.py), but ~2% hold
    only a Close column — YFinanceClient._maybe_persist_prices write-throughs
    persist just the close. A columns=[...] projection RAISES on those, so read
    the file and then check what arrived.
    """
    if not prices_dir:
        return None
    path = os.path.join(prices_dir, f"{ticker}.parquet")
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_parquet(path).sort_index()
        if 'Close' not in df.columns or 'Volume' not in df.columns:
            return None
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return after_last_invalid(df[['Close', 'Volume']])
    except Exception as e:
        logger.warning(f"local OHLCV: unreadable Parquet for {ticker} ({e})")
        return None


def compute_multiple_vs_history(close, edgar_history, operating_income,
                                max_years=10, min_years=5,
                                max_price_staleness_days=30):
    """Current price/EBIT multiple vs the firm's OWN ~10y median.

    The time-series cheapness axis the cross-sectional and model-based
    valuation gates don't cover: is this cheap relative to ITSELF? Replaced
    the EPV Floor gate, which correlated 0.68 with MoS (a third price-vs-
    intrinsic ratio on the same price denominator).

    Ratio-of-ratios construction: multiple(y) = adjusted close at year-end y
    ÷ operating income y (EDGAR, USD), scored as current multiple ÷ own
    median − 1. Because the SAME adjusted price series supplies every
    numerator, its constant per-share basis (split factor, ADR ratio)
    cancels between current and median — no share-count history needed.
    (The earlier price×shares construction mixed split-adjusted prices with
    as-reported share counts, inflating historical multiples of any splitter
    — GOOGL read as 3.1× its own median.) Only positive-EBIT years count.

    Residual biases, both modest: the auto-adjusted series folds dividends
    into old prices (deflating them), so dividend payers read slightly
    expensive vs history — conservative; and net issuance/buybacks shift
    the per-share claim on EBIT over time. Current EBIT comes from the
    run's USD-normalized yfinance statement, history from EDGAR USD.

    Returns (mult_vs_hist, years_used):
        mult_vs_hist = current_multiple / median(historical multiples) − 1
        (negative = trading below own history = cheap), or (None, n).
    """
    if (close is None or len(close) == 0 or not edgar_history
            or operating_income is None or operating_income <= 0):
        return None, 0
    oi_hist = edgar_history.get('operating_income_history') or {}
    if not oi_hist:
        return None, 0

    current_year = date.today().year
    years = sorted(int(y) for y in oi_hist.keys()
                   if int(str(y)) < current_year)[-max_years:]
    idx = close.index
    mults = []
    for y in years:
        oiy = oi_hist.get(y, oi_hist.get(str(y)))
        if not oiy or oiy <= 0:
            continue
        target = pd.Timestamp(f'{y}-12-31')
        # Year-end close within 30 days
        pos = idx.get_indexer([target], method='nearest')[0]
        if pos < 0 or abs((idx[pos] - target).days) > 30:
            continue
        py = float(close.iloc[pos])
        if py > 0:
            mults.append(py / oiy)

    if len(mults) < min_years:
        return None, len(mults)
    med = _median(mults)
    if not med or med <= 0:
        return None, len(mults)
    # "Current" price from the same adjusted series (basis consistency);
    # a stale tail (delisted / failed refresh) must not masquerade as today.
    last_bar = idx[-1]
    if (pd.Timestamp(date.today()) - last_bar).days > max_price_staleness_days:
        return None, len(mults)
    p_now = float(close.iloc[-1])
    if p_now <= 0:
        return None, len(mults)
    return (p_now / operating_income) / med - 1.0, len(mults)


def _rolling_betas_from_prices(stock_close, market_close):
    """Weekly rolling 1y/3y/5y betas from two close series (see
    models.capm.rolling_betas). Same method as the headline beta in
    select_cost_of_equity, so a parquet-sourced fallback is comparable.
    Returns {} on degenerate inputs."""
    try:
        s_ret, m_ret, _ = weekly_returns(_to_tznaive(stock_close),
                                         _to_tznaive(market_close))
        return rolling_betas(s_ret, m_ret,
                             prior_mean=BETA_PRIOR_MEAN, prior_sd=BETA_PRIOR_SD)
    except ValueError:
        return {}


def _realized_vol(close_series, window_days=252):
    """Annualized realized volatility over the trailing *window_days* trading days."""
    ret = close_series.pct_change().dropna()
    tail = ret.tail(window_days)
    if len(tail) < 60:
        return None
    return float(tail.std() * np.sqrt(252))


def _momentum_window(close_series, months_back, months_skip=0, as_of=None):
    """Price return from *months_back* ago up to *months_skip* months ago.

    months_skip=1 drops the most recent month — the standard guard against
    short-horizon mean reversion contaminating a momentum signal.
    """
    as_of = as_of or pd.Timestamp.today().normalize()
    start_cut = as_of - pd.DateOffset(months=months_back)
    end_cut   = as_of - pd.DateOffset(months=months_skip) if months_skip else as_of
    s = close_series.loc[close_series.index <= as_of]
    if s.empty:
        return None
    after_start = s.loc[s.index >= start_cut]
    before_end  = s.loc[s.index <= end_cut]
    if after_start.empty or before_end.empty:
        return None
    p_start = float(after_start.iloc[0])
    p_end   = float(before_end.iloc[-1])
    if p_start <= 0:
        return None
    return (p_end - p_start) / p_start


def _momentum_12_1(close_series, as_of=None):
    """12-minus-1 month price momentum (skips most recent month to avoid reversal)."""
    return _momentum_window(close_series, months_back=12, months_skip=1, as_of=as_of)


def _avg_dollar_volume(ohlcv, days=63):
    """Median daily dollar volume (Close x Volume) over the trailing *days* bars.

    Median rather than mean: one earnings-day or index-rebalance spike otherwise
    inflates apparent tradeability by an order of magnitude, which is exactly
    the wrong error to make for a liquidity floor.
    """
    tail = ohlcv.tail(days).dropna(subset=['Close', 'Volume'])
    if len(tail) < 20:
        return None
    dv = (tail['Close'] * tail['Volume']).replace(0, np.nan).dropna()
    if dv.empty:
        return None
    return float(dv.median())


# Amihud is mean(|return| / dollar volume) — a per-dollar figure around 1e-13
# for a mega-cap. Expressed in BASIS POINTS OF PRICE MOVE PER $1M TRADED it
# lands in a readable 0.01-1000 range: ~0.01 for AAPL, ~800 for a microcap.
_AMIHUD_BPS_PER_1M = 1e10


def _amihud_illiquidity(ohlcv, days=252):
    """Amihud price impact, in basis points of price move per $1M traded.

    Higher = each dollar traded moves the price more. Near zero for mega-caps
    by construction; the metric earns its keep at the illiquid end.
    """
    tail = ohlcv.tail(days + 1).dropna(subset=['Close', 'Volume'])
    if len(tail) < 60:
        return None
    ret = tail['Close'].pct_change().abs()
    dv  = (tail['Close'] * tail['Volume']).replace(0, np.nan)
    impact = (ret / dv).replace([np.inf, -np.inf], np.nan).dropna()
    if impact.empty:
        return None
    return float(impact.mean() * _AMIHUD_BPS_PER_1M)


def _volume_trend(ohlcv, short_days=21, long_days=252):
    """Recent volume against the stock's own baseline: mean(21d) / mean(252d).

    Above 1.0 means trading interest is running hotter than normal for this
    name — read alongside momentum, not on its own.
    """
    tail = ohlcv.tail(long_days).dropna(subset=['Volume'])
    if len(tail) < 60:
        return None
    long_avg = float(tail['Volume'].mean())
    if long_avg <= 0:
        return None
    short_avg = float(tail['Volume'].tail(short_days).mean())
    return short_avg / long_avg


# Trailing-window price metrics measured "to today" are only honest if the
# series actually reaches today. ~14 calendar days ~ 10 trading days.
_PRICE_STALENESS_LIMIT_DAYS = 14


def _prices_are_stale(index, as_of=None):
    """True when the last bar is too old for trailing price metrics to be honest."""
    if index is None or len(index) == 0:
        return True
    as_of = as_of or pd.Timestamp.today().normalize()
    return (as_of - index.max()).days > _PRICE_STALENESS_LIMIT_DAYS


PRICE_METRIC_FIELDS = (
    'momentum_12_1', 'momentum_6_1', 'momentum_3m', 'vol_adj_momentum',
    'avg_dollar_volume_3m', 'amihud_illiquidity', 'volume_trend',
    'price_data_stale',
)


# Per-field rounding for the JSON snapshot. Dollar volume is a large absolute
# number (whole dollars is plenty); Amihud impact is tiny and needs the digits.
_PRICE_METRIC_ROUNDING = {
    'momentum_12_1': 4, 'momentum_6_1': 4, 'momentum_3m': 4,
    'vol_adj_momentum': 3, 'avg_dollar_volume_3m': 0,
    'amihud_illiquidity': 3, 'volume_trend': 3,
}


def _round_price_metrics(metrics):
    """Round price metrics for JSON output, leaving None and bools untouched."""
    out = {}
    for k, v in metrics.items():
        digits = _PRICE_METRIC_ROUNDING.get(k)
        if v is None or digits is None:
            out[k] = v
        else:
            out[k] = round(v, digits) if digits else round(v)
    return out


def price_metrics_from_series(ohlcv, close, as_of=None):
    """Momentum + volume/liquidity metrics from already-loaded price data.

    Returns a dict of field -> value (None where unavailable). Pure — no I/O —
    so the live run can reuse the Parquet read it already does.

    Every trailing-to-today metric is suppressed when the series is stale: a
    3-month-old file yields a "12-month momentum" that is really 9 months of
    momentum and 3 months of nothing, which is worse than no number at all.
    Drawdowns, realized vol and beta are deliberately NOT computed here — they
    are fixed historical windows or feed the DCF, and stay on their own path.
    """
    out = {k: None for k in PRICE_METRIC_FIELDS}

    if close is None or len(close) < 60:
        return out

    stale = _prices_are_stale(close.index, as_of=as_of)
    out['price_data_stale'] = bool(stale)
    if stale:
        return out

    out['momentum_12_1'] = _momentum_12_1(close, as_of=as_of)
    out['momentum_6_1']  = _momentum_window(close, months_back=6, months_skip=1, as_of=as_of)
    out['momentum_3m']   = _momentum_window(close, months_back=3, as_of=as_of)

    rv = _realized_vol(close)
    if rv is not None and rv > 1e-6 and out['momentum_12_1'] is not None:
        out['vol_adj_momentum'] = out['momentum_12_1'] / rv

    # Volume metrics need the Volume column, absent from the ~2% Close-only files.
    if ohlcv is not None:
        out['avg_dollar_volume_3m'] = _avg_dollar_volume(ohlcv)
        out['amihud_illiquidity']   = _amihud_illiquidity(ohlcv)
        out['volume_trend']         = _volume_trend(ohlcv)

    return out


def compute_price_metrics(ticker, prices_dir, as_of=None):
    """Load one ticker's local Parquet and derive its price metrics.

    Thin loader around price_metrics_from_series, used by the rescore path so
    it and the live run can never drift apart.
    """
    ohlcv = _load_local_ohlcv(ticker, prices_dir)
    close = ohlcv['Close'] if ohlcv is not None else _load_local_prices(ticker, prices_dir)
    return price_metrics_from_series(ohlcv, close, as_of=as_of)


def _max_drawdown_period(close_series, start, end):
    """Max drawdown (as negative fraction) within [start, end]. Returns None if no data."""
    s = close_series.loc[(close_series.index >= pd.Timestamp(start)) &
                         (close_series.index <= pd.Timestamp(end))]
    if len(s) < 5:
        return None
    roll_max = s.cummax()
    dd = (s - roll_max) / roll_max
    return float(dd.min())


# ---------------------------------------------------------------------------
# Ticker universe helpers
# ---------------------------------------------------------------------------

def _read_wiki_tables(url):
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req) as resp:
        html = resp.read().decode("utf-8")
    return pd.read_html(io.StringIO(html))

def get_sp500_tickers():
    tables = _read_wiki_tables("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
    return tables[0]['Symbol'].tolist()

def get_nyse_tickers():
    try:
        return pd.read_csv("nyse_tickers.csv")['Symbol'].tolist()
    except FileNotFoundError:
        print("nyse_tickers.csv not found, skipping NYSE tickers.")
        return []

def get_dow_tickers():
    tables = _read_wiki_tables("https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average")
    for table in tables:
        if 'Symbol' in table.columns:
            return table['Symbol'].tolist()
    return []


# ---------------------------------------------------------------------------
# CAPM / cost-of-equity helpers (Worksheet Steps 4A-4B)
# ---------------------------------------------------------------------------


def _to_tznaive(series):
    """Strip tz so a tz-aware (yfinance) and tz-naive (Tiingo) price series can
    be joined — a mixed pair otherwise raises or yields zero index overlap."""
    idx = getattr(series, 'index', None)
    if idx is not None and getattr(idx, 'tz', None) is not None:
        series = series.copy()
        series.index = idx.tz_localize(None)
    return series


def select_cost_of_equity(financials, risk_free_rate, yf_client=None, ticker=None,
                          erp=None, tiingo_client=None,
                          local_prices=None, local_market_prices=None):
    """Select cost of equity using a four-level hierarchy.

    Tries each method in order, returning the first that passes validation:
      1. CAPM with a locally computed 5-year weekly beta, shrunk toward
         BETA_PRIOR_MEAN by its estimation precision (preferred; label 'capm')
      2. CAPM with yfinance-reported beta, Blume-adjusted since it carries
         no standard error (label 'capm (yahoo beta)')
      3. GGM-implied Re (for dividend payers; label 'ggm')
      4. Build-Up (last resort; label 'buildup')

    Args:
        financials: Dict of financial data from YFinanceClient.
        risk_free_rate: Current risk-free rate (10-yr Treasury yield).
        yf_client: Optional YFinanceClient for computing beta from prices.
        ticker: Optional ticker symbol for price history lookup.
        erp: Equity risk premium override (defaults to module-level ERP).
        local_prices / local_market_prices: pre-loaded Close series to use
            instead of fetching (see _fresh_local_prices). Both must be given
            together or neither is used — mixing a local series with a fetched
            one would regress two differently-sourced samples against each
            other. Absent, the network path runs exactly as before.

    Returns:
        Tuple of (cost_of_equity, method_label, beta_diagnostics_or_None).
    """
    if erp is None:
        erp = ERP
    info = (financials.get('info') or {}) if financials else {}
    beta_diag = None

    # 1. CAPM with computed beta and R² quality gate
    if yf_client and ticker:
        try:
            _local = (local_prices is not None
                      and local_market_prices is not None)
            if _local:
                stock_prices, market_prices = local_prices, local_market_prices
            else:
                stock_prices = yf_client.fetch_history(ticker, period="5y")
                market_prices = yf_client.fetch_history('SPY', period="5y")
            # Fall back to Tiingo if yfinance returns insufficient price data
            if tiingo_client and tiingo_client.available:
                if stock_prices is None or len(stock_prices) <= 60:
                    stock_prices = tiingo_client.fetch_history(ticker, period="5y")
                if market_prices is None or len(market_prices) <= 60:
                    market_prices = tiingo_client.fetch_history('SPY', period="5y")
            # The network path carries the same bad adjusted closes as the files.
            stock_prices = after_last_invalid(stock_prices)
            if (stock_prices is not None and market_prices is not None
                    and len(stock_prices) > 60):
                # WEEKLY returns (5y ≈ 260 obs). Daily single-stock betas are
                # attenuated by non-synchronous trading; weekly is the
                # frequency the rolling-beta diagnostic shares, so the 5y
                # window there equals this headline beta by construction.
                stock_ret, market_ret, _ = weekly_returns(
                    _to_tznaive(stock_prices), _to_tznaive(market_prices))
                if len(stock_ret) > 60:
                    n5 = ROLLING_BETA_WINDOWS['5y']
                    beta_result = calculate_beta(
                        stock_ret[-n5:], market_ret[-n5:],
                        prior_mean=BETA_PRIOR_MEAN, prior_sd=BETA_PRIOR_SD)
                    r2_class, _r2_method = r2_diagnostic(beta_result['r_squared'])
                    beta_diag = {
                        **beta_result,
                        'r2_classification': r2_class,
                        'beta_source': 'weekly_5y',
                        'rolling_betas': rolling_betas(
                            stock_ret, market_ret,
                            prior_mean=BETA_PRIOR_MEAN, prior_sd=BETA_PRIOR_SD) or None,
                    }
                    for _msg in beta_result['warnings']:
                        warnings.warn(f"{ticker}: beta: {_msg}", RuntimeWarning,
                                      stacklevel=2)

                    # The precision-weighted beta already carries the
                    # "how much to trust this regression" decision (a noisy
                    # beta is pulled toward the prior), so no R² tiering.
                    beta_used = beta_result['shrunk_beta']
                    if BETA_MIN < beta_used < BETA_MAX:
                        re = risk_free_rate + beta_used * erp
                        if RE_MIN < re < RE_MAX:
                            return re, 'capm', beta_diag
        except Exception as e:
            logger.warning(f"cost of equity: local-beta path failed for {ticker} "
                           f"(yfinance/tiingo prices: {e}); falling back to yfinance beta")

    # 2. CAPM with yfinance-reported beta. Yahoo's is a raw 5-year monthly
    #    beta with no standard error, so apply the Blume adjustment rather
    #    than leave it unshrunk next to the precision-weighted local betas.
    beta = info.get('beta')
    if beta is not None and BETA_MIN < beta < BETA_MAX:
        beta_used = (2 / 3) * beta + (1 / 3) * BETA_PRIOR_MEAN
        re = risk_free_rate + beta_used * erp
        if RE_MIN < re < RE_MAX:
            yahoo_diag = {
                'raw_beta': float(beta),
                'adjusted_beta': beta_used,
                'shrunk_beta': beta_used,
                'shrink_weight': 2 / 3,
                'r_squared': None, 'se_beta': None, 'n_observations': None,
                'r2_classification': None,
                'beta_source': 'yahoo',
                'warnings': ['Yahoo-reported beta (no local price history); '
                             'Blume-adjusted, precision unknown'],
            }
            if beta_diag:  # keep any rolling diagnostics the local path built
                yahoo_diag['rolling_betas'] = beta_diag.get('rolling_betas')
            return re, 'capm (yahoo beta)', yahoo_diag

    # 3. GGM-implied: Re = D1/P + g. yfinance's dividendRate is the forward
    #    (indicated) annual rate, so the yield is already D1/P.
    div_rate = info.get('dividendRate')
    price = info.get('currentPrice') or info.get('regularMarketPrice')
    div_yield = (div_rate / price) if (div_rate and price and price > 0) else None
    if div_yield and div_yield > 0:
        re = ggm_implied_re(div_yield, TERMINAL_GROWTH_RATE)
        if re is not None and RE_MIN < re < RE_MAX:
            return re, 'ggm', beta_diag

    # 4. Build-Up fallback (no size/industry premiums — too imprecise)
    re = buildup_re(risk_free_rate, erp, size_premium=0, industry_premium=0)
    return re, 'buildup', beta_diag


def _bound_re_for_models(cost_of_equity, sector):
    """Floor/cap the cost of equity used by the equity-flow models.

    Floor = the sector WACC floor (an equity flow can't be discounted below
    the blended-capital floor the DCF is held to). Cap = sector WACC cap +
    RE_CAP_SPREAD, since Re exceeds WACC by construction.
    """
    if cost_of_equity is None:
        return None
    cfg = _get_sector_config(sector)
    return max(cfg['wacc_floor'],
               min(cfg['wacc_cap'] + RE_CAP_SPREAD, cost_of_equity))


# ---------------------------------------------------------------------------
# Growth estimation helpers
# ---------------------------------------------------------------------------

def _get_analyst_lt_growth(yf_data):
    """Extract analyst forward growth estimate from yfinance growth_estimates.

    Priority: LTG (long-term ~5yr) → +1y (next year) → 0y (current year).
    LTG is often NaN in yfinance, so +1y is the practical primary signal.
    Returns decimal (e.g. 0.12 for 12%) or None.
    """
    return _get_analyst_lt_growth_detail(yf_data)[0]


def _get_analyst_lt_growth_detail(yf_data):
    """(value, horizon) for _get_analyst_lt_growth: horizon is the
    growth_estimates row the value came from ('LTG', '+1y' or '0y'), so a
    one-year figure standing in for the long-term weight is visible on the
    row (dcf_inputs.analyst_lt_horizon). (None, None) when absent."""
    ge = yf_data.get('growth_estimates')
    if ge is not None and hasattr(ge, 'empty') and not ge.empty:
        try:
            # yfinance column name varies across versions: 'stockTrend', 'Stock', etc.
            col = next((c for c in ('stockTrend', 'Stock') if c in ge.columns), None)
            if col is None:
                return None, None
            # Try LTG first, then +1y, then 0y
            for period in ['LTG', '+1y', '0y']:
                if period in ge.index:
                    val = ge.loc[period, col]
                    if pd.notna(val) and isinstance(val, (int, float)):
                        return float(val), period
        except Exception as e:
            logger.debug(f"growth estimates table unusable ({e}); trying next source")
    return None, None


def _latest_revenue(yf_data):
    """Newest positive 'Total Revenue' on the income statement, else None."""
    inc = yf_data.get('income_statement')
    if inc is None or (hasattr(inc, 'empty') and inc.empty) or 'Total Revenue' not in inc.index:
        return None
    revs = inc.loc['Total Revenue'].dropna().sort_index()
    revs = [float(v) for v in revs.values if v and v > 0]
    return revs[-1] if revs else None


def _get_earnings_growth(yf_data):
    """Extract analyst 1-year forward earnings growth from info dict.

    Returns decimal (e.g. 0.18 for 18%) or None.
    """
    info = yf_data.get('info') or {}
    eg = info.get('earningsGrowth')
    if eg is not None and isinstance(eg, (int, float)):
        return float(eg)
    return None


def _compute_surprise_adjustment(yf_data):
    """Compute growth adjustment from earnings surprise history.

    If the company consistently beats estimates by > SURPRISE_THRESHOLD,
    analyst estimates are systematically low → uplift growth.
    If consistently misses by > threshold → penalise growth.

    Returns adjustment in decimal (e.g. +0.015 or -0.015 or 0.0).
    Also returns the average surprise % for display.
    """
    eh = yf_data.get('earnings_history')
    if eh is None or not hasattr(eh, 'empty') or eh.empty:
        return 0.0, None

    try:
        if 'surprisePercent' not in eh.columns:
            return 0.0, None
        surprises = eh['surprisePercent'].dropna()
        if len(surprises) < 2:
            return 0.0, None
        avg_surprise = float(surprises.mean())
        if avg_surprise > SURPRISE_THRESHOLD:
            return SURPRISE_UPLIFT, avg_surprise
        elif avg_surprise < -SURPRISE_THRESHOLD:
            return -SURPRISE_UPLIFT, avg_surprise
        else:
            return 0.0, avg_surprise
    except Exception as e:
        logger.debug(f"earnings surprise history unusable ({e}); no surprise uplift applied")
        return 0.0, None


def _compute_margin_trend(yf_data):
    """Compute operating margin trend from income statement.

    Calculates operating margin (Operating Income / Total Revenue) for each
    year in the income statement and returns the average annual change.

    If margins are expanding, FCF should grow faster than revenue.
    Returns annual margin change in decimal (e.g. +0.02 = expanding 2pp/yr)
    or None if insufficient data.
    """
    inc = yf_data.get('income_statement')
    if inc is None or (hasattr(inc, 'empty') and inc.empty):
        inc = yf_data.get('income_stmt')
    if inc is None or (hasattr(inc, 'empty') and inc.empty):
        return None

    op_inc_keys = ['Operating Income', 'Total Operating Income As Reported']
    rev_keys = ['Total Revenue']

    margins = []
    # yfinance columns are fiscal years (most recent first)
    for col in inc.columns:
        year_data = inc[col]
        op_inc = None
        for k in op_inc_keys:
            if k in year_data.index and pd.notna(year_data[k]):
                op_inc = float(year_data[k])
                break
        rev = None
        for k in rev_keys:
            if k in year_data.index and pd.notna(year_data[k]):
                rev = float(year_data[k])
                break
        if op_inc is not None and rev and rev > 0:
            margins.append(op_inc / rev)

    if len(margins) < 2:
        return None

    # margins[0] is most recent, margins[-1] is oldest
    # Annual change = (newest - oldest) / number_of_gaps
    n_gaps = len(margins) - 1
    annual_change = (margins[0] - margins[-1]) / n_gaps
    return annual_change


def _compute_gross_margin(yf_data):
    """Compute median gross margin from income statement.

    Gross Margin = Gross Profit / Total Revenue for each fiscal year.
    Returns the median across available years (more robust to one-off swings
    than the mean). A high, stable gross margin (>40%) signals pricing power
    and is a classic moat indicator.

    Returns median gross margin in decimal (e.g. 0.45 = 45%) or None.
    """
    inc = yf_data.get('income_statement')
    if inc is None or (hasattr(inc, 'empty') and inc.empty):
        inc = yf_data.get('income_stmt')
    if inc is None or (hasattr(inc, 'empty') and inc.empty):
        return None

    gp_keys = ['Gross Profit']
    rev_keys = ['Total Revenue']

    margins = []
    for col in inc.columns:
        year_data = inc[col]
        gp = None
        for k in gp_keys:
            if k in year_data.index and pd.notna(year_data[k]):
                gp = float(year_data[k])
                break
        rev = None
        for k in rev_keys:
            if k in year_data.index and pd.notna(year_data[k]):
                rev = float(year_data[k])
                break
        if gp is not None and rev and rev > 0:
            margins.append(gp / rev)

    if not margins:
        return None

    margins_sorted = sorted(margins)
    n = len(margins_sorted)
    if n % 2 == 1:
        return margins_sorted[n // 2]
    return (margins_sorted[n // 2 - 1] + margins_sorted[n // 2]) / 2.0


def _extract_latest_financials(yf_data):
    """Extract most recent year revenue, operating income, net income.

    Returns dict with absolute dollar values (or None for missing fields).
    Used for profit pool analysis: sector-level revenue/profit concentration.
    """
    inc = yf_data.get('income_statement')
    if inc is None or (hasattr(inc, 'empty') and inc.empty):
        inc = yf_data.get('income_stmt')
    if inc is None or (hasattr(inc, 'empty') and inc.empty):
        return {}
    latest = inc.iloc[:, 0]  # most recent fiscal year

    rev = None
    for k in ['Total Revenue']:
        if k in latest.index and pd.notna(latest[k]):
            rev = float(latest[k])
            break

    op_inc = None
    for k in ['Operating Income', 'Total Operating Income As Reported']:
        if k in latest.index and pd.notna(latest[k]):
            op_inc = float(latest[k])
            break

    net_inc = None
    for k in ['Net Income', 'Net Income Common Stockholders']:
        if k in latest.index and pd.notna(latest[k]):
            net_inc = float(latest[k])
            break

    return {
        'revenue': rev,
        'operating_income': op_inc,
        'net_income': net_inc,
    }


# Per-share / total-dollar fields in yfinance ``info`` that need to be
# multiplied by the FX spot rate when the quote currency isn't USD. Ratios
# (trailingPE, priceToBook, enterpriseToEbitda, dividendYield, payoutRatio)
# are dimensionless and intentionally excluded.
_FX_INFO_DOLLAR_FIELDS = (
    'marketCap', 'enterpriseValue',
    'currentPrice', 'regularMarketPrice', 'previousClose',
    'fiftyTwoWeekHigh', 'fiftyTwoWeekLow',
    'dividendRate', 'bookValue',
    'targetMeanPrice', 'targetHighPrice', 'targetLowPrice',
    'lastDividendValue',
    # trailingEps IS a per-share currency amount (read by models/market.py);
    # lastDividendDate is a Unix epoch timestamp and must NOT be scaled —
    # the loop floats anything float()-able, so listing it here multiplied
    # a date by the FX rate.
    'trailingEps',
)


# Total-dollar fields in yfinance ``info`` that are denominated in the
# STATEMENT currency (financialCurrency), not the quote currency: a
# USD-quoted ADR of a Japanese bank reports totalCash in yen. They are
# scaled by the statement-currency rate whenever that currency is not USD —
# including when the statements themselves came from SEC XBRL in USD, which
# is exactly the case that left them unconverted: _debt_levels fell back to
# them for missing balance-sheet lines and handed EPV a yen net debt against
# a USD enterprise value (MFG EPV 9,862/share at a $10.67 price, SHG
# 606,801; 40 rows on 2026-10-08, 22 more with EPV suppressed by an
# inflated local-currency debt instead).
_FX_INFO_STATEMENT_FIELDS = (
    'totalDebt', 'totalCash', 'totalRevenue', 'ebitda', 'freeCashflow',
    'operatingCashflow', 'grossProfits', 'netIncomeToCommon',
    INFO_ANNUAL_DEBT,
)


def _convert_financials_to_usd(yf_data, statements_are_usd=False, as_of=None):
    """Convert ``yf_data`` financials + dollar-denominated info fields to USD.

    ``statements_are_usd``: set when the statements came from SEC XBRL, which
    is extracted in USD units. In that case the balance-sheet / income /
    cash-flow frames are already USD even if yfinance's ``financialCurrency``
    reports a local currency (a US-listed foreign private issuer), so they must
    NOT be converted again — only the quote-currency info fields are.

    Foreign-domiciled tickers report financials in local currency but the
    valuation pipeline discounts at a USD-anchored WACC (US Treasury yield
    + global ERP). Without normalization, per-share DCF / EPV / RIM / NAV
    FVs are in the local currency while the displayed price may be in USD
    (ADRs) or the same local currency (.SW, .L exchanges) — producing the
    "wild divergence" the user observed.

    Rates come from the FX store (data/fx_convert.py) as of *as_of* (the
    run date; today when None). yfinance statements convert column by
    column: income and cash flow at the average rate over the year ending on
    the column's date, the balance sheet at that date's close. ``info``
    totals and quote fields convert at the as-of rate.

    Returns ``(yf_data, fx_meta)``. ``fx_meta`` carries:
        currency_quote      — info['currency'] (price currency)
        currency_financial  — info['financialCurrency'] (statement currency)
        fx_rate_financial   — the as-of rate for the statement currency when
                              the statements were converted (None otherwise);
                              each column used its own period's rate
        fx_rate_quote       — rate applied to info dollar fields (None when no conversion)
        fx_converted        — True iff any conversion was applied
        fx_fetch_failed     — True iff at least one rate lookup returned None for a non-USD currency
        fx_rate_info_statement — rate applied to ``_FX_INFO_STATEMENT_FIELDS``
                              (None when the statement currency is USD; when
                              the rate is unavailable those fields are blanked
                              rather than left in local currency, so this does
                              not set fx_fetch_failed — nothing is mixed)
    """
    info = yf_data.get('info') or {}
    ccy_fin = yf_data.get('currency_financial') or info.get('financialCurrency') or info.get('currency')
    ccy_quote = yf_data.get('currency_quote') or info.get('currency')
    fx_meta = {
        'currency_quote': ccy_quote,
        'currency_financial': ccy_fin,
        'fx_rate_financial': None,
        'fx_rate_quote': None,
        'fx_converted': False,
        'fx_fetch_failed': False,
        'fx_rate_info_statement': None,
    }
    needs_info_stmt = bool(ccy_fin and ccy_fin != 'USD')
    needs_fin = needs_info_stmt and not statements_are_usd
    needs_quote = ccy_quote and ccy_quote != 'USD'
    if not needs_info_stmt and not needs_quote:
        return yf_data, fx_meta
    # Shallow-copy the outer dict so we don't mutate the cached payload.
    out = dict(yf_data)
    rate_fin = get_spot_fx_rate(ccy_fin, as_of) if needs_info_stmt else None
    if needs_fin:
        if rate_fin is None:
            fx_meta['fx_fetch_failed'] = True
        else:
            fx_meta['fx_rate_financial'] = rate_fin
            fx_meta['fx_converted'] = True
        # Converted even without an as-of rate: each column carries its own,
        # and a column with none is blanked rather than left in local units.
        for key, kind in (('balance_sheet', STOCK), ('income_statement', FLOW),
                          ('income_stmt', FLOW), ('cash_flow', FLOW)):
            df = out.get(key)
            if df is not None:
                out[key], blanked = convert_statement_df(df, ccy_fin, kind)
                if blanked:
                    fx_meta['fx_fetch_failed'] = True
    if needs_quote:
        # Often the quote and financial currencies are the same (e.g.,
        # NESN.SW: CHF/CHF). get_spot_fx_rate hits the same cache entry.
        if needs_fin and ccy_quote == ccy_fin:
            rate_quote = fx_meta['fx_rate_financial']
        else:
            rate_quote = get_spot_fx_rate(ccy_quote, as_of)
        if rate_quote is None:
            fx_meta['fx_fetch_failed'] = True
        else:
            fx_meta['fx_rate_quote'] = rate_quote
            fx_meta['fx_converted'] = True
            new_info = dict(out.get('info') or info)
            for f in _FX_INFO_DOLLAR_FIELDS:
                v = new_info.get(f)
                if v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                new_info[f] = fv * rate_quote
            out['info'] = new_info
    if needs_info_stmt:
        new_info = dict(out.get('info') or info)
        for f in _FX_INFO_STATEMENT_FIELDS:
            v = new_info.get(f)
            if v is None:
                continue
            try:
                new_info[f] = float(v) * rate_fin if rate_fin is not None else None
            except (TypeError, ValueError):
                new_info[f] = None
        out['info'] = new_info
        fx_meta['fx_rate_info_statement'] = rate_fin
    return out, fx_meta




def _info_with_annual_debt(info, yf_balance_sheet, sec_balance_sheet, fy_ends=None):
    """yfinance's info plus its newest annual debt less leases
    (INFO_ANNUAL_DEBT), kept when SEC statements replace its frames so
    get_total_debt can fill a debt line the filer tags under a concept we do
    not map. Still in the statement currency: _convert_financials_to_usd
    scales it with the other info totals. Left out when yfinance's newest
    year is more than one away from the SEC frame's. INFO_DEBT_HISTORY holds
    its earlier years, matched to the SEC ones by *fy_ends*, for ROIC."""
    info = dict(info or {})
    debt, period_end = annual_debt_ex_leases(yf_balance_sheet)
    if debt is None or sec_balance_sheet is None or sec_balance_sheet.empty:
        return info
    try:
        gap = abs(pd.Timestamp(period_end).year
                  - pd.Timestamp(sec_balance_sheet.columns[0]).year)
    except (TypeError, ValueError):
        return info
    if gap <= 1:
        info[INFO_ANNUAL_DEBT] = float(debt)
        info[INFO_DEBT_HISTORY] = annual_debt_history(yf_balance_sheet, fy_ends)
    return info


def _drop_wrong_zero_debt(xbrl_data, info):
    """``(balance_sheet, info)`` with a false "no debt" removed.

    build_yfinance_shape writes 0 for a filer with no debt tag we map. That
    is right for most (about 326 of 435 non-financials on 2026-12-11) and
    wrong for GM ($130B), AES, PCAR, DHI and 105 more, whose borrowings sit
    under NotesPayable, a company's own label or a segment-only fact. Single
    tags are no substitute (SeniorNotes is the whole debt 1 time in 5), so
    when yfinance's annual debt less leases is above zero the assumed zeros
    are blanked, every year of them, and get_total_debt reads yfinance's.
    A 0 the filer tags itself is kept."""
    bs = xbrl_data['balance_sheet']
    if (not xbrl_data.get('debt_assumed_zero') or not (info.get(INFO_ANNUAL_DEBT) or 0) > 0
            or bs is None or 'Total Debt' not in bs.index):
        return bs, info
    bs = bs.copy()
    bs.loc['Total Debt'] = float('nan')
    return bs, {**info, INFO_ZERO_DEBT_WRONG: True,
                INFO_LENDER: bool(xbrl_data.get('lender'))}


# When yfinance's debt replaces the tagged figure (_drop_partial_debt).
PARTIAL_DEBT_RATIO = 1.25
PARTIAL_DEBT_MIN = 20e6
PARTIAL_DEBT_RATES = (0.01, 0.15)       # interest over debt that makes sense
# Their gap is floor-plan loans on the cars in stock, left out on purpose.
FLOOR_PLAN_INDUSTRIES = ('Auto & Truck Dealerships',)


def _drop_partial_debt(xbrl_data, bs, info):
    """``(balance_sheet, info)`` without debt that is one line of several.

    VNO's tagged LongTermDebt is its notes, $2.3B, with $5B of mortgages under
    another label; NNN, HST and CAR likewise (58 non-financials besides car
    dealers on 2026-12-11). yfinance's debt less leases takes over when it is
    for the same year, over PARTIAL_DEBT_RATIO times ours, and the interest
    the filer reports is 1-15% of it. Without that interest ours is kept: the
    larger figure is not right by being larger.

    Earlier years go year by year. Those yfinance does not cover go too when
    the oldest it does was short, since they rest on the same label."""
    newest, shares = info.get(INFO_ANNUAL_DEBT), info.get(INFO_DEBT_HISTORY) or {}
    if (not newest or bs is None or bs.empty or 'Total Debt' not in bs.index
            or (xbrl_data.get('reporting_currency') or 'USD') != 'USD'
            or (info.get('financialCurrency') or 'USD') != 'USD'
            or borrows_to_lend(info, xbrl_data.get('lender'))
            or info.get('industry') in FLOOR_PLAN_INDUSTRIES):
        return bs, info
    years = {c: pd.Timestamp(c).year for c in bs.columns}
    ours = {c: _get(bs[c], ['Total Debt']) for c in bs.columns}

    def short(c):
        y = shares.get(years[c])
        return (y is not None and ours[c] is not None
                and y * newest > PARTIAL_DEBT_RATIO * ours[c]
                and y * newest - ours[c] > PARTIAL_DEBT_MIN)
    col, inc = bs.columns[0], xbrl_data['income_statement']
    paid = _get(inc.iloc[:, 0], ['Interest Expense']) if inc is not None and not inc.empty else None
    if (not short(col) or shares.get(years[col]) != 1.0 or not paid
            or not PARTIAL_DEBT_RATES[0] <= abs(paid) / newest <= PARTIAL_DEBT_RATES[1]):
        return bs, info
    covered = [c for c in bs.columns if years[c] in shares and ours[c] is not None]
    gone = [c for c in covered if short(c)]
    if short(min(covered)):
        gone += [c for c in bs.columns if c < min(covered)]
    bs = bs.copy()
    bs.loc['Total Debt', gone] = float('nan')
    return bs, {**info, INFO_PARTIAL_TAGGED: float(ours[col]), INFO_PARTIAL_DEBT: {
        years[c]: shares[years[c]] * newest if years[c] in shares else None for c in gone}}


def _debt_replacement(yf_data, data_source):
    """``{reason, from, to, source}`` when an SEC filer's newest debt came from
    yfinance, else None. The reasons: ``blank`` (the debt sits under a label we
    do not map), ``assumed_zero`` (no debt label at all, which we read as 0)
    and ``partial`` (the label was one line of several)."""
    if not str(data_source or '').startswith('sec_xbrl'):
        return None         # every figure is yfinance's
    debt, source = get_total_debt(yf_data)
    if source not in ('yf_annual', 'yf_info'):
        return None
    info = yf_data.get('info') or {}
    if info.get(INFO_PARTIAL_DEBT):
        reason, old = 'partial', info.get(INFO_PARTIAL_TAGGED)
    elif info.get(INFO_ZERO_DEBT_WRONG):
        reason, old = 'assumed_zero', 0.0
    else:
        reason, old = 'blank', None
    return {'reason': reason, 'from': old, 'to': float(debt), 'source': source}


def _known_debt_history(yf_data):
    """The debt series for a filer whose assumed zeros were blanked: the one
    year we know. Not empty, so a company with trivial debt (COCO, MQ) still
    counts as debt-free for interest coverage (scoring._is_debt_free)."""
    debt, _source = get_total_debt(yf_data)
    bs = yf_data.get('balance_sheet')
    if debt is None or bs is None or bs.empty:
        return {}
    return {pd.Timestamp(bs.columns[0]).year: float(debt)}


def _value_at_spot(yf_data, fx_meta, data_source, as_of):
    """Rebase a foreign filer's translated statements to the run date's rate
    (data/fx_convert.py: every column by today's rate over the newest fiscal
    year's, average for flows and close for the balance sheet), so a fair
    value counts tomorrow's cash flows at today's rate while growth keeps the
    translated history's. The factors go on *fx_meta* as ``fx_rebase_flow``
    / ``fx_rebase_stock`` (Phase 2 applies the flow one to ``fcf_edgar``).

    The currency is the one the frames were translated from: the SEC shape's
    reporting currency (a dual-tagged filer reads USD and is not rebased),
    or yfinance's financialCurrency when this function's caller converted
    them. A stale newest year or a move past REBASE_MAX_MOVE keeps
    translated rates and says why in ``fx_rebase_skipped``.
    ``FX_VALUE_AT_SPOT=0`` keeps translated rates throughout."""
    if os.environ.get('FX_VALUE_AT_SPOT', '1') == '0':
        return yf_data, fx_meta
    if data_source in ('sec_xbrl', 'sec_xbrl+yfinance'):
        ccy = (yf_data or {}).get('reporting_currency')
    else:
        ccy = fx_meta.get('currency_financial') if fx_meta.get('fx_rate_financial') else None
    if not ccy or ccy == 'USD':
        return yf_data, fx_meta
    factors = spot_rebase_factors(ccy, newest_period_end(yf_data), as_of)
    if factors is None:
        return yf_data, fx_meta
    if 'flow' not in factors:   # stale year or an inflation-sized move
        return yf_data, dict(fx_meta, fx_rebase_skipped=factors['skipped'])
    fx_meta = dict(fx_meta, fx_rebase_flow=factors['flow'],
                   fx_rebase_stock=factors['stock'],
                   fx_rebase_period_end=factors['period_end'])
    return rebase_statements(yf_data, factors), fx_meta


def _fcf_series_from_cashflow(cf):
    """Return a period-sorted pandas Series of Free Cash Flow values from a
    yfinance cash-flow DataFrame, deriving FCF = OCF + Capex when the
    pre-computed 'Free Cash Flow' row is missing.

    Background: yfinance's API stopped consistently surfacing the synthetic
    'Free Cash Flow' row for many large-cap tickers after its 2023 rewrite.
    It still returns 'Operating Cash Flow' and 'Capital Expenditure'
    separately, leaving callers to derive FCF themselves. Without this
    fallback the DCF stage silently skipped ~80% of the universe (every
    mega-cap included — AAPL, MSFT, NVDA, GOOGL, ...).

    Capex in yfinance is signed negative, so FCF = OCF + Capex.

    Args:
        cf: pandas DataFrame from yfinance — rows are line items, columns
            are reporting periods.

    Returns:
        pd.Series indexed by period (sorted ascending), or None if neither
        path can produce values.
    """
    if cf is None or cf.empty:
        return None
    # Preferred: yfinance's pre-computed synthetic row when present — unless
    # it stops short of the newest column and OCF + Capex can reach it.
    row_fcf = None
    if 'Free Cash Flow' in cf.index:
        row_fcf = cf.loc['Free Cash Flow'].dropna().sort_index()
        if len(row_fcf) > 0 and _fcf_series_is_current(cf, row_fcf):
            return row_fcf
    derived = _derive_fcf_series(cf)
    if derived is None:
        return row_fcf if row_fcf is not None and len(row_fcf) > 0 else None
    if row_fcf is not None and len(row_fcf) > 0 and row_fcf.index[-1] >= derived.index[-1]:
        return row_fcf
    return derived


def _fcf_series_is_current(cf, fcf_series):
    """True when the FCF series' last point is the newest statement column.

    OCF + Capex only exists for periods with BOTH rows. When a filer stops
    tagging capex under any mapped concept (ABNB 2023+, JCI 2022+) the
    intersection ends years before the newest column, and the 'most recent
    annual' FCF is silently a stale year — priced against today's market
    cap in fcf_yield / P/FCF and extrapolated by the DCF.
    """
    if fcf_series is None or len(fcf_series) == 0:
        return False
    try:
        newest = max(cf.columns)
    except (TypeError, ValueError):
        return True  # unsortable columns: nothing to compare against
    return fcf_series.index[-1] == newest


def _derive_fcf_series(cf):
    """FCF = OCF + Capex from the statement rows (Capex negative), or None."""
    ocf_row = None
    for key in OPERATING_CF_KEYS:
        if key in cf.index:
            candidate = cf.loc[key].dropna().sort_index()
            if len(candidate) > 0:
                ocf_row = candidate
                break
    if ocf_row is None:
        return None
    capex_row = None
    for key in CAPEX_KEYS:
        if key in cf.index:
            candidate = cf.loc[key].dropna().sort_index()
            if len(candidate) > 0:
                capex_row = candidate
                break
    if capex_row is None:
        return None
    common = ocf_row.index.intersection(capex_row.index)
    if len(common) == 0:
        return None
    fcf = (ocf_row.loc[common] + capex_row.loc[common]).sort_index().dropna()
    if len(fcf) == 0:
        return None
    return fcf


def _compute_shareholder_yield(yf_data, mcap):
    """Compute total shareholder yield = (dividends + buybacks) / market cap.

    Uses the most recent fiscal year from cash flow statement, with a
    ticker.info fallback for dividends when the cash-flow Dividend Paid row
    is missing (Yahoo leaves it blank for ~78% of tickers even when the
    company genuinely pays a dividend).

    Returns dict with 'shareholder_yield' and 'buyback_rate' (both decimal)
    plus 'total_return' (dividends + net buybacks, in statement currency —
    the RIM's retention input), or None.
    """
    if not mcap or mcap <= 0:
        return None
    cf = yf_data.get('cash_flow')
    info = yf_data.get('info') or {}
    cf_present = cf is not None and not (hasattr(cf, 'empty') and cf.empty)

    div_paid = 0
    buyback = 0
    issuance = 0
    if cf_present:
        latest = cf.iloc[:, 0]
        for k in ['Common Stock Dividend Paid', 'Cash Dividends Paid']:
            if k in latest.index and pd.notna(latest[k]):
                div_paid = abs(float(latest[k]))
                break
        for k in ['Repurchase Of Capital Stock', 'Common Stock Payments']:
            if k in latest.index and pd.notna(latest[k]):
                buyback = abs(float(latest[k]))
                break
        # Subtract any new issuance to get net buyback. Allow negative values:
        # a net-diluting company has buyback_rate < 0 and shareholder_yield is
        # reduced (or negated) accordingly. Flooring at zero would mask dilution.
        for k in ['Issuance Of Capital Stock', 'Common Stock Issuance']:
            if k in latest.index and pd.notna(latest[k]):
                issuance = abs(float(latest[k]))
                break

    # Dividend fallback: dividendRate (annual $/share) × sharesOutstanding gives
    # total annual dividend cash, equivalent to the cash-flow Dividend Paid row.
    # Apply whenever the cash-flow signal is missing or zero — dividendRate
    # comes from info, a different yfinance endpoint that's far more reliable.
    if div_paid == 0:
        div_rate = info.get('dividendRate')
        shares_out = info.get('sharesOutstanding')
        if div_rate and shares_out and div_rate > 0 and shares_out > 0:
            div_paid = float(div_rate) * float(shares_out)

    # Distinguish "no data" from "no shareholder returns". If cash-flow is
    # entirely absent AND dividendRate didn't fire, return None so the column
    # shows as missing rather than a misleading 0.
    if not cf_present and div_paid == 0:
        return None

    net_buyback = buyback - issuance
    total_return = div_paid + net_buyback
    shareholder_yield = total_return / mcap
    buyback_rate = net_buyback / mcap

    # Sanity cap — |yield| > 50% is almost certainly a data error (stale
    # yfinance cash-flow snapshot with mismatched period/mcap units, or a
    # one-time issuance event distorting a single fiscal year).
    if abs(shareholder_yield) > 0.50:
        shareholder_yield = None
        buyback_rate = None
        total_return = None

    return {'shareholder_yield': shareholder_yield, 'buyback_rate': buyback_rate,
            'total_return': total_return}


# info['bookValue'] and statement book/share disagreeing by more than this
# factor (either way) means they are on different bases — a dual-class
# share, or an ADS vs ordinary share — not a real difference in book value.
RIM_BOOK_BASIS_MAX_RATIO = 5.0


def _rim_book_value_per_share(info, balance_sheet, shares, fx_meta):
    """``(book value per share, source)`` for the RIM, on the price's basis.

    yfinance's ``info['bookValue']`` is in the statement currency and often
    per ordinary share, while the price and share count are per quoted
    (USD/ADS) share. For a US-listed ADR that put RIM fair values at local-
    currency scale — EC at 505x its price, PIFMF at 70,000x — and dual-class
    names hit the same basis bug in USD (BRK-B: bookValue per A-share
    equivalent, 1,280x the B-share price, rated LEAN BUY on 2026-09-09).

    The balance sheet here is already FX-converted to USD, so equity divided
    by the same share count the price uses is unit-consistent. It is used
    whenever the statement and quote currencies differ, whenever the two
    estimates disagree by more than :data:`RIM_BOOK_BASIS_MAX_RATIO`, and
    when ``bookValue`` is missing. Returns ``(None, None)`` when neither
    source resolves.
    """
    info = info or {}
    fx_meta = fx_meta or {}
    ccy_fin, ccy_quote = fx_meta.get('currency_financial'), fx_meta.get('currency_quote')
    ccy_mismatch = bool(ccy_fin and ccy_quote and ccy_fin != ccy_quote)

    book_stmt = None
    if shares and shares > 0 and balance_sheet is not None and not balance_sheet.empty:
        equity = _get(balance_sheet.iloc[:, 0], EQUITY_KEYS)
        if equity is not None and pd.notna(equity) and equity != 0:
            book_stmt = float(equity) / shares

    book_info = info.get('bookValue')
    if not isinstance(book_info, (int, float)) or isinstance(book_info, bool) or book_info != book_info:
        book_info = None

    if ccy_mismatch and book_stmt is not None:
        return book_stmt, 'statement_ccy_mismatch'
    if ccy_mismatch:
        # No usable statement equity: a local-currency bookValue is worse
        # than no RIM at all.
        return None, None
    if book_info is not None and book_stmt is not None and book_stmt > 0 and book_info > 0:
        ratio = book_info / book_stmt
        if ratio > RIM_BOOK_BASIS_MAX_RATIO or ratio < 1 / RIM_BOOK_BASIS_MAX_RATIO:
            return book_stmt, 'statement_basis_mismatch'
    if book_info is not None:
        return float(book_info), 'info'
    if book_stmt is not None:
        return book_stmt, 'statement'
    return None, None


def _rim_retention_ratio(sy_result, net_income, payout_ratio):
    """Earnings retention for the RIM's clean-surplus book roll-forward.

    Prefers 1 − (dividends + net buybacks) / net income from the cash-flow
    statement, because the dividend-only ``payoutRatio`` reports a
    buyback-heavy firm as retaining most of its earnings, and under clean
    surplus that phantom retention compounds book value at ROE × retention
    every year (a 150% ROE at 85% retention more than doubles book annually).
    Falls back to 1 − payoutRatio when cash-flow returns are unavailable or
    net income is non-positive, and to None (the model then infers a
    Gordon-consistent retention and warns) when neither source resolves.
    """
    total_return = (sy_result or {}).get('total_return')
    retention = retention_from_shareholder_returns(net_income, total_return)
    if retention is not None:
        return retention
    if (isinstance(payout_ratio, (int, float)) and not isinstance(payout_ratio, bool)
            and payout_ratio == payout_ratio):
        return max(0.0, min(1.0, 1.0 - float(payout_ratio)))
    return None


# ---------------------------------------------------------------------------
# Balance-sheet debt levels (Worksheet Step 3C)
# ---------------------------------------------------------------------------

def _debt_levels(yf_data):
    """Point-in-time debt levels for the row, in USD: statement frames are
    FX-normalized upstream, and so are the .info fallbacks
    (``_FX_INFO_STATEMENT_FIELDS``; blanked when no rate was available).
    Statements first; yfinance as fallback only, per field: its newest annual
    debt less leases, then .info (its totalDebt/totalCash are MRQ figures —
    fine as point-in-time levels, never injected into annual frames). Debt is
    get_total_debt's, so the row and every model read the same one. None
    stays None: unknown ≠ 0.

    Returns (total_debt, cash, total_liabilities, net_debt, source).
    `source` records where the *known* levels came from: None = statements
    only, 'yf_info' = every known level fell back to .info,
    'statements+yf_info' = mixed, with 'yf_annual' in place of 'yf_info' when
    the debt is yfinance's annual figure. net_debt is total_debt − cash only when
    both sides are known.
    """
    cash_val = total_liabilities_val = None
    _bs = yf_data.get('balance_sheet')
    if _bs is not None and not _bs.empty:
        _latest_bs = _bs.iloc[:, 0]
        cash_val = _get(_latest_bs, CASH_KEYS)
        total_liabilities_val = _get(
            _latest_bs,
            ['Total Liabilities Net Minority Interest', 'Total Liab'])
    _yf_info = yf_data.get('info') or {}
    _fallback = []
    total_debt_val, _debt_from = get_total_debt(yf_data)
    if _debt_from in ('yf_annual', 'yf_info'):
        _fallback.append('debt')
    if cash_val is None and _yf_info.get('totalCash') is not None:
        cash_val = _yf_info.get('totalCash')
        _fallback.append('cash')
    if not _fallback:
        debt_source = None
    elif len(_fallback) == 2:
        debt_source = 'yf_info'
    else:
        _stmt_val = cash_val if _fallback == ['debt'] else total_debt_val
        debt_source = 'statements+yf_info' if _stmt_val is not None else 'yf_info'
    if debt_source and _debt_from == 'yf_annual':
        debt_source = debt_source.replace('yf_info', 'yf_annual')
    net_debt_val = (total_debt_val - cash_val
                    if total_debt_val is not None and cash_val is not None
                    else None)
    return total_debt_val, cash_val, total_liabilities_val, net_debt_val, debt_source


# ---------------------------------------------------------------------------
# Forward DCF (Worksheet Step 5A)
# ---------------------------------------------------------------------------

def _trailing_window(series, years):
    """Values of `series` dated within the last `years` fiscal years of its
    newest point — by DATE, not position, so a hole in the history (NVDA's
    capex is tagged under a custom element for FY2012-2023) can't drag a
    decade-old figure into a 'trailing 5-year' average. Falls back to the
    last `years` points when the index isn't date-like."""
    try:
        newest_year = int(series.index[-1].year)
        return [float(v) for d, v in series.items()
                if int(d.year) > newest_year - years]
    except (AttributeError, TypeError, ValueError):
        return [float(v) for v in series.values[-years:]]


def _period_span_years(index):
    """Whole years between the first and last period of a sorted index, or
    None when the index isn't date-like."""
    try:
        first, last = index[0], index[-1]
        span = int(last.year) - int(first.year)
        return span if span > 0 else None
    except (AttributeError, TypeError, ValueError):
        return None


def _interest_paid_in_financing(cf):
    """True when the newest cash-flow column reports interest paid under
    financing activities and none under operating."""
    if cf is None or getattr(cf, 'empty', True):
        return False
    try:
        latest = cf[max(cf.columns)]
    except (TypeError, ValueError):
        latest = cf.iloc[:, 0]

    def _paid(label):
        v = latest.get(label) if label in latest.index else None
        return v is not None and pd.notna(v) and v != 0

    return _paid('Interest Paid Cff') and not _paid('Interest Paid Cfo')


def _after_tax_interest(yf_data):
    """Latest-year interest expense × (1 − effective tax rate), or 0.0.

    The effective rate is Tax Provision / Pretax Income from the same
    column, clamped to [0, DCF_MAX_TAX_RATE]; DCF_DEFAULT_TAX_RATE when
    either is missing or pretax income is non-positive.

    0.0 as well when the newest cash-flow column has interest paid under
    financing activities and none under operating, as IFRS allows: operating
    cash flow is then already before interest, and adding it back would count
    it twice (Vodafone, 2026-12-25: $1.5B on a $11.2B base).
    """
    if _interest_paid_in_financing(yf_data.get('cash_flow')):
        return 0.0
    inc = yf_data.get('income_statement')
    if inc is None or (hasattr(inc, 'empty') and inc.empty):
        inc = yf_data.get('income_stmt')
    if inc is None or (hasattr(inc, 'empty') and inc.empty):
        return 0.0
    try:
        latest = inc[max(inc.columns)]
    except (TypeError, ValueError):
        latest = inc.iloc[:, 0]

    def _line(labels):
        for lbl in labels:
            if lbl in latest.index and pd.notna(latest[lbl]):
                return float(latest[lbl])
        return None

    interest = _line(['Interest Expense', 'Interest Expense Non Operating'])
    if interest is None or interest == 0:
        return 0.0
    interest = abs(interest)
    tax = _line(['Tax Provision', 'Income Tax Expense'])
    pretax = _line(['Pretax Income', 'Income Before Tax'])
    if tax is not None and pretax is not None and pretax > 0:
        rate = min(max(tax / pretax, 0.0), DCF_MAX_TAX_RATE)
    else:
        rate = DCF_DEFAULT_TAX_RATE
    return interest * (1.0 - rate)


def _phase2_non_operating(yf_data, data_source):
    """Why a ticker with no computable ROIC is not an operating company, or None.

    Phase 2 used to skip every ticker without ROIC, which also happened to
    keep SPACs and closed-end funds out of the snapshot. With that skip gone
    they are named here instead: Yahoo files SPACs under the "Shell
    Companies" industry, and closed-end funds under "Asset Management", like
    BDCs and real asset managers. A fund files N-CSR rather than 10-K/20-F,
    so it has no SEC statements, and its data source is yfinance alone
    (ADX, AOD, BBN on 2026-10-23). A BDC files a 10-K and keeps its row.
    """
    info = (yf_data or {}).get('info') or {}
    industry = info.get('industry') or ''
    if industry == 'Shell Companies':
        return 'shell company (SPAC), no ROIC'
    if industry == 'Asset Management' and data_source == 'yfinance':
        return 'closed-end fund (no SEC statements), no ROIC'
    return None


def _ensure_fundamental_growth(growth_diag, yf_data, roic_data):
    """Fill ``fundamental_growth`` / ``reinvestment_rate`` on a DCF growth
    diagnostic that never reached the growth-signal block.

    Reinvestment rate x ROIC is a scored gate in its own right (Growth: Fund
    Growth), but it was only ever computed inside run_forward_dcf, AFTER that
    function's early exits — an empty cash-flow frame, a WACC at or below
    terminal growth, a missing FCF series or a non-positive base FCF all
    returned an empty diagnostic. Measured on the 2026-09-03 snapshot, 492 of
    the 504 rows without a DCF value were N/A on the gate, ~190 of them
    non-financials with positive EBIT and ROIC whose statements carried every
    input (VITL computes 0.15 standalone). The signal does not depend on the
    FCF sign, so compute it on its own when the DCF path skipped it. Returns
    the (possibly copied) diagnostic; a genuinely uncomputable row stays N/A.
    """
    if growth_diag.get('fundamental_growth') is not None:
        return growth_diag
    fund_result = calculate_fundamental_growth(
        yf_data,
        roic_override=roic_data.get('roic_median_5y') if roic_data else None)
    if fund_result.get('fundamental_growth') is None:
        return growth_diag
    out = dict(growth_diag)
    out['fundamental_growth'] = fund_result['fundamental_growth']
    out['reinvestment_rate'] = fund_result.get('reinvestment_rate')
    out['fundamental_growth_basis_year'] = fund_result.get('growth_basis_year')
    return out


def run_forward_dcf(yf_data, wacc, sector=None, exit_multiple=None, roic_data=None,
                    terminal_growth_adj=0.0, wacc_sigma=None, tg_sigma=None,
                    growth_sigma_mult=1.0, growth_weight_shift=0.0, seed=None,
                    rev_growth_vol=None):
    """Run a two-stage 10-year DCF with sector-specific parameters.

    Includes: sector growth caps, averaged FCF for cyclicals,
    owner-earnings adjustment, FCF yield mean-reversion ceiling,
    fundamental growth signal, exit multiple cross-check, and
    Monte Carlo uncertainty quantification.

    Args:
        terminal_growth_adj: Additive adjustment to terminal growth (macro overlay).
        wacc_sigma: Override for MC WACC sigma (defaults to MC_WACC_SIGMA).
        tg_sigma: Override for MC terminal growth sigma (defaults to MC_TERMINAL_GROWTH_SIGMA).
        growth_sigma_mult: Multiplicative adjustment to growth sigma (macro overlay).
        rev_growth_vol: Revenue-growth volatility (derive_edgar_metrics), one of
            the two sources of the simulation's growth sigma.
        growth_weight_shift: Shift from analyst LT weight to fundamental weight (macro overlay).
        seed: Monte Carlo seed (models.montecarlo.seed_from_ticker); None = fixed default.

    Returns:
        Tuple of (fair_value, sensitivity_range, fcf_growth, growth_diag, mc_result),
        or (None, None, None, {}, None) on insufficient data.
    """
    if wacc_sigma is None:
        wacc_sigma = MC_WACC_SIGMA
    if tg_sigma is None:
        tg_sigma = MC_TERMINAL_GROWTH_SIGMA
    cf = yf_data.get('cash_flow')
    info = yf_data.get('info') or {}

    if cf is None or cf.empty:
        return None, None, None, {}, None

    cfg = _get_sector_config(sector)
    term_g = cfg['terminal_growth'] + terminal_growth_adj

    if wacc is None or wacc <= term_g:
        return None, None, None, {}, None

    # Use the shared FCF extractor: prefers yfinance's pre-computed
    # 'Free Cash Flow' row, falls back to OCF + Capex when missing.
    fcf_series = _fcf_series_from_cashflow(cf)
    if fcf_series is None:
        return None, None, None, {}, None
    if not _fcf_series_is_current(cf, fcf_series):
        # A base year that predates the newest statement is not a base year.
        logger.info(f"DCF skipped for {info.get('symbol', '?')}: latest FCF point "
                    f"({fcf_series.index[-1]}) predates newest statement column "
                    f"({max(cf.columns)}) — capex untagged for the latest year(s)")
        return None, None, None, {}, None
    fcf_values = fcf_series.values.tolist()
    if not fcf_values:
        return None, None, None, {}, None

    # --- Fix E: For cyclical sectors, average multiple years of FCF ---
    avg_years = cfg['avg_fcf_years']
    if avg_years > 1 and len(fcf_values) >= 2:
        recent = [v for v in fcf_values[-avg_years:] if v > 0]
        base_fcf = sum(recent) / len(recent) if recent else fcf_values[-1]
    else:
        base_fcf = fcf_values[-1]

    # Latest cash-flow column (newest), used for the owner-earnings capex
    # add-back and the SBC deduction below.
    try:
        latest_cf = cf[sorted(cf.columns)[-1]]
    except Exception as e:
        logger.debug(f"cash-flow columns unsortable ({e}); using positional newest column")
        latest_cf = cf.iloc[:, -1] if cf.columns.is_monotonic_increasing else cf.iloc[:, 0]

    def _cf_line(labels):
        for lbl in labels:
            if lbl in latest_cf.index and pd.notna(latest_cf[lbl]):
                return latest_cf[lbl]
        return None

    # --- Mean-reversion: cap FCF at the firm's OWN trailing normal ---
    # Peak-cycle FCF shouldn't be extrapolated. Cap at YIELD_CEILING_MULT ×
    # the trailing average of positive FCF — a fundamental anchor. (The old
    # ceiling capped at mcap × a yield, which was price-circular.) Applied
    # HERE, before the owner-earnings adjustments, so the cap and the base
    # are on the same as-reported basis — capping after the growth-capex
    # add-back / SBC deduction silently compared adjusted FCF against a
    # raw-FCF average, undoing the add-back for exactly the capex-heavy
    # firms it exists for.
    # Windowed: XBRL statements carry 10-17 years, and averaging a
    # compounder's whole history is not "its trailing normal" (see
    # YIELD_CEILING_WINDOW in config).
    _pos_fcf = [v for v in _trailing_window(fcf_series, YIELD_CEILING_WINDOW) if v > 0]
    if _pos_fcf and base_fcf > 0:
        trailing_avg_fcf = sum(_pos_fcf) / len(_pos_fcf)
        fcf_ceiling = YIELD_CEILING_MULT * trailing_avg_fcf
        if fcf_ceiling > 0 and base_fcf > fcf_ceiling:
            base_fcf = fcf_ceiling

    # --- Fix F: Growth capex add-back for capex-heavy companies ---
    # If Capex > 2× D&A, significant growth capex is depressing accounting FCF.
    # Add back 50% of the capex above that 2× D&A band. Measuring the excess
    # from the SAME threshold that triggers the adjustment keeps fair value
    # continuous in capex: at exactly 2× D&A the add-back is zero and it ramps
    # from there. (The excess was previously measured from 1× D&A while the
    # trigger sat at 2×, so the add-back jumped from 0 to 0.5× D&A the instant
    # the ratio crossed 2.0 — a $0.02 capex change swung fair value ~25%, and
    # spending MORE on capex could RAISE fair value. Same cliff class as the
    # old all-or-nothing SBC guard below.) Still more conservative than full
    # owner earnings (OCF - D&A), which over-inflates companies like GOOG
    # where capex is partially maintenance.
    if cfg['check_owner_earnings']:
        ocf = _cf_line(['Operating Cash Flow', 'Total Cash From Operating Activities'])
        da = _cf_line(['Depreciation And Amortization', 'Depreciation Amortization Depletion'])
        _cap = _cf_line(['Capital Expenditure', 'Capital Expenditures'])
        capex = abs(_cap) if _cap is not None else None

        if ocf and da and capex and da > 0 and capex / da > CAPEX_DA_THRESHOLD:
            # Capex above the maintenance band (2× D&A) is growth capex.
            # Add back a portion — assume half is truly discretionary growth.
            excess_capex = capex - CAPEX_DA_THRESHOLD * da
            growth_add_back = excess_capex * EXCESS_CAPEX_ADDBACK
            adjusted = base_fcf + growth_add_back
            if adjusted > 0:
                base_fcf = adjusted

    # --- Owner earnings: deduct stock-based compensation (all sectors) ---
    # OCF adds SBC back as a non-cash charge, but it is a real cost to
    # shareholders (dilution). Owner earnings subtracts it. Pairs
    # with the SBC-dilution GATE (which scores the behavior) — this corrects
    # the VALUATION. Monotone: heavier SBC always means a bigger haircut,
    # floored at 25% of pre-SBC FCF so an extreme SBC year haircuts rather
    # than aborts the valuation. (The previous all-or-nothing guard skipped
    # the deduction entirely whenever SBC ≥ FCF — the worst offenders were
    # the only firms that paid NO penalty, and a $1 change in SBC could
    # swing fair value ~75%.)
    _sbc = _cf_line(['Stock Based Compensation', 'StockBasedCompensation',
                     'Share Based Compensation'])
    if _sbc is not None and base_fcf > 0:
        _sbc = abs(float(_sbc))
        if _sbc > 0:
            base_fcf = max(base_fcf - _sbc, base_fcf * 0.25)

    if base_fcf <= 0:
        return None, None, None, {}, None

    # --- Unlever to FCFF: add back after-tax interest ---
    # US GAAP OCF is after interest paid, so OCF − capex is a flow to
    # EQUITY holders. The EV bridge below discounts at WACC and subtracts
    # net debt; feeding it a levered flow charges debt twice and
    # understates levered firms (VZ, T, utilities) by ~20-25% of base FCF.
    interest_addback = 0.0
    if DCF_UNLEVER_INTEREST and sector != 'Financial Services':
        interest_addback = _after_tax_interest(yf_data)
        if interest_addback > 0:
            base_fcf += interest_addback

    # --- FCF growth estimation ---
    # Span in YEARS, not points: XBRL histories can have holes (a year
    # whose capex or OCF wasn't tagged), and len−1 over a gappy series
    # overstates growth.
    fcf_cagr = None
    if len(fcf_values) >= 2 and fcf_values[0] > 0 and fcf_values[-1] > 0:
        n = _period_span_years(fcf_series.index) or (len(fcf_values) - 1)
        fcf_cagr = (fcf_values[-1] / fcf_values[0]) ** (1 / n) - 1

    # Revenue CAGR as secondary signal
    rev_cagr = None
    inc = yf_data.get('income_statement')
    if inc is None or (hasattr(inc, 'empty') and inc.empty):
        inc = yf_data.get('income_stmt')
    if inc is not None and not (hasattr(inc, 'empty') and inc.empty):
        if 'Total Revenue' in inc.index:
            rev_series = inc.loc['Total Revenue'].dropna().sort_index()
            revs = [v for v in rev_series.values if v and v > 0]
            if len(revs) >= 2:
                # revs sorted ascending: [oldest, ..., newest]
                rev_cagr = (revs[-1] / revs[0]) ** (1 / (len(revs) - 1)) - 1

    analyst_st = info.get('revenueGrowth')          # short-term (1yr revenue)
    analyst_lt, analyst_lt_horizon = _get_analyst_lt_growth_detail(yf_data)  # long-term (~5yr)
    earnings_g = _get_earnings_growth(yf_data)        # 1yr earnings growth

    # --- Sector-specific growth cap with hyper-growth override ---
    # Raise the cap only when the firm's OWN trailing revenue growth
    # corroborates the analyst optimism — not based on how expensive the stock
    # is (the old actual_yield < HYPER_GROWTH_YIELD trigger let only
    # richly-priced names through, embedding market price in the estimate).
    best_analyst = analyst_lt or analyst_st
    growth_cap = cfg['growth_cap']
    if (best_analyst is not None and best_analyst > growth_cap
            and rev_cagr is not None and rev_cagr > growth_cap):
        growth_cap = max(growth_cap, min(HYPER_GROWTH_CAP, best_analyst * ANALYST_HAIRCUT))

    # --- 6-signal weighted average (auto-normalise when signals missing) ---
    growth_signals = []
    growth_weights = []
    # Each signal as it entered the blend (analyst ones after the haircut)
    # and its weight, by name, recorded on the row as dcf_inputs so the blend
    # can be re-derived or re-weighted without a re-run.
    signal_log = {}
    if fcf_cagr is not None:
        growth_signals.append(fcf_cagr)
        growth_weights.append(GROWTH_WEIGHT_FCF)
        signal_log['fcf_cagr'] = (fcf_cagr, GROWTH_WEIGHT_FCF)
    if rev_cagr is not None:
        growth_signals.append(rev_cagr)
        growth_weights.append(GROWTH_WEIGHT_REV)
        signal_log['rev_cagr'] = (rev_cagr, GROWTH_WEIGHT_REV)
    # Optimism haircut on analyst-sourced signals — the config comment
    # promised this ("Apply 20% haircut to analyst growth estimate") but only
    # the hyper-growth CAP applied it; the signals themselves (60% of nominal
    # blend weight) entered raw. Trim positive estimates toward realism;
    # negative forecasts pass through (no rosy bias to remove).
    def _haircut(x):
        return x * ANALYST_HAIRCUT if (x is not None and x > 0) else x

    if analyst_st is not None:
        growth_signals.append(_haircut(analyst_st))
        growth_weights.append(GROWTH_WEIGHT_ANALYST_ST)
        signal_log['analyst_st'] = (_haircut(analyst_st), GROWTH_WEIGHT_ANALYST_ST)
    # Apply macro growth weight shift: move weight from analyst LT to fundamental
    _w_analyst_lt = max(0.05, GROWTH_WEIGHT_ANALYST_LT + growth_weight_shift)
    _w_fundamental = max(0.05, GROWTH_WEIGHT_FUNDAMENTAL - growth_weight_shift)
    if analyst_lt is not None:
        growth_signals.append(_haircut(analyst_lt))
        growth_weights.append(_w_analyst_lt)
        signal_log['analyst_lt'] = (_haircut(analyst_lt), _w_analyst_lt)
    if earnings_g is not None:
        growth_signals.append(_haircut(earnings_g))
        growth_weights.append(GROWTH_WEIGHT_EARNINGS_G)
        signal_log['earnings_g'] = (_haircut(earnings_g), GROWTH_WEIGHT_EARNINGS_G)

    # Signal 6: Fundamental growth (Reinvestment Rate × ROIC)
    fund_result = calculate_fundamental_growth(yf_data,
                    roic_override=roic_data.get('roic_median_5y') if roic_data else None)
    fundamental_g = fund_result.get('fundamental_growth')
    if fundamental_g is not None:
        growth_signals.append(fundamental_g)
        growth_weights.append(_w_fundamental)
        signal_log['fundamental'] = (fundamental_g, _w_fundamental)

    if growth_signals:
        total_weight = sum(growth_weights)
        weighted_avg = sum(s * w for s, w in zip(growth_signals, growth_weights, strict=False)) / total_weight
    else:
        weighted_avg = FALLBACK_GROWTH

    # --- Margin trend adjustment ---
    margin_trend = _compute_margin_trend(yf_data)
    margin_adj = 0.0
    if margin_trend is not None:
        margin_adj = margin_trend * MARGIN_TREND_SENSITIVITY
        weighted_avg += margin_adj

    # --- Earnings surprise adjustment ---
    surprise_adj, surprise_avg = _compute_surprise_adjustment(yf_data)
    weighted_avg += surprise_adj

    # Floor at −15% (noise control), NOT at terminal growth: flooring at
    # term_g made decline literally unrepresentable, inflating the FV of
    # deteriorating businesses and rendering two_stage_ev's negative-growth
    # warning unreachable. A genuinely shrinking firm is now modeled shrinking.
    fcf_growth = min(growth_cap, max(-0.15, weighted_avg))

    # --- Growth model v2 (config.DCF_GROWTH_MODEL, models/growth_v2.py) ---
    # The DCF then runs on a long-run stage-1 rate with per-year offsets (a
    # path), and fcf_growth becomes that path's equivalent constant rate, so
    # every reader of fcf_growth still sees one comparable number.
    dcf_g, dcf_off, v2_diag, v2_params = fcf_growth, None, None, None
    if DCF_GROWTH_MODEL == 'v2':
        v2_params = growth_v2.load_params()
        long_run, hist_blend, base_rate = growth_v2.long_run_rate(
            {'fcf_cagr': fcf_cagr, 'rev_cagr': rev_cagr, 'fundamental': fundamental_g},
            sector, cfg['growth_cap'], v2_params)
        g0, analyst_blend = growth_v2.near_term_rate(
            {'st': _haircut(analyst_st), 'lt': _haircut(analyst_lt),
             'earnings': _haircut(earnings_g)},
            {'st': GROWTH_WEIGHT_ANALYST_ST, 'lt': _w_analyst_lt,
             'earnings': GROWTH_WEIGHT_EARNINGS_G},
            margin_adj + surprise_adj, long_run, growth_cap)
        path = growth_v2.stage1_path(g0, long_run, years=DCF_STAGE1)
        dcf_g, dcf_off = long_run, growth_v2.path_offsets(path, long_run)
        v1_growth, fcf_growth = fcf_growth, growth_v2.equivalent_rate(path)
        v2_diag = {'long_run': long_run, 'history_blend': hist_blend,
                   'base_rate': base_rate, 'near_term': g0,
                   'analyst_blend': analyst_blend, 'path': path,
                   'v1_growth': v1_growth}

    # --- Two-stage DCF via shared model function (GGM terminal value) ---
    ggm_valuation = two_stage_ev_valuation(base_fcf, dcf_g, wacc, term_g,
                                           total_years=DCF_YEARS, stage1_years=DCF_STAGE1,
                                           stage1_offsets=dcf_off)
    ev_ggm = ggm_valuation.value
    if ev_ggm is None or ev_ggm <= 0:
        return None, None, None, {}, None

    # EV→COMMON equity bridge: net debt (debt − cash incl. short-term
    # investments) + minority interest + preferred stock. None = balance
    # sheet absent or debt unreported (leverage unknown); the DCF treats it as 0 (the historical
    # behavior for this cohort, which usually also lacks the FCF to compute a
    # DCF at all).
    equity_bridge = get_ev_to_equity_bridge(yf_data) or 0
    shares = info.get('sharesOutstanding')
    fv_ggm = fair_value_leg(ev_ggm, equity_bridge, shares)

    # --- Exit multiple cross-check ---
    exit_mult_fv = None
    tv_method_spread = None
    base_ebitda = None

    # Extract base EBITDA = Operating Income + D&A
    inc_stmt = yf_data.get('income_statement')
    if inc_stmt is not None and not inc_stmt.empty:
        try:
            sorted_inc_cols = sorted(inc_stmt.columns)
            latest_inc = inc_stmt[sorted_inc_cols[-1]]
        except Exception as e:
            logger.debug(f"income-statement columns unsortable ({e}); using positional column 0")
            latest_inc = inc_stmt.iloc[:, 0]
        op_inc_val = None
        for k in ['Operating Income', 'Total Operating Income As Reported']:
            if k in latest_inc.index and pd.notna(latest_inc[k]):
                op_inc_val = float(latest_inc[k])
                break
        da_val = None
        cf_for_da = yf_data.get('cash_flow')
        if cf_for_da is not None and not cf_for_da.empty:
            try:
                sorted_cf_cols = sorted(cf_for_da.columns)
                latest_cf_da = cf_for_da[sorted_cf_cols[-1]]
            except Exception as e:
                logger.debug(f"cash-flow columns unsortable for D&A ({e}); using positional column 0")
                latest_cf_da = cf_for_da.iloc[:, 0]
            for k in ['Depreciation And Amortization', 'Depreciation Amortization Depletion']:
                if k in latest_cf_da.index and pd.notna(latest_cf_da[k]):
                    da_val = abs(float(latest_cf_da[k]))
                    break
        if op_inc_val and da_val:
            base_ebitda = op_inc_val + da_val

    if base_ebitda and base_ebitda > 0 and exit_multiple and shares and shares > 0:
        exit_valuation = two_stage_ev_exit_multiple_valuation(
            base_fcf, dcf_g, wacc, term_g,
            base_ebitda, exit_multiple,
            total_years=DCF_YEARS, stage1_years=DCF_STAGE1,
            stage1_offsets=dcf_off)
        ev_exit = exit_valuation.value
        if ev_exit and ev_exit > 0:
            exit_mult_fv = fair_value_leg(ev_exit, equity_bridge, shares)

    # Average GGM and exit multiple FVs (shared rule — reverse_dcf solves
    # against the same blend, so implied growth is on the headline's basis)
    fv = blend_fair_value_legs(fv_ggm, exit_mult_fv)
    if fv and fv_ggm is not None and exit_mult_fv is not None:
        tv_method_spread = abs(fv_ggm - exit_mult_fv) / fv

    # Sensitivity range (supplementary)
    sens_range = None
    if shares and shares > 0:
        sens = dcf_sensitivity(base_fcf, dcf_g, wacc, term_g,
                               equity_bridge, shares, years=DCF_YEARS, stage1=DCF_STAGE1,
                               stage1_offsets=dcf_off)
        vals = [v for v in sens.values() if v is not None]
        if vals:
            sens_range = (min(vals), max(vals))

    # --- Monte Carlo uncertainty quantification ---
    # Only around a fair value that exists: when the point DCF returns none
    # (equity <= 0 on the GGM leg, no exit leg) a band would describe a model
    # the row does not use, and the verdict paired it with the EPV/RIM
    # consensus that became the effective fair value (17 rows on 2026-10-22,
    # e.g. CSR: base $35 against a $0-$22 band).
    mc_result = None
    g_sigma = None
    if fv is None:
        sens_range = None
    elif base_fcf > 0 and shares and shares > 0:
        # How uncertain the growth ESTIMATE is from the evidence: the blended
        # signals' standard error and the revenue history's volatility (see
        # evidence_growth_sigma). Always computed and recorded; it sets the
        # simulation's sigma only with MC_GROWTH_SIGMA_EVIDENCE on.
        ev_sigma, g_sigma_basis, g_sigma_parts = evidence_growth_sigma(
            fcf_growth, growth_signals, growth_weights, rev_growth_vol,
            years=MC_GROWTH_SIGMA_HISTORY_YEARS, floor=MC_GROWTH_SIGMA_FLOOR,
            cap=MC_GROWTH_SIGMA_CAP, ratio=MC_GROWTH_SIGMA_RATIO)
        b_sigma = b_sigma_low = None
        if v2_params is not None:
            # Fitted to realised growth (growth_hindcast --fit-v2): the growth
            # draw's sigma from revenue volatility, size and |long-run rate|,
            # and the starting FCF's own level uncertainty from FCF volatility.
            g_sigma = growth_v2.growth_sigma(rev_growth_vol, _latest_revenue(yf_data),
                                             dcf_g, v2_params)
            b_sigma = growth_v2.base_sigma(fcf_values, v2_params)
            b_sigma_low = growth_v2.base_sigma_low(fcf_values, v2_params)
            v2_diag['base_sigma'] = b_sigma
            if b_sigma_low is not None:
                v2_diag['base_sigma_low'] = b_sigma_low
        else:
            g_sigma = (ev_sigma if MC_GROWTH_SIGMA_EVIDENCE else
                       growth_sigma(fcf_growth, MC_GROWTH_SIGMA_RATIO, MC_GROWTH_SIGMA_FLOOR))
        g_sigma *= growth_sigma_mult  # macro overlay: widen in stress
        em_sigma = exit_multiple * MC_EXIT_MULT_SIGMA_RATIO if exit_multiple else None
        # Widen sigma if TV methods diverge significantly
        if tv_method_spread and tv_method_spread > EXIT_MULT_DIVERGENCE_THRESHOLD:
            g_sigma *= MC_HIGH_DIVERGENCE_SIGMA_MULT
            if em_sigma:
                em_sigma *= MC_HIGH_DIVERGENCE_SIGMA_MULT

        mc_result = monte_carlo_dcf(
            base_fcf, dcf_g, wacc, term_g,
            equity_bridge, shares,
            base_ebitda=base_ebitda, exit_multiple=exit_multiple,
            n_iterations=MC_ITERATIONS,
            growth_sigma=g_sigma, wacc_sigma=wacc_sigma,
            tg_sigma=tg_sigma, exit_mult_sigma=em_sigma,
            exit_mult_floor=EXIT_MULT_MIN,
            total_years=DCF_YEARS, stage1_years=DCF_STAGE1,
            wacc_tg_corr=MC_WACC_TG_CORRELATION, seed=seed, attribution=True,
            stage1_offsets=dcf_off, base_sigma=b_sigma, base_sigma_low=b_sigma_low)
        if mc_result:
            mc_result['growth_sigma_evidence'] = ev_sigma
            mc_result['growth_sigma_basis'] = g_sigma_basis
            mc_result['growth_sigma_parts'] = g_sigma_parts

    # Use MC percentiles for bear/bull instead of sensitivity grid
    if mc_result:
        sens_range = (mc_result['p10_fv'], mc_result['p90_fv'])

    _fcf_years = [str(c)[:10] for c in fcf_series.index] if len(fcf_series) else []
    dcf_inputs = {
        'model': DCF_GROWTH_MODEL,
        'v2': v2_diag,
        'signals': {k: v[0] for k, v in signal_log.items()},
        'weights': {k: v[1] for k, v in signal_log.items()},
        'analyst_raw': {'st': analyst_st, 'lt': analyst_lt, 'earnings': earnings_g},
        'analyst_lt_horizon': analyst_lt_horizon,
        'analyst_haircut': ANALYST_HAIRCUT,
        'blend': (sum(s * w for s, w in zip(growth_signals, growth_weights, strict=False))
                  / sum(growth_weights)) if growth_signals else None,
        'margin_adj': margin_adj,
        'surprise_adj': surprise_adj,
        'growth_cap': growth_cap,
        'growth': fcf_growth,
        'growth_sigma': g_sigma,
        'base_fcf': base_fcf,
        'fcf_span': [_fcf_years[0], _fcf_years[-1]] if _fcf_years else None,
        'term_g': term_g,
        'wacc': wacc,
        'equity_bridge': equity_bridge,
        'shares': shares,
        'base_ebitda': base_ebitda,
        'exit_multiple': exit_multiple if (base_ebitda and base_ebitda > 0) else None,
    }

    growth_diag = {
        'dcf_inputs': dcf_inputs,
        # The rate and per-year offsets the DCF ran on (v2: a path around the
        # long-run rate), so reverse_dcf solves on the same projection.
        'dcf_growth_rate': dcf_g,
        'stage1_offsets': dcf_off,
        'analyst_ltg': analyst_lt,
        'earnings_growth': earnings_g,
        'margin_trend': margin_trend,
        'surprise_avg': surprise_avg,
        'fundamental_growth': fundamental_g,
        'reinvestment_rate': fund_result.get('reinvestment_rate'),
        'fundamental_growth_basis_year': fund_result.get('growth_basis_year'),
        'exit_mult_fv': exit_mult_fv,
        'tv_method_spread': tv_method_spread,
        'mc_result': mc_result,
        # Exposed so reverse_dcf can solve on the SAME adjusted FCF base,
        # terminal growth, equity bridge and terminal-value legs as the
        # forward DCF — otherwise implied_vs_estimated conflates a basis
        # mismatch with a genuine expectation gap.
        'base_fcf': base_fcf,
        'interest_addback': interest_addback,
        'term_g': term_g,
        'equity_bridge': equity_bridge,
        'base_ebitda': base_ebitda,
        'exit_multiple': exit_multiple if (base_ebitda and base_ebitda > 0) else None,
        # Valuation envelope of the primary GGM leg: which path produced the
        # number, how much its own soft warnings degrade trust in it, and the
        # concrete caveats — so a fallback can't pose as authoritative.
        'dcf_method': ggm_valuation.method,
        'dcf_confidence': ggm_valuation.confidence,
        'dcf_warnings': list(ggm_valuation.warnings),
    }
    return fv, sens_range, fcf_growth, growth_diag, mc_result


# ---------------------------------------------------------------------------
# Dividend Discount Model helper
# ---------------------------------------------------------------------------

def _annualise_dividends(div_series, as_of_year=None):
    """Convert a per-payment dividend Series to annual DPS (oldest first).

    Groups by calendar year and sums. Three corrections vs a naive groupby:

    - The current (partial) calendar year is dropped: a mid-year run would
      otherwise read a quarterly payer's year-to-date sum as a full-year
      DPS, collapsing the dividend CAGR toward the −10% floor for most of
      the dividend universe.
    - The first calendar year is dropped when it has fewer payments than the
      modal year (a mid-year initiation or a feed that starts mid-year), so
      the partial sum can't masquerade as a full-year DPS at the start of
      the CAGR span.
    - Interior skipped years are filled with 0.0 rather than vanishing, so a
      suspension is visible to the consecutive-year eligibility screen and
      doesn't silently compress the CAGR time span.
    """
    if div_series is None or len(div_series) == 0:
        return []
    # Normalise DataFrame → Series (yfinance >=1.2 may return a single-column
    # DataFrame from stock.dividends instead of the expected Series).
    if isinstance(div_series, pd.DataFrame):
        div_series = div_series.iloc[:, 0] if not div_series.empty else pd.Series(dtype=float)
    if len(div_series) == 0:
        return []
    by_year = div_series.groupby(div_series.index.year)
    annual = by_year.sum().sort_index()
    counts = by_year.size().reindex(annual.index)
    if as_of_year is None:
        as_of_year = date.today().year
    # Drop the current partial year (keep it only if it's the sole year, so a
    # freshly-initiated payer still surfaces something).
    if as_of_year in annual.index and len(annual) > 1:
        annual = annual.drop(index=as_of_year)
        counts = counts.drop(index=as_of_year)
    if annual.empty:
        return []
    # Drop a partial FIRST year too: a dividend initiated mid-year (or a
    # history feed that starts mid-year) has fewer payments than a full year,
    # and its small sum would inflate the dividend CAGR toward the 25% cap.
    # A year is partial when it carries fewer payments than the modal count
    # across the remaining years. Keep it when it is the only year.
    if len(annual) > 1:
        first_year = int(annual.index[0])
        modal_count = counts.drop(index=first_year).mode()
        if not modal_count.empty and counts[first_year] < modal_count.iloc[0]:
            annual = annual.drop(index=first_year)
    # Reindex to a contiguous year range, filling suspension gaps with 0.
    full_range = range(int(annual.index.min()), int(annual.index.max()) + 1)
    annual = annual.reindex(full_range, fill_value=0.0)
    return annual.tolist()


def run_ddm_valuation(yf_data, div_series, cost_of_equity, analyst_ltg=None,
                      terminal_growth_adj=0.0, re_sigma=None, tg_sigma=None,
                      growth_sigma_mult=1.0, seed=None):
    """Run Dividend Discount Model valuation for a single stock.

    re_sigma / tg_sigma / growth_sigma_mult are the same uncertainty overlay
    run_forward_dcf receives (realized-vol WACC sigma, macro stress), so the
    DDM Monte Carlo band describes the same regime as the DCF band instead
    of running on the model's static defaults. seed as in run_forward_dcf.

    Args:
        yf_data: Dict of financial data from YFinanceClient.
        div_series: Pandas Series of historical dividends (from fetch_dividends).
        cost_of_equity: Required return (from CAPM / select_cost_of_equity).
        analyst_ltg: Analyst long-term growth estimate (optional).
        terminal_growth_adj: Macro-overlay additive adjustment to the terminal
            growth rate, so a regime shift moves the DDM cohort in step with
            the DCF cohort (which already receives it).

    Returns:
        Dict with DDM results or dict with eligible=False for non-payers.
    """
    info = (yf_data.get('info') or {}) if yf_data else {}
    eps = info.get('trailingEps')
    # yfinance `dividendRate` is the FORWARD annual rate (last declared
    # payment × frequency), i.e. next year's dividend D1, not the trailing
    # D0. The model legs are told so via dps_is_forward=True and pin the
    # year-1 dividend at this rate instead of compounding it again.
    dps = info.get('dividendRate')
    payout = info.get('payoutRatio')
    roe = None
    # Compute ROE from balance sheet if available
    bs = yf_data.get('balance_sheet') if yf_data else None
    inc = yf_data.get('income_statement') if yf_data else None
    if bs is not None and not bs.empty and inc is not None and not inc.empty:
        try:
            sorted_bs = sorted(bs.columns)
            equity = bs[sorted_bs[-1]].get('Stockholders Equity')
            sorted_inc = sorted(inc.columns)
            ni = inc[sorted_inc[-1]].get('Net Income')
            if equity and ni and equity > 0:
                roe = ni / equity
        except Exception as e:
            logger.debug(f"DDM ROE inputs unusable ({e}); retention inference will warn instead")

    annual_divs = _annualise_dividends(div_series)

    # 1. Eligibility check
    elig = ddm_eligibility(annual_divs, payout, eps, dps)
    result = {
        'ddm_eligible': elig['eligible'],
        'ddm_reason': elig['reason'],
        'ddm_consecutive_years': elig['consecutive_years'],
        'ddm_payout_flag': elig['payout_flag'],
        'ddm_fv': None,
        'ddm_h_fv': None,
        'ddm_growth': None,
        'ddm_div_cagr': None,
        'ddm_sustainable_growth': None,
        'ddm_mc_median': None,
        'ddm_mc_p10': None,
        'ddm_mc_p90': None,
        'ddm_mc_cv': None,
        'ddm_mc_clip_rate': None,
        'ddm_mc_invalid_rate': None,
    }

    if not elig['eligible']:
        return result

    # 2. Growth estimation
    growth_est = estimate_ddm_growth(annual_divs, payout, roe, analyst_ltg)
    g = growth_est['growth']
    if g is None:
        g = TERMINAL_GROWTH_RATE  # fallback to terminal growth
    result['ddm_growth'] = g
    result['ddm_div_cagr'] = growth_est['div_cagr']
    result['ddm_sustainable_growth'] = growth_est['sustainable_growth']

    re = cost_of_equity
    tg = TERMINAL_GROWTH_RATE + terminal_growth_adj

    # 3. Two-stage DDM
    ddm_valuation = two_stage_ddm_valuation(dps, g, tg, re, years=DDM_HIGH_GROWTH_YEARS,
                                            dps_is_forward=True)
    ddm_fv = ddm_valuation.value
    result['ddm_fv'] = ddm_fv
    result['ddm_confidence'] = ddm_valuation.confidence if ddm_fv is not None else None
    result['ddm_warnings'] = list(ddm_valuation.warnings)

    # 4. H-Model cross-check. H is HALF the linear-decline period, so to model
    # growth fading over the same horizon the two-stage holds it (5y),
    # half_life = 5/2. Passing the full 5 modeled a 10-year fade and inflated
    # the H-model leg (and hence the averaged ddm_fv) whenever g > tg.
    h_fv = ddm_h_model_valuation(dps, g, tg, re,
                                 half_life=DDM_HIGH_GROWTH_YEARS / 2.0,
                                 dps_is_forward=True).value
    result['ddm_h_fv'] = h_fv

    # Average the two methods when both available
    if ddm_fv and h_fv:
        result['ddm_fv'] = (ddm_fv + h_fv) / 2.0
    elif h_fv:
        result['ddm_fv'] = h_fv

    # 5. Monte Carlo DDM — same sigma overlay as the DCF's Monte Carlo;
    #    dividendRate is a forward rate, so year 1 is pinned at dps. Each draw
    #    blends the H-model like the headline above, so the band brackets
    #    ddm_fv rather than the two-stage leg alone.
    g_sigma = growth_sigma(g, MC_GROWTH_SIGMA_RATIO, MC_GROWTH_SIGMA_FLOOR) * growth_sigma_mult
    mc = monte_carlo_ddm(
        dps, g, re, tg, n=MC_ITERATIONS, years=DDM_HIGH_GROWTH_YEARS,
        g_sigma=g_sigma,
        re_sigma=MC_WACC_SIGMA if re_sigma is None else re_sigma,
        tg_sigma=MC_TERMINAL_GROWTH_SIGMA if tg_sigma is None else tg_sigma,
        re_tg_corr=MC_WACC_TG_CORRELATION, seed=seed, dps_is_forward=True,
        h_half_life=DDM_HIGH_GROWTH_YEARS / 2.0)
    if mc:
        result['ddm_mc_median'] = mc['median_fv']
        result['ddm_mc_p10'] = mc['p10_fv']
        result['ddm_mc_p90'] = mc['p90_fv']
        result['ddm_mc_cv'] = mc['cv']
        result['ddm_mc_clip_rate'] = mc['clip_rate']
        result['ddm_mc_invalid_rate'] = mc['invalid_rate']

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

MCAP_MISSING_ALERT_THRESHOLD = 0.02

# Cross-contaminated share-count clusters (see apply_mcap_integrity_guard).
# Cluster floor is 3: ADR + foreign-ordinary pairs legitimately share a count
# in pairs (SONY/SNEJF, NVO/NONOF, ~45 such pairs on 2026-08-12), and exact
# coincidences happen in pairs too (VET/ENTG, both 152,800,000).
SHARES_CLUSTER_MIN = 3
# Genuine multi-listings of one security quote within a few percent of each
# other (Clinuvel's three lines: 6.68-6.95, spread 1.04); preferred families
# sharing a poisoned count are distinct securities with distinct quotes
# (Ameren Illinois series: 66.25-84.00, spread 1.27; Freddie series: 2.1x).
SHARES_CLUSTER_PRICE_SPREAD = 1.15
# Yahoo hands some series a slightly different vintage of the parent count —
# FREJO carried 3,221,309,952 vs the 3,221,329,920 Freddie cluster (6e-6 off).
# Keep this tight: at 1e-3 the tolerance falsely absorbed ETD (Ethan Allen,
# 25,446,339 shares — an unrelated company 2.4e-4 from the Ameren cluster).
SHARES_CLUSTER_NEAR_TOL = 1e-4


def apply_mcap_integrity_guard(results, prior_rows=None,
                               threshold=MCAP_MISSING_ALERT_THRESHOLD):
    """Recover missing market caps, then shout if too many are still gone.

    ``mcap`` / ``shares_out`` sit upstream of nearly every valuation output, so
    losing them nulls p_tbv, fcf_yield, shareholder_yield, mos, fv_dispersion,
    pfcf, net_cash_to_mcap, tangible_book_per_share, all five fair-value models
    and the Monte Carlo confidence fields. Because a missing-data N/A still
    counts against the applicable-gate denominator (see the two-kinds-of-N/A
    note in scripts/scoring.py), an affected row is scored as *failing* five
    valuation gates on absent data rather than skipping them. On 2026-07-29
    that hit 265 of 2,244 records (11.8% against a ~0.1% baseline) and left
    large caps like MA and LLY rated PASS/HOLD on data that was never fetched.

    The upstream cause is fixed in ``data.yfinance_client`` (yfinance 1.3.0's
    ``.info`` intermittently drops both fields; ``fast_info`` still has them).
    This is the second line of defence: fall back to the prior snapshot's share
    count re-priced at today's price, flag every row it touches via
    ``_mcap_source`` so the fallback can never masquerade as fresh data, and
    print a prominent warning when the residual miss rate clears *threshold*.

    Must run BEFORE ``score_and_rate`` or the recovered values never reach the
    gates. Mutates *results* in place; returns a summary dict for callers/tests.
    """
    # --- Implausibly HIGH caps: corruption, not data ---------------------
    # Yahoo hands preferred / OTC lines the parent's common share count
    # (every Fannie/Freddie preferred series carries 5.7B / 3.2B shares), so
    # FNMFO — a $50,000-par preferred quoted ~$31,500 — reported a $180T cap
    # on 2026-08-12 and rated PASS. The primary fix nulls this at fetch time
    # (data.yfinance_client._sanitize_implausible_mcap); this is the second
    # line for rows built from snapshots cached before that fix. Nulling
    # (rather than clamping) routes the row into the missing-mcap machinery
    # below — and the share count is nulled with it when shares x price
    # reproduces the same absurd figure, since price is directly observed.
    implausible = [r for r in results
                   if (r.get('mcap') or 0) > MCAP_MAX_PLAUSIBLE]
    for r in implausible:
        bad = r['mcap']
        r['mcap'] = None
        shares, price = r.get('shares_out'), r.get('price')
        if shares and price and float(shares) * float(price) > MCAP_MAX_PLAUSIBLE:
            r['shares_out'] = None
        r['_mcap_invalid'] = bad
        print(f"[mcap] {r.get('ticker')}: implausible market cap "
              f"${bad:.3g} (> ${MCAP_MAX_PLAUSIBLE:.0g}) nulled")

    # --- Cross-contaminated share counts ---------------------------------
    # Yahoo assigns the PARENT's common share count to preferred / secondary
    # OTC lines: 35 Fannie/Freddie preferred series carried 5.74B / 3.22B
    # shares on 2026-08-12 (plus 7 Ameren Illinois series), manufacturing
    # $24B-$90B phantom caps that all sat BELOW MCAP_MAX_PLAUSIBLE — only
    # FNMFO's $180T tripped the block above. Signature: SHARES_CLUSTER_MIN+
    # tickers reporting an IDENTICAL share count while their prices diverge
    # beyond SHARES_CLUSTER_PRICE_SPREAD — distinct securities that cannot
    # all own the same count. Genuine multi-listings also share a count but
    # quote within a few percent of each other, so they stay untouched.
    # Rows within SHARES_CLUSTER_NEAR_TOL of a poisoned count are absorbed
    # (Yahoo hands some series a slightly different vintage of the parent
    # count). The primary fix rejects these counts at fetch time
    # (data.yfinance_client._null_uncorroborated_shares); this is the second
    # line for rows built from snapshots cached before that fix.
    by_count = {}
    for r in results:
        so = r.get('shares_out')
        if so:
            by_count.setdefault(float(so), []).append(r)
    poisoned_counts = []
    for so, rows in by_count.items():
        if len(rows) < SHARES_CLUSTER_MIN:
            continue
        prices = [float(r['price']) for r in rows if r.get('price')]
        if (len(prices) >= 2
                and max(prices) > SHARES_CLUSTER_PRICE_SPREAD * min(prices)):
            poisoned_counts.append(so)
    contaminated = []
    for r in results:
        so = r.get('shares_out')
        if so and any(abs(float(so) - v) <= SHARES_CLUSTER_NEAR_TOL * v
                      for v in poisoned_counts):
            contaminated.append(r)
    for r in contaminated:
        r['_shares_contaminated'] = r['shares_out']
        r['shares_out'] = None
        r['mcap'] = None
    if contaminated:
        print(f"[mcap] {len(contaminated)} record(s) carry a cross-"
              f"contaminated share count ({len(poisoned_counts)} cluster(s)) "
              f"— shares/mcap nulled: "
              + ', '.join(sorted(r.get('ticker') or '?' for r in contaminated)))

    # Contaminated rows are excluded from recovery on purpose: the prior
    # snapshot carries the same poisoned count, and (unlike FNMFO) the
    # resulting price x shares sits below MCAP_MAX_PLAUSIBLE, so recovery
    # would resurrect the phantom cap the block above just nulled.
    missing = [r for r in results
               if not r.get('mcap') and not r.get('_shares_contaminated')]
    if missing and prior_rows:
        prior_by_ticker = {r['ticker']: r for r in prior_rows if r.get('ticker')}
        for r in missing:
            prior = prior_by_ticker.get(r.get('ticker'))
            if not prior:
                continue
            # Share counts move slowly, so yesterday's count at today's price
            # is a far better estimate than nothing. Only fall back to the
            # prior mcap wholesale when today's price is unavailable too.
            # A candidate above MCAP_MAX_PLAUSIBLE means the prior snapshot
            # carries the same corruption — refuse it and leave the row
            # missing rather than resurrect the garbage just nulled above.
            shares = r.get('shares_out') or prior.get('shares_out')
            price = r.get('price')
            if (shares and price
                    and float(price) * float(shares) <= MCAP_MAX_PLAUSIBLE):
                r['shares_out'] = shares
                r['mcap'] = float(price) * float(shares)
                r['_mcap_source'] = 'prior_snapshot_shares'
            elif prior.get('mcap') and prior['mcap'] <= MCAP_MAX_PLAUSIBLE:
                r['mcap'] = prior['mcap']
                r['shares_out'] = r.get('shares_out') or prior.get('shares_out')
                r['_mcap_source'] = 'prior_snapshot_mcap'

    # Contaminated rows are deliberate nulls, already reported above — keep
    # them out of the miss-rate alert, which measures fetch-machinery health.
    still_missing = [r for r in results
                     if not r.get('mcap') and not r.get('_shares_contaminated')]
    recovered = sum(1 for r in results if r.get('_mcap_source'))
    miss_pct = (len(still_missing) / len(results)) if results else 0.0

    if recovered:
        print(f"\n[mcap] recovered {recovered} record(s) from the prior "
              f"snapshot (flagged via _mcap_source)")
    if miss_pct > threshold:
        print("\n" + "!" * 70)
        print(f"!! DATA QUALITY WARNING: {len(still_missing)} of {len(results)} "
              f"records ({miss_pct:.1%}) have no market cap.")
        print("!! Baseline is ~0.1%. Every valuation gate for these rows "
              "(P/TBV, FCF Yield,")
        print("!! Shrhldr Yld, MoS, FV Dispersion) scores as FAILED on absent "
              "data, so")
        print("!! their ratings are NOT trustworthy. Check the info backfill "
              "in")
        print("!! data/yfinance_client.py before acting on this run.")
        print("!" * 70)
    elif still_missing:
        print(f"\n[mcap] {len(still_missing)} record(s) without market cap "
              f"({miss_pct:.1%}, within the ~0.1% baseline)")

    return {'recovered': recovered, 'still_missing': len(still_missing),
            'miss_pct': miss_pct, 'alert': miss_pct > threshold,
            'implausible_nulled': len(implausible),
            'contaminated_nulled': len(contaminated)}


class _ModelWarningCounter(logging.Filter):
    """Counts model-layer warnings routed through logging.captureWarnings.

    Feeds the end-of-run quality summary: total warnings, and how many
    flagged a fabricated input (fallback rates, placeholder costs) that
    every downstream valuation silently inherits.
    """

    def __init__(self):
        super().__init__()
        self.total = 0
        self.fabricated = 0

    def filter(self, record):
        self.total += 1
        msg = record.getMessage()
        if 'fabricated' in msg or 'fallback' in msg:
            self.fabricated += 1
        return True


def _parse_run_date(value, parser=None):
    """The run date: ``date.today()``, or a past/present ``YYYY-MM-DD``."""
    if not value:
        return date.today()
    try:
        d = date.fromisoformat(value)
    except ValueError:
        msg = f"--run-date must be YYYY-MM-DD, got {value!r}"
        if parser is None:
            raise ValueError(msg) from None
        parser.error(msg)
    if d > date.today():
        msg = f"--run-date {d} is in the future"
        if parser is None:
            raise ValueError(msg)
        parser.error(msg)
    if d != date.today():
        print(f"Run date {d} (set by --run-date; today is {date.today()})")
    return d


def _run_setup():
    """CLI parsing, provenance recorder, and logging/warning configuration."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', '-i', help='Excel file with tickers in first column')
    parser.add_argument('--validation', '-v',
                        help='Validation Excel (poor performers, same column structure as --input)')
    parser.add_argument('--macro', action='store_true',
                        help='Enable macro-economic overlay (adjusts ERP, growth, sigma based on market regime)')
    parser.add_argument('--prices-dir', default='output/prices',
                        help='Directory of per-ticker Parquet price files for rolling beta, '
                             'realized vol, momentum, and drawdown (default: output/prices)')
    parser.add_argument('--universe', choices=('sp500', 'us'), default='sp500',
                        help='Ticker universe: sp500 (S&P 500 + Dow, ~500 stocks, default) or '
                             'us (all US-listed equities via SEC EDGAR, ~7000-8000 stocks).')
    parser.add_argument('--sec-email', default=os.environ.get('SEC_EMAIL', 'stockanalysis@example.com'),
                        help='Contact email for SEC EDGAR User-Agent (used by --universe us). '
                             'Override via --sec-email or SEC_EMAIL env var.')
    parser.add_argument('--min-spread', type=float, default=None, metavar='FRAC',
                        help='Phase-1 filter: skip tickers where ROIC - WACC < FRAC. '
                             'Use 0 to keep only value-creating businesses (ROIC > WACC). '
                             'Tickers where spread cannot be computed are also skipped. '
                             'Off by default; the nightly run no longer passes it, so '
                             'value-destroying businesses are analysed too.')
    parser.add_argument('--tickers', nargs='+', metavar='TICKER',
                        help='Restrict the universe to exactly these tickers (skips the '
                             'S&P/NYSE/Dow/SEC universe fetch and limits carry-forward to '
                             'them). For smoke tests of the pipeline, not for production runs.')
    parser.add_argument('--mcap-min', type=float, default=0, metavar='DOLLARS',
                        help='Phase-1 filter: skip tickers with market cap below this threshold '
                             '(e.g. 500e6 for $500M). Default 0 = no filter. '
                             'Useful with --universe us to drop shells and micro-caps quickly.')
    parser.add_argument('--yf-delay', type=float, default=YF_REQUEST_DELAY, metavar='SEC',
                        help='Minimum seconds between yfinance requests. Backs '
                             'off automatically on Yahoo soft-throttles. '
                             f'Default {YF_REQUEST_DELAY} (env YF_REQUEST_DELAY).')
    parser.add_argument('--phase1-workers', type=int, default=PHASE1_IO_WORKERS, metavar='N',
                        help='Phase-1 network prefetch threads; 1 disables the '
                             f'prefetch pool. Default {PHASE1_IO_WORKERS}.')
    parser.add_argument('--workers', type=int, default=PHASE2_IO_WORKERS, metavar='N',
                        help='Threads prefetching Phase-2 network data ahead of the (sequential) '
                             f'analysis loop; 1 disables prefetch. Default {PHASE2_IO_WORKERS}.')
    parser.add_argument('--run-date', metavar='YYYY-MM-DD', default=None,
                        help='Date the run is for (default: today). Names every output after it and '
                             'reads carry-forward from the snapshot before it, so a failed session '
                             'can be re-run the next morning without being filed under the wrong day.')
    parser.add_argument('--no-resume', action='store_true',
                        help='Ignore output/.checkpoint/<run date>/ and start the run from scratch '
                             '(by default an interrupted run for the same date and options resumes).')
    parser.add_argument('--no-screen-cache', action='store_true',
                        help='Ignore data/cache/screen_skip.json and fetch every universe ticker '
                             '(the cache skips tickers recently far below --mcap-min or dead).')
    args = parser.parse_args()
    # Every SEC client reads SEC_EMAIL for its User-Agent; export the flag so
    # --sec-email reaches them too, not just the universe fetch.
    os.environ['SEC_EMAIL'] = args.sec_email
    prices_dir = args.prices_dir if os.path.isdir(args.prices_dir) else None
    run_start_date = _parse_run_date(args.run_date, parser)
    _prov = ProvenanceRecorder(run_start_date)

    # Observability: timestamped diagnostics on stderr (report output stays on
    # stdout), model warnings routed through logging, and — critically —
    # RuntimeWarnings forced to 'always'. Python's default once-per-location
    # filter would show a model warning for the first ticker and silently
    # suppress it for the other ~2,000.
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    )
    warnings.simplefilter('always', RuntimeWarning)
    logging.captureWarnings(True)
    _model_warning_counter = _ModelWarningCounter()
    logging.getLogger('py.warnings').addFilter(_model_warning_counter)
    return {'args': args, 'prices_dir': prices_dir,
            'run_start_date': run_start_date, '_prov': _prov,
            '_model_warning_counter': _model_warning_counter}


def _yahoo_startup_gate(probe=probe_yahoo, max_wait_s=None, interval_s=None,
                        sleep=time.sleep, clock=time.monotonic):
    """Wait, bounded, until Yahoo answers one `.info` — True when it does.

    A run that starts into an active rate limit does not recover: the
    2026-09-30 resume began two minutes after the killed attempt, from the
    same egress, and its first ten calls all 429'd — the risk-free rate fell
    to the hardcoded 4.00%, the macro overlay went blank and Phase 1 lost
    every ticker after 2655. Checking once before committing to the night
    costs one request; waiting out a short limit costs minutes.
    """
    max_wait_s = YF_STARTUP_COOLDOWN_SEC if max_wait_s is None else max_wait_s
    interval_s = YF_STARTUP_PROBE_INTERVAL_SEC if interval_s is None else interval_s
    t0 = clock()
    n = 0
    while True:
        n += 1
        try:
            state = probe()
        except Exception as e:
            logger.warning('yahoo startup probe failed: %s', e)
            state = 'error'
        if state == 'ok':
            if n > 1:
                print(f"Yahoo answered after {clock() - t0:.0f}s ({n} probes)")
            return True
        waited = clock() - t0
        if waited + interval_s > max_wait_s:
            return False
        print(f"Yahoo quoteSummary is {state} at startup — waiting {interval_s:.0f}s "
              f"before probe {n + 1} ({max_wait_s - waited:.0f}s of cool-down left)")
        sys.stdout.flush()
        sleep(interval_s)


def _require_yahoo_or_exit():
    """Exit 3 (checkpoint kept) rather than start a run Yahoo will starve.
    run.sh names that exit in status.txt; YF_STARTUP_GATE=0 skips the gate."""
    if os.environ.get('YF_STARTUP_GATE', '1') == '0':
        return
    if _yahoo_startup_gate():
        return
    print("Yahoo is rate-limiting this host and did not recover within "
          f"{YF_STARTUP_COOLDOWN_SEC / 60:.0f} min — not starting a run that would "
          "fabricate its risk-free rate and lose most of the universe. The "
          "checkpoint is kept; re-run after a cool-down. (exit 3)")
    sys.stdout.flush()
    sys.exit(3)


def _run_macro_setup(args, prices_dir, run_date=None):
    """Risk-free rate fetch plus the opt-in macro-economic overlay."""
    # Fetch the risk-free rate (10-yr Treasury yield): ^TNX, then FRED DGS10,
    # then the newest prior snapshot's measured rate, then the hardcoded
    # fallback the run-quality summary flags.
    risk_free_rate = fetch_risk_free_rate(run_date=run_date)
    from data import treasury_rate as _treasury
    risk_free_rate_source = _treasury.last_rate_source or 'live'
    _detail = f", {_treasury.last_rate_detail}" if _treasury.last_rate_detail else ''
    print(f"Risk-free rate: {risk_free_rate:.2%} (10-yr Treasury, "
          f"source={risk_free_rate_source}{_detail})")

    # --- Macro-economic overlay (opt-in via --macro) ---
    macro_regime_result = None
    macro_adj = None
    effective_erp = ERP
    effective_tg_adj = 0.0
    effective_wacc_sigma = MC_WACC_SIGMA
    effective_growth_sigma_mult = 1.0
    effective_exit_mult_adj = 0.0
    effective_growth_weight_shift = 0.0
    sector_signals = {}
    commodity_data = {}
    sector_etf_data = {}
    local_rs = None

    if args.macro:
        try:
            mc_client = MacroClient()
            macro_indicators = mc_client.fetch_macro_indicators()
            macro_regime_result = assess_macro_regime(macro_indicators)
            macro_adj = compute_macro_adjustments(macro_regime_result)
            print_macro_summary(macro_regime_result, macro_adj, base_erp=ERP)

            effective_erp = ERP + macro_adj['erp_adjustment']
            effective_tg_adj = macro_adj['terminal_growth_adjustment']
            effective_wacc_sigma = MC_WACC_SIGMA + macro_adj['wacc_sigma_adjustment']
            effective_growth_sigma_mult = macro_adj['growth_sigma_multiplier']
            effective_exit_mult_adj = macro_adj['exit_mult_adjustment']
            effective_growth_weight_shift = macro_adj['growth_weight_shift']

            # Sector headwind/tailwind analysis
            sector_etf_data = mc_client.fetch_sector_data()
            local_rs = None
            if prices_dir:
                try:
                    local_rs = compute_sector_rs_from_local(prices_dir)
                except Exception as _rs_exc:
                    print(f"  Sector RS from local prices failed ({_rs_exc}), skipping.")
            sector_signals = generate_sector_signals(sector_etf_data, macro_regime_result, local_rs=local_rs)
            # Commodity & cross-sector data for stock-level narrative
            commodity_data = mc_client.fetch_commodity_data()
        except Exception as e:
            print(f"  Macro overlay failed ({e}), proceeding with defaults.")
    return {'risk_free_rate': risk_free_rate,
            'risk_free_rate_source': risk_free_rate_source,
            'macro_regime_result': macro_regime_result,
            'macro_adj': macro_adj,
            'effective_erp': effective_erp,
            'effective_tg_adj': effective_tg_adj,
            'effective_wacc_sigma': effective_wacc_sigma,
            'effective_growth_sigma_mult': effective_growth_sigma_mult,
            'effective_exit_mult_adj': effective_exit_mult_adj,
            'effective_growth_weight_shift': effective_growth_weight_shift,
            'sector_signals': sector_signals,
            'commodity_data': commodity_data,
            'sector_etf_data': sector_etf_data,
            'local_rs': local_rs}


def _run_build_universe(args):
    """Assemble the ticker universe plus Morningstar P/FV and source-group maps."""
    ms_pfv_data = {}  # Morningstar Price/Fair Value ratios (if input file has them)
    ticker_source = {}  # ticker -> 'quality' | 'poor'

    def _load_pfv_from_xlsx(path, pfv_dict):
        """Extract tickers and P/FV ratios from a Morningstar-format xlsx."""
        import openpyxl as _ox
        wb = _ox.load_workbook(path)
        ws = wb[wb.sheetnames[0]]
        tickers = sorted(set(
            str(ws.cell(r, 1).value).strip()
            for r in range(2, ws.max_row + 1)
            if ws.cell(r, 1).value
        ))
        headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
        pfv_col = None
        for ci, h in enumerate(headers):
            if h and 'Price/Fair Value' in str(h):
                pfv_col = ci + 1
                break
        n_pfv = 0
        if pfv_col:
            for r in range(2, ws.max_row + 1):
                tk = ws.cell(r, 1).value
                pfv = ws.cell(r, pfv_col).value
                if tk and pfv and isinstance(pfv, (int, float)) and pfv > 0:
                    pfv_dict[str(tk).strip()] = pfv
                    n_pfv += 1
        return tickers, n_pfv

    if getattr(args, 'tickers', None):
        # Smoke-test mode: exactly the tickers given, no universe fetch.
        all_tickers = sorted({t.strip().upper() for t in args.tickers if t.strip()})
        print(f"Universe restricted by --tickers: {len(all_tickers)} ticker(s)")
    else:
        # Always start with the full SP500/NYSE/DOW universe
        sp500 = set(get_sp500_tickers())
        nyse = set(get_nyse_tickers())
        dow = set(get_dow_tickers())
        all_tickers = sorted(sp500 | nyse | dow)

    # Optional broader universe from SEC EDGAR (--universe us)
    if args.universe == 'us' and not getattr(args, 'tickers', None):
        from data.us_listings import fetch_us_listed_tickers
        print(f"Fetching US-listed universe from SEC EDGAR (User-Agent: {args.sec_email})...")
        us_tickers = fetch_us_listed_tickers(email=args.sec_email)
        before = len(all_tickers)
        all_tickers = sorted(set(all_tickers) | set(us_tickers))
        print(f"  US-listed: {len(us_tickers):,} tickers; universe expanded {before} -> {len(all_tickers):,}")

    for t in all_tickers:
        ticker_source[t] = 'quality'

    if args.input:
        # Merge input file tickers + P/FV data on top of the universe
        input_tickers, n_pfv = _load_pfv_from_xlsx(args.input, ms_pfv_data)
        existing = set(all_tickers)
        extra = [t for t in input_tickers if t not in existing]
        all_tickers = all_tickers + extra
        for t in extra:
            ticker_source[t] = 'quality'
        if n_pfv:
            print(f"Universe: {len(existing)} tickers + {len(extra)} extra from input "
                  f"+ {n_pfv} MS Price/FV ratios from {args.input}")
        else:
            print(f"Universe: {len(existing)} tickers + {len(extra)} extra from input "
                  f"(no Price/Fair Value column found in {args.input})")

    if args.validation:
        val_tickers, val_n_pfv = _load_pfv_from_xlsx(args.validation, ms_pfv_data)
        for t in val_tickers:
            ticker_source[t] = 'poor'
        existing = set(all_tickers)
        all_tickers = all_tickers + [t for t in val_tickers if t not in existing]
        print(f"Loaded {len(val_tickers)} validation tickers + {val_n_pfv} P/FV from {args.validation} "
              f"(combined universe: {len(all_tickers)} tickers, {len(ms_pfv_data)} total P/FV)")
    return {'ms_pfv_data': ms_pfv_data, 'ticker_source': ticker_source,
            'all_tickers': all_tickers}


def _load_issuer_map():
    """SEC's ticker -> CIK/exchange map (data/us_listings.fetch_issuer_map).

    ``ISSUER_COLLAPSE=0`` turns the one-row-per-issuer step off; any failure
    leaves the universe as it was rather than failing the run.
    """
    if os.environ.get('ISSUER_COLLAPSE', '1') == '0':
        return {}
    try:
        from data.us_listings import fetch_issuer_map
        return fetch_issuer_map(email=_sec_email())
    except Exception as e:
        logger.warning("issuer map unavailable (%s); duplicate listings "
                       "will not be collapsed", e)
        return {}


def _sec_email():
    """Contact address for SEC EDGAR's required User-Agent."""
    return os.environ.get('SEC_EMAIL', 'stockanalysis@example.com')


def _run_build_clients(run_start_date, yf_delay=YF_REQUEST_DELAY,
                       prices_dir=None):
    """Construct the Phase-1 data clients (yfinance, Tiingo, SEC EDGAR).

    *prices_dir* is the run's --prices-dir. Without it the client keeps its
    own "output/prices" default, so a run pointed at another directory read
    from that one but wrote its price write-throughs back to the default —
    seeding stubs in a tree nothing was reading.
    """
    yf_client = YFinanceClient(run_date=run_start_date, request_delay=yf_delay,
                               delay_max=YF_REQUEST_DELAY_MAX,
                               penalty=YF_THROTTLE_PENALTY,
                               relax_step=YF_THROTTLE_RELAX,
                               rate_limit_pause=YF_RATE_LIMIT_PAUSE,
                               rate_limit_pause_max=YF_RATE_LIMIT_PAUSE_MAX,
                               rate_limit_budget=YF_RATE_LIMIT_BUDGET,
                               rate_limit_probe_interval=YF_RATE_LIMIT_PROBE_INTERVAL,
                               **({'prices_dir': prices_dir} if prices_dir else {}))
    print(f"yfinance throttle: {yf_delay}s minimum interval "
          f"(backs off to {YF_REQUEST_DELAY_MAX}s on soft throttles; "
          f"HTTP 429 pauses {YF_RATE_LIMIT_PAUSE:.0f}s doubling to "
          f"{YF_RATE_LIMIT_PAUSE_MAX:.0f}s, breaker opens after "
          f"{YF_RATE_LIMIT_BUDGET / 60:.0f} min of pausing)")

    # Tiingo client initialized here so it's available for Phase 1 beta calculation
    tiingo_client = TiingoClient(request_delay=0.5)
    if tiingo_client.available:
        print('Tiingo API configured — using as primary news source.')
    else:
        print('Tiingo API not configured (set TIINGO_API_KEY) — falling back to yfinance/Google RSS.')

    # SEC EDGAR clients initialized here (rather than at Phase-2 setup) so the
    # SECXBRLClient is available as a Phase-1 fallback when yfinance returns
    # an empty payload (Yahoo soft-throttle). The CIK-map load is idempotent.
    # One throttle for every SEC client: EDGAR's 10 req/s limit is per
    # requester, not per endpoint, and four 1s-per-client throttles left
    # Phase 2 idle most of each ticker.
    sec_throttle = Throttle(SEC_MIN_INTERVAL)
    sec_client = SECLegalClient(email=_sec_email(), throttle=sec_throttle)
    sec_client._load_cik_map()
    sec_xbrl_client = SECXBRLClient(
        cik_map=sec_client._cik_map,
        name_map=sec_client._name_map,
        email=_sec_email(),
        throttle=sec_throttle,
        facts_cache=True,
        cik_predecessors=SEC_CIK_PREDECESSORS,
    )
    # Evict the cached companyfacts of filers who have filed since the last
    # run, so this run re-downloads those and only those. Fails soft: without
    # it the cache serves slightly staler facts, it never blocks the run.
    _sweep = sec_xbrl_client.refresh_stale_facts()
    if _sweep.get('invalidated'):
        print(f"SEC facts cache: {_sweep['invalidated']} blob(s) evicted "
              f"({_sweep.get('filers', 0)} filer(s) filed since the last sweep)")
    return {'yf_client': yf_client, 'tiingo_client': tiingo_client,
            'sec_client': sec_client, 'sec_xbrl_client': sec_xbrl_client}


# Identity fields a ticker keeps from the prior snapshot when Yahoo's .info
# stays empty through the end-of-pass retry (see fill_identity_from_prior).
PRIOR_IDENTITY_KEYS = ('company_name', 'sector', 'industry', 'country')


def fill_identity_from_prior(info, prior_row):
    """Fill an empty .info's identity from the ticker's prior snapshot row.

    When Yahoo throttles the quoteSummary endpoint for a whole window of the
    run (2026-09-25: 1,548 tickers) and the end-of-pass retry still finds it
    empty, a US filer proceeds on SEC statements alone. Without identity it
    loses its sector — which drives the sector medians, the profit-pool
    shares and the bank branch of the models — and its name. Sector,
    industry, country and name change so rarely that yesterday's values are
    a far better answer than blanks; price is NOT carried (it is the one
    field that must be observed). Mutates *info*; returns the keys filled,
    for the row's ``_identity_source`` provenance.
    """
    if not prior_row:
        return []
    filled = []
    name = prior_row.get('company_name')
    if name and not (info.get('shortName') or info.get('longName')):
        info['shortName'] = name
        filled.append('company_name')
    for k in ('sector', 'industry', 'country'):
        if prior_row.get(k) and not info.get(k):
            info[k] = prior_row[k]
            filled.append(k)
    return filled


def _load_carry_forward_rows(prior_date, prior_path):
    """Rows of the most recent prior snapshot for the carry-forward set, the
    market-cap integrity guard and the identity fill, which together need
    ``ticker``, ``shares_out``, ``mcap`` and ``PRIOR_IDENTITY_KEYS``, plus
    ``debt_replaced`` for the run-quality summary. Reads those columns from the DuckDB
    snapshot store when it holds that date (milliseconds) instead of parsing
    the ~66 MB JSON; falls back to the file otherwise."""
    try:
        store = SnapshotStore.for_results_dir(os.path.dirname(prior_path) or 'output')
        if store is not None:
            with store:
                if store.has_date(prior_date):
                    rows = store.rows(prior_date, ['ticker', 'shares_out', 'mcap', 'debt_replaced',
                                                   *PRIOR_IDENTITY_KEYS])
                    print(f"Carry-forward: read {len(rows)} prior rows from snapshot store")
                    return rows
    except Exception as e:
        logger.warning("snapshot store read failed for %s (%s); parsing JSON",
                       prior_date, e)
    # read_snapshot handles the gzipped archive form too — the cloud routine
    # stages yesterday straight from data/snapshots as results_<date>.json.gz.
    prior = read_snapshot(prior_path)
    return prior.get('results', prior) if isinstance(prior, dict) else prior


def lost_sec_tickers(prior_rows, cik_map):
    """Tickers that had SEC XBRL data in *prior_rows* but are no longer in
    SEC's ticker map (e.g. LEG on 2026-09-09, XOM's successor-CIK swap).
    Without the map entry the run silently degrades them to yfinance-only.
    An empty/None map means the map load failed, so nothing is reported."""
    if not cik_map:
        return []
    return sorted({r['ticker'] for r in prior_rows
                   if isinstance(r, dict) and r.get('ticker')
                   and str(r.get('data_source') or '').startswith('sec_xbrl')
                   and r['ticker'] not in cik_map})


def _check_lost_sec_tickers(run_date, cik_map, results_dir='output'):
    """Warn for every prior-snapshot SEC ticker missing from *cik_map*.
    Informational: any failure logs and returns []."""
    try:
        prior = prior_snapshot_file(results_dir, run_date)
        if not prior or not cik_map:
            return []
        prior_date, prior_path = prior
        rows = None
        store = SnapshotStore.for_results_dir(os.path.dirname(prior_path) or results_dir)
        if store is not None:
            with store:
                if store.has_date(prior_date):
                    rows = store.rows(prior_date, ['ticker', 'data_source'])
        if rows is None:
            data = read_snapshot(prior_path)
            rows = data.get('results', data) if isinstance(data, dict) else data
        lost = lost_sec_tickers(rows, cik_map)
    except Exception as e:
        logger.warning('lost-SEC check failed (%s); skipping', e)
        return []
    for tk in lost:
        logger.warning('%s: dropped from SEC ticker map (had SEC data on %s)',
                       tk, prior_date)
    return lost


def _run_phase1_screen(args, _prov, all_tickers, ticker_source, yf_client,
                       tiingo_client, sec_xbrl_client, risk_free_rate,
                       effective_erp, checkpoint=None, prices_dir=None,
                       phase1_workers=1):
    """Phase 1: screen the full universe, caching fundamentals for Phase 2."""
    # -----------------------------------------------------------------------
    # Phase 1: Collect data for full universe (no ROIC > WACC pre-filter)
    # -----------------------------------------------------------------------
    _skip_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'skip_tickers.txt')
    _skip_set = set()
    try:
        with open(_skip_path, encoding='utf-8') as _sf:
            for _line in _sf:
                _t = _line.split('#')[0].strip().upper()
                if _t:
                    _skip_set.add(_t)
        if _skip_set:
            print(f"Skipping {len(_skip_set)} ticker(s) from skip_tickers.txt: {', '.join(sorted(_skip_set))}")
    except FileNotFoundError:
        pass

    # Tickers that appeared in the most recent prior run bypass the mcap/spread
    # Phase-1 filters so that previously-scored stocks are always re-evaluated.
    # This maintains backtest continuity even when a stock dips marginally below
    # a filter threshold due to data fluctuation.
    _carry_set = set()
    # Prior rows are retained (not just their tickers) so the market-cap
    # integrity guard further down can fall back to yesterday's share count.
    _carry_prior_rows = []
    try:
        # The newest snapshot strictly BEFORE the run date: a re-run of a past
        # session (--run-date) or a same-day re-run must not carry forward
        # from its own, or a later, snapshot.
        _prior = prior_snapshot_file('output', yf_client.run_date or date.today())
        if _prior:
            _prior_date, _prior_path = _prior
            _prior_rows = _load_carry_forward_rows(_prior_date, _prior_path)
            _carry_prior_rows = _prior_rows
            _carry_set = {r['ticker'] for r in _prior_rows if r.get('ticker')} - _skip_set
            if getattr(args, 'tickers', None):
                # --tickers is a smoke test: never let carry-forward re-grow
                # the universe to yesterday's ~2,300 names.
                _carry_set &= set(all_tickers)
            _stopped = _drop_stopped_carry_forwards(
                _carry_set, prices_dir, yf_client.run_date or date.today(), _prov)
            if _stopped:
                _carry_set -= _stopped
                all_tickers = [t for t in all_tickers if t not in _stopped]
            # No company is ever dropped: one that an earlier night lost but
            # that still trades is analysed again (data/kept_companies.py).
            if not getattr(args, 'tickers', None):
                _back = _reentry_carry_forwards(
                    _prior_path, _prior_rows, prices_dir,
                    yf_client.run_date or date.today(), _prov) - _skip_set
                _carry_set |= _back
            print(f"Carry-forward: {len(_carry_set)} ticker(s) from {os.path.basename(_prior_path)} "
                  f"will bypass Phase-1 filters")
            # Also ensure carry-forward tickers are in the universe (they may
            # have been excluded by the --universe sp500 scope or the SEC list).
            _existing = set(all_tickers)
            _extra_carried = [t for t in sorted(_carry_set) if t not in _existing]
            if _extra_carried:
                all_tickers = all_tickers + _extra_carried
                for _t in _extra_carried:
                    ticker_source[_t] = 'quality'
                print(f"  Added {len(_extra_carried)} carry-forward ticker(s) not already in universe")
    except Exception as _ce:
        print(f"[warn] carry-forward load failed: {_ce}")

    _skip_cache = None if args.no_screen_cache else ScreenSkipCache(today=yf_client.run_date)
    if _skip_cache is not None and len(_skip_cache):
        print(f"Screen skip cache: {len(_skip_cache)} ticker(s) remembered as "
              f"below the mcap floor or dead (--no-screen-cache to re-fetch all)")
    _cache_skipped = 0
    _ckpt_skipped = 0
    if checkpoint is not None and checkpoint.counts()['screened_out']:
        print(f"Resuming: {checkpoint.counts()['screened_out']} ticker(s) already screened out "
              f"earlier for this run date will be skipped without a fetch")

    print(f"Processing {len(all_tickers)} tickers (full universe)...")
    _universe_n = len(all_tickers)
    # Fetch-failure retry: when BOTH sources return nothing, the cause is
    # usually a transient outage window, not the ticker (2026-08-18 dropped
    # DE/DECK/DELL/DEO/DG in one contiguous alphabetical block this way).
    # Such tickers are re-queued once at the end of the pass — by the time
    # the queue drains, hours have passed and the outage has cleared.
    # Neither client caches these failures (EmptyYahooResponseError is
    # raised before the yfinance cache write; the SEC client deliberately
    # skips caching request failures other than a permanent 404), so the
    # retry re-fetches for real.
    _fetch_retry_queued = set()
    _fetch_retry_failed = set()
    _yf_throttled = set()          # raised EmptyYahooResponseError at least once
    _yf_rate_limited = set()       # ... and it was the explicit HTTP 429 form
    _yf_still_empty = set()        # yfinance empty on the end-of-pass retry too
    _identity_filled = set()       # SEC-only rows given the prior snapshot's identity
    _prior_identity = {r.get('ticker'): r for r in (_carry_prior_rows or []) if r.get('ticker')}
    qualifying = []
    screen_cache = {}
    screen_outcomes = {'quality': {'total': 0, 'passed': 0},
                       'poor': {'total': 0, 'passed': 0}}
    # Per-leg wall clock, so a slow screen can be attributed rather than
    # guessed at. Summed per ticker and reported after the phase.
    _legs = collections.Counter()
    _leg_counts = collections.Counter()
    _phase_t0 = time.perf_counter()
    _hb_t0 = _phase_t0

    # The market leg of every beta regression, loaded once. SPY is in the
    # nightly run's BENCHMARKS, so its parquet is refreshed alongside the
    # rest; without it no ticker can use the local path, because a local
    # stock series is never regressed against a fetched market series.
    _run_day = yf_client.run_date or date.today()
    _spy_local = _fresh_local_prices('SPY', prices_dir, _run_day)
    if _spy_local is not None:
        print(f"Phase 1: beta from local prices where fresh "
              f"(SPY parquet has {len(_spy_local)} bars through "
              f"{_spy_local.index[-1].date()})")
    elif prices_dir:
        print("Phase 1: no fresh local SPY parquet — beta history comes from "
              "the network for every ticker")

    # ------------------------------------------------------------------
    # Network prefetch. The pool only WARMS CACHES: every decision, print,
    # counter, checkpoint write and skip-cache mutation stays in the
    # sequential loop below, in all_tickers order. The only observable
    # difference is that a ticker's bytes arrived a few seconds earlier.
    # ------------------------------------------------------------------
    def _prefetch_skip(t):
        """True when the loop will skip *t* without fetching anything.

        Mirrors the loop's three skip checks and is strictly read-only —
        ScreenSkipCache.skip_reason is a pure lookup. Kept in sync by
        tests/test_phase1_prefetch.py, which asserts the pool never fetches
        a ticker the loop skips.
        """
        if t in _skip_set:
            return True
        if checkpoint is not None and checkpoint.screened_out(t):
            return True
        if _skip_cache is not None and t not in _carry_set:
            if _skip_cache.skip_reason(t, args.mcap_min):
                return True
        return False

    _prefetch_empty = set()     # tickers Yahoo soft-throttled in the pool
    # Tickers whose 5y history the pool pulled over the network. fetch_history
    # write-throughs land a parquet, so by the time the loop reaches such a
    # ticker _fresh_local_prices() finds a file and the beta would be counted
    # as local — overstating parquet coverage (4,412 vs a true ~2,470 on
    # 2026-09-22). The data is the same either way; only the attribution was
    # wrong, so record provenance here rather than inferring it from disk.
    _prefetched_history = set()
    _throttle_alarm = threading.Event()

    def _prefetch(t):
        """Warm the caches the loop is about to read. Never raises."""
        try:
            data = yf_client.fetch_financials(t)
        except EmptyYahooResponseError as _e:
            # Record it: without this the loop re-fetches and pays a second
            # round trip in exactly the window Yahoo is already unhappy.
            _prefetch_empty.add(t)
            if isinstance(_e, YahooRateLimitError):
                _yf_rate_limited.add(t)
            return
        except Exception:
            return          # the loop retries for real
        # Mirror the loop's early mcap bail: a ticker that will be dropped on
        # market cap must not cost a SEC fetch or a price history.
        if args.mcap_min and t not in _carry_set:
            if ((data.get('info') or {}).get('marketCap') or 0) < args.mcap_min:
                return
        if t in sec_xbrl_client._cik_map:
            try:
                sec_xbrl_client.fetch_company_facts(t)
            except Exception:
                pass
        if _spy_local is None or _fresh_local_prices(t, prices_dir, _run_day) is None:
            try:
                yf_client.fetch_history(t, period='5y')
                _prefetched_history.add(t)
            except Exception:
                pass

    def _check_throttle_alarm():
        """Trip once Yahoo's soft-throttle rate gets dangerous."""
        if _throttle_alarm.is_set():
            return
        if getattr(yf_client, 'rate_limited_out', False):
            # The breaker is open: every fetch fails without a request, so
            # the pool would only queue up short-circuits ahead of the loop.
            _throttle_alarm.set()
            print("  [!] Phase 1: yfinance rate-limit breaker is open — "
                  "prefetch disabled for the rest of the phase")
            sys.stdout.flush()
            return
        st = getattr(yf_client, 'stats', None) or {}
        calls = st.get('calls', 0)
        if calls < PHASE1_EMPTY_ALARM_MIN_CALLS:
            return
        if st.get('empty_attempts', 0) / max(calls, 1) > PHASE1_EMPTY_RATE_ALARM:
            _throttle_alarm.set()
            print(f"  [!] Phase 1: yfinance empty-response rate "
                  f"{st['empty_attempts']}/{calls} over the alarm threshold — "
                  f"prefetch disabled for the rest of the phase")
            sys.stdout.flush()

    _pool = None
    _pending = {}
    _submitted = 0
    _window = max(1, phase1_workers) * PHASE1_PREFETCH_WINDOW_MULT
    if phase1_workers and phase1_workers > 1:
        _pool = ThreadPoolExecutor(max_workers=phase1_workers,
                                   thread_name_prefix='phase1-io')
        print(f"Phase 1: prefetching network data with {phase1_workers} "
              f"worker thread(s), look-ahead window {_window}")

    for i, ticker in enumerate(all_tickers, 1):
        if i == _universe_n + 1 and getattr(yf_client, 'rate_limited_out', False):
            # The retry pass starts here: every ticker from this point is one
            # Yahoo already failed. Running it while the breaker is open
            # spends the second chance on short-circuits (the 2026-09-30
            # re-run: 1,130 re-queued, 0 recovered, in under a minute), so
            # wait for the next probe window once; the first retry is then
            # the probe, and a success closes the breaker for the rest.
            _w = yf_client.wait_for_probe() if hasattr(yf_client, 'wait_for_probe') else 0.0
            print(f"  Retry pass: rate-limit breaker is open — waited {_w:.0f}s for a probe window")
            sys.stdout.flush()
        # Keep the window full. Runs before the skip checks so skipped
        # tickers do not stall the pipeline, and re-reads len(all_tickers)
        # each pass so the fetch-failure requeue is picked up naturally.
        if _pool is not None and not _throttle_alarm.is_set():
            _check_throttle_alarm()
            while (_submitted < len(all_tickers)
                   and _submitted < i - 1 + _window
                   and not _throttle_alarm.is_set()):
                _t_sub = all_tickers[_submitted]
                _submitted += 1
                if _t_sub in _pending or _prefetch_skip(_t_sub):
                    continue
                _pending[_t_sub] = _pool.submit(_prefetch, _t_sub)
        # Progress heartbeat: a 3-5h phase writing one line per ticker is
        # unreadable live, and until now nothing reported a rate.
        if i % 250 == 0:
            _now = time.perf_counter()
            _rate = 250 / (_now - _hb_t0) if _now > _hb_t0 else 0
            _hb_t0 = _now
            print(f"  ... [{i}/{len(all_tickers)}] {_rate:.2f} tickers/s, "
                  f"{(_now - _phase_t0) / 60:.1f} min elapsed, "
                  f"{len(qualifying)} qualifying")
            sys.stdout.flush()
        if ticker in _skip_set:
            print(f"  [{i}/{len(all_tickers)}] {ticker} - SKIP (skip_tickers.txt)")
            sys.stdout.flush()
            continue
        _grp = ticker_source.get(ticker, 'quality')
        screen_outcomes[_grp]['total'] += 1
        _carried = ticker in _carry_set
        if checkpoint is not None and checkpoint.screened_out(ticker):
            _ckpt_skipped += 1
            print(f"  [{i}/{len(all_tickers)}] {ticker} - SKIP screened out earlier this run (checkpoint)")
            sys.stdout.flush()
            continue
        # Checkpoint outcome of this attempt: stays None for a deliberate
        # screen-out, which is the only outcome recorded (errors retry on a
        # resume; qualifiers must be re-fetched for Phase 2 anyway).
        _ckpt_outcome = None
        if _skip_cache is not None and not _carried:
            _reason = _skip_cache.skip_reason(ticker, args.mcap_min)
            if _reason:
                _cache_skipped += 1
                print(f"  [{i}/{len(all_tickers)}] {ticker} - SKIP {_reason}")
                sys.stdout.flush()
                continue
        try:
            # ----------------------------------------------------------------
            # Fundamentals fetch — SEC XBRL is the primary source for the
            # financial statements (authoritative, direct from filings);
            # yfinance is the primary source for market-data `info` (market
            # cap, beta, current price, dividends) and analyst series.
            # Merge them so downstream code (CAPM, market-cap-weighted WACC,
            # mcap filter) keeps working unchanged.
            #
            # Source tags written to screen_cache for audit / later gating:
            #   'sec_xbrl+yfinance'  XBRL statements + yfinance info (US filer)
            #   'yfinance'           yfinance both (foreign / OTC, no CIK)
            #   'sec_xbrl'           XBRL only (yfinance throttled for a US filer)
            # ----------------------------------------------------------------
            _t = time.perf_counter()
            _fut = _pending.pop(ticker, None)
            if _fut is not None:
                _fut.result()          # _prefetch never raises
            try:
                if ticker in _prefetch_empty:
                    # Yahoo soft-throttled this one in the pool. Consume the
                    # marker (a requeued retry must fetch for real) and take
                    # the same path the direct call would have taken.
                    _prefetch_empty.discard(ticker)
                    yf_data = None
                    _yf_throttled.add(ticker)
                else:
                    yf_data = yf_client.fetch_financials(ticker)
            except EmptyYahooResponseError as _e:
                yf_data = None
                _yf_throttled.add(ticker)
                if isinstance(_e, YahooRateLimitError):
                    _yf_rate_limited.add(ticker)
            finally:
                _legs['yf_fetch'] += time.perf_counter() - _t
                _leg_counts['yf_fetch'] += 1

            # Yahoo failed (throttled, or empty) on the first attempt: re-queue
            # at the end of the pass BEFORE falling back to SEC-only data. The
            # cause is usually an outage window (2026-09-25 lost .info for a
            # contiguous BIPH..MYRG block), and by the time the queue drains
            # it has cleared. This used to happen only when SEC had nothing
            # either — never for a US filer, which went straight to a row with
            # no price, sector or name. The companyfacts blob is cached, so
            # the retry costs one Yahoo call, not a second SEC fetch.
            if yf_data is None and ticker in _fetch_retry_queued:
                _yf_still_empty.add(ticker)
            if yf_data is None and ticker not in _fetch_retry_queued:
                _fetch_retry_queued.add(ticker)
                _ckpt_outcome = 'requeued'
                all_tickers.append(ticker)
                screen_outcomes[_grp]['total'] -= 1
                _why = ('rate-limited (HTTP 429)' if ticker in _yf_rate_limited
                        else 'empty (likely throttled)')
                print(f"  [{i}/{len(all_tickers)}] {ticker} - "
                      f"yfinance {_why} — re-queued for retry")
                sys.stdout.flush()
                continue

            # Early mcap bail before paying the XBRL fetch cost. For ~6K
            # micro-caps the mcap filter will drop the ticker anyway —
            # no point spending 1 second on a SEC fetch we'll discard.
            # Carry-forwards bypass the mcap filter, so they still proceed.
            if (yf_data is not None and args.mcap_min and not _carried):
                _early_mcap = (yf_data.get('info') or {}).get('marketCap') or 0
                if _early_mcap < args.mcap_min:
                    _leg_counts['early_mcap_bail'] += 1
                    if _skip_cache is not None:
                        _skip_cache.record_mcap(ticker, _early_mcap)
                    print(f"  [{i}/{len(all_tickers)}] {ticker} - "
                          f"SKIP mcap ${_early_mcap/1e6:.0f}M < "
                          f"${args.mcap_min/1e6:.0f}M floor")
                    sys.stdout.flush()
                    continue

            xbrl_data = None
            sec_prov = None
            _xbrl_attempted = ticker in sec_xbrl_client._cik_map
            if _xbrl_attempted:
                _t = time.perf_counter()
                _leg_counts['xbrl'] += 1
                try:
                    # No year_limit: use all available XBRL history (10-16
                    # years). Through-cycle ROIC is the right input for a
                    # DCF / value pipeline with a long terminal-value horizon.
                    xbrl_data = sec_xbrl_client.build_yfinance_shape(ticker)
                except Exception as e:
                    logger.warning(f"SEC XBRL: build_yfinance_shape failed for {ticker}: {e}; falling back to yfinance statements")
                    xbrl_data = None  # network hiccup — fall through
                if xbrl_data is not None:
                    # Filing metadata must be read here: Phase 2 evicts the
                    # companyfacts blob from the client's memory cache.
                    sec_prov = sec_xbrl_client.get_filing_provenance(ticker)
                _legs['xbrl'] += time.perf_counter() - _t

            if xbrl_data is not None and yf_data is not None:
                _bs, _info_debt = _drop_wrong_zero_debt(xbrl_data, _info_with_annual_debt(
                    yf_data.get('info'), yf_data.get('balance_sheet'),
                    xbrl_data['balance_sheet'], xbrl_data.get('fy_ends')))
                _bs, _info_debt = _drop_partial_debt(xbrl_data, _bs, _info_debt)
                yf_data = {
                    'balance_sheet':    _bs,
                    'income_statement': xbrl_data['income_statement'],
                    'cash_flow':        xbrl_data['cash_flow'],
                    'info':             _info_debt,
                    'growth_estimates': yf_data.get('growth_estimates'),
                    'earnings_history': yf_data.get('earnings_history'),
                    # The currency the frames were translated from (USD for a
                    # filer tagging in dollars, whatever financialCurrency
                    # says); _value_at_spot rebases on it.
                    'reporting_currency': xbrl_data.get('reporting_currency'),
                }
                _data_source = 'sec_xbrl+yfinance'
            elif xbrl_data is not None:
                # yfinance still empty for a US filer after the end-of-pass
                # retry — XBRL-only path. info is sparse → CAPM falls to
                # buildup, WACC uses book equity. Identity comes from the
                # prior snapshot so the row keeps its sector and name.
                yf_data = xbrl_data
                _data_source = 'sec_xbrl'
                _prov.record_event('source_fallback', ticker, 'yfinance',
                                   {'from': 'yfinance', 'to': 'sec_xbrl',
                                    'reason': 'yfinance empty for US filer'})
                _info = yf_data.setdefault('info', {}) if isinstance(yf_data, dict) else {}
                _filled = fill_identity_from_prior(_info, _prior_identity.get(ticker))
                if _filled:
                    _identity_filled.add(ticker)
                    _prov.record_event('source_fallback', ticker, 'identity',
                                       {'from': 'yfinance', 'to': 'prior_snapshot',
                                        'fields': _filled})
            elif yf_data is not None:
                # No CIK (foreign / OTC) — yfinance is the only source.
                _data_source = 'yfinance'
                if _xbrl_attempted:
                    # Distinguish a failed SEC fetch from a successful fetch
                    # whose facts couldn't build usable statements (SPACs,
                    # thin filers): fetch_company_facts caches the blob iff
                    # the request succeeded.
                    _fb_reason = ('insufficient XBRL data'
                                  if sec_xbrl_client._cache.get(ticker) is not None
                                  else 'sec_xbrl fetch failed')
                    _prov.record_event('source_fallback', ticker, 'sec_xbrl',
                                       {'from': 'sec_xbrl', 'to': 'yfinance',
                                        'reason': _fb_reason})
            else:
                # Only reachable on the retry: the first attempt re-queued
                # above whenever yfinance came back empty.
                _fetch_retry_failed.add(ticker)
                # A throttled response says nothing about the ticker, so it
                # must not land in the skip cache as dead for 2-4 weeks —
                # during a long outage that would silently drop a whole
                # alphabetical block from the next nights' screens.
                if _skip_cache is not None and ticker not in _yf_throttled:
                    _skip_cache.record_dead(ticker)
                print(f"  [{i}/{len(all_tickers)}] {ticker} - "
                      "error: yfinance empty AND no SEC XBRL coverage "
                      "(retry also failed)")
                sys.stdout.flush()
                continue

            if _skip_cache is not None:
                _skip_cache.forget(ticker)
            _prov.record_source(ticker, 'statements', _data_source, sec=sec_prov)
            _prov.record_source(
                ticker, 'market_data',
                'sec_xbrl' if _data_source == 'sec_xbrl' else 'yfinance')

            # FX normalization — convert local-currency financials + price/
            # mcap to USD before any model runs. Skips USD-reporting tickers
            # automatically; logs a warning flag on the row if the rate
            # lookup fails so we can audit divergent valuations later.
            # Statements from SEC XBRL are already USD — don't convert them
            # again even if yfinance reports a foreign financialCurrency.
            _stmts_usd = _data_source in ('sec_xbrl', 'sec_xbrl+yfinance')
            _t = time.perf_counter()
            yf_data, fx_meta = _convert_financials_to_usd(
                yf_data, statements_are_usd=_stmts_usd, as_of=_run_day)
            yf_data, fx_meta = _value_at_spot(yf_data, fx_meta, _data_source, _run_day)
            _legs['fx'] += time.perf_counter() - _t
            _prov.record_source(ticker, 'fx', 'fx_store',
                                converted=fx_meta.get('fx_converted', False))
            if fx_meta.get('fx_fetch_failed'):
                _prov.record_event('fx_fetch_failed', ticker, 'fx_store',
                                   {'currency_financial': fx_meta.get('currency_financial')})

            info = yf_data.get('info') or {}
            sector = info.get('sector', '')

            _t = time.perf_counter()
            roic_data = calculate_roic(yf_data)
            _legs['roic'] += time.perf_counter() - _t

            # The second yfinance round trip of the phase (5y history for the
            # beta regression) unless the local parquet can serve it.
            _px_local = (_fresh_local_prices(ticker, prices_dir, _run_day)
                         if _spy_local is not None else None)
            # Attribute by where the data came from THIS run, not by whether
            # a parquet happens to exist now (the pool may have just written
            # one). Reading it from that file is still correct and identical.
            _leg_counts['beta_from_local'
                        if (_px_local is not None
                            and ticker not in _prefetched_history)
                        else 'beta_from_network'] += 1
            _t = time.perf_counter()
            cost_of_equity, re_method, beta_diag = select_cost_of_equity(
                yf_data, risk_free_rate, yf_client, ticker, erp=effective_erp,
                tiingo_client=tiingo_client,
                local_prices=_px_local,
                local_market_prices=_spy_local if _px_local is not None else None)
            _legs['cost_of_equity'] += time.perf_counter() - _t
            _leg_counts['cost_of_equity'] += 1
            _prov.record_source(ticker, 'beta', re_method)
            if re_method != 'capm':
                # Anything but the locally regressed beta is a fallback:
                # Yahoo's unvetted beta, GGM, or the build-up.
                _prov.record_event('source_fallback', ticker, 'beta',
                                   {'method': re_method,
                                    'reason': 'local 5y weekly beta unavailable'})
            _t = time.perf_counter()
            wacc = calculate_wacc(yf_data, cost_of_equity,
                                  risk_free_rate=risk_free_rate)
            _legs['wacc'] += time.perf_counter() - _t
            if wacc is not None:
                s_cfg = _get_sector_config(sector)
                wacc = max(s_cfg['wacc_floor'], min(s_cfg['wacc_cap'], wacc))

            _roic = roic_data['roic_median_5y'] if roic_data else None
            spread = _roic - wacc if (_roic is not None and wacc is not None) else None

            # --- Phase-1 filters (applied before expensive Phase-2 work) ---
            mcap = info.get('marketCap') or 0
            roic_str = f"ROIC {_roic:.1%} " if _roic is not None else "ROIC N/A "
            wacc_str = f"WACC {wacc:.1%} " if wacc is not None else "WACC N/A "
            spread_str = f"spread {spread:.1%}" if spread is not None else "spread N/A"

            _carried = ticker in _carry_set
            if args.mcap_min and mcap < args.mcap_min and not _carried:
                print(f"  [{i}/{len(all_tickers)}] {ticker} - SKIP mcap ${mcap/1e6:.0f}M < ${args.mcap_min/1e6:.0f}M floor")
                sys.stdout.flush()
                continue

            # Bypass the ROIC>WACC spread filter for Financial Services.
            # The standard ROIC formula (NOPAT / (Equity + Debt − Cash))
            # is economically meaningless for banks/insurers — they are
            # capital intermediaries, not capital deployers. Without the
            # bypass, names like BAC / C / KEY / RF / GS / MS get
            # silently filtered out by an unreliable computation. Bank
            # quality is evaluated downstream via NIM / Efficiency / CET1
            # / NPL from FDIC call reports (see scripts/enrich_fdic.py).
            _is_financial = (info.get('sector') == 'Financial Services')
            if args.min_spread is not None and not _carried and not _is_financial:
                if spread is None or spread < args.min_spread:
                    label = "no spread" if spread is None else f"spread {spread:.1%}"
                    print(f"  [{i}/{len(all_tickers)}] {ticker} - SKIP {label} < min {args.min_spread:.1%}")
                    sys.stdout.flush()
                    continue

            qualifying.append(ticker)
            _ckpt_outcome = 'qualified'
            screen_outcomes[_grp]['passed'] += 1
            screen_cache[ticker] = {
                'roic_data': roic_data, 'wacc': wacc,
                'cost_of_equity': cost_of_equity,
                're_method': re_method, 'yf_data': yf_data,
                'beta_diag': beta_diag,
                'data_source': _data_source,
                'fx_meta': fx_meta,
            }
            print(f"  [{i}/{len(all_tickers)}] {ticker} - {roic_str}{wacc_str}{spread_str} [{re_method}] <{_data_source}>")

        except Exception as e:
            _ckpt_outcome = 'error'
            print(f"  [{i}/{len(all_tickers)}] {ticker} - error: {e}")
        finally:
            if checkpoint is not None and _ckpt_outcome is None:
                checkpoint.record_screened_out(ticker, _grp)
            # Release the raw companyfacts blob (7-27 MB each) on every path,
            # the SKIP `continue`s included: Phase 2 re-reads it from the
            # on-disk cache, and keeping one per US filer for the whole
            # universe sweep is what OOM-killed the cloud run at 13 GiB.
            sec_xbrl_client.release_facts(ticker)
            # Drop the ticker's yfinance financials and histories now rather
            # than in the evict_financials() / clear_history_cache() sweep
            # after the phase: that sweep already relies on screen_cache
            # holding its own references to what Phase 2 needs, so evicting
            # per ticker reaches the same end state ~9k tickers earlier.  A
            # qualifying ticker's raw yfinance dict was the bulk of the
            # ~4 MB it otherwise held until the sweep.
            yf_client.evict_ticker(ticker)
            # Checkpoint the skip cache periodically. Saving only after the
            # loop (below) loses the whole night's learning when a run is
            # killed mid-phase, as the 2026-09-11 container restarts were —
            # RunCheckpoint had the screen-outs, this had nothing. save() is a
            # no-op while not dirty and atomic via os.replace, so the cost is
            # one ~260 KB dump per 500 tickers.
            if _skip_cache is not None and i % 500 == 0:
                _skip_cache.save()
        # Flush after every ticker so the log reflects progress if OOM-killed
        sys.stdout.flush()

    if _pool is not None:
        # Cancel whatever the window still holds — the loop is done, so any
        # outstanding prefetch is for a ticker already decided (or requeued
        # and handled). wait=True so no thread outlives the phase and keeps
        # a companyfacts blob alive past the sweep below.
        for _f in _pending.values():
            _f.cancel()
        _pending.clear()
        _pool.shutdown(wait=True)

    # Free memory: drop ALL cached financials and price histories.
    # Qualifying tickers' data survives via screen_cache references.
    yf_client.evict_financials()
    yf_client.clear_history_cache()
    gc.collect()

    print(f"\n{len(qualifying)} tickers collected out of {_universe_n} total.")
    if _ckpt_skipped:
        print(f"  Resumed: {_ckpt_skipped} ticker(s) skipped as already screened out (checkpoint)")
    if _skip_cache is not None:
        _skip_cache.save()
        print(f"  Screen skip cache: {_cache_skipped} ticker(s) skipped without a fetch; "
              f"{len(_skip_cache)} remembered for the next run")
    if _fetch_retry_queued:
        _recovered = len(_fetch_retry_queued) - len(_yf_still_empty)
        print(f"  Fetch-failure retry: {len(_fetch_retry_queued)} re-queued, "
              f"{_recovered} recovered, {len(_yf_still_empty)} still empty on Yahoo "
              f"({len(_yf_still_empty) - len(_fetch_retry_failed)} kept on SEC data, "
              f"{len(_identity_filled)} with the prior snapshot's identity; "
              f"{len(_fetch_retry_failed)} dropped)")
        if _fetch_retry_failed:
            print(f"  Failed twice: {', '.join(sorted(_fetch_retry_failed))}")
    if _yf_rate_limited:
        _st = getattr(yf_client, 'stats', None) or {}
        print(f"  Rate-limited (HTTP 429): {len(_yf_rate_limited)} ticker(s); "
              f"{_st.get('rate_limit_pauses', 0)} pause(s), breaker opened "
              f"{_st.get('breaker_opened', 0)}x, {_st.get('breaker_short_circuits', 0)} "
              f"fetch(es) skipped while open")
    if args.validation:
        for grp in ('quality', 'poor'):
            o = screen_outcomes[grp]
            rate = o['passed'] / o['total'] if o['total'] > 0 else 0
            print(f"  {grp:>8}: {o['passed']}/{o['total']} passed ({rate:.0%})")

    _elapsed = time.perf_counter() - _phase_t0
    _timings = _phase1_timings(_elapsed, _legs, _leg_counts, yf_client,
                               sec_xbrl_client)
    _print_phase1_timings(_timings)
    print()
    return {'qualifying': qualifying, 'screen_cache': screen_cache,
            'screen_outcomes': screen_outcomes,
            'timings': _timings,
            '_carry_prior_rows': _carry_prior_rows}


def _phase1_timings(elapsed, legs, leg_counts, yf_client, sec_xbrl_client):
    """Collect the Phase-1 cost breakdown as a plain dict (also snapshotted
    into provenance, so a slow night can be compared against a fast one)."""
    yf_stats = dict(getattr(yf_client, 'stats', {}) or {})
    yf_throttle = (yf_client._throttle.stats()
                   if hasattr(getattr(yf_client, '_throttle', None), 'stats') else {})
    sec_stats = dict(getattr(sec_xbrl_client, 'facts_stats', {}) or {})
    sec_throttle = (sec_xbrl_client._throttle.stats()
                    if hasattr(getattr(sec_xbrl_client, '_throttle', None), 'stats') else {})
    return {'elapsed': elapsed,
            'legs': dict(legs), 'leg_counts': dict(leg_counts),
            'yfinance': yf_stats, 'yfinance_throttle': yf_throttle,
            'sec_facts': sec_stats, 'sec_throttle': sec_throttle}


def _print_phase1_timings(t):
    """Human-readable Phase-1 cost breakdown."""
    elapsed = t.get('elapsed') or 0.0
    def _pct(s):
        return f"{100 * s / elapsed:5.1f}%" if elapsed > 0 else "    -"
    print(f"\n  Phase 1 took {elapsed / 60:.1f} min. Where it went:")
    for name, secs in sorted(t.get('legs', {}).items(), key=lambda kv: -kv[1]):
        n = t.get('leg_counts', {}).get(name)
        per = f", {secs / n:.2f}s each over {n}" if n else ""
        print(f"    {name:<16} {secs / 60:8.1f} min  {_pct(secs)}{per}")
    yt = t.get('yfinance_throttle') or {}
    if yt.get('calls'):
        print(f"    yfinance: {yt['calls']} throttled call(s), "
              f"{yt['slept'] / 60:.1f} min asleep at {yt.get('delay')}s "
              f"({_pct(yt['slept'])} of the phase), "
              f"{yt.get('waited', 0) / 60:.1f} min blocked on the lock")
    y = t.get('yfinance') or {}
    if y.get('calls'):
        print(f"    yfinance calls={y['calls']} seconds={y['seconds'] / 60:.1f} min "
              f"retries={y.get('retries', 0)} not_found={y.get('not_found', 0)} "
              f"empty_attempts={y.get('empty_attempts', 0)} "
              f"auth_failures={y.get('auth_failures', 0)} "
              f"timeouts={y.get('timeouts', 0)} errors={y.get('errors', 0)}")
    s = t.get('sec_facts') or {}
    if any(s.values()):
        print(f"    SEC companyfacts: {s.get('net_calls', 0)} fetched "
              f"({s.get('net_seconds', 0) / 60:.1f} min), "
              f"{s.get('disk_hits', 0)} from disk, {s.get('mem_hits', 0)} from memory, "
              f"{s.get('not_found', 0)} not found (404), {s.get('failures', 0)} failed")
    st = t.get('sec_throttle') or {}
    if st.get('calls'):
        print(f"    SEC throttle: {st['calls']} call(s), "
              f"{st['slept'] / 60:.1f} min asleep at {st.get('delay')}s")


def _run_sector_exit_multiples(qualifying, screen_cache,
                               effective_exit_mult_adj, issuer_map=None):
    """Pre-compute sector median EV/EBITDA exit multiples (macro-adjusted)."""
    # Pre-compute sector median EV/EBITDA for exit multiple cross-check.
    # One vote per issuer (data/issuers.py): this runs before Phase 2, so the
    # duplicate listings are still in *qualifying*, and on 2026-10-07 they
    # moved sector medians by up to 0.6x (Consumer Defensive 10.30 vs 9.71)
    # — the multiple every DCF's terminal value is checked against.
    _pre_sector_ee = {}
    for ticker in one_listing_per_issuer(qualifying, issuer_map):
        cached_pre = screen_cache[ticker]
        info_pre = (cached_pre['yf_data'].get('info') or {})
        ee_pre = info_pre.get('enterpriseToEbitda')
        sector_pre = info_pre.get('sector', '')
        if ee_pre and 0 < ee_pre < EV_EBITDA_OUTLIER_MAX:
            _pre_sector_ee.setdefault(sector_pre, []).append(ee_pre)
    sector_exit_multiples = {}
    for s, v in _pre_sector_ee.items():
        if len(v) >= MIN_SECTOR_STOCKS:
            med = sorted(v)[len(v) // 2]
            sector_exit_multiples[s] = max(EXIT_MULT_MIN, min(EXIT_MULT_MAX, med))

    # Apply macro exit multiple adjustment
    effective_exit_mult_default = max(EXIT_MULT_MIN,
        min(EXIT_MULT_MAX, EXIT_MULT_DEFAULT_EV_EBITDA + effective_exit_mult_adj))
    if effective_exit_mult_adj != 0.0:
        for s in sector_exit_multiples:
            sector_exit_multiples[s] = max(EXIT_MULT_MIN,
                min(EXIT_MULT_MAX, sector_exit_multiples[s] + effective_exit_mult_adj))
    return {'sector_exit_multiples': sector_exit_multiples,
            'effective_exit_mult_default': effective_exit_mult_default}


def _run_build_phase2_clients(sec_client, qualifying, screen_cache):
    """Construct the Phase-2 clients (news, supply chain, insider, culture)."""
    # -----------------------------------------------------------------------
    # News pipeline: Tiingo (primary) + yfinance/Google RSS (fallback)
    # -----------------------------------------------------------------------
    news_client = NewsClient(request_delay=NEWS_REQUEST_DELAY, max_age_days=30,
                             delay_max=NEWS_REQUEST_DELAY_MAX,
                             penalty=NEWS_THROTTLE_PENALTY,
                             relax_step=NEWS_THROTTLE_RELAX,
                             breaker_after=NEWS_RATE_LIMIT_BREAKER)
    _sectors_for_news = set(
        (screen_cache[t]['yf_data'].get('info') or {}).get('sector', '')
        for t in qualifying
    )
    news_client.prefetch_all_sectors(_sectors_for_news)

    # sec_client and sec_xbrl_client are initialized earlier (before Phase 1)
    # so the XBRL fallback is available during the universe screen.

    # Finnhub: supply chain relationships
    supply_client = FinnhubSupplyClient(request_delay=1.0)
    if supply_client.available:
        print('Finnhub supply chain API configured.')
    else:
        print('Finnhub supply chain API not configured (set FINNHUB_API_KEY).')

    # SEC EDGAR: supply chain extraction from 10-K filings (free fallback)
    sec_supply_client = SECSupplyClient(
        cik_map=sec_client._cik_map,
        name_map=sec_client._name_map,
        email=_sec_email(),
        throttle=sec_client._throttle,
    )

    # SEC EDGAR: insider transaction tracking from Form 4 filings
    sec_insider_client = SECInsiderClient(
        cik_map=sec_client._cik_map,
        name_map=sec_client._name_map,
        email=_sec_email(),
        throttle=sec_client._throttle,
        max_form4_files=15,
    )

    # Culture metrics client: yfinance-derived signals plus a best-effort
    # Glassdoor lookup that switches itself off after repeated failures.
    culture_client = CultureClient()
    return {'news_client': news_client, 'supply_client': supply_client,
            'sec_supply_client': sec_supply_client,
            'sec_insider_client': sec_insider_client,
            'culture_client': culture_client}


def _run_phase2_analysis(qualifying, screen_cache, prices_dir,
                         ticker_source, ms_pfv_data, _prov, yf_client,
                         tiingo_client, news_client, sec_client,
                         supply_client, sec_supply_client, sec_xbrl_client,
                         sec_insider_client, culture_client,
                         sector_exit_multiples, effective_exit_mult_default,
                         effective_erp, effective_tg_adj,
                         effective_wacc_sigma, effective_growth_sigma_mult,
                         effective_growth_weight_shift, risk_free_rate,
                         macro_regime_result, sector_signals, io_workers=1,
                         checkpoint=None):
    """Phase 2: full per-ticker analysis of every qualifying ticker.

    With ``io_workers > 1`` a thread pool prefetches each ticker's network
    data ahead of the loop (see ``_prefetch``); the analysis itself stays
    sequential, so results and warnings are exactly as with one worker.
    """
    # -----------------------------------------------------------------------
    # Phase 2: Full analysis on qualifying tickers (Worksheet Steps 2-5)
    # -----------------------------------------------------------------------

    # Pre-load SPY local prices once for rolling-beta comparisons
    _spy_local = _load_local_prices('SPY', prices_dir)

    # Network prefetch. ~15 s/ticker of Phase 2 was spent waiting on
    # throttled HTTP (Tiingo/RSS news, SEC legal/supply/Form 4, Finnhub,
    # dividends, Glassdoor) while the model code takes well under a second.
    # Every one of those calls memoizes its result per ticker, so warming the
    # caches from worker threads makes the loop's identical calls cache hits.
    # Only I/O runs in the pool: model code uses warnings.catch_warnings(),
    # which is not thread-safe, and must stay on this thread.
    def _prefetch(ticker):
        try:
            info = ((screen_cache.get(ticker) or {}).get('yf_data') or {}).get('info') or {}
            news = (tiingo_client.fetch_ticker_news(ticker, max_age_days=30, max_items=12)
                    if tiingo_client.available else [])
            if not news:
                news_client.get_combined_news(
                    ticker, info.get('sector') or '',
                    company_name=info.get('shortName') or info.get('longName') or '',
                    max_total=NEWS_MAX_TOTAL, max_sector=NEWS_MAX_SECTOR_ITEMS)
            sec_client.fetch_legal_filings(ticker, days_back=730)
            if not supply_client.fetch_supply_chain(ticker).get('available'):
                sec_supply_client.fetch_supply_chain(ticker)
            supply_client.fetch_peers(ticker)
            sec_insider_client.fetch_insider_activity(ticker, days_back=365)
            culture_client.fetch_glassdoor(info.get('shortName') or info.get('longName') or '', ticker)
            yf_client.fetch_dividends(ticker)
        except Exception as e:
            # The loop repeats each call and handles (and logs) the failure.
            logger.debug(f"phase2 prefetch failed for {ticker}: {e}")

    # Rows already finished earlier for this run date (see run_checkpoint).
    _resumed = {}
    if checkpoint is not None:
        for t in qualifying:
            rec = checkpoint.phase2_record(t)
            if rec is not None:
                _resumed[t] = rec
        if _resumed:
            print(f"Phase 2: resuming — {len(_resumed)} of {len(qualifying)} ticker(s) "
                  f"already analysed earlier for this run date (checkpoint)")

    _pool = None
    _pending = {}
    if io_workers and io_workers > 1:
        _pool = ThreadPoolExecutor(max_workers=io_workers, thread_name_prefix='phase2-io')
        _pending = {t: _pool.submit(_prefetch, t) for t in qualifying if t not in _resumed}
        print(f"Phase 2: prefetching network data with {io_workers} worker thread(s)")

    results = []
    for ticker in qualifying:
        if ticker in _resumed:
            _row, _skip = _resumed[ticker]
            if _row is not None:
                results.append(_row)
            else:
                _prov.record_event('phase2_skip', ticker, 'roic_wacc', _skip or {})
            if ticker in screen_cache:
                screen_cache[ticker].pop('yf_data', None)
            continue
        _fut = _pending.pop(ticker, None)
        if _fut is not None:
            _fut.result()  # _prefetch never raises
        print(f"Analyzing {ticker}...")
        try:
            cached = screen_cache[ticker]
            yf_data = cached['yf_data']
            wacc = cached['wacc']
            roic_data = cached['roic_data']
            cost_of_equity = cached['cost_of_equity']
            beta_diag = cached.get('beta_diag')
            fx_meta = cached.get('fx_meta') or {}

            # A missing WACC leaves nothing to discount with, so the ticker is
            # skipped. A missing ROIC is not: it used to skip too, and on
            # 2026-10-23 that dropped 549 tickers, ~250 of them operating
            # companies — filers with no operating-income line (banks, REITs,
            # NVR, CNX), invested capital <= 0 (HSBC, VRSN, PDD, DBX) or no
            # equity line (EPD, PAA). Those now get a row whose ROIC, spread
            # and ROIC gates read N/A. The ROIC requirement was also what
            # kept SPACs and closed-end funds out, so they are dropped
            # explicitly instead (_phase2_non_operating).
            _non_operating = (_phase2_non_operating(yf_data, cached.get('data_source'))
                              if not roic_data else None)
            if wacc is None or _non_operating:
                print(f"  Skipping {ticker}: "
                      + (_non_operating or "ROIC or WACC unavailable today"))
                # Recorded, not just printed: this skip silently removed 235
                # foreign filers from the 2026-09-08 run (a USD-only XBRL read
                # blanked their statements) and nothing in the run summary or
                # the gate N/A report could see it — those only describe rows
                # that made it into the snapshot. A count here is the only
                # place a whole cohort going missing shows up.
                _skip_detail = {'reason': _non_operating or 'ROIC or WACC unavailable',
                                'roic': bool(roic_data), 'wacc': wacc is not None}
                _prov.record_event('phase2_skip', ticker, 'roic_wacc', _skip_detail)
                if checkpoint is not None:
                    checkpoint.record_phase2(ticker, None, _skip_detail)
                continue

            # --- Price-history enrichments (local Parquet) ---
            # One read serves both the legacy signals and the market/risk
            # metrics; fall back to the Close-only loader for the ~2% of files
            # that lack a Volume column.
            _local_ohlcv = _load_local_ohlcv(ticker, prices_dir)
            _local_close = (_local_ohlcv['Close'] if _local_ohlcv is not None
                            else _load_local_prices(ticker, prices_dir))
            _price_metrics = price_metrics_from_series(_local_ohlcv, _local_close)
            _ticker_realized_vol = None
            _ticker_dd_2008      = None
            _ticker_dd_2020      = None
            _ticker_dd_2022      = None
            # Rolling betas come from phase 1 (weekly, same frame as the
            # headline beta) whether or not a local price file exists.
            _rolling_beta_diag   = (beta_diag or {}).get('rolling_betas') or {}

            if _local_close is not None and len(_local_close) > 60:
                # 1. Realized volatility (252-day), a reported risk metric.
                #    Not staleness-gated. It no longer feeds the MC WACC
                #    sigma (see _mc_discount_sigmas).
                _ticker_realized_vol = _realized_vol(_local_close)

                # 2. 12-minus-1 month momentum now comes from _price_metrics,
                #    which suppresses it when the price file is stale.

                # 3. Max drawdown in key stress periods
                _ticker_dd_2008 = _max_drawdown_period(_local_close, '2008-01-01', '2009-03-31')
                _ticker_dd_2020 = _max_drawdown_period(_local_close, '2020-01-01', '2020-09-30')
                _ticker_dd_2022 = _max_drawdown_period(_local_close, '2022-01-01', '2022-12-31')

                # 4. Rolling beta across 1y / 3y / 5y windows. Only fall back
                #    to the local parquet closes when phase 1 produced none,
                #    using the same weekly method so the windows stay
                #    comparable with the headline beta.
                if not _rolling_beta_diag and _spy_local is not None:
                    _rolling_beta_diag = _rolling_betas_from_prices(_local_close, _spy_local)
                    if _rolling_beta_diag:
                        if beta_diag is None:
                            beta_diag = {}
                        beta_diag['rolling_betas'] = _rolling_beta_diag
                        beta_diag['rolling_source'] = 'parquet'

            # MC discount-rate sigmas from the cost of equity's estimation
            # error, floored at the macro-adjusted base (_mc_discount_sigmas).
            _mc_wacc_sigma, _mc_re_sigma = _mc_discount_sigmas(
                beta_diag, effective_erp, effective_wacc_sigma,
                wacc=wacc, cost_of_equity=cost_of_equity)

            # Gross margin (moat gate) and ROIC consistency
            gross_margin = _compute_gross_margin(yf_data)
            # Latest financials for profit pool analysis
            latest_fins = _extract_latest_financials(yf_data)
            roic_cv = None
            roic_data = roic_data or {}
            roic_years = roic_data.get('roic_by_year') or {}
            if len(roic_years) >= 2 and not roic_data.get('roic_stale'):
                vals = list(roic_years.values())
                mean_r = sum(vals) / len(vals)
                if mean_r > 0:
                    var_r = sum((x - mean_r) ** 2 for x in vals) / (len(vals) - 1)
                    roic_cv = (var_r ** 0.5) / mean_r

            # Company description and CEO (Worksheet Step 3)
            info = yf_data.get('info') or {}
            # mcap must be read from THIS ticker's info, not the stale Phase 1 variable
            mcap = info.get('marketCap') or 0

            # Shareholder yield (dividends + buybacks) / market cap
            sy_result = _compute_shareholder_yield(yf_data, mcap)
            shareholder_yield = sy_result['shareholder_yield'] if sy_result else None
            share_buyback_rate = sy_result['buyback_rate'] if sy_result else None
            description = info.get('longBusinessSummary') or ''
            company_name = info.get('shortName') or info.get('longName') or ''
            sector = info.get('sector') or ''
            industry = info.get('industry') or ''
            country = info.get('country') or ''
            # Discount-rate discipline: floor the cost of equity at the
            # sector WACC floor so the equity-flow models (DDM, RIM, EPV
            # growth premium) can't discount at a raw GGM/build-up Re below
            # the blended-capital floor while the DCF is floored. The cap
            # sits RE_CAP_SPREAD above the sector WACC cap: Re exceeds WACC
            # by construction, so capping at the WACC cap itself pulled every
            # high-beta name down to one rate. Diagnostic 'er' keeps the raw
            # estimate.
            re_for_models = _bound_re_for_models(cost_of_equity, sector)
            # Tiingo is primary news source; fall back to yfinance/Google RSS
            if tiingo_client.available:
                tiingo_news = tiingo_client.fetch_ticker_news(ticker, max_age_days=30, max_items=12)
            else:
                tiingo_news = []
            if tiingo_news:
                # Tiingo items are per-ticker, but still go through the
                # ordering pass so every source lands with the same
                # tier/scope/tags the report renders.
                ticker_news = order_headlines(
                    tiingo_news, ticker, company_name,
                    max_total=NEWS_MAX_TOTAL, max_sector=NEWS_MAX_SECTOR_ITEMS)
                news_sentiment = tiingo_client.fetch_ticker_sentiment(ticker, max_age_days=30, max_items=12)
            else:
                ticker_news = news_client.get_combined_news(
                    ticker, sector, company_name=company_name,
                    max_total=NEWS_MAX_TOTAL, max_sector=NEWS_MAX_SECTOR_ITEMS)
                news_sentiment = None
            legal_data = sec_client.fetch_legal_filings(ticker, days_back=730)
            supply_data = supply_client.fetch_supply_chain(ticker)
            if not supply_data.get('available'):
                supply_data = sec_supply_client.fetch_supply_chain(ticker)
            finnhub_peers = supply_client.fetch_peers(ticker)

            # SEC EDGAR: XBRL cross-validation. Skip when statements already
            # came from XBRL — validating XBRL against itself is meaningless.
            _stmt_source = (screen_cache.get(ticker) or {}).get('data_source', 'yfinance')
            if _stmt_source in ('sec_xbrl+yfinance', 'sec_xbrl'):
                xbrl_validation = None
            else:
                xbrl_validation = sec_xbrl_client.validate_against_yfinance(ticker, yf_data)
                if xbrl_validation and xbrl_validation.get('fields_flagged', 0) > 0:
                    _prov.record_event(
                        'cross_source_conflict', ticker, 'sec_xbrl',
                        {'fields_flagged': xbrl_validation.get('fields_flagged'),
                         'edgar_quality_score': xbrl_validation.get('edgar_quality_score')})
            # SEC EDGAR: long-duration revenue/earnings history
            edgar_history = sec_xbrl_client.fetch_historical_financials(ticker, min_years=10)
            if edgar_history and (yf_data.get('info') or {}).get(INFO_ZERO_DEBT_WRONG):
                edgar_history = {**edgar_history, 'total_debt_history': _known_debt_history(yf_data)}
            _partial = (yf_data.get('info') or {}).get(INFO_PARTIAL_DEBT)
            if edgar_history and _partial:
                _hist = {int(str(y)[:4]): v for y, v in
                         (edgar_history.get('total_debt_history') or {}).items()}
                edgar_history = {**edgar_history, 'total_debt_history': {
                    y: v for y, v in sorted({**_hist, **_partial}.items()) if v is not None}}
            # Share counts and EPS as filed mix pre- and post-split bases
            # (GOOGL's 691M before FY21, 13.24B after); restate them from
            # the split events in the ticker's price parquet before anything
            # reads them (shares_cagr_5y -> Ownership: Share Shrink).
            edgar_history = adjust_for_ticker(edgar_history, ticker, prices_dir,
                                              info.get('sharesOutstanding'))
            # Statements that predate a large spin-off are not valued
            # (scoring._hold_spin_off_valuation).
            _spin_off = pending_spin_off(edgar_history, ticker, prices_dir,
                                         info.get('sharesOutstanding'))
            if _spin_off:
                logger.warning("%s: spun off %.0f%% of its value on %s, after its last "
                               "annual report; valuation held back", ticker,
                               100 * _spin_off['gone'], _spin_off['date'])
            # A lender's EPV is taken at the equity level (models/epv.py,
            # basis='equity'): decided here, while the companyfacts blob is
            # still cached. Financial Services that tags net interest income
            # (banks, GSEs, card lenders) — or has no SEC facts to say
            # otherwise; insurers, brokers and asset managers keep the
            # enterprise bridge.
            _facts_blob = sec_xbrl_client._cache.get(ticker)
            _epv_lender = (sector == 'Financial Services' and (
                not _facts_blob
                or SECXBRLClient._reports_net_interest_income(_facts_blob)))
            # Evict the raw XBRL JSON blob (~1-10 MB) now that both
            # validate_against_yfinance and fetch_historical_financials are done.
            sec_xbrl_client._cache.pop(ticker, None)
            # SEC EDGAR: insider transactions from Form 4
            insider_data = sec_insider_client.fetch_insider_activity(ticker, days_back=365)
            if insider_data.get('fetch_failed'):
                # Whole-source failure: the Form 4 counts stay None and the
                # Insider Buying gate reads N/A. Say so, so a run that lost
                # its insider data (UTHR was empty for three consecutive
                # snapshots while parsing fine standalone) is visible in the
                # log rather than indistinguishable from a quiet insider set.
                logger.warning(f"{ticker}: SEC insider (Form 4) fetch failed — "
                               f"insider counts left N/A for this run")
                _prov.record_event('insider_fetch_failed', ticker, 'sec_insider',
                                   {'form4_total_365d': insider_data.get('form4_total_365d')})

            officers = info.get('companyOfficers') or []
            ceo_officer = next(
                (o for o in officers
                 if 'ceo' in (o.get('title') or '').lower() or
                    'chief executive' in (o.get('title') or '').lower()),
                officers[0] if officers else None
            )
            ceo = ceo_officer.get('name') if ceo_officer else None
            # Build CEO biography from available yfinance officer data
            ceo_bio = None
            if ceo_officer:
                bio_parts = [ceo_officer.get('name', 'N/A'), ceo_officer.get('title', '')]
                age = ceo_officer.get('age')
                if age:
                    bio_parts.append(f"Age {age}")
                year_born = ceo_officer.get('yearBorn')
                if year_born and not age:
                    bio_parts.append(f"Born {year_born}")
                total_pay = ceo_officer.get('totalPay')
                if total_pay:
                    if total_pay >= 1e6:
                        pay_str = f"${total_pay/1e6:.1f}M"
                    else:
                        pay_str = f"${total_pay:,.0f}"
                    fy = ceo_officer.get('fiscalYear', '')
                    bio_parts.append(f"Compensation: {pay_str}" + (f" (FY{fy})" if fy else ""))
                ceo_bio = " | ".join(p for p in bio_parts if p)

            # Culture raw metrics: employees, CEO pay, comp risk, SBC
            _culture_raw = culture_client.extract(info, yf_data)
            _culture_gd = culture_client.fetch_glassdoor(company_name, ticker)

            # Step 2: Relative multiples
            multiples = compute_relative_multiples(yf_data)
            current_price = multiples.get('price')
            shares = multiples.get('shares')

            # Time-series cheapness: current price/EBIT vs own ~10y median
            # (Valuation: Mult vs Hist gate — replaced EPV Floor, r=0.68 vs MoS)
            mult_vs_hist, mult_hist_years = compute_multiple_vs_history(
                _local_close, edgar_history, latest_fins.get('operating_income'))

            # Analyst consensus (Worksheet Step 8)
            analyst = compute_analyst_consensus(yf_data)
            # Next scheduled earnings date (from the same cached info fetch)
            next_earn = extract_next_earnings(yf_data)

            # Extended CAGRs and derived metrics from EDGAR history.
            # Same logic also runs from rescore_and_render so a snapshot
            # whose edgar_history was backfilled after the live run gets
            # refreshed signals without re-running analyze_stock end-to-end.
            # Derived before the DCF: its simulation reads rev_growth_vol.
            _edgar_metrics = derive_edgar_metrics(edgar_history)

            # Step 5A: Forward DCF (sector-aware: Fixes C/D/E/F)
            dcf_fv, dcf_sens_range, fcf_growth, growth_diag, mc_result = run_forward_dcf(
                yf_data, wacc, sector=sector,
                exit_multiple=sector_exit_multiples.get(sector, effective_exit_mult_default),
                roic_data=roic_data,
                terminal_growth_adj=effective_tg_adj,
                wacc_sigma=_mc_wacc_sigma,
                tg_sigma=MC_TERMINAL_GROWTH_SIGMA,
                growth_sigma_mult=effective_growth_sigma_mult,
                growth_weight_shift=effective_growth_weight_shift,
                seed=seed_from_ticker(ticker),
                rev_growth_vol=_edgar_metrics.get('rev_growth_vol'))
            growth_diag = _ensure_fundamental_growth(growth_diag, yf_data, roic_data)
            mos = (dcf_fv - current_price) / dcf_fv if (dcf_fv and current_price and dcf_fv > 0) else None

            # Step 5B: Dividend Discount Model (for dividend payers)
            try:
                div_series = yf_client.fetch_dividends(ticker)
            except Exception as e:
                logger.warning(f"yfinance: dividend history fetch failed for {ticker}: {e}; DDM skipped")
                div_series = pd.Series(dtype=float)
            ddm_result = run_ddm_valuation(
                yf_data, div_series, re_for_models,
                analyst_ltg=growth_diag.get('analyst_ltg'),
                terminal_growth_adj=effective_tg_adj,
                re_sigma=_mc_re_sigma,
                tg_sigma=MC_TERMINAL_GROWTH_SIGMA,
                growth_sigma_mult=effective_growth_sigma_mult,
                seed=seed_from_ticker(ticker))

            # Step 3A/3B: Earnings quality
            eq = calculate_earnings_quality(yf_data)

            # Step 3B: Piotroski F
            piotroski = calculate_piotroski_f(yf_data)

            # Revenue CAGR (3Y from yfinance)
            rev_cagr = calculate_revenue_cagr(yf_data)

            rev_cagr_5y         = _edgar_metrics['rev_cagr_5y']
            rev_cagr_10y        = _edgar_metrics['rev_cagr_10y']
            fcf_cagr_5y         = _edgar_metrics['fcf_cagr_5y']
            fcf_cagr_10y        = _edgar_metrics['fcf_cagr_10y']
            gross_margin_avg_5y = _edgar_metrics['gross_margin_avg_5y']
            gross_margin_trend  = _edgar_metrics['gross_margin_trend']
            dividend_cagr_5y    = _edgar_metrics['dividend_cagr_5y']
            shares_cagr_5y      = _edgar_metrics['shares_cagr_5y']

            # Step 3C: Balance sheet health
            int_cov = calculate_interest_coverage(yf_data)
            nd_ebitda = calculate_net_debt_ebitda(yf_data)
            ebitda_val = calculate_ebitda(yf_data)

            # Debt levels — see _debt_levels for the statements-first /
            # per-field .info fallback and provenance rules.
            (total_debt_val, cash_val, total_liabilities_val,
             net_debt_val, debt_source) = _debt_levels(yf_data)
            _debt_swap = _debt_replacement(yf_data, cached.get('data_source'))
            if _debt_swap:
                _prov.record_event('debt_replaced', ticker, _debt_swap['source'], _debt_swap)
                _prov.record_source(ticker, 'debt', **_debt_swap)

            # Traditional ratios
            ratios = compute_ratios(yf_data)

            # Free cash flow — use annual cash flow statement (same source as DCF).
            # Falls back to OCF + Capex when yfinance doesn't surface the
            # synthetic 'Free Cash Flow' row (common for large-caps post-2023).
            cf = yf_data.get('cash_flow')
            fcf = None
            fcf_series = _fcf_series_from_cashflow(cf)
            if fcf_series is not None and len(fcf_series) > 0:
                if _fcf_series_is_current(cf, fcf_series):
                    fcf = fcf_series.iloc[-1]  # most recent annual
                else:
                    # Capex untagged for the newest year(s): the last FCF
                    # point is an older year. Leave fcf None (scoring falls
                    # back to fcf_edgar, which applies the same guard)
                    # rather than price a stale figure against today's mcap.
                    logger.debug(f"{ticker}: FCF series ends {fcf_series.index[-1]} "
                                 f"before newest column {max(cf.columns)}; fcf left None")

            # --- NEW MODELS ---

            # Altman Z-Score (exists in comparisons, now wired)
            altman_z = calculate_altman_z(yf_data)
            altman_z_zone = None
            if altman_z is not None:
                if altman_z > 2.99:
                    altman_z_zone = 'safe'
                elif altman_z >= 1.81:
                    altman_z_zone = 'grey'
                else:
                    altman_z_zone = 'distress'

            # Beneish M-Score
            beneish = calculate_beneish_m(yf_data)

            # DuPont Decomposition
            dupont = compute_dupont(yf_data)

            # EPV (Earnings Power Value)
            inc_stmt = yf_data.get('income_statement')
            _epv_ebit = None
            _epv_yf_revenue = None
            if inc_stmt is not None and not inc_stmt.empty:
                _latest_inc = inc_stmt.iloc[:, 0]
                _epv_ebit = _latest_inc.get('Operating Income')
                _rev_val = _latest_inc.get('Total Revenue')
                if pd.notna(_rev_val) and _rev_val is not None:
                    _epv_yf_revenue = float(_rev_val)
                if not (pd.notna(_epv_ebit) and _epv_ebit is not None):
                    _epv_ebit = None
            # Through-cycle effective rate (3y median, banded), derived
            # whether or not point EBIT exists so the normalized-EBIT path
            # never silently defaults to the statutory rate.
            _epv_eff_tax, _epv_tax_source = through_cycle_tax_rate(inc_stmt)

            _epv_ebit_used, _epv_ebit_source = _select_epv_ebit(
                float(_epv_ebit) if _epv_ebit is not None else None,
                _epv_yf_revenue,
                _edgar_metrics.get('op_margin_avg_10y'),
                _edgar_metrics.get('op_margin_hist_years', 0))

            bs = yf_data.get('balance_sheet')
            # Equity bridge: net debt passed as total_debt (with
            # excess_cash=0) nets cash against debt in one term. NOPAT/WACC
            # is enterprise value; without this bridge levered firms get an
            # EPV floor overstated by debt-per-share. Use the row's own
            # net_debt_val (statements first, per-field .info fallback) so
            # the bridge and the reported Net Debt can never disagree; the
            # looser read (unreported cash = 0) is the fallback.
            # None = leverage unknown → disqualify EPV rather than fabricate
            # an unlevered per-share floor, since EPV is the widest-resolving
            # leg of the consensus fallback.
            _epv_net_debt = (net_debt_val if net_debt_val is not None
                             else get_net_debt(yf_data))
            if _epv_lender:
                epv_valuation = earnings_power_value_valuation(
                    _epv_ebit_used, _epv_eff_tax, re_for_models, shares,
                    ebit_source=_epv_ebit_source, basis='equity')
                epv_fv = epv_valuation.value
            elif _epv_net_debt is None:
                epv_fv = None
                epv_valuation = None
            else:
                epv_valuation = earnings_power_value_valuation(
                    _epv_ebit_used,
                    _epv_eff_tax, wacc, shares,
                    excess_cash=0, total_debt=_epv_net_debt,
                    ebit_source=_epv_ebit_source)
                epv_fv = epv_valuation.value
            # Growth premium on the same basis as the base EPV: the zero-
            # growth figure is an enterprise value capitalized at WACC, so
            # compare through-cycle ROIC to WACC. Book-equity ROE vs cost of
            # equity is the fallback when ROIC is unavailable, and the only
            # basis for financials, where the ROIC formula is meaningless.
            _epv_roic = roic_data.get('avg_roic') if roic_data else None
            if (_epv_roic is not None and wacc
                    and sector != 'Financial Services'):
                _epv_growth_basis = 'roic_wacc'
                epv_growth_fv = epv_with_growth_premium(epv_fv, _epv_roic, wacc)
            else:
                _epv_growth_basis = 'roe_re'
                epv_growth_fv = epv_with_growth_premium(
                    epv_fv, ratios.get('ROE'), re_for_models)

            # RIM (Residual Income Model)
            _book_value, _rim_book_source = _rim_book_value_per_share(
                info, bs, shares, fx_meta)
            # Retention = 1 − total payout (dividends + net buybacks) / net
            # income, with 1 − payoutRatio as the fallback. See
            # _rim_retention_ratio for why the dividend-only ratio is wrong
            # here. None → the model infers a Gordon-consistent retention.
            _rim_inc = yf_data.get('income_statement')
            _rim_ni = (_get(_rim_inc.iloc[:, 0], NET_INCOME_KEYS)
                       if _rim_inc is not None and not _rim_inc.empty else None)
            _rim_retention = _rim_retention_ratio(
                sy_result, _rim_ni, info.get('payoutRatio'))
            rim_valuation = residual_income_model_valuation(
                _book_value, ratios.get('ROE'), re_for_models,
                g=TERMINAL_GROWTH_RATE + effective_tg_adj,
                retention_ratio=_rim_retention,
                spread_persistence=RIM_SPREAD_PERSISTENCE,
                max_book_growth=RIM_MAX_BOOK_GROWTH)
            rim_fv = rim_valuation.value

            # NAV (Tangible Book Value per share) — universal asset-floor
            # sanity check that strips goodwill and intangibles out of equity.
            # Signed TBV/share feeds scoring's P/TBV applicability predicate
            # (negative tangible book -> gate inapplicable, not a failed
            # test); the positive-only floor feeds nav_fv / p_tbv.
            tangible_book_ps = tangible_equity_per_share(yf_data, ticker)
            tangible_book_per_share = (tangible_book_ps
                if tangible_book_ps is not None and tangible_book_ps > 0 else None)
            nav_fv = tangible_book_per_share
            nav_mos = ((nav_fv - current_price) / nav_fv
                if (nav_fv and current_price and nav_fv > 0) else None)
            p_tbv = (current_price / nav_fv
                if (nav_fv and current_price and nav_fv > 0) else None)

            # Reverse DCF (solve for implied growth)
            rev_dcf = None
            if dcf_fv and current_price and current_price > 0 and fcf and shares:
                # Solve on exactly the forward DCF's inputs — adjusted FCF
                # base, terminal growth, EV→equity bridge and the exit-
                # multiple leg — so implied_vs_estimated measures the
                # expectation gap, not a basis mismatch. Kept LOCAL to this
                # branch: it must not clobber the row's statement-derived
                # net_debt_val, whose None means "leverage unknown", not zero.
                _rev_bridge = growth_diag.get('equity_bridge')
                if _rev_bridge is None:
                    _rev_bridge = get_ev_to_equity_bridge(yf_data) or 0
                _rev_fcf = growth_diag.get('base_fcf') or fcf
                _rev_tg = growth_diag.get('term_g')
                rev_dcf = reverse_dcf(
                    current_price, _rev_fcf, wacc, shares, _rev_bridge,
                    terminal_g=_rev_tg if _rev_tg is not None else 0.03,
                    base_ebitda=growth_diag.get('base_ebitda'),
                    exit_multiple=growth_diag.get('exit_multiple'),
                    stage1_offsets=growth_diag.get('stage1_offsets'))
                _off = growth_diag.get('stage1_offsets')
                if rev_dcf and _off:
                    # v2 solves for the long-run rate with the path's shape
                    # fixed; report the implied path's equivalent constant
                    # rate, on fcf_growth's basis.
                    rev_dcf['implied_long_run'] = rev_dcf['implied_growth']
                    rev_dcf['implied_growth'] = growth_v2.equivalent_rate(
                        [rev_dcf['implied_growth'] + o for o in _off])

            # 52-Week Range
            high_52w = info.get('fiftyTwoWeekHigh')
            low_52w = info.get('fiftyTwoWeekLow')
            pct_from_52w_high = ((current_price - high_52w) / high_52w
                                 if (current_price and high_52w and high_52w > 0) else None)
            pct_from_52w_low = ((current_price - low_52w) / low_52w
                                if (current_price and low_52w and low_52w > 0) else None)
            range_52w_position = ((current_price - low_52w) / (high_52w - low_52w) * 100
                                  if (current_price and high_52w and low_52w
                                      and high_52w > low_52w) else None)

            # Founder-led detection (three layers, all gated on the founder
            # holding a CURRENT executive role — see data/founder_overrides.json
            # for the definition; board-only / retired founders do NOT count).
            # The officer pool merges two sources: yfinance companyOfficers (the
            # comp-table subset) PLUS SEC Form 4 reporting persons flagged as
            # officers. The SEC roster recovers founder-execs the comp table
            # omits — e.g. an Executive Chairman like Reed Hastings (NFLX).
            #   1) Title scan — a pooled officer whose title contains "founder"
            #      AND denotes an executive role (CEO/President/C-suite/COO/CTO/
            #      Exec Chair). Skips "Founder & Director", "Chairman Emeritus".
            #   2) Wikidata cross-reference — a Wikidata-listed founder of this
            #      CIK who is a current executive officer in the pool.
            #   3) Manual overrides — final say, beats both above.
            # founder_role records what triggered the flag (incl. source).
            officer_pool = [{'name': _o.get('name'), 'title': _o.get('title'),
                             'src': 'yfinance'} for _o in (officers or [])]
            for _so in _sec_reporting_officers(insider_data):
                officer_pool.append({'name': _so.get('name'),
                                     'title': _so.get('title'), 'src': 'SEC Form 4'})
            founder_led = False
            founder_role = None
            for _o in officer_pool:
                _title = _o.get('title') or ''
                if 'founder' in _title.lower() and _is_executive_title(_title):
                    founder_led = True
                    founder_role = '%s — %s [%s]' % (
                        _o.get('name') or '?', _title, _o.get('src'))
                    break
            if not founder_led:
                _m = _wikidata_founder_match(ticker, officer_pool)
                if _m:
                    founder_led = True
                    founder_role = '%s — %s [%s] (Wikidata founder)' % (
                        _m.get('name') or '?', _m.get('title') or '?',
                        _m.get('src') or '?')
            _foverrides = _load_founder_overrides()
            if ticker in _foverrides:
                founder_led = bool(_foverrides[ticker])
                founder_role = 'manual override' if founder_led else None

            # Ownership data from yfinance info
            shares_out = info.get('sharesOutstanding')
            float_shares = info.get('floatShares')
            insider_pct = info.get('heldPercentInsiders')
            inst_pct = info.get('heldPercentInstitutions')
            shares_short = info.get('sharesShort')
            short_ratio = info.get('shortRatio')
            short_pct_float = info.get('shortPercentOfFloat')

            # Share turnover rate = avg daily volume / shares outstanding
            avg_vol = info.get('averageVolume')
            share_turnover_rate = None
            if avg_vol and shares_out and shares_out > 0:
                share_turnover_rate = avg_vol / shares_out

            # Dividend yield and payout ratio (for narrative & template)
            _div_rate = info.get('dividendRate')
            _div_price = info.get('currentPrice') or info.get('regularMarketPrice')
            div_yield = (_div_rate / _div_price
                         if (_div_rate and _div_price and _div_price > 0) else None)
            payout_ratio = info.get('payoutRatio')
            # Dividend per share: yfinance's forward annual rate (last declared
            # payment × frequency), in the listing's currency, as price is.
            dps = _div_rate if (_div_rate and _div_rate > 0) else None

            # Balance sheet risk flags (goodwill, R&D, SGA)
            goodwill_pct = None
            rd_intensity = None
            sga_pct_rev = None
            sga_yoy_change = None
            inc_stmt = yf_data.get('income_statement')
            if bs is not None and not bs.empty:
                total_assets = bs.iloc[:, 0].get('Total Assets')
                gw = bs.iloc[:, 0].get('Goodwill')
                if (pd.notna(gw) and gw and pd.notna(total_assets)
                        and total_assets and total_assets > 0):
                    goodwill_pct = float(gw) / float(total_assets)
            if inc_stmt is not None and not inc_stmt.empty:
                _rev_latest = inc_stmt.iloc[:, 0].get('Total Revenue')
                _rd_latest = inc_stmt.iloc[:, 0].get('Research And Development')
                _sga_latest = inc_stmt.iloc[:, 0].get('Selling General And Administration')
                if (pd.notna(_rd_latest) and _rd_latest
                        and pd.notna(_rev_latest) and _rev_latest and _rev_latest > 0):
                    rd_intensity = float(_rd_latest) / float(_rev_latest)
                if (pd.notna(_sga_latest) and _sga_latest
                        and pd.notna(_rev_latest) and _rev_latest and _rev_latest > 0):
                    sga_pct_rev = float(_sga_latest) / float(_rev_latest)
                # SGA YoY change (compare most recent two years)
                if inc_stmt.shape[1] >= 2:
                    _sga_prior = inc_stmt.iloc[:, 1].get('Selling General And Administration')
                    if (pd.notna(_sga_latest) and _sga_latest
                            and pd.notna(_sga_prior) and _sga_prior and _sga_prior > 0):
                        sga_yoy_change = (float(_sga_latest) / float(_sga_prior)) - 1

            # Morningstar: fair value and difference vs model
            ms_diff = None
            ms_fv = None
            ms_pfv = ms_pfv_data.get(ticker)
            # ms_fv = price / (Morningstar P/FV) needs no model of ours — do
            # NOT gate it on dcf_fv, so the consensus cohort (DCF-less names)
            # can also be benchmarked against Morningstar. ms_diff, which
            # compares OUR fair value, stays gated on dcf_fv.
            if ms_pfv and current_price:
                ms_fv = current_price / ms_pfv
                if ms_fv <= 0:
                    ms_fv = None
                elif dcf_fv:
                    ms_diff = (dcf_fv / ms_fv) - 1

            row = {
                'ticker': ticker,
                'source_group': ticker_source.get(ticker, 'quality'),
                # Statement-source tag (sec_xbrl+yfinance | sec_xbrl | yfinance);
                # previously only printed to the console from screen_cache.
                'data_source': _stmt_source,
                # Company info (Step 3)
                'description': description,
                'company_name': company_name,
                'sector': sector,
                'industry': industry,
                'country': country,
                # FX normalization audit trail. ``fx_converted=True`` means
                # the financials and/or info dollar fields were multiplied
                # by the recorded rate(s) to land in USD. Tickers that
                # already reported in USD (most US-listed and some ADRs)
                # have fx_converted=False and the rates are None.
                'currency_quote': fx_meta.get('currency_quote'),
                'currency_financial': fx_meta.get('currency_financial'),
                'fx_rate_financial': fx_meta.get('fx_rate_financial'),
                'fx_rate_quote': fx_meta.get('fx_rate_quote'),
                'fx_converted': fx_meta.get('fx_converted', False),
                'fx_fetch_failed': fx_meta.get('fx_fetch_failed', False),
                # Valuation at the run date's rate (_value_at_spot): the
                # factors the statements were scaled by, None when not.
                'fx_rebase_flow': fx_meta.get('fx_rebase_flow'),
                'fx_rebase_stock': fx_meta.get('fx_rebase_stock'),
                'fx_rebase_skipped': fx_meta.get('fx_rebase_skipped'),
                'ceo': ceo,
                'ceo_bio': ceo_bio,
                'founder_led': founder_led,
                'founder_role': founder_role,
                # Culture raw inputs (narrative built in post-processing)
                'employees': _culture_raw.get('employees'),
                'ceo_total_pay': _culture_raw.get('ceo_total_pay'),
                'compensation_risk': _culture_raw.get('compensation_risk'),
                'sbc': _culture_raw.get('sbc'),
                'glassdoor_rating': _culture_gd.get('glassdoor_rating'),
                'glassdoor_ceo_pct': _culture_gd.get('glassdoor_ceo_pct'),
                'glassdoor_rec_pct': _culture_gd.get('glassdoor_rec_pct'),
                'fcf': fcf,
                # Ownership
                'shares_out': shares_out,
                'float_shares': float_shares,
                'insider_pct': insider_pct,
                'inst_pct': inst_pct,
                'shares_short': shares_short,
                'short_ratio': short_ratio,
                'short_pct_float': short_pct_float,
                'share_turnover_rate': share_turnover_rate,
                'share_buyback_rate': share_buyback_rate,
                # Insider activity (Form 4)
                'insider_buy_ratio': insider_data.get('insider_buy_ratio') if insider_data and insider_data.get('available') else None,
                'insider_buy_count_90d': insider_data.get('buy_count_90d') if insider_data and insider_data.get('available') else None,
                'insider_sell_count_90d': insider_data.get('sell_count_90d') if insider_data and insider_data.get('available') else None,
                'insider_buy_count_365d': insider_data.get('buy_count_365d') if insider_data and insider_data.get('available') else None,
                'insider_sell_count_365d': insider_data.get('sell_count_365d') if insider_data and insider_data.get('available') else None,
                # Coverage of the counts above: Form 4s filed in the window
                # vs the capped number actually parsed. When total exceeds
                # parsed the counts are a lower bound, not a census.
                'insider_form4_total_365d': insider_data.get('form4_total_365d') if insider_data and insider_data.get('available') else None,
                'insider_form4_parsed': insider_data.get('form4_parsed') if insider_data and insider_data.get('available') else None,
                'insider_net_shares': insider_data.get('net_shares_365d') if insider_data and insider_data.get('available') else None,
                'insider_net_value': insider_data.get('net_value_365d') if insider_data and insider_data.get('available') else None,
                'insider_transactions': (insider_data.get('transactions', [])[:10] if insider_data and insider_data.get('available') else []),
                'roic_by_year': roic_data.get('roic_by_year'),
                'roic_stale': bool(roic_data.get('roic_stale')),
                'roic_no_capital': bool(roic_data.get('roic_no_capital')),
                # Per-year NOPAT / CLOSING invested capital (Moat: Incr ROIC
                # gate — scoring derives incremental ROIC = ΔNOPAT/ΔIC from
                # these; per-year ROIC itself divides by average capital)
                '_nopat_by_year': roic_data.get('nopat_by_year'),
                '_ic_by_year': roic_data.get('invested_capital_by_year'),
                'roic_cv': roic_cv,
                'gross_margin': gross_margin,
                'shareholder_yield': shareholder_yield,
                'div_yield': div_yield,
                'dps': dps,
                'payout_ratio': payout_ratio,
                # Core screen — trailing five-year median of per-year ROIC
                'roic': roic_data.get('roic_median_5y'),
                'wacc': wacc,
                'spread': (roic_data['roic_median_5y'] - wacc
                           if roic_data.get('roic_median_5y') is not None else None),
                'mcap': multiples.get('market_cap'),
                # Time-series cheapness (Valuation: Mult vs Hist gate)
                'mult_vs_hist': mult_vs_hist,
                'mult_hist_years': mult_hist_years,
                # Latest financials (for profit pool analysis)
                'revenue': latest_fins.get('revenue'),
                'operating_income': latest_fins.get('operating_income'),
                'net_income': latest_fins.get('net_income'),
                'operating_margin': (latest_fins['operating_income'] / latest_fins['revenue']
                    if latest_fins.get('operating_income') is not None and latest_fins.get('revenue') and latest_fins['revenue'] > 0
                    else None),
                'er': cost_of_equity,
                're_method': cached['re_method'],
                # Beta diagnostics (Step 4A)
                'beta_raw': beta_diag.get('raw_beta') if beta_diag else None,
                # beta_adjusted is the beta that entered CAPM: precision-
                # weighted (local) or Blume (Yahoo fallback).
                'beta_adjusted': beta_diag.get('shrunk_beta') if beta_diag else None,
                'beta_shrink_weight': beta_diag.get('shrink_weight') if beta_diag else None,
                'beta_r2': beta_diag.get('r_squared') if beta_diag else None,
                'beta_se': beta_diag.get('se_beta') if beta_diag else None,
                'beta_n_obs': beta_diag.get('n_observations') if beta_diag else None,
                'beta_r2_class': beta_diag.get('r2_classification') if beta_diag else None,
                'beta_source': beta_diag.get('beta_source') if beta_diag else None,
                'beta_warnings': (beta_diag.get('warnings') or None) if beta_diag else None,
                # Valuation (Step 5)
                'dcf_fv': dcf_fv,
                'price': current_price,
                'mos': mos,
                'dcf_sens_range': dcf_sens_range,
                'fcf_growth': fcf_growth,
                'analyst_ltg': growth_diag.get('analyst_ltg'),
                'dcf_inputs': growth_diag.get('dcf_inputs'),
                'margin_trend': growth_diag.get('margin_trend'),
                'surprise_avg': growth_diag.get('surprise_avg'),
                'fundamental_growth': growth_diag.get('fundamental_growth'),
                'reinvestment_rate': growth_diag.get('reinvestment_rate'),
                'fundamental_growth_basis_year': growth_diag.get('fundamental_growth_basis_year'),
                'terminal_growth': _get_sector_config(sector)['terminal_growth'],
                'exit_mult_fv': growth_diag.get('exit_mult_fv'),
                'tv_method_spread': growth_diag.get('tv_method_spread'),
                # Valuation envelope (DCF primary leg)
                'dcf_method': growth_diag.get('dcf_method'),
                'dcf_confidence': growth_diag.get('dcf_confidence'),
                'dcf_warnings': growth_diag.get('dcf_warnings'),
                'mc_p10_fv': mc_result['p10_fv'] if mc_result else None,
                'mc_p90_fv': mc_result['p90_fv'] if mc_result else None,
                'mc_cv': mc_result['cv'] if mc_result else None,
                'mc_clip_rate': mc_result['clip_rate'] if mc_result else None,
                'mc_invalid_rate': mc_result['invalid_rate'] if mc_result else None,
                'mc_confidence': (_mc_confidence_label(mc_result['cv'], mc_result.get('clip_rate'),
                                                       mc_result.get('invalid_rate'))
                                  if mc_result and mc_result.get('cv') is not None else None),
                # Diagnostics (2026-11-13): the growth sigma used, the
                # evidence-based one with its basis and parts (used only with
                # MC_GROWTH_SIGMA_EVIDENCE on),
                # the fair value at 21 quantiles (1%..99%, rescaled with any
                # blend; mc_price_pctile is set from them after blending) and
                # each input's share of the spread.
                'mc_growth_sigma': mc_result.get('growth_sigma') if mc_result else None,
                'mc_growth_sigma_evidence': mc_result.get('growth_sigma_evidence') if mc_result else None,
                'mc_growth_sigma_basis': mc_result.get('growth_sigma_basis') if mc_result else None,
                'mc_growth_sigma_parts': mc_result.get('growth_sigma_parts') if mc_result else None,
                'mc_quantiles': mc_result.get('quantiles') if mc_result else None,
                'mc_drivers': mc_result.get('drivers') if mc_result else None,
                'mc_driver_top': (max(mc_result['drivers'], key=mc_result['drivers'].get)
                                  if mc_result and mc_result.get('drivers') else None),
                'ms_diff': ms_diff,
                'ms_fv': ms_fv,
                'ms_pfv': ms_pfv,
                # Multiples (Step 2)
                'pe': multiples.get('pe'),
                'ev_ebitda': multiples.get('ev_ebitda'),
                'enterprise_value': multiples.get('enterprise_value'),
                'pfcf': multiples.get('pfcf'),
                'pb': multiples.get('pb'),
                # Analyst consensus (Step 8)
                'analyst_rec': analyst.get('rec_key', '').upper() if analyst.get('rec_key') else None,
                'num_analysts': analyst.get('num_analysts'),
                'target_mean': analyst.get('target_mean'),
                'target_high': analyst.get('target_high'),
                'target_low': analyst.get('target_low'),
                'earnings_next_date': next_earn.get('earnings_next_date'),
                'earnings_date_est': next_earn.get('earnings_date_est'),
                # Quality (Step 3B)
                'piotroski': piotroski,
                'cash_conv': eq.get('cash_conversion'),
                'accruals': eq.get('accruals_ratio'),
                'rev_cagr': rev_cagr,
                'rev_cagr_5y': rev_cagr_5y,
                'rev_cagr_10y': rev_cagr_10y,
                'fcf_cagr_5y': fcf_cagr_5y,
                'fcf_cagr_10y': fcf_cagr_10y,
                'gross_margin_avg_5y': gross_margin_avg_5y,
                'gross_margin_trend': gross_margin_trend,
                'dividend_cagr_5y': dividend_cagr_5y,
                'shares_cagr_5y': shares_cagr_5y,
                # EDGAR-derived point-in-time FCF (OCF − capex); scoring uses
                # it as a fallback for `fcf` when yfinance has no cash flow.
                # At the run date's rate like the statements (_value_at_spot).
                'fcf_edgar': (None if _edgar_metrics.get('fcf_edgar') is None
                              else _edgar_metrics['fcf_edgar']
                              * (fx_meta.get('fx_rebase_flow') or 1.0)),
                # EDGAR-derived EBIT/interest; scoring uses it as a fallback
                # for `int_cov` when yfinance has no income statement.
                'int_cov_edgar': _edgar_metrics.get('int_cov_edgar'),
                # Fields blanked because their newest year is old; scoring
                # leaves those gates out (config.STALE_GATES_EXCLUDED).
                'stale_edgar_fields': _edgar_metrics.get('stale_edgar_fields'),
                'spin_off': _spin_off,
                # Revenue-growth volatility (Quality: Rev Volatility gate) and
                # the run's risk-free rate (Valuation: FCF Yield gate hurdle).
                'rev_growth_vol': _edgar_metrics.get('rev_growth_vol'),
                # Through-cycle operating margin (Quality: Margin vs Hist gate
                # + normalized-EBIT EPV input)
                'op_margin_avg_10y': _edgar_metrics.get('op_margin_avg_10y'),
                'op_margin_hist_years': _edgar_metrics.get('op_margin_hist_years', 0),
                '_risk_free_rate': risk_free_rate,
                # EDGAR XBRL validation
                'edgar_quality_score': xbrl_validation.get('edgar_quality_score') if xbrl_validation else None,
                'edgar_fields_flagged': xbrl_validation.get('fields_flagged', 0) if xbrl_validation else 0,
                'edgar_discrepancies': xbrl_validation.get('discrepancies', []) if xbrl_validation else [],
                'edgar_history': edgar_history,
                # Balance sheet (Step 3C)
                'int_cov': int_cov,
                'nd_ebitda': nd_ebitda,
                'ebitda': ebitda_val,
                'total_debt': total_debt_val,
                'net_debt': net_debt_val,
                'cash': cash_val,
                'total_liabilities': total_liabilities_val,
                'debt_replaced': _debt_swap['reason'] if _debt_swap else None,
                'debt_partial': bool((yf_data.get('info') or {}).get(INFO_PARTIAL_DEBT)),
                'debt_source': debt_source,
                # Traditional ratios
                'roe': ratios.get('ROE'),
                'de': ratios.get('Debt-to-Equity'),
                'cr': ratios.get('Current Ratio'),
                'roa': ratios.get('ROA'),
                # Macro overlay
                'macro_regime': macro_regime_result['regime'] if macro_regime_result else None,
                'macro_composite': macro_regime_result['composite_score'] if macro_regime_result else None,
                'macro_erp': effective_erp,
                'sector_headwinds': sector_signals.get(sector, {}).get('headwinds', []),
                'sector_tailwinds': sector_signals.get(sector, {}).get('tailwinds', []),
                'news_headlines': ticker_news,
                'news_sentiment': news_sentiment,
                'legal_filings': legal_data.get('filings', []),
                'legal_count': legal_data.get('count', 0),
                'legal_latest': legal_data.get('latest_date'),
                'suppliers': supply_data.get('suppliers', []),
                'customers': supply_data.get('customers', []),
                'supply_chain_available': supply_data.get('available', False),
                'finnhub_peers': finnhub_peers,
                # DDM (Dividend Discount Model)
                'ddm_eligible': ddm_result.get('ddm_eligible', False),
                'ddm_reason': ddm_result.get('ddm_reason'),
                'ddm_fv': ddm_result.get('ddm_fv'),
                'ddm_h_fv': ddm_result.get('ddm_h_fv'),
                'ddm_growth': ddm_result.get('ddm_growth'),
                'ddm_div_cagr': ddm_result.get('ddm_div_cagr'),
                'ddm_sustainable_growth': ddm_result.get('ddm_sustainable_growth'),
                'ddm_payout_flag': ddm_result.get('ddm_payout_flag', False),
                'ddm_consecutive_years': ddm_result.get('ddm_consecutive_years'),
                'ddm_mc_median': ddm_result.get('ddm_mc_median'),
                'ddm_mc_p10': ddm_result.get('ddm_mc_p10'),
                'ddm_mc_p90': ddm_result.get('ddm_mc_p90'),
                'ddm_mc_cv': ddm_result.get('ddm_mc_cv'),
                'ddm_mc_clip_rate': ddm_result.get('ddm_mc_clip_rate'),
                'ddm_mc_invalid_rate': ddm_result.get('ddm_mc_invalid_rate'),
                'ddm_confidence': ddm_result.get('ddm_confidence'),
                'ddm_warnings': ddm_result.get('ddm_warnings'),
                # Reverse DCF
                'implied_growth': rev_dcf['implied_growth'] if rev_dcf and rev_dcf.get('converged') else None,
                'implied_vs_estimated': ((rev_dcf['implied_growth'] - fcf_growth)
                    if rev_dcf and rev_dcf.get('converged')
                    and fcf_growth is not None else None),
                # EPV (Earnings Power Value)
                'epv_fv': epv_fv,
                'epv_pfv': (current_price / epv_fv
                    if (epv_fv and current_price and epv_fv > 0) else None),
                'epv_mos': ((epv_fv - current_price) / epv_fv
                    if (epv_fv and current_price and epv_fv > 0) else None),
                'epv_growth_fv': epv_growth_fv,
                # 'normalized' (10y-avg margin × current revenue) or 'point'
                'epv_ebit_source': _epv_ebit_source,
                'epv_tax_source': _epv_tax_source,
                # 'equity' for a lender (earnings / cost of equity, no
                # debt-cash bridge), else 'enterprise'.
                'epv_bridge': 'equity' if _epv_lender else 'enterprise',
                'epv_growth_basis': (_epv_growth_basis
                    if epv_growth_fv is not None else None),
                'epv_confidence': (epv_valuation.confidence
                    if epv_valuation is not None and epv_fv is not None else None),
                'epv_warnings': (list(epv_valuation.warnings)
                    if epv_valuation is not None else []),
                # RIM (Residual Income Model)
                'rim_fv': rim_fv,
                'rim_book_source': _rim_book_source,
                'rim_mos': ((rim_fv - current_price) / rim_fv
                    if (rim_fv and current_price and rim_fv > 0) else None),
                'rim_confidence': rim_valuation.confidence if rim_fv is not None else None,
                'rim_warnings': list(rim_valuation.warnings),
                # NAV (Tangible Book Value)
                'tangible_book_per_share': tangible_book_per_share,
                'nav_fv': nav_fv,
                'nav_mos': nav_mos,
                'p_tbv': p_tbv,
                # Raw sign-preserving TBV/share: lets scoring distinguish
                # "negative tangible book" (P/TBV structurally inapplicable)
                # from "balance sheet missing" (N/A scores worst)
                'tangible_book_ps': tangible_book_ps,
                # Altman Z-Score
                'altman_z': altman_z,
                'altman_z_zone': altman_z_zone,
                # Beneish M-Score
                'beneish_m': beneish['m_score'] if beneish else None,
                'beneish_flag': beneish['manipulation_flag'] if beneish else None,
                # DuPont Decomposition
                'dupont_margin': dupont['margin'] if dupont else None,
                'dupont_turnover': dupont['turnover'] if dupont else None,
                'dupont_leverage': dupont['leverage'] if dupont else None,
                # 52-Week Range
                'high_52w': high_52w,
                'low_52w': low_52w,
                'pct_from_52w_high': pct_from_52w_high,
                'pct_from_52w_low': pct_from_52w_low,
                'range_52w_position': range_52w_position,
                # Balance sheet risk flags
                'goodwill_pct': goodwill_pct,
                'rd_intensity': rd_intensity,
                'sga_pct_rev': sga_pct_rev,
                'sga_yoy_change': sga_yoy_change,
                # --- Price-history signals ---
                'realized_vol':    round(_ticker_realized_vol, 4) if _ticker_realized_vol is not None else None,
                'drawdown_2008':   round(_ticker_dd_2008, 4) if _ticker_dd_2008 is not None else None,
                'drawdown_2020':   round(_ticker_dd_2020, 4) if _ticker_dd_2020 is not None else None,
                'drawdown_2022':   round(_ticker_dd_2022, 4) if _ticker_dd_2022 is not None else None,
                'rolling_betas':   _rolling_beta_diag or None,
                # --- Market & risk metrics (momentum / liquidity) ---
                **_round_price_metrics(_price_metrics),
            }
            # Rating set later by score_and_rate from composite score plus critical caps
            row['rating'] = None
            row['_provenance'] = _prov.ticker_block(ticker)
            results.append(row)
            if checkpoint is not None:
                checkpoint.record_phase2(ticker, row)
        except Exception as e:
            print(f"  Error analyzing {ticker}: {e}")
        finally:
            # Drop the heavy yf_data reference now that this ticker is done
            if ticker in screen_cache:
                screen_cache[ticker].pop('yf_data', None)
            sys.stdout.flush()

    if _pool is not None:
        _pool.shutdown(wait=True, cancel_futures=True)

    # All per-ticker analysis complete — release remaining caches
    screen_cache.clear()
    yf_client.evict_financials()
    gc.collect()
    return results


def _collapse_listings(results, issuer_map, prov=None):
    """Keep one row per issuer (data/issuers.py), in place; ``{folded: kept}``.

    Runs first in post-processing: every row has its dollar volume by now,
    which picks the line to keep, and nothing cross-sectional — sector
    medians, peer percentiles, profit pools, scoring — has run yet.
    """
    if not issuer_map:
        return {}
    kept, folded = collapse_duplicate_listings(results, issuer_map)
    if not folded:
        return {}
    results[:] = kept
    preferred = sorted(t for t, k in folded.items() if k is None)
    merged = {t: k for t, k in folded.items() if k is not None}
    for gone, keep in sorted(merged.items()):
        logger.info("%s: folded into %s (same issuer)", gone, keep)
        if prov is not None:
            prov.record_event('listing_folded', gone, 'sec_issuers', {'kept': keep})
    for gone in preferred:
        logger.info("%s: dropped (OTC preferred/convertible symbol)", gone)
        if prov is not None:
            prov.record_event('listing_dropped_preferred', gone, 'sec_issuers')
    print(f"Listings: kept one line per issuer — folded {len(merged)} duplicate "
          f"listing(s) into {len(set(merged.values()))} issuer(s); dropped "
          f"{len(preferred)} OTC preferred symbol(s)")
    return folded


def needs_own_enterprise_value(r):
    """Whether yfinance's EV cannot be taken for row *r*: statements in a
    currency other than dollars, or a company domiciled outside the US
    (a missing country counts as US)."""
    if (r.get('currency_financial') or 'USD') != 'USD':
        return True
    country = r.get('country')
    return bool(country) and country != 'United States'


def apply_usd_enterprise_value(results):
    """A foreign filer's enterprise value in dollars: market cap plus net
    debt, both of which the run converts; and its EV/EBITDA on that EV.

    yfinance's ``enterpriseValue`` is not in dollars for these rows and not
    on one basis either: KEP's is in won (7,680x market cap plus net debt),
    YPF's in pesos, and ASML's and TSM's match neither currency. It fed the
    EBIT/EV gate (ASML and KEP failed it at ~0.0001) and the profit pool's
    price. Net debt is the figure the DCF's equity bridge already uses.

    yfinance's ``enterpriseToEbitda`` is built from that same EV, so it is
    replaced too (RELX read 91x, ASML 1,886x): the dollar EV over the row's
    ``ebitda``, the latest year's operating income plus D&A from the
    converted statements (the figure Net Debt/EBITDA divides by). Left as
    the reported ratio, it gave the DCF's multiples check an EBITDA of
    EV / 91 and cut RELX's fair value from $48 to $28 on 2026-12-21. No
    positive EBITDA, or a row without one, gets None, as yfinance gives
    loss-makers; so does a lender (``is_balance_sheet_financial``, the
    sector pages' rule), whose EBITDA means nothing and to which yfinance
    gives none at home (1 of 237 US regional banks). The reported ratio is
    kept as ``_ev_ebitda_reported``.

    The same holds for a company domiciled outside the US that reports in
    dollars (``needs_own_enterprise_value``): 42 of 452 on 2026-12-21 had a
    yfinance EV over twice market cap plus net debt (NICE 28x, ARGX 26x,
    DEO 14x, HSBC 8x, BUD 4.6x, BP 3.7x), which read as hundreds of
    billions of net debt in the DCF's multiples check.

    US dollar filers keep yfinance's figures: theirs are in dollars, and
    where EV differs from market cap plus net debt it is mostly lease
    liabilities, a question of method rather than units. A row taking its
    own EV without both figures gets None, not the reported number. The reported value is
    kept as ``_ev_reported``. Idempotent: run before the valuation blend
    and again after the market-cap guard, which can recover ``mcap``."""
    for r in results:
        if not needs_own_enterprise_value(r):
            continue
        if '_ev_reported' not in r:
            r['_ev_reported'] = r.get('enterprise_value')
        if '_ev_ebitda_reported' not in r:
            r['_ev_ebitda_reported'] = r.get('ev_ebitda')
        mc, nd = r.get('mcap'), r.get('net_debt')
        ok = (isinstance(mc, (int, float)) and mc > 0
              and isinstance(nd, (int, float)) and mc + nd > 0)
        ev = (mc + nd) if ok else None
        r['enterprise_value'] = ev
        eb = r.get('ebitda')
        r['ev_ebitda'] = (round(ev / eb, 3)
                          if ev is not None and isinstance(eb, (int, float)) and eb > 0
                          and not is_balance_sheet_financial(r)
                          else None)


def _run_postprocess(results, ms_pfv_data, _carry_prior_rows,
                     issuer_map=None, prov=None):
    """Sector comparisons, valuation blends, profit pools, scoring, sizing."""
    _collapse_listings(results, issuer_map, prov)
    apply_usd_enterprise_value(results)
    # -----------------------------------------------------------------------
    # Post-processing: sector-median EV/EBITDA comparison + DCF cross-check
    # -----------------------------------------------------------------------

    # 1. Compute sector median EV/EBITDA
    _sector_ee = {}
    for r in results:
        s, ee = r.get('sector'), r.get('ev_ebitda')
        if s and ee and 0 < ee < EV_EBITDA_OUTLIER_MAX:  # filter outliers
            _sector_ee.setdefault(s, []).append(ee)
    sector_median_ee = {s: _median(v) for s, v in _sector_ee.items() if len(v) >= MIN_SECTOR_STOCKS}

    for r in results:
        s = r.get('sector')
        ee = r.get('ev_ebitda')
        med = sector_median_ee.get(s)
        r['_sector_median_ee'] = med
        r['_ee_vs_sector'] = (ee / med - 1) if ee and med and med > 0 else None

        # Stash the pristine DCF before ANY blend overwrites r['dcf_fv'].
        # fv_dispersion keys off this so the DDM leg (blended into dcf_fv
        # below) isn't double-counted, which would mute the disagreement gate
        # for exactly the dividend payers where DCF and DDM diverge.
        r['_dcf_fv_preblend'] = r.get('dcf_fv')

        # 2. DCF cross-check: compute multiples-implied fair value from sector median
        # If DCF FV > 1.5× multiples FV, blend toward multiples (40% weight)
        # This reins in over-estimates where DCF extrapolates peak FCF
        ev_raw = r.get('enterprise_value')
        ev_eb = r.get('ev_ebitda')
        dcf_fv = r.get('dcf_fv')
        price = r.get('price')
        shares = r.get('shares_out')

        if (ev_raw and ev_eb and ev_eb > 0 and med and shares and shares > 0
                and dcf_fv and price):
            ebitda = ev_raw / ev_eb
            multiples_ev = med * ebitda
            # Net debt = EV − equity market cap; price is guaranteed here, so
            # no falsy-price fallback that would set net_debt = full EV.
            # A row whose EV is its own (apply_usd_enterprise_value) gets its
            # own net debt and EBITDA back here.
            net_debt = ev_raw - (price * shares)
            multiples_fv = (multiples_ev - net_debt) / shares
            if multiples_fv > 0:
                r['_multiples_fv'] = multiples_fv
                # Blend when DCF is significantly above multiples-implied value
                # BUT only when DCF > price (model sees upside → possible over-estimate).
                # If DCF < price the model already under-values; pulling down worsens it.
                if dcf_fv > multiples_fv * BLEND_TRIGGER and price and dcf_fv > price:
                    blended = BLEND_DCF_WEIGHT * dcf_fv + BLEND_MULT_WEIGHT * multiples_fv
                    blend_ratio = blended / dcf_fv if dcf_fv > 0 else 1.0
                    r['dcf_fv'] = blended
                    # Recompute dependent fields
                    if blended > 0:
                        r['mos'] = (blended - price) / blended
                    # Scale the whole uncertainty band (sens range + MC
                    # percentiles) so bear/bull and P10/P90 stay consistent.
                    _rescale_fv_band(r, blend_ratio)
                    r['_blended'] = True
                else:
                    r['_blended'] = False
            else:
                r['_multiples_fv'] = None
                r['_blended'] = False
        else:
            r['_multiples_fv'] = None
            r['_blended'] = False

        # Recompute Morningstar fields after potential blending
        ms_pfv_val = ms_pfv_data.get(r['ticker'])
        if ms_pfv_val and price:
            ms_fv = price / ms_pfv_val
            if ms_fv > 0:
                r['ms_fv'] = ms_fv
                r['ms_pfv'] = ms_pfv_val
                if r.get('dcf_fv'):
                    r['ms_diff'] = (r['dcf_fv'] / ms_fv) - 1

    # DDM blending: for eligible stocks, blend 70% DCF + 30% DDM — but only
    # when the DDM is trustworthy. An unfunded dividend (payout > 100%) or a
    # DDM that disagrees with the DCF by more than the divergence threshold is
    # NOT blended in; the flags stop being cosmetic. When blended, the whole
    # uncertainty band is rescaled like the multiples blend does.
    for r in results:
        r['_blended_method'] = 'DCF'
        r['_ddm_low_confidence'] = False
        if r.get('ddm_eligible') and r.get('ddm_fv') and r.get('dcf_fv'):
            ddm_fv = r['ddm_fv']
            dcf_fv = r['dcf_fv']
            if ddm_fv > 0 and dcf_fv > 0:
                avg_fv = (dcf_fv + ddm_fv) / 2.0
                divergence = abs(dcf_fv - ddm_fv) / avg_fv if avg_fv > 0 else 0
                low_confidence = (divergence > DDM_DIVERGENCE_THRESHOLD
                                  or bool(r.get('ddm_payout_flag')))
                r['_ddm_low_confidence'] = low_confidence
                if not low_confidence:
                    blended = DCF_BLEND_WEIGHT_WITH_DDM * dcf_fv + DDM_BLEND_WEIGHT * ddm_fv
                    blend_ratio = blended / dcf_fv if dcf_fv > 0 else 1.0
                    r['dcf_fv'] = blended
                    r['_blended_method'] = 'DCF+DDM'
                    price = r.get('price')
                    if price and blended > 0:
                        r['mos'] = (blended - price) / blended
                    _rescale_fv_band(r, blend_ratio)

    # Price position in the (now final) fair-value distribution.
    for r in results:
        _set_mc_price_position(r)

    # Rating is set downstream by score_and_rate from composite score plus critical caps

    # -----------------------------------------------------------------------
    # Profit pool analysis (sector-level revenue/profit concentration)
    # Must run BEFORE screening matrix so pp_multiple is available for gates
    # -----------------------------------------------------------------------
    # 1. Aggregate sector totals
    _sector_rev = {}     # sector → total revenue
    _sector_opinc = {}   # sector → total operating income (clamped ≥0)
    _sector_tickers = {} # sector → [(ticker, revenue, operating_income)]
    # A row joins the pool only with both revenue and operating income, so
    # revenue shares and profit shares are measured over the same companies
    # (a revenue-only row used to widen the revenue denominator alone).
    for r in results:
        s = r.get('sector')
        rev = r.get('revenue')
        opinc = r.get('operating_income')
        if s and rev and rev > 0 and opinc is not None:
            _sector_rev[s] = _sector_rev.get(s, 0) + rev
            _sector_opinc[s] = _sector_opinc.get(s, 0) + max(opinc, 0)
            _sector_tickers.setdefault(s, []).append((r['ticker'], rev, opinc))

    # 2. Sector-level operating margin median
    _sector_opm = {}
    for r in results:
        s = r.get('sector')
        opm = r.get('operating_margin')
        if s and opm is not None:
            _sector_opm.setdefault(s, []).append(opm)
    sector_median_opm = {s: _median(v) for s, v in _sector_opm.items()
                         if len(v) >= MIN_SECTOR_STOCKS}

    _industry_conc = industry_concentration(results)

    # 3. Per-ticker profit pool metrics
    for r in results:
        s = r.get('sector')
        rev = r.get('revenue')
        opinc = r.get('operating_income')

        # Revenue share (fraction of sector total revenue in analysis universe)
        sec_rev = _sector_rev.get(s, 0)
        r['pp_revenue_share'] = ((rev / sec_rev)
                                 if (rev and sec_rev > 0 and opinc is not None)
                                 else None)

        # Profit share (fraction of sector total operating income)
        sec_opinc = _sector_opinc.get(s, 0)
        r['pp_profit_share'] = (max(opinc, 0) / sec_opinc
                                if (opinc is not None and sec_opinc > 0) else None)

        # Profit pool multiple = profit_share / revenue_share
        # > 1 means disproportionate profit capture; < 1 means under-earning
        # ps == 0.0 (zero/negative operating income) is a real value — 0.00x,
        # maximal under-earning — not missing data, so test `is not None`
        # rather than truthiness (which rendered 125+ loss-makers as N/A).
        rs = r.get('pp_revenue_share')
        ps = r.get('pp_profit_share')
        r['pp_multiple'] = (ps / rs) if (ps is not None and rs and rs > 0) else None

        # Margin advantage vs sector median operating margin
        opm = r.get('operating_margin')
        med_opm = sector_median_opm.get(s)
        r['pp_margin_advantage'] = ((opm - med_opm)
                                    if (opm is not None and med_opm is not None) else None)
        r['_sector_median_opm'] = med_opm

        # Sector-level concentration metrics (same for all tickers in sector)
        tickers_in_sector = _sector_tickers.get(s, [])
        if len(tickers_in_sector) >= 3 and sec_rev > 0:
            shares = [(t_rev / sec_rev) for _, t_rev, _ in tickers_in_sector]
            r['pp_sector_hhi'] = round(sum(sh ** 2 for sh in shares), 4)
            top4 = sorted(shares, reverse=True)[:4]
            r['pp_sector_cr4'] = round(sum(top4), 4)
            r['pp_sector_count'] = len(tickers_in_sector)
        else:
            r['pp_sector_hhi'] = None
            r['pp_sector_cr4'] = None
            r['pp_sector_count'] = len(tickers_in_sector) if tickers_in_sector else 0

        # Industry concentration: what the HHI cut-offs are read against
        ind = _industry_conc.get((s, r.get('industry'))) or {}
        r['pp_industry_hhi'] = ind.get('hhi')
        r['pp_industry_cr4'] = ind.get('cr4')
        r['pp_industry_count'] = ind.get('count', 0)
        r['pp_industry_share'] = (rev / ind['revenue']
                                  if ind and rev and rev > 0 and opinc is not None else None)

    apply_mcap_integrity_guard(results, _carry_prior_rows)
    apply_usd_enterprise_value(results)

    score_and_rate(results)

    # Position sizing and concentration analysis
    weights = position_sizes(results)
    for r in results:
        r['position_weight'] = weights.get(r['ticker'])
    picks = [r for r in results if r.get('rating') in ('BUY', 'LEAN BUY')]
    concentration = concentration_analysis(picks)
    if concentration.get('concentration_flag'):
        # Weights are over the picks that have a sector; say how many had none.
        gap = concentration.get('n_unclassified') or 0
        print(f"\n  Portfolio concentration warning: {concentration['top_sector']} "
              f"= {concentration['top_sector_weight']:.0%} "
              f"(HHI={concentration['hhi']:.2f})"
              + (f" ({gap} of {len(picks)} picks without sector data)" if gap else ''))
    return {'sector_median_ee': sector_median_ee,
            'sector_median_opm': sector_median_opm}


# Labour matters in a legal filing's text. Whole terms only: bare "employment"
# and "strike" flagged executive employment agreements and a zero-strike call
# on every one of 2026-11-06's 11 flagged rows, and bare "union" or "class
# action" would catch credit unions and securities suits.
_EMPLOYMENT_LEGAL_RE = re.compile(
    r'\b(?:labou?r (?:dispute|union|strike|relations board|law|claim)s?'
    r'|trade unions?|collective bargaining|work stoppages?|nlrb'
    r'|wages?|wrongful termination|hostile work|harassment|layoffs?'
    r'|(?:employee|employment) (?:class action|litigation|lawsuit|claim)s?'
    r'|(?<!price )discrimination)\b')


def _run_narratives(results, args, sector_etf_data, macro_regime_result,
                    commodity_data, sector_median_ee, sector_median_opm):
    """Peer percentiles, culture and stock narratives, and the final sort."""
    # -----------------------------------------------------------------------
    # Peer percentile ranking (sector-relative position for key metrics)
    # -----------------------------------------------------------------------
    _peer_metrics = ['roic', 'gross_margin', 'rev_cagr', 'nd_ebitda', 'piotroski',
                     'rd_intensity', 'goodwill_pct', 'operating_margin', 'pp_multiple']
    _peer_buckets = {}  # metric → sector → sorted list of values
    for metric in _peer_metrics:
        _peer_buckets[metric] = {}
        for r in results:
            s = r.get('sector')
            v = r.get(metric)
            if s and isinstance(v, (int, float)) and not isinstance(v, bool):
                _peer_buckets[metric].setdefault(s, []).append(v)
        for s in _peer_buckets[metric]:
            _peer_buckets[metric][s].sort()

    for r in results:
        s = r.get('sector')
        for metric in _peer_metrics:
            vals = _peer_buckets[metric].get(s, [])
            v = r.get(metric)
            if v is not None and len(vals) >= 3:
                # Percentile: fraction of peers this value exceeds
                below = sum(1 for x in vals if x < v)
                pctile = below / len(vals)
                r[f'_peer_pctile_{metric}'] = round(pctile, 2)
            else:
                r[f'_peer_pctile_{metric}'] = None

    # -----------------------------------------------------------------------
    # Culture narrative: workforce productivity, pay, ownership culture
    # -----------------------------------------------------------------------
    # Step 1 — derive per-employee metrics
    for r in results:
        emp     = r.get('employees')
        rev     = r.get('revenue')
        fcf_val = r.get('fcf')
        ceo_pay = r.get('ceo_total_pay')
        sbc     = r.get('sbc')

        rpe = (rev / emp) if (emp and rev and rev > 0) else None
        r['revenue_per_emp'] = rpe
        r['fcf_per_emp']  = (fcf_val / emp) if (emp and fcf_val is not None) else None
        r['ceo_pay_ratio'] = (ceo_pay / rpe) if (ceo_pay and rpe and rpe > 0) else None
        r['sbc_per_emp']   = (sbc / emp) if (sbc and emp) else None

    # Step 2 — sector-percentile buckets for revenue per employee
    _cult_sector_rpe: dict = {}
    for r in results:
        s, rpe = r.get('sector'), r.get('revenue_per_emp')
        if s and rpe and rpe > 0:
            _cult_sector_rpe.setdefault(s, []).append(rpe)
    for s in _cult_sector_rpe:
        _cult_sector_rpe[s].sort()

    # Step 3 — multi-year trend from EDGAR revenue history. Only today's
    # headcount is known, so it cancels: rpe_cagr is revenue CAGR.
    for r in results:
        emp = r.get('employees')
        if not emp:
            r['rpe_cagr'] = None
            continue
        rev_hist = _flow_to_annual((r.get('edgar_history') or {}).get('revenue_history') or {})
        years = sorted(rev_hist.keys())
        if len(years) >= 3:
            earliest = rev_hist[years[0]]
            latest   = rev_hist[years[-1]]
            n_years  = years[-1] - years[0]
            # BOTH endpoints must be positive. A negative latest-year revenue
            # is real (HBNC booked -$27.0M for FY2025 on a securities-portfolio
            # restructuring loss) and makes the ratio negative — and a negative
            # base raised to a fractional power returns a COMPLEX number in
            # Python 3 rather than raising, which then propagates all the way
            # to the JSON writers. A CAGR across zero is undefined anyway, so
            # the correct result is None.
            if earliest and latest and earliest > 0 and latest > 0 and n_years > 0:
                rpe_earliest = earliest / emp
                rpe_latest   = latest   / emp
                r['rpe_cagr'] = (rpe_latest / rpe_earliest) ** (1 / n_years) - 1
            else:
                r['rpe_cagr'] = None
        else:
            r['rpe_cagr'] = None

    # Step 4 — employment-related legal flag
    for r in results:
        filings = r.get('legal_filings') or []
        flag = False
        for f in filings:
            text = ' '.join([
                (f.get('description') or ''),
                (f.get('summary') or ''),
            ]).lower()
            if _EMPLOYMENT_LEGAL_RE.search(text):
                flag = True
                break
        r['employment_legal_flag'] = flag

    # Step 5 — layoff / culture news signal.
    # The keyword sets these two booleans come from now live in
    # data/news_tags.py, which tags every headline at fetch time for the
    # report's event chips; the `layoffs` and `culture_award` entries there
    # are the verbatim sets that used to sit here, and
    # tests/test_news_tags.py pins them against a real-headline corpus
    # because layoff_news_signal is a published column that
    # models/narrative.py turns into a headwind. The tag_headline() fallback
    # covers rows restored from a checkpoint written before tagging.
    for r in results:
        tags = set()
        for h in (r.get('news_headlines') or []):
            tags.update(h.get('tags') or tag_headline(h.get('title') or ''))
        r['layoff_news_signal'] = 'layoffs' in tags
        r['culture_award_signal'] = 'culture_award' in tags

    # Step 6 — plain-English narrative
    def _fmt_emp(n):
        if n >= 1_000_000: return f"{n / 1_000_000:.1f}M"
        if n >= 1_000:     return f"{n // 1_000:,}K"
        return str(n)

    def _fmt_money(v):
        if abs(v) >= 1_000_000: return f"${v / 1_000_000:.1f}M"
        if abs(v) >= 1_000:     return f"${v / 1_000:.0f}K"
        return f"${v:.0f}"

    for r in results:
        s         = r.get('sector') or 'its sector'
        emp       = r.get('employees')
        rpe       = r.get('revenue_per_emp')
        rpe_cagr  = r.get('rpe_cagr')
        fcf_pe    = r.get('fcf_per_emp')
        ceo_ratio = r.get('ceo_pay_ratio')
        sbc_pe    = r.get('sbc_per_emp')
        rd        = r.get('rd_intensity')
        crisk     = r.get('compensation_risk')
        gd_rating = r.get('glassdoor_rating')
        gd_ceo    = r.get('glassdoor_ceo_pct')
        gd_rec    = r.get('glassdoor_rec_pct')
        emp_legal = r.get('employment_legal_flag', False)
        layoff    = r.get('layoff_news_signal', False)
        cult_award = r.get('culture_award_signal', False)

        sector_rpes = _cult_sector_rpe.get(r.get('sector'), [])
        rpe_pct = None
        if rpe and len(sector_rpes) >= 3:
            rpe_pct = sum(1 for x in sector_rpes if x < rpe) / len(sector_rpes)

        sentences = []

        # --- Glassdoor (highest credibility — leads if available) ---------
        if gd_rating is not None:
            stars = f"{gd_rating:.1f}/5"
            rec_str = f", with {gd_rec}% of employees recommending it to a friend" if gd_rec else ""
            ceo_str = f" and {gd_ceo}% CEO approval" if gd_ceo else ""
            sentences.append(
                f"Glassdoor-rated {stars}{rec_str}{ceo_str}."
            )

        # --- Workforce size -----------------------------------------------
        if emp:
            sentences.append(f"Employs approximately {_fmt_emp(emp)} people.")

        # --- Revenue per employee with trend -----------------------------
        if rpe and rpe_pct is not None:
            if rpe_pct >= 0.75:   pct_desc = "top quartile"
            elif rpe_pct >= 0.50: pct_desc = "above the sector median"
            elif rpe_pct >= 0.25: pct_desc = "below the sector median"
            else:                 pct_desc = "bottom quartile"
            trend_str = ""
            if rpe_cagr is not None:
                if rpe_cagr > 0.05:
                    trend_str = f", with revenue growing {rpe_cagr:.0%}/yr across its filed history"
                elif rpe_cagr < -0.05:
                    trend_str = f", with revenue falling {abs(rpe_cagr):.0%}/yr across its filed history"
            sentences.append(
                f"Revenue per employee of {_fmt_money(rpe)} ranks in the "
                f"{pct_desc} among {s} peers{trend_str}."
            )
        elif rpe:
            sentences.append(f"Revenue per employee is {_fmt_money(rpe)}.")

        # --- FCF per employee --------------------------------------------
        if fcf_pe and fcf_pe > 0 and emp:
            sentences.append(
                f"Each employee generates {_fmt_money(fcf_pe)} of free cash flow annually."
            )

        # --- SBC per employee (ownership culture) ------------------------
        if sbc_pe and sbc_pe > 0:
            sentences.append(
                f"Stock-based compensation of {_fmt_money(sbc_pe)} per employee "
                f"reflects an ownership culture."
            )

        # --- CEO pay alignment -------------------------------------------
        if ceo_ratio is not None:
            if ceo_ratio <= 10:   ratio_desc = "modest"
            elif ceo_ratio <= 30: ratio_desc = "reasonable"
            elif ceo_ratio <= 75: ratio_desc = "elevated"
            elif ceo_ratio <= 150: ratio_desc = "high"
            else:                  ratio_desc = "very high"
            sentences.append(
                f"CEO compensation is {ceo_ratio:.0f}\u00d7 revenue per employee "
                f"({ratio_desc} relative to workforce productivity)."
            )

        # --- yfinance compensation risk ----------------------------------
        if crisk is not None:
            if crisk <= 3:
                crisk_desc = "low compensation governance risk"
            elif crisk <= 6:
                crisk_desc = "moderate compensation governance risk"
            else:
                crisk_desc = "elevated compensation governance risk"
            sentences.append(
                f"Governance score flags {crisk_desc} ({crisk}/10)."
            )

        # --- R&D intensity -----------------------------------------------
        if rd and rd > 0.01:
            if rd >= 0.20:   rd_desc = "heavy"
            elif rd >= 0.10: rd_desc = "significant"
            elif rd >= 0.05: rd_desc = "moderate"
            else:            rd_desc = "limited"
            sentences.append(
                f"R&D investment of {rd:.0%} of revenue ({rd_desc}) signals "
                f"commitment to product development and talent."
            )

        # --- Contradiction detection -------------------------------------
        if rpe_pct is not None and rd and rd >= 0.10 and rpe_pct < 0.25:
            sentences.append(
                "Note: heavy R&D investment has not yet translated to "
                "above-average workforce productivity — watch for commercialisation lag."
            )

        # --- External signals --------------------------------------------
        if cult_award:
            sentences.append(
                "Recent news includes recognition as a top employer or culture award."
            )
        if layoff:
            sentences.append(
                "Recent headlines include layoff or workforce-reduction announcements."
            )
        if emp_legal:
            sentences.append(
                "Active legal proceedings include employment or labour-related filings."
            )

        r['culture_narrative'] = " ".join(sentences) if sentences else None

    # -----------------------------------------------------------------------
    # Stock-level narrative (replaces sector-only headwinds/tailwinds)
    # -----------------------------------------------------------------------
    for r in results:
        hw, tw = generate_stock_narrative(
            r,
            sector_data=sector_etf_data if args.macro else None,
            macro_regime_result=macro_regime_result,
            commodity_data=commodity_data,
            sector_medians={'sector_median_ee': sector_median_ee,
                            'sector_median_opm': sector_median_opm},
        )
        r['sector_headwinds'] = hw
        r['sector_tailwinds'] = tw
        r['financial_summary'] = generate_financial_summary(r)

    results.sort(key=lambda r: (r.get('_composite_score') or 0, r.get('spread') or 0), reverse=True)


def _run_validation_stats(results, ms_pfv_data, args, screen_outcomes):
    """Morningstar comparison statistics and validation-cohort stats."""
    # -----------------------------------------------------------------------
    # Morningstar comparison statistics
    # -----------------------------------------------------------------------
    if ms_pfv_data:
        ms_pairs = []
        for r in results:
            pfv_val = ms_pfv_data.get(r['ticker'])
            if pfv_val and r.get('price') and r.get('dcf_fv') and r['dcf_fv'] > 0:
                ms_fv = r['price'] / pfv_val
                if ms_fv > 0:
                    ms_pairs.append((r['dcf_fv'], ms_fv))
        if len(ms_pairs) >= MIN_MORNINGSTAR_SAMPLE:
            model_fvs = [p[0] for p in ms_pairs]
            ms_fvs = [p[1] for p in ms_pairs]
            rel_errors = [(m - ms) / ms for m, ms in ms_pairs]
            mae = sum(abs(e) for e in rel_errors) / len(rel_errors)
            mse = sum(rel_errors) / len(rel_errors)
            within_20 = sum(1 for e in rel_errors if abs(e) <= 0.20) / len(rel_errors)
            ratios_sorted = sorted(m / ms for m, ms in ms_pairs)
            median_ratio = ratios_sorted[len(ratios_sorted) // 2]
            # Spearman rank correlation
            n = len(model_fvs)
            rank_m = rank(model_fvs)
            rank_ms = rank(ms_fvs)
            d_sq = sum((rm - rms) ** 2 for rm, rms in zip(rank_m, rank_ms, strict=False))
            spearman_rho = 1 - (6 * d_sq) / (n * (n ** 2 - 1)) if n > 1 else 0.0

            print(f"\nMorningstar comparison ({len(ms_pairs)} stocks):")
            print(f"  Mean Absolute Error: {mae:.1%}")
            print(f"  Mean Signed Error:   {mse:+.1%} "
                  f"({'overestimates' if mse > 0 else 'underestimates'})")
            print(f"  Within ±20%:         {within_20:.0%}")
            print(f"  Median FV Ratio:     {median_ratio:.2f}")
            print(f"  Spearman ρ:          {spearman_rho:.3f}")

            # Per-group MS comparison (when validation data present)
            if args.validation:
                for grp_name in ('quality', 'poor'):
                    grp_pairs = []
                    for r in results:
                        if r.get('source_group') != grp_name:
                            continue
                        pfv_val = ms_pfv_data.get(r['ticker'])
                        if pfv_val and r.get('price') and r.get('dcf_fv') and r['dcf_fv'] > 0:
                            gms_fv = r['price'] / pfv_val
                            if gms_fv > 0:
                                grp_pairs.append((r['dcf_fv'], gms_fv))
                    if len(grp_pairs) >= 3:
                        grp_rel_errors = [(m - ms) / ms for m, ms in grp_pairs]
                        grp_mae = sum(abs(e) for e in grp_rel_errors) / len(grp_rel_errors)
                        grp_mse = sum(grp_rel_errors) / len(grp_rel_errors)
                        grp_w20 = sum(1 for e in grp_rel_errors if abs(e) <= 0.20) / len(grp_rel_errors)
                        print(f"  {grp_name:>8} ({len(grp_pairs)} stocks): "
                              f"MAE={grp_mae:.1%}  MSE={grp_mse:+.1%}  within20={grp_w20:.0%}")

    if args.validation:
        _print_validation_stats(results, screen_outcomes)


def _make_json_safe(val, _depth=0):
    """Recursively convert a value to a JSON-safe structure (max depth 8)."""
    if _depth > 8:
        return None
    # None and bool must come before int (bool is a subclass of int in Python)
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        # inf/nan are not valid JSON; replace with None (→ JSON null)
        import math
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(val, str):
        return val
    # numpy scalars — np.int64/int32 are NOT subclasses of int;
    # np.float32 is NOT a subclass of float; handle explicitly
    try:
        import numpy as _np
        if isinstance(val, _np.integer):
            return int(val)
        if isinstance(val, _np.floating):
            v = float(val)
            import math
            return None if (math.isnan(v) or math.isinf(v)) else v
        if isinstance(val, _np.bool_):
            return bool(val)
        if isinstance(val, _np.complexfloating):
            val = complex(val)
    except ImportError:
        pass
    # A complex value is always a bug upstream (a negative base raised to a
    # fractional power — see the rpe_cagr guard in _run_narratives). The
    # stringify fallthrough below would silently write
    # "(-0.0877+0.2082j)" into a numeric field, which then poisons the
    # snapshot store's typed column exactly the way a stringified
    # "Infinity" once did. Null it and say so.
    if isinstance(val, complex):
        logger.warning("JSON writer: complex value %r coerced to null "
                       "(upstream growth-rate guard missing)", val)
        return None
    if isinstance(val, dict):
        return {str(k): _make_json_safe(v, _depth + 1) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_make_json_safe(x, _depth + 1) for x in val]
    # pandas Timestamp, Decimal, and other stringifiable types
    try:
        return str(val)
    except Exception:
        # Deliberately silent: per-value guard in the JSON writer;
        # logging here could emit thousands of no-signal lines.
        return None


def _scoring_fingerprint_now():
    """param_set.scoring_fingerprint(), or None (logged) if it fails."""
    try:
        from scripts.param_set import scoring_fingerprint
        return scoring_fingerprint()
    except Exception as e:
        logger.warning('provenance: scoring fingerprint failed (%s)', e)
        return None


def _write_outputs(results, run_start_date, _prov, risk_free_rate,
                   risk_free_rate_source, macro_regime_result, macro_adj,
                   local_rs, prices_dir, sector_etf_data=None, coverage=None,
                   scoring_fp=None):
    """Write the JSON snapshot, provenance events, HTML and Excel reports.

    `scoring_fp` is the fingerprint _main took at startup; None takes it now.
    """
    os.makedirs("output", exist_ok=True)
    today_str = run_start_date.isoformat()  # pin to run-start so a midnight-spanning run stays single-dated
    _run_prov = _prov.run_block(results)
    # Which scoring model rated these rows: the backtest measures each model
    # on its own snapshots (backtest.build_measure_summary), so a weight
    # change never silently pools two models.
    if scoring_fp is None:
        scoring_fp = _scoring_fingerprint_now()
    if scoring_fp is not None:
        _run_prov['scoring'] = scoring_fp
    # How much of the universe this run kept (data/coverage.py): run.sh reads
    # it back to decide whether the night may be published.
    if coverage is not None:
        _run_prov['coverage'] = dict(coverage)

    # Save results as JSON for backtesting pipeline. Written BEFORE the
    # HTML/Excel renders so the Phase-2 snapshot survives a render crash.
    json_filename = os.path.join("output", f"results_{run_start_date.isoformat()}.json")
    json_rows = []
    for r in results:
        jr = {k: _make_json_safe(v) for k, v in r.items()}
        json_rows.append(jr)
    json_meta = {
        'date': run_start_date.isoformat(),
        'risk_free_rate': risk_free_rate,
        'risk_free_rate_source': risk_free_rate_source,
        'count': len(results),
        'provenance': _run_prov,
    }
    if macro_regime_result:
        json_meta['macro_regime'] = macro_regime_result
        json_meta['macro_adjustments'] = macro_adj
        if local_rs:
            json_meta['sector_local_rs'] = local_rs
    json_meta['results'] = json_rows
    write_snapshot_file(json_filename, json_meta)
    _prov.write_events('output')
    # Mirror the snapshot into output/snapshots.duckdb so tomorrow's
    # carry-forward, the report's rating-history readers and the gate N/A
    # report can select a few columns instead of re-parsing this file. The
    # store is a derived index: a failure is logged and never blocks the run.
    if sync_snapshot_file(json_filename, data=json_meta):
        print(f"Snapshot store: {len(json_rows)} rows for {today_str} mirrored to "
              f"output/snapshots.duckdb")

    # Macro Outlook dashboard payload (FRED). Not gated on --macro: the tab
    # is read-only context and the FRED client caches daily. Fails soft —
    # offline or FRED-down runs simply omit the tab.
    macro_dash = None
    try:
        from data.fred_client import FREDClient
        from data.fx_store import FXStore
        from data.macro_client import fetch_yahoo_closes
        from scripts.macro_dashboard import build_macro_payload, make_narrative_client
        macro_dash = build_macro_payload(FREDClient(), macro_regime_result,
                                         macro_adj,
                                         as_of=run_start_date,
                                         sector_data=sector_etf_data,
                                         local_rs=local_rs,
                                         narrative_client=make_narrative_client(),
                                         yahoo=fetch_yahoo_closes,
                                         fx_store=FXStore())
        if macro_dash:
            _n = len(macro_dash['sidecar']['series'])
            _nar = ' + Claude narrative' if macro_dash['sidecar'].get('narrative') else ''
            print(f"Macro dashboard: {_n} series{_nar}")
        else:
            print("Macro dashboard skipped (no FRED data).")
    except Exception as e:
        print(f"Macro dashboard skipped ({e}).")

    html_filename = os.path.join("output", f"stock_analysis_results_{today_str}.html")
    build_html(results, html_filename, prices_dir=prices_dir, run_date=run_start_date,
               run_provenance=_run_prov, macro_payload=macro_dash)
    xlsx_filename = os.path.join("output", f"stock_analysis_results_{today_str}.xlsx")
    build_excel(results, xlsx_filename)

    print(f"\nAnalysis complete. {len(results)} stocks.")
    print(f"  HTML: {html_filename}")
    print(f"  Excel: {xlsx_filename}")
    print(f"  JSON: {json_filename}")


# A share of rows with no price or identity above this is a Yahoo .info
# outage, not the usual handful of thin listings (40-160 a night, 2-6%).
INFO_MISSING_ALERT_SHARE = 0.10


# Change in the number of replaced debts that is worth a line in the summary.
DEBT_REPLACED_JUMP = 0.20
DEBT_REPLACED_JUMP_MIN = 25


def _run_quality_summary(risk_free_rate, risk_free_rate_source,
                         _model_warning_counter, _prov=None, lost_sec=None,
                         results=None, coverage=None, prior_rows=None):
    """End-of-run quality gate: surface substituted/fabricated inputs."""
    # Run-quality gate: surface, in one place, every way this run's numbers
    # rest on substituted rather than observed inputs.
    _log = logging.getLogger('analyze_stock')
    if coverage and coverage.get('degraded'):
        _log.warning(
            'RUN QUALITY: coverage %s — the snapshot holds %d rows against %d on %s '
            '(%.0f%% of the floor\'s %.0f%%): a data source failed for most of the '
            'universe. The archive keeps this run; run.sh does not publish it',
            'DEGRADED', coverage.get('rows', 0), coverage.get('prior_rows', 0),
            coverage.get('prior_date'), (coverage.get('ratio') or 0) * 100,
            coverage.get('min_ratio', 0) * 100)
    if risk_free_rate_source == 'fallback':
        _log.warning(
            'RUN QUALITY: risk-free rate was a hardcoded fallback — every '
            'CAPM/WACC/DCF number this run inherits a fabricated %.2f%% rate',
            risk_free_rate * 100)
    if _prov is not None:
        _beta_fallbacks = {}
        for _ev in getattr(_prov, 'events', []):
            if _ev.get('type') == 'source_fallback' and _ev.get('source') == 'beta':
                _m = (_ev.get('detail') or {}).get('method', 'unknown')
                _beta_fallbacks[_m] = _beta_fallbacks.get(_m, 0) + 1
        if _beta_fallbacks:
            _log.warning(
                'RUN QUALITY: %d tickers priced without a local regression beta '
                '(cost of equity from %s)',
                sum(_beta_fallbacks.values()),
                ', '.join(f'{k}: {v}' for k, v in sorted(_beta_fallbacks.items())))
    if _prov is not None:
        _p2_skips = [_ev for _ev in getattr(_prov, 'events', [])
                     if _ev.get('type') == 'phase2_skip']
        if _p2_skips:
            _log.warning(
                'RUN QUALITY: %d ticker(s) dropped in Phase 2 with no ROIC/WACC '
                '— they are absent from the snapshot entirely, so no gate N/A '
                'figure reflects them. A jump here means a data source '
                'degraded: %s%s',
                len(_p2_skips),
                ', '.join(_ev.get('ticker', '?') for _ev in _p2_skips[:10]),
                ', ...' if len(_p2_skips) > 10 else '')
    if _prov is not None:
        _id_fills = sum(1 for _ev in getattr(_prov, 'events', [])
                        if _ev.get('type') == 'source_fallback' and _ev.get('source') == 'identity')
        if _id_fills:
            _log.warning(
                'RUN QUALITY: %d ticker(s) had an empty Yahoo .info even on the retry; '
                'their sector/industry/country/name come from the prior snapshot and '
                'they have no price', _id_fills)
    if results:
        from models.portfolio_groups import data_missing
        _no_info = [r.get('ticker') for r in results if data_missing(r)]
        if len(_no_info) >= INFO_MISSING_ALERT_SHARE * len(results):
            _log.warning(
                'RUN QUALITY: %d of %d rows (%.0f%%) have no price or identity — a Yahoo '
                '.info outage (2026-09-25 lost 1,548 this way). Their ratings rest on '
                'missing inputs; the portfolio alerts treat them as data gaps: %s%s',
                len(_no_info), len(results), 100 * len(_no_info) / len(results),
                ', '.join(map(str, _no_info[:10])), ', ...' if len(_no_info) > 10 else '')
    if results:
        from collections import Counter
        _now = Counter(r['debt_replaced'] for r in results if r.get('debt_replaced'))
        _was = sum(1 for r in prior_rows or () if r.get('debt_replaced'))
        _split = ', '.join(f'{k} {v}' for k, v in sorted(_now.items()))
        # A night's filings move a handful. No figure from the prior run (the
        # first night, an ad-hoc list): nothing to compare with.
        if _was and abs(_now.total() - _was) > max(DEBT_REPLACED_JUMP_MIN, DEBT_REPLACED_JUMP * _was):
            _log.warning(
                'RUN QUALITY: yfinance supplied the debt of %d SEC filers (%s), against %d in the '
                'prior run: a change in how debt is read, or in what Yahoo answers', _now.total(), _split, _was)
        elif _now:
            _log.info('Debt from yfinance for %d SEC filers (%s); prior run %s',
                      _now.total(), _split, _was or 'not recorded')
    if lost_sec:
        _log.warning(
            'RUN QUALITY: %d ticker(s) lost SEC history (dropped from SEC\'s '
            'ticker map, now yfinance-only): %s%s',
            len(lost_sec), ', '.join(lost_sec[:10]),
            ', ...' if len(lost_sec) > 10 else '')
    if _model_warning_counter.fabricated:
        _log.warning(
            'RUN QUALITY: %d model warnings flagged fabricated/fallback inputs '
            '(see WARNING lines above for tickers affected)',
            _model_warning_counter.fabricated)
    _log.info('Model warnings this run: %d total, %d about fabricated inputs',
              _model_warning_counter.total, _model_warning_counter.fabricated)


class _PhaseClock:
    """Wall clock per pipeline phase.

    `tick(name)` closes the phase that just ran, so a phase costs one line at
    its call site and nothing has to be re-indented into a `with`.
    """

    def __init__(self):
        self._t = time.perf_counter()
        self.phases = []

    def tick(self, name):
        now = time.perf_counter()
        self.phases.append((name, now - self._t))
        self._t = now

    def table(self):
        total = sum(s for _, s in self.phases) or 1.0
        lines = ["\nElapsed by phase:"]
        for name, secs in self.phases:
            lines.append(f"  {name:<22} {secs / 60:8.1f} min  "
                         f"{100 * secs / total:5.1f}%")
        lines.append(f"  {'TOTAL':<22} {total / 60:8.1f} min")
        return "\n".join(lines)

    def as_dict(self):
        return {'phases': [{'name': n, 'seconds': s} for n, s in self.phases],
                'total_seconds': sum(s for _, s in self.phases)}


def _main():
    """Entry point: screen tickers, run DCF analysis, generate reports."""
    _clock = _PhaseClock()
    # Fingerprint the code this process loads, now: it is stamped hours later,
    # and the checkout can move meanwhile. On 2026-10-23 a run that started at
    # 17:07 on 9357ad79c was stamped 386b0005d, merged while it ran, and the
    # gate part of params_hash is read from the source files on disk.
    scoring_fp = _scoring_fingerprint_now()
    setup = _run_setup()
    _clock.tick('setup')
    args = setup['args']
    prices_dir = setup['prices_dir']
    run_start_date = setup['run_start_date']
    _prov = setup['_prov']
    _model_warning_counter = setup['_model_warning_counter']

    _require_yahoo_or_exit()
    macro = _run_macro_setup(args, prices_dir, run_date=run_start_date)
    _clock.tick('macro_setup')
    risk_free_rate = macro['risk_free_rate']
    risk_free_rate_source = macro['risk_free_rate_source']
    macro_regime_result = macro['macro_regime_result']
    macro_adj = macro['macro_adj']
    effective_erp = macro['effective_erp']
    effective_tg_adj = macro['effective_tg_adj']
    effective_wacc_sigma = macro['effective_wacc_sigma']
    effective_growth_sigma_mult = macro['effective_growth_sigma_mult']
    effective_exit_mult_adj = macro['effective_exit_mult_adj']
    effective_growth_weight_shift = macro['effective_growth_weight_shift']
    sector_signals = macro['sector_signals']
    commodity_data = macro['commodity_data']
    sector_etf_data = macro['sector_etf_data']
    local_rs = macro['local_rs']

    universe = _run_build_universe(args)
    _clock.tick('build_universe')
    ms_pfv_data = universe['ms_pfv_data']
    ticker_source = universe['ticker_source']
    all_tickers = universe['all_tickers']

    checkpoint = None
    if not args.no_resume:
        from scripts.run_checkpoint import RunCheckpoint, fingerprint
        checkpoint = RunCheckpoint(run_start_date, fingerprint(run_start_date, args))

    clients = _run_build_clients(run_start_date, yf_delay=args.yf_delay,
                                 prices_dir=prices_dir)
    _clock.tick('build_clients')
    yf_client = clients['yf_client']
    tiingo_client = clients['tiingo_client']
    sec_client = clients['sec_client']
    sec_xbrl_client = clients['sec_xbrl_client']
    lost_sec = _check_lost_sec_tickers(run_start_date, sec_client._cik_map)
    issuer_map = _load_issuer_map()

    phase1 = _run_phase1_screen(args, _prov, all_tickers, ticker_source,
                                yf_client, tiingo_client, sec_xbrl_client,
                                risk_free_rate, effective_erp,
                                checkpoint=checkpoint, prices_dir=prices_dir,
                                phase1_workers=args.phase1_workers)
    _clock.tick('phase1_screen')
    qualifying = phase1['qualifying']
    screen_cache = phase1['screen_cache']
    screen_outcomes = phase1['screen_outcomes']
    _carry_prior_rows = phase1['_carry_prior_rows']

    # Coverage against the prior snapshot (data/coverage.py). Warned here,
    # hours before the outputs, because a Phase 1 that kept a third of the
    # universe is the night's headline and nothing printed it until the
    # run-quality summary on 2026-09-30.
    _prior_meta = prior_snapshot_file('output', run_start_date)
    _prior_rows_n = len(_carry_prior_rows or [])
    _early_cov = coverage_check(len(qualifying), _prior_rows_n,
                                _prior_meta[0] if _prior_meta else None,
                                applicable=not args.tickers)
    if _early_cov['degraded']:
        logger.warning('RUN QUALITY (early): Phase 1 qualified %d tickers against %d rows '
                       'in the prior snapshot %s — %.0f%%, under the %.0f%% floor; '
                       'tonight will not be published unless Phase 2 recovers',
                       len(qualifying), _prior_rows_n, _early_cov['prior_date'],
                       _early_cov['ratio'] * 100, _early_cov['min_ratio'] * 100)

    exit_mults = _run_sector_exit_multiples(qualifying, screen_cache,
                                            effective_exit_mult_adj,
                                            issuer_map=issuer_map)
    _clock.tick('sector_exit_multiples')
    sector_exit_multiples = exit_mults['sector_exit_multiples']
    effective_exit_mult_default = exit_mults['effective_exit_mult_default']

    phase2_clients = _run_build_phase2_clients(sec_client, qualifying,
                                               screen_cache)
    _clock.tick('build_phase2_clients')
    news_client = phase2_clients['news_client']
    supply_client = phase2_clients['supply_client']
    sec_supply_client = phase2_clients['sec_supply_client']
    sec_insider_client = phase2_clients['sec_insider_client']
    culture_client = phase2_clients['culture_client']

    results = _run_phase2_analysis(
        qualifying, screen_cache, prices_dir, ticker_source, ms_pfv_data,
        _prov, yf_client, tiingo_client, news_client, sec_client,
        supply_client, sec_supply_client, sec_xbrl_client, sec_insider_client,
        culture_client, sector_exit_multiples, effective_exit_mult_default,
        effective_erp, effective_tg_adj, effective_wacc_sigma,
        effective_growth_sigma_mult, effective_growth_weight_shift,
        risk_free_rate, macro_regime_result, sector_signals,
        io_workers=args.workers, checkpoint=checkpoint)
    _clock.tick('phase2_analysis')

    post = _run_postprocess(results, ms_pfv_data, _carry_prior_rows,
                            issuer_map=issuer_map, prov=_prov)
    _clock.tick('postprocess')
    sector_median_ee = post['sector_median_ee']
    sector_median_opm = post['sector_median_opm']

    _run_narratives(results, args, sector_etf_data, macro_regime_result,
                    commodity_data, sector_median_ee, sector_median_opm)
    _clock.tick('narratives')

    _run_validation_stats(results, ms_pfv_data, args, screen_outcomes)
    _clock.tick('validation_stats')

    # Before _write_outputs: the snapshot carries the provenance block, so the
    # timings have to be attached while there is still something to attach
    # them to. Phases after this point are printed but not stored.
    _timings = _clock.as_dict()
    _timings['phase1'] = phase1.get('timings')
    _prov.record_timings(_timings)
    coverage = coverage_check(len(results), _prior_rows_n,
                              _prior_meta[0] if _prior_meta else None,
                              applicable=not args.tickers)
    print(format_coverage(coverage))

    _write_outputs(results, run_start_date, _prov, risk_free_rate,
                   risk_free_rate_source, macro_regime_result, macro_adj,
                   local_rs, prices_dir, sector_etf_data=sector_etf_data,
                   coverage=coverage, scoring_fp=scoring_fp)
    if checkpoint is not None:
        # The outputs exist now; saved progress for this date is spent.
        checkpoint.clear()

    _clock.tick('write_outputs')
    _run_quality_summary(risk_free_rate, risk_free_rate_source,
                         _model_warning_counter, _prov, lost_sec=lost_sec,
                         results=results, coverage=coverage, prior_rows=_carry_prior_rows)
    print(_clock.table())


if __name__ == "__main__":
    _main()
