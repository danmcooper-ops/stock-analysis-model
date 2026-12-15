# models/ratios.py
"""Core financial ratios: WACC, ROIC, DuPont decomposition, fundamental growth."""
import warnings as _py_warnings

from models.field_keys import (
    _get, get_total_debt, get_valuation_debt, EQUITY_KEYS, DEBT_KEYS, CASH_KEYS, CURRENT_ASSETS_KEYS,
    CURRENT_LIABILITIES_KEYS, NET_INCOME_KEYS, TOTAL_ASSETS_KEYS,
    OPERATING_INCOME_KEYS, INTEREST_KEYS, DA_KEYS, REVENUE_KEYS,
)


def compute_ratios(financials):
    """Quick ratios: ROE, Debt-to-Equity, Current Ratio, ROA.

    Uses `is not None` for net_income (not truthiness) so negative or zero
    earnings produce a real ROE — a negative ROE is signal, not absence.
    Equity / current_liabilities still need the zero guard for division.
    Returns a dict with the ratios plus a 'warnings' list.
    """
    ratios = {'warnings': []}
    bs = financials.get('balance_sheet')
    inc = financials.get('income_statement')
    if bs is None or inc is None or bs.empty or inc.empty:
        ratios['warnings'].append('balance_sheet or income_statement missing/empty')
        return ratios

    latest_bs = bs.iloc[:, 0]
    latest_inc = inc.iloc[:, 0]

    total_equity = _get(latest_bs, EQUITY_KEYS, allow_zero=False)
    total_assets = _get(latest_bs, TOTAL_ASSETS_KEYS, allow_zero=False)
    total_debt, _debt_source = get_total_debt(financials)
    current_assets = _get(latest_bs, CURRENT_ASSETS_KEYS)
    current_liabilities = _get(latest_bs, CURRENT_LIABILITIES_KEYS, allow_zero=False)
    net_income = _get(latest_inc, NET_INCOME_KEYS)

    if total_equity and net_income is not None:
        ratios['ROE'] = net_income / total_equity
        if ratios['ROE'] < 0:
            ratios['warnings'].append(f"Negative ROE ({ratios['ROE']:.1%})")
        if total_equity < 0:
            ratios['warnings'].append(
                'Negative equity — ROE sign is meaningless (both sides flip)'
            )
    # True Total Debt / Equity (interest-bearing debt, not total liabilities —
    # the total-leverage view lives in dupont_leverage).
    if total_equity and total_debt is not None:
        ratios['Debt-to-Equity'] = total_debt / total_equity
    if current_assets is not None and current_liabilities:
        ratios['Current Ratio'] = current_assets / current_liabilities
    if total_assets and net_income is not None:
        ratios['ROA'] = net_income / total_assets
    return ratios


# Cost-of-debt sanity band, relative to the risk-free rate. Below the floor
# the implied rate reflects legacy low-coupon debt and understates the
# MARGINAL cost of borrowing; above the cap the denominator (period-end
# debt) is almost certainly wrong (debt repaid mid-year, lease interest in
# the numerator, etc.).
KD_SPREAD_CAP = 0.10
TAX_RATE_DEFAULT = 0.21
TAX_RATE_YEARS = 3


def effective_tax_rate(inc, *, max_years=TAX_RATE_YEARS, default=TAX_RATE_DEFAULT):
    """Effective tax rate for the debt tax shield.

    Averages Tax Provision / Pretax Income over the latest ``max_years``
    columns that have POSITIVE pretax income (each clipped to [0, 0.50]).
    Loss years are skipped: dividing a tax benefit by a pretax loss yields a
    positive "rate" that would grant a shield to a firm paying no tax. A
    genuine zero provision on positive pretax income counts as 0%, not as
    missing.

    Returns 0.0 when no positive-pretax year exists in the window but the
    latest year is a known loss (no shield to claim), else ``default``.
    """
    if inc is None or inc.empty:
        return default
    rates = []
    for col_idx in range(min(max_years, inc.shape[1])):
        col = inc.iloc[:, col_idx]
        pretax = _get(col, ['Pretax Income'])
        tax = _get(col, ['Tax Provision'])
        if pretax is None or tax is None or pretax <= 0:
            continue
        rates.append(max(0.0, min(tax / pretax, 0.50)))
    if rates:
        return sum(rates) / len(rates)
    latest_pretax = _get(inc.iloc[:, 0], ['Pretax Income'])
    if latest_pretax is not None and latest_pretax <= 0:
        return 0.0
    return default


def _effective_tax_rate(inc_year):
    """Effective tax rate for ONE income-statement column (per-year NOPAT).

    The multi-year ``effective_tax_rate`` above serves the WACC debt shield,
    where a smoothed rate is wanted; per-year ROIC needs that year's own
    rate so NOPAT and the capital base describe the same period.

    Provision / pretax income, clamped to [0, 0.50]. Falls back to
    TAX_RATE_DEFAULT only when either input is genuinely MISSING (None) or
    pretax income is zero. An explicit zero provision (REITs, NOL users) is
    a real 0% rate, not missing data - the old truthiness test silently
    haircut those filers' NOPAT by 21%.
    """
    tax_provision = _get(inc_year, ['Tax Provision'])
    pretax_income = _get(inc_year, ['Pretax Income'], allow_zero=False)
    if tax_provision is None or pretax_income is None:
        return TAX_RATE_DEFAULT
    return max(0.0, min(tax_provision / pretax_income, 0.50))


def calculate_wacc(financials, cost_of_equity, *,
                   risk_free_rate=None, credit_spread=0.025):
    """
    WACC = (E/V)*Re + (D/V)*Rd*(1-T).
    Uses market cap for equity weight (not book), per worksheet Step 4C.

    Cost of debt = interest expense / AVERAGE debt (latest and prior
    period-end, when a prior column exists) so a mid-year repayment or
    issuance doesn't distort the rate. When ``risk_free_rate`` is given the
    result is clamped to [Rf, Rf + KD_SPREAD_CAP] with a RuntimeWarning on
    either clip: legacy low-coupon debt understates the marginal cost, and
    a rate far above Rf means the denominator is wrong.

    Hardened: when debt exists but interest_expense is missing or zero,
    fall back to cost_of_debt = risk_free_rate + credit_spread instead of
    silently treating debt as free. Pass risk_free_rate from the macro
    context; the default credit_spread is a conservative 2.5%.

    If both interest_expense AND risk_free_rate are missing, falls back
    to cost_of_equity × 0.6 as a last-resort placeholder. WACC may
    misstate cost of capital meaningfully in that case — check upstream
    data quality.

    Tax rate: see ``effective_tax_rate`` (multi-year, positive-pretax only).

    Returns the WACC as a float, or None when equity cannot be sourced.
    """
    bs = financials.get('balance_sheet')
    inc = financials.get('income_statement')
    info = financials.get('info') or {}

    if bs is None or inc is None or bs.empty or inc.empty:
        return None

    latest_bs = bs.iloc[:, 0]
    latest_inc = inc.iloc[:, 0]

    market_cap = info.get('marketCap')
    total_equity_book = _get(latest_bs, EQUITY_KEYS, allow_zero=False)
    total_equity = market_cap if (market_cap and market_cap > 0) else total_equity_book

    total_debt = get_valuation_debt(financials) or 0
    interest_expense = _get(latest_inc, INTEREST_KEYS)

    if not total_equity or total_equity <= 0:
        return None

    total_capital = total_equity + total_debt
    weight_equity = total_equity / total_capital
    weight_debt = total_debt / total_capital

    # Cost of debt — credit-spread fallback when interest expense missing.
    # The old behavior of cost_of_debt = 0 silently understated WACC for any
    # levered firm with a sparse cash-flow statement.
    if total_debt > 0:
        if interest_expense and interest_expense > 0:
            prior_debt = _get(bs.iloc[:, 1], DEBT_KEYS) if bs.shape[1] > 1 else None
            debt_base = ((total_debt + prior_debt) / 2
                         if prior_debt and prior_debt > 0 else total_debt)
            cost_of_debt = interest_expense / debt_base
            if risk_free_rate is not None and risk_free_rate > 0:
                kd_floor, kd_cap = risk_free_rate, risk_free_rate + KD_SPREAD_CAP
                if cost_of_debt < kd_floor:
                    _py_warnings.warn(
                        f'calculate_wacc: implied cost of debt {cost_of_debt:.2%} is '
                        f'below the risk-free rate {kd_floor:.2%} (legacy coupons); '
                        f'floored at Rf for the marginal cost',
                        RuntimeWarning, stacklevel=2)
                    cost_of_debt = kd_floor
                elif cost_of_debt > kd_cap:
                    _py_warnings.warn(
                        f'calculate_wacc: implied cost of debt {cost_of_debt:.2%} '
                        f'exceeds Rf + {KD_SPREAD_CAP:.0%} — interest/debt mismatch '
                        f'(mid-year repayment or lease interest); capped at {kd_cap:.2%}',
                        RuntimeWarning, stacklevel=2)
                    cost_of_debt = kd_cap
        elif risk_free_rate is not None and risk_free_rate > 0:
            cost_of_debt = risk_free_rate + credit_spread
        else:
            _py_warnings.warn(
                'calculate_wacc: no interest expense and no risk-free rate — '
                'cost of debt fabricated as cost_of_equity * 0.6; WACC may '
                'misstate cost of capital',
                RuntimeWarning,
                stacklevel=2,
            )
            cost_of_debt = cost_of_equity * 0.6
    else:
        cost_of_debt = 0

    tax_rate = effective_tax_rate(inc)
    return weight_equity * cost_of_equity + weight_debt * cost_of_debt * (1 - tax_rate)


# Years the newest computable ROIC may trail the newest statement before the
# headline is withheld. Same cutoff as scripts.config.STALE_LAG_YEARS.
ROIC_STALE_LAG_YEARS = 2


def calculate_roic(financials):
    """Per-year ROIC = NOPAT / average invested capital, plus a trailing
    five-year median as the headline figure.

    NOPAT = operating income x (1 - effective tax rate); see
    _effective_tax_rate for the rate. Invested capital = equity + debt -
    cash, where cash prefers the cash-plus-short-term-investments line
    when the statement carries it. The capital base for a year is the
    average of the opening and closing balances (the opening balance is
    the prior column's closing balance); the oldest column, or any year
    whose opening balance is non-positive, falls back to closing capital.
    ic_basis_by_year records which was used.

    Debt follows the statement source: the SEC XBRL frames exclude
    operating-lease liabilities (finance leases only), while yfinance's
    'Total Debt' includes lease obligations. Operating income is after
    lease expense either way, so leases are left out on the XBRL path
    rather than added in.

    Returns None when the statements are missing or no year is computable,
    else a dict with:
      roic_by_year               {year: ROIC} over the full statement window
      roic_median_5y             median of the five most recent years - the
                                 headline / screening number
      roic_stale                 True when the newest computable year is
                                 ROIC_STALE_LAG_YEARS or more behind the
                                 newest statement; both headlines are None
      roic_no_capital            True when that is because invested capital
                                 is <= 0, not because the inputs are old or
                                 the debt is unreported
      avg_roic                   alias of roic_median_5y kept for callers
                                 written against the old full-window mean
      nopat_by_year              per-year NOPAT (same keys as roic_by_year)
      invested_capital_by_year   per-year CLOSING invested capital - what the
                                 incremental-ROIC delta in scoring needs
      avg_invested_capital_by_year  the capital base actually divided into
      ic_basis_by_year           'average' or 'closing'
      warnings                   years skipped and why
    """
    bs = financials.get('balance_sheet')
    inc = financials.get('income_statement')
    if bs is None or inc is None or bs.empty or inc.empty:
        return None

    common_years = bs.columns.intersection(inc.columns)
    if len(common_years) == 0:
        return None

    # Closing invested capital for every column first: a year's opening
    # balance is its predecessor's closing balance. Columns are newest-
    # first by convention, so walk them chronologically.
    ordered = sorted(common_years)
    closing_ic = {}
    for year in ordered:
        bs_year = bs[year]
        total_equity = _get(bs_year, EQUITY_KEYS, allow_zero=False)
        if total_equity is None:
            continue
        total_debt = _get(bs_year, DEBT_KEYS)
        cash = _get(bs_year, CASH_KEYS)
        closing_ic[year] = total_equity + (total_debt or 0) - (cash or 0)

    # A blank debt line is not zero debt: HTZ ($20B), VLRS and CERS read as
    # having no capital only because theirs is untagged. Where the newest year
    # would be skipped for that, take the debt from get_total_debt and use
    # only the years around it: the older ones end before a gap.
    newest_col, filled_debt = ordered[-1], None
    if (closing_ic.get(newest_col) is not None and closing_ic[newest_col] <= 0
            and newest_col == bs.columns[0]
            and _get(bs[newest_col], DEBT_KEYS) is None):
        filled_debt = get_total_debt(financials)[0]
        if filled_debt is not None:
            closing_ic[newest_col] += filled_debt
            if closing_ic[newest_col] > 0 and _get(
                    inc[newest_col], OPERATING_INCOME_KEYS) is not None:
                first = int(str(getattr(newest_col, 'year', newest_col))[:4]) - 4
                ordered = [y for y in ordered
                           if int(str(getattr(y, 'year', y))[:4]) >= first]

    roic_by_year = {}
    nopat_by_year = {}
    invested_capital_by_year = {}
    avg_ic_by_year = {}
    ic_basis_by_year = {}
    warnings = []
    newest_inputs = None
    prev_year = None
    for year in ordered:
        inc_year = inc[year]
        operating_income = _get(inc_year, OPERATING_INCOME_KEYS)
        closing = closing_ic.get(year)
        if operating_income is None or closing is None:
            prev_year = year
            continue
        newest_inputs = year
        year_key = str(year.year) if hasattr(year, 'year') else str(year)
        if closing <= 0:
            warnings.append(
                f"{year_key}: closing invested capital <= 0 "
                f"(equity + debt - cash = {closing:,.0f}), skipped"
            )
            prev_year = year
            continue

        opening = closing_ic.get(prev_year) if prev_year is not None else None
        if opening is not None and opening > 0:
            capital_base, basis = (opening + closing) / 2.0, 'average'
        else:
            capital_base, basis = closing, 'closing'

        nopat = operating_income * (1 - _effective_tax_rate(inc_year))
        roic_by_year[year_key] = nopat / capital_base
        nopat_by_year[year_key] = nopat
        invested_capital_by_year[year_key] = closing
        avg_ic_by_year[year_key] = capital_base
        ic_basis_by_year[year_key] = basis
        prev_year = year

    if not roic_by_year:
        return None

    # The newest computable year can be long gone: FTNT's and BKNG's later
    # years are skipped because cash exceeds equity plus debt, and the median
    # then described 2017-2021. No headline in that case; the per-year
    # history stays.
    newest, inputs, latest = (int(str(getattr(y, 'year', y))[:4])
                              for y in (max(roic_by_year), newest_inputs, ordered[-1]))
    roic_stale = latest - newest >= ROIC_STALE_LAG_YEARS
    # Current inputs but no positive capital: ROIC does not apply, which is
    # not the same as an old filing. Scoring treats the two differently. A
    # blank debt line proves nothing, so it does not count as "no capital"
    # unless get_total_debt filled it (filled_debt) or it is another year's.
    roic_no_capital = (roic_stale and latest - inputs < ROIC_STALE_LAG_YEARS
                       and (filled_debt is not None
                            or _get(bs[newest_inputs], DEBT_KEYS) is not None))
    roic_median_5y = None if roic_stale else _trailing_median(roic_by_year, 5)
    return {'roic_by_year': roic_by_year,
            'roic_median_5y': roic_median_5y,
            'avg_roic': roic_median_5y,
            'roic_stale': roic_stale,
            'roic_no_capital': roic_no_capital,
            'warnings': warnings,
            'nopat_by_year': nopat_by_year,
            'invested_capital_by_year': invested_capital_by_year,
            'avg_invested_capital_by_year': avg_ic_by_year,
            'ic_basis_by_year': ic_basis_by_year}


def _trailing_median(by_year, n):
    """Median of the *n* most recent entries of a {year_key: value} dict.

    Year keys sort lexically ('2019' < '2024'); a median rather than a mean
    so one year with a near-zero capital base cannot dominate the headline.
    """
    recent = sorted(by_year.items())[-n:]
    vals = sorted(v for _, v in recent)
    m = len(vals)
    mid = m // 2
    return vals[mid] if m % 2 else (vals[mid - 1] + vals[mid]) / 2.0


def dupont_decomposition(net_income, revenue, total_assets, equity):
    """3-factor DuPont decomposition: ROE = Margin x Turnover x Leverage."""
    if (net_income is None or revenue is None or
            total_assets is None or equity is None):
        return None
    if revenue <= 0 or total_assets <= 0 or equity <= 0:
        return None

    margin = net_income / revenue
    turnover = revenue / total_assets
    leverage = total_assets / equity
    return {
        'margin': margin,
        'turnover': turnover,
        'leverage': leverage,
        'roe': margin * turnover * leverage,
    }


def compute_dupont(financials):
    """Compute DuPont decomposition from financials dict."""
    bs = financials.get('balance_sheet')
    inc = financials.get('income_statement')
    if bs is None or inc is None or bs.empty or inc.empty:
        return None
    latest_bs = bs.iloc[:, 0]
    latest_inc = inc.iloc[:, 0]
    ni = _get(latest_inc, NET_INCOME_KEYS)
    rev = _get(latest_inc, REVENUE_KEYS)
    ta = _get(latest_bs, TOTAL_ASSETS_KEYS)
    eq = _get(latest_bs, EQUITY_KEYS, allow_zero=False)
    return dupont_decomposition(ni, rev, ta, eq)


# ---------------------------------------------------------------------------
# Piotroski F-Score (Worksheet Step 1 quality filter)
# ---------------------------------------------------------------------------


# How many columns back calculate_fundamental_growth may look for a year with
# operating income, capex and D&A all present.
FUNDAMENTAL_GROWTH_MAX_LOOKBACK = 2


def calculate_fundamental_growth(financials, roic_override=None):
    """Fundamental growth rate = Reinvestment Rate × ROIC.

    Reinvestment Rate = (Capex - D&A + ΔWorkingCapital) / NOPAT
    NOPAT = Operating Income × (1 - tax_rate)

    Uses the newest statement column where operating income, capex and D&A
    are all present, looking back at most FUNDAMENTAL_GROWTH_MAX_LOOKBACK
    columns: a filer's latest 10-K often tags capex or D&A under an element
    we don't read (HRMY, GNE, VC, AN, ...) while the prior year has it. A
    latest year with an operating loss still returns {} — the lookback only
    skips missing data, never a bad year.

    Returns dict with 'fundamental_growth', 'reinvestment_rate', 'roic_used',
    'growth_basis_year' (the column label used) or empty dict on
    insufficient data.
    """
    inc = financials.get('income_statement')
    cf = financials.get('cash_flow')
    bs = financials.get('balance_sheet')
    if inc is None or inc.empty or cf is None or cf.empty:
        return {}

    j = None
    latest_opinc_seen = False
    for col in range(min(inc.shape[1], cf.shape[1], FUNDAMENTAL_GROWTH_MAX_LOOKBACK + 1)):
        op = _get(inc.iloc[:, col], OPERATING_INCOME_KEYS)
        if op is not None and not latest_opinc_seen:
            latest_opinc_seen = True
            if op <= 0:
                return {}
        if (op is not None
                and _get(cf.iloc[:, col], ['Capital Expenditure', 'Capital Expenditures']) is not None
                and _get(cf.iloc[:, col], DA_KEYS) is not None):
            j = col
            break
    if j is None:
        return {}

    latest_inc = inc.iloc[:, j]
    latest_cf = cf.iloc[:, j]

    operating_income = _get(latest_inc, OPERATING_INCOME_KEYS)
    if not operating_income or operating_income <= 0:
        return {}

    tax_rate = _effective_tax_rate(latest_inc)
    nopat = operating_income * (1 - tax_rate)
    if nopat <= 0:
        return {}

    capex = abs(_get(latest_cf, ['Capital Expenditure', 'Capital Expenditures']))
    da = abs(_get(latest_cf, DA_KEYS))

    # Delta working capital (need the basis year and the one before it)
    delta_wc = 0
    if bs is not None and not bs.empty and bs.shape[1] >= j + 2:
        curr_bs = bs.iloc[:, j]
        prev_bs = bs.iloc[:, j + 1]
        ca_curr = _get(curr_bs, CURRENT_ASSETS_KEYS) or 0
        cl_curr = _get(curr_bs, CURRENT_LIABILITIES_KEYS) or 0
        ca_prev = _get(prev_bs, CURRENT_ASSETS_KEYS) or 0
        cl_prev = _get(prev_bs, CURRENT_LIABILITIES_KEYS) or 0
        delta_wc = (ca_curr - cl_curr) - (ca_prev - cl_prev)

    net_reinvestment = capex - da + delta_wc
    reinvestment_rate = net_reinvestment / nopat
    reinvestment_rate = max(0, min(reinvestment_rate, 1.0))  # clamp [0, 1]

    # ROIC
    roic_val = roic_override
    if roic_val is None:
        roic_result = calculate_roic(financials)
        roic_val = roic_result['roic_median_5y'] if roic_result else None
    if roic_val is None or roic_val <= 0:
        return {}

    fundamental_growth = reinvestment_rate * roic_val
    fundamental_growth = max(0, min(fundamental_growth, 0.30))  # clamp [0, 30%]

    return {
        'fundamental_growth': fundamental_growth,
        'reinvestment_rate': reinvestment_rate,
        'roic_used': roic_val,
        'growth_basis_year': _column_year(inc.columns[j]),
    }


def _column_year(label):
    """Fiscal year of a statement column label (Timestamp, date string or
    int); the raw label when no year can be read."""
    year = getattr(label, 'year', None)
    if isinstance(year, int):
        return year
    try:
        return int(str(label)[:4])
    except ValueError:
        return label


def through_cycle_tax_rate(income_statement, years=3, default=0.21,
                       low=0.05, high=0.40):
    """Through-cycle effective tax rate from the income statement.

    Median of (tax provision / pretax income) over the most recent `years`
    columns that have a POSITIVE pretax income. A single-year ratio is a poor
    input for a perpetuity: a loss year with a positive provision (state
    taxes, a valuation allowance) inverts the sign, a near-breakeven year
    explodes it, and one-off deferred-tax revaluations distort it. The median
    absorbs one such year; the [low, high] band absorbs the rest.

    Returns (rate, source) with source 'median' (in-band median of >=1
    qualifying years), 'clamped' (median pushed to the band edge) or
    'default' (no qualifying year -> `default`, the statutory rate).
    """
    if income_statement is None or income_statement.empty:
        return default, 'default'
    rates = []
    for col in income_statement.columns[:years]:
        period = income_statement[col]
        provision = _get(period, ['Tax Provision'])
        pretax = _get(period, ['Pretax Income'], allow_zero=False)
        if provision is None or pretax is None or pretax <= 0:
            continue
        rates.append(float(provision) / float(pretax))
    if not rates:
        return default, 'default'
    rates.sort()
    n = len(rates)
    median = rates[n // 2] if n % 2 else (rates[n // 2 - 1] + rates[n // 2]) / 2
    clamped = max(low, min(median, high))
    return clamped, ('clamped' if clamped != median else 'median')
