"""Net Asset Value valuation — asset-floor sanity check.

Tangible Book Value (TBV) per share strips goodwill and other intangibles
out of shareholders' equity, yielding a more conservative book floor than
plain P/B. Useful for financials, REITs, distressed names, and holding
companies whose cash-flow models give garbage results.

This is a universal computation. Sector-specific NAV recipes (REIT
property cap-rate uplift, financials mark-to-market investment portfolio,
holding-company NAV from listed investee market values) are deferred and
will layer on top of this baseline in a future revision.
"""
import warnings as _py_warnings

from models.field_keys import (
    _get,
    EQUITY_KEYS,
    GOODWILL_KEYS,
    INTANGIBLES_KEYS,
    PREFERRED_STOCK_KEYS,
    SHARES_OUTSTANDING_KEYS,
)

# A balance-sheet share count is only trusted when it sits within this band
# of the live count (when one exists). Outside it the row is almost always
# a single class of a multi-class filer, not the whole capital base.
_SHARE_COUNT_BAND = (2.0 / 3.0, 1.5)

# The Treasury's senior preferred in Fannie Mae and Freddie Mac, at its
# aggregate liquidation preference: the claim that stands ahead of the
# common shares. SEC company facts carry only the junior preferred
# (Fannie's $19.1bn, Freddie's $14.1bn), because the senior issue sits in each
# company's own XBRL tags, so without this the common holders were credited
# with the Treasury's claim (P/TBV 0.05 and 0.03, Dec 2026). Liquidation
# preference is used here, not the carrying amount, because under the senior
# preferred terms every quarter's rise in net worth adds to it: it is what the
# common holders stand behind. The figure only rises, so a dated one
# understates today's claim, and common tangible book stays negative while it
# exceeds equity (Fannie $119.6bn, Freddie $81.0bn at Sep 30, 2026). Update both figures if the conservatorship ends or
# the senior preferred is converted or written down.
#   FNMA: $238.0bn at Sep 30, 2026 (10-Q for Q2 2026)
#   FMCC: $150.4bn at Sep 30, 2026 (10-Q for Q3 2026,
#         PreferredStockLiquidationPreferenceValue)
SENIOR_PREFERRED_LIQUIDATION = {
    'FNMA': 238.0e9,
    'FMCC': 150.417e9,
}


def _resolve_share_count(latest_bs, info):
    """Pick the denominator for per-share book metrics.

    Prefers the period-end count from the balance sheet — dated like the
    equity it divides — and falls back to ``info['sharesOutstanding']``
    (today's count) when the row is absent, non-positive, or implausible
    against the live count. Returns None when neither is usable.
    """
    bs_shares = _get(latest_bs, SHARES_OUTSTANDING_KEYS)
    live = info.get('sharesOutstanding')
    live_ok = isinstance(live, (int, float)) and live > 0
    try:
        bs_ok = bs_shares is not None and float(bs_shares) > 0
    except (TypeError, ValueError):
        bs_ok = False
    if bs_ok:
        if not live_ok:
            return float(bs_shares)
        ratio = float(bs_shares) / float(live)
        if _SHARE_COUNT_BAND[0] <= ratio <= _SHARE_COUNT_BAND[1]:
            return float(bs_shares)
    if live_ok:
        return float(live)
    return None


def _preferred_in_equity(latest_bs, ticker=None):
    """Preferred stock carried inside the equity row the NAV model reads.

    'Stockholders Equity' (SEC ``StockholdersEquity``, yfinance's row of the
    same name) includes preferred stock; 'Common Stock Equity' already
    excludes it. Returns the amount to take off to reach common equity: the
    preferred line when the equity row read is one that includes it, else 0.
    Untagged preferred reads as 0. For the two companies in
    SENIOR_PREFERRED_LIQUIDATION the Treasury's senior preferred is added
    whatever equity row is read, since no statement row excludes it.
    """
    senior = SENIOR_PREFERRED_LIQUIDATION.get(ticker, 0.0) if ticker else 0.0
    for key in EQUITY_KEYS:
        if key in latest_bs.index and _get(latest_bs, [key]) is not None:
            if key == 'Common Stock Equity':
                return senior
            break
    preferred = _get(latest_bs, PREFERRED_STOCK_KEYS)
    try:
        preferred = float(preferred)
    except (TypeError, ValueError):
        return senior
    return (preferred if preferred > 0 else 0.0) + senior


def tangible_equity_per_share(financials, ticker=None):
    """Signed tangible COMMON equity per share =
    (Equity − Preferred − Goodwill − Intangibles) / Shares.

    Preferred stock is a claim ahead of the common shares, so it comes off
    the same way it does in the EV→equity bridge (models.quality). Without
    it a filer whose equity is mostly preferred (Fannie Mae and Freddie Mac,
    banks with large preferred issues) reads a tangible book per common
    share far above what the common holders own.

    *financials* is the same dict shape used by the other model functions —
    ``balance_sheet`` (a pandas DataFrame, latest period in column 0) and
    ``info`` (a dict with ``sharesOutstanding`` or similar). The share
    count comes from the balance sheet's period-end 'Ordinary Shares
    Number' when present and plausible, so numerator and denominator carry
    the same date; ``info['sharesOutstanding']`` is the fallback.

    Unlike :func:`tangible_book_value_per_share`, this keeps the SIGN: a
    buyback-rich compounder whose goodwill exceeds its equity returns a
    negative number rather than None. Scoring relies on that distinction —
    "negative tangible book" makes P/TBV structurally inapplicable, whereas
    "balance sheet missing" (None) is a data gap that should score worst.

    Returns
    -------
    float
        Signed tangible equity per share when equity and shares are present
        and shares are positive. Goodwill / intangibles absent are treated
        as 0 (some firms legitimately carry none). *ticker* names the
        company so the senior preferred in SENIOR_PREFERRED_LIQUIDATION
        comes off too.
    None
        When equity, shares, or the balance sheet itself are missing.

    Emits a warning when goodwill + intangibles exceed 50% of (positive)
    equity — in that regime TBV strips most of book value and the
    asset-floor reading is materially below BV, so callers should weight
    it as a floor only, not a fair-value estimate.
    """
    bs = financials.get('balance_sheet')
    info = financials.get('info') or {}
    if bs is None or bs.empty:
        return None
    latest_bs = bs.iloc[:, 0]

    equity = _get(latest_bs, EQUITY_KEYS)
    if equity is None:
        return None

    goodwill = _get(latest_bs, GOODWILL_KEYS) or 0
    intangibles = _get(latest_bs, INTANGIBLES_KEYS) or 0

    # 'Goodwill And Other Intangible Assets' (the second GOODWILL_KEYS entry) is
    # a combined field some balance sheets use instead of two separate lines.
    # When that's what _get matched, don't ALSO add an intangibles row — that
    # would double-count. Heuristic: if the matched goodwill key was the
    # combined one AND a separate intangibles line was matched, prefer the
    # combined value alone.
    if 'Goodwill And Other Intangible Assets' in latest_bs.index:
        gw_combined = latest_bs['Goodwill And Other Intangible Assets']
        try:
            if gw_combined == goodwill:
                intangibles = 0
        except Exception:
            # Non-scalar comparison (duplicate index rows) — keep both lines;
            # worst case is a conservative (lower) tangible book value.
            pass

    shares = _resolve_share_count(latest_bs, info)
    if shares is None:
        return None

    preferred = _preferred_in_equity(latest_bs, ticker)
    tangible_equity = float(equity) - preferred - float(goodwill) - float(intangibles)

    # Heads-up when intangibles dominate equity — caller may want to treat
    # TBV strictly as a floor and lean on other valuation methods.
    if equity > 0:
        intangible_pct = (float(goodwill) + float(intangibles)) / float(equity)
        if intangible_pct > 0.5:
            _py_warnings.warn(
                f'Goodwill + intangibles are {intangible_pct:.0%} of equity — '
                'TBV strips most of book; treat as floor only, not fair value',
                RuntimeWarning,
                stacklevel=2,
            )

    return tangible_equity / float(shares)


def tangible_book_value_per_share(financials):
    """Tangible book value per share, as a positive asset floor.

    Thin wrapper over :func:`tangible_equity_per_share` that returns None
    when tangible equity is non-positive (insolvent on a tangible basis, or
    equity itself non-positive) — a negative "floor" is not a usable fair
    value. Callers that need to tell negative tangible book apart from
    missing data should use the signed function directly.
    """
    tbv = tangible_equity_per_share(financials)
    if tbv is None or tbv <= 0:
        return None
    return tbv
