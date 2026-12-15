# models/field_keys.py
"""Shared infrastructure for extracting values from yfinance financial statements.

Provides `_get()` for robust field lookup and canonical key-name lists for
balance sheet, income statement, and cash flow fields.
"""
import pandas as pd


def _get(series, keys, allow_zero=True):
    """Retrieve the first non-null value from *series* matching any of *keys*."""
    for key in keys:
        if key in series.index:
            val = series[key]
            if pd.notna(val) and (allow_zero or val != 0):
                return val
    return None


def annual_debt_ex_leases(balance_sheet):
    """``(debt, period_end)`` from a yfinance balance sheet's newest column:
    Total Debt less lease obligations, the basis SEC-built frames use. None
    for the debt when the column reports none."""
    if balance_sheet is None or balance_sheet.empty:
        return None, None
    col = balance_sheet.columns[0]
    latest = balance_sheet.iloc[:, 0]
    debt = _get(latest, ['Total Debt'])
    if debt is None:
        return _get(latest, ['Long Term Debt']), col
    return max(0.0, float(debt) - float(_get(latest, LEASE_KEYS) or 0)), col


def get_total_debt(financials):
    """``(debt, source)``: the one read of the latest total debt, shared by
    the row's net debt, Net Debt/EBITDA, WACC, D/E and the EV-to-equity bridge.

    A missing line is not zero debt. An SEC filer tagging its borrowings under
    a concept we do not map (ORCL, F, DE, TEVA) leaves 'Total Debt' blank, and
    reading that as 0 scored it as net cash and valued it debt-free. An
    unlevered filer carries an explicit 0. In order:

    1. the newest statement column (source 'statements');
    2. yfinance's newest annual debt less leases ('yf_annual');
    3. yfinance ``info.totalDebt``, latest quarter, leases included ('yf_info');
    4. ``(None, None)``: unknown.
    """
    bs = financials.get('balance_sheet')
    if bs is not None and not bs.empty:
        debt = _get(bs.iloc[:, 0], DEBT_KEYS)
        if debt is not None:
            return debt, 'statements'
    info = financials.get('info') or {}
    for key, source in ((INFO_ANNUAL_DEBT, 'yf_annual'), ('totalDebt', 'yf_info')):
        debt = info.get(key)
        if debt is not None and pd.notna(debt):
            return debt, source
    return None, None


def get_valuation_debt(financials):
    """Latest total debt for net debt and WACC, or None when unknown.

    get_total_debt's figure, except for a Financial Services company whose
    statement has neither a debt nor a cash line (WTFC). Its cash is never
    filled from info (largely deposits), so filling only the debt subtracted
    borrowings with nothing against them: WTFC's DCF read $269 -> $184. Half a
    net debt is not a net debt; WACC reads the same answer so the two cannot
    disagree about whether the company is levered.

    Also None for a lender whose statement debt was a wrongly assumed 0
    (INFO_ZERO_DEBT_WRONG): yfinance's figure is the wholesale funding behind
    its loans, and subtracting it took LYG's DCF from $9 to $2.
    """
    debt, source = get_total_debt(financials)
    info = financials.get('info') or {}
    if source not in (None, 'statements') and info.get('sector') == 'Financial Services':
        if info.get(INFO_ZERO_DEBT_WRONG) and info.get(INFO_LENDER):
            return None
        bs = financials.get('balance_sheet')
        if bs is None or bs.empty or _get(bs.iloc[:, 0], CASH_KEYS) is None:
            return None
    return debt


# --- Canonical field-key lists (DRY across all functions) ---
EQUITY_KEYS = ['Stockholders Equity', 'Total Stockholder Equity', 'Common Stock Equity']
DEBT_KEYS = ['Total Debt', 'Long Term Debt']
# yfinance's 'Total Debt' includes these (operating and finance leases); the
# SEC-built frames' does not.
LEASE_KEYS = ['Capital Lease Obligations']
# info key holding yfinance's newest annual debt less leases, set when SEC
# statements replace yfinance's frames (see get_total_debt).
INFO_ANNUAL_DEBT = '_annualDebtExLeases'
# info flag: the SEC frame's 0 debt was only assumed, and yfinance reports some.
INFO_ZERO_DEBT_WRONG = '_secZeroDebtWrong'
# info flag: the filer reports net interest income (a lender).
INFO_LENDER = '_secLender'
# Liquid assets for the EV→equity bridge and invested capital. Prefer the
# cash + short-term-investments total: mega-caps park most of their liquidity
# in marketable securities, and reading plain cash first overstated net debt
# by tens of billions for exactly those names.
CASH_KEYS = ['Cash Cash Equivalents And Short Term Investments', 'Cash And Cash Equivalents', 'Cash Financial']
# Non-common claims on enterprise value, subtracted alongside net debt.
MINORITY_INTEREST_KEYS = ['Minority Interest']
PREFERRED_STOCK_KEYS = ['Preferred Stock Equity', 'Preferred Stock']
CURRENT_ASSETS_KEYS = ['Current Assets', 'Total Current Assets']
CURRENT_LIABILITIES_KEYS = ['Current Liabilities', 'Total Current Liabilities']
NET_INCOME_KEYS = ['Net Income', 'Net Income Common Stockholders']
TOTAL_ASSETS_KEYS = ['Total Assets']
EBITDA_KEYS = ['EBITDA', 'Normalized EBITDA']
OPERATING_CF_KEYS = ['Operating Cash Flow', 'Cash From Operations']
REVENUE_KEYS = ['Total Revenue']
OPERATING_INCOME_KEYS = ['Operating Income', 'Total Operating Income As Reported']
INTEREST_KEYS = ['Interest Expense', 'Interest Expense Non Operating']
DA_KEYS = ['Depreciation And Amortization', 'Depreciation Amortization Depletion']
AR_KEYS = ['Accounts Receivable', 'Net Receivables', 'Receivables']
PPE_KEYS = ['Net PPE', 'Property Plant Equipment Net', 'Property Plant And Equipment Net']
SGA_KEYS = ['Selling General And Administration', 'Selling And Marketing Expense']
GROSS_PROFIT_KEYS = ['Gross Profit']
LTD_KEYS = ['Long Term Debt']
CAPEX_KEYS = ['Capital Expenditure', 'Purchase Of Ppe', 'Purchases Of Property Plant And Equipment']
DIVIDENDS_PAID_KEYS = ['Common Stock Dividend Paid', 'Payment Of Dividends', 'Cash Dividends Paid']
GOODWILL_KEYS = ['Goodwill', 'Goodwill And Other Intangible Assets']
# Period-end share count on the balance sheet (an instant dated like equity).
SHARES_OUTSTANDING_KEYS = ['Ordinary Shares Number']
INTANGIBLES_KEYS = ['Other Intangible Assets', 'Intangible Assets', 'Net Intangibles', 'Intangibles', 'Other Intangibles']
