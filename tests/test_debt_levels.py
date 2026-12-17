# tests/test_debt_levels.py
"""Row-level debt levels: statements-first with per-field .info fallback.

Guards two fixed defects: the reverse-DCF branch used to clobber the row's
net_debt with `get_net_debt(...) or 0` (coercing unknown leverage to zero
and letting the report show Net Debt != Total Debt - Cash), and
debt_source labeled the row 'yf_info' even when only one of the two
fields actually fell back.
"""
import pandas as pd
import pytest

from models.field_keys import get_total_debt
from models.quality import (calculate_net_debt_ebitda, get_ev_to_equity_bridge,
                            get_net_debt)
from models.ratios import calculate_wacc, compute_ratios
from scripts.analyze_stock import (_FX_INFO_STATEMENT_FIELDS, _debt_levels,
                                   _debt_replacement, _drop_partial_debt, _drop_wrong_zero_debt,
                                   _known_debt_history,
                                   _info_with_annual_debt)

from scripts.scoring import _is_debt_free


def _bs_frame(rows):
    """Single newest-column balance-sheet frame from {line item: value}."""
    col = pd.Timestamp('2025-12-31')
    return pd.DataFrame({col: rows})


class TestDebtLevels:
    def test_statements_only(self):
        yf_data = {
            'balance_sheet': _bs_frame({
                'Total Debt': 500.0,
                'Cash And Cash Equivalents': 200.0,
                'Total Liabilities Net Minority Interest': 900.0,
            }),
            'info': {'totalDebt': 999.0, 'totalCash': 999.0},  # must be ignored
        }
        debt, cash, liabs, net, source = _debt_levels(yf_data)
        assert (debt, cash, liabs) == (500.0, 200.0, 900.0)
        assert net == 300.0  # the invariant the clobber used to break
        assert source is None

    def test_full_info_fallback(self):
        yf_data = {'balance_sheet': None,
                   'info': {'totalDebt': 400.0, 'totalCash': 150.0}}
        debt, cash, liabs, net, source = _debt_levels(yf_data)
        assert (debt, cash, net) == (400.0, 150.0, 250.0)
        assert liabs is None
        assert source == 'yf_info'

    def test_mixed_sources_labeled_mixed(self):
        """Statement debt + info cash used to be mislabeled plain 'yf_info'."""
        yf_data = {
            'balance_sheet': _bs_frame({'Total Debt': 500.0}),
            'info': {'totalCash': 120.0},
        }
        debt, cash, _liabs, net, source = _debt_levels(yf_data)
        assert (debt, cash, net) == (500.0, 120.0, 380.0)
        assert source == 'statements+yf_info'

    def test_single_known_field_from_info_is_yf_info(self):
        """Only one field known and it came from .info -> plain 'yf_info'
        (there is no statement contribution to acknowledge)."""
        yf_data = {'balance_sheet': None, 'info': {'totalDebt': 300.0}}
        debt, cash, _liabs, net, source = _debt_levels(yf_data)
        assert debt == 300.0
        assert cash is None
        assert net is None  # one side unknown -> net unknown, never coerced
        assert source == 'yf_info'

    def test_unknown_stays_none_not_zero(self):
        yf_data = {'balance_sheet': None, 'info': {}}
        debt, cash, liabs, net, source = _debt_levels(yf_data)
        assert debt is None and cash is None and liabs is None and net is None
        assert source is None

    def test_reverse_dcf_branch_no_longer_clobbers(self):
        """The reverse-DCF block must use a branch-local variable, not the
        row's net_debt_val."""
        import inspect
        import scripts.analyze_stock as mod
        src = inspect.getsource(mod._run_phase2_analysis)
        assert 'net_debt_val = get_net_debt' not in src
        assert 'net_debt_val = get_ev_to_equity_bridge' not in src
        assert '_rev_bridge = get_ev_to_equity_bridge' in src


def _levered(info, debt=None):
    """SEC-shaped frames for a firm with EBITDA 100 and cash 50."""
    col = pd.Timestamp('2025-12-31')
    return {
        'balance_sheet': pd.DataFrame({col: {
            'Total Debt': debt, 'Cash And Cash Equivalents': 50.0,
            'Stockholders Equity': 400.0, 'Total Assets': 1000.0}}, dtype=float),
        'income_statement': pd.DataFrame({col: {
            'Operating Income': 80.0, 'Net Income': 50.0,
            'Interest Expense': 15.0}}),
        'cash_flow': pd.DataFrame({col: {'Depreciation And Amortization': 20.0}}),
        'info': info,
    }


class TestMissingDebtLine:
    """An untagged debt line read as zero debt: ORCL, F and DE scored full
    marks on Net Debt/EBITDA and were valued as holding net cash."""

    def test_every_reader_agrees(self):
        fin = _levered({'totalDebt': 450.0, 'marketCap': 600.0})
        assert get_total_debt(fin) == (450.0, 'yf_info')
        assert get_net_debt(fin) == pytest.approx(400.0)
        assert get_ev_to_equity_bridge(fin) == pytest.approx(400.0)
        assert calculate_net_debt_ebitda(fin) == pytest.approx(4.0)
        assert _debt_levels(fin)[3] == pytest.approx(400.0)
        assert compute_ratios(fin)['Debt-to-Equity'] == pytest.approx(450 / 400)
        levered = calculate_wacc(fin, 0.10, risk_free_rate=0.04)
        assert levered < calculate_wacc(_levered({'marketCap': 600.0}, debt=0.0),
                                        0.10, risk_free_rate=0.04)

    def test_statement_zero_is_kept(self):
        """An explicit 0 is a debt-free filer; info must not override it."""
        fin = _levered({'totalDebt': 450.0}, debt=0.0)
        assert get_total_debt(fin) == (0.0, 'statements')
        assert calculate_net_debt_ebitda(fin) == pytest.approx(-0.5)

    def test_unknown_debt_is_not_net_cash(self):
        fin = _levered({})
        assert get_total_debt(fin) == (None, None)
        assert calculate_net_debt_ebitda(fin) is None
        assert get_ev_to_equity_bridge(fin) is None

    def test_annual_debt_wins_and_excludes_leases(self):
        """A lease-only retailer (WSM, ULTA) stays debt-free, on the basis
        SEC-built frames use."""
        sec = _levered({})['balance_sheet']
        yf_bs = _bs_frame({'Total Debt': 300.0, 'Capital Lease Obligations': 300.0})
        fin = _levered(_info_with_annual_debt({'totalDebt': 320.0}, yf_bs, sec))
        assert get_total_debt(fin) == (0.0, 'yf_annual')
        assert _debt_levels(fin)[3:] == (-50.0, 'statements+yf_annual')

    def test_annual_debt_needs_a_matching_year(self):
        sec = _levered({})['balance_sheet']
        old = pd.DataFrame({pd.Timestamp('2022-12-31'): {'Total Debt': 300.0}})
        assert '_annualDebtExLeases' not in _info_with_annual_debt({}, old, sec)
        assert '_annualDebtExLeases' not in _info_with_annual_debt({}, None, sec)

    def test_annual_debt_is_converted_with_the_info_totals(self):
        assert '_annualDebtExLeases' in _FX_INFO_STATEMENT_FIELDS

    def _no_cash(self, sector):
        fin = _levered({'totalCash': 120.0, 'sector': sector}, debt=500.0)
        fin['balance_sheet'] = fin['balance_sheet'].drop('Cash And Cash Equivalents')
        return fin

    def test_missing_cash_comes_from_info(self):
        assert get_net_debt(self._no_cash('Energy')) == pytest.approx(380.0)

    def _zero(self, yahoo_debt, leases=0.0, assumed=True):
        sec = _levered({}, debt=0.0)
        info = _info_with_annual_debt({'marketCap': 600.0}, _bs_frame({
            'Total Debt': yahoo_debt, 'Capital Lease Obligations': leases}),
            sec['balance_sheet'])
        bs, info = _drop_wrong_zero_debt(
            {'balance_sheet': sec['balance_sheet'], 'debt_assumed_zero': assumed}, info)
        assert get_net_debt(sec) == -50.0       # the input frame is not touched
        return {**sec, 'balance_sheet': bs, 'info': info}

    def test_assumed_zero_gives_way_to_yahoo(self):
        """GM: $0 from SEC, $130B at yfinance."""
        fin = self._zero(450.0)
        assert get_total_debt(fin) == (450.0, 'yf_annual')
        assert get_net_debt(fin) == pytest.approx(400.0)
        assert fin['info']['_secZeroDebtWrong']

    def test_lender_shows_the_debt_but_is_not_valued_on_it(self):
        """LYG: wholesale funding took its DCF from $9 to $2."""
        fin = self._zero(450.0)
        fin['info'].update(sector='Financial Services', _secLender=True)
        assert _debt_levels(fin)[0] == 450.0
        assert get_net_debt(fin) is None and get_ev_to_equity_bridge(fin) is None
        fin['info']['_secLender'] = False       # an insurer's is real debt
        assert get_net_debt(fin) == pytest.approx(400.0)

    def test_trivial_debt_still_counts_as_debt_free(self):
        for debt, free in ((5.0, True), (450.0, False)):
            hist = _known_debt_history(self._zero(debt))
            assert hist == {2025: debt}
            assert _is_debt_free({'edgar_history': {
                'total_debt_history': {'2025': debt},
                'total_assets_history': {'2025': 1000.0},
                'revenue_history': {'2025': 900.0}}}) is free

    def _roic(self, yahoo, **info):
        """Five years of equity 100, EBIT 10 and no debt tag, with *yahoo*
        ({period end: debt}) beside them."""
        from models.ratios import calculate_roic
        cols = [pd.Timestamp(year=y, month=12, day=31) for y in range(2025, 2020, -1)]
        bs = pd.DataFrame({c: {'Stockholders Equity': 100.0, 'Total Debt': 0.0} for c in cols})
        inc = pd.DataFrame({c: {'Operating Income': 10.0, 'Pretax Income': 10.0,
                                'Tax Provision': 0.0} for c in cols})
        yf_bs = pd.DataFrame({pd.Timestamp(d): {'Total Debt': v} for d, v in yahoo.items()})
        # A January year-end: the column labelled 2025 closes in 2026.
        full = _info_with_annual_debt(info, yf_bs, bs, {y: f'{y + 1}-01-31' for y in range(2021, 2026)})
        bs, full = _drop_wrong_zero_debt({'balance_sheet': bs, 'debt_assumed_zero': True}, full)
        return calculate_roic({'balance_sheet': bs, 'income_statement': inc, 'info': full})

    def test_roic_counts_each_years_debt(self):
        """GM read 24% on equity alone, about 5% with its debt."""
        r = self._roic({'2026-01-31': 400.0, '2025-01-31': 300.0, '2024-01-31': 100.0})
        assert r['invested_capital_by_year'] == {'2023': 200.0, '2024': 400.0, '2025': 500.0}
        assert r['roic_median_5y'] == pytest.approx(10 / 300)       # 2021-22 are unknown, not debt-free

    def test_roic_keeps_the_years_of_a_trivial_borrower(self):
        r = self._roic({'2026-01-31': 2.0})
        assert len(r['roic_by_year']) == 5 and r['invested_capital_by_year']['2021'] == 100.0

    def test_roic_debt_follows_the_converted_newest_year(self):
        from models.field_keys import debt_by_year
        col = pd.Timestamp('2025-12-31')
        bs = pd.DataFrame({c: {'Stockholders Equity': 1.0, 'Total Debt': None}
                           for c in (col, pd.Timestamp('2024-12-31'))}, dtype=float)
        got = debt_by_year({'balance_sheet': bs, 'info': {
            '_annualDebtExLeases': 4.0, '_annualDebtHistory': {2025: 1.0, 2024: .5}}})
        assert list(got.values()) == [4.0, 2.0]

    def test_roic_of_a_lender_is_unchanged(self):
        r = self._roic({'2026-01-31': 400.0}, sector='Financial Services')
        assert r['roic_median_5y'] == pytest.approx(0.1)

    def test_real_zeros_are_kept(self):
        for fin in (self._zero(0.0), self._zero(300.0, leases=300.0),
                    self._zero(450.0, assumed=False)):
            assert get_total_debt(fin) == (0.0, 'statements')
            assert '_secZeroDebtWrong' not in fin['info']

    def test_lender_missing_both_lines_has_unknown_net_debt(self):
        """WTFC: its debt was subtracted with no cash against it."""
        fin = self._no_cash('Financial Services')
        fin['balance_sheet'].loc['Total Debt'] = float('nan')
        fin['info'].update(totalDebt=450.0, marketCap=600.0)
        assert get_net_debt(fin) is None
        assert get_ev_to_equity_bridge(fin) is None
        unlevered = _levered({'marketCap': 600.0}, debt=0.0)
        assert calculate_wacc(fin, 0.10, risk_free_rate=0.04) == pytest.approx(
            calculate_wacc(unlevered, 0.10, risk_free_rate=0.04))
        # the row still reports the levels it knows
        assert _debt_levels(fin)[0] == 450.0
        # elsewhere both sides are filled
        fin['info']['sector'] = 'Energy'
        assert get_net_debt(fin) == pytest.approx(330.0)

    def test_lender_with_cash_still_gets_the_debt(self):
        fin = _levered({'totalDebt': 450.0, 'sector': 'Financial Services'})
        assert get_net_debt(fin) == pytest.approx(400.0)

    def test_lender_is_not_credited_with_info_cash(self):
        """A lender's info.totalCash is largely deposits (COF, AXP, FITB)."""
        fin = self._no_cash('Financial Services')
        assert get_net_debt(fin) == pytest.approx(500.0)
        assert get_ev_to_equity_bridge(fin) == pytest.approx(500.0)


class TestPartialDebt:
    """VNO: $2.3B of tagged notes, $7.2B with the mortgages beside them."""

    def _run(self, ours, yahoo, interest=15e6, ccy='USD', **info):
        cols = [pd.Timestamp(year=y, month=12, day=31) for y in range(2025, 2025 - len(ours), -1)]
        bs = pd.DataFrame({c: {'Total Debt': d * 1e6, 'Stockholders Equity': 4e8,
                               'Cash And Cash Equivalents': 5e7} for c, d in zip(cols, ours, strict=True)})
        inc = pd.DataFrame({c: {'Interest Expense': interest, 'Operating Income': 8e7,
                                'Pretax Income': 6e7, 'Tax Provision': 0.0} for c in cols})
        sec = {'balance_sheet': bs, 'income_statement': inc, 'reporting_currency': ccy}
        yf_bs = pd.DataFrame({pd.Timestamp(f'{y}-12-31'): {'Total Debt': d * 1e6} for y, d in yahoo.items()})
        full = _info_with_annual_debt(info, yf_bs, bs, {c.year: f'{c.year}-12-31' for c in cols})
        bs2, full = _drop_partial_debt(sec, bs, full)
        assert bs['Total Debt':'Total Debt'].iloc[0].notna().all()      # the input is not touched
        return {'balance_sheet': bs2, 'income_statement': inc, 'info': full}

    def test_yahoos_larger_debt_takes_over_everywhere(self):
        from models.ratios import calculate_roic
        fin = self._run([100, 90, 80], {2025: 300, 2024: 280})
        assert get_total_debt(fin) == (300e6, 'yf_annual')
        assert get_net_debt(fin) == pytest.approx(250e6)
        # 2023 rests on the same one line and Yahoo has no figure: unknown.
        assert calculate_roic(fin)['invested_capital_by_year'] == {'2024': 630e6, '2025': 650e6}
        assert fin['info']['_secPartialDebt'] == {2025: 300e6, 2024: pytest.approx(280e6), 2023: None}

    def test_a_year_that_agrees_is_kept_and_so_are_those_before_it(self):
        fin = self._run([100, 280, 270], {2025: 300, 2024: 280})
        assert fin['balance_sheet'].loc['Total Debt'].iloc[1:].tolist() == [280e6, 270e6]

    @pytest.mark.parametrize('kw', [
        {'interest': 100e6}, {'interest': 1e6}, {'interest': None},     # 33%, 0.3%, not filed
        {'ccy': 'EUR'}, {'financialCurrency': 'JPY'},
        {'sector': 'Financial Services'}, {'industry': 'REIT - Mortgage'},
        {'industry': 'Auto & Truck Dealerships'}])
    def test_ours_is_kept_without_support(self, kw):
        assert get_total_debt(self._run([100], {2025: 300}, **kw)) == (100e6, 'statements')

    def test_net_interest_income_does_not_make_a_lender(self):
        from models.field_keys import borrows_to_lend
        assert not borrows_to_lend({'sector': 'Healthcare', 'industry': 'Diagnostics & Research'}, True)   # WAT
        assert not borrows_to_lend({'sector': 'Real Estate', 'industry': 'REIT - Retail'}, True)           # BFS
        assert borrows_to_lend({'sector': 'Real Estate', 'industry': ''}, True)

    def test_ours_is_kept_for_a_small_gap_or_another_year(self):
        assert get_total_debt(self._run([250], {2025: 300}))[1] == 'statements'
        assert get_total_debt(self._run([1], {2025: 15}, interest=1e6))[1] == 'statements'
        assert get_total_debt(self._run([100], {2024: 300}))[1] == 'statements'

    def test_a_smaller_yahoo_figure_never_wins(self):
        assert get_total_debt(self._run([300], {2025: 100})) == (300e6, 'statements')


class TestDebtReplacementIsRecorded:
    SEC = 'sec_xbrl+yfinance'

    def test_each_reason(self):
        blank = _levered({'totalDebt': 450.0})
        assert _debt_replacement(blank, self.SEC) == {
            'reason': 'blank', 'from': None, 'to': 450.0, 'source': 'yf_info'}
        zero = TestMissingDebtLine()._zero(450.0)
        assert _debt_replacement(zero, self.SEC) == {
            'reason': 'assumed_zero', 'from': 0.0, 'to': 450.0, 'source': 'yf_annual'}
        partial = TestPartialDebt()._run([100], {2025: 300})
        assert _debt_replacement(partial, self.SEC) == {
            'reason': 'partial', 'from': 100e6, 'to': 300e6, 'source': 'yf_annual'}

    def test_nothing_to_record(self):
        assert _debt_replacement(_levered({'totalDebt': 450.0}, debt=100.0), self.SEC) is None    # as filed
        assert _debt_replacement(_levered({}), self.SEC) is None                                  # unknown
        assert _debt_replacement(_levered({'totalDebt': 450.0}), 'yfinance') is None              # all Yahoo's

    def test_the_run_counts_them_from_its_rows(self):
        from data.provenance import ProvenanceRecorder
        rows = [{'debt_replaced': 'blank'}, {'debt_replaced': 'blank'}, {'debt_replaced': 'partial'}, {}]
        assert ProvenanceRecorder('2026-12-14').run_block(rows)['debt_replaced'] == {'blank': 2, 'partial': 1}
        assert ProvenanceRecorder('2026-12-14').run_block([])['debt_replaced'] == {}

    @pytest.mark.parametrize('was, now, warns', [(100, 160, True), (100, 40, True), (100, 115, False),
                                                 (10, 30, False), (0, 400, False)])
    def test_a_jump_is_called_out(self, was, now, warns, caplog):
        import types

        from scripts.analyze_stock import _run_quality_summary

        def rows(n):
            return [{'ticker': str(i), 'price': 1.0, 'sector': 'Technology', 'company_name': 'X',
                     'debt_replaced': 'blank' if i < n else None} for i in range(500)]
        with caplog.at_level('WARNING'):
            _run_quality_summary(0.05, 'live', types.SimpleNamespace(total=0, fabricated=0),
                                 results=rows(now), prior_rows=rows(was))
        assert ('yfinance supplied the debt of' in caplog.text) is warns
