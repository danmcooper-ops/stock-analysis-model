"""A figure the filer stopped reporting years ago is not a current figure."""
import pandas as pd
import pytest

from data.price_store import after_last_invalid
from models.ddm import ddm_eligibility
from models.ratios import calculate_roic
from scripts.analyze_stock import (_load_local_ohlcv, _load_local_prices,
                                   derive_edgar_metrics)
from scripts.config import STALE_LAG_YEARS
from scripts.enrich_xbrl import _compute_one
from scripts.param_set import default_params, merge_params, validate_params
from scripts.scoring import prepare_scoring_fields, score_and_rate


def _years(first, last, value=100.0, step=0.0):
    return {str(y): value + step * (y - first) for y in range(first, last + 1)}


def _hist(**kw):
    kw.setdefault('revenue_history', _years(2014, 2025, 1000.0, 50.0))
    return kw


class TestDeriveStale:
    def test_gross_margin_trend_that_ended_years_ago(self):
        m = derive_edgar_metrics(_hist(gross_profit_history=_years(2010, 2017, 400.0, 30.0)))
        assert m['gross_margin_trend'] is None and m['gross_margin_avg_5y'] is None
        assert 'gross_margin_trend' in m['stale_edgar_fields']

    @pytest.mark.parametrize('lag,stale', [(0, False), (STALE_LAG_YEARS - 1, False),
                                           (STALE_LAG_YEARS, True)])
    def test_cutoff(self, lag, stale):
        m = derive_edgar_metrics(_hist(
            gross_profit_history=_years(2015, 2025 - lag, 400.0, 30.0)))
        assert (m['gross_margin_trend'] is None) is stale
        assert ('gross_margin_trend' in m['stale_edgar_fields']) is stale

    def test_trend_does_not_reach_across_a_gap(self):
        gp = {**_years(2014, 2018, 300.0), '2025': 930.0}
        m = derive_edgar_metrics(_hist(gross_profit_history=gp))
        assert m['gross_margin_trend'] is None
        assert m['stale_edgar_fields'] == ['gross_margin_trend']
        one_hole = {k: v for k, v in _years(2020, 2025, 300.0).items() if k != '2022'}
        assert derive_edgar_metrics(_hist(
            gross_profit_history=one_hole))['gross_margin_trend'] is not None

    def test_never_tagged_is_missing_not_stale(self):
        m = derive_edgar_metrics(_hist())
        assert m['gross_margin_trend'] is None and m['stale_edgar_fields'] == []

    def test_interest_coverage(self):
        m = derive_edgar_metrics(_hist(
            operating_income_history=_years(2014, 2025, 200.0),
            interest_expense_history=_years(2014, 2018, 2.0)))
        assert m['int_cov_edgar'] is None
        assert m['stale_edgar_fields'] == ['int_cov_edgar']

    def test_revenue_and_fcf_durability(self):
        m = derive_edgar_metrics({
            'earnings_history': _years(2010, 2025, 10.0),
            'revenue_history': _years(2010, 2021, 1000.0, 50.0),
            'operating_cf_history': _years(2010, 2025, 200.0, 5.0),
            'capex_history': _years(2010, 2020, 50.0)})
        assert {'rev_cagr_10y', 'rev_growth_vol', 'fcf_cagr_5y'} <= set(m['stale_edgar_fields'])
        assert m['rev_cagr_10y'] is None and m['fcf_cagr_5y'] is None

    def test_calls_do_not_share_the_stale_list(self):
        derive_edgar_metrics(_hist(gross_profit_history=_years(2010, 2017, 400.0)))
        assert derive_edgar_metrics(None)['stale_edgar_fields'] == []


class TestShareCount:
    def test_stale_period_end_falls_back_to_weighted_average(self):
        m = derive_edgar_metrics(_hist(
            shares_history=_years(2010, 2020, 100.0, 1.0),
            wavg_basic_history={'2020': 100.0, '2025': 90.0}))
        assert m['shares_cagr_5y'] == pytest.approx(0.9 ** 0.2 - 1)
        assert m['stale_edgar_fields'] == []

    def test_gap_is_annualized_over_its_real_span(self):
        sh = {'2012': 200.0, '2013': 200.0, '2014': 200.0, '2015': 200.0, '2016': 200.0,
              '2022': 120.0, '2023': 115.0, '2024': 110.0, '2025': 105.0, '2026': 100.0}
        m = derive_edgar_metrics({'revenue_history': _years(2014, 2026), 'shares_history': sh})
        assert m['shares_cagr_5y'] == pytest.approx(0.5 ** 0.1 - 1)

    def test_weighted_average_preferred_over_a_gap(self):
        m = derive_edgar_metrics(_hist(
            shares_history={'2017': 200.0, '2025': 100.0},
            wavg_basic_history={'2020': 110.0, '2025': 100.0}))
        assert m['shares_cagr_5y'] == pytest.approx((100 / 110) ** 0.2 - 1)

    def test_only_stale_counts(self):
        m = derive_edgar_metrics(_hist(shares_history=_years(2010, 2020)))
        assert m['shares_cagr_5y'] is None
        assert m['stale_edgar_fields'] == ['shares_cagr_5y']


class TestDividendGrowth:
    def test_per_share_not_total_dollars(self):
        """Total paid is flat while the count halves: the dividend doubled."""
        m = derive_edgar_metrics(_hist(
            dividends_paid_history={'2020': -100.0, '2025': -100.0},
            wavg_basic_history={'2020': 200.0, '2025': 100.0}))
        assert m['dividend_cagr_5y'] == pytest.approx(2 ** 0.2 - 1)

    def test_none_without_share_counts_or_when_stale(self):
        d = {'2020': 100.0, '2025': 150.0}
        assert derive_edgar_metrics(_hist(dividends_paid_history=d))['dividend_cagr_5y'] is None
        old = derive_edgar_metrics(_hist(
            dividends_paid_history={'2013': 100.0, '2018': 150.0},
            wavg_basic_history={'2013': 10.0, '2018': 10.0}))
        assert old['dividend_cagr_5y'] is None

    def test_loss_making_payer_keeps_its_streak(self):
        r = ddm_eligibility([1.0, 0.0, 1.0, 1.1, 1.2], 0.3, -2.0, 1.2)
        assert not r['eligible'] and r['reason'] == 'Non-positive EPS'
        assert r['consecutive_years'] == 3


class TestScoring:
    def _row(self, **kw):
        return {'ticker': 'X', 'sector': 'Technology', 'gross_margin_trend': None, **kw}

    def test_stale_gate_leaves_the_category_average(self):
        stale = self._row(rev_cagr_10y=0.15, stale_edgar_fields=['gross_margin_trend'])
        missing = self._row(rev_cagr_10y=0.15)
        score_and_rate([stale, missing])
        assert stale['_score_margins'] is None and missing['_score_margins'] == 0.0
        assert stale['_score_growth'] > missing['_score_growth']
        n = lambda r: int(r['_gates_passed'].split('/')[1])  # noqa: E731
        assert n(stale) == n(missing) - 1

    def test_flag_off_scores_it_zero(self):
        a = self._row(rev_cagr_10y=0.15, stale_edgar_fields=['gross_margin_trend'])
        b = self._row(rev_cagr_10y=0.15)
        score_and_rate([a, b], params=merge_params({'stale_gates_excluded': False}))
        assert a['_composite_score'] == b['_composite_score']

    def test_a_gate_that_cannot_apply_still_scores_zero(self):
        """A bank's margin gate is masked, whatever the age of its figures."""
        a = self._row(sector='Financial Services', stale_edgar_fields=['gross_margin_trend'])
        b = self._row(sector='Financial Services')
        score_and_rate([a, b])
        assert a['_score_growth'] == b['_score_growth']

    def test_rescore_drops_an_old_interest_fallback(self):
        r = self._row(int_cov=101.2, _int_cov_source='edgar', int_cov_edgar=None,
                      stale_edgar_fields=['int_cov_edgar'])
        prepare_scoring_fields([r])
        assert r['int_cov'] is None and r['_stale_inputs'] == ['int_cov']

    def test_debt_free_pass_beats_stale_interest(self):
        r = self._row(int_cov=None, int_cov_edgar=None, stale_edgar_fields=['int_cov_edgar'],
                      edgar_history={'revenue_history': {'2025': 1e9},
                                     'total_debt_history': {'2025': 0.0}})
        prepare_scoring_fields([r])
        assert r['int_cov'] == 40.0 and r['_stale_inputs'] == []

    def test_another_source_clears_stale_sbc(self):
        r = self._row(sbc=5.0, revenue=100.0, stale_xbrl_fields=['sbc_pct_rev_xbrl'])
        prepare_scoring_fields([r])
        assert r['sbc_pct_rev'] == pytest.approx(0.05) and r['_stale_inputs'] == []

    def test_rescoring_twice_is_stable(self):
        r = self._row(rev_cagr_10y=0.1, stale_edgar_fields=['gross_margin_trend'])
        score_and_rate([r])
        first = r['_composite_score']
        score_and_rate([r])
        assert r['_composite_score'] == first

    def test_param(self):
        assert default_params()['stale_gates_excluded'] is True
        p = merge_params({})
        p['stale_gates_excluded'] = 1
        assert any('stale_gates_excluded' in e for e in validate_params(p))


class _Facts:
    """Stands in for SECXBRLClient: facts is {tag: {year: value}}."""
    FALLBACK_MAX_LAG_YEARS = 1

    def _extract_annual_values(self, facts, tags, fallback_min_year=None):
        return next((dict(facts[t]) for t in tags if t in facts), {})

    def _resolve_total_debt_annual(self, facts):
        return {}, False


class TestEnrichment:
    def _run(self, concept, series, cogs=None):
        from scripts.enrich_xbrl import _TAGS
        facts = {_TAGS[concept][0]: series}
        if cogs:
            facts[_TAGS['cogs'][0]] = cogs
        rec = {'mcap': 1000.0, 'edgar_history': {
            'revenue_history': {str(y): 1000.0 for y in range(2012, 2026)}}}
        _compute_one(rec, facts, _Facts())
        return rec

    @pytest.mark.parametrize('concept,field', [
        ('rd', 'rd_intensity_xbrl'), ('sbc', 'sbc_pct_rev_xbrl'),
        ('cash', 'net_cash_to_mcap'), ('backlog', 'backlog_to_revenue'),
        ('advertising', 'brand_spend_pct_rev'), ('def_rev_current', 'deferred_rev_growth')])
    def test_old_figure_left_out(self, concept, field):
        rec = self._run(concept, {2017: 90.0, 2018: 100.0})
        assert field not in rec and field in rec['stale_xbrl_fields']
        rec = self._run(concept, {2024: 90.0, 2025: 100.0})
        assert rec[field] is not None and 'stale_xbrl_fields' not in rec

    def test_deferred_growth_needs_consecutive_years(self):
        assert 'deferred_rev_growth' not in self._run('def_rev_current', {2019: 50.0, 2025: 100.0})


class TestBadPrices:
    IDX = pd.bdate_range('2025-01-01', periods=6)

    def test_keeps_only_the_bars_after_the_last_bad_one(self):
        s = pd.Series([5.0, -1.0, 3.0, 0.0, 7.0, 8.0], self.IDX)
        assert after_last_invalid(s).tolist() == [7.0, 8.0]
        assert after_last_invalid(s.to_frame('Close'))['Close'].tolist() == [7.0, 8.0]

    def test_clean_empty_and_all_bad(self):
        s = pd.Series([1.0, float('nan'), 2.0], self.IDX[:3])
        assert after_last_invalid(s) is s
        assert after_last_invalid(None) is None
        assert after_last_invalid(pd.Series([-1.0, 0.0], self.IDX[:2])) is None

    def test_loaders(self, tmp_path):
        df = pd.DataFrame({'Close': [-5.0, -4.0, 1.0, 2.0, 3.0, 4.0], 'Volume': 10}, self.IDX)
        df.to_parquet(tmp_path / 'T.parquet')
        assert _load_local_prices('T', str(tmp_path)).min() == 1.0
        assert len(_load_local_ohlcv('T', str(tmp_path))) == 4


def test_net_cash_uses_the_rows_debt_when_none_is_tagged():
    """GM and DHI read as holding net cash: no debt tag we map."""
    facts = {'CashAndCashEquivalentsAtCarryingValue': {2025: 100.0}}
    for debt, want in ((400.0, -0.3), (0.0, 0.1), (None, 0.1)):
        rec = {'mcap': 1000.0, 'total_debt': debt,
               'edgar_history': {'revenue_history': {'2025': 1000.0}}}
        _compute_one(rec, facts, _Facts())
        assert rec['net_cash_to_mcap'] == pytest.approx(want)


class TestStaleRoic:
    def _fin(self, years, op, cash):
        cols = [pd.Timestamp(year=y, month=12, day=31) for y in sorted(years, reverse=True)]
        return {
            'income_statement': pd.DataFrame({c: {
                'Operating Income': op.get(c.year), 'Pretax Income': op.get(c.year),
                'Tax Provision': 0.0, 'Total Revenue': 1000.0} for c in cols}),
            'balance_sheet': pd.DataFrame({c: {
                'Stockholders Equity': 500.0, 'Total Debt': 0.0,
                'Cash And Cash Equivalents': cash.get(c.year, 0.0)} for c in cols})}

    def test_headline_withheld_when_recent_years_have_no_capital(self):
        years = range(2017, 2026)
        r = calculate_roic(self._fin(years, dict.fromkeys(years, 100.0),
                                     dict.fromkeys(range(2022, 2026), 900.0)))
        assert max(r['roic_by_year']) == '2021' and r['roic_stale']
        assert r['roic_median_5y'] is None and r['avg_roic'] is None
        assert r['roic_no_capital']

    def test_missing_debt_is_not_a_capital_problem(self):
        """HTZ: $20B of untagged debt read as no invested capital."""
        years = range(2017, 2026)
        fin = self._fin(years, dict.fromkeys(years, 100.0),
                        dict.fromkeys(range(2022, 2026), 900.0))
        fin['balance_sheet'].loc['Total Debt'] = float('nan')
        assert not calculate_roic(fin)['roic_no_capital']           # unknown
        fin['info'] = {'totalDebt': 2000.0}
        r = calculate_roic(fin)                                     # computable
        assert not r['roic_stale'] and not r['roic_no_capital']
        assert r['roic_by_year'] == {'2025': 100.0 / 1600.0}        # the rest unknown
        fin['info'] = {'totalDebt': 20.0}                           # still none
        assert calculate_roic(fin)['roic_no_capital']

    def test_old_operating_income_is_not_a_capital_problem(self):
        years = range(2017, 2026)
        r = calculate_roic(self._fin(years, dict.fromkeys(range(2017, 2022), 100.0), {}))
        assert r['roic_stale'] and not r['roic_no_capital']

    def test_one_year_behind_is_current(self):
        years = range(2017, 2026)
        r = calculate_roic(self._fin(years, dict.fromkeys(years, 100.0), {2025: 900.0}))
        assert not r['roic_stale'] and r['roic_median_5y'] == pytest.approx(0.2)

    def test_no_capital_is_not_left_out(self):
        r = self._row(roic_no_capital=True)
        score_and_rate([r])
        assert not r.get('_stale_inputs')
        assert r['_score_spread'] == 0.0 and r['incremental_roic'] is None

    def _row(self, **extra):
        return {'ticker': 'X', 'sector': 'Technology', 'roic_stale': True, 'spread': None,
             'roic_cv': None, 'fundamental_growth': None, 'incremental_roic': 0.4,
             'roic_by_year': {'2020': 0.3, '2021': 0.4},
             '_nopat_by_year': {'2020': 1.0, '2021': 9.0}, '_ic_by_year': {'2020': 5.0, '2021': 50.0}, **extra}

    def test_gates_built_on_it_are_left_out(self):
        r = self._row()
        score_and_rate([r])
        assert r['_stale_inputs'] == ['fundamental_growth', 'incremental_roic', 'roic_cv', 'spread']
        assert r['_score_spread'] is None and r['roic_trend_slope'] is None
