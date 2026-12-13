"""Spin-offs newer than the last annual report: detection and held valuations."""
from datetime import date

import pandas as pd
import pytest

from data.splits import (
    APPLIED_KEY,
    adjust_for_ticker,
    is_spin_off_factor,
    pending_spin_off,
)
from scripts.scoring import GATES, _gate_stale, prepare_scoring_fields, score_and_rate

# Corteva as filed: 672M shares, fiscal years ending in December.
CTVA = {'shares_history': {'2025-06-30': 680e6, '2025-12-31': 672e6},
        'earnings_history': {'2024': 9e8, '2025': 1.1e9},
        'fy_ends': {'2024': '2024-12-31', '2025': '2025-12-31'}}


def _prices(tmp_path, **events):
    """One parquet per ticker with ``{iso date: Stock Splits entry}``."""
    idx = pd.bdate_range('2024-01-01', '2026-12-10')
    for ticker, rows in events.items():
        df = pd.DataFrame({'Close': 10.0, 'Stock Splits': 0.0, 'Dividends': 0.0}, index=idx)
        for d, v in rows.items():
            df.loc[d, 'Stock Splits'] = v
        df.to_parquet(tmp_path / f'{ticker}.parquet')
    return str(tmp_path)


class TestDetection:
    def test_a_factor_that_is_no_split_ratio(self, tmp_path):
        p = _prices(tmp_path, REZI={'2026-08-04': 1.437})
        assert pending_spin_off(CTVA, 'REZI', p) == {'date': '2026-08-04', 'gone': 0.3041}

    def test_a_factor_that_resembles_a_split(self, tmp_path):
        p = _prices(tmp_path, CTVA={'2026-10-01': 6.665})
        assert pending_spin_off(CTVA, 'CTVA', p, 667e6) == {
            'date': '2026-10-01', 'gone': 0.85}

    @pytest.mark.parametrize('ratio', [2.0, 1.5, 10.0, 20 / 3, 6.6667, 1.3333])
    def test_a_real_split_is_never_one(self, ratio):
        """Even while Yahoo's share count still reads the old basis."""
        assert not is_spin_off_factor(ratio, date(2026, 10, 1), CTVA, 672e6)

    def test_a_near_miss_whose_shares_did_move_is_a_split(self):
        assert not is_spin_off_factor(6.665, date(2026, 10, 1), CTVA, 672e6 * 6.665)
        assert not is_spin_off_factor(6.665, date(2026, 10, 1), CTVA, None)

    def test_reverse_splits_are_not_spin_offs(self):
        assert not is_spin_off_factor(0.1, date(2026, 10, 1), CTVA, 67e6)

    def test_one_before_the_last_year_end_is_already_in_the_statements(self, tmp_path):
        p = _prices(tmp_path, T={'2025-12-01': 1.4})
        assert pending_spin_off(CTVA, 'T', p) is None

    def test_a_small_one_is_ignored(self, tmp_path):
        p = _prices(tmp_path, CMCSA={'2026-01-05': 1.067})
        assert pending_spin_off(CTVA, 'CMCSA', p) is None

    def test_two_small_ones_add_up(self, tmp_path):
        p = _prices(tmp_path, T={'2026-03-02': 1.12, '2026-09-01': 1.12})
        assert pending_spin_off(CTVA, 'T', p) == {'date': '2026-09-01', 'gone': 0.2028}

    def test_no_history_or_prices(self, tmp_path):
        assert pending_spin_off(None, 'T', str(tmp_path)) is None
        assert pending_spin_off(CTVA, 'T', str(tmp_path)) is None
        assert pending_spin_off(CTVA, 'T', None) is None


def test_a_spin_off_does_not_restate_share_counts(tmp_path):
    p = _prices(tmp_path, CTVA={'2026-10-01': 6.665})
    got = adjust_for_ticker(CTVA, 'CTVA', p, 667e6)
    assert got['shares_history'] == CTVA['shares_history'] and APPLIED_KEY not in got


def _row(**extra):
    return {'ticker': 'CTVA', 'sector': 'Basic Materials', 'price': 7.75, 'mcap': 5.2e9,
            'revenue': 17.4e9, 'operating_income': 1.87e9, 'operating_margin': 0.107,
            'enterprise_value': 4.0e9, 'fcf': 2.8e9, 'dcf_fv': 32.4, 'epv_growth_fv': 25.0,
            'rim_fv': 10.1, 'p_tbv': 0.8, 'tangible_book_ps': 9.0, 'mult_vs_hist': -0.8,
            'mult_hist_years': 8, 'shareholder_yield': 0.3, 'piotroski': 7,
            'mc_p10_fv': 20.0, 'mc_confidence': 'HIGH (10%)',
            'edgar_history': {'years_available': 8}, **extra}


SPIN = {'date': '2026-10-01', 'gone': 0.85}


class TestHeldValuation:
    def test_fair_values_and_price_ratios_are_blank(self):
        r = _row(spin_off=SPIN)
        prepare_scoring_fields([r])
        for f in ('mos', '_fv_effective', 'dcf_fv', 'fcf_yield', 'ebit_ev', 'p_tbv',
                  'shareholder_yield', 'mult_vs_hist', 'fv_dispersion', 'mc_p10_fv'):
            assert r[f] is None, f
        assert r['_fv_source'] == 'spin_off'
        assert r['revenue'] == 17.4e9 and r['piotroski'] == 7

    def test_every_valuation_gate_is_stale_not_failed(self):
        r = _row(spin_off=SPIN)
        prepare_scoring_fields([r])
        for g in GATES:
            if g.category == 'Valuation' or g.field == 'shareholder_yield':
                assert _gate_stale(g, r), g.name

    def test_the_score_rests_on_the_other_categories(self):
        held, plain = _row(spin_off=SPIN), _row()
        score_and_rate([held])
        score_and_rate([plain])
        assert held['_score_valuation'] is None and plain['_score_valuation'] > 50
        assert held['_composite_score'] is not None
        assert held['_composite_score'] < plain['_composite_score']

    @pytest.mark.parametrize('inapplicable', [
        {'tangible_book_ps': -5.0, 'p_tbv': None}, {'mult_hist_years': 2}])
    def test_a_gate_that_cannot_apply_does_not_leave_valuation_at_zero(self, inapplicable):
        """MIDD (negative tangible book) and REZI (short history)."""
        r = _row(spin_off=SPIN, **inapplicable)
        score_and_rate([r])
        assert r['_score_valuation'] is None

    def test_the_flag_names_the_spin_off(self):
        r = _row(spin_off=SPIN)
        score_and_rate([r])
        assert any('spun off 85%' in x and '2026-10-01' in x for x in r['_rating_cap_reasons'])

    def test_scoring_twice_changes_nothing(self):
        r = _row(spin_off=SPIN)
        score_and_rate([r])
        first = r['_composite_score']
        score_and_rate([r])
        assert r['_composite_score'] == first and r['mos'] is None

    @pytest.mark.parametrize('none', [{}, {'spin_off': None}])
    def test_other_rows_are_untouched(self, none):
        r = _row(**none)
        prepare_scoring_fields([r])
        assert r['mos'] == pytest.approx(1 - 7.75 / 32.4) and r['_fv_source'] == 'dcf'
