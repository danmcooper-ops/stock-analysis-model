"""EBIT/EV is left out when EV is a sliver of market cap (scoring)."""
from scripts.scoring import (EBIT_EV_MIN_EV_TO_MCAP, GATES, _gate_stale,
                             prepare_scoring_fields)
from models.quality import calculate_ebitda
import pandas as pd

_GATE = next(g for g in GATES if g.field == 'ebit_ev')


def _row(ev, mcap=1000.0, op=100.0):
    return {'ticker': 'X', 'sector': 'Technology', 'price': 10.0,
            'mcap': mcap, 'enterprise_value': ev, 'operating_income': op}


def test_small_ev_leaves_the_gate_out_as_stale():
    r = _row(ev=EBIT_EV_MIN_EV_TO_MCAP * 1000.0 * 0.5)   # 5% of market cap
    prepare_scoring_fields([r])
    assert r['_ev_small'] is True and r['ebit_ev'] is None
    assert 'ebit_ev' in r['_stale_inputs'] and _gate_stale(_GATE, r)


def test_ordinary_ev_is_unchanged():
    r = _row(ev=800.0)
    prepare_scoring_fields([r])
    assert r['_ev_small'] is False and r['ebit_ev'] == 100.0 / 800.0
    assert 'ebit_ev' not in (r.get('_stale_inputs') or ())


def test_guard_is_idempotent_and_clears_when_ev_recovers():
    r = _row(ev=20.0)
    prepare_scoring_fields([r])
    prepare_scoring_fields([r])
    assert r['_stale_inputs'].count('ebit_ev') == 1
    r['enterprise_value'] = 900.0
    prepare_scoring_fields([r])
    assert r['ebit_ev'] == 100.0 / 900.0 and 'ebit_ev' not in r['_stale_inputs']


def test_calculate_ebitda_reads_operating_income_plus_da():
    inc = pd.DataFrame({'2025': [120.0]}, index=['Operating Income'])
    cf = pd.DataFrame({'2025': [30.0]}, index=['Depreciation And Amortization'])
    assert calculate_ebitda({'income_statement': inc, 'cash_flow': cf}) == 150.0
    assert calculate_ebitda({'income_statement': inc}) is None          # no D&A line: not EBIT
    nod = pd.DataFrame({'2025': [5.0]}, index=['Capital Expenditure'])
    assert calculate_ebitda({'income_statement': inc, 'cash_flow': nod}) is None
    assert calculate_ebitda({'income_statement': pd.DataFrame()}) is None
