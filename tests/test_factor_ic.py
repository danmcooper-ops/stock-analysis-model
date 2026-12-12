"""Composite IC net of common factors (models/factor_ic.py)."""
from datetime import date, timedelta

import numpy as np
import pytest

from models.factor_ic import FACTOR_FIELDS, MIN_ROWS, snapshot_factor_ic, summarize
from scripts import backtest as bt
from scripts.backtest_cloud import factor_ic_notices


def _snapshot(rng, kind, n=600):
    """``tilt``: the score is low volatility, and so are the returns.
    ``skill``: the score ranks returns and is unrelated to any factor."""
    F = {k: rng.normal(0, 1, n) for k in FACTOR_FIELDS}
    z = rng.normal(0, 1, n)
    drive = -F['realized_vol'] if kind == 'tilt' else z
    return ([f'S{i % 8}' for i in range(n)], drive + rng.normal(0, 0.5, n),
            0.05 * drive + rng.normal(0, 0.05, n), F)


def test_tilt_vanishes_and_skill_survives():
    tilt = snapshot_factor_ic(*_snapshot(np.random.default_rng(0), 'tilt'))
    assert tilt['raw'] > 0.4
    for k in ('ex_volatility', 'factor_neutral', 'factor_sector_neutral'):
        assert abs(tilt[k]) < 0.15
    assert tilt['neutral_minus_raw'] == pytest.approx(tilt['factor_neutral'] - tilt['raw'])
    assert tilt['factors']['realized_vol']['score_corr'] < -0.7
    skill = snapshot_factor_ic(*_snapshot(np.random.default_rng(1), 'skill'))
    assert skill['factor_neutral'] == pytest.approx(skill['raw'], abs=0.05)
    assert skill['raw'] > 0.4


def test_sector_control():
    rng = np.random.default_rng(2)
    sec, _, _, F = _snapshot(rng, 'skill')
    lvl = np.array([int(g[1]) for g in sec], dtype=float)
    r = snapshot_factor_ic(sec, lvl + rng.normal(0, 1, 600), lvl + rng.normal(0, 1, 600), F)
    assert r['factor_neutral'] > 0.5 and abs(r['factor_sector_neutral']) < 0.15


def test_incomplete_rows_leave_every_component_and_the_floor_holds():
    sec, s, r, F = _snapshot(np.random.default_rng(3), 'skill')
    F['mcap'][:100] = np.nan
    res = snapshot_factor_ic(sec, s, r, F)
    assert res['n_rows'] == 500 and res['n_scored'] == 600
    keep = {k: v[100:] for k, v in F.items()}
    assert res['raw'] == pytest.approx(snapshot_factor_ic(sec[100:], s[100:], r[100:], keep)['raw'])
    F['mcap'][MIN_ROWS - 1:] = np.nan
    assert snapshot_factor_ic(sec, s, r, F) is None
    assert snapshot_factor_ic([], [], [], {k: [] for k in FACTOR_FIELDS}) is None
    assert snapshot_factor_ic(sec, np.zeros(600), r, keep | F) is None


def test_constant_factor_is_harmless():
    sec, s, r, F = _snapshot(np.random.default_rng(4), 'skill')
    F['beta_adjusted'][:] = 1.0
    res = snapshot_factor_ic(sec, s, r, F)
    assert res['factors']['beta_adjusted'] == {'ic': None, 'score_corr': None}
    assert res['factor_neutral'] == pytest.approx(res['raw'], abs=0.05)
    assert summarize([(date(2026, 7, 1), res)], 30)['factors']['beta_adjusted']['ic'] is None


def _metrics(kind, n_days=61):
    rng = np.random.default_rng(9)
    out = []
    for d in range(n_days):
        sec, s, r, F = _snapshot(rng, kind, 120)
        out.append({'run_date': (date(2026, 7, 1) + timedelta(days=d)).isoformat(), 'horizon': 30,
                    'details': [{'ticker': f'T{i}', 'sector': sec[i], 'rating': 'HOLD',
                                 '_composite_score': float(s[i]), 'excess_return': float(r[i]),
                                 **{k: float(F[k][i]) for k in FACTOR_FIELDS}}
                                for i in range(120)]})
    return out


def test_summary_and_printing(capsys):
    m = _metrics('tilt')
    m[0]['details'][0].update(mcap=None)
    m[0]['details'][1].update(excess_return=None)
    fic = bt.factor_ic_breakdown(m)
    c = fic[30]['components']
    assert c['raw']['mean'] > 0.4 > 0.1 > abs(c['factor_neutral']['mean'])
    assert c['factor_neutral']['n_blocks'] == 3 and len(fic[30]['by_period']) == 3
    assert 0.99 < fic[30]['row_share'] < 1
    summary = bt.build_measure_summary(m, [30], None, '2026-12-13', {}, {})
    assert summary['factor_ic']['30']['components']['raw']['mean'] == c['raw']['mean']
    bt.print_factor_ic(fic)
    out = capsys.readouterr().out
    assert 'Net of all factors' in out and 'Volatility' in out
    # Rows recorded without the factor fields measure nothing, and say nothing.
    for x in m:
        for d in x['details']:
            d.pop('realized_vol')
    assert bt.factor_ic_breakdown(m) == {}


def test_compare_notices_a_factor_neutral_verdict_change():
    def summ(lo, hi):
        return {'factor_ic': {'30': {'components': {'factor_neutral': {
            'mean': (lo + hi) / 2, 'ci_low': lo, 'ci_high': hi, 'n_blocks': 4}}}}}
    lines = factor_ic_notices(summ(0.01, 0.05), summ(-0.01, 0.04))
    assert len(lines) == 1 and 'net of beta' in lines[0]
    assert factor_ic_notices(summ(0.01, 0.05), summ(0.02, 0.06)) == []
    assert factor_ic_notices(summ(0.01, 0.05), {}) == []
