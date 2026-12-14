"""scripts/compare_universes.py: survivors against everyone."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts import compare_universes as cu
from scripts import historical_backtest as hb


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    monkeypatch.setattr(hb, 'MIN_ROWS', 5)


def _frames(scores, dates=('2017-06-30',)):
    return {d: pd.DataFrame({'ticker': [f'T{i}' for i in range(len(scores))], 'score': scores})
            for d in dates}


def _gone(ticker, exit_date='2018-01-15', reason='bankrupt'):
    return {ticker: {'reason': reason, 'exit_date': exit_date, 'delist_return': -.2}}


def test_failures_land_in_their_fifth():
    got = cu.failures_by_fifth(_frames(range(10)), _gone('T0'))
    assert got['rate'] == pytest.approx([.5, 0, 0, 0, 0])
    assert (got['bottom_share'], got['companies']) == (1.0, 1)


def test_tied_scores_are_shared_out_not_ranked_by_file_order():
    got = cu.failures_by_fifth(_frames([0.0] * 10), _gone('T0'))
    assert got['rate'] == pytest.approx([.1] * 5)


def test_acquisitions_and_later_failures_are_not_counted():
    assert cu.failures_by_fifth(_frames(range(10)), _gone('T0', reason='acquired')) is None
    assert cu.failures_by_fifth(_frames(range(10)), _gone('T0', '2019-01-15')) is None


def test_a_failure_window_never_reaches_the_holdout():
    assert cu.failures_by_fifth(_frames(range(10), ['2021-06-30']), _gone('T0', '2021-08-01')) is None


def test_change_is_paired_by_month():
    a = {'G': {'ic': {'2017-01-31': .1, '2017-02-28': .3, '2017-03-31': .9}}}
    b = {'G': {'ic': {'2017-01-31': .2, '2017-02-28': .4}}}
    got = cu.compare_measures(a, b, 30)['G']['ic']
    assert got['change']['mean'] == pytest.approx(.1)
    assert got['survivors']['months'] == 2


def test_loss_applies_to_bankruptcies_only():
    dep = {**_gone('A'), **_gone('B', reason='acquired')}
    got = cu.with_loss(dep, -1.0)
    assert (got['A']['delist_return'], got['B']['delist_return']) == (-1.0, -.2)
    assert cu.with_loss(dep, None) is dep


def test_builds_of_different_models_are_refused(tmp_path):
    for k, h in (('a', 'x'), ('b', 'y')):
        (tmp_path / k).mkdir()
        (tmp_path / k / 'meta.json').write_text(json.dumps({'params_hash': h}), encoding='utf-8')
    with pytest.raises(SystemExit, match='params_hash'):
        cu.main(['--survivors', str(tmp_path / 'a'), '--everyone', str(tmp_path / 'b')])


def test_monthly_stats_average_to_measure():
    rng = np.random.default_rng(0)
    g = hb.REBUILT[0].name
    frames = {}
    for d in ('2017-06-30', '2017-07-31'):
        df = pd.DataFrame({'ticker': [f'T{i}' for i in range(40)], 'score': rng.normal(size=40)})
        for x in hb.REBUILT:
            df['a:' + x.name], df['v:' + x.name] = True, rng.normal(size=40)
            df['s:' + x.name] = rng.normal(size=40)
        for c in hb.FACTORS:
            df[c] = rng.normal(size=40)
        frames[d] = df
    ret = {(d, 30): pd.Series(rng.normal(size=40), index=f['ticker']) for d, f in frames.items()}
    stats = hb.monthly_stats(frames, ret, 30, [g])
    assert hb.measure(frames, ret, 30, [g])[g]['ic']['mean'] == pytest.approx(
        np.mean(list(stats[g]['ic'].values())))
