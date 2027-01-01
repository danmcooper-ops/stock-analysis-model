"""scripts/growth_departures.py: windows that end early, and who counts."""
import math

import pandas as pd
import pytest

from models import growth_v2
from scripts import growth_departures as gd


def _row(last, reason=None, exit_date=None, first=2010, **kw):
    ys = range(first, last + 1)
    return {'ticker': 'A', 'cik': '1', 'sector': 'Energy', 'delisted': bool(reason), 'reason': reason,
            'exit_date': exit_date, 'edgar_history': {
                'revenue_history': {str(y): 1000.0 for y in ys},
                'operating_cf_history': {str(y): 120.0 for y in ys},
                'capex_history': {str(y): 20.0 for y in ys}}, **kw}


def test_complete_window_is_scored_as_before():
    got = gd.cases([_row(2020)], {'A': {2015}})
    assert [(c['origin'], c['window'], c['future']) for c in got] == [(2015, 'complete', [100.0] * 5)]


def test_failure_reads_as_no_cash_after_the_last_filing():
    got = gd.cases([_row(2016, 'bankrupt', '2017-08-01')], {'A': {2014}})
    assert [(c['window'], c['future']) for c in got] == [('failed', [100.0, 100.0, 0, 0, 0])]


def test_a_total_loss_lands_below_every_band():
    c = gd.cases([_row(2014, 'bankrupt', '2015-08-01')], {'A': {2014}})[0]
    err, pit, _ = gd.score(c, growth_v2.load_params())
    assert (err, pit) == (-math.inf, 0.0)


@pytest.mark.parametrize('reason,window', [('acquired', 'bought'), ('other', 'other')])
def test_other_exits_are_labelled(reason, window):
    got = gd.cases([_row(2016, reason, '2017-08-01')], {'A': {2014}})
    assert [c['window'] for c in got] == [window]


def test_bankruptcy_after_the_window_does_not_explain_a_gap():
    got = gd.cases([_row(2016, 'bankrupt', '2024-08-01')], {'A': {2014}})
    assert [c['window'] for c in got] == ['other']


def test_only_years_with_a_backtest_row_count():
    f = {'2016-03-31': pd.DataFrame({'ticker': ['A']}), '2016-04-29': pd.DataFrame({'ticker': ['A', 'B']})}
    assert gd.in_universe(f) == {'A': {2015}, 'B': {2015}}
    assert gd.cases([_row(2020)], {'B': {2015}}) == []


def test_filling_a_window_changes_nothing_known_at_the_origin():
    whole = gd.cases([_row(2020)], {'A': {2014}})[0]
    cut = gd.cases([_row(2015, 'bankrupt', '2016-08-01')], {'A': {2014}})[0]
    assert all(whole[k] == cut[k] for k in ('named', 'base', 'fcf_vol', 'rev_vol', 'log_rev', 'estimate'))


def test_stand_ins_come_from_departures_one_per_acquisition():
    every = [{'gone': True, 'window': w} for w in ('complete', 'failed', 'bought', 'bought', 'other')]
    every.append({'gone': False, 'window': 'complete'})
    got = gd.stand_ins(every)
    assert len(got) == 2 and all(c['gone'] and c['window'] in ('complete', 'failed') for c in got)
