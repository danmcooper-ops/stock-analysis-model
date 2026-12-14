"""scripts/change_check.py: what a change moved, and what it may not read."""
import subprocess

import numpy as np
import pandas as pd
import pytest

from scripts import change_check as cc
from scripts import code_fingerprint as cf

G = 'Quality: Net Debt/EBITDA'


def _frame(scores, gate=None, tickers=None):
    n = len(scores)
    return pd.DataFrame({'ticker': tickers or [f'T{i}' for i in range(n)], 'score': np.array(scores, float),
                         's:' + G: np.array(gate if gate is not None else [50.0] * n, float)})


def test_a_month_counts_what_moved():
    got, change = cc.compare_month(_frame([10, 20, 30], [5, 5, np.nan]), _frame([10, 24, 30], [5, np.nan, 9]))
    assert (got['rows'], got['gained'], got['lost'], got['moved'], got['by3']) == (3, 0, 0, 1, 1)
    assert change['T1'] == 4.0 and got['rank'] == 1.0
    n, _mean, blank, filled = got['gates'][G]
    assert (n, blank, filled) == (2, 1, 1)


def test_companies_on_one_side_only_are_not_score_moves():
    got, _ = cc.compare_month(_frame([10, 20], tickers=['A', 'B']), _frame([20, 30], tickers=['B', 'C']))
    assert (got['gained'], got['lost'], got['moved']) == (1, 1, 0)
    assert got['gates'] == {}


def test_report_says_when_nothing_moved(capsys):
    f = {'2018-06-29': _frame([10, 20, 30])}
    cc.report(f, f, {}, {})
    assert 'Nothing moved' in capsys.readouterr().out


def test_report_compares_ranking_on_the_same_months(capsys):
    n = 250
    rng = np.arange(n, dtype=float)
    before, after = {'2018-06-29': _frame(rng[::-1])}, {'2018-06-29': _frame(rng)}
    returns = {('2018-06-29', 30): pd.Series(rng, index=[f'T{i}' for i in range(n)])}
    cc.report(before, after, returns, {})
    out = capsys.readouterr().out
    assert '-1.000  +1.000  +2.000   1 of 1' in out and 'do not show it is an improvement' in out


class TestMonths:
    def test_the_default_months_stay_clear_of_the_holdout(self):
        cc.check_months(list(cc.MONTHS))

    @pytest.mark.parametrize('month, why', [('2021-03-31', 'locked'), ('2023-06-30', 'locked'),
                                            ('2018-06-28', 'last trading day')])
    def test_others_are_refused(self, month, why):
        with pytest.raises(SystemExit, match=why):
            cc.check_months([month])


def test_settings_come_from_the_env_file_but_do_not_override(tmp_path, monkeypatch):
    (tmp_path / '.env').write_text('FRED_API_KEY="abc"\nDCF_GROWTH_MODEL=v2\nALPACA_SECRET_KEY=x\n', encoding='utf-8')
    monkeypatch.delenv('FRED_API_KEY', raising=False)
    monkeypatch.delenv('ALPACA_SECRET_KEY', raising=False)
    monkeypatch.setenv('DCF_GROWTH_MODEL', 'v1')
    env = cc.settings(str(tmp_path))
    assert env['FRED_API_KEY'] == 'abc' and env['DCF_GROWTH_MODEL'] == 'v1' and 'ALPACA_SECRET_KEY' not in env


def test_a_side_is_keyed_by_code_growth_model_and_snapshot():
    ids = {cc.side_id({'a': '1'}, {}, 'd'), cc.side_id({'a': '2'}, {}, 'd'), cc.side_id({'a': '1'}, {}, 'e'),
           cc.side_id({'a': '1'}, {'DCF_GROWTH_MODEL': 'v2'}, 'd')}
    assert len(ids) == 4


def test_prune_keeps_the_newest(tmp_path):
    import os
    for i in range(4):
        (tmp_path / str(i)).mkdir()
        os.utime(tmp_path / str(i), (i, i))
    cc.prune(str(tmp_path), 2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['2', '3']


def test_the_throwaway_checkout_is_removed():
    try:
        subprocess.run(['git', '-C', cf.ROOT, 'rev-parse', 'HEAD'], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip('not a git checkout')
    import os
    with cc.checkout('HEAD') as tree:
        assert os.path.exists(os.path.join(tree, 'scripts', 'change_check.py')) or os.path.isdir(tree)
    assert not os.path.exists(tree)
