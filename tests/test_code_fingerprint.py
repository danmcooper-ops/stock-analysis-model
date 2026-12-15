"""scripts/code_fingerprint.py: what counts as a change to a saved result."""
import pytest

from scripts import code_fingerprint as cf
from scripts import historical_backtest as hb

SOURCES = {
    'scripts/entry.py': 'from models.m import used\n\ndef go():\n    return used(1)\n\ndef other():\n    return 1\n',
    'models/m.py': 'K = 2\n\ndef used(x):\n    """Doc."""\n    return helper(x) * K\n\n'
                   'def helper(x):\n    return x\n\ndef unused():\n    return 0\n'}


@pytest.fixture
def repo(tmp_path):
    def write(**edits):
        for path, text in SOURCES.items():
            p = tmp_path / path
            p.parent.mkdir(exist_ok=True)
            a, b = edits.get(p.stem, ('', ''))
            assert a in text
            p.write_text(text.replace(a, b) if a else text, encoding='utf-8')
        return cf.units('scripts.entry', ['go'], root=str(tmp_path))
    return write


def test_it_follows_what_the_root_mentions_and_no_more(repo):
    assert set(repo()) == {'scripts/entry.py:go', 'models/m.py:used', 'models/m.py:helper', 'models/m.py:K'}


@pytest.mark.parametrize('edit, moved', [
    (('return x\n', 'return x + 1\n'), ['models/m.py:helper']),
    (('K = 2', 'K = 3'), ['models/m.py:K']),
    (('"""Doc."""', '"""Other words."""'), []),
    (('return helper(x) * K', 'return helper(x) * K  # why'), []),
    (('return 0', 'return 9'), [])])          # nothing reaches it
def test_only_changes_that_matter_count(repo, edit, moved):
    before = repo()
    assert cf.changed(before, repo(m=edit)) == moved
    assert (cf.combined(before) == cf.combined(repo(m=edit))) is (not moved)


def test_the_real_build_is_covered():
    """Changes of 2026-12-14 that the scoring hash did not see."""
    parts = hb.build_code()
    for unit in ('models/dcf.py:blend_fair_value_legs', 'models/ratios.py:calculate_roic',
                 'models/field_keys.py:debt_by_year', 'data/sec_xbrl_client.py:SECXBRLClient',
                 'data/splits.py:pending_spin_off', 'scripts/scoring.py:GATES',
                 'scripts/historical_backtest.py:withhold_net_debt', 'models/growth_v2_params.json'):
        assert unit in parts, unit
    assert not any(k.startswith(hb.NOT_IN_A_ROW) for k in parts)
    assert 'scripts/historical_backtest.py:measure' not in parts     # read later, changes no month


class TestStaleMonths:
    def test_names_what_moved(self):
        old, now = {'a.py:f': '1', 'a.py:g': '1'}, {'a.py:f': '2', 'a.py:g': '1'}
        meta = {'code': {cf.combined(old): old, cf.combined(now): now},
                'built': {'2014-01-31': cf.combined(old), '2014-02-28': cf.combined(now)}}
        assert hb.stale_months(meta, ['2014-01-31', '2014-02-28'], now) == (['2014-01-31'], ['a.py:f'])

    def test_a_build_with_no_record_is_stale(self):
        stale, what = hb.stale_months({}, ['2014-01-31'], {'a.py:f': '1'})
        assert stale == ['2014-01-31'] and what == ['built before the code was recorded']
        assert '1 of 1 months' in hb.describe_stale('x', stale, 1, what)
