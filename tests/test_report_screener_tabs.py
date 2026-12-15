"""The Financial Data table's tabs (TC/TL in templates/report.html), which the
iOS app's Screener is generated from: grouped by the model's pillars, each
figure in one place, every gate's figure on its pillar's tab."""
import os
import re

from scripts.scoring import GATES

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = open(os.path.join(REPO, 'templates', 'report.html'), encoding='utf-8').read()

# The pillar each gate category's figures live under.
PILLAR_TABS = {'Moat': 'prof', 'Valuation': ('val', 'mult'), 'Quality': 'hlth',
               'Growth': 'growth', 'Ownership': 'own'}


def _tabs():
    start = SRC.index('var TC={')
    block = SRC[start:SRC.index('\n};', start)]
    tabs = {}
    for name, body in re.findall(r"^  ([a-z]+):\[(.*)\],?$", block, re.M):
        tabs[name] = [k for k in re.findall(r"\{k:'([A-Za-z0-9_]+)'", body)
                      if k not in ('ticker', '_composite_score')]
    return tabs


def _tl():
    line = SRC[SRC.index('var TL={'):]
    return re.findall(r"([a-z]+):'([^']+)'", line[:line.index('};')])


def _tt_keys():
    start = SRC.index('var TT={')
    return set(re.findall(r"^\s*([A-Za-z0-9_]+):'", SRC[start:SRC.index('\n};', start)], re.M))


def test_tabs_follow_the_pillars():
    assert [k for k, _l in _tl()] == ['prices', 'prof', 'val', 'mult', 'hlth', 'growth',
                                      'own', 'stmt', 'mkt']
    assert dict(_tl())['prof'] == 'Moat' and dict(_tl())['hlth'] == 'Quality'
    assert set(_tabs()) == {k for k, _l in _tl()} - {'prices'}


def test_each_figure_has_one_tab():
    seen = {}
    for tab, keys in _tabs().items():
        assert len(keys) == len(set(keys)), tab
        for k in keys:
            seen.setdefault(k, []).append(tab)
    twice = {k: t for k, t in seen.items() if len(t) > 1}
    # Price alone leads both valuation tabs.
    assert twice == {'price': ['val', 'mult']}
    assert all(_tabs()[t][0] == 'price' for t in ('val', 'mult'))


def test_every_gate_figure_is_on_its_pillar_tab():
    tabs = _tabs()
    for g in GATES:
        homes = PILLAR_TABS[g.category]
        homes = homes if isinstance(homes, tuple) else (homes,)
        assert any(g.field in tabs[h] for h in homes), (g.name, g.field)


def test_every_column_has_a_tip():
    tips = _tt_keys()
    missing = [k for keys in _tabs().values() for k in keys if k not in tips]
    assert not missing


def test_retired_tabs_reopen_nearby():
    assert "var _TSUB_ALIAS={proj:'val',div:'own'};" in SRC
    assert 'curTSub=_tsubKey(p.ts)' in SRC


def test_every_column_reaches_the_page():
    # _row_context is a whitelist: a column it leaves out shows N/A for every
    # company, in the report and the app. st_* come from _attach_statements;
    # _sens_* from dcf_sens_range (the report splits it in the browser, the
    # app feed in _build_app_screener).
    from scripts.report_html import _build_app_screener, _row_context
    from scripts.scoring import gate_metadata
    keys = {k for ks in _tabs().values() for k in ks}
    row = {k: 1.0 for k in keys}
    row.update(ticker='T', rating='HOLD', dcf_sens_range=[80.0, 120.0])
    got = _row_context(row, gate_metadata(), set(), {}, {})
    got.update({k: 1.0 for k in keys if k.startswith('st_')})
    feed = _build_app_screener([got], '2026-12-15')
    from scripts.report_html import unpack_rows
    published = unpack_rows(feed['rows'])[0]
    missing = sorted(k for k in keys if k not in published)
    assert not missing
    assert published['_sens_low'] == 80.0 and published['_sens_high'] == 120.0
