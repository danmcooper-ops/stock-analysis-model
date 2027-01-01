# tests/test_report_pool_history.py
"""The sector page's Pool History and Share Shifts render what
models/sector_pool.py computed. Node evaluates the template's own functions
on a history built by the real module."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from models.sector_pool import (economic_history, economic_pool, industry_pools,
                                 pool_structure, sector_pool_history, universe_totals)
from models.value_chain import value_chain_pools

from score_band_js import band_js  # noqa: E402

TEMPLATE = Path(__file__).resolve().parents[1] / 'templates' / 'report.html'
YEARS = list(range(2016, 2026))


def _fn(src, name):
    one = re.search(r'^function ' + re.escape(name) + r'\(.*\}$', src, re.M)
    if one and one.group(0).count('{') == one.group(0).count('}'):
        return one.group(0)
    m = re.search(r'^function ' + re.escape(name) + r'\(.*?^\}', src, re.S | re.M)
    assert m, name
    return m.group(0)


def _row(t, rev, margin, growth, rating='BUY'):
    rev_by = {y: rev * (1 + growth) ** (y - 2016) for y in YEARS}
    oi_by = {y: v * margin for y, v in rev_by.items()}
    return {'ticker': t, 'company_name': t + ' Corp', 'sector': 'Tech',
            'rating': rating, '_composite_score': {'BUY': 70.0, 'PASS': 10.0}[rating], 'revenue': rev_by[2025], 'operating_income': oi_by[2025],
            'edgar_history': {'revenue_history': rev_by,
                              'operating_income_history': oi_by}}


def _render(history, call, tmp_path, entry=None, chains=None):
    src = TEMPLATE.read_text(encoding='utf-8')
    names = ['_ppFy', '_ppFy1', '_ppPct', '_ppSgnPct', '_ppBn', '_ord',
             '_pphNice', '_pphSvgs', 'renderPoolHistory', '_ppShiftRows', 'renderPoolShifts',
             '_ppIndCls', '_ppiV', '_ppiTh', 'renderPoolIndustries', '_ppEpRows', 'renderPoolEcon',
             '_ppStructureStats', '_qHelp', '_noteQ', '_ppChurnTd', '_ppMaubChart',
             '_ppEconHistHtml', '_ppSkewTd', '_vcTh', '_vcRows', 'renderValueChains']
    sp = dict(entry or {}, history=history)
    js = '\n'.join(
        [band_js(src), "var RC={'BUY':'#1a9850','PASS':'#de2d26'};",
         'function _esc(s){return String(s);}function _attr(s){return String(s);}',
         'var _ppEconYr={},_ppEconSrc={},_vcSel=null,_vcView="rev",_vcSort=null;',
         'var VALUE_CHAINS=' + json.dumps(chains or {}) + ';']
        + [_fn(src, n) for n in names]
        + ['var SECTOR_POOL=' + json.dumps({'Tech': sp}) + ';',
           'process.stdout.write(' + call + ');'])
    script = tmp_path / 'h.js'
    script.write_text(js, encoding='utf-8')
    return subprocess.run(['node', str(script)], capture_output=True, text=True,
                          check=True).stdout


pytestmark = pytest.mark.skipif(shutil.which('node') is None,
                                reason='node not installed')


def test_history_draws_every_year_and_states_the_split(tmp_path):
    rows = [_row('AAA', 100, 0.10, 0.12), _row('BBB', 80, 0.15, 0.0, 'PASS'),
            _row('CCC', 60, 0.08, 0.03)]
    h = sector_pool_history(rows)
    html = _render(h, "renderPoolHistory('Tech')", tmp_path)
    assert html.count('class="pph-bar') == len(h['points']) == 10
    # one chart: bars on the $ axis, the margin line on the % axis, with a key
    assert html.count('<svg class="pph-svg"') == 1
    assert 'Operating-profit pool <b>' in html and 'Net operating margin <b>' in html
    assert 'Where the growth came from' in html
    assert 'Cycle position' in html and 'Concentration trend' in html
    assert 'FY2018–20 with FY2023–25' in html
    d = h['decomposition']
    assert '%+.1f%%/yr' % (d['pool_cagr'] * 100) in html


def test_incomplete_year_is_a_footnote_not_a_bar(tmp_path):
    """A year most filers have not reported yet drew as a stub bar that read
    as a collapse; it is left out of both charts and named in a footnote."""
    rows = [_row('AAA', 100, 0.10, 0.12), _row('BBB', 80, 0.15, 0.0),
            _row('CCC', 60, 0.08, 0.03)]
    rows[0]['edgar_history']['revenue_history'][2026] = 200
    rows[0]['edgar_history']['operating_income_history'][2026] = 30
    h = sector_pool_history(rows)
    html = _render(h, "renderPoolHistory('Tech')", tmp_path)
    assert html.count('class="pph-bar') == sum(p['complete'] for p in h['points'])
    assert '>2026<' not in html and 'inc"' not in html
    assert 'FY2026 left out: only part of the sector has reported it' in html


def test_shifts_list_gainers_and_losers_with_click_through(tmp_path):
    rows = [_row('AAA', 100, 0.10, 0.12), _row('BBB', 80, 0.15, -0.02, 'PASS'),
            _row('CCC', 60, 0.08, 0.03)]
    html = _render(sector_pool_history(rows), "renderPoolShifts('Tech')", tmp_path)
    up, down = html.split('Lost share')
    assert 'data-tk="AAA"' in up and 'data-tk="BBB"' in down
    assert 'onclick="openDet(this.dataset.tk)"' in html
    assert 'border-left-color:#de2d26' in down     # BBB's score, under 25


def test_no_history_renders_nothing(tmp_path):
    assert _render(None, "renderPoolHistory('Tech')+'|'+renderPoolShifts('Tech')",
                   tmp_path) == '|'


def _step2_rows():
    ic = {'2025': 400.0}
    rows = [dict(_row('AAA', 100, 0.30, 0.12), industry='Semis', spread=0.25,
                 _ic_by_year=ic, mcap=5000),
            dict(_row('AAB', 90, 0.25, 0.10), industry='Semis', spread=0.15,
                 _ic_by_year=ic, mcap=3000),
            dict(_row('AAC', 85, 0.20, 0.08), industry='Semis', spread=0.08,
                 _ic_by_year=ic, mcap=2000),
            dict(_row('BBA', 80, 0.05, 0.0, 'PASS'), industry='Services', spread=-0.04,
                 _ic_by_year=ic, mcap=300),
            dict(_row('BBB', 70, 0.06, 0.01), industry='Services', spread=-0.02,
                 _ic_by_year=ic, mcap=350),
            dict(_row('BBC', 60, 0.04, 0.02), industry='Services', spread=0.01,
                 _ic_by_year=ic, mcap=250)]
    for r in rows:
        r['enterprise_value'] = r['mcap'] * 1.1
    return rows


def test_industries_view_draws_and_tabulates_each_industry(tmp_path):
    rows = _step2_rows()
    html = _render(None, "renderPoolIndustries('Tech')", tmp_path,
                   {'industries': industry_pools(rows)})
    assert html.count('class="ppi-bar') == 2
    assert 'ppi-pos' in html and 'ppi-neg' in html          # spread colours
    assert len(re.findall(r'<tr class="ppi-ind" data-k="\d+" onclick="dashIndustryJump\(', html)) == 2 and 'Pool CAGR' in html
    # every row and bar opens the Gate Matrix on its industry, by index
    assert html.count("onclick=\"dashIndustryJump('Tech',") == 4


def test_industry_drilldown_filters_by_sector_and_member_names(tmp_path):
    src = TEMPLATE.read_text(encoding='utf-8')
    js = '\n'.join([
        'var _dashFilter={type:"industry",sector:"Tech",label:"Other industries",members:["Odd","Other"]};',
        _fn(src, '_dashPass'), _fn(src, '_dashLabel'),
        'var rows=[{sector:"Tech",industry:"Odd"},{sector:"Tech"},{sector:"Tech",industry:"Semis"},'
        '{sector:"Energy",industry:"Odd"}];',
        'process.stdout.write(JSON.stringify([rows.map(_dashPass),_dashLabel()]));'])
    script = tmp_path / 'df.js'
    script.write_text(js, encoding='utf-8')
    out = json.loads(subprocess.run(['node', str(script)], capture_output=True, text=True,
                                    check=True).stdout)
    assert out == [[True, True, False, False], 'Tech \u203a Other industries']


def test_econ_states_both_market_shares_and_the_exclusions(tmp_path):
    rows = _step2_rows()
    uni = universe_totals(rows)
    e = economic_pool(rows, uni)
    html = _render(None, "renderPoolEcon('Tech')", tmp_path, {'economic': e})
    assert 'of US operating profit but' in html
    assert 'Largest value creators' in html and 'data-tk="AAA"' in html
    assert 'data-tk="BBA"' in html.split('Largest value destroyers')[1]
    assert 'Not measured' not in html                       # nothing excluded


_TILES = "_ppStructureStats(SECTOR_POOL.Tech.structure_stats,SECTOR_POOL.Tech.stats)"


def test_structure_stats_render_the_four_tiles(tmp_path):
    rows = _step2_rows()
    st = pool_structure(rows, universe_totals(rows))
    html = _render(None, _TILES, tmp_path,
                   {'structure_stats': st, 'stats': {'hhi': 0.035, 'cr4': 0.306}})
    for title in ('Concentration', 'Margin spread', 'Loss-makers', 'Price of the pool'):
        assert '<b>%s</b>' % title in html
    tile = html.split('<b>Concentration</b>')[1].split('</div>')[0]
    # the two top-4 sets are named apart, and each HHI says what it is on
    assert 'The top 4 by revenue hold 31% of sector revenue' in tile
    assert 'the top 4 by profit earn' in tile
    assert 'HHI 0.035 on revenue (competitive)' in tile and ' on profit.' in tile


def test_concentration_tile_stands_on_either_half(tmp_path):
    """structure_stats is built under a try and the revenue HHI/CR4 are null
    under three tickers: either half alone still draws the tile, and
    neither draws nothing at all."""
    rows = _step2_rows()
    st = pool_structure(rows, universe_totals(rows))
    rev_only = _render(None, _TILES, tmp_path, {'stats': {'hhi': 0.3, 'cr4': 0.8}})
    assert '<b>Concentration</b>The top 4 by revenue hold 80% of sector revenue. HHI 0.300 on revenue (concentrated).</div>' in rev_only
    prof_only = _render(None, _TILES, tmp_path, {'structure_stats': st, 'stats': {'hhi': None, 'cr4': None}})
    assert '<b>Concentration</b>The top 4 by profit earn' in prof_only and 'on revenue' not in prof_only
    no_pool = dict(st, profit_cr4=None, profit_hhi=None, lorenz=None)
    html = _render(None, _TILES, tmp_path, {'structure_stats': no_pool, 'stats': {'hhi': 0.2, 'cr4': 0.5}})
    assert 'HHI 0.200 on revenue (moderately concentrated).' in html and 'on profit' not in html
    assert _render(None, _TILES, tmp_path, {}) == ''


def _render_signals(entry, tmp_path, stored=None, data=None, macro=None):
    src = TEMPLATE.read_text(encoding='utf-8')
    names = ['_ppFy', '_ppFy1', '_ppPct', '_ppSgnPct', '_ord', '_ppRankOf', '_ppWin', '_ppfSpark',
             '_ppfEvidence', '_ppfExpVal', '_ppfChips', '_ppfExposure', '_ppfBalance',
             '_ppfThChev', '_ppfCard', '_ppfLive', '_windState', '_windGroup', '_ppfCol', '_qHelp', '_windMatrixLi',
             '_noteQ', '_ppfMacroRead', '_ppfMacroRow', '_macSentences', 'renderPoolSectorSignals']
    consts = '\n'.join(re.search(r'^var %s=.*$' % v, src, re.M).group(0)
                       for v in ('_PPF_ST', '_PPF_ORDER', '_PPF_TYPE'))
    store = ('var localStorage={getItem:function(){return %s;}};' % json.dumps(json.dumps(stored))
             if stored is not None else '')
    js = '\n'.join([band_js(src) + store + "var RC={'BUY':'#1a9850','PASS':'#de2d26'};var DATA=" + json.dumps(data or []) + ";"
                    + 'var MACRO_SUM=' + json.dumps(macro) + ';var MACRO=null;',
                    'function _esc(s){return String(s);}function _attr(s){return String(s);}'
                    'function _linkifyTickers(s){return s;}',
                    consts] + [_fn(src, n) for n in names]
                   + ['var SECTOR_POOL=' + json.dumps({'Real Estate': entry}) + ';',
                      "process.stdout.write(renderPoolSectorSignals('Real Estate'));"])
    script = tmp_path / 's.js'
    script.write_text(js, encoding='utf-8')
    return subprocess.run(['node', str(script)], capture_output=True, text=True,
                          check=True).stdout


def test_forces_read_as_bulleted_rows_with_plain_word_statuses(tmp_path):
    from models.sector_forces import evaluate_forces
    from tests.test_sector_forces import _sidecar
    side = _sidecar('DGS10', [3.0 + 0.02 * k for k in range(120)])
    side['sector_data'] = {'Real Estate': {'etf': 'XLRE', 'rs_3m': -0.10, 'rs_6m': -0.17}}
    html = _render_signals({'forces': evaluate_forces('Real Estate', side, {})}, tmp_path)
    tw, hw = html.split('>▼ Headwinds<')
    assert html.count('<div class="ppf wind-row ppf-') == 6
    assert 'ppf-st ppf-active"><i class="ppf-dot"></i>Acting now' in hw
    assert 'ppf-st ppf-dormant"><i class="ppf-dot"></i>Not acting' in tw
    assert 'Not measured' in html and 'Qualitative' not in html
    card = hw.split('class="ppf-th">Interest-rate sensitivity')[1].split('<div class="ppf wind-row ppf-')[0]
    assert '<ul class="ppf-ul"><li><b>Evidence:</b> Test series 5.38%' in card
    assert '<polyline' in card and '<b>Why it matters:</b> Cap rates' in card
    assert 'XLRE has trailed the market by 10.0% over 3 months' in html
    assert '▲ Tailwinds<span>· 0 of 3 acting</span>' in tw and '· 1 of 3 acting</span>' in hw
    assert 'class="wind-h wind-up"' in tw   # the report's one wind header
    assert 'Acting now: the evidence is strong and holding' in html       # the key
    # ...behind the section's one ?, with the method, not a band above the lists
    assert 'ppf-keyrow' not in html and html.count('class="qhelp-btn"') == 1
    note = html.split('<div class="note-q">')[1]
    assert 'class="qhelp-pop"' in note and 'Acting now' in note and 'Each status reads' in note
    assert html.index('Market check:') < html.index('<div class="ppf-cols">')


def test_nothing_is_hidden_behind_expand_or_collapse(tmp_path):
    from models.sector_forces import evaluate_forces
    from tests.test_sector_forces import _sidecar
    side = _sidecar('DGS10', [3.0 + 0.02 * k for k in range(120)])
    html = _render_signals({'forces': evaluate_forces('Real Estate', side, {})}, tmp_path)
    assert '<details' not in html and '<summary' not in html
    hw = html.split('>▼ Headwinds<')[1]
    # moving forces first, then not acting, then not measured
    assert (hw.index('Interest-rate sensitivity') < hw.index('Remote work')
            and hw.index('ppf-active') < hw.index('ppf-qualitative'))
    assert hw.count('<b>Evidence:</b> No data series tracks this') == 2


def test_signals_fall_back_to_the_plain_lists(tmp_path):
    html = _render_signals({'headwinds': ['A — x'], 'tailwinds': ['B — y']}, tmp_path)
    assert '<li' in html and 'ppf' not in html


def test_drivers_carry_the_macro_read(tmp_path):
    """The Macro Outlook's read of the sector is one more row in the wind
    group its stance names, first: the headline as the heading, the
    influence's sentences as bullets, escaped; it does not count as an
    acting force. A stance outside the whitelist reads mixed, with the
    tailwinds. No narrative row, no row."""
    from models.sector_forces import evaluate_forces
    from tests.test_sector_forces import _entry
    entry = {'forces': evaluate_forces('Real Estate', None, _entry(0.14), [])}
    macro = {'narrative': {'sectors': [
        {'sector': 'Real Estate', 'stance': 'headwind', 'headline': 'Rates bite.',
         'influence': 'Cap rates rise. Refinancing costs 7.3% now.'},
        {'sector': 'Energy', 'stance': 'tailwind', 'influence': 'E'}]}}
    plain = _render_signals(entry, tmp_path)
    html = _render_signals(entry, tmp_path, macro=macro)
    hw = html.split('data-wk="drivers:headwind"')[1]
    assert html.split('data-wk="drivers:headwind"')[0].count('ppf-mac') == 0
    row = hw.split('<div class="wind-body">')[1]
    assert row.startswith('<div class="ppf wind-row ppf-hw ppf-mac">')
    assert '<i class="ppf-dot"></i>Macro view</span>' in row and 'Rates <span class="ppf-nw">bite<i' in row
    assert '<li>Cap rates rise.</li><li>Refinancing costs 7.3% now.</li>' in row
    count = re.compile(r'<span>· [^<]*</span>')
    assert count.findall(html) == count.findall(plain), 'the acting counts are the structural forces only'
    macro['narrative']['sectors'][0]['stance'] = '<script>'
    mixed = _render_signals(entry, tmp_path, macro=macro)
    tw = mixed.split('data-wk="drivers:tailwind"')[1].split('data-wk="drivers:headwind"')[0]
    assert 'Macro view: mixed' in tw and 'ppf-mac' not in mixed.split('data-wk="drivers:headwind"')[1]
    assert '<script>' not in mixed and 'ppf-mac' not in plain


def test_market_check_names_the_unit_without_the_3_month_reading(tmp_path):
    from models.sector_forces import evaluate_forces
    side = {'as_of': '2026-10-08', 'sector_data': {'Real Estate': {'etf': 'XLRE', 'rs_6m': 0.251}}}
    html = _render_signals({'forces': evaluate_forces('Real Estate', side, {})}, tmp_path)
    assert 'XLRE has beaten the market by 25.1% over 6 months.' in html

def test_force_cards_show_reach_and_who_feels_it(tmp_path):
    from models.sector_forces import evaluate_forces
    from tests.test_sector_forces import _sidecar, _re_rows
    side = _sidecar('DGS10', [3.0 + 0.02 * k for k in range(120)])
    res = evaluate_forces('Real Estate', side, {}, _re_rows())
    html = _render_signals({'forces': res}, tmp_path)
    assert 'Headwinds outweigh tailwinds' in html
    card = html.split('class="ppf-th">Interest-rate sensitivity')[1].split('class="ppf wind-row ppf-')[0]
    assert 'of sector' not in card                                         # reach only once
    assert card.count('<b>Reach:</b>') == 1
    assert '<li><b>Most exposed</b> (the highest net debt / EBITDA)' in card
    assert '<li><b>Least exposed:</b>' in card and '<li><b>Reach:</b>' in card
    assert 'data-tk="LEV0"' in card and '\u00d7' in card


def test_own_window_label_names_both_blocks(tmp_path):
    inds = [{'industry': 'A', 'n': 5, 'revenue_share': 0.6, 'pool_share': 0.6, 'margin': 0.2,
             'median_spread': 0.05, 'pool_cagr': 0.1, 'window': [2020, 2025, 3], 'own_window': False},
            {'industry': 'B', 'n': 4, 'revenue_share': 0.4, 'pool_share': 0.4, 'margin': 0.1,
             'median_spread': 0.01, 'pool_cagr': 0.2, 'window': [2018, 2023, 3], 'own_window': True}]
    html = _render(None, "renderPoolIndustries('Tech')", tmp_path, {'industries': inds})
    assert '(FY2016\u201318 to FY2021\u201323)' in html
    assert html.count('ppi-dim" title') == 1


def test_an_industry_force_names_its_industry_once(tmp_path):
    from models.sector_forces import evaluate_forces
    from tests.test_sector_forces import _entry
    from tests.test_sector_pool import YEARS, _flat
    rows = [dict(_flat(t, YEARS, 100 + i, 0.2, 0.08), industry='Software - Infrastructure', sector='Technology')
            for i, t in enumerate(('MSFT', 'ORCL', 'X'))]
    html = _render_signals({'forces': evaluate_forces('Technology', None, _entry(0.14), rows)}, tmp_path)
    card = html.split('class="ppf-th">Software dollar share keeps ')[1].split('<div class="ppf wind-row ppf-')[0]
    assert card.count('Software - Infrastructure') == 1
    assert '<b>Who gains:</b> 3 companies' in card


def _render_co_table(shown, tail, tmp_path):
    src = TEMPLATE.read_text(encoding='utf-8')
    names = ['_ppPct', '_ppSgnPct', '_ppiV', '_ppiTh', '_ppSkewTd', '_qHelp', '_noteQ',
             'renderPoolCompanyTable']
    js = '\n'.join([band_js(src), "var RC={'BUY':'#1a9850','PASS':'#de2d26'};",
                    'function _esc(s){return String(s);}function _attr(s){return String(s);}',
                    re.search(r'^var _PP_BS_INDUSTRIES=.*$', src, re.M).group(0),
                    re.search(r'^var _PPI_RANK=.*$', src, re.M).group(0)]
                   + [_fn(src, n) for n in names]
                   + ['process.stdout.write(renderPoolCompanyTable(%s,%s));'
                      % (json.dumps(shown), json.dumps(tail))])
    script = tmp_path / 'co.js'
    script.write_text(js, encoding='utf-8')
    return subprocess.run(['node', str(script)], capture_output=True, text=True,
                          check=True).stdout


def _co(t, rev, pool, **kw):
    return dict({'ticker': t, 'company_name': t + ' Inc', 'rating': 'BUY', 'sector': 'Basic Materials',
                 'industry': 'Gold', 'pp_revenue_share': rev, 'pp_profit_share': pool,
                 'operating_margin': 0.2, 'spread': 0.05, '_gate_pool_share': 0.03}, **kw)


def test_company_table_mirrors_the_industries_table(tmp_path):
    shown = [_co('A%02d' % k, 0.02, 0.02 + (0.001 * k), operating_margin=0.1 + 0.01 * k) for k in range(25)]
    tail = [_co('T%d' % k, 0.001, 0.0005) for k in range(10)]
    html = _render_co_table(shown, tail, tmp_path)
    assert html.count('<tr class="ppi-co"') == 25
    assert '<td>Others <span class="ppi-dim">(10 companies)</span>' in html
    assert html.index('A24') < html.index('A00')                  # by margin
    assert '>Pool share trend</th>' in html and '+3.0%/yr' in html
    assert html.index('>Pool share trend</th>') < html.index('>Value/pool</th>')   # last column
    assert 'data-tk="A00" onclick="openDet(this.dataset.tk)"' in html
    assert 'class="ppi-tbl ppi-sort"' in html


def test_company_table_highlights_and_blanks(tmp_path):
    shown = [_co('HI', 0.10, 0.125), _co('LO', 0.10, 0.075), _co('MID', 0.10, 0.1),
             _co('JPM', 0.10, 0.1, sector='Financial Services', industry='Banks - Diversified'),
             _co('NEW', 0.10, 0.1, _gate_pool_share=None)]
    html = _render_co_table(shown, [], tmp_path)
    row = lambda t: html.split('data-tk="%s"' % t)[1].split('</tr>')[0]   # noqa: E731
    assert 'ppi-hi' in row('HI') and 'ppi-lo' in row('LO') and 'ppi-' not in row('MID').replace('ppi-dim', '').replace('ppi-rt', '')
    assert row('JPM').count('<td data-v="">—</td>') == 2                # spread, and no mcap
    assert row('NEW').endswith('<td data-v="">—</td><td data-v="">—</td>')   # trend, value/pool
    assert '<td>Others' not in html and 'pooled as Others' not in html


def test_company_table_value_over_pool(tmp_path):
    """Share of the sector's market value over share of the pool, over the
    same rows the cards count (shown + tail, mcap > 0); the Others row
    carries the tail's combined figure."""
    shown = [_co('A', 0.5, 0.6, mcap=60.0), _co('B', 0.3, 0.2, mcap=30.0),
             _co('L', 0.1, 0.0, mcap=5.0)]                     # loss-maker: no pool
    tail = [_co('T', 0.1, 0.2, mcap=5.0), _co('U', 0.0, 0.0)]  # U has no mcap
    html = _render_co_table(shown, tail, tmp_path)
    row = lambda t: html.split('data-tk="%s"' % t)[1].split('</tr>')[0]   # noqa: E731
    assert row('A').endswith('<td data-v="1">1.00\u00d7</td>')      # 60% of value / 60% of pool
    assert row('B').endswith('1.50\u00d7</td>')
    assert row('L').endswith('<td data-v="">\u2014</td>')
    others = html.split('<tr class="ppi-pin" data-k="__others">')[1].split('</tr>')[0]
    assert others.endswith('<td>0.25\u00d7</td>')                     # 5% of value / 20% of pool


def test_drivers_use_the_reports_wind_group_and_each_heading_toggles_its_force(tmp_path):
    """Each Drivers kind is the report's one wind group (_windGroup): open
    unless this browser folded it, and folded it is only its header; every
    force's heading is a button for its own bullets, closed."""
    from models.sector_forces import evaluate_forces
    from tests.test_sector_forces import _sidecar
    side = _sidecar('DGS10', [3.0 + 0.02 * k for k in range(120)])
    forces = {'forces': evaluate_forces('Real Estate', side, {})}
    html = _render_signals(forces, tmp_path)
    assert html.count('onclick="_windToggle(this)"') == 2
    assert '<div class="wind-grp" data-wk="drivers:tailwind">' in html
    assert '<div class="wind-grp" data-wk="drivers:headwind">' in html
    assert 'wind-sum' not in html and 'is acting now.' not in html
    heads = html.count('class="ppf-hdr" role="button"')
    assert heads == html.count('<ul class="ppf-ul">') == 6
    assert html.count('aria-expanded="false" onclick="_ppfToggleOne(this)"') == 6
    folded = _render_signals(forces, tmp_path, stored={'drivers:tailwind': True, 'drivers:headwind': False})
    assert '<div class="wind-grp wind-shut" data-wk="drivers:tailwind">' in folded
    assert '<div class="wind-grp" data-wk="drivers:headwind">' in folded


def test_wind_group_and_force_toggles():
    css = TEMPLATE.read_text(encoding='utf-8')
    assert '.ppf:not(.ppf-open) .ppf-ul,.ppf:not(.ppf-open) .ppf-meta{display:none;}' in css
    assert '.wind-shut .wind-body{display:none;}' in css and 'wind-sum' not in css
    one = _fn(css, '_ppfToggleOne')
    assert "classList.toggle('ppf-open')" in one
    tog = _fn(css, '_windToggle')
    assert "localStorage.setItem('stock_wind_shut_v1'" in tog
    # the ticker page uses the same group
    assert "_windGroup({scope:'ticker',k:'tailwind',dir:'up',shut:true," in css
    assert "_windGroup({scope:'ticker',k:'headwind',dir:'down',shut:true," in css, 'the ticker page starts folded'
    assert "shut=st===undefined?!!o.shut:st===true;" in _fn(css, '_windGroup')


def _sort_rows(html, col, desc=True, numeric=True):
    """Apply _ppiSort's ordering rule to a rendered table (Node has no DOM):
    rows by the column's data-v, blanks last, pinned rows at the bottom."""
    body = html.split('<tbody>')[1].split('</tbody>')[0]
    rows = re.findall(r'<tr[^>]*>.*?</tr>', body, re.S)
    pin = [r for r in rows if 'ppi-pin' in r.split('>')[0]]
    rest = [r for r in rows if r not in pin]
    def key(r):
        v = re.findall(r'<td[^>]*?data-v="([^"]*)"', r)
        return v[col] if col < len(v) else ''
    have = [r for r in rest if key(r) != '']
    blank = [r for r in rest if key(r) == '']
    have.sort(key=lambda r: float(key(r)) if numeric else key(r), reverse=desc)
    return have + blank + pin


def test_company_table_headers_sort_and_pin_others(tmp_path):
    shown = [_co('A', 0.10, 0.20, rating='PASS', _composite_score=12.0, _gate_pool_share=None),
             _co('B', 0.20, 0.10, rating='BUY', _composite_score=61.0, _gate_pool_share=0.05),
             _co('C', 0.05, 0.05, rating='HOLD', _composite_score=30.0, _gate_pool_share=-0.02)]
    html = _render_co_table(shown, [_co('T', 0.01, 0.01)], tmp_path)
    assert html.count('onclick="_ppiSort(this)"') == 8
    assert '<th data-t="n" aria-sort="descending" onclick' in html            # Pool, as rendered
    assert '<th data-t="s" onclick' in html                                    # Company sorts as text
    assert '<tr class="ppi-pin" data-k="__others"><td>Others' in html
    rows = _sort_rows(html, 6)                                                 # trend, high to low
    order = [re.search(r'data-tk="(\w+)"', r).group(1) if 'data-tk' in r else 'Others' for r in rows]
    assert order == ['B', 'C', 'A', 'Others']                                  # blank last, Others pinned
    rows = _sort_rows(html, 1)                                                 # composite score
    assert [re.search(r'data-tk="(\w+)"', r).group(1) for r in rows[:3]] == ['B', 'C', 'A']


def test_sorter_keeps_blanks_last_and_pinned_rows_at_the_bottom():
    src = TEMPLATE.read_text(encoding='utf-8')
    fn = _fn(src, '_ppiSort')
    assert "classList.contains('ppi-pin')" in fn and 'body.concat(pin)' in fn
    assert "if(x===''||x==null)return (y===''||y==null)?0:1;" in fn


def _subtabs(body, has, tmp_path, stored=None):
    src = TEMPLATE.read_text(encoding='utf-8')
    store = ('var localStorage={getItem:function(){return %s;}};' % json.dumps(stored)
             if stored is not None else '')
    js = '\n'.join([store + 'var window={};function _esc(s){return String(s);}',
                    re.search(r'^var _PP_SUBTABS=.*$', src, re.M).group(0),
                    _fn(src, '_ppSubTabCur'), _fn(src, '_ppSubTabs'),
                    'var t=_ppSubTabs(%s,%s);process.stdout.write(t.bar+"|BODY|"+t.body);'
                    % (json.dumps(body), json.dumps(has))])
    script = tmp_path / 'tabs.js'
    script.write_text(js, encoding='utf-8')
    return subprocess.run(['node', str(script)], capture_output=True, text=True,
                          check=True).stdout


def test_sub_tabs_skip_empty_groups_and_fall_back(tmp_path):
    has = {'overview': True, 'forces': True, 'pool': True, 'history': False,
           'value': True, 'flow': False}
    html = _subtabs('<div data-pane="overview">x</div>', has, tmp_path)
    assert html.count('role="tab"') == 4
    assert 'data-k="history"' not in html and 'data-k="flow"' not in html
    assert '<div class="pp-tabbed" data-tab="overview">' in html             # default tab
    assert 'class="d-stmt-tab cur" aria-selected="true" data-k="overview"' in html
    bar, body = html.split('|BODY|')
    # the row reuses the ticker page's statement tabs, and sits apart from the body
    assert bar.startswith('<div class="d-stmt-tabs sa-chrome pp-subtabs" role="tablist"')
    assert body.startswith('<div class="pp-tabbed"') and 'role="tab"' not in body
    # a remembered tab is used when the sector has it, else the first one
    assert 'data-tab="value"' in _subtabs('', has, tmp_path, stored='value')
    assert 'data-tab="overview"' in _subtabs('', has, tmp_path, stored='flow')


def test_company_table_shows_tickers_only(tmp_path):
    html = _render_co_table([_co('BHP', 0.04, 0.1, company_name='BHP Group Limited')], [], tmp_path)
    assert '<td data-v="BHP">BHP</td>' in html
    assert 'title="BHP Group Limited"' in html and '>BHP Group Limited<' not in html


def test_both_charts_use_round_ticks_and_label_their_latest_value(tmp_path):
    """One chart, two axes on shared gridlines: the $ pool ticks step
    1/2/2.5/5 x 10^k, and the % margin axis takes the same number of round
    steps, from the complete years only (one early-filer outlier cannot
    stretch it). The latest values sit in the key."""
    hist = {'n_rows': 3, 'n_with_history': 3, 'points': [
        {'year': 2022 + i, 'pool': pool, 'margin': m, 'n': 3, 'coverage': 1.0, 'complete': c}
        for i, (pool, m, c) in enumerate([(47e9, 0.145, True), (99e9, 0.204, True),
                                          (127e9, 0.157, True), (2e9, 0.45, False)])]}
    html = _render(hist, "_pphSvgs(SECTOR_POOL.Tech.history,375)", tmp_path)
    (svg,) = re.findall(r'<svg class="pph-svg".*?</svg>', html, re.S)
    assert 'width="375"' in svg                              # drawn at the real width
    ticks = re.findall(r'class="pph-tx pph-ax-pool"[^>]*>([^<]+)<', svg)
    assert ticks == ['0', '$50B', '$100B', '$150B']
    pct = [float(t) for t in re.findall(r'class="pph-tx pph-ax-m"[^>]*>(-?[\d.]+)%<', svg)]
    assert len(pct) == len(ticks)                            # one % label per gridline
    steps = {round(b - a, 6) for a, b in zip(pct, pct[1:], strict=False)}
    assert len(steps) == 1 and pct[0] <= 14.5 and pct[-1] >= 20.4 and pct[-1] < 45
    assert '<b>$127B</b>' in html and '<b>15.7%</b>' in html
    d = re.search(r'<path class="pph-line" d="([^"]*)"', svg).group(1)
    assert d.count('M') == 1 and d.count('L') == 2

def test_pool_bars_mirror_their_table():
    """Both pool charts are drawn in their table's order (margin first,
    the pooled row last) and every re-sort lays the bars out again in the
    new row order: bars and rows share a key (data-k / data-tk)."""
    src = TEMPLATE.read_text(encoding='utf-8')
    assert "return (a.others?1:0)-(b.others?1:0)||b.margin-a.margin;" in src
    ind = _fn(src, 'renderPoolIndustries')
    assert "(a.folded?1:0)-(b.folded?1:0)||b.margin-a.margin" in ind
    assert 'data-k="\'+ii+\'" data-w=' in ind and '<tr class="ppi-ind\'+(d.folded?\' ppi-pin\':\'\')+\'" data-k="\'+ii+\'"' in ind
    assert "_ppBarsFollow(th.closest('table'));" in _fn(src, '_ppiSort')
    follow = _fn(src, '_ppBarsFollow')
    assert "row.getAttribute('data-k')||row.getAttribute('data-tk')" in follow
    table = _fn(src, 'renderPoolCompanyTable')
    assert "return (b.operating_margin||0)-(a.operating_margin||0);" in table
    assert "_ppiTh('Pool')+_ppiTh('Margin','n',1)" in table


def test_industry_pool_table_opens_on_margin():
    """The Industries table opens ranked by margin, with the folded Other
    last and each row still addressed by its index."""
    src = TEMPLATE.read_text(encoding='utf-8')
    ind = _fn(src, 'renderPoolIndustries')
    assert "_ppiTh('Pool')+_ppiTh('Margin','n',1)" in ind
    assert "var x=a[0].margin,y=b[0].margin;" in ind
    assert "var pa=a[0].folded?1:0,pb=b[0].folded?1:0" in ind
    assert "var d=p[0],ii=p[1];" in ind and "dashIndustryJump(" in ind


def test_wind_rows_drill_to_the_gate_matrix(tmp_path):
    """A Drivers force carries a link into the Gate Matrix filtered to who
    it is about (the industry a force names, else the sector), made as a
    drill so the matrix offers the way back."""
    from models.sector_forces import evaluate_forces
    from tests.test_sector_forces import _entry
    from tests.test_sector_pool import YEARS, _flat
    rows = [dict(_flat(t, YEARS, 100 + i, 0.2, 0.08), industry='Software - Infrastructure', sector='Technology')
            for i, t in enumerate(('MSFT', 'ORCL', 'X'))]
    data = [{'ticker': r['ticker'], 'sector': 'Technology', 'industry': r['industry']} for r in rows] \
        + [{'ticker': 'AAPL', 'sector': 'Technology', 'industry': 'Consumer Electronics'}]
    src = TEMPLATE.read_text(encoding='utf-8')
    # renderPoolSectorSignals is rendered for 'Real Estate' by the harness; use the card directly
    html = _render_signals({'forces': evaluate_forces('Technology', None, _entry(0.14), rows)}, tmp_path, data=data)
    assert 'windMatrixJump' not in html, 'no companies in Real Estate, no link'
    card_src = _fn(src, '_ppfCard')
    assert "_windMatrixLi(sec+' \\u00b7 Drivers',sec,f.exposure&&f.exposure.basis==='industry'?f.exposure.industry:'')" in card_src
    li = _fn(src, '_windMatrixLi')
    assert "windMatrixJump(this.dataset.from,this.dataset.sec,this.dataset.ind)" in li
    jump = _fn(src, 'windMatrixJump')
    assert '_drillPush(from);' in jump and "_msOnly('ms-sector',sec);" in jump and "_subSet(ind?[ind]:[]);" in jump and '_dashJump();' in jump


def test_stacked_wind_rows_indent_the_heading_under_the_status():
    """On phones a wind row stacks; its heading and bullets step in to the
    status word (after the 9px dot and 6px gap) in every section, which
    all share the .ppf row."""
    src = TEMPLATE.read_text(encoding='utf-8')
    assert ('@media(max-width:520px){.ppf-hdr{grid-template-columns:minmax(0,1fr);}'
            '.ppf-th{padding-left:15px;}.ppf-ul{margin-left:15px;}}') in src


def test_sector_today_is_tiles_and_the_primer_a_lead_and_points(tmp_path):
    entry = {'stats': {'total_op_income': 213.9e9, 'total_revenue': 1.7e12, 'weighted_margin': 0.23,
                       'company_count': 210},
             'overview': 'The pool totals $213.9B. BHP alone captures 9% of the pool.',
             'education': 'A commodity game. Cost curves decide. Moats are rare in IP.',
             'education_cycle': 'Early-cycle; China leads.'}
    src = TEMPLATE.read_text(encoding='utf-8')
    names = ['_ppPct', '_macSentences', '_ppMoney', 'renderPoolToday', 'renderPoolPrimer']
    js = '\n'.join(['function _esc(s){return String(s);}function _linkifyTickers(s){return "LINKED("+s+")";}',
                    re.search(r'^var _DS_TOG=.*$', src, re.M).group(0)]
                   + [_fn(src, n) for n in names]
                   + ['var SECTOR_POOL=' + json.dumps({'S': entry}) + ';',
                      "process.stdout.write(renderPoolToday('S')+'\\n@@\\n'+renderPoolPrimer('S'));"])
    script = tmp_path / 't.js'
    script.write_text(js, encoding='utf-8')
    today, primer = subprocess.run(['node', str(script)], capture_output=True, text=True,
                                   check=True).stdout.split('\n@@\n')
    assert '<div class="pp-tile"><span>Profit pool</span><b>$213.9B</b></div>' in today
    assert '<b>$1.7T</b>' in today and '<b>210</b>' in today
    assert '<span>Margin</span><b>23.0%</b><i>high: pricing power</i>' in today
    assert 'BHP' not in today, 'the leader is the Profit Pool table'
    assert '<p class="pp-lead">A commodity game.</p>' in primer
    assert '<li><b>Cycle:</b> Early-cycle; China leads.</li>' in primer
    assert primer.count('<li') == 3 and 'ds-clip' not in primer
    assert 'LINKED' not in primer, 'primer prose links no tickers'


def test_sector_primers_leave_the_forces_to_the_drivers_tab():
    """No primer restates a claim its sector's curated forces make (the
    Drivers tab), and each is a model plus a one-sentence cycle line."""
    from models.narrative import _SECTOR_EDUCATION
    from models.sector_forces import sector_forces
    banned = {'Basic Materials': ['dollar'], 'Financial Services': ['yield curve', 'curve is steep'],
              'Utilities': ['rate case', '10-year'], 'Real Estate': ['cap-rate', '10-year'],
              'Healthcare': ['expire', 'policy'], 'Consumer Defensive': ['pricing power'],
              'Consumer Cyclical': ['most cyclical'], 'Energy': ['every barrel']}
    for sec, edu in _SECTOR_EDUCATION.items():
        assert sector_forces(sec), sec
        text = (edu['model'] + ' ' + edu['cycle']).lower()
        for phrase in banned.get(sec, []):
            assert phrase not in text, (sec, phrase)
        assert edu['cycle'].count('. ') == 0, (sec, 'one-sentence cycle line')


def test_brand_is_citytosummit():
    src = TEMPLATE.read_text(encoding='utf-8')
    assert '<span class="sb-brand">CitytoSummit</span>' in src and '<h1>CitytoSummit</h1>' in src
    assert "+' — CitytoSummit';" in src and '<title>CitytoSummit</title>' in src
    assert 'Securities Analysis' not in src and '&beta;' not in src


def test_research_more_is_a_quiet_text_button():
    src = TEMPLATE.read_text(encoding='utf-8')
    rule = re.search(r'^\.wind-btn\{[^}]*\}', src, re.M).group(0)
    assert 'border:0' in rule and 'padding:2px 0' in rule


def test_row_heading_arrow_wraps_with_the_last_word(tmp_path):
    src = TEMPLATE.read_text(encoding='utf-8')
    js = _fn(src, '_ppfThChev') + (
        "\nprocess.stdout.write([_ppfThChev('Input cost inflation from agricultural commodities',true),"
        "_ppfThChev('Plain',false),_ppfThChev('Ends in <span class=\"tk\">IP</span>',true)].join('|'));")
    script = tmp_path / 'c.js'
    script.write_text(js, encoding='utf-8')
    a, b, c = subprocess.run(['node', str(script)], capture_output=True, text=True, check=True).stdout.split('|')
    assert a == ('Input cost inflation from agricultural <span class="ppf-nw">commodities'
                 '<i class="ppf-fchev" aria-hidden="true"></i></span>')
    assert b == 'Plain'
    assert c.startswith('Ends in <span class="tk">IP</span>⁠<i class="ppf-fchev"')
    assert '.ppf-nw{white-space:nowrap;}' in src


def _chain_rows():
    ys = list(range(2013, 2026))
    out = []
    for t, ind, rev, m in ([
            ('MK1', 'Makers', 300, 0.04), ('MK2', 'Makers', 250, 0.03),
            ('MK3', 'Makers', 200, 0.02), ('CH1', 'Chips', 60, 0.40),
            ('CH2', 'Chips', 50, 0.35), ('CH3', 'Chips', 40, 0.30)]):
        r = _row(t, rev, m, 0.03)
        r['industry'] = ind
        r['wacc'] = 0.09
        r['spread'] = m - 0.09
        r['_ic_by_year'] = {y: rev * 0.8 for y in ys}
        r['_nopat_by_year'] = {y: rev * m * 0.79 for y in ys}
        out.append(r)
    return out


CHAINS = {'toy': {'name': 'Toy chain', 'source': 'HBR', 'note': 'Toy note.',
                  'stages': [('Chips', ['Chips'], None), ('Assembly', ['Makers'], 'Mixed.')]}}


def test_value_chains_card_draws_both_views_and_the_stage_table(tmp_path):
    vc = value_chain_pools(_chain_rows(), CHAINS)
    html = _render(None, 'renderValueChains()', tmp_path, chains=vc)
    assert 'Value Chains' in html and 'Toy chain' in html
    assert '<b>Assembly</b> books the most revenue' in html
    assert '<b>Chips</b> earns the most profit' in html
    assert html.split('Economic Pool by Stage')[0].count('class="ppi-bar') == 2
    assert 'Pool share FY2018–20 → FY2023–25' in html
    assert 'Toy note.' in html and 'Framework: HBR' in html
    assert 'Economic Pool by Stage, Then and Now' in html
    econ = _render(None, '(_vcView="econ",renderValueChains())', tmp_path, chains=vc)
    assert 'Share of the chain’s invested capital' in econ


def test_value_chain_charts_follow_the_table(tmp_path):
    """The charts draw the table's rows: its order under a sort, its row
    numbers, and blocks as wide as the share the table prints."""
    vc = value_chain_pools(_chain_rows(), CHAINS)
    for view, share in (('rev', 'revenue_share'), ('econ', 'ic_share')):
        for asc in ('true', 'false'):
            html = _render(None, '(_vcView="%s",_vcSort={k:"margin",asc:%s},renderValueChains())'
                           % (view, asc), tmp_path, chains=vc)
            want = ['Assembly', 'Chips'] if asc == 'true' else ['Chips', 'Assembly']
            body = html.split('<tbody>')[1].split('</tbody>')[0]
            assert re.findall(r'<td data-v="(Assembly|Chips)">', body) == want
            assert '<span class="ppi-dim">1.</span> ' + want[0] in body
            charts = html.split('<title>')[1:]
            # the main chart, then the economic pool then and now below it
            assert [c.split(':')[0] for c in charts] == want * 2
            by = {s['stage']: s for s in vc['toy']['stages']}
            for c, name in zip(charts[:2], want, strict=True):
                assert ': %.1f%% of ' % (by[name][share] * 100) in c
                assert '%.1f%%</td>' % (by[name][share] * 100) in body
            assert '>1. ' + want[0] + '</text>' in html or '>1</text>' in html
    assert 'aria-sort="descending"' in html


def test_block_colour_reads_the_printed_figure(tmp_path):
    bl = json.dumps([{'label': 'A', 'w': 1, 'h': 0.04987}, {'label': 'B', 'w': 1, 'h': 0.0494}])
    html = _render(None, '_ppMaubChart(%s)' % bl, tmp_path)
    assert re.findall(r'class="ppi-bar (\S+)"', html) == ['ppi-pos', 'ppi-mid']


def test_no_chains_no_card(tmp_path):
    assert _render(None, 'renderValueChains()', tmp_path) == ''


def test_industries_table_shows_share_churn(tmp_path):
    rows = _step2_rows()
    for r in rows:
        r['edgar_history']['revenue_history'] = {
            y: v for y, v in r['edgar_history']['revenue_history'].items()}
    inds = industry_pools(rows, [2020, 2025, 3])
    html = _render(None, "renderPoolIndustries('Tech')", tmp_path, {'industries': inds})
    assert 'Share churn' in html and ' pts</td>' in html


def test_economic_pool_by_industry_then_and_now(tmp_path):
    rows = _chain_rows()
    for r in rows:
        r['_ic_by_year'] = {str(k): v for k, v in r['_ic_by_year'].items()}
    entry = {'economic': economic_pool(rows, universe_totals(rows)),
             'economic_history': json.loads(json.dumps(economic_history(rows))),
             'industries': industry_pools(rows)}
    html = _render(None, "renderPoolEcon('Tech')", tmp_path, entry)
    assert 'Economic Pool by Industry, Then and Now' in html
    for lab in ('FY2023–25', 'FY2018–20', 'FY2013–15'):
        assert lab in html
    assert 'average:' in html
