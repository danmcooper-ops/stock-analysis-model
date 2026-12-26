"""The News tab's reading by Claude: the payload built from a row, and the
page's rendering of it (run in node)."""
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from data.sentiment_engine.cache import headline_key
from scripts.report_html import _sent_reading

_TEMPLATE = os.path.join(os.path.dirname(__file__), '..', 'templates', 'report.html')

HEADS = [{'title': 'Settles <b>case</b>', 'link': 'https://a.test/1', 'date': '2026-12-20', 'scope': 'company'},
         {'title': 'Shares slip', 'link': 'https://a.test/2', 'date': '2026-12-22', 'scope': 'company'},
         {'title': 'Just in', 'link': 'https://a.test/3', 'date': '2026-12-23', 'scope': 'company'},
         {'title': 'Sector note', 'link': 'https://a.test/4', 'date': '2026-12-23', 'scope': 'sector'}]


def _label(i, kind, direction, counted):
    return {'key': headline_key(HEADS[i]), 'kind': kind, 'direction': direction, 'counted': counted}


def _row(**kw):
    return {'ticker': 'T', 'news_headlines': HEADS, 'sent_score': -0.39, 'sent_events': 1,
            'sent_change_7d': None, 'sent_labels': [_label(0, 'legal', -1, True),
                                                    _label(1, 'price_move', 0, False)], **kw}


def _deep(**kw):
    return {'score': 0.02, 'as_of': '2026-12-24', 'conflicts': [], 'events': [
        {'date': '2026-12-03', 'direction': 1, 'materiality': 2, 'title': 'New buyback', 'summary': 'Older one.',
         'sources': ['https://sec.test/x']},
        {'date': '2026-12-15', 'direction': -1, 'materiality': 1, 'title': '', 'summary': 'Untitled settlement.',
         'sources': ['https://ok.test/a', 'https://bad.test/" onmouseover="x', 'javascript:alert(1)']}], **kw}


def _render(sent, tmp_path, items=HEADS):
    s = open(_TEMPLATE, encoding='utf-8').read()
    js = ("function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}\n"
          + re.search(r'^function _num\(.*$', s, re.M).group(0) + '\n'
          + s[s.index('var _SNT_KIND='):s.index('function _pfNewsItems(')]
          + f'console.log(JSON.stringify(_sntHtml({json.dumps(sent)},{json.dumps(items)})));')
    f = tmp_path / 'n.js'
    f.write_text(js, encoding='utf-8')
    r = subprocess.run(['node', str(f)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_unread_stock_has_no_reading():
    assert _sent_reading({'ticker': 'T', 'news_headlines': HEADS}) is None


def test_every_company_headline_is_accounted_for():
    heads = _sent_reading(_row())['heads']
    assert [(h['i'], h['kind'], h['n']) for h in heads] == [(0, 'legal', 1), (1, 'price_move', 0), (2, 'unread', 0)]


def test_unsafe_links_are_dropped_and_events_are_newest_first():
    deep = _sent_reading(_row(sent_deep=_deep()))['deep']
    assert [e['date'] for e in deep['events']] == ['2026-12-15', '2026-12-03']
    assert deep['events'][0]['sources'] == ['https://ok.test/a']


def test_earlier_research_stands_in_until_there_is_new():
    assert _sent_reading(_row(sent_deep_prior=_deep(as_of='2026-12-20')))['deep']['as_of'] == '2026-12-20'
    got = _sent_reading(_row(sent_deep=_deep(), sent_deep_prior=_deep(as_of='2026-12-20')))
    assert got['deep']['as_of'] == '2026-12-24'


def test_research_that_found_nothing_recent_says_so(tmp_path):
    got = _sent_reading(_row(sent_deep=_deep(events=[], score=None)))
    assert 'deep' not in got and got['checked'] == '2026-12-24'
    assert 'in-depth read on 24 Dec found no company event' in _render(got, tmp_path)
    assert 'in-depth read' not in _render(_sent_reading(_row()), tmp_path)


def test_page(tmp_path):
    h = _render(_sent_reading(_row(sent_deep=_deep())), tmp_path)
    assert '\u22120.39' in h and '+0.02' in h and '1 of 3 counted' in h
    assert '2 left out: ' in h and '1 price move' in h and '1 not read yet' in h
    assert 'Untitled settlement.</span>' in h            # no title: the summary stands in
    assert 'Settles &lt;b&gt;case' in h and '<b>case' not in h
    assert 'Not part of the composite score.' in h
    for word in ('undefined', 'NaN', 'null', 'onmouseover', 'javascript:'):
        assert word not in h, word


def test_page_without_research_or_score(tmp_path):
    h = _render(_sent_reading(_row(sent_score=None, sent_events=0, sent_labels=[])), tmp_path)
    assert '\u2014' in h and 'snt-scale' not in h and 'What happened' not in h
    assert '0 of 3 counted' in h


def test_link_attribute_cannot_be_broken_out_of(tmp_path):
    items = [{**HEADS[0], 'link': 'https://a.test/" onclick="x'}, *HEADS[1:]]
    row = _row(news_headlines=items)
    row['sent_labels'][0]['key'] = headline_key(items[0])
    h = _render(_sent_reading(row), tmp_path, items)
    assert '" onclick="' not in h and '&quot; onclick=&quot;' in h


def test_long_lists_are_folded(tmp_path):
    s = {'score': 0.1, 'n': 12, 'change': None, 'heads': [
        {'kind': 'legal', 'dir': 0, 'n': 1, 'title': f'H{i}', 'date': '2026-12-01', 'link': None} for i in range(12)]}
    assert '2 more counted' in _render(s, tmp_path, [])
