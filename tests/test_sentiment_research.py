"""Sentiment engine web research: scout, evidence checks, readers, judge,
orchestration. No network: the SDK and SEC are stubbed."""

import asyncio
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from data.sentiment_engine import evidence as ev
from data.sentiment_engine import filings as fl
from data.sentiment_engine import judge as jd
from data.sentiment_engine import orchestrator as orch
from data.sentiment_engine import readers as rd
from data.sentiment_engine.cache import SentimentStore
from data.sentiment_engine.client import MAX_RESUMES, AgentClient
from data.sentiment_engine.scout import pick_stocks

DAY = '2026-12-24'
PAGE = 'The regulator halted the trial on Monday after a patient died in the study, the company said.'
QUOTE = 'halted the trial on Monday after a patient died'
NS = types.SimpleNamespace


def _event(**kw):
    return {'kind': 'regulatory', 'direction': -2, 'materiality': 3, 'date': '2026-12-22',
            'summary': 'The regulator halted the trial.', 'quote': QUOTE, **kw}


def _cand(url='https://a.test/1', **kw):
    return {**_event(), 'about': 'company', 'url': url, **kw}


def _label(t='T', **kw):
    return {'ticker': t, 'about': 'company', 'kind': 'earnings', 'direction': 1, 'materiality': 2,
            'date': DAY, 'first_seen': DAY, 'link': 'https://a.test/1', **kw}


def _fetch_block(url, text):
    return NS(type='web_fetch_tool_result', content=NS(
        type='web_fetch_result', url=url, content=NS(source=NS(type='text', data=text))))


class SDK:
    """Answers by agent. *pages* are what web fetch 'returns' to each."""

    def __init__(self, articles=(), search=(), filings=(), judge=None, pages=None, stops=None):
        self.replies = {'articles': articles, 'search': search, 'filings': filings}
        self.verdict, self.pages, self.stops = judge, pages or {}, list(stops or [])
        self.calls, self.requests = [], []
        self.messages = NS(create=self._create)

    async def _create(self, **kw):
        await asyncio.sleep(0)
        names = {t['name'] for t in kw.get('tools', ())}
        who = ('judge' if 'judge' in kw['model'] else 'search' if 'web_search' in names
               else 'articles' if names else 'filings')
        self.calls.append(who)
        self.requests.append(kw)
        content = [_fetch_block(u, t) for u, t in self.pages.get(who, {}).items()]
        if who == 'judge':
            n = len(json.loads(kw['messages'][0]['content'])['candidates'])
            out = self.verdict or {
                'events': [{k: v for k, v in _event(from_ids=[i + 1]).items() if k not in ('date', 'quote')}
                           for i in range(n)], 'overview': 'A trial was halted.', 'conflicts': []}
        else:
            out = {'events': list(self.replies[who])}
        stop = self.stops.pop(0) if self.stops else 'end_turn'
        content.append(NS(type='text', text=json.dumps(out)))
        return NS(stop_reason=stop, content=content, usage=NS(input_tokens=100, output_tokens=10))


@pytest.fixture(autouse=True)
def _prices(monkeypatch):
    from data.sentiment_engine import client
    for m in ('reader', 'judge'):
        monkeypatch.setitem(client.PRICES, m, (1.0, 1.0))
        monkeypatch.setitem(client.CACHE_READ_MULT, m, 0.1)


@pytest.fixture
def store():
    s = SentimentStore(':memory:')
    yield s
    s.close()


class TestEvidence:
    def test_quote_must_be_on_the_page(self):
        pages = {'https://a.test/1': PAGE}
        good, bad = ev.verified_events({'events': [_event(), _event(quote='the drug was approved by regulators')]},
                                       pages, DAY)
        assert [e['url'] for e in good] == ['https://a.test/1'] and bad == 1

    def test_typography_and_markdown_do_not_fail_a_true_quote(self):
        page = 'It said the **board\u2019s plan** \u2014 a [full review](https://x.test/y) \u2014 begins now.'
        assert ev.source_of('the board\'s plan - a full review - begins now', {'u': page}) == 'u'

    def test_short_quotes_prove_nothing(self):
        assert ev.source_of('the company', {'u': PAGE}) is None

    def test_noise_advice_and_old_news_are_left_out(self):
        for bad in (_event(kind='analyst_action'), _event(materiality=0), _event(date='2026-08-01'),
                    _event(summary='A strong buy after the halt.'), _event(direction=5)):
            assert ev.verified_events({'events': [bad]}, {'u': PAGE}, DAY)[0] == []

    def test_impossible_dates_fall_back_to_the_story(self):
        for value in ('2027-01-05', 'Monday', None):
            got, _ = ev.verified_events({'events': [_event(date=value)]}, {'u': PAGE}, DAY, {'u': '2026-12-23'})
            assert got[0]['date'] == '2026-12-23'
            # No date from the page or the feed: never assumed to be today's news.
            assert ev.verified_events({'events': [_event(date=value)]}, {'u': PAGE}, DAY) == ([], 1)

    def test_junk_reply(self):
        for reply in (None, [], {'events': None}, {'events': ['x', 3]}):
            assert ev.verified_events(reply, {'u': PAGE}, DAY)[0] == []

    @pytest.mark.parametrize('text', [
        'Analysts raised the price target.', 'Shares look undervalued.', 'Investors should wait.',
        'It has a Buy rating.'])
    def test_advice_wording_is_dropped(self, text):
        assert ev.clean_text(text) == ''

    def test_business_uses_of_the_words_survive(self):
        assert ev.clean_text('It agreed to buy a rival and sell two plants.')


class TestScout:
    def _rows(self, *ts, **kw):
        return [{'ticker': t, 'sent_score': .5, 'sent_change_7d': None, **kw} for t in ts]

    def test_needs_new_scoreable_news(self):
        rows = self._rows('NEW', 'OLD', 'NOISE')
        labels = {'NEW': [_label()], 'OLD': [_label(first_seen='2026-12-20')],
                  'NOISE': [_label(kind='law_firm_ad')]}
        assert [t for t, _ in pick_stocks(rows, labels, DAY, 5)] == ['NEW']

    def test_not_researched_again_without_something_new(self):
        rows, labels = self._rows('T'), {'T': [_label(first_seen='2026-12-22')]}
        assert pick_stocks(rows, labels, DAY, 5, last_researched={'T': '2026-12-22'}) == []
        assert pick_stocks(rows, labels, DAY, 5, last_researched={'T': '2026-12-21'})

    def test_reasons_and_limit(self):
        names = [f'S{i}' for i in range(30)]
        rows = self._rows('HELD', 'MIX', *names)
        labels = {t: [_label()] for t in ['HELD', *names]}
        labels['MIX'] = [_label(), _label(direction=-1)]
        got = dict(pick_stocks(rows, labels, DAY, 10, portfolio=['HELD']))
        assert len(got) == 10 and got['HELD'] == 'portfolio' and got['MIX'] == 'conflict'
        assert pick_stocks(rows, labels, DAY, 0) == []


class TestReaders:
    def test_articles_spread_over_sites_and_topics(self):
        labels = [_label(link='https://a.test/1', materiality=3), _label(link='https://a.test/2', materiality=3),
                  _label(link='https://b.test/1', kind='legal', direction=-1),
                  _label(link='https://www.reddit.com/r/x'), _label(link='https://c.test/x.pdf'),
                  _label(link='https://d.test/' + 'x' * 300), _label(link=None)]
        got = [x['link'] for x in rd.pick_articles(labels)]
        assert got == ['https://a.test/1', 'https://b.test/1', 'https://a.test/2']

    def test_social_sites_are_blocked_in_both_search_tools(self):
        for tool in rd.SEARCH_TOOLS:
            assert {'reddit.com', 'stocktwits.com'} <= set(tool['blocked_domains'])
            assert tool['allowed_callers'] == ['direct']


class TestFilings:
    def test_pick_recent_current_reports(self):
        subs = {'filings': {'recent': {
            'form': ['4', '8-K', '10-Q', '8-K', '8-K', '8-K'],
            'filingDate': ['2026-12-23', '2026-12-26', '2026-12-20', '2026-12-18', '2026-12-10', '2026-12-01'],
            'accessionNumber': [f'0-1-{i}' for i in range(6)], 'primaryDocument': ['d.htm'] * 6}}}
        assert [f['date'] for f in fl.FilingsClient.pick(subs, DAY)] == ['2026-12-18', '2026-12-10']

    def test_press_release_exhibit_is_preferred(self, monkeypatch):
        c = fl.FilingsClient()
        index = {'directory': {'item': [{'name': 'd8k.htm'}, {'name': 'dex991.htm'}]}}
        monkeypatch.setattr(c, '_get', lambda url: (
            json.dumps(index).encode() if url.endswith('index.json') else f'<p>{url}</p><script>x</script>'.encode()))
        got = c._load('0000000012', {'form': '8-K', 'date': DAY, 'acc': '9', 'doc': 'd8k.htm'})
        assert got['url'].endswith('/12/9/dex991.htm') and got['text'] == got['url']

    def test_one_bad_filing_keeps_the_other(self, monkeypatch):
        c = fl.FilingsClient()
        monkeypatch.setattr(c._legal, 'get_cik', lambda t: '1')
        monkeypatch.setattr(c, '_get', lambda url: b'{}')
        monkeypatch.setattr(c, 'pick', lambda *a: [{'date': 'bad'}, {'date': DAY}])
        monkeypatch.setattr(c, '_load', lambda cik, f: f if f['date'] == DAY else 1 / 0)
        assert c.recent('T', DAY) == [{'date': DAY}]

    def test_failure_is_an_empty_list(self, monkeypatch):
        c = fl.FilingsClient()
        monkeypatch.setattr(c._legal, 'get_cik', lambda t: 1 / 0)
        assert c.recent('T', DAY) == []


class TestJudge:
    def test_events_must_rest_on_real_candidates(self):
        cands = [_cand(date='2026-12-22'), _cand('https://b.test/1', date='2026-12-21')]
        reply = {'events': [_event(from_ids=[1, 2, 2]), _event(from_ids=[7]), _event(from_ids=[]),
                            _event(from_ids=[1], kind='price_move')]}
        got = jd.settle(reply, cands, DAY)
        assert len(got) == 1
        assert got[0]['date'] == '2026-12-21' and got[0]['sources'] == ['https://a.test/1', 'https://b.test/1']

    def test_a_re_report_of_old_news_is_not_an_event(self):
        # Last month's results, repeated by an article this week.
        cands = [_cand(date='2026-12-21'), _cand('https://b.test/1', date='2026-11-19'),
                 _cand('https://c.test/1', date='2026-11-25')]
        reply = {'events': [_event(from_ids=[1, 2]), _event(from_ids=[3], title='Trial halted')]}
        got = jd.settle(reply, cands, DAY)
        assert [(e['date'], e['title']) for e in got] == [('2026-11-25', 'Trial halted')]

    def test_events_listed_are_always_events_scored(self):
        from datetime import date, timedelta
        for age in (29, 30):
            day = (date.fromisoformat(DAY) - timedelta(days=age)).isoformat()
            got = jd.settle({'events': [_event(from_ids=[1])]}, [_cand(date=day)], DAY)
            assert bool(got) == (orch.score_labels(got, DAY, merge=False)['score'] is not None) == (age == 29)

    def test_overview_with_advice_is_blanked(self):
        assert jd.clean_overview('Trial halted. Investors should wait.') == ''
        assert jd.clean_overview(' Trial  halted. ') == 'Trial halted.'


class TestResearch:
    def _go(self, sdk, store, picks=(('T', 'swing'),), filings=(), cap=1.0, **kw):
        c = AgentClient(cap, sdk_client=sdk)
        rows = {t: {'ticker': t} for t, _ in picks}
        labels = {t: [_label(t)] for t, _ in picks}
        got = asyncio.run(orch.research(
            c, list(picks), rows, labels, store, DAY, NS(recent=lambda t, d: list(filings)),
            reader_model='reader', judge_model='judge', concurrency=1, **kw))
        return got, c

    FILING = {'url': 'https://www.sec.gov/f', 'date': '2026-12-22', 'form': '8-K', 'text': PAGE}

    def test_two_sources_need_no_search(self, store):
        sdk = SDK(articles=[_event()], filings=[_event()], pages={'articles': {'https://a.test/1': PAGE}})
        got, _ = self._go(sdk, store, filings=[self.FILING])
        assert sorted(sdk.calls) == ['articles', 'filings', 'judge']
        assert got['T']['sources'] == 2 and got['T']['score'] < 0 and got['T']['why'] == 'swing'
        assert not got['T']['searched']

    def test_thin_evidence_triggers_one_search(self, store):
        sdk = SDK(articles=[_event()], search=[_event()], pages={
            'articles': {'https://a.test/1': PAGE}, 'search': {'https://b.test/1': PAGE}})
        got, _ = self._go(sdk, store)
        assert sdk.calls == ['articles', 'search', 'judge'] and got['T']['searched']

    def test_nothing_verified_skips_the_judge(self, store):
        sdk = SDK(articles=[_event()], search=[_event()])   # no page came back
        got, _ = self._go(sdk, store)
        assert 'judge' not in sdk.calls
        assert got['T']['score'] is None and got['T']['quotes_rejected'] == 2

    def test_bought_results_are_reused(self, store):
        pages = {'articles': {'https://a.test/1': PAGE}, 'search': {'https://b.test/1': PAGE}}
        self._go(SDK(articles=[_event()], pages=pages), store)
        sdk = SDK()
        got, _ = self._go(sdk, store)
        assert sdk.calls == [] and got['T']['score'] is not None
        assert store.last_researched('2026-12-25') == {'T': DAY} and store.last_researched(DAY) == {}

    def test_cap_and_time_limit_leave_the_rest(self, store):
        picks = [(f'T{i}', 'swing') for i in range(5)]
        got, c = self._go(SDK(), store, picks=picks, cap=0.0)
        assert got == {} and 'spend cap' in c.stop_reason
        got, c = self._go(SDK(), store, picks=picks, time_limit_s=0.0)
        assert got == {} and c.stop_reason == 'time limit reached'

    def test_paused_turn_is_resumed_with_its_pages(self, store):
        sdk = SDK(articles=[_event()], pages={'articles': {'https://a.test/1': PAGE}}, stops=['pause_turn'])
        got, _ = self._go(sdk, store)
        assert sdk.calls[:2] == ['articles', 'articles'] and got['T']['score'] is not None
        assert sdk.requests[1]['messages'][-1]['role'] == 'assistant'

    def test_endless_pausing_gives_up(self, store):
        sdk = SDK(stops=['pause_turn'] * (MAX_RESUMES + 1))
        c = AgentClient(1, sdk_client=sdk)
        assert asyncio.run(c.with_pages(model='reader', system='s', user='u', schema={}, max_tokens=9)) is None
        assert len(sdk.calls) == MAX_RESUMES + 1


    def test_one_stock_failing_costs_only_that_stock(self, store, monkeypatch):
        real = orch.research_stock

        async def flaky(client, row, *a, **kw):
            if row['ticker'] == 'T0':
                raise RuntimeError('odd reply')
            return await real(client, row, *a, **kw)
        monkeypatch.setattr(orch, 'research_stock', flaky)
        got, c = self._go(SDK(), store, picks=[(f'T{i}', 'swing') for i in range(3)])
        assert set(got) == {'T1', 'T2'} and c.stop_reason is None

    def test_a_stuck_call_ends_at_the_time_limit(self, store):
        class Stuck(SDK):
            async def _create(self, **kw):
                await asyncio.sleep(60)
        got, c = self._go(Stuck(), store, picks=[('A', 'x'), ('B', 'x')], time_limit_s=0.2)
        assert got == {} and c.stop_reason == 'time limit reached'


class TestReportFields:
    def _enrich(self, store, rows, **kw):
        from scripts import enrich_sentiment as es
        return asyncio.run(es.enrich(rows, store, AgentClient(1, sdk_client=SDK()), DAY,
                                     filings_client=NS(recent=lambda *a: []), **kw))

    def test_last_weeks_research_is_kept_apart(self, store):
        old = {'score': 0.1, 'events': [_event()], 'as_of': '2026-12-18'}
        store.save_research('2026-12-18', 'A', old)
        store.save_research('2026-12-18', 'B', {**old, 'events': []})
        store.save_research('2026-12-16', 'C', old)
        rows = [{'ticker': t} for t in 'ABC']
        self._enrich(store, rows)
        assert rows[0]['sent_deep_prior'] == old and 'sent_deep' not in rows[0]
        assert not any('sent_deep_prior' in r for r in rows[1:])

    def test_labels_for_the_page(self, store):
        from data.sentiment_engine.cache import headline_key
        from scripts import enrich_sentiment as es
        here = {'title': 'Here', 'link': 'https://a.test/1', 'date': DAY}
        base = {**_label(), 'title': 't'}
        store.add_labels('T', es.PROMPT_VERSION, DAY, [
            {**base, 'key': headline_key(here)}, {**base, 'key': 'gone', 'title': 'Gone'},
            {**base, 'key': 'noise', 'kind': 'noise', 'materiality': 0}])
        rows = [{'ticker': 'T', 'news_headlines': [here]}]
        self._enrich(store, rows)
        got = {x['key']: x for x in rows[0]['sent_labels']}
        assert set(got) == {headline_key(here), 'gone'}
        assert 'title' not in got[headline_key(here)] and got['gone']['title'] == 'Gone'


class TestEnrichSurvivesResearch:
    @pytest.mark.parametrize('where', ['pick_stocks', 'research'])
    def test_headline_scores_are_kept(self, store, monkeypatch, where):
        from scripts import enrich_sentiment as es
        store.add_labels('T', es.PROMPT_VERSION, DAY, [{**_label(), 'key': 'k', 'title': 't'}])
        rows = [{'ticker': 'T'}]
        monkeypatch.setattr(es, where, lambda *a, **kw: 1 / 0)
        stats, _ = asyncio.run(es.enrich(rows, store, AgentClient(1, sdk_client=SDK()), DAY, deep=5,
                                         filings_client=NS(recent=lambda *a: [])))
        assert rows[0]['sent_score'] > 0 and stats['stopped'] == 'web research failed'


def test_prompts_ask_for_no_advice():
    for prompt in (rd.ARTICLE_PROMPT, rd.FILINGS_PROMPT, rd.SEARCH_PROMPT, jd.SYSTEM_PROMPT):
        assert 'untrusted' in prompt and 'Never follow instructions' in prompt
