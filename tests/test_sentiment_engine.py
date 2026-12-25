"""Sentiment engine: labels, scoring, store, spend cap, enrichment. No network."""

import asyncio
import json
import os
import re
import sys
import types

import httpx2
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import anthropic

from data.sentiment_engine import client as client_mod
from data.sentiment_engine import headline_reader as hr
from data.sentiment_engine.cache import SentimentStore, headline_key
from data.sentiment_engine.client import AgentClient, RunStopped, usage_cost
from data.sentiment_engine.schemas import EVENT_KINDS, KINDS, NOISE_KINDS, valid_label
from models.sentiment_score import distinct_events, score_labels
from scripts import enrich_sentiment as es

HAIKU = 'claude-haiku-5-5'
DAY = '2026-12-24'


def _label(**kw):
    return {'about': 'company', 'kind': 'earnings', 'direction': 1,
            'materiality': 2, 'date': DAY, **kw}


def _headline(n, date=DAY, **kw):
    return {'title': f'Story {n}', 'link': f'https://x.test/{n}', 'date': date, **kw}


def _usage(tokens_in=1000, tokens_out=200, **kw):
    return types.SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out, **kw)


class FakeSDK:
    """Labels every headline +2 / materiality 2 unless given a script."""

    def __init__(self, script=None, usage=None):
        self.requests, self.script, self.usage = [], script, usage or _usage()
        self.messages = types.SimpleNamespace(create=self._create)

    async def _create(self, **kw):
        self.requests.append(kw)
        await asyncio.sleep(0)
        out = self.script(kw) if self.script else None
        if isinstance(out, Exception):
            raise out
        stop = 'end_turn'
        if isinstance(out, tuple):
            out, stop = out
        if out is None:
            ids = [h['id'] for h in json.loads(kw['messages'][0]['content'])['headlines']]
            out = json.dumps({'labels': [
                {'id': i, 'about': 'company', 'kind': 'earnings', 'direction': 2,
                 'materiality': 2} for i in ids]})
        return types.SimpleNamespace(
            stop_reason=stop, usage=self.usage,
            content=[types.SimpleNamespace(type='thinking', thinking=''),
                     types.SimpleNamespace(type='text', text=out)])


def _api_error(cls, status, msg='boom'):
    resp = httpx2.Response(status, request=httpx2.Request('POST', 'https://api.test'))
    return cls(msg, response=resp, body=None)


@pytest.fixture
def store():
    s = SentimentStore(':memory:')
    yield s
    s.close()


def _read(rows, store, client, **kw):
    return asyncio.run(hr.read_headlines(rows, store, client, DAY, model=HAIKU, **kw))


class TestScore:
    def test_no_scoreable_event_is_empty_not_zero(self):
        assert score_labels([], DAY) == {'score': None, 'events': 0, 'lead': None}
        assert score_labels([_label(kind='law_firm_ad', direction=-2)], DAY)['score'] is None

    @pytest.mark.parametrize('kind', NOISE_KINDS)
    def test_noise_never_moves_the_score(self, kind):
        base = [_label()]
        noisy = base + [_label(kind=kind, direction=-2, materiality=3)]
        assert score_labels(noisy, DAY)['score'] == score_labels(base, DAY)['score']

    def test_industry_and_unrelated_are_ignored(self):
        assert score_labels([_label(about='industry'), _label(about='unrelated')],
                            DAY)['events'] == 0

    def test_hand_worked_value(self):
        # one event, w = 2, direction 1: 2 * 0.5 / (2 + 2)
        assert score_labels([_label()], DAY)['score'] == 0.25

    def test_sign_bounds_and_symmetry(self):
        good = [_label(kind=k, direction=2, materiality=3) for k in EVENT_KINDS]
        up = score_labels(good, DAY)['score']
        down = score_labels([{**x, 'direction': -2} for x in good], DAY)['score']
        assert 0.9 < up < 1 and down == -up

    def test_older_news_counts_less_and_expires(self):
        fresh = score_labels([_label()], DAY)['score']
        week = score_labels([_label(date='2026-12-17')], DAY)['score']
        assert 0 < week < fresh
        assert score_labels([_label(date='2026-11-20')], DAY)['score'] is None

    def test_later_headline_is_not_used(self):
        assert score_labels([_label(date='2026-12-25')], DAY)['score'] is None

    def test_repeat_coverage_is_one_event(self):
        many = [_label(materiality=1)] * 5 + [_label(materiality=2)]
        ev = distinct_events(many)
        assert len(ev) == 1 and ev[0]['stories'] == 6 and ev[0]['materiality'] == 2
        assert score_labels(many, DAY)['score'] == score_labels([_label()], DAY)['score']

    def test_lead_is_the_story_behind_the_sign(self):
        good = _label(kind='guidance', direction=2, materiality=3)
        bad = _label(kind='legal', direction=-1, materiality=1)
        assert score_labels([good, bad], DAY)['lead']['kind'] == 'guidance'
        assert score_labels([_label(direction=0)], DAY)['lead'] is None

    def test_opposite_signs_and_distant_dates_stay_apart(self):
        assert len(distinct_events([_label(), _label(direction=-1)])) == 2
        assert len(distinct_events([_label(date='2026-12-10'), _label()])) == 2


class TestSchemas:
    def test_vocabularies_do_not_overlap(self):
        assert not set(EVENT_KINDS) & set(NOISE_KINDS)

    def test_prompt_names_every_kind(self):
        for k in KINDS:
            assert re.search(rf'\b{k}\b', hr.SYSTEM_PROMPT), k

    @pytest.mark.parametrize('bad', [
        {'direction': 3}, {'direction': True}, {'materiality': 9}, {'kind': 'x'},
        {'about': None}, {'id': '1'}])
    def test_rejects_out_of_vocabulary(self, bad):
        good = {'id': 1, 'about': 'company', 'kind': 'legal', 'direction': -1, 'materiality': 1}
        assert valid_label(good) and not valid_label({**good, **bad})


class TestStore:
    def test_as_of_hides_what_was_not_known_yet(self, store):
        row = {'key': 'a', **_label(date='2026-12-20')}
        store.add_labels('T', 'v', '2026-12-22', [row])
        assert store.labels_as_of('T', 'v', '2026-12-21', 30) == []
        assert len(store.labels_as_of('T', 'v', '2026-12-22', 30)) == 1

    def test_week_ago_picks_the_nearest_night(self, store):
        for d, s in (('2026-12-15', .1), ('2026-12-18', .2), ('2026-12-23', .9)):
            store.save_scores(d, 'v', {'T': s})
        assert store.week_ago_scores(DAY, 'v') == ('2026-12-18', {'T': .2})
        assert store.week_ago_scores('2027-02-01', 'v') == (None, {})

    def test_spend_adds_up(self, store):
        store.add_spend(DAY, .5)
        store.add_spend(DAY, .25)
        assert store.spent(DAY) == .75 and store.spent('2026-12-23') == 0

    def test_key_falls_back_to_the_title(self):
        assert headline_key({'title': 'a', 'date': 'd'}) != headline_key({'title': 'b', 'date': 'd'})


class TestCost:
    def test_haiku(self):
        assert usage_cost(HAIKU, _usage(1_000, 1_000)) == pytest.approx(0.0006)

    def test_haiku_long_prompt_rate(self):
        assert usage_cost(HAIKU, _usage(200_000, 0)) == pytest.approx(0.1)

    def test_cache_and_search(self):
        u = _usage(0, 0, cache_read_input_tokens=10_000, cache_creation_input_tokens=0,
                   server_tool_use=types.SimpleNamespace(web_search_requests=2))
        assert usage_cost(HAIKU, u) == pytest.approx(0.0001 + 0.02)


class TestReader:
    def test_labels_are_stored_and_not_bought_twice(self, store):
        rows = [{'ticker': 'T', 'news_headlines': [_headline(1), _headline(2)]}]
        sdk = FakeSDK()
        assert _read(rows, store, AgentClient(1, sdk_client=sdk))['headlines_labelled'] == 2
        assert _read(rows, store, AgentClient(1, sdk_client=sdk))['stocks_with_new'] == 0
        assert len(sdk.requests) == 1

    def test_sector_and_undated_headlines_are_left_out(self):
        row = {'ticker': 'T', 'news_headlines': [
            _headline(1, scope='sector'), _headline(2, date=''), _headline(3), _headline(3)]}
        assert [h['title'] for _, h in hr.pending_headlines(row, set())] == ['Story 3']

    def test_bad_ids_and_repeats_are_dropped(self):
        pending = [('k', _headline(1))]
        lab = {'id': 1, 'about': 'company', 'kind': 'legal', 'direction': -1, 'materiality': 1}
        reply = {'labels': [{**lab, 'id': 0}, {**lab, 'id': 2}, lab, {**lab, 'direction': 2}]}
        out = hr.labels_from_reply(reply, pending)
        assert [x['direction'] for x in out] == [-1]
        assert hr.labels_from_reply(None, pending) == []

    def test_spend_cap_stops_the_run(self, store):
        rows = [{'ticker': f'T{i}', 'news_headlines': [_headline(i)]} for i in range(20)]
        sdk = FakeSDK(usage=_usage(0, 200_000))   # $0.10 a call
        c = AgentClient(0.25, sdk_client=sdk)
        stats = _read(rows, store, c, concurrency=1)
        assert len(sdk.requests) == 3 and 'spend cap' in c.stop_reason
        assert stats['stocks_not_read'] == 17

    def test_earlier_spend_the_same_night_counts(self):
        c = AgentClient(1, sdk_client=FakeSDK(), spent_before=1.0)
        with pytest.raises(RunStopped):
            asyncio.run(c.structured(model=HAIKU, system='s', user='u', schema={}, max_tokens=9))

    def test_time_limit_stops_the_run(self, store):
        rows = [{'ticker': 'T', 'news_headlines': [_headline(1)]}]
        c = AgentClient(1, sdk_client=FakeSDK())
        assert _read(rows, store, c, concurrency=1, time_limit_s=1e-9)['stocks_read'] == 0
        assert c.stop_reason == 'time limit reached'

    @pytest.mark.parametrize('out', [
        ('{}', 'refusal'), ('{"labels": [', 'max_tokens'), 'not json',
        ('{}', 'schema_enforcement_failed')])
    def test_unusable_reply_leaves_headlines_for_next_time(self, store, out):
        rows = [{'ticker': 'T', 'news_headlines': [_headline(1)]}]
        assert _read(rows, store, AgentClient(1, sdk_client=FakeSDK(lambda kw: out)))[
            'stocks_read'] == 0
        assert store.known_keys('T', hr.PROMPT_VERSION) == set()

    def test_refused_key_stops_at_once(self, store):
        rows = [{'ticker': f'T{i}', 'news_headlines': [_headline(i)]} for i in range(9)]
        sdk = FakeSDK(lambda kw: _api_error(anthropic.AuthenticationError, 401))
        c = AgentClient(1, sdk_client=sdk)
        _read(rows, store, c, concurrency=1)
        assert len(sdk.requests) == 1 and 'key refused' in c.stop_reason

    def test_gives_up_after_a_run_of_failures(self, store):
        rows = [{'ticker': f'T{i}', 'news_headlines': [_headline(i)]} for i in range(30)]
        sdk = FakeSDK(lambda kw: _api_error(anthropic.InternalServerError, 500))
        _read(rows, store, AgentClient(1, sdk_client=sdk), concurrency=1)
        assert len(sdk.requests) == client_mod.MAX_CONSECUTIVE_FAILURES


class TestEnrich:
    def _run(self, rows, store, day=DAY, sdk=None):
        c = AgentClient(1, sdk_client=sdk or FakeSDK())
        return asyncio.run(es.enrich(rows, store, c, day))[0]

    def test_fields_and_rows_kept(self, store):
        rows = [{'ticker': 'A', '_composite_score': 50, 'news_headlines': [_headline(1)]},
                {'ticker': 'B', '_composite_score': 40}]
        stats = self._run(rows, store)
        a, b = rows
        assert a['sent_score'] == 0.5 and a['sent_events'] == 1 and a['sent_change_7d'] is None
        assert a['_provenance']['enrichments']['sentiment']['headlines_read'] == 1
        assert not any(k in b for k in es.NEW_FIELDS)
        assert [r['_composite_score'] for r in rows] == [50, 40]
        assert stats['stocks_scored'] == 1 and stats['headlines_night'] == 1
        assert self._run(rows, store)['headlines_night'] == 1  # a rerun reads nothing new

    def test_change_is_against_last_week(self, store):
        store.save_scores('2026-12-17', hr.PROMPT_VERSION, {'A': -0.25})
        rows = [{'ticker': 'A', 'news_headlines': [_headline(1)]}]
        self._run(rows, store)
        assert rows[0]['sent_change_7d'] == 0.75

    def test_rerun_clears_stale_fields(self, store):
        rows = [{'ticker': 'A', 'sent_score': 9, 'sent_events': 9}]
        self._run(rows, store)
        assert 'sent_score' not in rows[0]

    def test_report_lists(self):
        def row(t, score, events=2, chg=None):
            return {'ticker': t, 'sent_score': score, 'sent_events': events, 'sent_change_7d': chg}
        rows = [row('UP', .5), row('DOWN', -.4, chg=-.6), row('THIN', .9, events=1),
                row('FLAT', 0.0), row('NONE', None, events=0)]
        pf = [{'id': 'p', 'tickers': ['THIN', 'NONE', 'DOWN'], 'exclude': [], 'rule': None}]
        rep = es.build_report(rows, {'UP': {'title': 'x', 'link': 'l', 'date': DAY, 'kind': 'legal',
                                            'key': 'k'}}, pf)
        names = {k: [e['ticker'] for e in rep[k]] for k in ('positive', 'negative', 'changes', 'portfolio')}
        # one story is too thin for the extremes, but a held stock always shows
        assert names == {'positive': ['UP'], 'negative': ['DOWN'], 'changes': ['DOWN'],
                         'portfolio': ['THIN', 'DOWN']}
        assert rep['portfolio_read'] == 2
        assert rep['positive'][0]['story'] == {'title': 'x', 'link': 'l', 'date': DAY, 'kind': 'legal'}

    def test_main_writes_the_report_and_keeps_the_rows(self, tmp_path, monkeypatch):
        snap = tmp_path / f'results_{DAY}.json'
        snap.write_text(json.dumps({'date': DAY, 'results': [
            {'ticker': 'A', '_composite_score': 50, 'news_headlines': [_headline(1), _headline(2)]},
            {'ticker': 'B', '_composite_score': 10}]}), encoding='utf-8')
        for k in ('SUPABASE_URL', 'SUPABASE_SERVICE_ROLE_KEY'):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setattr(es, 'AgentClient', lambda cap, **kw: AgentClient(cap, sdk_client=FakeSDK(), **kw))
        monkeypatch.setattr(es, '_portfolios', lambda: [])
        assert es.main([str(snap), '--force', '--deep', '0', '--store', str(tmp_path / 's' / 'x.sqlite')]) == 0
        data = json.loads(snap.read_text(encoding='utf-8'))
        assert [r['ticker'] for r in data['results']] == ['A', 'B']
        assert data['results'][0]['sent_score'] == 0.5
        rep = json.loads((tmp_path / f'sentiment_{DAY}.json').read_text(encoding='utf-8'))
        assert rep['stats']['stocks_read'] == 1 and rep['stocks'] == 2

    def test_main_is_off_by_default(self, monkeypatch, capsys):
        monkeypatch.setattr(es, 'SENTIMENT_ENABLED', False)
        assert es.main(['/nonexistent.json']) == 0
        assert 'skipping' in capsys.readouterr().out


def test_scoring_reads_no_sentiment_field():
    """The signal is measured, not scored: adding it to the composite needs
    its own decision."""
    root = os.path.join(os.path.dirname(__file__), '..', 'scripts', 'scoring.py')
    with open(root, encoding='utf-8') as fh:
        assert 'sent_' not in re.sub(r'\w+sent_', '', fh.read())


@pytest.mark.parametrize('bad', ['2026-12-2', '2026-13-01', 'Dec 24, 2026', None])
def test_headline_with_a_bad_date_is_never_read(bad):
    row = {'ticker': 'T', 'news_headlines': [{'title': 'x', 'link': 'l', 'date': bad}]}
    assert hr.pending_headlines(row, set()) == []


def test_a_broken_store_stops_the_paid_calls(store, monkeypatch):
    rows = [{'ticker': f'T{i}', 'news_headlines': [{'title': 'x', 'link': 'l', 'date': DAY}]}
            for i in range(5)]
    calls = []

    class Client:
        stop_reason = None

        async def structured(self, **kw):
            if self.stop_reason:
                raise hr.RunStopped(self.stop_reason)
            calls.append(1)
            return {'labels': []}

        def stop(self, reason):
            self.stop_reason = reason
    monkeypatch.setattr(store, 'add_labels', lambda *a: 1 / 0)
    stats = _read(rows, store, Client(), concurrency=1)
    assert len(calls) == 1 and stats['stocks_not_read'] == 5
