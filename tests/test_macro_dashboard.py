"""Tests for scripts/macro_dashboard.py — pure transforms and payload
assembly with a dict-backed stub client. No network."""

import os
import sys
from datetime import date, timedelta

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from scripts.macro_dashboard import (
    yoy, mom_diff, percentile_rank, zscore, downsample, recession_bands,
    build_macro_payload, make_narrative_client, _sector_facts,
    MACRO_SERIES, OVERVIEW_IDS, DAILY_HISTORY_YEARS, REGIONS,
    STALE_AFTER_DAYS, MIN_SERIES_FOR_DASHBOARD, BOARD, BOARD_HISTORY_YEARS,
    _build_gdp, GDP_PARTS, GDP_INDUSTRIES,
)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

class TestYoY:
    def test_exact_year_apart(self):
        obs = {date(2025, 7, 1): 100.0, date(2026, 7, 1): 103.0}
        out = yoy(obs)
        assert out[date(2026, 7, 1)] == pytest.approx(3.0)

    def test_day_of_month_drift_within_tolerance(self):
        # Jan-15 matches against the nearest obs ~a year back (Jan-1)
        obs = {date(2025, 1, 1): 200.0, date(2026, 1, 15): 210.0}
        out = yoy(obs)
        assert out[date(2026, 1, 15)] == pytest.approx(5.0)

    def test_bisect_matches_the_old_scan(self):
        # yoy() used to scan every date for each point; the bisect must
        # pick the same base, ties to the earlier date included.
        import random
        rnd = random.Random(7)
        obs, d = {}, date(2010, 1, 1)
        while d < date(2014, 1, 1):
            d += timedelta(days=rnd.choice([1, 1, 1, 3, 7, 30, 60]))
            obs[d] = rnd.uniform(50, 150)

        def scan(obs, tol=45):
            dates, out = sorted(obs), {}
            for x in dates:
                t = x - timedelta(days=365)
                best, gap0 = None, tol + 1
                for e in dates:
                    g = abs((e - t).days)
                    if g < gap0:
                        best, gap0 = e, g
                    elif e > t + timedelta(days=tol):
                        break
                if best is not None and obs[best]:
                    out[x] = (obs[x] / obs[best] - 1.0) * 100.0
            return out
        assert yoy(obs) == scan(obs)

    def test_gap_beyond_tolerance_is_dropped(self):
        obs = {date(2024, 1, 1): 100.0, date(2026, 1, 1): 120.0}
        out = yoy(obs)
        assert date(2026, 1, 1) not in out

    def test_empty(self):
        assert yoy({}) == {}


class TestMoMDiff:
    def test_consecutive_diffs(self):
        obs = {date(2026, 5, 1): 100.0, date(2026, 6, 1): 110.0,
               date(2026, 7, 1): 95.0}
        out = mom_diff(obs)
        assert out[date(2026, 6, 1)] == pytest.approx(10.0)
        assert out[date(2026, 7, 1)] == pytest.approx(-15.0)
        assert date(2026, 5, 1) not in out

    def test_single_point(self):
        assert mom_diff({date(2026, 5, 1): 1.0}) == {}


class TestPercentileRank:
    def test_latest_is_max(self):
        assert percentile_rank([1, 2, 3], 3) == 1.0

    def test_latest_is_min(self):
        assert percentile_rank([1, 2, 3], 1) == pytest.approx(1 / 3)

    def test_empty_or_none(self):
        assert percentile_rank([], 1) is None
        assert percentile_rank([1, 2], None) is None


class TestZscore:
    def test_centered(self):
        assert zscore([1.0, 2.0, 3.0], 2.0) == pytest.approx(0.0)

    def test_needs_min_history(self):
        assert zscore([1.0, 2.0], 2.0) is None

    def test_zero_variance(self):
        assert zscore([2.0, 2.0, 2.0], 2.0) == 0.0


class TestDownsample:
    def test_trailing_year_kept_dense_older_thinned(self):
        last = date(2026, 8, 21)
        obs = {last - timedelta(days=i): float(i) for i in range(0, 900)}
        out = downsample(obs)
        recent = [d for d in out if (last - d).days <= 365]
        older = [d for d in out if (last - d).days > 365]
        assert len(recent) == 366           # full daily density
        assert len(older) < 900 - 366       # thinned
        assert min(obs) in out              # first point kept
        assert last in out                  # last point kept

    def test_empty(self):
        assert downsample({}) == {}


class TestRecessionBands:
    def test_two_episodes(self):
        obs = {date(2020, 1, 1): 0, date(2020, 2, 1): 1, date(2020, 3, 1): 1,
               date(2020, 4, 1): 0, date(2021, 1, 1): 1, date(2021, 2, 1): 0}
        bands = recession_bands(obs)
        assert bands == [['2020-02-01', '2020-04-01'],
                         ['2021-01-01', '2021-02-01']]

    def test_open_episode_ends_at_last_obs(self):
        obs = {date(2026, 6, 1): 0, date(2026, 7, 1): 1, date(2026, 8, 1): 1}
        assert recession_bands(obs) == [['2026-07-01', '2026-08-01']]

    def test_empty(self):
        assert recession_bands({}) == []


# ---------------------------------------------------------------------------
# Payload assembly
# ---------------------------------------------------------------------------

class StubFRED:
    """Dict-backed stand-in for FREDClient."""

    available = True

    def __init__(self, table=None):
        self.table = table or {}

    def fetch_series(self, series_id, start=None, end=None, force=False):
        return dict(self.table.get(series_id, {}))

    def fetch_cmt_curve(self, as_of=None, with_dates=False):
        return {}

    def fetch_bucket_oas(self, as_of=None):
        return {}


def _monthly(start_year, n, base=100.0, step=1.0):
    out = {}
    y, m = start_year, 1
    for i in range(n):
        out[date(y, m, 1)] = base + i * step
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return out


def full_stub():
    as_of = date(2026, 8, 22)
    table = {}
    for meta in MACRO_SERIES:
        if meta['freq'] in ('d', 'w'):
            table[meta['id']] = {as_of - timedelta(days=i * 7): 4.0 + i * 0.01
                                 for i in range(120)}
        else:
            table[meta['id']] = _monthly(2016, 128)
    table['USREC'] = {date(2020, 1, 1): 0, date(2020, 2, 1): 1,
                      date(2020, 4, 1): 0}
    return StubFRED(table), as_of


def _stub_yahoo(fred):
    """Yahoo client serving each ``yf`` series from the FRED stub's table."""
    by_symbol = {m['yf']: m['id'] for m in MACRO_SERIES if m.get('yf')}
    # A symbol only the market board asks for has no card: nothing.
    return lambda symbol, start: (fred.fetch_series(by_symbol[symbol])
                                  if symbol in by_symbol else {})


class _StartRecordingFRED(StubFRED):
    def __init__(self, table=None):
        super().__init__(table)
        self.starts = {}

    def fetch_series(self, series_id, start=None, end=None, force=False):
        self.starts[series_id] = start
        return super().fetch_series(series_id, start=start, end=end)


def test_years_window_bounds_long_monthly_histories():
    # A PPI index runs back to 1926; its `years` window is what it is read
    # over, while other monthly series fetch their whole history.
    fred, as_of = full_stub()
    rec = _StartRecordingFRED(fred.table)
    build_macro_payload(rec, as_of=as_of)
    windowed = [m for m in MACRO_SERIES if m.get('years')]
    assert {m['id'] for m in windowed} >= {'WPU101', 'WPU081', 'APU000072610'}
    for m in windowed:
        assert rec.starts[m['id']] == as_of - timedelta(days=int(m['years'] * 365.25))
    assert rec.starts['PCOPPUSDM'] is None
    assert rec.starts['DCOILWTICO'] is not None


def test_years_window_holds_when_the_client_returns_more():
    # FREDClient serves a cached full history to a later-start request, so
    # the builder trims to the window itself: electricity's history starts
    # in 1978 and must not be ranked over all of it.
    fred, as_of = full_stub()
    fred.table['APU000072610'] = _monthly(1978, 48 * 12, base=5.0, step=0.02)
    sc = build_macro_payload(fred, as_of=as_of)['sidecar']
    first = sc['series']['APU000072610']['hist']['d'][0]
    assert first >= (as_of - timedelta(days=int(35 * 365.25))).isoformat()


class TestBuildMacroPayload:
    def test_schema_and_summary(self):
        fred, as_of = full_stub()
        p = build_macro_payload(fred, as_of=as_of, yahoo=_stub_yahoo(fred))
        assert p is not None
        sc = p['sidecar']
        assert sc['as_of'] == '2026-08-22'
        assert sc['keyed'] is True
        assert sc['recessions'] == [['2020-02-01', '2020-04-01']]
        assert {s['k'] for s in sc['sections']} == \
            {'rates', 'inflation', 'growth', 'credit', 'housing', 'commodities',
             'intl'}
        # every declared series made it in with the stub's full data
        assert set(sc['series']) == {m['id'] for m in MACRO_SERIES}
        entry = sc['series']['UNRATE']
        for key in ('l', 'latest', 'prior', 'chg_1m', 'chg_1y', 'pctile',
                    'pct_win', 'hist'):
            assert key in entry
        assert entry['latest']['v'] is not None
        # summary tiles cover the overview ids, with small sparklines
        tiles = p['summary']['tiles']
        assert [t['id'] for t in tiles] == OVERVIEW_IDS
        assert all(len(t['spark']) <= 60 for t in tiles)
        # spark_d names the observation under the pointer when the sparkline
        # is scrubbed, so it has to stay index-aligned with spark.
        for t in tiles:
            assert len(t['spark_d']) == len(t['spark'])
            hist = sc['series'][t['id']]['hist']
            assert t['spark_d'] == hist['d'][-len(t['spark']):]
            assert t['spark'] == hist['v'][-len(t['spark']):]

    def test_yahoo_series_skipped_without_a_yahoo_client(self):
        # Gold and silver are not on FRED. Without a Yahoo client their cards
        # are skipped, and FRED is never asked for an id it does not have.
        fred, as_of = full_stub()
        rec = _StartRecordingFRED(fred.table)
        sc = build_macro_payload(rec, as_of=as_of)['sidecar']
        yf_ids = {m['id'] for m in MACRO_SERIES if m.get('yf')}
        assert yf_ids == {'GOLD', 'SILVER', 'STOXX50', 'FTSE100', 'NIKKEI',
                          'MCHI', 'EEM'}
        assert not yf_ids & set(sc['series'])
        assert not yf_ids & set(rec.starts)

    def test_international_series_carry_their_region(self):
        fred, as_of = full_stub()
        p = build_macro_payload(fred, as_of=as_of, yahoo=_stub_yahoo(fred))
        sc = p['sidecar']
        intl = [m for m in MACRO_SERIES if m['sec'] == 'intl']
        keys = {r['k'] for r in REGIONS}
        assert intl and all(m.get('region') in keys for m in intl)
        assert all(sc['series'][m['id']]['region'] == m['region']
                   for m in intl)
        assert not any('region' in s for s in sc['series'].values()
                       if s['sec'] != 'intl')
        # the summary's grid: regions in card order, each series once
        grid = p['summary']['intl']
        assert [r['k'] for r in grid] == [r['k'] for r in REGIONS]
        assert sorted(i['id'] for r in grid for i in r['items']) == \
            sorted(m['id'] for m in intl)
        assert all('hist' not in i for r in grid for i in r['items'])
        # an equity row is a 1-year return already: no change-of-a-return
        yf = {m['id'] for m in intl if m.get('yf')}
        items = {i['id']: i for r in grid for i in r['items']}
        assert all(items[k]['chg_1y'] is None for k in yf)
        assert items['ECBDFR']['chg_1y'] is not None

    def test_stale_series_are_stamped(self):
        fred, as_of = full_stub()
        # The German bund stopped ~6 months ago; the ECB rate is current.
        fred.table['IRLTLT01DEM156N'] = {
            d: v for d, v in fred.table['IRLTLT01DEM156N'].items()
            if d <= as_of - timedelta(days=STALE_AFTER_DAYS['m'] + 40)}
        p = build_macro_payload(fred, as_of=as_of, yahoo=_stub_yahoo(fred))
        sc = p['sidecar']
        assert sc['series']['IRLTLT01DEM156N'].get('stale') is True
        assert 'stale' not in sc['series']['ECBDFR']
        # on schedule is not stale: the stub's monthly series end this month
        assert not any(s.get('stale') for k, s in sc['series'].items()
                       if k != 'IRLTLT01DEM156N')
        ea = [r for r in p['summary']['intl'] if r['k'] == 'ea'][0]
        assert [i for i in ea['items']
                if i['id'] == 'IRLTLT01DEM156N'][0]['stale'] is True

    def test_yahoo_alone_is_not_a_dashboard(self):
        # With FRED down, the seven Yahoo series must not pass for a
        # dashboard: the re-render falls back to the sidecar it already has.
        fred, as_of = full_stub()
        yahoo = _stub_yahoo(fred)
        assert len([m for m in MACRO_SERIES if m.get('yf')]) >= \
            MIN_SERIES_FOR_DASHBOARD
        assert build_macro_payload(StubFRED(), as_of=as_of,
                                   yahoo=yahoo) is None

    def test_yahoo_series_fetched_over_the_daily_window(self):
        fred, as_of = full_stub()
        asked = {}

        def yahoo(symbol, start):
            asked[symbol] = start
            return _stub_yahoo(fred)(symbol, start)

        sc = build_macro_payload(fred, as_of=as_of, yahoo=yahoo)['sidecar']
        cards = {'GC=F', 'SI=F', '^STOXX50E', '^FTSE', '^N225', 'MCHI', 'EEM'}
        assert cards <= set(asked)
        # The market board asks only for what the cards did not fetch, over
        # the same window, so every Macro chart can share one range.
        assert BOARD_HISTORY_YEARS == DAILY_HISTORY_YEARS
        board = {r['sym'] for p in BOARD for r in p['rows'] if r['src'] == 'yf'}
        assert set(asked) == cards | board
        assert asked['^GSPC'] == as_of - timedelta(
            days=int(BOARD_HISTORY_YEARS * 365.25))
        assert asked['GC=F'] == as_of - timedelta(
            days=int(DAILY_HISTORY_YEARS * 365.25))
        assert {'GOLD', 'SILVER'} <= set(sc['series'])
        comm = [x for x in sc['sections'] if x['k'] == 'commodities'][0]
        assert {'GOLD', 'SILVER', 'APU000072610'} <= set(comm['ids'])

    def test_failed_yahoo_fetch_costs_only_its_card(self):
        fred, as_of = full_stub()
        sc = build_macro_payload(fred, as_of=as_of,
                                 yahoo=lambda symbol, start: {})['sidecar']
        assert 'GOLD' not in sc['series']
        assert set(sc['series']) == {m['id'] for m in MACRO_SERIES
                                     if not m.get('yf')}

    def test_electricity_shown_in_cents(self):
        fred, as_of = full_stub()
        fred.table['APU000072610'] = {date(2026, m, 1): 0.17 + m / 1000
                                      for m in range(1, 8)}
        sc = build_macro_payload(fred, as_of=as_of)['sidecar']
        assert sc['series']['APU000072610']['latest']['v'] == pytest.approx(17.7)

    def test_offline_returns_none(self):
        assert build_macro_payload(StubFRED()) is None

    def test_partial_failures_are_skipped(self):
        fred, as_of = full_stub()
        del fred.table['UNRATE']
        p = build_macro_payload(fred, as_of=as_of)
        assert 'UNRATE' not in p['sidecar']['series']
        growth = [s for s in p['sidecar']['sections'] if s['k'] == 'growth'][0]
        assert 'UNRATE' not in growth['ids']

    def test_regime_passthrough(self):
        fred, as_of = full_stub()
        regime = {'regime': 'neutral', 'composite_score': 0.0,
                  'indicator_scores': {}, 'raw_indicators': {}}
        adj = {'erp_adjustment': 0.001}
        p = build_macro_payload(fred, regime_result=regime, macro_adj=adj,
                                as_of=as_of)
        assert p['sidecar']['regime']['regime'] == 'neutral'
        assert p['sidecar']['regime']['adjustments'] == adj
        assert p['summary']['regime']['regime'] == 'neutral'

    def test_no_regime_is_null(self):
        fred, as_of = full_stub()
        p = build_macro_payload(fred, as_of=as_of)
        assert p['sidecar']['regime'] is None


# ---------------------------------------------------------------------------
# Sector facts + Claude narrative attachment
# ---------------------------------------------------------------------------

class TestSectorFacts:
    def test_merges_etf_metrics_and_local_rs(self):
        sector_data = {'Technology': {'etf': 'XLK', 'return_3m': 0.08,
                                      'rel_strength_3m': 0.02,
                                      'return_6m': None}}
        local_rs = {'XLK': {'rs_1m': 0.01, 'rs_3m': 0.03, 'trend': 'improving'},
                    'XLF': {'rs_3m': -0.02, 'trend': 'weakening'}}
        out = _sector_facts(sector_data, local_rs)
        tech = out['Technology']
        assert tech == {'etf': 'XLK', 'return_3m': 0.08,
                        'rel_strength_3m': 0.02, 'rs_1m': 0.01,
                        'rs_3m': 0.03, 'trend': 'improving'}
        # XLF has no entry in MacroClient's 10-sector ETF map, so its RS is
        # the only route Financial Services facts can arrive by.
        assert out['Financial Services'] == {'etf': 'XLF', 'rs_3m': -0.02,
                                             'trend': 'weakening'}
        # sectors with nothing beyond the ETF name are dropped
        assert 'Utilities' not in out

    def test_nothing_usable_is_none(self):
        assert _sector_facts(None, None) is None
        assert _sector_facts({}, {}) is None


class StubNarrativeClient:
    def __init__(self, narrative=None, error=None):
        self.narrative = narrative
        self.error = error
        self.seen = []

    def generate(self, sidecar):
        self.seen.append(sidecar)
        if self.error:
            raise self.error
        return self.narrative


class TestNarrativeAttachment:
    def _narrative(self):
        return {'paragraphs': ['The economy is fine.'],
                'headwinds': [], 'tailwinds': [],
                'sectors': [{'sector': 'Technology',
                             'influence': 'Rates and credit offset.',
                             'headline': 'Flat is fine',
                             'stance': 'neutral'}]}

    def test_attached_to_sidecar_and_summary(self):
        fred, as_of = full_stub()
        client = StubNarrativeClient(self._narrative())
        local_rs = {'XLK': {'rs_3m': 0.03, 'trend': 'improving'}}
        p = build_macro_payload(fred, as_of=as_of, local_rs=local_rs,
                                narrative_client=client)
        assert p['sidecar']['narrative'] == self._narrative()
        assert p['summary']['narrative'] == self._narrative()
        # the client saw the sidecar with sector facts already attached
        assert client.seen[0]['sector_data']['Technology']['rs_3m'] == 0.03
        # sector_data is narrative input only: it stays out of the inline
        # summary, which ships inside index.html
        assert 'sector_data' not in p['summary']

    def test_generator_failure_degrades_to_no_narrative(self):
        fred, as_of = full_stub()
        p = build_macro_payload(fred, as_of=as_of,
                                narrative_client=StubNarrativeClient(
                                    error=RuntimeError('api down')))
        assert p is not None
        assert 'narrative' not in p['sidecar']
        assert p['summary']['narrative'] is None

    def test_no_client_no_narrative(self):
        fred, as_of = full_stub()
        p = build_macro_payload(fred, as_of=as_of)
        assert 'narrative' not in p['sidecar']
        assert p['summary']['narrative'] is None


class TestMakeNarrativeClient:
    def test_disabled_by_config_flag(self, monkeypatch):
        import scripts.config as config
        monkeypatch.setattr(config, 'CLAUDE_NARRATIVE_ENABLED', False)
        assert make_narrative_client() is None

    def test_enabled_builds_configured_client(self, monkeypatch):
        import scripts.config as config
        monkeypatch.setattr(config, 'CLAUDE_NARRATIVE_ENABLED', True)
        client = make_narrative_client()
        assert client is not None
        assert client.model == config.CLAUDE_NARRATIVE_MODEL
        assert client.max_tokens == config.CLAUDE_NARRATIVE_MAX_TOKENS


# ---------------------------------------------------------------------------
# Template smoke — the tab's hooks exist and degrade without a payload
# ---------------------------------------------------------------------------

class TestTemplateSmoke:
    def test_template_carries_macro_hooks(self):
        path = os.path.join(os.path.dirname(__file__), '..', 'templates',
                            'report.html')
        with open(path, encoding='utf-8') as fh:
            html = fh.read()
        for needle in ('view-macro', 'renderMacro', 'p.mo', '_MACRO_AVAILABLE',
                       "_loadSidecar('macro.json'"):
            assert needle in html, needle


# ---------------------------------------------------------------------------
# Re-render path — step 1f of the daily routine
# ---------------------------------------------------------------------------

class TestSummaryFromSidecar:
    def test_rebuilds_tiles_from_sidecar(self):
        fred, as_of = full_stub()
        p = build_macro_payload(fred, as_of=as_of)
        from scripts.macro_dashboard import summary_from_sidecar
        rebuilt = summary_from_sidecar(p['sidecar'])
        assert rebuilt == p['summary']

    def test_replay_carries_the_narrative(self):
        fred, as_of = full_stub()
        nar = {'paragraphs': ['Prose.'], 'headwinds': [], 'tailwinds': [],
               'sectors': []}
        p = build_macro_payload(fred, as_of=as_of,
                                narrative_client=StubNarrativeClient(nar))
        from scripts.macro_dashboard import summary_from_sidecar
        assert summary_from_sidecar(p['sidecar'])['narrative'] == nar

    def test_empty_sidecar_is_none(self):
        from scripts.macro_dashboard import summary_from_sidecar
        assert summary_from_sidecar(None) is None
        assert summary_from_sidecar({}) is None
        assert summary_from_sidecar({'series': {}}) is None


class TestRerenderKeepsMacroTab:
    """Regression: scripts/rescore_and_render.py re-renders the HTML after the
    enrichment passes. Rendering with no payload dropped the Macro Outlook tab
    and deleted the macro.json the main run had just written."""

    def _snap(self):
        return {'date': '2026-08-22',
                'macro_regime': {'regime': 'neutral', 'composite_score': 0.0,
                                 'indicator_scores': {}, 'raw_indicators': {}},
                'macro_adjustments': {'erp_adjustment': 0.001}}

    def test_fresh_build_used_when_fred_reachable(self, tmp_path, monkeypatch):
        import data.fred_client as fc
        import scripts.macro_dashboard as md
        import scripts.rescore_and_render as rr
        fred, as_of = full_stub()
        monkeypatch.setattr(fc, 'FREDClient', lambda *a, **k: fred)
        # keep the test hermetic: never construct a real Claude client here
        monkeypatch.setattr(md, 'make_narrative_client', lambda: None)
        payload = rr._macro_payload_for_render(
            str(tmp_path / 'r.html'), as_of, self._snap())
        assert payload and payload['sidecar']['series']
        # regime from the snapshot rides along, so the banner survives
        assert payload['sidecar']['regime']['regime'] == 'neutral'
        assert payload['sidecar']['regime']['adjustments'] == \
            self._snap()['macro_adjustments']

    def test_falls_back_to_existing_sidecar_when_fred_down(self, tmp_path,
                                                           monkeypatch):
        import json as _json

        import data.fred_client as fc
        import scripts.rescore_and_render as rr
        fred, as_of = full_stub()
        good = build_macro_payload(fred, as_of=as_of)
        (tmp_path / 'macro.json').write_text(_json.dumps(good['sidecar']),
                                             encoding='utf-8')

        class Dead:
            available = False
            def fetch_series(self, *a, **k): return {}
            def fetch_cmt_curve(self, *a, **k): return {}
            def fetch_bucket_oas(self, *a, **k): return {}

        monkeypatch.setattr(fc, 'FREDClient', lambda *a, **k: Dead())
        payload = rr._macro_payload_for_render(
            str(tmp_path / 'r.html'), as_of, self._snap())
        assert payload is not None, 'a FRED outage must not drop the tab'
        assert payload['sidecar'] == good['sidecar']
        assert payload['summary']['tiles']

    def test_same_day_narrated_sidecar_wins_over_fresh_fred(self, tmp_path,
                                                            monkeypatch):
        """A re-render of a past run must not pair last night's narrative
        with prints FRED released since: the sidecar built for that run date,
        narrative included, is reused and FRED is never asked."""
        import json as _json

        import data.fred_client as fc
        import scripts.rescore_and_render as rr
        fred, as_of = full_stub()
        good = build_macro_payload(fred, as_of=as_of)['sidecar']
        good['narrative'] = {'paragraphs': ['Growth held up.'],
                             'tailwinds': [], 'headwinds': [], 'sectors': []}
        (tmp_path / 'macro.json').write_text(_json.dumps(good),
                                             encoding='utf-8')

        def boom(*a, **k):
            raise AssertionError('FRED must not be rebuilt')

        monkeypatch.setattr(fc, 'FREDClient', boom)
        payload = rr._macro_payload_for_render(
            str(tmp_path / 'r.html'), as_of, self._snap())
        assert payload['sidecar'] == good
        assert payload['summary']['narrative']['paragraphs']

    def test_other_day_sidecar_is_rebuilt(self, tmp_path, monkeypatch):
        import json as _json
        from datetime import timedelta

        import data.fred_client as fc
        import scripts.macro_dashboard as md
        import scripts.rescore_and_render as rr
        fred, as_of = full_stub()
        old = build_macro_payload(fred, as_of=as_of - timedelta(days=1))
        old['sidecar']['narrative'] = {'paragraphs': ['Yesterday.']}
        (tmp_path / 'macro.json').write_text(_json.dumps(old['sidecar']),
                                             encoding='utf-8')
        monkeypatch.setattr(fc, 'FREDClient', lambda *a, **k: fred)
        monkeypatch.setattr(md, 'make_narrative_client', lambda: None)
        payload = rr._macro_payload_for_render(
            str(tmp_path / 'r.html'), as_of, self._snap())
        assert payload['sidecar']['as_of'] == as_of.isoformat()

    def test_none_when_no_fred_and_no_sidecar(self, tmp_path, monkeypatch):
        import data.fred_client as fc
        import scripts.rescore_and_render as rr

        class Dead:
            available = False
            def fetch_series(self, *a, **k): return {}
            def fetch_cmt_curve(self, *a, **k): return {}
            def fetch_bucket_oas(self, *a, **k): return {}

        monkeypatch.setattr(fc, 'FREDClient', lambda *a, **k: Dead())
        assert rr._macro_payload_for_render(
            str(tmp_path / 'r.html'), None, self._snap()) is None


def test_world_growth_and_trade_series():
    """The World Economy's growth and trade reads (2026-11-27): a Global
    group listed first on the International card, and each country's
    leading indicator in its own region."""
    by_id = {m['id']: m for m in MACRO_SERIES}
    assert REGIONS[0] == {'k': 'world', 'l': 'Global'}
    assert by_id['DTWEXBGS']['region'] == 'world'
    assert by_id['XTEXVA01KRM664S']['region'] == 'world'
    assert by_id['XTEXVA01KRM664S']['tr'] == 'yoy'
    assert by_id['DEULOLITOAASTSAM']['region'] == 'ea'
    assert by_id['CHNLOLITOAASTSAM']['region'] == 'cn'
    assert all(by_id[i]['sec'] == 'intl' for i in (
        'DTWEXBGS', 'XTEXVA01KRM664S', 'DEULOLITOAASTSAM',
        'CHNLOLITOAASTSAM', 'XTEXVA01CNM664S'))


# ---------------------------------------------------------------------------
# GDP breakdown (sidecar['gdp'])
# ---------------------------------------------------------------------------

# BEA's third quarter of 2026, as FRED published it in December 2026.
_GDP_Q3 = {
    'GDP': 33067.806, 'A191RL1Q225SBEA': 4.3,
    'PCEC': 22327.469, 'DPCERY2Q224SBEA': 2.64,
    'PCESV': 15377.045, 'DSERRY2Q224SBEA': 1.65,
    'PCDG': 2430.497, 'PCND': 4519.928, 'DGDSRY2Q224SBEA': 0.99,
    'GPDI': 6173.571, 'A006RY2Q224SBEA': 3.80,
    'PNFI': 4961.357, 'A008RY2Q224SBEA': 2.14,
    'PRFI': 1171.478, 'A011RY2Q224SBEA': -0.16,
    'CBI': 40.737, 'A014RY2Q224SBEA': 1.82,
    'GCE': 5770.820, 'A822RY2Q224SBEA': 0.95,
    'FGCE': 2058.019, 'A823RY2Q224SBEA': 0.90,
    'SLCE': 3712.801, 'A829RY2Q224SBEA': 0.06,
    'NETEXP': -1204.055, 'A019RY2Q224SBEA': -3.14,
    'EXPGS': 3758.211, 'A020RY2Q224SBEA': -0.60,
    'IMPGS': 4962.266, 'A021RY2Q224SBEA': -2.54,
}
_Q3, _Q4 = date(2026, 7, 1), date(2026, 10, 1)
_GDP_AS_OF = date(2026, 12, 24)


def _gdp_table():
    return {sid: {_Q3: v} for sid, v in _GDP_Q3.items()}


class TestGDPBreakdown:
    def test_parts_add_up(self):
        g = _build_gdp(StubFRED(_gdp_table()), _GDP_AS_OF)
        assert (g['d'], g['q'], g['growth']) == ('2026-07-01', 'Q3 2026', 4.3)
        parts = {p['k']: p for p in g['parts']}
        assert list(parts) == ['consumer', 'investment', 'government', 'net_exports']
        assert sum(p['share'] for p in g['parts']) == pytest.approx(100, abs=0.05)
        assert parts['investment']['contrib'] == 3.80
        for p in g['parts']:
            assert sum(k['usd'] for k in p['parts']) == pytest.approx(p['usd'], abs=1)
            assert sum(k['contrib'] for k in p['parts']) == pytest.approx(p['contrib'], abs=0.02)

    def test_goods_sums_two_series_and_imports_are_taken_off(self):
        g = _build_gdp(StubFRED(_gdp_table()), _GDP_AS_OF)
        kids = {k['k']: k for p in g['parts'] for k in p['parts']}
        assert kids['goods']['usd'] == pytest.approx(6950.4)
        assert kids['imports']['usd'] < 0 and kids['imports']['share'] < 0
        # BEA's contribution is signed already: not flipped again.
        assert kids['imports']['contrib'] == -2.54

    def test_uses_the_latest_quarter_every_series_has(self):
        table = _gdp_table()
        for sid in table:
            if sid != 'IMPGS':
                table[sid][_Q4] = 1.0
        assert _build_gdp(StubFRED(table), _GDP_AS_OF)['q'] == 'Q3 2026'

    def test_nothing_from_after_the_run_date(self):
        assert _build_gdp(StubFRED(_gdp_table()), date(2026, 6, 30)) is None

    def test_a_missing_series_means_no_block(self):
        table = _gdp_table()
        del table['CBI']
        assert _build_gdp(StubFRED(table), _GDP_AS_OF) is None

    def test_a_dropped_request_is_asked_again(self):
        class Flaky(StubFRED):
            def fetch_series(self, series_id, start=None, end=None, force=False):
                if series_id == 'CBI' and not force:
                    return {}
                return super().fetch_series(series_id)
        assert _build_gdp(Flaky(_gdp_table()), _GDP_AS_OF) is not None

    def test_parts_that_miss_the_whole_are_not_shown(self):
        table = _gdp_table()
        table['A006RY2Q224SBEA'] = {_Q3: 1.0}
        assert _build_gdp(StubFRED(table), _GDP_AS_OF) is None
        table = _gdp_table()
        table['PCEC'] = {_Q3: 20000.0}
        assert _build_gdp(StubFRED(table), _GDP_AS_OF) is None

    def test_children_that_miss_their_part_are_left_out_alone(self):
        table = _gdp_table()
        table['A823RY2Q224SBEA'] = {_Q3: 5.0}
        parts = {p['k']: p for p in _build_gdp(StubFRED(table), _GDP_AS_OF)['parts']}
        assert parts['government']['parts'] == []
        assert len(parts['investment']['parts']) == 3

    def test_payload_carries_it_apart_from_the_series(self):
        fred, _ = full_stub()
        before = build_macro_payload(fred, as_of=_GDP_AS_OF)['sidecar']
        assert 'gdp' not in before
        for sid, obs in _gdp_table().items():
            fred.table[sid] = {**fred.table.get(sid, {}), **obs}
        after = build_macro_payload(fred, as_of=_GDP_AS_OF)['sidecar']
        assert after['gdp']['q'] == 'Q3 2026'
        assert after['sections'] == before['sections']
        # The headline is a chart card already; no part becomes one.
        ids = {n['pp'] for p in GDP_PARTS for n in (p, *p['parts'])}
        assert not ids & set(after['series'])

    def test_industries_are_known_and_in_one_part_each(self):
        from tests.test_value_chain import KNOWN_INDUSTRIES
        names = [i for v in GDP_INDUSTRIES.values() for i in v]
        # The rest as rows carried them on 2026-12-23.
        known = KNOWN_INDUSTRIES | {
            'Lodging', 'Resorts & Casinos', 'Gambling', 'Medical Care Facilities',
            'Telecom Services', 'Entertainment', 'Personal Services',
            'Education & Training Services', 'Recreational Vehicles',
            'Apparel Retail', 'Apparel Manufacturing', 'Footwear & Accessories',
            'Luxury Goods', 'Department Stores', 'Specialty Retail',
            'Internet Retail', 'Tobacco', 'Household & Personal Products',
            'Leisure', 'Specialty Industrial Machinery',
            'Farm & Heavy Construction Machinery', 'Engineering & Construction'}
        assert set(names) <= known
        assert len(names) == len(set(names))
        kids = {k['k']: k for p in _build_gdp(StubFRED(_gdp_table()), _GDP_AS_OF)['parts']
                for k in p['parts']}
        assert set(GDP_INDUSTRIES) <= set(kids)
        assert kids['housing']['industries'] == GDP_INDUSTRIES['housing']
        assert 'industries' not in kids['inventories']
