"""The intraday Markets board (scripts/live_markets.py): rebuilt from Yahoo in
market hours, uploaded to the site's LIVE KV for the iOS app."""
from datetime import date, timedelta

from scripts.live_markets import (
    build_live_board, fx_symbol, merge_closes, session_ticks, yahoo_symbols,
)
from scripts.macro_dashboard import BOARD

TODAY = date(2026, 11, 20)


def _series(n=400, start=100.0, step=0.1):
    return {TODAY - timedelta(days=n - i): start + i * step for i in range(n + 1)}


def _nightly():
    return {'as_of': '2026-11-19', 'panels': [
        {'k': 'eq', 'l': 'Equities', 'rows': [{'k': 'spx', 'l': 'old', 'hist': {'d': [], 'v': []}}]},
        {'k': 'rt', 'l': 'Rates', 'rows': [{'k': 'us10y', 'l': 'US 10Y', 'chg': {'1d': 3.0},
                                            'hist': {'d': ['2026-11-18'], 'v': [5.1]}}]},
    ]}


def test_symbols_cover_live_panels_only():
    yf_syms, fx = yahoo_symbols()
    assert '^GSPC' in yf_syms and '^DJI' in yf_syms and 'CL=F' in yf_syms
    assert fx['EUR'] == 'EURUSD=X' == fx_symbol('EUR')
    rates = {m['sym'] for p in BOARD if p['k'] == 'rt' for m in p['rows']}
    assert not rates & set(yf_syms)


def test_merge_closes_lays_recent_over_history():
    out = merge_closes({TODAY: 1.0, date(2026, 11, 19): 2.0}, {TODAY: 3.0, date(2026, 11, 18): None})
    assert out == {TODAY: 3.0, date(2026, 11, 19): 2.0}
    assert merge_closes(None, {TODAY: 1.0}) == {TODAY: 1.0}


def test_board_rebuilds_yahoo_rows_and_copies_rates_without_hist():
    yf_syms, fx = yahoo_symbols()
    board = build_live_board(_nightly(), {'^GSPC': _series(), '^DJI': _series()},
                             {'EUR': _series(start=1.0, step=0.001)}, TODAY, '2026-11-20T15:00:00Z')
    assert board['as_of'] == '2026-11-20' and board['live'] is True
    assert board['night'] == '2026-11-19' and board['updated'] == '2026-11-20T15:00:00Z'
    panels = {p['k']: p for p in board['panels']}
    assert [r['k'] for r in panels['eq']['rows']] == ['spx', 'dji']     # BOARD order; others missing
    spx = panels['eq']['rows'][0]
    assert spx['latest']['d'] == '2026-11-20' and spx['chg']['1d'] is not None
    assert 'hist' not in spx and spx['spark']
    assert panels['rt']['rows'] == [{'k': 'us10y', 'l': 'US 10Y', 'chg': {'1d': 3.0}}]
    assert [r['k'] for r in panels['fx']['rows']] == ['eur']
    assert 'cm' not in panels


def test_no_live_rows_is_no_board():
    assert build_live_board(_nightly(), {}, {}, TODAY, 'x') is None


def test_session_ticks_every_15_minutes_to_16_15():
    ticks = session_ticks(TODAY)
    assert (ticks[0].hour, ticks[0].minute) == (9, 30)
    assert (ticks[-1].hour, ticks[-1].minute) == (16, 15)
    assert len(ticks) == 28


def test_history_cache_retries_symbols_yahoo_missed(tmp_path, monkeypatch):
    import data.macro_client as mc
    import scripts.live_markets as lm
    monkeypatch.setattr(lm, 'OUT_DIR', tmp_path)
    calls = []
    answers = {'A': _series(10), 'B': {}}
    monkeypatch.setattr(mc, 'fetch_yahoo_closes', lambda s, start: calls.append(s) or answers[s])
    out = lm.history_cache(TODAY, ['A', 'B'])
    assert out['A'] and not out.get('B') and calls == ['A', 'B']
    answers['B'] = _series(10)                       # Yahoo recovers next tick
    out = lm.history_cache(TODAY, ['A', 'B'])
    assert calls == ['A', 'B', 'B'] and out['A'] and out['B']
    lm.history_cache(TODAY, ['A', 'B'])              # both cached now: no fetch
    assert calls == ['A', 'B', 'B']


def test_a_crashing_tick_does_not_end_the_loop(monkeypatch, capsys):
    import scripts.live_markets as lm
    import scripts.market_open as mo
    monkeypatch.setattr(mo, 'market_status', lambda d: (True, 'open'))
    monkeypatch.setattr(lm, 'session_ticks', lambda d: [lm.datetime.now(lm.ET)] * 3)
    monkeypatch.setattr(lm.time, 'sleep', lambda s: None)
    results = iter([RuntimeError('boom'), True, True])

    def fake_tick(dry_run):
        r = next(results)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(lm, 'tick', fake_tick)
    assert lm.loop() == 0
    out = capsys.readouterr().out
    assert 'tick failed: RuntimeError: boom' in out and 'RESULT ok=2 failed=1' in out


def test_launcher_counts_only_real_failures(tmp_path):
    import subprocess
    log = tmp_path / 'p.log'
    log.write_text('10:00 uploaded 1 bytes\n10:15 upload failed: x\n10:30 no rows built\n'
                   'RESULT ok=1 failed=2\n', encoding='utf-8')
    script = open('scheduled-tasks/live-markets/mac_run.sh', encoding='utf-8').read()
    line = next(ln for ln in script.splitlines() if 'previous failed ticks' in ln).strip()
    out = subprocess.run(['bash', '-c', f'PREV={log}; {line}'], capture_output=True, text=True).stdout
    assert out.strip() == 'previous failed ticks: 2'
    log.write_text('10:00 uploaded 1 bytes\nRESULT ok=1 failed=0\n', encoding='utf-8')
    out = subprocess.run(['bash', '-c', f'PREV={log}; {line}'], capture_output=True, text=True).stdout
    assert out.strip() == 'previous failed ticks: 0'


def _ts(d, hh, mm):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return int(datetime(d.year, d.month, d.day, hh, mm, tzinfo=ZoneInfo('America/New_York')).timestamp())


def test_live_prices_keep_only_todays_trades():
    from scripts.live_markets import build_live_prices
    quotes = [
        {'symbol': 'AAPL', 'regularMarketPrice': 231.456789, 'regularMarketTime': _ts(TODAY, 10, 44),
         'regularMarketChangePercent': 1.2345},
        {'symbol': 'HALT', 'regularMarketPrice': 5.0, 'regularMarketTime': _ts(TODAY - timedelta(days=1), 15, 59)},
        {'symbol': 'ZERO', 'regularMarketPrice': 0, 'regularMarketTime': _ts(TODAY, 10, 44)},
        {'symbol': 'NOPX', 'regularMarketTime': _ts(TODAY, 10, 44)},
        {'symbol': 'NODP', 'regularMarketPrice': 12, 'regularMarketTime': _ts(TODAY, 9, 31)},
    ]
    out = build_live_prices(quotes, TODAY, '2026-11-20T15:45:00Z', '2026-11-19')
    assert out['as_of'] == '2026-11-20' and out['night'] == '2026-11-19' and out['live'] is True
    assert out['q'] == {'AAPL': [231.4568, 0.012345, _ts(TODAY, 10, 44)],
                        'NODP': [12.0, None, _ts(TODAY, 9, 31)]}


def test_live_prices_none_when_nothing_traded_today():
    from scripts.live_markets import build_live_prices
    old = [{'symbol': 'AAPL', 'regularMarketPrice': 1.0, 'regularMarketTime': _ts(TODAY - timedelta(days=3), 16, 0)}]
    assert build_live_prices(old, TODAY, 'x', None) is None
    assert build_live_prices([], TODAY, 'x', None) is None


def _chart(start=1_795_530_600, n=5, closes=None):
    return {'meta': {'exchangeTimezoneName': 'America/New_York', 'chartPreviousClose': 7237.17,
                     'tradingPeriods': [[{'start': start, 'end': start + 23_400}]]},
            'timestamp': [start - 300] + [start + 300 * i for i in range(n)],
            'indicators': {'quote': [{'close': closes or [1.0] + [7200.0 + i for i in range(n)]}]}}


def test_intraday_series_keeps_session_bars_as_offsets():
    from scripts.live_markets import intraday_series
    s = intraday_series(_chart())
    assert s['tz'] == 'America/New_York' and s['prev'] == 7237.17
    assert s['close'] - s['open'] == 23_400
    assert s['t'] == [0, 300, 600, 900, 1200]          # the pre-open bar is dropped
    assert s['v'] == [7200.0, 7201.0, 7202.0, 7203.0, 7204.0]


def test_intraday_series_drops_gaps_and_needs_two_bars():
    from scripts.live_markets import intraday_series
    s = intraday_series(_chart(n=3, closes=[None, 7200.0, None, 7202.0]))
    assert s['t'] == [0, 600] and s['v'] == [7200.0, 7202.0]
    assert intraday_series(_chart(n=1, closes=[None, 7200.0])) is None
    assert intraday_series({}) is None


def test_intraday_symbols_cover_live_panels_with_direct_fx_pairs():
    from scripts.live_markets import intraday_symbols
    syms = intraday_symbols()
    assert syms['^GSPC'] == '^GSPC' and syms['CL=F'] == 'CL=F' and syms['DX-Y.NYB'] == 'DX-Y.NYB'
    assert syms['EUR'] == 'EURUSD=X'          # EUR/USD as the row reads it
    assert syms['JPY'] == 'JPY=X'             # USD/JPY: Yahoo's direct quote, not 1/JPYUSD
    rates = {m['sym'] for p in BOARD if p['k'] == 'rt' for m in p['rows']}
    assert not rates & set(syms)


def test_board_attaches_intraday_to_live_rows():
    from scripts.live_markets import intraday_series
    spx = intraday_series(_chart())
    london = dict(spx, tz='Europe/London')
    board = build_live_board(_nightly(), {'^GSPC': _series(), '^DJI': _series(), 'CL=F': _series()},
                             {'EUR': _series(start=1.0, step=0.001)}, TODAY, 'x',
                             {'^GSPC': spx, 'CL=F': spx, 'EUR': london})
    panels = {p['k']: {r['k']: r for r in p['rows']} for p in board['panels']}
    assert panels['eq']['spx']['intra'] == spx and 'intra' not in panels['eq']['dji']
    assert panels['cm']['wti']['intra'] == spx
    # FX's day is London's, drawn in New York time like the rest of the board.
    assert panels['fx']['eur']['intra'] == dict(spx, tz='America/New_York')
    assert all('intra' not in r for r in panels['rt'].values())


def _q(sym, px, hh=10, mm=0, prev=100.0, day=TODAY):
    return {'symbol': sym, 'regularMarketPrice': px, 'regularMarketTime': _ts(day, hh, mm),
            'regularMarketPreviousClose': prev}


def test_intraday_keys_cover_companies_funds_currencies_and_coins():
    from scripts.live_markets import intraday_keys
    keys = intraday_keys(['AAPL', 'SPY'], {'base': 'SPY', 'funds': {'QQQ': {}, 'AAPL': {}}, 'sector_fund': {'Tech': 'XLK'}},
                         {'rows': [{'code': 'EUR'}, {'code': 'USD'}, {'code': None}]},
                         {'rows': [{'symbol': 'BTC'}]}, {'indices': [{'ticker': 'IWM'}, {'ticker': 'SPY'}]})
    assert keys == {'AAPL': ('q', 'AAPL'), 'SPY': ('q', 'SPY'), 'QQQ': ('q', 'QQQ'), 'XLK': ('q', 'XLK'),
                    'IWM': ('q', 'IWM'),
                    'EURUSD=X': ('fx', 'EUR'), 'BTC-USD': ('cx', 'BTC')}


def test_intraday_day_grows_one_tick_at_a_time_in_basis_points():
    from scripts.live_markets import intraday_keys, session_bounds, update_intraday
    keys = intraday_keys(['AAPL', 'MSFT'], None, {'rows': [{'code': 'EUR'}]}, None)
    open_, close = session_bounds(TODAY)
    assert close - open_ == 23_400
    d1 = update_intraday(None, [_q('AAPL', 101.0), _q('EURUSD=X', 1.1011, prev=1.1)], keys,
                         _ts(TODAY, 9, 45), TODAY, 'u1', '2026-11-19')
    assert d1['as_of'] == '2026-11-20' and d1['open'] == open_ and d1['close'] == close and d1['t'] == [900]
    assert d1['q'] == {'AAPL': [100.0, 100]} and d1['fx'] == {'EUR': [1.1, 10]} and d1['cx'] == {}
    # MSFT first trades at the next tick: the tick it missed is null; AAPL
    # missed this one (no trade today in the quote) and stays null too.
    d2 = update_intraday(d1, [_q('MSFT', 49.5, prev=50.0), _q('AAPL', 99.0, day=TODAY - timedelta(days=1))], keys,
                         _ts(TODAY, 10, 0), TODAY, 'u2', '2026-11-19')
    assert d2['t'] == [900, 1800]
    assert d2['q'] == {'AAPL': [100.0, 100, None], 'MSFT': [50.0, None, -100]}
    assert d2['fx'] == {'EUR': [1.1, 10, None]}
    assert d1['t'] == [900]                          # the input is not changed
    # The after-close tick sits at the close and replaces one already there.
    d3 = update_intraday(d2, [_q('AAPL', 102.0)], keys, _ts(TODAY, 16, 0), TODAY, 'u3', None)
    d4 = update_intraday(d3, [_q('AAPL', 103.0)], keys, _ts(TODAY, 16, 15), TODAY, 'u4', None)
    assert d4['t'] == [900, 1800, 23_400] and d4['q']['AAPL'] == [100.0, 100, None, 300]
    assert d4['q']['MSFT'] == [50.0, None, -100, None]


def test_intraday_starts_afresh_each_day_and_needs_a_trade_from_today():
    from scripts.live_markets import update_intraday
    keys = {'AAPL': ('q', 'AAPL')}
    old = {'as_of': '2026-11-19', 't': [0, 900], 'q': {'AAPL': [1.0, 5, 6]}}
    d = update_intraday(old, [_q('AAPL', 110.0)], keys, _ts(TODAY, 9, 30), TODAY, 'u', None)
    assert d['t'] == [0] and d['q'] == {'AAPL': [100.0, 1000]}
    stale = [_q('AAPL', 110.0, day=TODAY - timedelta(days=1))]
    assert update_intraday(None, stale, keys, _ts(TODAY, 9, 30), TODAY, 'u', None) is None
    assert update_intraday(None, [_q('AAPL', 110.0, prev=None)], keys, _ts(TODAY, 9, 30), TODAY, 'u', None) is None
