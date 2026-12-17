"""scripts/historical_backtest.py: point-in-time inputs and the measurement."""
import numpy as np
import pandas as pd
import pytest

from scripts import historical_backtest as hb


def _entry(val, end, filed, form='10-K'):
    return {'val': val, 'end': end, 'filed': filed, 'form': form}


def _facts(**us_gaap):
    return {'cik': 1, 'facts': {'us-gaap': {
        k: {'units': {'USD': v}} for k, v in us_gaap.items()}}}


class TestFactsAsOf:
    def test_later_filings_and_restatements_are_unseen(self):
        f = _facts(Assets=[_entry(100, '2014-12-31', '2015-02-20'),
                           _entry(90, '2014-12-31', '2016-02-20'),
                           _entry(120, '2015-12-31', '2016-02-20')])
        got = hb.facts_as_of(f, '2015-06-30')
        assert [e['val'] for e in got['facts']['us-gaap']['Assets']['units']['USD']] == [100]
        assert len(f['facts']['us-gaap']['Assets']['units']['USD']) == 3   # not mutated

    def test_filed_on_the_day_counts_and_undated_does_not(self):
        f = _facts(Assets=[_entry(1, '2014-12-31', '2015-06-30'),
                           {'val': 2, 'end': '2014-12-31', 'form': '10-K'}])
        got = hb.facts_as_of(f, '2015-06-30')
        assert [e['val'] for e in got['facts']['us-gaap']['Assets']['units']['USD']] == [1]

    def test_a_concept_with_nothing_filed_yet_disappears(self):
        f = _facts(Assets=[_entry(1, '2014-12-31', '2016-01-01')])
        assert hb.facts_as_of(f, '2015-06-30')['facts']['us-gaap'] == {}

    def test_newest_annual_report(self):
        f = _facts(Assets=[_entry(1, '2013-12-31', '2014-02-01'),
                           _entry(1, '2014-12-31', '2015-02-01', '10-K/A'),
                           _entry(1, '2015-03-31', '2015-05-01', '10-Q')])
        assert hb.newest_annual_report(f) == ('2015-02-01', '10-K')


def _px(close, splits=None, divs=None, start='2015-01-01'):
    idx = pd.bdate_range(start, periods=len(close))
    df = pd.DataFrame({'Close': np.asarray(close, float), 'Volume': 100.0}, index=idx)
    df['Stock Splits'], df['Dividends'] = 0.0, 0.0
    for i, v in (splits or {}).items():
        df.iloc[i, df.columns.get_loc('Stock Splits')] = v
    for i, v in (divs or {}).items():
        df.iloc[i, df.columns.get_loc('Dividends')] = v
    return df


class TestPricesAsOf:
    def test_a_later_split_is_undone(self):
        """$100 before a 2-for-1 is stored as $50."""
        df = _px([50.0] * 100, splits={90: 2.0}, divs={10: 1.0})
        # The stored history before the dividend is adjusted down a little.
        cut, price = hb.prices_as_of(df, df.index[80])
        assert price == pytest.approx(100.0)
        assert cut['Close'].iloc[-1] == pytest.approx(100.0)
        assert cut['Dividends'].max() == pytest.approx(2.0)
        assert cut['Volume'].iloc[-1] == pytest.approx(50.0)

    def test_an_earlier_split_is_left_alone(self):
        df = _px([50.0] * 100, splits={20: 2.0})
        assert hb.prices_as_of(df, df.index[80])[1] == pytest.approx(50.0)

    def test_a_later_dividend_does_not_lower_the_price(self):
        """Yahoo scales every close before an ex-date by 1 - D/close."""
        close = [100.0 * 0.95] * 90 + [95.0] * 10
        cut, price = hb.prices_as_of(_px(close, divs={90: 5.0}), '2015-04-20')
        assert price == pytest.approx(100.0)
        assert cut.index[-1] <= pd.Timestamp('2015-04-20')

    def test_stale_or_short_history_is_none(self):
        df = _px([10.0] * 100)
        assert hb.prices_as_of(df, '2016-01-01') is None
        assert hb.prices_as_of(df, df.index[20]) is None


class TestShares:
    def _cover(self, *pairs):
        return {'facts': {'dei': {'EntityCommonStockSharesOutstanding': {
            'units': {'shares': [{'val': v, 'end': d} for v, d in pairs]}}}}}

    def test_newest_cover_restated_for_a_split_since(self):
        df = _px([10.0] * 200, splits={150: 4.0})
        got = hb.share_counts(self._cover((90, '2015-01-31'), (100, '2015-04-30')),
                              {}, df['Stock Splits'], df.index[180])
        assert got == {'cover': 400.0}

    def test_a_spin_off_factor_does_not_multiply_the_count(self):
        df = _px([10.0] * 200, splits={150: 1.437})
        got = hb.share_counts(self._cover((100, '2015-04-30')), {},
                              df['Stock Splits'], df.index[180])
        assert got == {'cover': 100.0}

    def test_old_counts_are_dropped(self):
        df = _px([10.0] * 100)
        assert hb.share_counts(self._cover((100, '2012-01-31')),
                               {'shares_history': {'2014-12-31': 70.0}},
                               df['Stock Splits'], '2015-05-01') == {'balance': 70.0}

    def test_scale_only_past_the_tolerance(self):
        assert hb.share_scale({'cover': 100.0, 'weighted': 1.0}, 105.0) == {
            'cover': 1.0, 'weighted': 105.0}

    def test_a_scale_must_hold_on_both_snapshots(self):
        now = {'BX': {'cover': 1.64}, 'KMB': {'cover': 1.5}, 'NEW': {'cover': 2.0}}
        before = {'BX': {'cover': 1.60}, 'KMB': {'cover': 1.0}}
        assert hb.steady_scale(now, before) == {
            'BX': {'cover': 1.64}, 'KMB': {'cover': 1.0}, 'NEW': {'cover': 2.0}}

    def test_pick_uses_the_scale(self):
        assert hb.pick_shares({'weighted': 2.0}, {'weighted': 1500.0}) == 3000.0
        assert hb.pick_shares({'cover': 7.0, 'weighted': 2.0}, {}) == 7.0

    def test_an_unvouched_source_of_a_multi_class_company_is_not_guessed(self):
        assert hb.pick_shares({'cover': 7.0}, {'weighted': 1500.0}) is None
        assert hb.pick_shares({'cover': 7.0}, {'weighted': 1.0}) == 7.0


def test_month_ends_are_weekdays():
    assert hb.month_ends('2011-06-30', '2011-08-31') == [
        '2011-06-30', '2011-07-29', '2011-08-31']


def _frame(n=400, seed=0, missing=0.0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({'ticker': [f'T{i}' for i in range(n)]})
    for f in hb.FACTORS:
        df[f] = rng.normal(size=n)
    for g in hb.REBUILT:
        df['a:' + g.name] = True
        df['s:' + g.name] = rng.uniform(0, 100, n)
        df['v:' + g.name] = np.where(rng.uniform(size=n) < missing, np.nan, 1.0)
    df['score'] = hb.composite(df)
    return df


class TestMeasure:
    G = 'Growth: Rev Durability'

    def test_insider_gates_are_left_out(self):
        assert len(hb.REBUILT) == len(hb.GATES) - 2

    def test_a_gate_that_ranks_returns_reads_positive(self):
        frames, rets = {}, {}
        for i, d in enumerate(hb.month_ends('2017-01-31', '2017-12-31')):
            f = _frame(seed=i)
            frames[d] = f
            noise = np.random.default_rng(99 + i).normal(size=len(f)) * 20
            rets[d, 30] = pd.Series((f['s:' + self.G] + noise).values, index=f['ticker'])
        got = hb.measure(frames, rets, 30, [self.G, 'Moat: Spread'])
        assert got[self.G]['ic']['mean'] > 0.5
        assert got[self.G]['ic_net']['mean'] > 0.5
        assert abs(got['Moat: Spread']['ic']['mean']) < 0.1
        assert got['Gain from dropping Growth']['ic']['mean'] < 0

    def test_thin_coverage_is_not_measured(self):
        f = _frame(missing=0.7)
        assert not hb.gate_usable(f, self.G)
        rets = {('2017-01-31', 30): pd.Series(1.0, index=f['ticker'])}
        assert self.G not in hb.measure({'2017-01-31': f}, rets, 30, [self.G])

    def test_the_full_score_waits_for_enough_history(self):
        f = _frame()
        r = pd.Series(np.arange(len(f), dtype=float), index=f['ticker'])
        early = hb.measure({'2013-01-31': f, '2013-02-28': f},
                           {('2013-01-31', 30): r, ('2013-02-28', 30): r}, 30, [self.G])
        assert 'Score' not in early and self.G in early

    def test_composite_without_a_category_is_renormalised(self):
        f = _frame()
        for g in hb.REBUILT:
            f['s:' + g.name] = 60.0
        growth = tuple(g.name for g in hb.REBUILT if g.category == 'Growth')
        assert hb.composite(f).iloc[0] == pytest.approx(60.0)
        assert hb.composite(f, growth).iloc[0] == pytest.approx(60.0)


    def test_a_gate_left_out_leaves_its_category(self):
        """Live drops an old figure's gate from the average; counting it 0 is
        what a missing one gets."""
        f = _frame()
        for g in hb.REBUILT:
            f['s:' + g.name], f['x:' + g.name] = 60.0, False
        f['s:' + self.G] = np.nan
        missing = hb.composite(f).iloc[0]
        f['x:' + self.G] = True
        assert missing < 60.0 and hb.composite(f).iloc[0] == pytest.approx(60.0)
        assert hb.composite(f.drop(columns=[c for c in f if c.startswith('x:')])).iloc[0] == missing


class TestUnknownDebt:
    def _shape(self, debt, interest, assumed=False, equity=1000.0):
        cols = [pd.Timestamp(year=y, month=12, day=31) for y in (2015, 2014, 2013)]
        return {'balance_sheet': pd.DataFrame(
                    [debt, [equity] * 3], columns=cols, index=['Total Debt', 'Stockholders Equity'], dtype=float),
                'income_statement': pd.DataFrame(
                    [interest], columns=cols, index=['Interest Expense'], dtype=float),
                'debt_assumed_zero': assumed}

    def test_interest_without_debt_is_doubted(self):
        s = self._shape([0.0, 0.0, 0.0], [30.0, 1.0, None], assumed=True)
        assert hb.unknown_debt_years(s, {}) == {2015}           # 2014: 0.1% of equity
        assert hb.unknown_debt_years(s, {2013: 30.0}) == {2015, 2013}

    def test_a_reported_zero_is_believed(self):
        assert hb.unknown_debt_years(self._shape([0.0, 0.0, 0.0], [30.0] * 3), {}) == set()

    def test_a_blank_without_interest_follows_the_other_years(self):
        assert hb.unknown_debt_years(self._shape([None, 500.0, 500.0], [None] * 3), {}) == {2015}
        assert hb.unknown_debt_years(self._shape([None, 10.0, 0.0], [None] * 3), {}) == set()

    def test_readers_see_unknown_not_zero(self):
        from models.quality import get_net_debt
        from models.ratios import calculate_roic
        s = self._shape([None, None, 500.0], [30.0, 1.0, 30.0])
        s['balance_sheet'].loc['Cash And Cash Equivalents'] = 100.0
        s['income_statement'].loc['Operating Income'] = 140.0
        info = {'sector': 'Technology'}

        class Sec:
            def _extract_annual_values(self, *a, **k):
                return {}
        assert hb._mark_unknown_debt(Sec(), {}, s, info) == {2015}
        fin = {'balance_sheet': s['balance_sheet'], 'income_statement': s['income_statement'], 'info': info}
        assert get_net_debt(fin) is None
        assert set(calculate_roic(fin)['roic_by_year']) == {'2014', '2013'}
        assert s['balance_sheet'].loc['Total Debt'].iloc[1] == 0.0
        bank = self._shape([None] * 3, [30.0] * 3)
        assert hb._mark_unknown_debt(Sec(), {}, bank, {'sector': 'Financial Services'}) == set()

    def test_withheld_values_leave_their_gates_out(self):
        from scripts.scoring import score_and_rate
        row = {'ticker': 'X', 'sector': 'Technology', 'price': 10.0, 'dcf_fv': 50.0, 'ebit_ev': .2,
               'nd_ebitda': None, 'roic': .2, 'spread': .1, 'fcf_yield': .05}
        hb.withhold_net_debt(row)
        score_and_rate([row])
        assert {'nd_ebitda', 'ebit_ev', 'mos'} <= set(row['_stale_inputs'])
        assert row['mos'] is None and row['spread'] == .1 and 'spread' not in row['_stale_inputs']


class TestHoldout:
    def _run(self, tmp_path, monkeypatch, *flags):
        asked = []
        (tmp_path / 'rows').mkdir()
        for d in ('2021-06-30', '2021-12-31', '2022-06-30'):
            _frame().to_parquet(tmp_path / 'rows' / f'{d}.parquet')
        monkeypatch.setattr(hb, 'forward_returns',
                            lambda p, t, d, h, *_: asked.append((d, h)))
        hb.main(['report', '--out', str(tmp_path), *flags])
        return asked

    def test_explore_never_reads_into_the_holdout(self, tmp_path, monkeypatch):
        asked = self._run(tmp_path, monkeypatch)
        assert ('2021-06-30', 90) in asked
        assert not [x for x in asked if x[0] >= hb.HOLDOUT_START]
        assert ('2021-12-31', 30) not in asked and ('2021-06-30', 365) not in asked
        assert not (tmp_path / 'meta.json').exists()

    def test_a_holdout_read_is_logged(self, tmp_path, monkeypatch):
        asked = self._run(tmp_path, monkeypatch, '--holdout', '--gates', 'Growth')
        assert {d for d, _h in asked} == {'2022-06-30'}
        import json
        meta = json.loads((tmp_path / 'meta.json').read_text(encoding='utf-8'))
        assert meta['holdout_reads'][0]['gates'] == 'Growth'


class TestDepartures:
    """Companies that left the exchange, measured through the day they did."""

    @pytest.fixture
    def stores(self, tmp_path, monkeypatch):
        monkeypatch.setattr(hb, 'MIN_ROWS', 1)
        live, gone = tmp_path / 'live', tmp_path / 'gone'
        (gone / 'prices').mkdir(parents=True)
        live.mkdir()
        idx = pd.bdate_range('2017-06-01', '2017-12-29', name='Date')

        def write(folder, name, close):
            pd.DataFrame({'Close': close}, index=idx[:len(close)]).to_parquet(folder / f'{name}.parquet')
        rise = list(np.linspace(100, 110, len(idx)))
        for folder in (live, gone / 'prices'):
            write(folder, 'SPY', rise)
        write(live, 'LIVE', rise)
        for k in ('BUST', 'STUB', 'DEAL'):
            write(gone / 'prices', k, list(np.linspace(10, 9, 40)))

        def rec(key, kind, haircut=None):
            return {'key': key, 'last_date': idx[39].date().isoformat(), 'kind': kind,
                    'delist_return': haircut}
        return str(live), str(gone), {'BUST': rec('BUST', 'performance'), 'DEAL': rec('DEAL', 'merger'),
                                      'STUB': rec('STUB', 'performance', -0.9)}

    def test_returns_by_reason(self, stores):
        live, gone, dep = stores
        r = hb.forward_returns(live, ['LIVE', 'BUST', 'STUB', 'DEAL'], '2017-06-30', 90, dep, gone)
        assert r['BUST'] / r['DEAL'] > 1 and r['DEAL'] > -0.1      # to the last price, then SPY
        assert (1 + r['BUST']) / (1 + r['DEAL']) == pytest.approx(0.7)
        assert (1 + r['STUB']) / (1 + r['DEAL']) == pytest.approx(0.1)

    def test_still_trading_at_the_end_of_the_window(self, stores):
        live, gone, dep = stores
        r = hb.forward_returns(live, ['LIVE', 'BUST'], '2017-06-05', 30, dep, gone)
        assert -0.1 < r['BUST'] < 0

    def test_without_departures_nothing_changes(self, stores):
        live, _, _ = stores
        assert list(hb.forward_returns(live, ['LIVE', 'BUST'], '2017-06-30', 90).index) == ['LIVE']


def test_a_build_is_read_only_in_the_mode_it_was_made(tmp_path):
    (tmp_path / 'rows').mkdir()
    hb.check_universe(str(tmp_path), None)      # nothing built yet
    pd.DataFrame({'ticker': ['KO', 'CIK0000000001-20150101']}).to_parquet(
        tmp_path / 'rows' / '2014-01-31.parquet')
    hb.check_universe(str(tmp_path), 'output/delisted')
    with pytest.raises(SystemExit, match='pass it again'):
        hb.check_universe(str(tmp_path), None)
