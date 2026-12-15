"""scripts/sec_prices.py: closes, splits and dividends from SEC files alone."""
import pandas as pd
import pytest

from scripts import sec_prices as sp

DAYS = pd.bdate_range('2019-12-31', periods=120)


def _facts(counts=(), dividends=()):
    return {'facts': {
        'dei': {'EntityCommonStockSharesOutstanding': {'units': {'shares': [
            {'end': e, 'val': v, 'filed': f} for e, v, f in counts]}}},
        'us-gaap': {'CommonStockDividendsPerShareDeclared': {'units': {'USD/shares': [
            {'start': a, 'end': b, 'val': v, 'filed': f} for a, b, v, f in dividends]}}}}}


def _raw(prices):
    """Prices stamped with the settlement day after the close."""
    return pd.Series(prices, index=DAYS[1:len(prices) + 1], dtype=float)


TWO_FOR_ONE = [('2020-01-15', 100, '2020-02-01'), ('2020-04-15', 200, '2020-05-01')]


def test_price_belongs_to_the_session_before_settlement():
    df = sp.build_series(_raw([10, 11, 12]), _facts(), DAYS)
    assert list(df.index) == list(DAYS[:3])


def test_a_split_the_share_count_confirms_is_adjusted():
    df = sp.build_series(_raw([100.0] * 50 + [50.0] * 50), _facts(TWO_FOR_ONE), DAYS)
    assert df['Stock Splits'].iloc[50] == 2.0
    assert df['Close'].iloc[0] == pytest.approx(50.0)


def test_a_crash_the_share_count_does_not_confirm_is_a_loss():
    flat = [('2020-01-15', 100, '2020-02-01'), ('2020-04-15', 101, '2020-05-01')]
    df = sp.build_series(_raw([100.0] * 50 + [50.0] * 50), _facts(flat), DAYS)
    assert df['Stock Splits'].sum() == 0
    assert df['Close'].iloc[0] == pytest.approx(100.0)


def test_without_counts_a_crash_is_still_a_loss_unless_the_cusip_changed():
    raw = _raw([1.0] * 50 + [10.0] * 50)
    assert sp.build_series(raw, _facts(), DAYS)['Stock Splits'].sum() == 0
    df = sp.build_series(raw, _facts(), DAYS, [raw.index[50]])
    assert df['Stock Splits'].max() == pytest.approx(0.1)


def test_dividend_lowers_earlier_closes_as_yahoo_does():
    div = [('2020-01-01', '2020-03-31', 1.0, '2020-05-01')]
    df = sp.build_series(_raw([100.0] * 100), _facts(dividends=div), DAYS)
    assert df['Dividends'].sum() == 1.0
    assert df['Close'].iloc[0] == pytest.approx(99.0)
    assert df['Close'].iloc[-1] == 100.0


def test_the_backtest_recovers_the_traded_price():
    """raw_closes undoes the adjustment, as it does for a Yahoo file."""
    from scripts.valuation_backtest import raw_closes
    div = [('2020-01-01', '2020-03-31', 1.0, '2020-05-01')]
    df = sp.build_series(_raw([100.0] * 100), _facts(dividends=div), DAYS)
    assert raw_closes(df).iloc[0] == pytest.approx(100.0)


def test_a_single_bad_print_is_dropped():
    assert len(sp.build_series(_raw([10, 10, 95, 10, 10]), _facts(), DAYS)) == 4


def test_fourth_quarter_dividend_comes_from_the_year():
    q = [('2020-01-01', '2020-03-31', .1, 'a'), ('2020-04-01', '2020-06-30', .1, 'b'),
         ('2020-07-01', '2020-09-30', .1, 'c'), ('2020-01-01', '2020-12-31', .5, 'd')]
    assert sp.filed_dividends(_facts(dividends=q)).iloc[-1] == pytest.approx(0.2)


def test_an_annual_total_alone_is_spread_over_the_year():
    d = sp.filed_dividends(_facts(dividends=[('2020-01-01', '2020-12-31', .8, 'a')]))
    assert len(d) == 4 and d.sum() == pytest.approx(0.8)


def test_cash_paid_stands_in_when_nothing_per_share_is_filed():
    f = _facts()
    year = {'start': '2020-01-01', 'end': '2020-12-31', 'filed': 'a'}
    f['facts']['us-gaap'] = {
        'PaymentsOfDividends': {'units': {'USD': [{**year, 'val': 200.0}]}},
        'WeightedAverageNumberOfSharesOutstandingBasic': {'units': {'shares': [{**year, 'val': 100.0}]}}}
    assert sp.filed_dividends(f).sum() == pytest.approx(2.0)


def test_a_jump_up_without_a_new_cusip_is_not_a_reverse_split():
    """Whiting in 2020: the price jumped, and the exchange of shares in
    bankruptcy moved the count by a split-like ratio."""
    counts = [('2020-01-15', 100, '2020-02-01'), ('2020-04-15', 40, '2020-05-01')]
    df = sp.build_series(_raw([1.0] * 50 + [2.5] * 50), _facts(counts), DAYS)
    assert df['Stock Splits'].sum() == 0


def test_chain_stops_at_an_earlier_departure():
    def sec(cusip, first, last):
        return {'cusip': cusip, 'symbol': 'CHK', 'months': 9, 'first_day': pd.Timestamp(first),
                'last_day': pd.Timestamp(last)}
    old, mid, new = (sec('a', '2009-07-01', '2020-04-15'), sec('b', '2020-04-30', '2020-07-01'),
                     sec('c', '2020-07-20', '2024-10-02'))
    cands = [(1, s) for s in (old, mid, new)]
    assert [s['cusip'] for s in sp.chain(mid, cands)] == ['a', 'b']
    assert [s['cusip'] for s in sp.chain(new, cands, pd.Timestamp('2020-07-13'))] == ['c']


def test_gaps_are_filled_for_a_week_and_no_longer():
    df = sp.build_series(_raw([10.0] * 5), _facts(), DAYS)
    out = sp.fill_sessions(df, DAYS, DAYS[40])
    assert len(out) == 5 + sp.FILL_SESSIONS


def test_delisting_return_uses_the_first_price_off_the_exchange():
    raw = pd.Series([2.0, 1.0], index=DAYS[:2])
    assert sp.delisting_return(raw, pd.Series([.4, .1], index=DAYS[5:7])) == pytest.approx(-.6)
    assert sp.delisting_return(raw, pd.Series([.4], index=DAYS[90:91])) is None


def test_a_dividend_filed_in_the_wrong_units_is_ignored():
    div = [('2020-01-01', '2020-03-31', 4000.0, '2020-05-01')]
    df = sp.build_series(_raw([10.0] * 100), _facts(dividends=div), DAYS)
    assert df['Dividends'].sum() == 0 and df['Close'].iloc[0] == 10.0


def test_cents_before_the_shares_traded_are_dropped():
    df = sp.build_series(_raw([50.0] * 10 + [.01] * 5 + [36.0] * 30), _facts(), DAYS)
    assert len(df) == 30 and df['Close'].min() == 36.0


def test_a_large_reverse_split_keeps_its_history():
    raw = _raw([1.0] * 50 + [30.0] * 50)
    df = sp.build_series(raw, _facts(), DAYS, [raw.index[50]])
    assert len(df) == 100 and df['Close'].iloc[0] == pytest.approx(30.0)


def _paid_out(per_share, price_after=1.0):
    d = DAYS[49].date().isoformat()
    facts = _facts(dividends=[(d, d, per_share, '2020-05-01')])
    return sp.build_series(_raw([17.0] * 50 + [price_after] * 50), facts, DAYS)


def test_a_drop_that_matches_a_filed_payout_is_no_loss():
    """HLSS: $17.18 to $0.67 the day it paid $16.61."""
    df = _paid_out(16.0)
    assert df['Dividends'].sum() == 16.0
    assert df['Close'].iloc[0] == pytest.approx(df['Close'].iloc[-1], rel=.01)


def test_a_drop_the_payout_does_not_explain_stays_a_loss():
    df = _paid_out(9.0)
    assert 16.0 not in set(df['Dividends'])
    assert df['Close'].iloc[0] > 5.0


def test_a_payout_is_counted_once():
    d = DAYS[49].date().isoformat()
    facts = _facts(dividends=[(d, d, 6.0, 'a'), ('2020-01-01', '2020-03-31', 6.0, 'b'),
                              ('2020-01-01', '2020-12-31', 6.0, 'c')])
    df = sp.build_series(_raw([17.0] * 50 + [11.0] * 69), facts, DAYS)
    assert df['Dividends'].sum() == 6.0


def test_cash_paid_over_the_share_count_is_a_payout_too():
    day = DAYS[49].date().isoformat()
    facts = _facts(counts=[('2020-01-15', 10, '2020-02-01'), ('2020-04-15', 10, '2020-05-01')])
    facts['facts']['us-gaap'] = {'PaymentsOfCapitalDistribution': {'units': {'USD': [
        {'start': day, 'end': day, 'val': 160.0, 'filed': 'a'}]}}}
    df = sp.build_series(_raw([17.0] * 50 + [1.0] * 50), facts, DAYS)
    assert df['Dividends'].sum() == pytest.approx(16.0)


def test_an_acquired_companys_final_cents_are_dropped():
    raw = pd.Series([7.7, 7.7, .05], index=DAYS[:3])
    assert list(sp.drop_last_cents(raw)) == [7.7, 7.7]
    assert len(sp.drop_last_cents(raw.iloc[:2])) == 2


def test_a_crash_the_size_of_a_years_regular_payments_is_a_loss():
    """March 2020: Noble Midstream fell by about what it had paid in a year."""
    q = [(f'{y}-01-01', f'{y}-12-31', 4.0, 'a') for y in (2018, 2019, 2020)]
    prices = _raw([8.0] * 50 + [4.0] * 50)
    assert sp.find_payouts(prices, _facts(dividends=q), {}) == {}
    assert len(sp.find_payouts(prices, _facts(dividends=q[2:]), {})) == 1
    q = [('2020-01-01', '2020-12-31', 4.0, 'a'), ('2020-01-01', '2020-03-31', 1.0, 'b')]
    assert sp.find_payouts(prices, _facts(dividends=q), {}) == {}


def test_only_the_same_payout_is_dropped():
    """Loral paid $13.60 in April 2012 and $29 in December."""
    assert sp._same_payout(60, 1.05) and sp._same_payout(300, .25)
    assert not sp._same_payout(240, 13.6 / 29.15) and not sp._same_payout(365, 1.0)
