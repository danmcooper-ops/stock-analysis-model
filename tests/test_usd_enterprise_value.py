"""apply_usd_enterprise_value: a foreign filer's EV in dollars."""
from scripts.analyze_stock import apply_usd_enterprise_value


def test_foreign_filer_takes_market_cap_plus_net_debt():
    # KEP on 2026-12-18: yfinance's EV in won, mcap and net debt in dollars.
    r = {'ticker': 'KEP', 'currency_financial': 'KRW', 'mcap': 12.5e9,
         'net_debt': 4.3e9, 'enterprise_value': 1.294e14}
    apply_usd_enterprise_value([r])
    assert r['enterprise_value'] == 12.5e9 + 4.3e9
    assert r['_ev_reported'] == 1.294e14


def test_dollar_filer_keeps_the_reported_value():
    r = {'ticker': 'HCA', 'currency_financial': 'USD', 'mcap': 100e9,
         'net_debt': 40e9, 'enterprise_value': 150e9}
    apply_usd_enterprise_value([r])
    assert r['enterprise_value'] == 150e9 and '_ev_reported' not in r
    r = {'ticker': 'X', 'mcap': 1.0, 'net_debt': 0.0, 'enterprise_value': 2.0}   # no currency: dollars
    apply_usd_enterprise_value([r])
    assert r['enterprise_value'] == 2.0


def test_foreign_filer_without_both_figures_gets_none_not_local_currency():
    rows = [{'currency_financial': 'ARS', 'mcap': None, 'net_debt': 1.0, 'enterprise_value': 9e12},
            {'currency_financial': 'EUR', 'mcap': 5.0, 'net_debt': None, 'enterprise_value': 3e13},
            {'currency_financial': 'JPY', 'mcap': 5.0, 'net_debt': -6.0, 'enterprise_value': 1e12}]
    apply_usd_enterprise_value(rows)
    assert [r['enterprise_value'] for r in rows] == [None, None, None]


def test_second_pass_uses_a_recovered_market_cap_and_keeps_the_original():
    r = {'currency_financial': 'TWD', 'mcap': None, 'net_debt': -10.0, 'enterprise_value': 1.18e13}
    apply_usd_enterprise_value([r])
    assert r['enterprise_value'] is None
    r['mcap'] = 100.0          # the market-cap guard recovers it
    apply_usd_enterprise_value([r])
    assert r['enterprise_value'] == 90.0 and r['_ev_reported'] == 1.18e13
