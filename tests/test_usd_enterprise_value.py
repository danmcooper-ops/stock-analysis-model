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


def test_foreign_ev_ebitda_is_the_dollar_ev_over_dollar_ebitda():
    # RELX on 2026-12-21: yfinance's ratio read 91x on its own EV.
    r = {'ticker': 'RELX', 'currency_financial': 'GBP', 'mcap': 72.0e9,
         'net_debt': 9.1e9, 'enterprise_value': 296.9e9, 'ev_ebitda': 91.07,
         'ebitda': 4.0e9}
    apply_usd_enterprise_value([r])
    assert r['ev_ebitda'] == round(81.1e9 / 4.0e9, 3)
    assert r['_ev_ebitda_reported'] == 91.07
    apply_usd_enterprise_value([r])                       # idempotent
    assert r['_ev_ebitda_reported'] == 91.07 and r['ev_ebitda'] == round(81.1e9 / 4.0e9, 3)


def test_foreign_ev_ebitda_none_without_positive_ebitda_or_ev():
    rows = [{'currency_financial': 'EUR', 'mcap': 10.0, 'net_debt': 1.0, 'ev_ebitda': 8.0, 'ebitda': -2.0},
            {'currency_financial': 'EUR', 'mcap': 10.0, 'net_debt': 1.0, 'ev_ebitda': 8.0},
            {'currency_financial': 'EUR', 'mcap': None, 'net_debt': 1.0, 'ev_ebitda': 8.0, 'ebitda': 2.0}]
    apply_usd_enterprise_value(rows)
    assert [r['ev_ebitda'] for r in rows] == [None, None, None]


def test_dollar_filer_keeps_the_reported_ev_ebitda():
    r = {'currency_financial': 'USD', 'mcap': 100e9, 'net_debt': 40e9,
         'enterprise_value': 150e9, 'ev_ebitda': 12.5, 'ebitda': 10e9}
    apply_usd_enterprise_value([r])
    assert r['ev_ebitda'] == 12.5 and '_ev_ebitda_reported' not in r


def test_foreign_lender_gets_no_ev_ebitda():
    # A bank's EBITDA means nothing; yfinance gives US banks none either.
    bank = {'currency_financial': 'INR', 'sector': 'Financial Services',
            'industry': 'Banks - Regional', 'mcap': 100.0, 'net_debt': 20.0,
            'ev_ebitda': None, 'ebitda': 0.3}
    lender_flag = {'currency_financial': 'EUR', 'sector': 'Financial Services',
                   'industry': 'Insurance - Diversified', 'epv_bridge': 'equity',
                   'mcap': 100.0, 'net_debt': 20.0, 'ebitda': 5.0}
    insurer = {'currency_financial': 'EUR', 'sector': 'Financial Services',
               'industry': 'Insurance - Diversified', 'epv_bridge': 'enterprise',
               'mcap': 100.0, 'net_debt': 20.0, 'ebitda': 6.0}
    apply_usd_enterprise_value([bank, lender_flag, insurer])
    assert bank['ev_ebitda'] is None and lender_flag['ev_ebitda'] is None
    assert bank['enterprise_value'] == 120.0          # EV itself is still set
    assert insurer['ev_ebitda'] == 20.0


def test_non_us_dollar_reporter_takes_its_own_ev():
    # BUD on 2026-12-21: dollar statements, yfinance EV 955B vs 148B market cap.
    from scripts.analyze_stock import needs_own_enterprise_value
    r = {'ticker': 'BUD', 'currency_financial': 'USD', 'country': 'Belgium',
         'mcap': 147.8e9, 'net_debt': 61.4e9, 'enterprise_value': 955.0e9,
         'ev_ebitda': 47.13, 'ebitda': 21.0e9}
    assert needs_own_enterprise_value(r)
    apply_usd_enterprise_value([r])
    assert r['enterprise_value'] == 147.8e9 + 61.4e9
    assert r['_ev_reported'] == 955.0e9 and r['_ev_ebitda_reported'] == 47.13
    assert r['ev_ebitda'] == round((147.8e9 + 61.4e9) / 21.0e9, 3)


def test_us_and_unknown_country_dollar_filers_keep_yfinance():
    from scripts.analyze_stock import needs_own_enterprise_value
    us = {'currency_financial': 'USD', 'country': 'United States'}
    unknown = {'currency_financial': 'USD', 'country': None}
    assert not needs_own_enterprise_value(us) and not needs_own_enterprise_value(unknown)
    assert needs_own_enterprise_value({'currency_financial': 'EUR', 'country': 'United States'})
