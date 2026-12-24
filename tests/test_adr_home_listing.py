"""OTC ADRs checked against their home listing (data/yfinance_client)."""
import json
import os

import pytest

from data.yfinance_client import (HOME_MCAP_TOLERANCE, HOME_RATIO_TOLERANCE, _apply_home_listing,
                                  _load_home_listings, _usd_per_unit)

EUR = 1.07          # dollars per euro in these tests
LISTINGS = {'SYNSY': {'home': 'SYENS.BR', 'financial_currency': 'EUR'},
            'NEXHY': {'home': '9147.T', 'financial_currency': 'JPY'},
            'VOD': {'home': 'VOD.L', 'financial_currency': 'EUR'}}


def _rate(ccy):
    return {'EUR': EUR, 'JPY': 0.0066, 'GBP': 1.27}.get(ccy)


def _apply(ticker, info, home):
    return _apply_home_listing(ticker, info, listings=LISTINGS,
                               home_quote=lambda sym: home, rate=_rate)


def test_an_adr_priced_on_the_ordinary_count_takes_the_home_value():
    # SYNSY on 2026-12-23: Yahoo's $0.91B is 102M ordinary shares x the ADR price.
    info = {'marketCap': 0.911e9, 'sharesOutstanding': 101.97e6, 'currentPrice': 8.935,
            'financialCurrency': 'EUR'}
    changed = _apply('SYNSY', info, (8.2e9, 'EUR', 8.935 / 0.1 / EUR))
    assert changed == ['marketCap_home']
    assert info['marketCap'] == pytest.approx(8.2e9 * EUR)
    assert info['sharesOutstanding'] == pytest.approx(8.2e9 * EUR / 8.935)   # in ADRs
    assert info['marketCap_reported'] == 0.911e9
    assert info['sharesOutstanding_reported'] == 101.97e6
    assert info['_home_listing'] == 'SYENS.BR'


def test_an_adr_that_agrees_with_home_is_left_alone():
    info = {'marketCap': 37.5e9, 'sharesOutstanding': 2.317e9, 'currentPrice': 16.19,
            'financialCurrency': 'EUR'}
    # Home in pence: 23.2B shares x 127p.
    assert _apply('VOD', info, (23.2e9 * 127, 'GBp', 127.5)) == []
    assert info['marketCap'] == 37.5e9 and 'marketCap_reported' not in info


def test_the_tolerance_is_symmetric():
    home_usd = 10e9
    for factor, moved in ((HOME_MCAP_TOLERANCE * 0.99, False), (HOME_MCAP_TOLERANCE * 1.01, True),
                          (1 / (HOME_MCAP_TOLERANCE * 1.01), True)):
        info = {'marketCap': home_usd * factor, 'currentPrice': 10.0, 'financialCurrency': 'EUR'}
        assert bool(_apply('SYNSY', info, (home_usd / EUR, 'EUR', 10.0 / EUR))) is moved


def test_a_missing_statement_currency_comes_from_the_file():
    # NEXHY: Yahoo gives no financialCurrency, so its yen statements read as dollars.
    info = {'marketCap': 8.39e9, 'currentPrice': 36.0}
    changed = _apply('NEXHY', info, (8.39e9 / 0.0066, 'JPY', 36.0 / 0.0066))
    assert changed == ['financialCurrency_home'] and info['financialCurrency'] == 'JPY'
    info = {'marketCap': 8.39e9, 'currentPrice': 36.0, 'financialCurrency': 'USD'}
    assert _apply('NEXHY', info, (8.39e9 / 0.0066, 'JPY', 36.0 / 0.0066)) == []     # Yahoo's own stands


def test_unmapped_failed_or_unpriced_rows_are_untouched():
    info = {'marketCap': 1.0, 'currentPrice': 1.0}
    assert _apply('AAPL', info, (1e12, 'USD', 1.0)) == []

    def boom(sym):
        raise RuntimeError('throttled')
    info = {'marketCap': 0.9e9, 'currentPrice': 8.9, 'financialCurrency': 'EUR'}
    assert _apply_home_listing('SYNSY', info, listings=LISTINGS, home_quote=boom, rate=_rate) == []
    assert _apply('SYNSY', info, (None, 'EUR', 80.0)) == []
    assert _apply('SYNSY', {'marketCap': 0.9e9, 'financialCurrency': 'EUR'}, (8e9, 'EUR', 80.0)) == []
    assert info['marketCap'] == 0.9e9


def test_an_adr_quote_off_its_home_price_is_left_as_reported():
    # FRLCY on 2026-12-23: $20.69 against A$0.045 at home, no standard ratio.
    listings = {'FRLCY': {'home': 'FLN.AX', 'financial_currency': 'AUD'}}
    info = {'marketCap': 9.33e9, 'sharesOutstanding': 451e6, 'currentPrice': 20.69,
            'financialCurrency': 'AUD'}
    changed = _apply_home_listing('FRLCY', info, listings=listings,
                                  home_quote=lambda s: (0.047e9, 'AUD', 0.0456), rate=lambda c: 0.66)
    assert changed == ['marketCap_home_price_off'] and info['marketCap'] == 9.33e9
    # Within the tolerance of a standard ratio (4x, an 8% premium) it moves.
    info = {'marketCap': 4.4e9, 'currentPrice': 4 * 1.08 * 1.0, 'financialCurrency': 'EUR'}
    assert _apply('SYNSY', info, (1.1e9 / EUR, 'EUR', 1.0 / EUR)) == ['marketCap_home']
    assert HOME_RATIO_TOLERANCE >= 0.08


def test_minor_units_and_dollars():
    assert _usd_per_unit('GBp', _rate) == pytest.approx(1.27 / 100)
    assert _usd_per_unit('USD', _rate) == 1.0
    assert _usd_per_unit('XYZ', _rate) is None


def test_the_shipped_file_is_well_formed():
    raw = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'data',
                                      'adr_home_listings.json'), encoding='utf-8'))
    assert raw['_doc']
    listings = _load_home_listings()
    assert len(listings) == len(raw) - 1 >= 100
    for adr, e in listings.items():
        assert adr.isupper() and e['home'] and e['home'] != adr
        assert not e['home'].endswith(('.F', '.SG', '.MU', '.DU', '.BE', '.HM'))   # primary lines
    assert listings['SYNSY']['home'] == 'SYENS.BR'
    assert listings['NEXHY'] == {'home': '9147.T', 'financial_currency': 'JPY'}
