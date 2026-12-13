"""scripts/delisted_identity.py: who left, under which ticker, and why."""
import pytest

from scripts import delisted_identity as di


def _f(form, day, items='', doc=''):
    return {'form': form, 'date': day, 'items': items, 'doc': doc}


def _sec(symbol, name, first, last, cusip='X', months=12, price=5.0):
    return dict(symbol=symbol, name=name, first=first, last=last, cusip=cusip,
                months=months, price=price)


def _rows(rec, *secs, listed=False):
    return di.identify({'sic': '', 'former': [], **rec}, *di.index_securities(list(secs)), listed)


BBBY = {'cik': '0000886158', 'name': '20230930-DK-Butterfly-1, Inc.', 'sic': '5700',
        'former': ['BED BATH & BEYOND INC'],
        'filings': [_f('10-K', '2021-04-22', doc='bbby-20210227.htm'),
                    _f('10-K', '2023-06-14', doc='bbby-20230225.htm'),
                    _f('8-K', '2023-04-24', '1.01,1.03'), _f('25-NSE', '2023-07-10')]}


def test_renamed_shell_matches_on_former_name():
    r, = _rows(BBBY, _sec('BBBY', 'BED BATH & BEYOND INC', '20090701', '20230502'))
    assert (r['ticker'], r['match'], r['reason']) == ('BBBY', 'name+ticker', 'bankrupt')


def test_reused_ticker_is_not_matched():
    """Another company later trades as BBBY: same symbol, wrong name."""
    r, = _rows(BBBY, _sec('BBBY', 'OVERSTOCK COM INC', '20230601', '20230801'))
    assert r['ticker'] == ''


def test_the_exchange_symbol_is_preferred_to_the_bankrupt_stub():
    r, = _rows({**BBBY, 'filings': [f for f in BBBY['filings'] if f['form'] != '10-K']},
               _sec('BBBY', 'BED BATH & BEYOND INC', '20090701', '20230502'),
               _sec('BBBYQ', 'BED BATH & BEYOND INC', '20230503', '20230928'))
    assert r['ticker'] == 'BBBY'


def test_a_subsidiary_does_not_take_its_living_parents_shares():
    rec = {'cik': '1', 'name': 'HERTZ CORP', 'filings': [_f('25', '2014-07-21')]}
    r, = _rows(rec, _sec('HTZ', 'HERTZ GLOBAL HLDGS INC', '20090701', '20261113'),
               _sec('HTZ', 'HERTZ CORP', '20090701', '20261113'))
    assert r['ticker'] == ''


def test_one_security_has_one_owner():
    s = _sec('PVA', 'PENN VIRGINIA CORP', '20090701', '20160115')
    f = [_f('25-NSE', '2016-01-20'), _f('10-K', '2015-03-01', doc='pva-20141231.htm')]
    rows = di.one_owner(_rows({'cik': '1', 'name': 'PENN VIRGINIA CORP', 'filings': f}, dict(s))
                        + _rows({'cik': '2', 'name': 'Penn Virginia Corp Holdings',
                                 'filings': f[:1]}, dict(s)))
    assert [r['ticker'] for r in rows] == ['PVA', '']


CHK = {'cik': '895126', 'name': 'EXPAND ENERGY Corp', 'former': ['CHESAPEAKE ENERGY CORP'],
       'filings': [_f('8-K', '2020-06-29', '1.03'), _f('8-K', '2020-07-10', '1.03'),
                   _f('25-NSE', '2020-07-13'), _f('10-K', '2026-02-20')]}


def test_a_bankrupt_company_that_came_back_is_still_a_departure():
    old = _sec('CHK', 'CHESAPEAKE ENERGY CORP COM', '20200430', '20200701', cusip='old')
    new = _sec('CHK', 'CHESAPEAKE ENERGY CORP COM', '20210226', '20241002', cusip='new')
    r, = _rows(CHK, old, new, listed=True)
    assert (r['cusip'], r['reason'], r['relisted']) == ('old', 'bankrupt', 1)


def test_a_listed_company_that_never_failed_has_no_departure():
    assert _rows({**CHK, 'filings': [_f('25-NSE', '2020-07-13')]},
                 _sec('CHK', 'CHESAPEAKE ENERGY CORP COM', '20200430', '20200701'), listed=True) == []


def test_bankruptcy_then_sale_are_two_departures():
    rec = {**CHK, 'filings': [*CHK['filings'], _f('8-K', '2024-10-01', '2.01,3.01,5.01'),
                              _f('25-NSE', '2024-10-01')]}
    rows = _rows(rec, _sec('CHK', 'CHESAPEAKE ENERGY CORP COM', '20200430', '20200701', cusip='old'),
                 _sec('CHK', 'CHESAPEAKE ENERGY CORP COM', '20210226', '20241002', cusip='new'))
    assert [(r['cusip'], r['reason']) for r in rows] == [('old', 'bankrupt'), ('new', 'acquired')]


def test_a_bond_delisting_is_not_the_exit():
    rec = {'cik': '1', 'name': 'ACME WIDGET CORP',
           'filings': [_f('25-NSE', '2020-03-02'), _f('25-NSE', '2023-05-02')]}
    r, = _rows(rec, _sec('ACME', 'ACME WIDGET CORP', '20090701', '20200227'))
    assert r['exit_date'] == '2020-03-02'


def test_abbreviated_names():
    k = di.name_key
    assert di.names_match(k('WHOLE FOODS MARKET INC'), k('WHOLE FOODS MKT INC'))
    assert di.names_match(k('WHITING PETROLEUM CORP'), k('WHITING PETE CORP COM NEW'))
    assert not di.names_match(k('AMERICAN EXPRESS CO'), k('AMERICAN EAGLE OUTFITTERS'))


def test_truncated_names_match_and_short_ones_do_not():
    k = di.name_key
    assert di.names_match(k('Ace Convergence Acquisition Corp.'), k('ACE CONVERGENCE ACQUISITION CO'))
    assert not di.names_match(k('Ace Inc'), k('ACE CONVERGENCE ACQUISITION CO'))


def test_warrants_and_preferred_are_left_out():
    import pandas as pd
    df = pd.DataFrame([('C1', 'ABC', '202001', '20200110', 9.0, 'ABC CORP COM'),
                       ('C2', 'ABCW', '202001', '20200110', 1.0, 'ABC CORP WT EXP'),
                       ('C3', 'ABCP', '202001', '20200110', 25.0, 'ABC CORP 6% PFD'),
                       ('C1', 'ABCZZZZ', '202002', '20200210', .01, 'ABC CORP COM')],
                      columns=['cusip', 'symbol', 'month', 'day', 'price', 'name'])
    assert [s['symbol'] for s in di.securities(df)] == ['ABC']


@pytest.mark.parametrize('filings,left,want', [
    (BBBY['filings'], '2023-07-10', 'bankrupt'),
    ([_f('8-K', '2023-10-13', '2.01,3.01,5.01')], '2023-10-13', 'acquired'),
    ([_f('DEFM14A', '2022-07-26')], '2022-10-28', 'acquired'),
    # Dynegy: out of bankruptcy in early 2017, bought by Vistra in 2018.
    ([_f('8-K', '2016-12-09', '1.03'), _f('8-K', '2018-04-09', '2.01,3.01,5.01')], '2018-04-09', 'acquired'),
    # Control passing to creditors under the plan is still a failure.
    ([_f('8-K', '2020-06-01', '1.03'), _f('8-K', '2020-07-01', '3.01,5.01')], '2020-07-01', 'bankrupt'),
    # A purchase the company made itself is not its own sale.
    ([_f('8-K', '2016-02-29', '2.01,9.01')], '2016-03-10', 'other'),
    # A bankruptcy it came out of years earlier is not why it left.
    ([_f('8-K', '2010-01-05', '1.03')], '2016-03-10', 'other'),
    ([_f('10-K', '2012-03-01')], '', 'unknown')])
def test_reason(filings, left, want):
    assert di.reason_for(filings, left)[0] == want


def test_fails_keep_the_last_price_of_the_month_and_skip_trailers():
    text = ('SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE\n'
            '20201215|C1|ABC|10|ABC CORP|5.00\n20201217|C1|ABC|10|ABC CORP|4.00\n'
            '20201218|C1|ABC|10|ABC CORP|.\nTrailer record count 3\n')
    assert di.read_fails(text) == {('C1', 'ABC', '202012'): ('20201217', 4.0, 'ABC CORP')}


def test_sectors():
    assert di.sector_for('6022') == 'Financial Services'
    assert di.sector_for('6798') == 'Real Estate'
    assert di.sector_for('2834') == 'Healthcare'
    assert di.sector_for('') == ''
