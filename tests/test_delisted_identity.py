"""scripts/delisted_identity.py: who left, under which ticker, and why."""
import pytest

from scripts import delisted_identity as di


def _f(form, day, items='', doc=''):
    return {'form': form, 'date': day, 'items': items, 'doc': doc}


def _sec(symbol, name, first, last, cusip='X', months=12, price=5.0):
    return dict(symbol=symbol, name=name, first=first, last=last, cusip=cusip,
                months=months, price=price)


def _match(rec, *secs):
    return di.match_security(rec, *di.index_securities(list(secs)))


BBBY = {'cik': '0000886158', 'name': '20230930-DK-Butterfly-1, Inc.', 'sic': '5700',
        'former': ['BED BATH & BEYOND INC'],
        'filings': [_f('10-K', '2021-04-22', doc='bbby-20210227.htm'),
                    _f('10-K', '2023-06-14', doc='bbby-20230225.htm'),
                    _f('8-K', '2023-04-24', '1.01,1.03'), _f('25-NSE', '2023-07-10')]}


def test_renamed_shell_matches_on_former_name():
    s, how = _match(BBBY, _sec('BBBY', 'BED BATH & BEYOND INC', '20090701', '20230502'))
    assert (s['symbol'], how) == ('BBBY', 'name+ticker')


def test_reused_ticker_is_not_matched():
    """Another company later trades as BBBY: same symbol, wrong name."""
    assert _match(BBBY, _sec('BBBY', 'OVERSTOCK COM INC', '20230801', '20261101')) == (None, '')


def test_same_name_outside_its_life_is_not_matched():
    rec = {**BBBY, 'filings': [_f('10-K', '2012-04-01')]}
    assert _match(rec, _sec('BBBY', 'BED BATH & BEYOND INC', '20200101', '20230502'))[0] is None


def test_truncated_names_match_and_short_ones_do_not():
    k = di.name_key
    assert di.names_match(k('Ace Convergence Acquisition Corp.'), k('ACE CONVERGENCE ACQUISITION CO'))
    assert not di.names_match(k('Ace Inc'), k('ACE CONVERGENCE ACQUISITION CO'))


def test_warrants_and_preferred_are_left_out():
    import pandas as pd
    df = pd.DataFrame([('C1', 'ABC', '202001', '20200110', 9.0, 'ABC CORP COM'),
                       ('C2', 'ABCW', '202001', '20200110', 1.0, 'ABC CORP WT EXP'),
                       ('C3', 'ABCP', '202001', '20200110', 25.0, 'ABC CORP 6% PFD')],
                      columns=['cusip', 'symbol', 'month', 'day', 'price', 'name'])
    assert [s['symbol'] for s in di.securities(df)] == ['ABC']


@pytest.mark.parametrize('filings,left,want', [
    (BBBY['filings'], '2023-07-10', 'bankrupt'),
    ([_f('8-K', '2023-10-13', '2.01,3.01,5.01')], '2023-10-13', 'acquired'),
    ([_f('DEFM14A', '2022-07-26')], '2022-10-28', 'acquired'),
    # A purchase the company made itself is not its own sale.
    ([_f('8-K', '2016-02-29', '2.01,9.01')], '2016-03-10', 'other'),
    # A bankruptcy it came out of years earlier is not why it left.
    ([_f('8-K', '2010-01-05', '1.03')], '2016-03-10', 'other'),
    ([_f('10-K', '2012-03-01')], '', 'unknown')])
def test_reason(filings, left, want):
    assert di.reason_for(filings, left)[0] == want


def test_a_bond_delisting_is_not_the_exit():
    f = [_f('25-NSE', '2017-12-22'), _f('25-NSE', '2023-05-02')]
    assert di.exit_date(f, '2023-03-27')[0] == '2023-05-02'
    assert di.exit_date(f, '2017-12-01')[0] == '2017-12-22'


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
