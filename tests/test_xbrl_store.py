"""The line-item store (data/xbrl_store.py): reading rules, quarters,
vintages, combined items and checks."""
import os

import pytest

from data import xbrl_store as X

FIX = os.path.join(os.path.dirname(__file__), 'fixtures', 'xbrl')


def _e(val, end, filed, accn, start=None, form='10-K', fy=None, fp='FY'):
    e = {'val': val, 'end': end, 'filed': filed, 'accn': accn, 'form': form,
         'fy': fy if fy is not None else int(end[:4]), 'fp': fp}
    if start:
        e['start'] = start
    return e


def _blob(gaap):
    return {'entityName': 'Test Co', 'facts': {'us-gaap': {
        tag: {'units': {unit: entries}} for tag, (unit, entries) in gaap.items()}}}


def _items(blob, cik=1):
    _f, items, _c, _co = X.process(blob, cik)
    return {(r['item'], r['fiscal_year'], r['fp']): r for r in items}


def _year(val_fy, q=None, ytd=None, start='2021-01-01', end='2021-12-31',
          filed='2022-02-20', accn='a-1'):
    """Revenue entries for calendar 2021: FY plus optional 3M and YTD."""
    out = [_e(val_fy, end, filed, accn, start=start)]
    q_ends = ('2021-03-31', '2021-06-30', '2021-09-30')
    q_starts = ('2021-01-01', '2021-04-01', '2021-07-01')
    for i, v in enumerate(q or []):
        out.append(_e(v, q_ends[i], f'2021-{4 + 3 * i:02d}-30', f'q-{i}',
                      start=q_starts[i], form='10-Q', fp=f'Q{i + 1}'))
    for months, v in (ytd or {}).items():
        out.append(_e(v, q_ends[months // 3 - 1], '2021-10-30', f'ytd-{months}',
                      start=start, form='10-Q', fp=f'Q{months // 3}'))
    return out


def test_quarters_derived_from_year_to_date():
    # Q1 3-month; Q2 and Q3 only year to date; Q4 = FY − 9M.
    blob = _blob({'NetCashProvidedByUsedInOperatingActivities':
                  ('USD', _year(100, q=[10], ytd={6: 30, 9: 55}))})
    it = _items(blob)
    got = {fp: (it[('operating_cash_flow', 2021, fp)]['value'],
                it[('operating_cash_flow', 2021, fp)]['derived'])
           for fp in ('Q1', 'Q2', 'Q3', 'Q4', 'FY')}
    assert got == {'Q1': (10, False), 'Q2': (20, True), 'Q3': (25, True),
                   'Q4': (45, True), 'FY': (100, False)}


def test_reported_quarters_kept_and_q4_derived():
    blob = _blob({'Revenues': ('USD', _year(100, q=[20, 25, 30]))})
    it = _items(blob)
    assert [it[('revenue', 2021, f'Q{i}')]['value'] for i in (1, 2, 3, 4)] == [20, 25, 30, 25]
    assert it[('revenue', 2021, 'Q4')]['derived'] and not it[('revenue', 2021, 'Q2')]['derived']


def test_restatement_keeps_first_and_latest():
    entries = _year(100) + [_e(90, '2021-12-31', '2023-02-20', 'a-3',
                               start='2021-01-01', fy=2023)]
    it = _items(_blob({'Revenues': ('USD', entries)}))
    r = it[('revenue', 2021, 'FY')]
    assert (r['value'], r['first_value'], r['restated']) == (90, 100, True)
    assert str(r['first_filed']) == '2022-02-20' and str(r['last_filed']) == '2023-02-20'


def test_fiscal_year_label_from_first_filing_not_comparative():
    # A January year end: FY2021 runs Feb 2021 – Jan 2022; next year's 10-K
    # repeats it with fy 2022. The label stays 2021.
    entries = [
        _e(100, '2022-01-29', '2022-03-20', 'k-1', start='2021-01-31', fy=2021),
        _e(100, '2022-01-29', '2023-03-20', 'k-2', start='2021-01-31', fy=2022),
        _e(120, '2023-01-28', '2023-03-20', 'k-2', start='2022-01-30', fy=2022),
    ]
    it = _items(_blob({'NetIncomeLoss': ('USD', entries)}))
    assert it[('net_income', 2021, 'FY')]['value'] == 100
    assert it[('net_income', 2022, 'FY')]['value'] == 120


def test_first_tag_wins_and_fallback_only_fills_gaps():
    blob = _blob({
        'PaymentsToAcquirePropertyPlantAndEquipment': ('USD', _year(10)),
        'PaymentsForProceedsFromProductiveAssets': ('USD', _year(99) + [
            _e(7, '2020-12-31', '2021-02-20', 'b-1', start='2020-01-01')]),
        'NetIncomeLoss': ('USD', _year(5) + [
            _e(4, '2020-12-31', '2021-02-20', 'b-1', start='2020-01-01')]),
    })
    it = _items(blob)
    assert it[('capex', 2021, 'FY')]['value'] == 10          # primary tag
    assert it[('capex', 2020, 'FY')]['value'] == 7           # fallback fills a gap


def test_revenue_takes_the_total_over_a_slice():
    blob = _blob({'Revenues': ('USD', _year(0)),
                  'SalesRevenueNet': ('USD', _year(500))})
    assert _items(blob)[('revenue', 2021, 'FY')]['value'] == 500


def test_missing_is_never_zero_and_gap_flagged():
    entries = []
    for y, v in ((2019, 10), (2021, 12)):
        entries.append(_e(v, f'{y}-12-31', f'{y + 1}-02-20', f'r-{y}', start=f'{y}-01-01'))
    ni = [_e(1, f'{y}-12-31', f'{y + 1}-02-20', f'r-{y}', start=f'{y}-01-01')
          for y in (2019, 2020, 2021)]
    _f, items, checks, _co = X.process(_blob({'Revenues': ('USD', entries),
                                              'NetIncomeLoss': ('USD', ni)}), 1)
    assert not [r for r in items if r['item'] == 'revenue' and r['fiscal_year'] == 2020]
    assert {'cik': 1, 'fiscal_year': 2020, 'check': 'gap_revenue', 'status': 'fail',
            'miss': None} in checks


def test_balance_sheet_instants_and_combined_debt():
    end = '2021-12-31'
    blob = _blob({
        'NetIncomeLoss': ('USD', _year(5)),
        'Assets': ('USD', [_e(1000, end, '2022-02-20', 'a-1')]),
        'Liabilities': ('USD', [_e(600, end, '2022-02-20', 'a-1')]),
        'StockholdersEquity': ('USD', [_e(400, end, '2022-02-20', 'a-1')]),
        'LongTermDebtNoncurrent': ('USD', [_e(300, end, '2022-02-20', 'a-1')]),
        'LongTermDebtCurrent': ('USD', [_e(50, end, '2022-02-20', 'a-1')]),
    })
    _f, items, checks, _co = X.process(blob, 1)
    it = {(r['item'], r['fp']): r for r in items if r['fiscal_year'] == 2021}
    assert it[('total_assets', 'FY')]['value'] == 1000
    assert it[('total_debt', 'FY')]['value'] == 350 and it[('total_debt', 'FY')]['derived']
    bs = [c for c in checks if c['check'] == 'balance_sheet' and c['fiscal_year'] == 2021]
    assert bs[0]['status'] == 'pass'


def test_checks_catch_a_planted_error():
    end = '2021-12-31'
    blob = _blob({
        'Revenues': ('USD', _year(100)),
        'CostOfRevenue': ('USD', _year(60)),
        'GrossProfit': ('USD', _year(70)),                  # should be 40
        'Assets': ('USD', [_e(1000, end, '2022-02-20', 'a-1')]),
        'LiabilitiesAndStockholdersEquity': ('USD', [_e(900, end, '2022-02-20', 'a-1')]),
    })
    _f, _i, checks, _co = X.process(blob, 1)
    status = {c['check']: c['status'] for c in checks if c['fiscal_year'] == 2021}
    assert status['gross_profit'] == 'fail' and status['balance_sheet'] == 'fail'


def test_foreign_currency_kept_as_reported():
    blob = {'facts': {'ifrs-full': {
        'Revenue': {'units': {'EUR': _year(100)}},
        'ProfitLoss': {'units': {'EUR': _year(10)}}}}}
    facts, items, _c, co = X.process(blob, 1)
    assert co['currency'] == 'EUR' and co['template'] == 'ifrs'
    assert {r['unit'] for r in facts} == {'EUR'}


@pytest.mark.parametrize('name,cik,template', [
    ('aapl', 320193, 'industrial'), ('jpm', 19617, 'bank'), ('bbby', 886158, 'industrial')])
def test_real_filers(name, cik, template):
    blob = X.load_blob(os.path.join(FIX, f'{name}.json.gz'))
    facts, items, checks, co = X.process(blob, cik)
    assert co['template'] == template and co['first_fy'] == 2018
    it = {(r['item'], r['fiscal_year'], r['fp']): r['value'] for r in items}
    if name == 'aapl':
        # Apple FY2020 (to 2020-09-26): $274.5B; the quarters add up.
        assert it[('revenue', 2020, 'FY')] == 274_515_000_000
        assert sum(it[('revenue', 2020, f'Q{q}')] for q in (1, 2, 3, 4)) == 274_515_000_000
    if name == 'bbby':
        # Bed Bath & Beyond, a departure: its histories stop in FY2022.
        assert co['last_fy'] == 2022
    assert not [c for c in checks if c['check'] == 'quarters' and c['status'] == 'fail']


class _FX:
    """EUR at 1.10 average, 1.20 closing."""
    def avg_rate(self, ccy, start, end):
        return 1.10 if ccy == 'EUR' else None

    def rate(self, ccy, as_of):
        return 1.20 if ccy == 'EUR' else None


def _write_store(tmp_path, rows):
    import pyarrow.parquet as pq

    from scripts.build_xbrl_store import ITEM_SCHEMA, _table
    d = tmp_path / 'items' / 'bucket=00'
    d.mkdir(parents=True)
    pq.write_table(_table(rows, ITEM_SCHEMA), str(d / 'part.parquet'))
    return str(tmp_path)


def _row(cik, item, year, value, unit='USD'):
    from datetime import date
    return {'cik': cik, 'item': item, 'fiscal_year': year, 'fp': 'FY',
            'period_start': date(year, 1, 1), 'period_end': date(year, 12, 31),
            'value': value, 'first_value': value, 'first_filed': date(year + 1, 2, 1),
            'last_filed': date(year + 1, 2, 1), 'restated': False, 'source_tag': 't',
            'derived': False, 'unit': unit}


def test_screener_fields(tmp_path):
    rows = []
    for y in range(2010, 2026):
        rev = 100 * 1.1 ** (y - 2010) if y != 2018 else 50      # dip in 2018
        rows += [_row(1, 'revenue', y, rev), _row(1, 'operating_income', y, rev * 0.2),
                 _row(1, 'fcf', y, -5 if y == 2019 else 10),
                 _row(1, 'shares_outstanding', y, 1000 - 10 * (y - 2010))]
    rows += [_row(2, 'revenue', 2025, 100, 'EUR'), _row(2, 'cash', 2025, 10, 'EUR'),
             _row(2, 'net_income', 2025, 5, 'EUR')]
    got = X.screener_fields(_write_store(tmp_path, rows), [1, 2, 3], fx=_FX())
    a = got[1]
    assert a['st_fy'] == 2025 and a['st_years'] == 16
    assert a['st_rev_growth_yrs'] == 7           # 2019..2025: 2018 was the dip
    assert a['st_fcf_pos_yrs'] == 6 and a['st_first_fcf_pos'] == 2020
    assert a['st_shares_chg_10y'] == pytest.approx(850 / 950 - 1)
    assert a['st_rev_cagr_15y'] == pytest.approx(0.1)
    # Published once each, from the nightly: Total Debt, Shares Out, Margin Trend.
    assert not {'st_op_margin_chg_5y', 'st_shares', 'st_total_debt'} & set(a)
    b = got[2]
    assert b['st_revenue'] == pytest.approx(110) and b['st_cash'] == pytest.approx(12)
    assert 3 not in got


def test_attach_statements_matches_on_issuer_cik(tmp_path):
    from scripts.report_html import _attach_statements
    store = _write_store(tmp_path, [_row(320193, 'revenue', 2025, 416e9)])
    issuers = tmp_path / 'issuers.csv'
    issuers.write_text('ticker,cik,exchange,rank\nAAPL,320193,Nasdaq,0\n', encoding='utf-8')
    recs = [{'ticker': 'AAPL'}, {'ticker': 'ZZZZ'}]
    assert _attach_statements(recs, store, str(issuers)) == 1
    assert recs[0]['st_revenue'] == 416e9 and 'st_revenue' not in recs[1]


def test_ten_year_share_change_restates_splits(tmp_path):
    from datetime import date
    rows = [_row(5, 'shares_outstanding', 2015, 100), _row(5, 'shares_outstanding', 2025, 360),
            _row(5, 'revenue', 2025, 1)]
    store = _write_store(tmp_path, rows)
    # A 4:1 split in 2020: 100 then is 400 now, so 360 is a 10% shrink.
    got = X.screener_fields(store, [5], fx=_FX(), splits={5: [(date(2020, 8, 31), 4.0)]})
    assert got[5]['st_shares_chg_10y'] == pytest.approx(-0.10)
    # Without split data a 3.6x jump is left blank, not reported as dilution.
    assert 'st_shares_chg_10y' not in X.screener_fields(store, [5], fx=_FX())[5]
