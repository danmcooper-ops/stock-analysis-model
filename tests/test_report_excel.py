"""The workbook's Profit Pool sheet reads market structure off the industry."""
from openpyxl import load_workbook

from scripts.report_excel import build_excel


def test_market_structure_is_judged_on_the_industry(tmp_path):
    def row(ticker, mult, ind_hhi):
        return {'ticker': ticker, 'sector': 'Consumer Defensive', 'pp_multiple': mult,
                'pp_sector_hhi': 0.081, 'pp_industry_hhi': ind_hhi}
    path = tmp_path / 'r.xlsx'
    build_excel([row('WMT', 3.0, 0.415), row('MID', 2.0, 0.2), row('LOW', 1.0, 0.1),
                 row('FEW', 0.5, None)], str(path))
    ws = load_workbook(path)['Profit Pool']
    head, *body = ws.iter_rows(values_only=True)
    got = {r[0]: dict(zip(head, r, strict=True)) for r in body if r[0]}
    assert {t: r['Mkt Structure'] or '' for t, r in got.items()} == {
        'WMT': 'Concentrated', 'MID': 'Moderate', 'LOW': 'Competitive', 'FEW': ''}
    assert got['WMT']['Sector HHI'] == 0.081 and got['WMT']['Industry HHI'] == 0.415
