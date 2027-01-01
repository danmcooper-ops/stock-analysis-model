# tests/test_sector_pool.py
"""The Sector Analysis page's pool history (models/sector_pool.py).

Each rule below came from a real sector going wrong on the first pass over
the 2026-10-08 snapshot: Energy's growth window fell back to 2017-22 because
Sinopec and PetroChina stopped filing after 2022, and once that was fixed its
single-year FY2020 endpoint (a sixth of the neighbouring years' pool) made the
pool "grow" 71% a year.
"""
import math

import pytest

from models.sector_pool import (
    COMPLETE_COVERAGE_RATIO, ENDPOINT_BLOCK, economic_history, panel_pools, pool_rows,
    sector_pool_history, share_stability, year_series)


def _row(t, rev_by, oi_by, revenue=None, oi=None, **kw):
    """A pool row whose today's revenue/operating income default to its
    latest history year."""
    ly = max(oi_by)
    return dict({
        'ticker': t, 'sector': 'Tech', 'company_name': t + ' Inc',
        'revenue': revenue if revenue is not None else rev_by.get(ly, 100.0),
        'operating_income': oi if oi is not None else oi_by[ly],
        'edgar_history': {'revenue_history': {str(y): v for y, v in rev_by.items()},
                          'operating_income_history': {str(y): v for y, v in oi_by.items()}},
    }, **kw)


def _flat(t, years, rev, margin, growth=0.0):
    # A per-ticker nudge keeps identical fixtures from reading as duplicate
    # listings of one issuer (pool_rows folds rows with equal statements).
    rev = rev + sum(map(ord, t)) * 1e-6
    rev_by = {y: rev * (1 + growth) ** (y - years[0]) for y in years}
    return _row(t, rev_by, {y: v * margin for y, v in rev_by.items()})


YEARS = list(range(2016, 2026))


def test_year_series_parses_live_and_round_tripped_keys():
    assert year_series({2024: 1, '2023': 2.5, '2022-12': 3, 'x': 4,
                        2021: None, 2020: True}) == {2024: 1.0, 2023: 2.5, 2022: 3.0}
    assert year_series(None) == {}


def test_panel_pools_counts_only_histories_holding_both_years():
    hs = [{2020: 10, 2025: 20}, {2020: -5, 2025: 5}, {2025: 100}]
    assert panel_pools(hs, 2020, 2025) == (10.0, 25.0, 2)


def test_pool_rows_drop_duplicate_listings_and_rows_without_income():
    a = _flat('FNMA', YEARS, 100, 0.2)
    rows = [a, dict(a, ticker='FNMAS'), dict(a, ticker='X', operating_income=None),
            dict(a, ticker='Y', revenue=0)]
    assert [r['ticker'] for r in pool_rows(rows)] == ['FNMA']


def test_decomposition_identity_holds_exactly():
    rows = [_flat('A', YEARS, 100, 0.10, 0.05), _flat('B', YEARS, 200, 0.20, 0.02),
            _flat('C', YEARS, 50, 0.05, 0.08)]
    rows[0]['edgar_history']['operating_income_history'] = {
        str(y): 100 * 1.05 ** (y - 2016) * (0.10 + 0.01 * (y - 2016)) for y in YEARS}
    d = sector_pool_history(rows)['decomposition']
    assert d['block'] == ENDPOINT_BLOCK and (d['y0'], d['y1']) == (2020, 2025)
    assert (1 + d['pool_cagr']) == pytest.approx(
        (1 + d['revenue_cagr']) * (1 + d['margin_cagr']), rel=1e-12)
    assert d['margin1'] > d['margin0']


def test_endpoints_average_three_years_so_a_trough_does_not_set_the_answer():
    """Energy FY2020: one collapsed year at the start of the window."""
    rows = [_flat(t, YEARS, 100, 0.15) for t in 'ABCD']
    for r in rows:
        r['edgar_history']['operating_income_history']['2020'] = 1.0
    d = sector_pool_history(rows)['decomposition']
    single_year = (15.0 / 1.0) ** (1 / 5) - 1          # ~72%/yr
    assert d['pool_cagr'] < 0.25 < single_year
    assert d['pool_cagr'] == pytest.approx((45 / 31) ** (1 / 5) - 1, rel=1e-6)


def test_short_history_falls_back_to_single_year_endpoints():
    yrs = list(range(2019, 2026))                        # 2018 missing for 3y blocks
    h = sector_pool_history([_flat(t, yrs, 100, 0.1) for t in 'ABC'])
    assert h['window'] == [2020, 2025, 1]


def test_incomplete_latest_year_is_flagged_and_never_an_endpoint():
    rows = [_flat(t, YEARS, 100, 0.1) for t in 'ABCDE']
    # Only A has filed FY2026 (a January year end).
    rows[0]['edgar_history']['revenue_history']['2026'] = 300
    rows[0]['edgar_history']['operating_income_history']['2026'] = 90
    h = sector_pool_history(rows)
    last = h['points'][-1]
    assert last['year'] == 2026 and last['complete'] is False
    assert last['coverage'] < COMPLETE_COVERAGE_RATIO
    assert h['window'][1] == 2025
    assert h['cycle']['year'] == 2025


def test_stale_filers_leave_the_series_and_are_named():
    """Sinopec/PetroChina: big, still trading, no SEC history after 2022."""
    rows = [_flat(t, YEARS, 100, 0.1) for t in 'ABC']
    stale = _row('SNPMF', {y: 1000 for y in range(2013, 2023)},
                 {y: 50 for y in range(2013, 2023)}, revenue=1000, oi=50)
    h = sector_pool_history(rows + [stale])
    assert [s['ticker'] for s in h['stale']] == ['SNPMF']
    assert h['stale'][0]['last_year'] == 2022
    assert h['n_with_history'] == 3 and h['n_rows'] == 4
    assert all(p['revenue'] == pytest.approx(300) for p in h['points'])
    assert h['window'][1] == 2025


def test_a_one_year_filing_lag_is_not_stale():
    rows = [_flat(t, YEARS, 100, 0.1) for t in 'ABC']
    rows.append(_flat('LAG', YEARS[:-1], 50, 0.1))
    h = sector_pool_history(rows)
    assert h['stale'] == [] and h['n_with_history'] == 4


def test_shifts_net_to_zero_and_rank_gainers_and_losers():
    rows = [_flat('UP', YEARS, 100, 0.1, 0.15), _flat('DOWN', YEARS, 100, 0.1, -0.05),
            _flat('FLAT', YEARS, 100, 0.1), _flat('FLAT2', YEARS, 100, 0.1)]
    sh = sector_pool_history(rows)['shifts']
    assert sh['gainers'][0]['ticker'] == 'UP'
    assert sh['losers'][0]['ticker'] == 'DOWN'
    moves = sh['gainers'] + sh['losers']
    assert sum(m['delta'] for m in moves) == pytest.approx(0, abs=1e-12)
    assert all(math.isclose(m['delta'], m['share1'] - m['share0']) for m in moves)


def test_shifts_and_economic_entries_carry_scores_not_ratings():
    """Took/Lost share and the EP creators/destroyers name each company's
    composite score, never its BUY / HOLD rating."""
    rows = [_flat('UP', YEARS, 100, 0.1, 0.15), _flat('DOWN', YEARS, 100, 0.1, -0.05),
            _flat('FLAT', YEARS, 100, 0.1), _flat('FLAT2', YEARS, 100, 0.1)]
    for r, s in zip(rows, (64.0, 22.5, None, 40.0), strict=True):
        r.update(rating='BUY', _composite_score=s)
    sh = sector_pool_history(rows)['shifts']
    assert sh['gainers'][0]['score'] == 64.0 and sh['losers'][0]['score'] == 22.5
    ic = {'2025': 100.0}
    e = economic_pool([_co('A', 'Semis', 100, 30, spread=0.2, _ic_by_year=ic, rating='BUY', _composite_score=58.0),
                       _co('B', 'Semis', 100, 20, spread=-0.1, _ic_by_year=ic, rating='PASS', _composite_score=12.0)])
    assert (e['creators'][0]['score'], e['destroyers'][0]['score']) == (58.0, 12.0)
    for m in sh['gainers'] + sh['losers'] + e['creators'] + e['destroyers']:
        assert 'rating' not in m


def test_hhi_trend_reads_concentration():
    rows = [_flat('BIG', YEARS, 100, 0.1, 0.25)] + [
        _flat(t, YEARS, 100, 0.1) for t in 'ABC']
    assert sector_pool_history(rows)['hhi_trend']['trend'] == 'concentrating'
    flat = [_flat(t, YEARS, 100, 0.1) for t in 'ABCD']
    assert sector_pool_history(flat)['hhi_trend']['trend'] == 'stable'


def test_cycle_position_against_the_sectors_own_range():
    rows = [_flat(t, YEARS, 100, 0.1) for t in 'ABC']
    for r in rows:
        oi = r['edgar_history']['operating_income_history']
        for y in YEARS:
            oi[str(y)] = 100 * (0.05 + 0.01 * (y - 2016))   # rising every year
    c = sector_pool_history(rows)['cycle']
    assert c['position'] == 'top' and c['pctile'] == 1.0
    assert c['margin'] == pytest.approx(c['high'])


def test_thin_panels_give_no_window_analysis():
    h = sector_pool_history([_flat('A', YEARS, 100, 0.1), _flat('B', YEARS, 100, 0.1)])
    assert h['points'] and h['decomposition'] is None and h['shifts'] is None


def test_rows_without_history_give_none():
    r = _flat('A', YEARS, 100, 0.1)
    r['edgar_history'] = {}
    assert sector_pool_history([r]) is None
    assert sector_pool_history([]) is None


def test_a_large_new_entrant_does_not_make_earlier_years_incomplete():
    """Packaged Foods, 2026-10-08: a company whose history starts in 2025
    held a third of today's revenue, and judged against today's revenue
    every earlier year read 43% complete — no growth window at all."""
    rows = [_flat(t, YEARS, 100, 0.1) for t in 'ABC']
    rows.append(_flat('NEW', [2025], 400, 0.1))
    h = sector_pool_history(rows)
    assert all(p['complete'] for p in h['points'])
    assert h['points'][0]['coverage'] < 0.5             # the footnote still says so
    assert h['window'] == [2020, 2025, ENDPOINT_BLOCK]


def test_year_series_drops_non_finite_values_and_non_dicts():
    nan, inf = float('nan'), float('inf')
    assert year_series({'2024': nan, '2023': inf, '2022': 5}) == {2022: 5.0}
    assert year_series(['2024', 1]) == {}
    rows = [_flat(t, YEARS, 100, 0.1) for t in 'ABC']
    rows[0]['edgar_history']['operating_income_history']['2020'] = nan
    h = sector_pool_history(rows)
    assert all(p['pool'] == p['pool'] for p in h['points'])     # no NaN pools

# --- Step 2: industries, the economic pool, structure and price ------------

from models.sector_pool import (  # noqa: E402
    economic_pool, industry_pools, is_balance_sheet_financial, pool_structure,
    universe_totals)


def _co(t, industry, rev, oi, sector='Tech', **kw):
    return dict({'ticker': t, 'company_name': t, 'sector': sector,
                 'industry': industry, 'revenue': rev, 'operating_income': oi}, **kw)


def test_industries_fold_small_ones_into_other_and_share_the_sector():
    rows = ([_co('S%d' % i, 'Semis', 100 + i, 40) for i in range(3)]
            + [_co('W%d' % i, 'Software', 50 + i, 10) for i in range(4)]
            + [_co('H1', 'Hardware', 70, 7), _co('H2', 'Hardware', 71, -7),
               _co('X1', 'Odd', 10, 1)])
    inds = industry_pools(rows)
    names = [d['industry'] for d in inds]
    assert names == ['Semis', 'Software', 'Other']          # by pool share
    other = inds[-1]
    assert other['n'] == 3 and other['folded'] is True
    assert sum(d['revenue_share'] for d in inds) == pytest.approx(1)
    assert sum(d['pool_share'] for d in inds) == pytest.approx(1)
    assert other['margin'] == pytest.approx(1 / 151)       # net: 7 - 7 + 1
    # the names behind each entry, for the Gate Matrix click-through
    assert inds[0]['members'] == ['Semis']
    assert other['members'] == ['Hardware', 'Odd']


def test_folded_other_also_names_rows_without_an_industry():
    rows = ([_co('S%d' % i, 'Semis', 100 + i, 40) for i in range(3)]
            + [_co('X1', 'Odd', 10, 1), _co('N1', None, 20, 2)])
    other = [d for d in industry_pools(rows) if d['industry'] == 'Other'][0]
    assert other['members'] == ['Odd', 'Other']


def test_industry_carries_median_spread_and_own_growth():
    rows = [_flat('A', YEARS, 100, 0.1, 0.05), _flat('B', YEARS, 90, 0.1, 0.05),
            _flat('C', YEARS, 80, 0.1, 0.05)]
    for r, s in zip(rows, (0.02, 0.04, 0.10), strict=True):
        r.update(industry='Semis', spread=s)
    d = industry_pools(rows)[0]
    assert d['median_spread'] == pytest.approx(0.04)
    assert d['pool_cagr'] == pytest.approx(0.05)


def test_balance_sheet_financials_use_the_row_flag_before_the_industry():
    bank = _co('JPM', 'Banks - Diversified', 1, 1, sector='Financial Services')
    assert is_balance_sheet_financial(bank)
    assert not is_balance_sheet_financial(dict(bank, epv_bridge='enterprise'))
    v = _co('V', 'Credit Services', 1, 1, sector='Financial Services')
    assert is_balance_sheet_financial(v)                      # fallback: whole industry
    assert not is_balance_sheet_financial(dict(v, epv_bridge='enterprise'))
    assert not is_balance_sheet_financial(_co('MSFT', 'Credit Services', 1, 1))


def test_economic_pool_counts_exclusions_and_never_zero_fills():
    ic = {'2024': 100.0, '2025': 200.0}
    rows = [_co('A', 'Semis', 100, 30, spread=0.20, _ic_by_year=ic),
            _co('B', 'Semis', 100, 20, spread=-0.05, _ic_by_year=ic),
            _co('C', 'Semis', 100, 11, spread=None, _ic_by_year=ic),
            _co('D', 'Semis', 100, 12, spread=0.10),
            _co('E', 'Banks - Regional', 100, 13, sector='Tech', spread=0.1,
                _ic_by_year=ic, epv_bridge='equity')]
    e = economic_pool(rows)
    assert e['n'] == 2
    assert e['excluded'] == {'balance_sheet': 1, 'no_capital': 1, 'no_spread': 1}
    assert e['total'] == pytest.approx(0.20 * 200 - 0.05 * 200)   # latest IC
    assert e['ep_on_ic'] == pytest.approx(30 / 400)
    assert e['share_creating'] == 0.5
    assert [c['ticker'] for c in e['creators']] == ['A']
    assert [c['ticker'] for c in e['destroyers']] == ['B']


def test_market_shares_compare_the_same_companies():
    """Financial Services: banks hold profit but no measurable EP. Both
    shares are taken over the measurable companies, or the headline sets a
    whole-sector numerator against a banks-excluded one."""
    ic = {'2025': 100.0}
    fin = [_co('JPM', 'Banks - Diversified', 100, 50, sector='Financial Services',
               spread=0.05, _ic_by_year=ic),
           _co('BRK', 'Insurance', 100, 10, sector='Financial Services',
               spread=0.10, _ic_by_year=ic)]
    tech = [_co('MSFT', 'Software', 100, 40, spread=0.30, _ic_by_year=ic)]
    uni = universe_totals(fin + tech)
    assert uni['oi_pos'] == 100 and uni['oi_pos_measured'] == 50
    e = economic_pool(fin, uni)
    assert e['share_of_us_oi'] == pytest.approx(10 / 50)
    assert e['share_of_us_ep'] == pytest.approx(10 / 40)


def test_structure_measures_profit_concentration_spread_drag_and_price():
    rows = ([_co('BIG', 'X', 100, 80, mcap=2000)]
            + [_co('S%d' % i, 'X', 100 + i, 5, mcap=100) for i in range(4)]
            + [_co('L', 'X', 100, -20, mcap=50)])
    for r in rows:
        r['enterprise_value'] = r['mcap'] * 1.2
    st = pool_structure(rows, {'pool_multiple': 10.0})
    assert st['pool'] == 100 and st['net'] == 80 and st['loss_makers'] == 1
    assert st['profit_cr4'] == pytest.approx(0.95)
    assert st['lorenz']['companies'] == 1                     # BIG alone earns 80%
    assert st['margins']['p50'] == pytest.approx(0.05, abs=1e-3)
    # EV over operating income, profitable companies on both sides: L's
    # EV is not in the multiple but is its own share beside it.
    assert st['pool_multiple'] == pytest.approx(2400 * 1.2 / 100)
    assert st['loss_maker_ev_share'] == pytest.approx(50 / 2450)
    assert st['universe_pool_multiple'] == 10.0


def test_price_of_the_pool_uses_ev_and_leaves_lenders_out():
    rows = [_co('U%d' % i, 'Utilities - Regulated Electric', 100 + i, 20,
                mcap=200, enterprise_value=400) for i in range(3)]
    rows += [_co('BK', 'Banks - Regional', 100, 30, sector='Financial Services',
                 mcap=300, enterprise_value=9000)]
    st = pool_structure(rows)
    assert st['pool_multiple'] == pytest.approx(1200 / 60)   # not market cap's 10x
    assert st['pool_multiple_n'] == 3
    assert st['pool_multiple_lenders_out'] == 1


def test_no_ev_no_price():
    rows = [_co('A', 'X', 100, 10, mcap=100), _co('B', 'X', 100, 20, mcap=100)]
    assert 'pool_multiple' not in pool_structure(rows)


def _hist_co(t, industry, rev_by, **kw):
    # A per-ticker nudge, as in _flat: pool_rows folds equal statements.
    r = _co(t, industry, rev_by[max(rev_by)] + ord(t[0]) * 1e-6,
            rev_by[max(rev_by)] * 0.1, **kw)
    r['edgar_history'] = {'revenue_history': rev_by,
                          'operating_income_history': {y: v * 0.1 for y, v in rev_by.items()}}
    return r


def test_share_stability_is_mean_absolute_share_change_in_points():
    years = range(2018, 2026)
    rows = [_hist_co('A', 'X', {y: 100.0 for y in years}),
            _hist_co('B', 'X', {y: 100.0 for y in years}),
            _hist_co('C', 'X', {y: (100.0 if y <= 2020 else 200.0) for y in years})]
    st = share_stability(rows, [2020, 2025, 1])
    # shares 1/3 each -> 25/25/50: moves 8.33, 8.33, 16.67 points
    assert st['avg_abs_change_pts'] == pytest.approx((25 / 3 * 2 + 50 / 3) / 3)
    assert st['n'] == 3
    assert share_stability(rows[:2], [2020, 2025, 1]) is None   # under MIN_PANEL


def test_industry_entries_carry_mauboussin_blocks():
    rows = [_co('A%d' % i, 'Semis', 100 + i, 40, spread=0.20, _ic_by_year={'2025': 300.0})
            for i in range(3)]
    rows += [_co('B%d' % i, 'Services', 100 + i, 5, spread=-0.05, _ic_by_year={'2025': 100.0})
             for i in range(3)]
    inds = {d['industry']: d for d in industry_pools(rows)}
    assert inds['Semis']['ic_share'] == pytest.approx(0.75)
    assert inds['Semis']['ep_spread'] == pytest.approx(0.20)
    assert inds['Services']['ep'] == pytest.approx(-15.0)


def test_economic_history_today_five_and_ten_years_back():
    def co(t, ind, nop, ic, wacc=0.10):
        return _co(t, ind, 100 + ord(t[0]) + ord(t[1]) * 0.01, 10, wacc=wacc, _nopat_by_year=nop,
                   _ic_by_year=ic)
    ys = range(2013, 2026)        # 3-year blocks: 2015's is FY2013-15
    rows = [co('A%d' % i, 'Semis', {y: 30.0 for y in ys}, {y: 100.0 for y in ys})
            for i in range(3)]
    rows += [co('B%d' % i, 'Services', {y: 5.0 for y in ys}, {y: 100.0 for y in ys})
             for i in range(3)]
    # One early filer has 2026: too little capital for 2026 to be "today".
    rows[0]['_nopat_by_year'][2026] = 40.0
    rows[0]['_ic_by_year'][2026] = 100.0
    h = economic_history(rows)
    assert h['years'] == [2025, 2020, 2015] and h['block'] == 3
    y = h['by_year'][2025]
    assert y['groups']['Semis']['ep'] == pytest.approx(3 * (30 - 10))
    assert y['groups']['Services']['ep'] == pytest.approx(3 * (5 - 10))
    assert y['n'] == 6


def test_economic_history_leaves_lenders_out():
    rows = [_co('B%d' % i, 'Banks - Regional', 100 + i, 10, sector='Financial Services',
                wacc=0.1, _nopat_by_year={2025: 5.0}, _ic_by_year={2025: 100.0})
            for i in range(4)]
    assert economic_history(rows) is None


def test_structure_ignores_margins_on_a_meaningless_base():
    rows = [_co('A', 'X', 100, 10), _co('B', 'X', 100, 20), _co('C', 'X', 100, 30),
            _co('Z', 'X', 1, 50)]                                # 5000% margin
    assert pool_structure(rows)['margins']['p90'] <= 0.3


def test_banks_show_no_median_spread_beside_the_economic_pool():
    rows = [_co('B%d' % i, 'Banks - Regional', 100 + i, 30, sector='Financial Services',
                spread=-0.05) for i in range(3)]
    assert industry_pools(rows)[0]['median_spread'] is None


def test_one_malformed_row_costs_a_block_not_the_render(monkeypatch):
    """universe_totals ran outside the guards the per-sector blocks have."""
    import models.sector_pool as sp
    from scripts import report_html

    def boom(rows):
        raise TypeError('bad _ic_by_year')
    monkeypatch.setattr(report_html, 'universe_totals', boom)
    rows = [dict(_flat(t, YEARS, 100, 0.1), pp_revenue_share=0.3, industry='X', spread=0.05,
                 _ic_by_year={'2025': 50.0}) for t in 'ABC']
    out = report_html._build_sector_pool_data(rows)
    assert 'Tech' in out and out['Tech']['economic']['share_of_us_oi'] is None
    assert sp.economic_pool(rows, None)['n'] == 3

def test_a_late_arriving_group_gets_a_shorter_window_not_none():
    """Independent Power Producers: Constellation spun off in 2022, so the
    2018-2025 panel held two companies and the industry had no growth."""
    yrs = list(range(2022, 2026))
    rows = [_flat('NRG', YEARS, 100, 0.1, 0.05), _flat('HNRG', YEARS, 50, 0.1),
            _flat('CEG', yrs, 300, 0.1, 0.10)]
    h = sector_pool_history(rows)
    assert h['window'] == [2022, 2025, 1]
    assert h['decomposition']['n'] == 3


def test_a_gap_in_the_middle_years_reaches_back_past_it():
    """REIT - Industrial: one filer's 2018-22 history is missing, so those
    years are incomplete and no start year lay 3-5 years back."""
    rows = [_flat(t, YEARS, 100, 0.1, 0.05) for t in 'ABC']
    gap = _flat('GAP', YEARS, 400, 0.1)
    for key in ('revenue_history', 'operating_income_history'):
        for y in range(2018, 2023):
            del gap['edgar_history'][key][str(y)]
    h = sector_pool_history(rows + [gap])
    assert h['window'] == [2017, 2025, 1]
    assert h['decomposition']['n'] == 4


def test_industries_grow_over_the_sectors_window_where_they_can():
    """Software - Infrastructure: Microsoft and Oracle had filed FY2026, so
    left free the industry took a window ending FY2026 and was compared with
    a sector re-measured over years only the early filers had reported."""
    rows = [dict(_flat(t, YEARS, 100 + i, 0.2, 0.05), industry='Semis')
            for i, t in enumerate('ABC')]
    infra = [dict(_flat(t, YEARS + [2026], 200 + i, 0.3, 0.10), industry='Infra')
             for i, t in enumerate(('MSFT', 'ORCL', 'X'))]
    late = [dict(_flat('NRG', YEARS, 50, 0.1), industry='Power'),
            dict(_flat('HNRG', YEARS, 20, 0.1), industry='Power'),
            dict(_flat('CEG', list(range(2022, 2026)), 80, 0.1), industry='Power')]
    window = [2020, 2025, 3]
    inds = {d['industry']: d for d in industry_pools(rows + infra + late, window)}
    assert inds['Infra']['window'] == window and not inds['Infra']['own_window']
    assert inds['Infra']['pool_cagr'] == pytest.approx(0.10)
    assert inds['Power']['window'] == [2022, 2025, 1] and inds['Power']['own_window']


def test_economic_history_averages_each_snapshot_over_three_years():
    ys = range(2013, 2026)
    nop = {y: (-50.0 if y == 2020 else 30.0) for y in ys}      # one trough year
    rows = [_co('A%d' % i, 'X', 100 + i, 10, wacc=0.1, _nopat_by_year=dict(nop),
                _ic_by_year={y: 100.0 for y in ys}) for i in range(3)]
    y2020 = economic_history(rows)['by_year'][2020]
    assert y2020['ep'] == pytest.approx(3 * ((30 + 30 - 50) / 3 - 10))


def test_group_ep_withheld_when_measurable_companies_hold_little_of_the_pool():
    rows = [_co('L%d' % i, 'Mortgage Finance', 100 + i, 50, sector='Financial Services')
            for i in range(3)]
    rows.append(_co('M', 'Mortgage Finance', 90, 5, sector='Financial Services',
                    epv_bridge='enterprise', spread=0.3, _ic_by_year={'2025': 10.0}))
    ind = industry_pools(rows)[0]
    assert ind['ep'] is None and ind['ep_spread'] is None and ind['ic_share'] is None


def test_pool_price_takes_ev_in_dollars():
    """A foreign filer's enterprise_value is in its own currency; the pool's
    price uses market cap plus net debt, which are in dollars."""
    from models.sector_pool import pool_price
    rows = [_co('KEP', 'Utilities - Regulated Electric', 100, 6, mcap=12.0, net_debt=4.0,
                enterprise_value=1.3e4, currency_financial='KRW'),
            _co('DUK', 'Utilities - Regulated Electric', 100, 2, mcap=6.0, net_debt=2.0,
                enterprise_value=8.0, currency_financial='USD'),
            _co('XX', 'Utilities - Regulated Electric', 100, 1, enterprise_value=9e3,
                currency_financial='ARS')]
    p = pool_price(rows)
    assert p['n'] == 2 and p['multiple'] == pytest.approx((16 + 8) / 8)


def test_a_loss_year_earns_its_latest_roic_not_its_median():
    from models.sector_pool import economic_profit
    ic = {'2024': 50.0, '2025': 60.0}
    roic = {'2023': 0.37, '2024': 0.06, '2025': -0.37}
    loser = _co('L', 'Cars', 100, -28, spread=0.30, wacc=0.07, roic_by_year=roic, _ic_by_year=ic)
    ep, c, why = economic_profit(loser)
    assert why is None and c == 60.0
    assert ep == pytest.approx((-0.37 - 0.07) * 60.0)        # not +0.30 x 60
    # A profitable year keeps the normalised median spread.
    earner = dict(loser, operating_income=5)
    assert economic_profit(earner)[0] == pytest.approx(0.30 * 60.0)
    # No yearly ROIC to fall back on: the median, as before.
    assert economic_profit(dict(loser, roic_by_year=None))[0] == pytest.approx(0.30 * 60.0)
    # The creators and destroyers list shows the spread actually used.
    e = economic_pool([loser, _co('A', 'Cars', 100, 30, spread=0.2, wacc=0.07, _ic_by_year=ic)])
    shown = {m['ticker']: m['spread'] for m in e['destroyers'] + e['creators']}
    assert shown['L'] == pytest.approx(-0.44)


def test_industry_concentration_needs_five_companies_and_pool_rows():
    from models.sector_pool import industry_concentration

    def row(ind, rev, oi=1.0):
        return {'sector': 'S', 'industry': ind, 'revenue': rev, 'operating_income': oi}
    big = [row('A', v) for v in (60, 10, 10, 10, 10)]
    got = industry_concentration(
        big + [row('A', 500, oi=None), row('A', 0), row(None, 9)] + [row('B', 5)] * 4)
    assert set(got) == {('S', 'A'), ('S', 'B')}
    assert got['S', 'A'] == {'revenue': 100, 'count': 5, 'hhi': 0.4, 'cr4': 0.9}
    assert got['S', 'B'] == {'revenue': 20, 'count': 4, 'hhi': None, 'cr4': None}


def test_company_signals_read_industry_concentration():
    from models.narrative import _stock_signals

    def texts(**row):
        hw, tw = _stock_signals(row, {})
        return ' '.join([h['text'] for h in hw] + list(tw))
    big = {'pp_industry_hhi': 0.4, 'pp_industry_share': 0.5}
    assert 'concentrated industry' in texts(**big)
    assert 'concentrated industry' not in texts(**dict(big, pp_industry_share=0.05))
    weak = {'pp_multiple': 0.5, 'pp_sector_hhi': 0.03}
    assert 'Fragmented industry' in texts(pp_industry_hhi=0.05, **weak)
    # the sector's own HHI, always low, says nothing about the industry
    assert 'Fragmented industry' not in texts(pp_industry_hhi=0.4, **weak)
    assert 'Fragmented industry' not in texts(**weak)
