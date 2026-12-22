"""Value-chain profit pools (models/value_chain.py)."""
import pytest

from models.value_chain import VALUE_CHAINS, value_chain_pool, value_chain_pools

# Yahoo industry names as rows carried them on 2026-12-17. A chain naming
# an industry outside this list would silently lose a stage.
KNOWN_INDUSTRIES = {
    'Auto Parts', 'Auto Manufacturers', 'Auto & Truck Dealerships',
    'Diagnostics & Research', 'Biotechnology', 'Drug Manufacturers - General',
    'Drug Manufacturers - Specialty & Generic', 'Medical Distribution',
    'Pharmaceutical Retailers', 'Healthcare Plans',
    'Semiconductor Equipment & Materials', 'Semiconductors', 'Electronic Components',
    'Computer Hardware', 'Consumer Electronics', 'Communication Equipment',
    'Electronics & Computer Distribution', 'Software - Infrastructure',
    'Software - Application', 'Information Technology Services',
    'Internet Content & Information', 'Aerospace & Defense', 'Airlines',
    'Airports & Air Services', 'Travel Services', 'Oil & Gas Equipment & Services',
    'Oil & Gas Drilling', 'Oil & Gas E&P', 'Oil & Gas Integrated', 'Oil & Gas Midstream',
    'Oil & Gas Refining & Marketing', 'Agricultural Inputs', 'Farm Products',
    'Packaging & Containers', 'Packaged Foods', 'Confectioners', 'Beverages - Brewers',
    'Beverages - Non-Alcoholic', 'Beverages - Wineries & Distilleries',
    'Food Distribution', 'Grocery Stores', 'Discount Stores', 'Restaurants',
    'Building Materials', 'Lumber & Wood Production', 'Building Products & Equipment',
    'Residential Construction', 'Mortgage Finance', 'Home Improvement Retail',
    'Furnishings, Fixtures & Appliances', 'Real Estate Services', 'Uranium',
    'Thermal Coal', 'Electrical Equipment & Parts', 'Solar',
    'Utilities - Independent Power Producers', 'Utilities - Renewable',
    'Utilities - Regulated Electric', 'Utilities - Diversified',
}


def test_every_stage_names_known_industries_once():
    seen = set()
    for chain in VALUE_CHAINS.values():
        for _stage, industries, _note in chain['stages']:
            assert set(industries) <= KNOWN_INDUSTRIES
            for ind in industries:
                assert (chain['name'], ind) not in seen
                seen.add((chain['name'], ind))


def _co(t, ind, rev, oi, **kw):
    return dict({'ticker': t, 'company_name': t, 'sector': 'X', 'industry': ind,
                 'revenue': rev, 'operating_income': oi}, **kw)


def _hist(t, ind, oi_by, rev_by, **kw):
    y = max(oi_by)
    return _co(t, ind, rev_by[y], oi_by[y],
               edgar_history={'operating_income_history': oi_by, 'revenue_history': rev_by},
               **kw)


CHAIN = {'name': 'Toy', 'source': 's', 'note': None,
         'stages': [('Make', ['Makers'], None), ('Sell', ['Sellers'], 'n'),
                    ('Absent', ['Nobody'], None)]}


def test_stage_shares_sum_to_one_and_absent_stages_drop():
    rows = ([_co('M%d' % i, 'Makers', 100 + i, 30) for i in range(3)]
            + [_co('S%d' % i, 'Sellers', 300 + i, 10) for i in range(3)])
    v = value_chain_pool(rows, CHAIN)
    names = [s['stage'] for s in v['stages']]
    assert names == ['Make', 'Sell']                    # chain order, absent dropped
    assert sum(s['revenue_share'] for s in v['stages']) == pytest.approx(1.0)
    assert sum(s['pool_share'] for s in v['stages']) == pytest.approx(1.0)
    make = v['stages'][0]
    assert make['pool_share'] == pytest.approx(90 / 120)
    assert make['margin'] == pytest.approx(90 / 303)


def test_a_stage_carries_its_losses_and_the_companies_behind_them():
    rows = ([_co('M0', 'Makers', 100, 40), _co('M1', 'Makers', 100, -30),
             _co('M2', 'Makers', 100, -20), _co('M3', 'Makers', 100, -1),
             _co('M4', 'Makers', 100, -5)]
            + [_co('S%d' % i, 'Sellers', 300, 10) for i in range(3)])
    make, sell = value_chain_pool(rows, CHAIN)['stages']
    assert make['pool'] == 40 and make['net'] == -16
    assert make['loss'] == 56                           # the pool less the net
    assert make['loss_top'] == [{'ticker': 'M1', 'oi': -30}, {'ticker': 'M2', 'oi': -20},
                                {'ticker': 'M4', 'oi': -5}]
    assert sell['loss'] == 0 and sell['loss_top'] == []


def test_migration_shares_at_both_ends_of_the_chain_window():
    ys = range(2016, 2026)
    rows = [_hist('M%d' % i, 'Makers', {y: 10.0 for y in ys},
                  {y: 100.0 + i for y in ys}) for i in range(3)]
    rows += [_hist('S%d' % i, 'Sellers', {y: 10.0 * (2 if y >= 2023 else 1) for y in ys},
                   {y: 200.0 + i for y in ys}) for i in range(3)]
    v = value_chain_pool(rows, CHAIN)
    assert v['window'] == [2020, 2025, 3]
    mig = v['migration']['stages']
    assert mig['Make']['share0'] == pytest.approx(0.5)
    assert mig['Make']['share1'] == pytest.approx(1 / 3)
    assert mig['Sell']['share1'] == pytest.approx(2 / 3)


def test_one_stage_is_no_chain():
    rows = [_co('M%d' % i, 'Makers', 100 + i, 30) for i in range(3)]
    assert value_chain_pool(rows, CHAIN) is None
    assert value_chain_pools(rows, {'toy': CHAIN}) == {}


def test_a_failing_chain_costs_only_itself(monkeypatch):
    import models.value_chain as vc
    rows = ([_co('M%d' % i, 'Makers', 100 + i, 30) for i in range(3)]
            + [_co('S%d' % i, 'Sellers', 300 + i, 10) for i in range(3)])
    real = vc.value_chain_pool

    def boom(rows, chain):
        if chain['name'] == 'Bad':
            raise ValueError('x')
        return real(rows, chain)
    monkeypatch.setattr(vc, 'value_chain_pool', boom)
    out = vc.value_chain_pools(rows, {'bad': dict(CHAIN, name='Bad'), 'toy': CHAIN})
    assert list(out) == ['toy']
