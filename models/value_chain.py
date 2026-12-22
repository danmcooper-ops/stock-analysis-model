"""Profit pools along value chains that cross sectors (the Charts tab's
Value Chains card).

Gadiesh and Gilbert ("Profit Pools: A Fresh Look at Strategy", HBR 1998)
define a profit pool as the profits earned at every point of an industry's
value chain, and their cases (autos, where leasing and loans out-earned
the carmakers; pharmaceuticals, where the PBMs threatened the drugmakers'
pool; PCs, where chips and software out-earned the assemblers) are chains,
not sectors. Mauboussin ("Measuring the Moat", 2013) draws the same pools
with economic profit: each stage a block as wide as its share of invested
capital and as tall as its return over the cost of capital.

The sector page cannot show that: a chain crosses sectors (chips in
Technology, internet platforms in Communication Services) and the
statements carry no segments. So each chain here is a curated list of
stages, each a set of the industries the rows already carry, and every
stage's figures are the sector page's own (``models.sector_pool``): the
positive operating-income pool over ``pool_rows``, economic profit from
``economic_profit``, growth over one consistent panel and window.

Its limits, stated on the card: a stage is whole industries, so a company
lands in one stage whatever it does (Ford Credit's profit counts as
automaking, defence as aircraft); some HBR stages exist in no industry
(auto leasing, PBMs inside health plans), and those are named in the
chain's note rather than approximated; the pool is the US-listed universe
the run analyses.
"""

import logging

from models.sector_pool import (
    MIN_PANEL, _block_years, _num, economic_by_group, group_economic_profit,
    growth_over, pool_rows, sector_pool_history, year_series)

logger = logging.getLogger(__name__)

# chain id -> {'name', 'source', 'note', 'stages': [(stage, [industries], note)]}
# in value-chain order, upstream first. Industry names are Yahoo's, as rows
# carry them (all present in the 2026-12-17 snapshot; tests pin the list in
# tests/test_value_chain.py, so a rename there is caught).
VALUE_CHAINS = {
    'autos': {
        'name': 'Autos',
        'source': 'Gadiesh & Gilbert, HBR 1998',
        'note': ('HBR found leasing, loans and insurance the deepest pools in '
                 'autos. They have no stage here: captive lenders (Ford Credit, '
                 'GM Financial) report inside the carmakers, and other auto '
                 'lenders sit in Credit Services with the card networks.'),
        'stages': [
            ('Parts & aftermarket', ['Auto Parts'],
             'Includes parts retailers (AutoZone, O\'Reilly).'),
            ('Carmakers', ['Auto Manufacturers'], 'Includes their captive finance arms.'),
            ('Dealers', ['Auto & Truck Dealerships'], None),
        ],
    },
    'pharma': {
        'name': 'Pharmaceuticals',
        'source': 'Gadiesh & Gilbert, HBR 1998; Mauboussin 2013',
        'note': ('HBR\'s threat to the drugmakers was the pharmacy-benefit '
                 'managers. The large PBMs now sit inside health insurers '
                 '(CVS, Cigna, UnitedHealth), so they read as Payers.'),
        'stages': [
            ('Research tools & diagnostics', ['Diagnostics & Research'], None),
            ('Drug discovery', ['Biotechnology'], 'Mostly pre-profit companies.'),
            ('Drugmakers', ['Drug Manufacturers - General',
                            'Drug Manufacturers - Specialty & Generic'], None),
            ('Distributors', ['Medical Distribution'], None),
            ('Pharmacies', ['Pharmaceutical Retailers'], None),
            ('Payers & PBMs', ['Healthcare Plans'], None),
        ],
    },
    'compute': {
        'name': 'Computing',
        'source': 'Gadiesh & Gilbert, HBR 1998 (the PC chain), extended',
        'note': ('HBR\'s PC chain put the profit in chips and software and '
                 'little in assembly. Internet platforms are added as the '
                 'chain\'s newest end market; they report in Communication '
                 'Services.'),
        'stages': [
            ('Chip equipment & materials', ['Semiconductor Equipment & Materials'], None),
            ('Chips', ['Semiconductors'], None),
            ('Components', ['Electronic Components'], None),
            ('Hardware', ['Computer Hardware', 'Consumer Electronics',
                          'Communication Equipment'], None),
            ('Distribution', ['Electronics & Computer Distribution'], None),
            ('Software', ['Software - Infrastructure', 'Software - Application'], None),
            ('IT services', ['Information Technology Services'], None),
            ('Internet platforms', ['Internet Content & Information'], None),
        ],
    },
    'air': {
        'name': 'Air travel',
        'source': 'Mauboussin 2013 (airline profit pool)',
        'note': ('Mauboussin found airlines and airports hold most of the '
                 'capital and earn least on it. Here the airports are a few '
                 'listed Latin American operators, and the aircraft stage '
                 'includes defence, so it holds most of the capital instead; '
                 'Travel Services includes the cruise lines.'),
        'stages': [
            ('Aircraft & engines', ['Aerospace & Defense'], 'Includes defence.'),
            ('Airlines', ['Airlines'], None),
            ('Airports & services', ['Airports & Air Services'], None),
            ('Booking & travel', ['Travel Services'], 'Includes cruise lines.'),
        ],
    },
    'energy': {
        'name': 'Oil & gas',
        'source': 'Industry structure',
        'note': None,
        'stages': [
            ('Equipment & services', ['Oil & Gas Equipment & Services'], None),
            ('Drilling', ['Oil & Gas Drilling'], None),
            ('Exploration & production', ['Oil & Gas E&P'], None),
            ('Integrated majors', ['Oil & Gas Integrated'], None),
            ('Pipelines & storage', ['Oil & Gas Midstream'], None),
            ('Refining & marketing', ['Oil & Gas Refining & Marketing'], None),
        ],
    },
    'food': {
        'name': 'Food & drink',
        'source': 'Gadiesh & Gilbert, HBR 1998 (the beer case), extended',
        'note': ('Anheuser-Busch won the beer pool partly through packaging, '
                 'so packaging is a stage; it includes non-food containers.'),
        'stages': [
            ('Farm inputs', ['Agricultural Inputs'], None),
            ('Farm products', ['Farm Products'], None),
            ('Packaging', ['Packaging & Containers'], 'Not only food and drink.'),
            ('Food & drink makers', ['Packaged Foods', 'Confectioners',
                                     'Beverages - Brewers', 'Beverages - Non-Alcoholic',
                                     'Beverages - Wineries & Distilleries'], None),
            ('Distribution', ['Food Distribution'], None),
            ('Grocers & discounters', ['Grocery Stores', 'Discount Stores'], None),
            ('Restaurants', ['Restaurants'], None),
        ],
    },
    'housing': {
        'name': 'Housing',
        'source': 'Industry structure',
        'note': ('Mortgage finance (Fannie Mae, Freddie Mac) is a deep pool, '
                 'as financing was in HBR\'s autos. Lenders\' operating income '
                 'counts in the pool, but they have no economic profit here: '
                 'their capital funds a loan book.'),
        'stages': [
            ('Materials', ['Building Materials', 'Lumber & Wood Production'], None),
            ('Building products', ['Building Products & Equipment'], None),
            ('Homebuilders', ['Residential Construction'], None),
            ('Mortgage finance', ['Mortgage Finance'], None),
            ('Home improvement retail', ['Home Improvement Retail'], None),
            ('Furnishings & appliances', ['Furnishings, Fixtures & Appliances'], None),
            ('Brokerage & services', ['Real Estate Services'], None),
        ],
    },
    'power': {
        'name': 'Electricity',
        'source': 'Industry structure',
        'note': None,
        'stages': [
            ('Fuel', ['Uranium', 'Thermal Coal'], None),
            ('Equipment', ['Electrical Equipment & Parts', 'Solar'], None),
            ('Independent generators', ['Utilities - Independent Power Producers',
                                        'Utilities - Renewable'], None),
            ('Regulated utilities', ['Utilities - Regulated Electric',
                                     'Utilities - Diversified'], None),
        ],
    },
}


def panel_block_pools(rows, window):
    """``(pool0, pool1, n)``: the positive operating-income pool of *rows*
    summed over each endpoint block of *window* (``[y0, y1, block]``), over
    the consistent panel (operating income in every year of both blocks)."""
    y0, y1, block = window
    b0, b1 = _block_years(y0, block), _block_years(y1, block)
    p0 = p1 = 0.0
    n = 0
    for r in rows:
        oi = year_series((r.get('edgar_history') or {}).get('operating_income_history'))
        if all(y in oi for y in b0 + b1):
            p0 += sum(max(oi[y], 0.0) for y in b0)
            p1 += sum(max(oi[y], 0.0) for y in b1)
            n += 1
    return p0, p1, n


def _stage_entry(name, industries, note, rs):
    rev = sum(_num(r['revenue']) for r in rs)
    net = sum(_num(r['operating_income']) for r in rs)
    pos = sum(max(_num(r['operating_income']), 0.0) for r in rs)
    ep, ic, measured = group_economic_profit(rs)
    return {
        'stage': name, 'industries': industries, 'note': note, 'n': len(rs),
        'revenue': rev, 'pool': pos, 'net': net,
        'margin': (net / rev) if rev > 0 else None,
        'ep': ep, 'ic': ic, 'ep_spread': (ep / ic) if ic else None,
        'ep_measured': measured,
        'top': [r.get('ticker') for r in sorted(
            rs, key=lambda r: -max(_num(r['operating_income']), 0.0))[:3]],
        # The pool counts profits only, so a stage can hold most of the
        # chain's pool and still lose money overall: its losses, and the
        # companies behind most of them, say why.
        'loss': pos - net,
        'loss_top': [{'ticker': r.get('ticker'), 'oi': _num(r['operating_income'])}
                     for r in sorted(rs, key=lambda r: _num(r['operating_income']))[:3]
                     if _num(r['operating_income']) < 0],
    }


def value_chain_pool(rows, chain):
    """One chain's pool by stage, or None when fewer than two stages have
    companies.

    Each stage carries its revenue, positive pool and net margin, its share
    of the chain's revenue, pool and (measurable) invested capital, its
    economic profit and spread, and its pool growth over the chain's window
    (the consistent-panel window of all the chain's companies, so stages are
    compared over the same years). ``migration`` gives each stage's share of
    the chain's pool at the two ends of that window, each over its own
    consistent panel; ``economic`` is the pool by stage today, 5 and 10
    years ago (``economic_by_group``)."""
    by_ind = {}
    for r in pool_rows(rows):
        if r.get('industry'):
            by_ind.setdefault(r['industry'], []).append(r)
    groups, stages = {}, []
    for name, industries, note in chain['stages']:
        rs = [r for ind in industries for r in by_ind.get(ind, [])]
        if not rs:
            continue
        groups[name] = rs
        stages.append(_stage_entry(name, industries, note, rs))
    if len(stages) < 2:
        return None
    rev_tot = sum(s['revenue'] for s in stages)
    pool_tot = sum(s['pool'] for s in stages)
    ic_tot = sum(s['ic'] or 0.0 for s in stages)
    all_rows = [r for rs in groups.values() for r in rs]
    try:
        window = (sector_pool_history(all_rows) or {}).get('window')
    except Exception as e:                # display only
        logger.warning('value chain window failed for %s: %s', chain['name'], e)
        window = None
    ends = {}
    for s in stages:
        rs = groups[s['stage']]
        s['revenue_share'] = (s['revenue'] / rev_tot) if rev_tot > 0 else None
        s['pool_share'] = (s['pool'] / pool_tot) if pool_tot > 0 else None
        s['ic_share'] = (s['ic'] / ic_tot) if s['ic'] and ic_tot > 0 else None
        s['pool_cagr'] = None
        if window:
            try:
                dec = growth_over(rs, window)
                s['pool_cagr'] = dec['pool_cagr'] if dec else None
                p0, p1, n = panel_block_pools(rs, window)
                if n >= 1:
                    ends[s['stage']] = (p0, p1, n)
            except Exception as e:
                logger.warning('value chain stage %s failed: %s', s['stage'], e)
    migration = None
    t0 = sum(p0 for p0, _, _ in ends.values())
    t1 = sum(p1 for _, p1, _ in ends.values())
    if window and len(ends) >= 2 and t0 > 0 and t1 > 0:
        migration = {'window': list(window),
                     'stages': {k: {'share0': p0 / t0, 'share1': p1 / t1, 'n': n}
                                for k, (p0, p1, n) in ends.items()}}
    try:
        econ = economic_by_group(groups)
    except Exception as e:
        logger.warning('value chain economic history failed for %s: %s', chain['name'], e)
        econ = None
    return {
        'name': chain['name'], 'source': chain['source'], 'note': chain['note'],
        'stages': stages, 'revenue': rev_tot, 'pool': pool_tot,
        'n': sum(s['n'] for s in stages), 'window': list(window) if window else None,
        'migration': migration, 'economic': econ,
        'min_panel': MIN_PANEL,
    }


def value_chain_pools(rows, chains=None):
    """``{chain id: value_chain_pool}`` for every chain with two or more
    stages present; one chain's failure costs only that chain."""
    out = {}
    for cid, chain in (chains or VALUE_CHAINS).items():
        try:
            v = value_chain_pool(rows, chain)
        except Exception as e:
            logger.warning('value chain %s failed: %s', cid, e)
            continue
        if v:
            out[cid] = v
    return out
