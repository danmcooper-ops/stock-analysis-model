"""inventory_days_ttm: inventory at the newest quarter end over trailing
twelve-month COGS. Figures are LULU's (USD m), whose year ends around Feb 1."""

import pytest

from scripts.enrich_xbrl import _NEW_FIELDS, _compute_one, _inventory_days_ttm
from tests.test_enrich_fixes import FakeXbrl

FY24 = ('2024-01-29', '2025-02-02', 4317.315, '10-K')
FY25 = ('2025-02-03', '2026-02-01', 4818.468, '10-K')
YTD_Q3_24 = ('2024-01-29', '2024-10-27', 2887.770, '10-Q')
YTD_Q3_25 = ('2025-02-03', '2025-11-02', 3175.555, '10-Q')
Q3_26 = ('2026-08-03', '2026-11-01', 1005.201, '10-Q')
YTD_Q3_26 = ('2026-02-02', '2026-11-01', 3091.739, '10-Q')
INV = [('2025-11-02', 1997.844, '10-Q'), ('2026-02-01', 1700.753, '10-K'),
       ('2026-11-01', 1994.100, '10-Q')]


def _facts(cogs, inv, cogs_tag='CostOfGoodsAndServicesSold', assets=(), extra=None):
    def flow(rows):
        return {'units': {'USD': [{'start': s, 'end': e, 'val': v, 'form': f,
                                   'filed': r[0] if r else e}
                                  for s, e, v, f, *r in rows]}}

    def stock(rows):
        return {'units': {'USD': [{'end': e, 'val': v, 'form': f, 'filed': e}
                                  for e, v, f in rows]}}
    gaap = {cogs_tag: flow(cogs), 'InventoryNet': stock(inv), **(extra or {})}
    if assets:
        gaap['Assets'] = stock(assets)
    return {'facts': {'us-gaap': gaap}}


def test_mid_year_uses_last_year_plus_ytd_less_prior_ytd():
    days, chg, asof = _inventory_days_ttm(
        _facts([FY24, FY25, YTD_Q3_24, YTD_Q3_25, Q3_26, YTD_Q3_26], INV))
    now = 1994.100 / (4818.468 + 3091.739 - 3175.555) * 365
    before = 1997.844 / (4317.315 + 3175.555 - 2887.770) * 365
    assert days == pytest.approx(now) == pytest.approx(153.73, abs=0.01)
    assert chg == pytest.approx(now - before)
    assert asof == '2026-11-01'


def test_at_fiscal_year_end_it_equals_the_annual_ratio():
    days, chg, asof = _inventory_days_ttm(_facts([FY24, FY25, YTD_Q3_25], INV[:2]))
    assert days == pytest.approx(1700.753 / 4818.468 * 365)
    assert chg is None and asof == '2026-02-01'


def test_missing_prior_ytd_is_blank_not_a_partial_sum():
    assert _inventory_days_ttm(_facts([FY25, YTD_Q3_26], INV)) == (None, None, None)


def test_missing_year_ago_keeps_the_level_and_drops_the_change():
    days, chg, _ = _inventory_days_ttm(_facts([FY25, YTD_Q3_25, YTD_Q3_26], INV))
    assert days is not None and chg is None


def test_restated_period_takes_the_latest_filing():
    restated = FY25[:2] + (5000.0, '10-K', '2027-01-01')
    days, _, _ = _inventory_days_ttm(_facts([restated, FY25], INV[:2]))
    assert days == pytest.approx(1700.753 / 5000.0 * 365)


def test_inventory_no_longer_tagged_is_blank():
    facts = _facts([FY25], INV[:2], assets=[('2027-01-31', 9000.0, '10-K')])
    assert _inventory_days_ttm(facts) == (None, None, None)


def test_filer_that_moved_off_usd_tags_is_blank():
    facts = _facts([FY25], INV[:2])
    facts['facts']['ifrs-full'] = {'Assets': {'units': {'EUR': [
        {'end': '2028-01-31', 'val': 9000.0, 'form': '20-F', 'filed': '2028-03-01'}]}}}
    assert _inventory_days_ttm(facts) == (None, None, None)


def test_does_not_mix_cost_tags_of_different_scope():
    # The older alias has the YTD pieces, but the current year is tagged
    # under another line: no figure rather than a blend of the two.
    facts = _facts([FY25], INV, extra={'CostOfRevenue': {'units': {'USD': [
        {'start': s, 'end': e, 'val': v, 'form': f, 'filed': e}
        for s, e, v, f in (FY24, YTD_Q3_25, YTD_Q3_26)]}}})
    assert _inventory_days_ttm(facts) == (None, None, None)


@pytest.mark.parametrize('facts', [None, {}, {'facts': {}}])
def test_no_facts(facts):
    assert _inventory_days_ttm(facts) == (None, None, None)


def test_rerun_strips_every_ttm_field():
    assert {'inventory_days_ttm', 'inventory_days_ttm_chg',
            'inventory_days_ttm_asof'} <= set(_NEW_FIELDS)


def test_spin_off_recast_comparative_is_blank():
    # HON 2026: the 10-Q restates last year's nine months without the spun-off
    # business; the 10-K's full year still includes it.
    recast = YTD_Q3_25[:2] + (1000.0, '10-Q', '2026-12-08')
    facts = _facts([FY25, YTD_Q3_25, recast, YTD_Q3_26], INV)
    assert _inventory_days_ttm(facts) == (None, None, None)


def test_change_is_dropped_when_last_years_cost_was_recast():
    # Year and comparative recast alike: the level holds, but last year's
    # inventory balance is still the old company's.
    rows = [FY24, YTD_Q3_24, FY25, YTD_Q3_25, YTD_Q3_26,
            FY25[:2] + (FY25[2] / 2, '10-K', '2026-12-08'),
            YTD_Q3_25[:2] + (YTD_Q3_25[2] / 2, '10-Q', '2026-12-08')]
    days, chg, _ = _inventory_days_ttm(_facts(rows, INV))
    assert days is not None and chg is None


def test_annual_only_sliver_yields_to_the_line_the_10qs_carry():
    # CAT: $49M under the first alias, in the 10-K only.
    sliver = {'CostOfGoodsAndServicesSold': {'units': {'USD': [
        {'start': FY25[0], 'end': FY25[1], 'val': 49.0, 'form': '10-K',
         'filed': FY25[1]}]}}}
    facts = _facts([FY25, YTD_Q3_25, YTD_Q3_26], INV, cogs_tag='CostOfRevenue', extra=sliver)
    assert _inventory_days_ttm(facts)[0] == pytest.approx(153.73, abs=0.01)


def test_sliver_carried_in_the_10qs_too_still_yields_to_the_full_line():
    # BE: the small alias has every piece of the sum, so it looks usable.
    small = {'CostOfGoodsAndServicesSold': {'units': {'USD': [
        {'start': s, 'end': e, 'val': v / 100, 'form': f, 'filed': e}
        for s, e, v, f in (FY25, YTD_Q3_25, YTD_Q3_26)]}}}
    facts = _facts([FY25, YTD_Q3_25, YTD_Q3_26], INV, cogs_tag='CostOfRevenue', extra=small)
    assert _inventory_days_ttm(facts)[0] == pytest.approx(153.73, abs=0.01)


@pytest.mark.parametrize('latest_fy, kept', [('2026', True), ('2029', False)])
def test_record_gets_the_fields_unless_the_filing_is_old(latest_fy, kept):
    rec = {'mcap': 1.0, 'edgar_history': {'revenue_history': {latest_fy: 1.0}}}
    _compute_one(rec, _facts([FY25, YTD_Q3_25, YTD_Q3_26], INV), FakeXbrl({}))
    assert ('inventory_days_ttm' in rec) is kept
    assert (rec.get('inventory_days_ttm_asof') == '2026-11-01') is kept
    assert ('inventory_days_ttm' in rec.get('stale_xbrl_fields', [])) is not kept
