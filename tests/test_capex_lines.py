"""SECXBRLClient._resolve_capex_annual: capital spending filed outside PP&E.

Figures are the filers' own, in $M.
"""
import pytest

from data.sec_xbrl_client import SECXBRLClient

PPE = 'PaymentsToAcquirePropertyPlantAndEquipment'
TOTAL = 'PaymentsToAcquireProductiveAssets'
NET_TOTAL = 'PaymentsForProceedsFromProductiveAssets'
OTHER_PPE = 'PaymentsToAcquireOtherPropertyPlantAndEquipment'
OTHER = 'PaymentsToAcquireOtherProductiveAssets'
FLEET = 'PaymentsToAcquireEquipmentOnLease'
FLIGHT = 'PaymentsForFlightEquipment'
MACHINERY = 'PaymentsToAcquireMachineryAndEquipment'
DRILLING = 'PaymentsToExploreAndDevelopOilAndGasProperties'
OIL_PPE = 'PaymentsToAcquireOilAndGasPropertyAndEquipment'
ACREAGE = 'PaymentsToAcquireOilAndGasProperty'


def _facts(**by_tag):
    return {'facts': {'us-gaap': {tag: {'units': {'USD': [
        {'form': '10-K', 'fy': y, 'fp': 'FY', 'val': v, 'filed': f'{y + 1}-02-15',
         'start': f'{y}-01-01', 'end': f'{y}-12-31'} for y, v in years.items()]}}
        for tag, years in by_tag.items()}}}


def _capex(**by_tag):
    c = SECXBRLClient({'T': '0000000001'}, {}, request_delay=0)
    vals, taxonomy, ccy = c._extract_concept_annual(_facts(**by_tag), 'capex', units_key='USD')
    assert not vals or (taxonomy, ccy) == ('us-gaap', 'USD')
    return vals


def test_a_plain_filer_is_unchanged():
    assert _capex(**{PPE: {2023: 10959, 2024: 9447}}) == {2023: 10959, 2024: 9447}


def test_a_rental_fleet_is_added_to_ppe():
    """HRI: $157M of PP&E, $1,097M of rental equipment."""
    assert _capex(**{PPE: {2025: 157}, FLEET: {2025: 1097}}) == {2025: 1254}


def test_a_small_fleet_is_added_too():
    """OSK's 2025 total confirms it: 165 + 46 = 211."""
    assert _capex(**{PPE: {2025: 165}, FLEET: {2025: 46}}) == {2025: 211}


def test_the_filers_own_total_caps_the_sum():
    """SKYW: 32 + 546 of aircraft, against a total of 549."""
    got = _capex(**{PPE: {2024: 45, 2025: 32}, FLIGHT: {2024: 266, 2025: 546},
                    TOTAL: {2024: 439, 2025: 549}})
    assert got == {2024: 311, 2025: 549}


def test_a_line_inside_ppe_is_not_counted_twice():
    """ALK through 2023: PP&E already held the aircraft."""
    got = _capex(**{PPE: {2022: 1671, 2023: 1494}, FLIGHT: {2022: 1272, 2023: 1055}})
    assert got == {2022: 1671, 2023: 1494}


def test_separate_lines_are_summed_once_ppe_is_gone():
    """ALK 2023 proves the parts: 1055 + 197 + 242 = 1494."""
    got = _capex(**{PPE: {2023: 1494}, FLIGHT: {2023: 1055, 2024: 817, 2025: 1063},
                    OTHER: {2023: 197, 2024: 171, 2025: 216},
                    OTHER_PPE: {2023: 242, 2024: 293, 2025: 309}})
    assert got == {2023: 1494, 2024: 1281, 2025: 1588}


def test_a_total_that_holds_acquisitions_does_not_replace_ppe():
    """SBAC: $225M of capex inside $1,290M of 'productive assets'."""
    assert _capex(**{PPE: {2025: 225}, TOTAL: {2025: 1290}}) == {2025: 225}


def test_a_total_alone_is_not_added_to_its_parts():
    """DAL: 3521 of aircraft and 978 of ground property are the 4499."""
    assert _capex(**{TOTAL: {2025: 4499}, FLIGHT: {2025: 3521},
                     OTHER: {2025: 978}}) == {2025: 4499}


def test_drilling_counts_and_bought_acreage_does_not():
    """PR: 1966 drilled and 14 other; the 1071 is acreage acquired."""
    assert _capex(**{OTHER_PPE: {2025: 14}, DRILLING: {2025: 1966},
                     ACREAGE: {2025: 1071}}) == {2025: 1980}


def test_drilling_wins_over_the_oil_property_line():
    """SM 2024: 1311 drilled; 2104 was the Uinta acquisition."""
    assert _capex(**{DRILLING: {2024: 1311}, OIL_PPE: {2024: 2104}}) == {2024: 1311}


@pytest.mark.parametrize('offices, fleet', [(97, 1994), (1, 340)])
def test_a_net_fleet_line_is_used_over_offices(offices, fleet):
    """HTZ and INSW tag vehicles and vessels only net of disposals."""
    assert _capex(**{OTHER_PPE: {2025: offices}, NET_TOTAL: {2025: fleet}}) == {2025: fleet}


def test_a_leftover_fragment_does_not_stand_in_for_the_total():
    """GATX dropped its main tag after 2023 and kept a $30M one."""
    assert _capex(**{PPE: {2022: 1256, 2023: 1665}, FLEET: {2022: 2, 2024: 30}}) == {
        2022: 1258, 2023: 1665}


def test_machinery_is_read_when_it_is_the_only_line():
    """KNX tags its trucks here, and $1M as other assets."""
    assert _capex(**{MACHINERY: {2025: 795}, OTHER: {2025: 1}}) == {2025: 796}


def test_nothing_tagged():
    assert _capex(Assets={2025: 5}) == {}
