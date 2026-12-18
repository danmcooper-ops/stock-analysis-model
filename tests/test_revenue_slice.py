"""Revenue that is a slice of the total, and IFRS lenders with no net line.

Offline: companyfacts blobs are built in memory.
"""
from data.sec_xbrl_client import SECXBRLClient
from tests.test_history_derivations import _annual_entries, _company_facts, _make_client

ASC = 'RevenueFromContractWithCustomerExcludingAssessedTax'


def _rev(concepts):
    return _make_client()._resolve_revenue_annual(_company_facts(concepts))[0]


def _ifrs(concepts):
    return {'facts': {'ifrs-full': {
        tag: {'units': {'CAD': _annual_entries(v, form='40-F')}}
        for tag, v in concepts.items()}}}


class TestSlice:
    def test_side_line_tagged_revenues_loses_to_the_contract_total(self):
        # VRRM
        assert _rev({'Revenues': {2023: 550.0, 2024: 116.0, 2025: 133.0},
                     ASC: {2024: 879.0, 2025: 979.0}}) == {
            2023: 550.0, 2024: 879.0, 2025: 979.0}

    def test_revenues_net_of_hedging_losses_still_wins(self):
        # EQT 2021, WMB
        assert _rev({'Revenues': {2021: 3100.0}, ASC: {2021: 6800.0}}) == {2021: 3100.0}

    def test_negative_total_is_kept(self):
        assert _rev({'Revenues': {2022: -50.0}, ASC: {2022: 400.0}}) == {2022: -50.0}

    def test_pre_2018_total(self):
        # ALK, ETN tagged Revenues 0
        assert _rev({'Revenues': {2016: 0.0}, 'SalesRevenueNet': {2016: 5931.0}}) == {
            2016: 5931.0}

    def test_revenue_net_of_interest_expense(self):
        # PFSI replaces a fee slice, RKT had nothing
        net = 'RevenuesNetOfInterestExpense'
        assert _rev({ASC: {2025: 20.0}, net: {2025: 2047.0}}) == {2025: 2047.0}
        assert _rev({net: {2025: 6695.0}}) == {2025: 6695.0}

    def test_bank_without_a_noninterest_line(self):
        facts = {ASC: {2025: 2.0}, 'InterestIncomeExpenseNet': {2025: 64.0}}
        assert _rev({**facts, 'Deposits': {2025: 900.0}}) == {2025: 66.0}
        # a start-up earning interest on its cash is not a bank
        assert _rev(facts) == {2025: 2.0}

    def test_landlord_adds_lease_income(self):
        facts = {ASC: {2025: 13.0}, 'OperatingLeaseLeaseIncome': {2025: 1574.0}}
        assert _rev({**facts, 'RealEstateInvestmentPropertyNet': {2025: 9000.0}}) == {
            2025: 1587.0}
        assert _rev(facts) == {2025: 13.0}

    def test_insurer_with_only_other_revenue_is_blank(self):
        # MFC
        c = _make_client()
        assert c._resolve_revenue_annual(_ifrs({
            'Revenue': {2022: 17147.0, 2025: 8129.0},
            'InsuranceRevenue': {2025: 28888.0}}))[0] == {2022: 17147.0}


class TestIfrsLender:
    def _is(self, **tags):
        return SECXBRLClient._reports_net_interest_income(
            _ifrs({k: {2025: v} for k, v in tags.items()}))

    def test_bank_without_a_net_interest_line(self):
        assert self._is(RevenueFromInterest=103825.0, Revenue=66605.0, InterestExpense=70825.0)

    def test_insurer_and_cash_rich_biotech_are_not_lenders(self):
        assert not self._is(RevenueFromInterest=7052.0, Revenue=41900.0, InterestExpense=526.0)
        assert not self._is(RevenueFromInterest=12.0, Revenue=5.0, InterestExpense=1.0)
        assert not self._is(Revenue=41900.0)
