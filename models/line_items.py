# models/line_items.py
"""The XBRL tags behind each standard financial line item.

One source for the nightly extractor (``data/sec_xbrl_client.SECXBRLClient``,
which keeps them as ``_XBRL_TAG_MAP`` / ``_XBRL_TAG_MAP_IFRS``) and the
line-item store (``data/xbrl_store.py``), so both read a company's statements
the same way.

``US_GAAP_TAGS`` and ``IFRS_TAGS`` map a concept to its tags in order of
preference: first match wins, later tags fill the years earlier ones miss.
``STORE_EXTRA_TAGS`` are concepts only the store reads (lenders, insurers,
REITs); adding them to the nightly maps would change what it extracts.
"""

# Multiple possible US-GAAP tags per financial concept.
# Ordered by prevalence — first match wins.
US_GAAP_TAGS = {
    'revenue': [
        'Revenues',
        'RevenueFromContractWithCustomerExcludingAssessedTax',
        'RevenueFromContractWithCustomerIncludingAssessedTax',
        'SalesRevenueNet',
        'SalesRevenueGoodsNet',
        # Pre-ASC 606 (FY2017 and earlier) totals. The 2018 taxonomy
        # retired these in favour of RevenueFromContractWithCustomer*,
        # and companyfacts keeps the old years under the old tags only —
        # so a filer that had used one of them started its revenue
        # history in 2018 and read N/A on 10Y Rev CAGR and Rev
        # Volatility however long it had filed (HCA, ODFL, PLD, VLO, EQT,
        # BAH, MAN, RHI ... 64 filers with 11+ years of balance sheets
        # in the 2026-09-03 snapshot). Values merge per period end, and
        # a tie on filed date keeps the earlier tag, so these can never
        # displace a total tagged above. Only whole-company totals are
        # listed: gross-of-provision and component lines (patient
        # service revenue before bad debts, lease revenue, food and
        # beverage, advertising, home building) are deliberately absent
        # because a component stitched onto a later total fabricates a
        # growth step at the tag boundary.
        'SalesRevenueServicesNet',
        'RealEstateRevenueNet',
        'HealthCareOrganizationRevenue',
        'HealthCareOrganizationPatientServiceRevenueLessProvisionForBadDebts',
        'RegulatedAndUnregulatedOperatingRevenue',
        'ElectricUtilityRevenue',
        'RegulatedOperatingRevenue',
        'RegulatedOperatingRevenueGas',
        'OilAndGasRevenue',
        'OilAndGasSalesRevenue',
        'RefiningAndMarketingRevenue',
        'RevenueOilAndGasServices',
        'ContractsRevenue',
        'RevenueFromContractWithCustomerExcludingAssessedTaxTransferredAtAPointInTime',
    ],
    # Bank revenue components. Banks tag no revenue total: their
    # ASC 606 line is fee income only (BKU: $22M against $1.1B of net
    # revenue), and the standard "total revenue" a bank reports — and
    # yfinance's totalRevenue — is net interest income + noninterest
    # income. _resolve_revenue_annual sums these two where both are
    # tagged; JPM, COF and WFC, which tag Revenues as well, show the
    # sum equals that line. Insurers, brokers and asset managers do not
    # tag NoninterestIncome, so the derivation cannot fire on them.
    'net_interest_income': ['InterestIncomeExpenseNet'],
    'noninterest_income': ['NoninterestIncome'],
    'net_income': [
        'NetIncomeLoss',
        'NetIncomeLossAvailableToCommonStockholdersBasic',
        'ProfitLoss',
    ],
    'total_assets': [
        'Assets',
    ],
    'total_equity': [
        'StockholdersEquity',
        'StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest',
    ],
    # Split views of the same line, consumed by _resolve_equity_annual:
    # parent-attributable equity is what yfinance's 'Stockholders Equity'
    # row (and every per-share model) means. A filer that only tags the
    # NCI-inclusive total gets minority interest subtracted back out.
    'equity_parent': ['StockholdersEquity'],
    'equity_incl_nci': [
        'StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest',
    ],
    # Debt components are extracted SEPARATELY (not alias-merged) and
    # combined by _resolve_total_debt_annual: US-GAAP LongTermDebt
    # includes current maturities while LongTermDebtNoncurrent does not,
    # so merging them lets a current-inclusive total win the merge and
    # then get the current portion added a second time.
    'ltd_noncurrent': [
        'LongTermDebtNoncurrent',
        'LongTermDebtAndCapitalLeaseObligations',
    ],
    'ltd_total': [
        'LongTermDebt',
    ],
    'debt_current_total': [
        'DebtCurrent',          # short-term borrowings + current LTD
    ],
    'ltd_current': [
        'LongTermDebtCurrent',
    ],
    'st_borrowings': [
        'ShortTermBorrowings',
        'CommercialPaper',
        'BankOverdrafts',
    ],
    'total_liabilities': [
        'Liabilities',
    ],
    'retained_earnings': [
        'RetainedEarningsAccumulatedDeficit',
    ],
    'operating_income': [
        'OperatingIncomeLoss',
    ],
    'cash': [
        'CashAndCashEquivalentsAtCarryingValue',
    ],
    # The securities-inclusive total on its own (never alias-merged with
    # 'cash'): build_yfinance_shape composes the yfinance
    # 'Cash Cash Equivalents And Short Term Investments' row from it, or
    # from cash + st_investments when the filer tags the pieces.
    'cash_incl_sti': [
        'CashCashEquivalentsAndShortTermInvestments',
    ],
    # Claims ahead of common equity in the EV→equity bridge, and taken off
    # equity for tangible book per common share (models.nav).
    # (Short-term investments: see the existing 'st_investments' concept.)
    # The carrying amount including paid-in capital comes first: banks (JPM,
    # BAC) tag only it, and some filers' PreferredStockValue is par alone.
    # Liquidation preference is not a balance-sheet amount and is left out.
    'preferred_stock': [
        'PreferredStockIncludingAdditionalPaidInCapital',
        'PreferredStockIncludingAdditionalPaidInCapitalNetOfDiscount',
        'PreferredStockValue',
        'PreferredStockValueOutstanding',
    ],
    'operating_cash_flow': [
        'NetCashProvidedByUsedInOperatingActivities',
        # Filers with discontinued operations (DIS, JCI, DRI, T post-
        # WarnerMedia, HON) tag the continuing-ops subtotal INSTEAD of
        # the total, and most large caps used this element for their
        # FY2014-2017 10-Ks (AAPL, MSFT, CSCO, INTC, TXN, ...). Without
        # it those years are holes in the OCF/FCF history. Listed second
        # so the total wins whenever a filing carries both.
        'NetCashProvidedByUsedInOperatingActivitiesContinuingOperations',
    ],
    'capex': [
        'PaymentsToAcquirePropertyPlantAndEquipment',
        # Many large domestic filers (LRCX, AOS, ...) report capex
        # under the "ProductiveAssets" line rather than PP&E.
        'PaymentsToAcquireProductiveAssets',
        'PaymentsToAcquireOtherProductiveAssets',
        # LLY ($7.8B/yr) and ADP tag purchases of PP&E under the
        # "Other" PP&E element only — without it their FCF is None.
        'PaymentsToAcquireOtherPropertyPlantAndEquipment',
        'PaymentsForCapitalImprovements',
        'CapitalExpendituresIncurringObligation',
        # Fallback-only (_FALLBACK_TAGS): capitalised software alone, or
        # capex net of disposal proceeds, when no gross PP&E tag exists
        # for the period (29 and 27 of 500 sampled companyfacts blobs).
        'PaymentsToDevelopSoftware',
        'PaymentsForProceedsFromProductiveAssets',
    ],
    # D&A from the cash-flow statement. Needed by
    # calculate_fundamental_growth (Reinvestment Rate × ROIC) and the
    # owner-earnings growth-capex add-back — both dead on the XBRL path
    # until these rows existed in build_yfinance_shape's frames.
    'd_and_a': [
        'DepreciationDepletionAndAmortization',
        'DepreciationAndAmortization',
        'DepreciationAmortizationAndAccretionNet',
        'Depreciation',
    ],
    # Working-capital endpoints for the ΔWC term of the reinvestment
    # rate (and the current ratio, which was N/A for XBRL records).
    'current_assets': [
        'AssetsCurrent',
    ],
    'current_liabilities': [
        'LiabilitiesCurrent',
    ],
    'gross_profit': [
        'GrossProfit',
    ],
    'interest_expense': [
        # The 2024 US-GAAP taxonomy deprecated InterestExpense in favour
        # of InterestExpenseNonoperating; MSFT, JNJ, AMZN, KO and others
        # switched for FY2024+. Without this tag the latest-year row is
        # NaN and calculate_wacc / interest coverage fall back silently.
        # The 2024 taxonomy retired InterestExpense in favour of the
        # operating/non-operating split; VZ, T, MSFT, HD, NVDA, ... now tag
        # only this element, leaving the latest year blank for WACC cost of
        # debt, interest coverage and the FCFF add-back.
        'InterestExpenseNonoperating',
        'InterestExpense',
        'InterestAndDebtExpense',
        'InterestExpenseDebt',
        # Fallback-only (_FALLBACK_TAGS): the cash-flow supplemental. The
        # most common interest tag in the corpus (354/500 blobs); 39 of the
        # 150 blobs with no expense tag carry it.
        'InterestPaidNet',
    ],
    'dividends_paid': [
        'PaymentsOfDividendsCommonStock',
        'PaymentsOfDividends',
        'DividendsCommonStockCash',
    ],
    'shares_outstanding': [
        'CommonStockSharesOutstanding',
        'CommonStockSharesOutstandingBasic',
    ],
    # Needed by the build_yfinance_shape adapter so calculate_roic /
    # calculate_wacc can derive a real (not default 21%) tax rate.
    'tax_provision': [
        'IncomeTaxExpenseBenefit',
    ],
    'pretax_income': [
        'IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest',
        'IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments',
        'IncomeLossFromContinuingOperationsBeforeIncomeTaxesAndMinorityInterest',
    ],
    # --- GAAP statement presentation (popup statement tabs only) -------
    # Everything below exists so the Income Statement, Balance Sheet and
    # Cash Flow tabs can follow Reg S-X / ASC 220-210-230 ordering rather
    # than listing whatever happened to be extracted. Coverage measured
    # over a 12-filer sample (AAPL/MSFT/JPM/KO/XOM/UNH/PG/NVDA/T/WMT/
    # BRK-B/O); the fraction noted is how many tagged the concept at all.
    # None of these feed scoring — rows simply drop when a filer is
    # silent, which is why partial coverage is acceptable here.
    'cost_of_revenue': [                       # 8/12
        'CostOfRevenue',
        'CostOfGoodsAndServicesSold',
        'CostOfGoodsSold',
        'CostOfServices',
    ],
    'rd_expense': ['ResearchAndDevelopmentExpense'],          # 4/12 (tech/pharma)
    'sga_expense': [                           # 9/12
        'SellingGeneralAndAdministrativeExpense',
        'GeneralAndAdministrativeExpense',
    ],
    'selling_marketing': ['SellingAndMarketingExpense'],      # 2/12
    'total_opex': ['OperatingExpenses', 'CostsAndExpenses'],  # 7/12
    'other_nonop': [                           # 9/12
        'NonoperatingIncomeExpense',
        'OtherNonoperatingIncomeExpense',
    ],
    # As-FILED per-share figures. These are restated by the filer for
    # stock splits, unlike the raw share counts — which is exactly why
    # the statement tab shows these rather than dividing net income by
    # period-end shares (that version stepped 4x at Apple's 2020 split).
    'eps_basic': ['EarningsPerShareBasic'],                   # 10/12
    'eps_diluted': ['EarningsPerShareDiluted'],               # 10/12
    'wavg_basic': ['WeightedAverageNumberOfSharesOutstandingBasic'],    # 11/12
    'wavg_diluted': ['WeightedAverageNumberOfDilutedSharesOutstanding'],# 10/12
    'st_investments': [                        # 6/12
        'ShortTermInvestments',
        'AvailableForSaleSecuritiesDebtSecuritiesCurrent',
        'MarketableSecuritiesCurrent',
    ],
    'receivables': [                           # 8/12
        'AccountsReceivableNetCurrent',
        'ReceivablesNetCurrent',
    ],
    'inventory': ['InventoryNet'],                            # 9/12
    'ppe_net': ['PropertyPlantAndEquipmentNet'],              # 9/12
    'goodwill': ['Goodwill'],                                 # 11/12
    'intangibles': [                           # 8/12
        'IntangibleAssetsNetExcludingGoodwill',
        'FiniteLivedIntangibleAssetsNet',
    ],
    'accounts_payable': [                      # 8/12
        'AccountsPayableCurrent',
        'AccountsPayableAndAccruedLiabilitiesCurrent',
    ],
    # The balance-sheet identity check: assets must equal this.
    'liab_and_equity': ['LiabilitiesAndStockholdersEquity'],  # 11/12
    'cs_apic': [                               # 11/12
        'CommonStocksIncludingAdditionalPaidInCapital',
        'AdditionalPaidInCapital',
        'AdditionalPaidInCapitalCommonStock',
    ],
    'aoci': ['AccumulatedOtherComprehensiveIncomeLossNetOfTax'],  # 11/12
    'treasury_stock': ['TreasuryStockValue', 'TreasuryStockCommonValue'],  # 6/12
    'minority_interest': ['MinorityInterest'],                # 7/12
    # ASC 230 requires the three-section presentation; operating already
    # exists above as 'operating_cash_flow'.
    'investing_cf': ['NetCashProvidedByUsedInInvestingActivities'],   # 11/12
    'financing_cf': ['NetCashProvidedByUsedInFinancingActivities'],   # 11/12
    'sbc_cf': ['ShareBasedCompensation',                      # 8/12
               # Fallback-only (_FALLBACK_TAGS): 18 and 4 of the 124/500
               # sampled blobs without ShareBasedCompensation.
               'AllocatedShareBasedCompensationExpense',
               'StockIssuedDuringPeriodValueShareBasedCompensation'],
    'deferred_tax': ['DeferredIncomeTaxExpenseBenefit'],      # 11/12
    'buybacks': ['PaymentsForRepurchaseOfCommonStock'],       # 10/12
    # Gross proceeds from issuing stock — nets against buybacks in
    # _compute_shareholder_yield so net diluters don't read as returners.
    'share_issuance': ['ProceedsFromIssuanceOfCommonStock'],
    'debt_issued': [                           # 8/12
        'ProceedsFromIssuanceOfLongTermDebt',
        'ProceedsFromIssuanceOfDebt',
    ],
    'debt_repaid': [                           # 8/12
        'RepaymentsOfLongTermDebt',
        'RepaymentsOfDebt',
    ],
    'acquisitions': ['PaymentsToAcquireBusinessesNetOfCashAcquired'],  # 10/12
    'net_change_cash': [                       # 11/12
        'CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect',
        'CashAndCashEquivalentsPeriodIncreaseDecrease',
    ],
    # ASC 230-10-45-24: filers with foreign operations report the effect
    # of exchange-rate changes on cash as its own reconciling line. Without
    # it the three sections don't foot to the net change for any
    # multinational (KO's FY2025 gap was $321M).
    'fx_effect_cash': [
        'EffectOfExchangeRateOnCashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents',
        'EffectOfExchangeRateOnCashAndCashEquivalents',
    ],
    # IncreaseDecreaseInOperatingCapital was probed and tagged by only
    # 1/12 filers, so working-capital movement is shown as a derived
    # plug (OCF less the tagged add-backs) rather than a tagged row.
}

# IFRS taxonomy tag names. 20-F / 40-F filers (foreign issuers) report under
# facts['ifrs-full'] instead of facts['us-gaap']. Keys mirror _XBRL_TAG_MAP
# so the same concept lookups work across both taxonomies.
IFRS_TAGS = {
    'revenue': [
        'Revenue',
        'RevenueFromContractsWithCustomers',
    ],
    'net_income': [
        'ProfitLoss',
        'ProfitLossAttributableToOwnersOfParent',
    ],
    'total_assets': [
        'Assets',
    ],
    'total_equity': [
        'Equity',
        'EquityAttributableToOwnersOfParent',
    ],
    'equity_parent': ['EquityAttributableToOwnersOfParent'],
    'equity_incl_nci': ['Equity'],
    # Debt components mirror the US-GAAP split (see _XBRL_TAG_MAP).
    # IFRS filers tag borrowings by current/noncurrent classification;
    # 'Borrowings' (undifferentiated total) is the ltd_total-tier
    # fallback for filers that only tag the combined figure.
    'ltd_noncurrent': [
        'NoncurrentBorrowings',
        'BorrowingsNoncurrent',
        'LongtermBorrowings',
    ],
    'ltd_total': [
        'Borrowings',
    ],
    'debt_current_total': [
        'CurrentBorrowings',
        'BorrowingsCurrent',
        'ShorttermBorrowings',
    ],
    'ltd_current': [],
    'st_borrowings': [],
    'total_liabilities': [
        'Liabilities',
    ],
    'retained_earnings': [
        'RetainedEarnings',
    ],
    'operating_income': [
        'ProfitLossFromOperatingActivities',
        'OperatingProfitLoss',
    ],
    'cash': [
        'CashAndCashEquivalents',
    ],
    # IFRS has no standard combined cash + short-term-investments total
    # and preferred capital sits inside IssuedCapital; left untagged.
    'preferred_stock': [],
    'operating_cash_flow': [
        'CashFlowsFromUsedInOperatingActivities',
    ],
    'capex': [
        'PurchaseOfPropertyPlantAndEquipment',
        'PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities',
        # SAP / SONY / many EU filers report CapEx as additions on PPE
        'AdditionsOtherThanThroughBusinessCombinationsPropertyPlantAndEquipment',
        'PaymentsForPropertyPlantAndEquipment',
        # SAP combined PPE + intangibles tag — better than nothing
        'PurchaseOfPropertyPlantAndEquipmentIntangibleAssetsOtherThanGoodwillInvestmentPropertyAndOtherNoncurrentAssets',
        'AcquisitionsThroughBusinessCombinationsPropertyPlantAndEquipment',
    ],
    'd_and_a': [
        'DepreciationAndAmortisationExpense',
        # Cash-flow-statement adjustment line — the more commonly tagged
        # IFRS location for D&A.
        'AdjustmentsForDepreciationAndAmortisationExpense',
        'DepreciationExpense',
    ],
    'current_assets': [
        'CurrentAssets',
    ],
    'current_liabilities': [
        'CurrentLiabilities',
    ],
    'gross_profit': [
        'GrossProfit',
    ],
    'interest_expense': [
        'FinanceCosts',
        'InterestExpense',
    ],
    'dividends_paid': [
        'DividendsPaid',
        'DividendsPaidClassifiedAsFinancingActivities',
        'DividendsPaidToEquityHoldersOfParentClassifiedAsFinancingActivities',
    ],
    'shares_outstanding': [
        'NumberOfSharesOutstanding',
        'NumberOfSharesIssued',
        'WeightedAverageNumberOfOrdinarySharesOutstanding',
    ],
    'tax_provision': [
        'IncomeTaxExpenseContinuingOperations',
    ],
    'pretax_income': [
        'ProfitLossBeforeTax',
    ],
    # --- GAAP statement presentation, IFRS equivalents ----------------
    # Mirrors the block added to _XBRL_TAG_MAP so 20-F/40-F filers get
    # the same statement rows. IFRS presentation differs in places (no
    # AOCI as such — 'OtherReserves' is the closest analogue; equity is
    # 'IssuedCapital' + 'SharePremium'), so these are approximations
    # chosen to populate the same line, not exact GAAP counterparts.
    'cost_of_revenue': ['CostOfSales'],
    'rd_expense': ['ResearchAndDevelopmentExpense'],
    'sga_expense': [
        'SellingGeneralAndAdministrativeExpense',
        'AdministrativeExpense',
    ],
    'selling_marketing': ['DistributionCosts', 'SellingExpense'],
    'total_opex': ['OperatingExpense'],
    'other_nonop': ['OtherOperatingIncomeExpense'],
    'eps_basic': ['BasicEarningsLossPerShare'],
    'eps_diluted': ['DilutedEarningsLossPerShare'],
    'wavg_basic': ['WeightedAverageNumberOfOrdinarySharesOutstanding'],
    'wavg_diluted': ['WeightedAverageNumberOfDilutedOrdinarySharesOutstanding'],
    'st_investments': ['OtherCurrentFinancialAssets'],
    'receivables': ['TradeAndOtherCurrentReceivables'],
    'inventory': ['Inventories'],
    'ppe_net': ['PropertyPlantAndEquipment'],
    'goodwill': ['Goodwill'],
    'intangibles': ['IntangibleAssetsOtherThanGoodwill'],
    'accounts_payable': ['TradeAndOtherCurrentPayables'],
    'liab_and_equity': ['EquityAndLiabilities'],
    'cs_apic': ['IssuedCapital', 'SharePremium'],
    'aoci': ['OtherReserves'],
    'treasury_stock': ['TreasuryShares'],
    'minority_interest': ['NoncontrollingInterests'],
    'investing_cf': ['CashFlowsFromUsedInInvestingActivities'],
    'financing_cf': ['CashFlowsFromUsedInFinancingActivities'],
    'sbc_cf': ['ShareBasedPaymentExpense'],
    'deferred_tax': ['DeferredTaxExpenseIncome'],
    'buybacks': ['PaymentsToAcquireOrRedeemEntitysShares'],
    'share_issuance': ['ProceedsFromIssuingShares'],
    'debt_issued': ['ProceedsFromBorrowings'],
    'debt_repaid': ['RepaymentsOfBorrowings'],
    'acquisitions': [
        'CashFlowsUsedInObtainingControlOfSubsidiariesOrOtherBusinessesClassifiedAsInvestingActivities',
    ],
    'net_change_cash': ['IncreaseDecreaseInCashAndCashEquivalents'],
    'fx_effect_cash': [
        'EffectOfExchangeRateChangesOnCashAndCashEquivalents',
    ],
}


# Concepts only the line-item store reads: what banks, insurers and REITs
# report in place of the industrial lines above. US-GAAP only.
STORE_EXTRA_TAGS = {
    'loans': [
        'LoansAndLeasesReceivableNetReportedAmount',
        'FinancingReceivableExcludingAccruedInterestAfterAllowanceForCreditLoss',
        'LoansAndLeasesReceivableNetOfDeferredIncome',
    ],
    'deposits': ['Deposits'],
    # Cash as the cash-flow statement rolls it since ASU 2016-18 (2018):
    # including restricted cash, which the balance-sheet cash line leaves out.
    'cash_restricted': [
        'CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents',
        'CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsIncludingDisposalGroupAndDiscontinuedOperations',
    ],
    'credit_loss_provision': [
        'ProvisionForLoanLeaseAndOtherLosses',
        'ProvisionForLoanAndLeaseLosses',
        'ProvisionForLoanLossesExpensed',
        'ProvisionForOtherCreditLosses',
        'FinancingReceivableExcludingAccruedInterestCreditLossExpenseReversal',
    ],
    'premiums_earned': ['PremiumsEarnedNet', 'PremiumsEarnedNetPropertyAndCasualty',
                        'PremiumsEarnedNetLife'],
    'losses_and_lae': [
        'PolicyholderBenefitsAndClaimsIncurredNet',
        'IncurredClaimsPropertyCasualtyAndLiability',
        'LiabilityForUnpaidClaimsAndClaimsAdjustmentExpenseIncurredClaims1',
    ],
    'real_estate_depreciation': [
        # Schedule III's roll-forward: the year's depreciation on real
        # estate, which FFO adds back.
        'SECScheduleIIIRealEstateAccumulatedDepreciationDepreciationExpense',
    ],
    'real_estate_sale_gains': [
        'GainLossOnSaleOfProperties',
        'GainsLossesOnSalesOfInvestmentRealEstate',
    ],
}

# Concepts counted in shares, and per share; every other is money.
SHARE_CONCEPTS = frozenset({'shares_outstanding', 'wavg_basic', 'wavg_diluted'})
PER_SHARE_CONCEPTS = frozenset({'eps_basic', 'eps_diluted'})
