"""Builder for the Macro Outlook dashboard tab.

Fetches a curated set of FRED series through data/fred_client.FREDClient
(plus gold and silver, which FRED does not carry, from Yahoo), applies
transforms (YoY, MoM diff, scaling), computes numeric context (latest,
prior, 1M/1Y change, historical percentile, z-score), downsamples long
daily histories, and emits:

  - a small inline ``summary`` (regime + headline tiles + sparklines) that
    is Jinja-injected so the tab paints instantly, and
  - a full ``sidecar`` payload written to macro.json and lazy-loaded when
    the tab opens.

All transforms are pure functions on {date: value} dicts so they are
testable offline; network happens only through the injected clients.
"""

import sys
import os
from bisect import bisect_left
from datetime import date, timedelta

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Each entry: id (FRED series), l (label), sec (section key), freq
# (d/w/m/q), tr (transform: level|yoy|mom_diff), fmt (pct1|pct2|n1|n2|int),
# suffix (display unit appended after the number), good (which direction
# colors green: up|down|none), scale (multiply raw FRED value before
# anything else — FRED units vary per series), years (optional history
# window for a monthly series whose full history is too long to rank on),
# yf (optional: a Yahoo symbol fetched through the builder's ``yahoo``
# client instead of FRED, for the few series FRED does not carry), region
# (intl only: world|ea|uk|jp|cn|em, which the International card groups by).
MACRO_SERIES = [
    # --- Rates & Curve ---
    dict(id='DGS10', l='10Y Treasury', sec='rates', freq='d', tr='level',
         fmt='pct2', suffix='', good='none', scale=1),
    dict(id='T10Y2Y', l='10Y–2Y Spread', sec='rates', freq='d', tr='level',
         fmt='pct2', suffix='', good='up', scale=1, zero_line=True),
    dict(id='T10Y3M', l='10Y–3M Spread', sec='rates', freq='d', tr='level',
         fmt='pct2', suffix='', good='up', scale=1, zero_line=True),
    dict(id='DFF', l='Fed Funds (Effective)', sec='rates', freq='d', tr='level',
         fmt='pct2', suffix='', good='none', scale=1),
    # The 10-year real (TIPS) yield.
    dict(id='DFII10', l='10Y TIPS (Real)', sec='rates', freq='d', tr='level',
         fmt='pct2', suffix='', good='none', scale=1),
    # --- Inflation ---
    dict(id='CPIAUCSL', l='CPI (YoY)', sec='inflation', freq='m', tr='yoy',
         fmt='pct1', suffix='', good='down', scale=1),
    dict(id='CPILFESL', l='Core CPI (YoY)', sec='inflation', freq='m', tr='yoy',
         fmt='pct1', suffix='', good='down', scale=1),
    dict(id='PCEPI', l='PCE (YoY)', sec='inflation', freq='m', tr='yoy',
         fmt='pct1', suffix='', good='down', scale=1),
    dict(id='PCEPILFE', l='Core PCE (YoY)', sec='inflation', freq='m', tr='yoy',
         fmt='pct1', suffix='', good='down', scale=1),
    dict(id='T10YIE', l='10Y Breakeven', sec='inflation', freq='d', tr='level',
         fmt='pct2', suffix='', good='none', scale=1),
    dict(id='T5YIFR', l='5y5y Forward Inflation', sec='inflation', freq='d',
         tr='level', fmt='pct2', suffix='', good='none', scale=1),
    # --- Growth & Labor ---
    dict(id='A191RL1Q225SBEA', l='Real GDP (QoQ SAAR)', sec='growth', freq='q',
         tr='level', fmt='pct1', suffix='', good='up', scale=1, zero_line=True),
    dict(id='INDPRO', l='Industrial Production (YoY)', sec='growth', freq='m',
         tr='yoy', fmt='pct1', suffix='', good='up', scale=1, zero_line=True),
    dict(id='RSAFS', l='Retail Sales (YoY)', sec='growth', freq='m', tr='yoy',
         fmt='pct1', suffix='', good='up', scale=1, zero_line=True),
    dict(id='UNRATE', l='Unemployment Rate', sec='growth', freq='m', tr='level',
         fmt='pct1', suffix='', good='down', scale=1),
    dict(id='PAYEMS', l='Nonfarm Payrolls (MoM)', sec='growth', freq='m',
         tr='mom_diff', fmt='int', suffix='K', good='up', scale=1,
         zero_line=True),
    dict(id='ICSA', l='Initial Jobless Claims', sec='growth', freq='w',
         tr='level', fmt='int', suffix='K', good='down', scale=1e-3),
    dict(id='JTSJOL', l='Job Openings', sec='growth', freq='m', tr='level',
         fmt='n1', suffix='M', good='up', scale=1e-3),
    dict(id='SAHMREALTIME', l='Sahm Rule', sec='growth', freq='m', tr='level',
         fmt='n2', suffix='', good='down', scale=1, threshold=0.5),
    # --- Credit & Conditions ---
    dict(id='BAMLC0A0CM', l='IG Corporate OAS', sec='credit', freq='d',
         tr='level', fmt='pct2', suffix='', good='down', scale=1),
    dict(id='BAMLH0A0HYM2', l='High Yield OAS', sec='credit', freq='d',
         tr='level', fmt='pct2', suffix='', good='down', scale=1),
    # Effective yields of the same ICE indexes. FRED
    # keeps only ~3 years of ICE data, so their percentiles span that.
    dict(id='BAMLC0A0CMEY', l='IG Corporate Yield', sec='credit', freq='d',
         tr='level', fmt='pct2', suffix='', good='none', scale=1),
    dict(id='BAMLH0A0HYM2EY', l='High Yield Yield', sec='credit', freq='d',
         tr='level', fmt='pct2', suffix='', good='none', scale=1),
    dict(id='NFCI', l='Chicago Fed NFCI', sec='credit', freq='w', tr='level',
         fmt='n2', suffix='', good='down', scale=1, zero_line=True),
    dict(id='WALCL', l='Fed Balance Sheet ($T)', sec='credit', freq='w',
         tr='level', fmt='n2', suffix='', good='none', scale=1e-6),
    dict(id='M2SL', l='M2 Money Supply (YoY)', sec='credit', freq='m',
         tr='yoy', fmt='pct1', suffix='', good='none', scale=1,
         zero_line=True),
    dict(id='DTWEXBGS', l='Broad Dollar Index', sec='credit', freq='d',
         tr='level', fmt='n1', suffix='', good='none', scale=1),
    # --- Housing & Consumer ---
    dict(id='HOUST', l='Housing Starts (SAAR)', sec='housing', freq='m',
         tr='level', fmt='int', suffix='K', good='up', scale=1),
    dict(id='MORTGAGE30US', l='30Y Mortgage Rate', sec='housing', freq='w',
         tr='level', fmt='pct2', suffix='', good='down', scale=1),
    dict(id='CSUSHPINSA', l='Case–Shiller Home Prices (YoY)', sec='housing',
         freq='m', tr='yoy', fmt='pct1', suffix='', good='none', scale=1),
    dict(id='UMCSENT', l='UMich Consumer Sentiment', sec='housing', freq='m',
         tr='level', fmt='n1', suffix='', good='up', scale=1),
    dict(id='PSAVERT', l='Personal Savings Rate', sec='housing', freq='m',
         tr='level', fmt='pct1', suffix='', good='none', scale=1),
    # Consumer credit (revolving + non-revolving, the Fed's G.19), as YoY
    # growth, since the dollar level only ever climbs.
    dict(id='TOTALSL', l='Consumer Credit (YoY)', sec='housing', freq='m',
         tr='yoy', fmt='pct1', suffix='', good='none', scale=1,
         zero_line=True),
    # --- Commodities ---
    # The price decks Energy and Basic Materials live on, plus the fuel,
    # metal, timber and crop input costs of Utilities, Industrials, airlines,
    # homebuilders, chemicals and Consumer Defensive; the sector page's
    # commodity headwinds and tailwinds read their status from these. Grouped
    # energy, metals, farm and forest, then the broad index.
    dict(id='DCOILWTICO', l='WTI Crude ($/bbl)', sec='commodities', freq='d',
         tr='level', fmt='n1', suffix='', good='none', scale=1),
    dict(id='DCOILBRENTEU', l='Brent Crude ($/bbl)', sec='commodities',
         freq='d', tr='level', fmt='n1', suffix='', good='none', scale=1),
    dict(id='GASREGW', l='US Retail Gasoline ($/gal)', sec='commodities',
         freq='w', tr='level', fmt='n2', suffix='', good='none', scale=1),
    dict(id='DJFUELUSGULF', l='Jet Fuel, Gulf Coast ($/gal)', sec='commodities',
         freq='d', tr='level', fmt='n2', suffix='', good='none', scale=1),
    dict(id='DHHNGSP', l='Henry Hub Natural Gas ($/MMBtu)', sec='commodities',
         freq='d', tr='level', fmt='n2', suffix='', good='none', scale=1),
    dict(id='PNGASEUUSDM', l='European Natural Gas ($/MMBtu)',
         sec='commodities', freq='m', tr='level', fmt='n2', suffix='',
         good='none', scale=1),
    dict(id='PCOALAUUSDM', l='Thermal Coal, Australia ($/t)', sec='commodities',
         freq='m', tr='level', fmt='n1', suffix='', good='none', scale=1),
    dict(id='PURANUSDM', l='Uranium ($/lb)', sec='commodities', freq='m',
         tr='level', fmt='n1', suffix='', good='none', scale=1),
    # BLS average retail price of a kilowatt-hour, US city average: what
    # households and small businesses pay, and the revenue line of regulated
    # utilities. Shown in cents (BLS publishes dollars). Its history starts
    # in 1978, so like the PPIs below it is read over ~35 years of nominal
    # prices, not the whole span.
    dict(id='APU000072610', l='Electricity (avg ¢/kWh)', sec='commodities',
         freq='m', tr='level', fmt='n1', suffix='', good='none', scale=100,
         years=35),
    # FRED dropped the LBMA gold and silver fixes in 2022 and carries no other
    # dollar price for either (its NASDAQ gold FLOWS index is a decaying
    # futures strategy, not the price), so both are the front COMEX future
    # from Yahoo.
    dict(id='GOLD', yf='GC=F', l='Gold ($/oz)', sec='commodities', freq='d',
         tr='level', fmt='int', suffix='', good='none', scale=1),
    dict(id='SILVER', yf='SI=F', l='Silver ($/oz)', sec='commodities',
         freq='d', tr='level', fmt='n2', suffix='', good='none', scale=1),
    dict(id='PCOPPUSDM', l='Copper ($/t)', sec='commodities', freq='m',
         tr='level', fmt='int', suffix='', good='none', scale=1),
    dict(id='PALUMUSDM', l='Aluminum ($/t)', sec='commodities', freq='m',
         tr='level', fmt='int', suffix='', good='none', scale=1),
    dict(id='PNICKUSDM', l='Nickel ($/t)', sec='commodities', freq='m',
         tr='level', fmt='int', suffix='', good='none', scale=1),
    dict(id='PIORECRUSDM', l='Iron Ore ($/t)', sec='commodities', freq='m',
         tr='level', fmt='n1', suffix='', good='none', scale=1),
    # PPI indexes run back to 1926; a century of nominal prices would put
    # every reading near the top, so they are read over the same ~35 years
    # the IMF price series cover.
    dict(id='WPU101', l='Iron & Steel PPI', sec='commodities', freq='m',
         tr='level', fmt='n1', suffix='', good='none', scale=1, years=35),
    dict(id='WPU081', l='Lumber PPI', sec='commodities', freq='m',
         tr='level', fmt='n1', suffix='', good='none', scale=1, years=35),
    dict(id='PWHEAMTUSDM', l='Wheat ($/t)', sec='commodities', freq='m',
         tr='level', fmt='n1', suffix='', good='none', scale=1),
    dict(id='PMAIZMTUSDM', l='Corn ($/t)', sec='commodities', freq='m',
         tr='level', fmt='n1', suffix='', good='none', scale=1),
    dict(id='PSOYBUSDM', l='Soybeans ($/t)', sec='commodities', freq='m',
         tr='level', fmt='n1', suffix='', good='none', scale=1),
    dict(id='PFOODINDEXM', l='IMF Global Food Price Index', sec='commodities',
         freq='m', tr='level', fmt='n1', suffix='', good='none', scale=1),
    dict(id='PALLFNFINDEXM', l='IMF All-Commodity Price Index',
         sec='commodities', freq='m', tr='level', fmt='n1', suffix='',
         good='none', scale=1),
    # --- International ---
    # Display only: none of these feeds the regime composite or a rating.
    # Each region's policy rate, 10-year yield, equity market (1-year price
    # return, local currency; China and EM are dollar ETFs) and currency.
    # FRED's OECD MEI CPIs for the UK, Japan and China stopped in 2025 or
    # return nothing (probed 2026-10-27), so euro-area HICP is the only
    # foreign inflation series. The OECD rates and yields are monthly and
    # land a month or two behind; the staleness stamp says when one falls
    # further behind than that.
    # World growth and trade, for The World Economy (probed 2026-11-27: the
    # OECD-total and euro-area CLIs on FRED stopped in 2022, so growth is
    # read from the country CLIs that still update; 100 is trend). Korea's
    # exports are the usual first read on world trade.
    dict(id='DTWEXBGS', l='Broad Dollar Index', sec='intl', region='world',
         freq='d', tr='level', fmt='n1', suffix='', good='none', scale=1),
    dict(id='XTEXVA01KRM664S', l='Korea Exports (YoY, value)', sec='intl',
         region='world', freq='m', tr='yoy', fmt='pct1', suffix='',
         good='up', scale=1, zero_line=True),
    dict(id='DEULOLITOAASTSAM', l='Germany Leading Indicator (100 = trend)',
         sec='intl', region='ea', freq='m', tr='level', fmt='n1', suffix='',
         good='up', scale=1),
    dict(id='CHNLOLITOAASTSAM', l='China Leading Indicator (100 = trend)',
         sec='intl', region='cn', freq='m', tr='level', fmt='n1', suffix='',
         good='up', scale=1),
    dict(id='XTEXVA01CNM664S', l='China Exports (YoY, value)', sec='intl',
         region='cn', freq='m', tr='yoy', fmt='pct1', suffix='', good='up',
         scale=1, zero_line=True),
    dict(id='ECBDFR', l='ECB Deposit Rate', sec='intl', region='ea', freq='d',
         tr='level', fmt='pct2', suffix='', good='none', scale=1),
    dict(id='IRLTLT01DEM156N', l='German 10Y Bund', sec='intl', region='ea',
         freq='m', tr='level', fmt='pct2', suffix='', good='none', scale=1),
    dict(id='CP0000EZ19M086NEST', l='Euro Area HICP (YoY)', sec='intl',
         region='ea', freq='m', tr='yoy', fmt='pct1', suffix='', good='down',
         scale=1),
    dict(id='STOXX50', yf='^STOXX50E', l='Euro Stoxx 50 (1Y return)',
         sec='intl', region='ea', freq='d', tr='yoy', fmt='pct1', suffix='',
         good='up', scale=1, zero_line=True),
    dict(id='DEXUSEU', l='EUR/USD ($ per €)', sec='intl', region='ea',
         freq='d', tr='level', fmt='n2', suffix='', good='none', scale=1),
    dict(id='IUDSOIA', l='SONIA (UK overnight)', sec='intl', region='uk',
         freq='d', tr='level', fmt='pct2', suffix='', good='none', scale=1),
    dict(id='IRLTLT01GBM156N', l='UK 10Y Gilt', sec='intl', region='uk',
         freq='m', tr='level', fmt='pct2', suffix='', good='none', scale=1),
    dict(id='FTSE100', yf='^FTSE', l='FTSE 100 (1Y return)', sec='intl',
         region='uk', freq='d', tr='yoy', fmt='pct1', suffix='', good='up',
         scale=1, zero_line=True),
    dict(id='DEXUSUK', l='GBP/USD ($ per £)', sec='intl', region='uk',
         freq='d', tr='level', fmt='n2', suffix='', good='none', scale=1),
    dict(id='IRSTCI01JPM156N', l='Japan Call Rate', sec='intl', region='jp',
         freq='m', tr='level', fmt='pct2', suffix='', good='none', scale=1,
         zero_line=True),
    dict(id='IRLTLT01JPM156N', l='Japan 10Y JGB', sec='intl', region='jp',
         freq='m', tr='level', fmt='pct2', suffix='', good='none', scale=1),
    dict(id='NIKKEI', yf='^N225', l='Nikkei 225 (1Y return)', sec='intl',
         region='jp', freq='d', tr='yoy', fmt='pct1', suffix='', good='up',
         scale=1, zero_line=True),
    dict(id='DEXJPUS', l='USD/JPY (¥ per $)', sec='intl', region='jp',
         freq='d', tr='level', fmt='n1', suffix='', good='none', scale=1),
    # Yahoo's CSI 300 (000300.SS) returned one bar, so China's market is the
    # MSCI China ETF, in dollars.
    dict(id='MCHI', yf='MCHI', l='MSCI China (MCHI, 1Y return)', sec='intl',
         region='cn', freq='d', tr='yoy', fmt='pct1', suffix='', good='up',
         scale=1, zero_line=True),
    dict(id='DEXCHUS', l='USD/CNY (¥ per $)', sec='intl', region='cn',
         freq='d', tr='level', fmt='n2', suffix='', good='none', scale=1),
    dict(id='EEM', yf='EEM', l='Emerging Markets (EEM, 1Y return)',
         sec='intl', region='em', freq='d', tr='yoy', fmt='pct1', suffix='',
         good='up', scale=1, zero_line=True),
]

SECTIONS = [
    {'k': 'rates', 'l': 'Rates & Curve'},
    {'k': 'inflation', 'l': 'Inflation'},
    {'k': 'growth', 'l': 'Growth & Labor'},
    {'k': 'credit', 'l': 'Credit & Conditions'},
    {'k': 'housing', 'l': 'Housing & Consumer'},
    {'k': 'commodities', 'l': 'Commodities'},
    {'k': 'intl', 'l': 'International'},
]

# The International card's regions, in display order.
REGIONS = [
    {'k': 'world', 'l': 'Global'},
    {'k': 'ea', 'l': 'Euro area'},
    {'k': 'uk', 'l': 'United Kingdom'},
    {'k': 'jp', 'l': 'Japan'},
    {'k': 'cn', 'l': 'China'},
    {'k': 'em', 'l': 'Emerging markets'},
]

# How far behind the run date a series' last observation may be before it
# is stamped stale, by frequency. Each is a release cycle or two past the
# slowest live series of its kind on 2026-10-27: commodity dailies 6 days
# behind (EIA), Case-Shiller 117 (dated the month it measures, published
# ~3 months on), real GDP 208 (dated the quarter's first day). Tighter
# limits would flag series that are merely on schedule.
STALE_AFTER_DAYS = {'d': 14, 'w': 28, 'm': 150, 'q': 270}

# The market board that leads the Overview: a quote screen of world equities,
# rates, currencies and commodities at the run's close. Each row: k (key),
# l (label), src ('fred' | 'yf' | 'fx'), sym (FRED id, Yahoo symbol or ISO
# currency), unit ('pct' moves in %; 'bp' moves in basis points of a level
# quoted in percent), fmt (as MACRO_SERIES), invert (fx only: the store holds
# USD per unit, so a units-per-USD quote is 1/rate), freq (default 'd'; a
# monthly row has no change over a window shorter than a month). A row whose
# source has nothing is left out; a board with no rows is left out.
BOARD = [
    {'k': 'eq', 'l': 'Equities', 'rows': [
        dict(k='spx', l='S&P 500', src='yf', sym='^GSPC', unit='pct', fmt='int'),
        dict(k='dji', l='Dow Jones', src='yf', sym='^DJI', unit='pct', fmt='int'),
        dict(k='ndx', l='Nasdaq 100', src='yf', sym='^NDX', unit='pct', fmt='int'),
        dict(k='rut', l='Russell 2000', src='yf', sym='^RUT', unit='pct', fmt='int'),
        dict(k='vix', l='VIX', src='yf', sym='^VIX', unit='pct', fmt='n2'),
        dict(k='sx5e', l='Euro Stoxx 50', src='yf', sym='^STOXX50E', unit='pct',
             fmt='int'),
        dict(k='ukx', l='FTSE 100', src='yf', sym='^FTSE', unit='pct', fmt='int'),
        dict(k='nky', l='Nikkei 225', src='yf', sym='^N225', unit='pct', fmt='int'),
        dict(k='eem', l='Emerging (EEM)', src='yf', sym='EEM', unit='pct', fmt='n2'),
    ]},
    {'k': 'rt', 'l': 'Rates', 'rows': [
        dict(k='us2y', l='US 2Y', src='fred', sym='DGS2', unit='bp', fmt='pct2'),
        dict(k='us10y', l='US 10Y', src='fred', sym='DGS10', unit='bp', fmt='pct2'),
        dict(k='us30y', l='US 30Y', src='fred', sym='DGS30', unit='bp', fmt='pct2'),
        dict(k='s2s10', l='2s10s', src='fred', sym='T10Y2Y', unit='bp', fmt='pct2'),
        dict(k='real10', l='US 10Y real', src='fred', sym='DFII10', unit='bp',
             fmt='pct2'),
        dict(k='de10', l='Germany 10Y', src='fred', sym='IRLTLT01DEM156N',
             unit='bp', fmt='pct2', freq='m'),
        dict(k='uk10', l='UK 10Y', src='fred', sym='IRLTLT01GBM156N', unit='bp',
             fmt='pct2', freq='m'),
        dict(k='jp10', l='Japan 10Y', src='fred', sym='IRLTLT01JPM156N',
             unit='bp', fmt='pct2', freq='m'),
    ]},
    {'k': 'fx', 'l': 'Currencies', 'rows': [
        dict(k='dxy', l='US Dollar Index', src='yf', sym='DX-Y.NYB', unit='pct',
             fmt='n2'),
        dict(k='eur', l='EUR/USD', src='fx', sym='EUR', unit='pct', fmt='n4'),
        dict(k='jpy', l='USD/JPY', src='fx', sym='JPY', unit='pct', fmt='n2',
             invert=True),
        dict(k='gbp', l='GBP/USD', src='fx', sym='GBP', unit='pct', fmt='n4'),
        dict(k='cny', l='USD/CNY', src='fx', sym='CNY', unit='pct', fmt='n4',
             invert=True),
        dict(k='aud', l='AUD/USD', src='fx', sym='AUD', unit='pct', fmt='n4'),
        dict(k='mxn', l='USD/MXN', src='fx', sym='MXN', unit='pct', fmt='n2',
             invert=True),
        dict(k='brl', l='USD/BRL', src='fx', sym='BRL', unit='pct', fmt='n2',
             invert=True),
    ]},
    {'k': 'cm', 'l': 'Commodities', 'rows': [
        dict(k='wti', l='WTI ($/bbl)', src='yf', sym='CL=F', unit='pct', fmt='n2'),
        dict(k='brent', l='Brent ($/bbl)', src='yf', sym='BZ=F', unit='pct', fmt='n2'),
        dict(k='ng', l='Nat gas ($/MMBtu)', src='yf', sym='NG=F', unit='pct', fmt='n2'),
        dict(k='gold', l='Gold ($/oz)', src='yf', sym='GC=F', unit='pct', fmt='int'),
        dict(k='silver', l='Silver ($/oz)', src='yf', sym='SI=F', unit='pct', fmt='n2'),
        dict(k='copper', l='Copper ($/lb)', src='yf', sym='HG=F', unit='pct', fmt='n2'),
        dict(k='wheat', l='Wheat (¢/bu)', src='yf', sym='ZW=F', unit='pct', fmt='n2'),
        dict(k='corn', l='Corn (¢/bu)', src='yf', sym='ZC=F', unit='pct', fmt='n2'),
    ]},
]
# Change windows: key -> calendar days back from the row's last bar ('ytd'
# is the last bar on or before the prior 31 December; None is the previous
# bar). A base bar further than BOARD_BASE_LOOKBACK_DAYS before its target
# is no base at all.
BOARD_WINDOWS = (('1d', None), ('1w', 7), ('1m', 30), ('ytd', 'ytd'),
                 ('1y', 365))
BOARD_BASE_LOOKBACK_DAYS = 10
BOARD_SOURCE = {'yf': 'Yahoo Finance', 'fred': 'FRED',
                'fx': 'Yahoo Finance, FRED H.10'}
# The same window as the section pages' daily series, so every Macro chart can
# be read over one shared range.
BOARD_HISTORY_YEARS = 20
BOARD_SPARK_DAYS = 365

# Headline tiles on the Overview sub-tab, in display order.
OVERVIEW_IDS = ['DGS10', 'T10Y2Y', 'PCEPILFE', 'UNRATE', 'BAMLH0A0HYM2',
                'A191RL1Q225SBEA', 'NFCI', 'DTWEXBGS']

# 20 so every series the sector forces read has the full window they rank
# over (models/sector_forces.LEVEL_WINDOW_YEARS).
DAILY_HISTORY_YEARS = 20
SPARK_POINTS = 60
MIN_SERIES_FOR_DASHBOARD = 5


# ---------------------------------------------------------------------------
# Pure transforms ({date: value} in, {date: value} or scalar out)
# ---------------------------------------------------------------------------

def yoy(obs, tolerance_days=45):
    """Year-over-year % change. Matches each observation against the nearest
    observation ~12 months earlier within a tolerance window — monthly series
    drift in day-of-month, so exact-date matching would drop most points."""
    if not obs:
        return {}
    dates = sorted(obs)
    out = {}
    for d in dates:
        target = d - timedelta(days=365)
        # The nearest date on either side of the target; a tie goes to the
        # earlier one. A bisect rather than a scan, so 20 years of daily
        # closes (the international equity series) stay linear-ish.
        i = bisect_left(dates, target)
        best, best_gap = None, tolerance_days + 1
        for e in dates[max(i - 1, 0):i + 1]:
            gap = abs((e - target).days)
            if gap < best_gap:
                best, best_gap = e, gap
        if best is None or not obs[best]:
            continue
        out[d] = (obs[d] / obs[best] - 1.0) * 100.0
    return out


def mom_diff(obs):
    """First difference between consecutive observations."""
    if not obs:
        return {}
    dates = sorted(obs)
    # strict=False is load-bearing: dates[1:] is one shorter than dates by
    # construction, which is exactly the pairing this needs.
    return {d: obs[d] - obs[prev]
            for prev, d in zip(dates, dates[1:], strict=False)}


def percentile_rank(values, latest):
    """Fraction of history at or below the latest value, in [0, 1]."""
    if not values or latest is None:
        return None
    n = sum(1 for v in values if v <= latest)
    return n / len(values)


def zscore(values, latest):
    if not values or latest is None or len(values) < 3:
        return None
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    if var <= 0:
        return 0.0
    return (latest - mean) / var ** 0.5


def downsample(obs, daily_keep_days=365, weekly_step=7):
    """Thin a dense daily series: full density in the trailing year, one
    point per `weekly_step` days beyond. First and last points always kept."""
    if not obs:
        return {}
    dates = sorted(obs)
    last = dates[-1]
    cutoff = last - timedelta(days=daily_keep_days)
    out = {}
    kept = None
    for d in dates:
        if d >= cutoff or kept is None or (d - kept).days >= weekly_step:
            out[d] = obs[d]
            kept = d
    out[dates[0]] = obs[dates[0]]
    out[last] = obs[last]
    return out


def recession_bands(usrec_obs):
    """Compress USREC's monthly 0/1 flags into [[start, end], ...] ISO date
    pairs. An episode still open at the last observation ends there."""
    if not usrec_obs:
        return []
    dates = sorted(usrec_obs)
    bands, start = [], None
    for d in dates:
        in_rec = bool(usrec_obs[d])
        if in_rec and start is None:
            start = d
        elif not in_rec and start is not None:
            bands.append([start.isoformat(), d.isoformat()])
            start = None
    if start is not None:
        bands.append([start.isoformat(), dates[-1].isoformat()])
    return bands


# ---------------------------------------------------------------------------
# Payload assembly
# ---------------------------------------------------------------------------

def _round(v, fmt):
    if v is None:
        return None
    return round(v, {'int': 0, 'n4': 5}.get(fmt, 3))


def _window_label(dates):
    """Actual span of available history, so percentile context never
    overstates its window (ICE BofA OAS is capped at ~3y by FRED)."""
    if not dates:
        return ''
    span_days = (max(dates) - min(dates)).days
    years = span_days / 365.25
    if years >= 1.5:
        return f'{round(years):d}y'
    months = max(1, round(span_days / 30.44))
    return f'{months}mo'


def _nearest_before(obs, target, max_lookback_days=45):
    candidates = [d for d in obs if d <= target
                  and (target - d).days <= max_lookback_days]
    if not candidates:
        return None
    return max(candidates)


def _build_series_entry(meta, raw_obs, as_of):
    """Transform one raw series into its sidecar entry, or None."""
    scaled = {d: v * meta['scale'] for d, v in raw_obs.items()}
    tr = meta['tr']
    if tr == 'yoy':
        series = yoy(scaled)
    elif tr == 'mom_diff':
        series = mom_diff(scaled)
    else:
        series = scaled
    if len(series) < 2:
        return None

    dates = sorted(series)
    latest_d = max(d for d in dates if d <= as_of) if any(
        d <= as_of for d in dates) else dates[-1]
    latest_v = series[latest_d]
    prior_d = max((d for d in dates if d < latest_d), default=None)

    m1_d = _nearest_before(series, latest_d - timedelta(days=30))
    y1_d = _nearest_before(series, latest_d - timedelta(days=365))

    values = [series[d] for d in dates]
    fmt = meta['fmt']
    hist = series
    if meta['freq'] in ('d', 'w'):
        hist = downsample(series)
    hist_dates = sorted(hist)

    entry = {
        'l': meta['l'], 'sec': meta['sec'], 'fmt': fmt,
        'suffix': meta.get('suffix', ''), 'good': meta['good'],
        'freq': meta['freq'],
        'latest': {'d': latest_d.isoformat(), 'v': _round(latest_v, fmt)},
        'prior': ({'d': prior_d.isoformat(),
                   'v': _round(series[prior_d], fmt)} if prior_d else None),
        'chg_1m': (_round(latest_v - series[m1_d], fmt) if m1_d else None),
        'chg_1y': (_round(latest_v - series[y1_d], fmt) if y1_d else None),
        'pctile': (round(percentile_rank(values, latest_v), 3)
                   if percentile_rank(values, latest_v) is not None else None),
        'pct_win': _window_label(dates),
        'z': (round(zscore(values, latest_v), 2)
              if zscore(values, latest_v) is not None else None),
        'hist': {'d': [d.isoformat() for d in hist_dates],
                 'v': [_round(hist[d], fmt) for d in hist_dates]},
    }
    if meta.get('zero_line'):
        entry['zero_line'] = True
    if meta.get('threshold') is not None:
        entry['threshold'] = meta['threshold']
    if meta.get('region'):
        entry['region'] = meta['region']
    # A series that stopped updating is still charted, but says so, and the
    # narrative is never handed it as a current reading.
    limit = STALE_AFTER_DAYS.get(meta['freq'])
    if limit is not None and (as_of - latest_d).days > limit:
        entry['stale'] = True
    return entry


CURVE_YEARS = {'1M': 1 / 12, '3M': 0.25, '6M': 0.5, '1Y': 1, '2Y': 2,
               '3Y': 3, '5Y': 5, '7Y': 7, '10Y': 10, '20Y': 20, '30Y': 30}


def _build_curve(fred, as_of):
    from data.fred_client import CMT_SERIES
    tenors = list(CMT_SERIES)
    snaps = {}
    for key, delta in (('now', 0), ('m1', 30), ('y1', 365)):
        target = as_of - timedelta(days=delta)
        curve = fred.fetch_cmt_curve(as_of=target, with_dates=True)
        if not curve:
            continue
        obs_dates = [curve[t][0] for t in tenors if t in curve]
        snaps[key] = {
            'd': max(obs_dates).isoformat() if obs_dates else None,
            'v': [round(curve[t][1], 3) if t in curve else None
                  for t in tenors],
        }
    if 'now' not in snaps:
        return None
    return {'tenors': tenors,
            'yrs': [round(CURVE_YEARS[t], 4) for t in tenors], **snaps}


def _board_base(dates, obs, latest_d, window, freq):
    """The base observation a window's change is measured from, or None."""
    if window is None:
        if freq != 'd':
            return None
        i = bisect_left(dates, latest_d)
        return dates[i - 1] if i > 0 else None
    if window == 'ytd':
        target = date(latest_d.year - 1, 12, 31)
    else:
        if freq != 'd' and window < 28:
            return None
        target = latest_d - timedelta(days=window)
    lookback = BOARD_BASE_LOOKBACK_DAYS if freq == 'd' else 45
    i = bisect_left(dates, target + timedelta(days=1))
    if i == 0:
        return None
    base = dates[i - 1]
    if (target - base).days > lookback:
        return None
    return base


def board_changes(obs, latest_d, unit, freq='d'):
    """{window: change} for one board row. Pure.

    'pct' rows move in percent, 'bp' rows (levels quoted in percent) in basis
    points. A window with no base observation is None."""
    dates = sorted(d for d in obs if d <= latest_d)
    last = obs[latest_d]
    out = {}
    for key, window in BOARD_WINDOWS:
        base = _board_base(dates, obs, latest_d, window, freq)
        if base is None or obs.get(base) is None:
            out[key] = None
        elif unit == 'bp':
            out[key] = round((last - obs[base]) * 100.0, 1)
        elif obs[base] > 0:
            out[key] = round((last / obs[base] - 1.0) * 100.0, 2)
        else:
            out[key] = None
    return out


def _board_spark(obs, latest_d, n=60):
    """The trailing year as at most ``n`` evenly spaced closes, last included."""
    cut = latest_d - timedelta(days=BOARD_SPARK_DAYS)
    ds = [d for d in sorted(obs) if cut <= d <= latest_d]
    if len(ds) > n:
        step = (len(ds) - 1) / (n - 1)
        ds = [ds[round(i * step)] for i in range(n)]
    return ds


def _board_row(meta, obs, as_of):
    """One board row (series-shaped, so the zoom dialog can chart it), or None."""
    obs = {d: v for d, v in obs.items() if d <= as_of and v is not None}
    if len(obs) < 2:
        return None
    if meta.get('invert'):
        obs = {d: 1.0 / v for d, v in obs.items() if v}
    freq = meta.get('freq', 'd')
    fmt = meta['fmt']
    latest_d = max(obs)
    dates = sorted(obs)
    prior_d = dates[-2]
    chg = board_changes(obs, latest_d, meta['unit'], freq)
    hist = downsample(obs) if freq == 'd' else obs
    hd = sorted(hist)
    sd = _board_spark(obs, latest_d)
    m1 = _nearest_before(obs, latest_d - timedelta(days=30))
    y1 = _nearest_before(obs, latest_d - timedelta(days=365))
    row = {
        'id': 'mb_' + meta['k'], 'k': meta['k'], 'l': meta['l'], 'fmt': fmt,
        'suffix': '', 'good': 'none', 'freq': freq, 'unit': meta['unit'],
        'src': BOARD_SOURCE[meta['src']],
        'latest': {'d': latest_d.isoformat(), 'v': _round(obs[latest_d], fmt)},
        'prior': {'d': prior_d.isoformat(), 'v': _round(obs[prior_d], fmt)},
        'chg': chg,
        'chg_1m': _round(obs[latest_d] - obs[m1], fmt) if m1 else None,
        'chg_1y': _round(obs[latest_d] - obs[y1], fmt) if y1 else None,
        'spark': [_round(obs[d], fmt) for d in sd],
        'hist': {'d': [d.isoformat() for d in hd],
                 'v': [_round(hist[d], fmt) for d in hd]},
    }
    limit = STALE_AFTER_DAYS.get(freq)
    if limit is not None and (as_of - latest_d).days > limit:
        row['stale'] = True
    return row


def _fx_obs(fx_store, ccy, start):
    """{date: USD per unit} from the FX store since ``start``, or {}."""
    if fx_store is None:
        return {}
    df = fx_store.frame(ccy)
    if df is None or 'rate' not in df:
        return {}
    s = df['rate'].dropna()
    return {ts.date(): float(v) for ts, v in s.items()
            if ts.date() >= start and v > 0}


def _build_board(fred, yahoo, fx_store, as_of, cache=None):
    """The Overview's market board, or None when no row has data.

    ``cache`` maps a FRED id or Yahoo symbol already fetched for the series
    cards to its raw closes, so a row the cards share costs no request. Each
    row fails alone."""
    cache = cache or {}
    start = as_of - timedelta(days=int(BOARD_HISTORY_YEARS * 365.25))
    panels = []
    for p in BOARD:
        rows = []
        for meta in p['rows']:
            try:
                src, sym = meta['src'], meta['sym']
                if src == 'fx':
                    raw = _fx_obs(fx_store, sym, start)
                elif sym in cache:
                    raw = cache[sym]
                elif src == 'yf':
                    raw = yahoo(sym, start) if yahoo else {}
                else:
                    raw = fred.fetch_series(sym, start=start) if fred else {}
                raw = {d: v for d, v in (raw or {}).items() if d >= start}
                row = _board_row(meta, raw, as_of) if raw else None
                if row:
                    rows.append(row)
            except Exception as e:
                print(f"  Market board row {meta['k']} skipped ({e}).")
        if rows:
            panels.append({'k': p['k'], 'l': p['l'], 'rows': rows})
    if not panels:
        return None
    return {'as_of': as_of.isoformat(), 'panels': panels}


def _board_summary(board):
    """The board without each row's long history, for the inline summary."""
    if not board:
        return None
    return {'as_of': board.get('as_of'),
            'panels': [dict(p, rows=[{k: v for k, v in r.items() if k != 'hist'}
                                     for r in p.get('rows') or []])
                       for p in board.get('panels') or []]}


def _sector_facts(sector_data, local_rs):
    """Compact per-sector facts (ETF momentum + local relative strength)
    for the sidecar, keyed by GICS sector name. Pure.

    ``sector_data`` is MacroClient.fetch_sector_data's sector-keyed dict
    (covers 10 sectors — its ETF map has no XLF); ``local_rs`` is
    compute_sector_rs_from_local's ETF-keyed dict (all 11). Either may be
    None. Returns None when nothing usable arrived.
    """
    from data.macro_client import SECTOR_ETF_MAP
    etf_map = dict(SECTOR_ETF_MAP, **{'Financial Services': 'XLF'})
    out = {}
    for sector, etf in etf_map.items():
        entry = {'etf': etf}
        metrics = (sector_data or {}).get(sector) or {}
        for k in ('return_3m', 'return_6m', 'rel_strength_3m',
                  'sma200_ratio', 'volatility_30d'):
            if metrics.get(k) is not None:
                entry[k] = metrics[k]
        rs = (local_rs or {}).get(etf) or {}
        for k in ('rs_1m', 'rs_3m', 'rs_6m', 'trend'):
            if rs.get(k) is not None:
                entry[k] = rs[k]
        if len(entry) > 1:
            out[sector] = entry
    return out or None


def make_narrative_client():
    """Config-driven Claude narrative client, or None when disabled.

    Central seam so analyze_stock and rescore_and_render construct the
    client identically; scripts/config.py stays the single home for the
    tunables (data/ never imports scripts/).
    """
    from scripts.config import (CLAUDE_NARRATIVE_ENABLED,
                                CLAUDE_NARRATIVE_MAX_TOKENS,
                                CLAUDE_NARRATIVE_MODEL)
    if not CLAUDE_NARRATIVE_ENABLED:
        return None
    from data.claude_narrative import ClaudeNarrativeClient
    return ClaudeNarrativeClient(model=CLAUDE_NARRATIVE_MODEL,
                                 max_tokens=CLAUDE_NARRATIVE_MAX_TOKENS)


# Real GDP by expenditure, for the Overview's GDP card. Each part carries its
# nominal dollars ($bn, annual rate; several ids are summed) and its
# contribution to real growth (percentage points, annual rate), as BEA
# publishes both. These are not MACRO_SERIES: each would become a chart card
# on Growth & Labor. ``sign`` is -1 for imports, which are taken off GDP (BEA's
# contribution already carries that sign; its dollars do not).
GDP_TOTAL = 'GDP'
GDP_GROWTH = 'A191RL1Q225SBEA'
GDP_PARTS = [
    dict(k='consumer', l='Consumer spending', usd=('PCEC',), pp='DPCERY2Q224SBEA', parts=[
        dict(k='services', l='Services', usd=('PCESV',), pp='DSERRY2Q224SBEA'),
        dict(k='goods', l='Goods', usd=('PCDG', 'PCND'), pp='DGDSRY2Q224SBEA'),
    ]),
    dict(k='investment', l='Investment', usd=('GPDI',), pp='A006RY2Q224SBEA', parts=[
        dict(k='business', l='Business', usd=('PNFI',), pp='A008RY2Q224SBEA'),
        dict(k='housing', l='Housing', usd=('PRFI',), pp='A011RY2Q224SBEA'),
        dict(k='inventories', l='Inventories', usd=('CBI',), pp='A014RY2Q224SBEA'),
    ]),
    dict(k='government', l='Government', usd=('GCE',), pp='A822RY2Q224SBEA', parts=[
        dict(k='federal', l='Federal', usd=('FGCE',), pp='A823RY2Q224SBEA'),
        dict(k='state_local', l='State & local', usd=('SLCE',), pp='A829RY2Q224SBEA'),
    ]),
    dict(k='net_exports', l='Net exports', usd=('NETEXP',), pp='A019RY2Q224SBEA', parts=[
        dict(k='exports', l='Exports', usd=('EXPGS',), pp='A020RY2Q224SBEA'),
        dict(k='imports', l='Imports', usd=('IMPGS',), pp='A021RY2Q224SBEA', sign=-1),
    ]),
]
# The industries whose companies mostly sell into a part, for the card's link
# to the screener (Yahoo's names, as rows carry them; the tests pin them).
# Hand-picked, and only a guide: GDP counts who spends, an industry what is
# sold. State & local, inventories, exports and imports have no industries
# that stand for them, so they carry none.
GDP_INDUSTRIES = {
    'services': [
        'Restaurants', 'Lodging', 'Resorts & Casinos', 'Gambling',
        'Travel Services', 'Airlines', 'Medical Care Facilities',
        'Healthcare Plans', 'Telecom Services', 'Entertainment',
        'Personal Services', 'Education & Training Services',
    ],
    'goods': [
        'Auto Manufacturers', 'Auto & Truck Dealerships',
        'Recreational Vehicles', 'Apparel Retail', 'Apparel Manufacturing',
        'Footwear & Accessories', 'Luxury Goods', 'Department Stores',
        'Discount Stores', 'Specialty Retail', 'Internet Retail',
        'Grocery Stores', 'Packaged Foods', 'Beverages - Non-Alcoholic',
        'Beverages - Brewers', 'Beverages - Wineries & Distilleries',
        'Confectioners', 'Tobacco', 'Household & Personal Products',
        'Furnishings, Fixtures & Appliances', 'Consumer Electronics',
        'Leisure',
    ],
    'business': [
        'Specialty Industrial Machinery', 'Electrical Equipment & Parts',
        'Farm & Heavy Construction Machinery', 'Engineering & Construction',
        'Computer Hardware', 'Communication Equipment',
        'Software - Application', 'Software - Infrastructure',
    ],
    'housing': [
        'Residential Construction', 'Building Products & Equipment',
        'Building Materials', 'Home Improvement Retail',
    ],
    'federal': [
        'Aerospace & Defense',
    ],
}
GDP_LOOKBACK_DAYS = 800
# How far the parts may miss the whole (rounding) before they are not shown.
GDP_SHARE_TOLERANCE = 0.3
GDP_CONTRIB_TOLERANCE = 0.15


def _build_gdp(fred, as_of):
    """GDP's four parts and what each is made of, for the latest quarter every
    series has. None when a series is missing or the parts do not add up to
    the whole, so a half-updated release never shows."""
    nodes = [n for p in GDP_PARTS for n in (p, *p['parts'])]
    ids = {GDP_TOTAL, GDP_GROWTH} | {n['pp'] for n in nodes}
    ids |= {i for n in nodes for i in n['usd']}
    start = as_of - timedelta(days=GDP_LOOKBACK_DAYS)
    obs = {}
    for sid in sorted(ids):
        # One dropped request would cost the whole card, so ask twice.
        raw = (fred.fetch_series(sid, start=start)
               or fred.fetch_series(sid, start=start, force=True) or {})
        obs[sid] = {d: v for d, v in raw.items()
                    if start <= d <= as_of and v is not None}
        if not obs[sid]:
            return None
    common = set.intersection(*(set(o) for o in obs.values()))
    if not common:
        return None
    q = max(common)
    total, growth = obs[GDP_TOTAL][q], obs[GDP_GROWTH][q]
    if total <= 0:
        return None

    def entry(node):
        usd = node.get('sign', 1) * sum(obs[i][q] for i in node['usd'])
        out = {'k': node['k'], 'l': node['l'], 'usd': round(usd, 1),
               'share': round(usd / total * 100, 3),
               'contrib': round(obs[node['pp']][q], 2)}
        if node['k'] in GDP_INDUSTRIES:
            out['industries'] = list(GDP_INDUSTRIES[node['k']])
        return out

    def adds_up(parts, share, contrib):
        return (abs(sum(p['share'] for p in parts) - share) <= GDP_SHARE_TOLERANCE
                and abs(sum(p['contrib'] for p in parts) - contrib)
                <= GDP_CONTRIB_TOLERANCE)

    parts = []
    for node in GDP_PARTS:
        part = entry(node)
        kids = [entry(n) for n in node['parts']]
        part['parts'] = kids if adds_up(kids, part['share'], part['contrib']) else []
        parts.append(part)
    if not adds_up(parts, 100.0, growth):
        return None
    return {'d': q.isoformat(), 'q': f'Q{(q.month - 1) // 3 + 1} {q.year}',
            'usd': round(total, 1), 'growth': round(growth, 1), 'parts': parts}


def build_macro_payload(fred, regime_result=None, macro_adj=None, as_of=None,
                        sector_data=None, local_rs=None,
                        narrative_client=None, yahoo=None,
                        fx_store=None):
    """Fetch, transform and package everything the Macro Outlook tab needs.

    Returns {'summary': small-inline-dict, 'sidecar': macro.json-dict}, or
    None when too little data arrived to be worth a tab (offline, FRED down).
    Individual series failures are skipped — a partial dashboard beats none.

    When ``narrative_client`` is provided (see make_narrative_client), a
    Claude-written narrative of the economy and its per-sector implications
    is attached to the sidecar and summary; any failure there degrades to a
    dashboard without prose, never to no dashboard.

    ``yahoo`` (``fn(symbol, start) -> {date: value}``, e.g.
    data.macro_client.fetch_yahoo_closes) serves the series that carry a
    ``yf`` symbol; without it they are skipped, as a FRED series that returns
    nothing is.

    ``fx_store`` (data.fx_store.FXStore) serves the market board's currency
    rows; without it they are left out. The board's other rows reuse the
    closes fetched for the series cards where they overlap.
    """
    as_of = as_of or date.today()
    daily_start = as_of - timedelta(days=int(DAILY_HISTORY_YEARS * 365.25))

    series_out = {}
    fetched = {}
    for meta in MACRO_SERIES:
        try:
            if meta.get('years'):
                start = as_of - timedelta(days=int(meta['years'] * 365.25))
            else:
                start = daily_start if meta['freq'] in ('d', 'w') else None
            if meta.get('yf'):
                raw = yahoo(meta['yf'], start) if yahoo else {}
            else:
                raw = fred.fetch_series(meta['id'], start=start)
            if raw and meta.get('years'):
                # The client may answer from a cached fuller history (any
                # earlier fetch without a start), so the window is enforced
                # here, not left to the request.
                raw = {d: v for d, v in raw.items() if d >= start}
            if not raw:
                continue
            fetched[meta.get('yf') or meta['id']] = raw
            entry = _build_series_entry(meta, raw, as_of)
            if entry:
                series_out[meta['id']] = entry
        except Exception as e:
            print(f"  Macro series {meta['id']} skipped ({e}).")

    # Counted over FRED series only: seven come from Yahoo (gold, silver and
    # the five international markets), enough on their own to clear the bar,
    # and a Yahoo-only build is a FRED outage, which the re-render answers
    # with the sidecar it already has rather than a dashboard of seven cards.
    if sum(1 for m in MACRO_SERIES
           if m['id'] in series_out and not m.get('yf')) \
            < MIN_SERIES_FOR_DASHBOARD:
        return None

    try:
        curve = _build_curve(fred, as_of)
    except Exception:
        curve = None

    try:
        rec = recession_bands(fred.fetch_series('USREC'))
    except Exception:
        rec = []

    oas_buckets = None
    try:
        now_b = fred.fetch_bucket_oas(as_of=as_of)
        m1_b = fred.fetch_bucket_oas(as_of=as_of - timedelta(days=30))
        if now_b:
            oas_buckets = {'now': {k: round(v, 2) for k, v in now_b.items()},
                           'm1': {k: round(v, 2) for k, v in m1_b.items()}}
    except Exception:
        pass

    regime = None
    if regime_result:
        regime = dict(regime_result)
        if macro_adj:
            regime['adjustments'] = macro_adj

    sections = [dict(s, ids=[m['id'] for m in MACRO_SERIES
                             if m['sec'] == s['k'] and m['id'] in series_out])
                for s in SECTIONS]

    sidecar = {
        'as_of': as_of.isoformat(),
        'keyed': bool(getattr(fred, 'available', False)),
        'regime': regime,
        'recessions': rec,
        'sections': sections,
        'series': series_out,
        'curve': curve,
        'oas_buckets': oas_buckets,
    }

    try:
        board = _build_board(fred, yahoo, fx_store, as_of, cache=fetched)
    except Exception as e:
        print(f"  Market board skipped ({e}).")
        board = None
    if board:
        sidecar['board'] = board

    try:
        gdp = _build_gdp(fred, as_of)
    except Exception as e:
        print(f"  GDP breakdown skipped ({e}).")
        gdp = None
    if gdp:
        sidecar['gdp'] = gdp

    sector_facts = _sector_facts(sector_data, local_rs)
    if sector_facts:
        sidecar['sector_data'] = sector_facts

    if narrative_client is not None:
        try:
            narrative = narrative_client.generate(sidecar)
        except Exception as e:
            print(f"  Macro narrative skipped ({e}).")
            narrative = None
        if narrative:
            sidecar['narrative'] = narrative

    return {'summary': _summary_of(sidecar), 'sidecar': sidecar}


def _tile_of(sid, s):
    """One Overview tile from a sidecar series entry.

    ``spark_d`` carries the dates behind ``spark`` so the tile's sparkline can
    name the observation the pointer is on. The two are sliced from the same
    history with the same bound and stay index-aligned.
    """
    hist = s.get('hist', {})
    return {'id': sid, 'l': s['l'], 'fmt': s['fmt'],
            'suffix': s.get('suffix', ''), 'good': s['good'],
            'latest': s['latest'], 'chg_1m': s['chg_1m'],
            'pctile': s['pctile'], 'pct_win': s['pct_win'],
            'freq': s.get('freq'),
            'spark': (hist.get('v') or [])[-SPARK_POINTS:],
            'spark_d': (hist.get('d') or [])[-SPARK_POINTS:]}


def _intl_of(series):
    """The International card's data grid: per region, each series' latest
    reading and 1-year change, no history. Inline so the card paints at first
    render, and what it shows when there is no narrative. Pure."""
    out = []
    for r in REGIONS:
        items = []
        for meta in MACRO_SERIES:
            s = series.get(meta['id'])
            if meta.get('region') != r['k'] or not s:
                continue
            # An equity row is already a 1-year return; its change over a
            # year (MCHI -24.0%, "-57.5% 1Y") reads as a second return.
            item = {'id': meta['id'], 'l': s['l'], 'fmt': s['fmt'],
                    'suffix': s.get('suffix', ''), 'good': s['good'],
                    'latest': s['latest'],
                    'chg_1y': None if meta.get('yf') else s.get('chg_1y')}
            if s.get('stale'):
                item['stale'] = True
            items.append(item)
        if items:
            out.append({'k': r['k'], 'l': r['l'], 'items': items})
    return out


def _summary_of(sidecar):
    """The small inline summary (regime, Overview tiles, the International
    card's grid) for a sidecar.

    sector_data stays in the sidecar only: it is narrative input, and the
    sector-tab ETF figures that once read it inline are gone."""
    series = (sidecar or {}).get('series') or {}
    tiles = [_tile_of(sid, series[sid]) for sid in OVERVIEW_IDS if sid in series]
    return {'as_of': sidecar.get('as_of'), 'regime': sidecar.get('regime'),
            'tiles': tiles, 'intl': _intl_of(series),
            'narrative': sidecar.get('narrative'),
            'board': _board_summary(sidecar.get('board'))}


def summary_from_sidecar(sidecar):
    """Rebuild the inline summary from an existing macro.json.

    The re-render path (scripts/rescore_and_render.py) reuses the sidecar the
    main run already wrote when a fresh FRED build isn't available, so a
    network blip during a re-render cannot delete a tab that was working
    minutes earlier. Returns None for an empty or unusable sidecar.
    """
    if not sidecar or not sidecar.get('series'):
        return None
    return _summary_of(sidecar)
