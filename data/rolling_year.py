"""Restate a filer's annual figures as the latest four quarters.

The pipeline reads annual reports only, so late in the year its figures are
over twelve months old. ``roll`` rewrites a companyfacts blob so every reader
of annual values sees twelve-month windows ending at the newest quarter filed
instead. Every fiscal year moves by the same number of quarters, so growth
rates still compare windows a year apart:

  flow       fiscal year + this year to date - the same months a year earlier
  balance    the balance at that quarter end
  average    (weighted shares) the year-to-date average

Both year-to-date figures come from the same 10-Q, under the same tag as the
annual figure. An older year a 10-Q cannot settle is pro-rated between its two
fiscal years; the newest year keeps its annual figure. A company whose newest
CORE figures cannot all be rolled is left on annual figures entirely, so its ratios never mix periods.
"""
from bisect import bisect_left
from datetime import date, timedelta

CORE = ('revenue', 'net_income', 'operating_income', 'operating_cash_flow', 'pretax_income',
        'net_interest_income', 'noninterest_income')
# Can be negative, so an alias is not checked against the annual figure's size.
SIGNED = ('net_income', 'operating_income', 'operating_cash_flow', 'pretax_income')
ANNUAL, QUARTERLY = ('10-K', '10-KT'), ('10-Q', '10-QT')
SLACK = 10                       # days a 52/53-week calendar moves
SPLIT_GAP = 1.4                  # a restated per-share figure this far off is a split


def _day(s):
    return date.fromisoformat(s)


def _near(days, target, slack=SLACK):
    """The date in sorted *days* closest to *target*, or None."""
    i = bisect_left(days, target)
    best = min(days[max(0, i - 1):i + 1], key=lambda d: abs((d - target).days), default=None)
    return best if best is not None and abs((best - target).days) <= slack else None


def _year_back(d, n):
    return d - timedelta(days=round(365.25 * n))


def windows(facts, ends):
    """``{fiscal year: (fiscal year end, rolled end)}``, or None when no
    quarter has been filed since the newest annual report."""
    if not ends:
        return None
    ends = {fy: _day(e) for fy, e in ends.items()}
    last = max(ends.values())
    quarters, newest = set(), None
    for tag in ('Assets', 'NetIncomeLoss', 'ProfitLoss', 'StockholdersEquity',
                'NetCashProvidedByUsedInOperatingActivities', 'LiabilitiesAndStockholdersEquity'):
        for entries in ((facts['facts'].get('us-gaap') or {}).get(tag) or {}).get('units', {}).values():
            for e in entries:
                if e.get('form') not in QUARTERLY or not e.get('end'):
                    continue
                end = _day(e['end'])
                quarters.add(end)
                if e.get('start') and abs((_day(e['start']) - last).days - 1) <= SLACK \
                        and 75 <= (end - last).days <= 290:
                    newest = max(newest or end, end)
    if newest is None:
        return None
    quarters, gap = sorted(quarters), (newest - last).days
    out = {}
    for fy, end in ends.items():
        target = end + timedelta(days=gap)
        out[fy] = (end, newest if end == last else _near(quarters, target) or target)
    return out


def _annual(e, end):
    """An entry SECXBRLClient._extract_annual_values would read for *end*."""
    return e.get('form') in ANNUAL[:1] and e.get('fp') in ('FY', 'CY') and e.get('fy') is not None \
        and end.year - e['fy'] in (0, 1)


def _latest(entries):
    return max(entries, key=lambda e: e.get('filed') or '') if entries else None


def _year_to_date(entries, start, end):
    return [e for e in entries if e.get('form') in QUARTERLY and e.get('start') and e.get('end')
            and e.get('val') is not None and abs((_day(e['start']) - start).days) <= SLACK
            and abs((_day(e['end']) - end).days) <= SLACK]


def _year_to_date_pair(entries, end, q_end):
    """The months since *end* and the same months a year earlier, from one
    filing when it has both: ``(now, before, first-filed before)`` or None."""
    one = timedelta(days=1)
    now = _year_to_date(entries, end + one, q_end)
    before = _year_to_date(entries, _year_back(end, 1) + one, _year_back(q_end, 1))
    if not now or not before:
        return None
    old = {e.get('accn'): e for e in before}
    pairs = [(e, old[e.get('accn')]) for e in now if e.get('accn') in old]
    pair = max(pairs, key=lambda p: p[0].get('filed') or '') if pairs else (_latest(now), _latest(before))
    return *pair, min(before, key=lambda e: e.get('filed') or '')


def _roll_tag(entries, unit, win):
    """``(entries with the rolled fiscal years in place of the filed ones,
    {fiscal year: how})`` for one tag and unit."""
    annual, instants = {}, {}
    for e in entries:
        if e.get('val') is None or not e.get('end'):
            continue
        end = _day(e['end'])
        if not e.get('start'):
            instants.setdefault(end, []).append(e)
            continue
        days = (end - _day(e['start'])).days
        if 340 <= days <= 400 and _annual(e, end):
            annual.setdefault(end, []).append(e)
    flow = bool(annual)
    if not flow and (not instants or unit == 'shares'):
        return entries, {}       # share balances are read by date already
    inst_days = sorted(instants)
    base = {}
    for fy, (end, _q) in win.items():
        got = annual.get(end) if flow else [
            e for e in instants.get(end, ()) if _annual(e, end)]
        if got:
            base[fy] = _latest(got)
    if not base:
        return entries, {}

    made, how = [], {}
    for fy, fy_entry in base.items():
        end, q_end = win[fy]
        one = timedelta(days=1)
        value = None
        if not flow:
            at = _near(inst_days, q_end)
            if at:
                value, how[fy] = _latest(instants[at])['val'], 'exact'
        else:
            if unit == 'shares':
                now = _year_to_date(entries, end + one, q_end)
                if now:
                    value, how[fy] = _latest(now)['val'], 'exact'
            else:
                pair = _year_to_date_pair(entries, end, q_end)
                if pair:
                    filed = fy_entry['val']
                    if unit.endswith('/shares'):
                        # The 10-K may predate a split the 10-Q restates.
                        ratio = pair[1]['val'] / pair[2]['val'] if pair[2]['val'] else 1.0
                        if ratio > 0 and not 1 / SPLIT_GAP < ratio < SPLIT_GAP \
                                and (fy_entry.get('filed') or '') < (pair[0].get('filed') or ''):
                            filed *= ratio
                    value, how[fy] = filed + pair[0]['val'] - pair[1]['val'], 'exact'
        if value is None and fy + 1 in base:
            share = min(1.0, (q_end - end).days / 365.0)
            value = fy_entry['val'] * (1 - share) + base[fy + 1]['val'] * share
            how[fy] = 'prorated'
        if value is None:
            value, how[fy] = fy_entry['val'], 'annual'
        new = {**fy_entry, 'val': value, 'end': q_end.isoformat(), 'fy': fy, 'fp': 'FY',
               'form': '10-K', 'rolled': how[fy]}
        new.pop('frame', None)
        if flow:
            new['start'] = (_year_back(q_end, 1) + one).isoformat()
        made.append(new)
    rolled = {win[fy][0].isoformat() for fy in base}
    kept = [e for e in entries if not (e.get('form') in ANNUAL and e.get('fp') in ('FY', 'CY')
                                       and e.get('end') in rolled
                                       and (not flow or (e.get('start') and 340 <= (_day(e['end']) - _day(e['start'])).days <= 400)))]
    return kept + made, how


def _from_alias(concept, tag, tags, gaap, filed, ccy, how, newest, end, q_end, skip):
    """Roll *tag*'s newest year with another tag's quarters. A filer can change
    tags between its 10-K and the next 10-Q: in 2018 nearly half moved to the new
    revenue tags. Only the change is taken, so an alias that is a slice of the
    total still moves it the right way."""
    found = []
    for other in tags:
        if other == tag or other in skip:
            continue
        pair = _year_to_date_pair(filed.get(other, {}).get('units', {}).get(ccy, ()), end, q_end)
        if pair:
            found.append(pair)
    if not found:
        return
    now, before, _first = max(found, key=lambda p: p[1]['val']) if concept == 'revenue' else found[0]
    for e in gaap[tag]['units'][ccy]:
        if e.get('rolled') == 'annual' and e['fy'] == newest:
            year = before['val'] * 365.0 / (q_end - end).days
            if concept not in SIGNED and not (e['val'] and 0.5 <= year / e['val'] <= 2):
                return
            e['val'], e['rolled'] = e['val'] + now['val'] - before['val'], 'alias'
            how[tag][newest] = 'alias'


def roll(facts, client):
    """``(facts, info)``. *info* has ``rolled`` (bool), ``why`` when not, and
    the newest fiscal year end and the quarter end it moved to."""
    ccy = client.reporting_currency(facts)
    ends = client.fiscal_year_ends(facts, ccy)
    win = windows(facts, ends)
    if win is None:
        return facts, {'rolled': False, 'why': 'no quarter since the annual report'}
    newest = max(win)
    end, q_end = win[newest]
    gaap, how = {}, {}
    for tag, body in (facts['facts'].get('us-gaap') or {}).items():
        units = {}
        for unit, entries in body.get('units', {}).items():
            units[unit], h = _roll_tag(entries, unit, win)
            if h and unit == ccy:
                how[tag] = h
        gaap[tag] = {**body, 'units': units}
    tags = dict(client._TAXONOMIES)['us-gaap']
    filed = facts['facts'].get('us-gaap') or {}
    for concept, names in tags.items():
        if concept == 'capex':           # its tags are separate lines, not aliases
            continue
        for t in names:
            if how.get(t, {}).get(newest) == 'annual' and any(
                    e.get('rolled') and e.get('start') for e in gaap[t]['units'][ccy]):
                _from_alias(concept, t, names, gaap, filed, ccy, how, newest, end, q_end, client._FALLBACK_TAGS)
    for concept in CORE:
        before = client._extract_concept_annual(facts, concept, units_key=ccy)[0].get(newest)
        if before is None:
            continue
        source = [t for t in tags.get(concept, ()) if how.get(t, {}).get(newest)
                  and any(e.get('val') == before and e.get('end') == end.isoformat()
                          for e in facts['facts']['us-gaap'][t]['units'][ccy])]
        if not any(how[t][newest] in ('exact', 'alias') for t in source):
            return facts, {'rolled': False, 'why': f'{concept} has no matching quarters'}
    return ({**facts, 'facts': {**facts['facts'], 'us-gaap': gaap}},
            {'rolled': True, 'fiscal_year_end': end.isoformat(), 'through': q_end.isoformat(), 'how': how})
