# data/kept_companies.py
"""No company is ever dropped from the results (owner's rule, 2026-12-15).

A company can leave the nightly snapshot: it stops trading, or a night has no
WACC for it, after which nothing carries it forward again. The snapshot must
stay what the run measured, because about a hundred readers (sector medians,
profit pools, the backtest, alerts, the paper account) treat its rows as live.
So the company is kept beside it instead: ``output/kept_companies.json`` holds
the last known figures of every company any snapshot has shown.

- One that still trades goes back into the next run (``reentry_tickers``).
- One that does not is listed, marked, in the report and in ``app/kept.json``
  (``kept_rows``), and counts in nothing.

A second share line of a company with a live row, or a company now listed
under another ticker, is not a lost company: both are recognised by CIK, else
by name. The file can be rebuilt from the archived snapshots at any time
(``scripts/kept_companies.py rebuild``).
"""
import json
import math
import os
import re

from data.issuers import is_otc_preferred_symbol

VERSION = 1
FILENAME = 'kept_companies.json'
IDENTITY = ('company_name', 'sector', 'industry', 'country')
FIGURES = ('price', 'mcap', '_composite_score', '_fv_effective', 'mos', 'roic', 'pe')

_NAME_NOISE = re.compile(
    r'\b(inc|incorporated|corp|corporation|company|co|ltd|limited|plc|s\.?a|ag|n\.?v|se|the|'
    r'holdings?|hldgs?|group|class [abc]|adr)\b|[^a-z0-9]')
_MIN_NAME = 4        # shorter leftovers ("BP") say too little to match on


def registry_path(results_dir):
    return os.path.join(results_dir or '.', FILENAME)


def empty():
    return {'version': VERSION, 'companies': {}}


def load(path):
    """The registry at *path*, or None when it is absent or unreadable."""
    try:
        with open(path, encoding='utf-8') as f:
            reg = json.load(f)
    except (OSError, ValueError):
        return None
    if (not isinstance(reg, dict) or reg.get('version') != VERSION
            or not isinstance(reg.get('companies'), dict)):
        return None
    return reg


def save(reg, path):
    tmp = f'{path}.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(reg, f, separators=(',', ':'), sort_keys=True, allow_nan=False)
    os.replace(tmp, path)


def _figure(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(f'{v:.6g}')


def entry(row, seen):
    """The kept copy of a snapshot *row* last seen on *seen* (ISO date)."""
    out = {'seen': seen}
    out.update({k: row[k] for k in IDENTITY if row.get(k)})
    for k in FIGURES:
        v = _figure(row.get(k))
        if v is not None:
            out[k] = v
    return out


def record(reg, rows, seen, issuer_map=None):
    """Note every row of the *seen* snapshot in *reg*, in place. An entry from
    a later snapshot is left alone, so the order of calls does not matter."""
    companies = reg['companies']
    for r in rows or ():
        tk = r.get('ticker') if isinstance(r, dict) else None
        if not tk:
            continue
        old = companies.get(tk) or {}
        if old.get('seen', '') > seen:
            continue
        new = entry(r, seen)
        # A throttled night can blank the identity; the CIK is only known
        # while SEC still lists the ticker. Keep what was known before.
        for k in (*IDENTITY, 'cik'):
            if old.get(k) and not new.get(k):
                new[k] = old[k]
        cik = ((issuer_map or {}).get(str(tk).upper()) or {}).get('cik')
        if cik:
            new['cik'] = str(cik)
        if is_otc_preferred_symbol(tk, issuer_map) or old.get('preferred'):
            new['preferred'] = True
        companies[tk] = new
    return reg


def _name_key(name):
    key = _NAME_NOISE.sub('', str(name or '').lower())
    return key if len(key) >= _MIN_NAME else None


def missing(reg, live_rows, as_of):
    """``{ticker: entry}``: companies *reg* knows by *as_of* (ISO date) that
    *live_rows* no longer shows, one line per company."""
    companies = (reg or {}).get('companies') or {}
    live, ciks, names = set(), set(), set()
    for r in live_rows or ():
        tk = r.get('ticker')
        if not tk:
            continue
        live.add(tk)
        live.update(r.get('listing_aliases') or ())
        ciks.add((companies.get(tk) or {}).get('cik'))
        names.add(_name_key(r.get('company_name')))
    ciks.discard(None)
    names.discard(None)
    gone = [(tk, e) for tk, e in companies.items()
            if tk not in live and not e.get('preferred') and e.get('seen', '') <= as_of
            and e.get('cik') not in ciks and _name_key(e.get('company_name')) not in names]
    # The most recently seen line stands for the company, then the largest.
    gone.sort(key=lambda t: t[0])
    gone.sort(key=lambda t: (t[1].get('seen', ''), t[1].get('mcap') or 0), reverse=True)
    out, seen_keys = {}, set()
    for tk, e in gone:
        keys = {k for k in (e.get('cik'), _name_key(e.get('company_name'))) if k}
        if keys & seen_keys:
            continue
        seen_keys |= keys
        out[tk] = e
    return out


def reentry_tickers(reg, prior_rows, as_of, is_trading):
    """Missing companies that still trade, sorted: the run analyses them
    again. *is_trading(ticker)* must rest on recent prices, not on the
    absence of a stop: when the price store cannot be read, nobody re-enters
    rather than every dead company at once."""
    return sorted(t for t in missing(reg, prior_rows, as_of) if is_trading(t))


def kept_rows(reg, live_rows, as_of, stopped=None, stopped_rows=()):
    """The marked list, newest departures first.

    *stopped* is ``{ticker: (last_bar, lag)}`` over the missing companies.
    *stopped_rows* are rows of tonight's snapshot the report leaves out for
    the same reason; they are listed too, whatever the registry holds.
    ``status`` is ``stopped`` (no price for over two weeks; ``since`` is the
    last price) or ``no_data`` (``since`` is the last snapshot with it)."""
    stopped = stopped or {}
    reg = reg or empty()
    tonight = empty()
    record(tonight, stopped_rows, as_of)
    merged = {'version': VERSION,
              'companies': {**reg['companies'],
                            **{t: {**(reg['companies'].get(t) or {}), **e}
                               for t, e in tonight['companies'].items()}}}
    out = []
    for tk, e in missing(merged, live_rows, as_of).items():
        bar = (stopped.get(tk) or (None,))[0]
        out.append({'ticker': tk, 'status': 'stopped' if bar else 'no_data',
                    'since': bar or e['seen'], 'last_seen': e['seen'],
                    **{k: e.get(k) for k in (*IDENTITY, *FIGURES)}})
    out.sort(key=lambda r: r['ticker'])
    out.sort(key=lambda r: r['since'], reverse=True)
    return out
