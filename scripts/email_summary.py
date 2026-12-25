#!/usr/bin/env python3
"""Email the nightly run's summary to the owner's inbox.

``run_daily.sh`` calls this from ``finish()``, right after it writes
``output/run_summary_<RUNDATE>.json``, so every run that reaches the end of
the script mails its outcome — ok, degraded, failed or a market-closed skip —
whether or not the Claude scheduled task that launched it finishes its own
summary. A run that dies before ``finish()`` (killed, crashed, refused by the
lock) sends nothing.

The digest is built from two files the run already writes: the summary JSON
(status, each step's rc and duration, notes) and the daily log, from which it
lifts the report sections the runbook
(``scheduled-tasks/daily-stock-analysis/SKILL.md``) asks about: gate N/A
coverage, the momentum check, the portfolio report's flags, portfolio alerts,
the store and database checks, coverage, run quality and the publish result.
The log is appended to by every ``--from`` resume of a date, so each section
is taken from its last occurrence.

The email is HTML only (no plain-text part): a status header, section
headings, and real tables for the checks, momentum by score band, gate N/A
coverage and the steps, in light or dark mode to match the reader's system.
``--print`` shows the same digest as plain text in a terminal.

Mail goes through SMTP with STARTTLS (or implicit TLS on port 465). The
defaults fit iCloud Mail, which needs an app-specific password, never the
Apple ID password. Settings come from the environment (``run_daily.sh``
exports ``.env``):

    SMTP_USER            sender login, also the From address
    SMTP_APP_PASSWORD    app-specific password
    SMTP_HOST            default smtp.mail.me.com
    SMTP_PORT            default 587 (465 = implicit TLS)
    EMAIL_TO             recipient, default SMTP_USER
    EMAIL_SUMMARY=0      turns the email off

Without SMTP_USER/SMTP_APP_PASSWORD it prints why and exits 0, so a dev box
behaves as before. Stdlib only.

    python scripts/email_summary.py --date 2026-11-02
    python scripts/email_summary.py --date 2026-11-02 --print   # show, do not send
    python scripts/email_summary.py --date 2026-11-02 --print --html /tmp/s.html  # preview the HTML
"""
import argparse
import html
import json
import os
import re
import smtplib
import ssl
import sys
import time
from email.message import EmailMessage

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGDIR = os.path.expanduser('~/Library/Logs/StockModel')
DEFAULT_HOST = 'smtp.mail.me.com'
DEFAULT_PORT = 587
SEND_ATTEMPTS = 2
RETRY_WAIT_SEC = 30

# The runbook's thresholds (SKILL.md, Step 3).
SECTOR_LIMIT_PCT = 35.0
CORR_LIMIT = 0.85
DRAWDOWN_LIMIT_PCT = -50.0
MOMENTUM_R_LIMIT = 0.15
MOMENTUM_P_LIMIT = 0.05
# BUY/LEAN BUY's mean trailing return has to beat HOLD/PASS's by this much
# (percentage points) to count as "clearly higher".
MOMENTUM_GAP_PP = 5.0
# The portfolio report's drawdown table covers BUY and LEAN BUY and prints
# no rating, only the composite; the rating is the composite's bucket alone
# (scripts/scoring.py, rating_threshold_buy), so a BUY is a score of 57 up.
BUY_SCORE = 57.0
# The email names score lines, never rating names (no BUY / HOLD wording).
LEAN_SCORE = 39.0

_START = re.compile(r'^--- \[(\w+)\] \d\d:\d\d:\d\d: ')
_END = re.compile(r'^--- \[(\w+)\] rc=')
_EARNINGS = re.compile(r'^\s*(?:WATCH|NOTABLE)\s+(\S+) reports earnings on \d{4}-(\d\d-\d\d)\s*$')
_BUCKET = re.compile(r'^(BUY|LEAN BUY|HOLD|PASS)\s+(\d+)\s+(-?[\d.]+)%')
_SPEARMAN = re.compile(r'Spearman r = ([+-]?[\d.]+)\s+\(p=([\d.]+)\)')
_SECTOR_ROW = re.compile(r'^\s{2}(\S.*?)\s{2,}(\d+)\s+([\d.]+)%')
_PAIR = re.compile(r'\*\*\*\s+(\S+) <-> (\S+)\s+r = ([\d.]+)')
_DRAWDOWN = re.compile(r'^\s{2}(\S+)\s+.*?\s(-?[\d.]+)%\s.*?\s([\d.]+)\s+\*\*\* SEVERE DROP')


# ---------------------------------------------------------------- log parsing
def log_sections(text):
    """{step name: [lines]} for each ``--- [name]`` block, last occurrence wins.

    A block runs from its start line to its ``rc=`` line; a ``[run_daily]``
    line straight after it (a note the step's failure raised) is kept too."""
    sections, cur, name = {}, None, None
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _START.match(line)
        if m:
            name, cur = m.group(1), []
        elif cur is not None and _END.match(line):
            j = i + 1
            while j < len(lines) and lines[j].startswith('[run_daily]'):
                cur.append(lines[j])
                j += 1
            sections[name] = cur
            cur = name = None
        elif cur is not None:
            cur.append(line)
        i += 1
    return sections


def _strip_logging(line):
    """'2026-11-02 22:26:21,727 WARNING analyze_stock: RUN QUALITY: x' -> 'RUN QUALITY: x'."""
    k = line.find('RUN QUALITY:')
    return line[k:] if k >= 0 else line.strip()


def run_quality(sections):
    lines = sections.get('analyze') or []
    rq = [_strip_logging(ln) for ln in lines if 'RUN QUALITY:' in ln]
    skip = [ln.strip() for ln in lines if 'Screen skip cache:' in ln and 'without a fetch' in ln]
    return rq, skip[-1:] if skip else []


def gate_block(lines):
    """The gate N/A table as printed, plus its JUMP rows."""
    body = [ln for ln in lines if ln.strip()]
    jumps = [ln.strip() for ln in body if 'JUMP' in ln and '⚠' in ln]
    return body, jumps


def momentum(lines):
    """Bucket rows, the Spearman line and the runbook's two momentum flags."""
    buckets = {}
    for ln in lines:
        m = _BUCKET.match(ln.strip())
        if m:
            buckets[m.group(1)] = (int(m.group(2)), float(m.group(3)))
    table = [ln for ln in lines if _BUCKET.match(ln.strip()) or ln.startswith(('Rating ', 'SPY '))]
    sp = next((ln.strip() for ln in lines if 'Spearman r' in ln), None)
    flags = []
    m = _SPEARMAN.search(sp or '')
    if m and float(m.group(1)) > MOMENTUM_R_LIMIT and float(m.group(2)) < MOMENTUM_P_LIMIT:
        flags.append(f'Spearman r {m.group(1)} (p={m.group(2)}) is above +{MOMENTUM_R_LIMIT} — '
                     'the ratings are tracking momentum')

    def _mean(keys):
        n = sum(buckets[k][0] for k in keys if k in buckets)
        return sum(buckets[k][0] * buckets[k][1] for k in keys if k in buckets) / n if n else None
    top, bottom = _mean(('BUY', 'LEAN BUY')), _mean(('HOLD', 'PASS'))
    if top is not None and bottom is not None and top - bottom > MOMENTUM_GAP_PP:
        flags.append(f'Scores {LEAN_SCORE:g}+ returned {top:.1f}% over the trailing year against '
                     f'{bottom:.1f}% for scores under {LEAN_SCORE:g}')
    return table, sp, flags


def portfolio_report(lines):
    """Runbook flags: sector share of the BUY/LEAN BUY bucket, r > 0.85 pairs,
    and BUYs with a 2020 drawdown worse than -50%."""
    sectors, in_conc = [], False
    for ln in lines:
        if 'CONCENTRATION SUMMARY' in ln:
            in_conc = True
        elif in_conc and ('DRAWDOWN RESILIENCE' in ln or 'with no sector data' in ln):
            in_conc = False
        elif in_conc:
            m = _SECTOR_ROW.match(ln)
            if m and m.group(1) != 'Sector':
                sectors.append((m.group(1).strip(), float(m.group(3))))
    pairs = [(a, b, float(r)) for a, b, r in (m.groups() for m in map(_PAIR.search, lines) if m)
             if float(r) > CORR_LIMIT]
    drops = []
    for ln in lines:
        m = _DRAWDOWN.match(ln)
        if m and float(m.group(2)) < DRAWDOWN_LIMIT_PCT and float(m.group(3)) >= BUY_SCORE:
            drops.append(m.group(1))
    return sectors, pairs, drops


def portfolio_alerts(lines):
    """The alerts text, with each portfolio's earnings lines folded into one."""
    out, earn = [], []

    def flush():
        if earn:
            out.append(f"  NOTABLE earnings within 7 days ({len(earn)}): {', '.join(earn)}")
            earn.clear()
    for ln in lines:
        if ln.startswith('wrote ') or ln.startswith('portfolios: '):
            continue
        m = _EARNINGS.match(ln)
        if m:
            earn.append(f'{m.group(1)} {m.group(2)}')
            continue
        if not ln.strip() or not ln.startswith(' '):
            flush()
        elif ln.lstrip().startswith('(') and 'quieter change' in ln:
            flush()
        out.append(ln)
    flush()
    while out and not out[-1].strip():
        out.pop()
    return out


# ---------------------------------------------------------------- digest
def _dur(sec):
    sec = int(sec or 0)
    h, m = divmod(sec // 60, 60)
    return f'{h}h{m:02d}m' if h else f'{m}m{sec % 60:02d}s'


def digest(summary, log_text):
    """Everything the email shows, parsed once; build() and build_html() render it."""
    d = {
        'rundate': summary.get('rundate', '?'),
        'status': str(summary.get('status', 'unknown')),
        'finished': str(summary.get('finished_at', '?')).replace('T', ' '),
        'total': _dur(summary.get('total_seconds')),
        'steps': summary.get('steps') or [],
        'notes': summary.get('notes') or [],
    }
    sections = log_sections(log_text)
    d['failed'] = [dict(s, tail=[ln.strip()[:200] for ln in sections.get(s['step'], []) if ln.strip()][-4:])
                   for s in d['steps'] if s.get('rc') not in (0, 'skipped', 'dry-run')]
    cov = next((n for n in d['notes'] if n.startswith('COVERAGE')), None)
    d['unpublished'] = cov if cov and 'not published' in cov else None

    subject = f"Stock model {d['rundate']}: {d['status'].upper()}"
    if d['failed']:
        subject += ' — failed: ' + ', '.join(s['step'] for s in d['failed'])
    if d['unpublished']:
        subject += ' — under the coverage floor, not published'
    d['subject'] = subject

    # Flags first: what a reader has to act on.
    flags = []
    d['gate_lines'], d['jumps'] = gate_block(sections.get('gate_na_report', []))
    flags += [f'Gate N/A jump: {j}' for j in d['jumps']]
    d['mom_table'], d['sp'], mom_flags = momentum(sections.get('validate_ratings', []))
    flags += mom_flags
    d['sectors'], d['pairs'], d['drops'] = portfolio_report(sections.get('portfolio_report', []))
    flags += [f'Sector concentration: {n} is {p:.1f}% of the scores {LEAN_SCORE:g}+ (limit {SECTOR_LIMIT_PCT:.0f}%)'
              for n, p in d['sectors'] if p > SECTOR_LIMIT_PCT]
    store = sections.get('store_check', [])
    flags += [ln.strip() for ln in store if ln.startswith('PROBLEM')]
    pa_raw = sections.get('portfolio_alerts', [])
    d['flags'] = [ln.strip() for ln in pa_raw if ln.startswith('!!')] + flags
    d['pa'] = portfolio_alerts(pa_raw)

    d['store'] = next((ln.strip() for ln in store if ln.strip()), '?') if store else None
    # Its PROBLEM lines are already under FAILED STEPS when it failed.
    d['db'] = next((ln.strip() for ln in sections.get('db_check', []) if ln.startswith('DB_CUTOVER_STREAK')), None)
    d['coverage'] = next((ln.strip() for ln in sections.get('coverage', []) if ln.startswith('COVERAGE')), None)
    pub = [ln.strip() for ln in sections.get('publish', []) if ln.startswith('publish:')]
    pub += [ln.strip() for ln in sections.get('publish_cloudflare', []) if ln.startswith('live:')]
    d['publish'] = pub
    d['rq'], d['skip'] = run_quality(sections)
    return d


def _sent_groups(sent):
    """(heading, rows) for each list that has any."""
    held = sent.get('portfolio') or []
    n = sent.get('portfolio_read') or 0
    return [(h, rows) for h, rows in (
        ('Your portfolios' + (f' (strongest {len(held)} of {n})' if n > len(held) else ''), held),
        ('Most positive news', sent.get('positive') or []),
        ('Most negative news', sent.get('negative') or []),
        ('Largest change in a week', sent.get('changes') or [])) if rows]


def _sent_status(sent):
    """What was read and what it cost; a run cut short says so."""
    st = sent.get('stats') or {}
    deep = f" and {st['deep_done']} stocks researched on the web" if st.get('deep_done') else ''
    out = (f"{st.get('stocks_scored', 0):,} of {sent.get('stocks', 0):,} stocks have a reading; "
           f"{st.get('headlines_night', 0):,} new headlines read{deep} for ${st.get('spent_usd') or 0:.2f}.")
    if st.get('stocks_not_read'):
        why = f" ({st['stopped']})" if st.get('stopped') else ''
        out += f" {st['stocks_not_read']:,} stocks with new headlines were not read{why}."
    if st.get('deep_missed'):
        why = f" ({st['stopped']})" if st.get('stopped') else ''
        out += f" {st['deep_missed']} chosen for web research were not finished{why}."
    return out


DEEP_SHOWN = 8


def _deep(sent):
    """(heading, stocks) for the web-researched stocks shown."""
    deep = sent.get('deep') or []
    shown = deep[:DEEP_SHOWN]
    of = f' (strongest {len(shown)} of {len(deep)})' if len(deep) > len(shown) else ''
    return f'Read in depth{of}', shown


def _site(url):
    m = re.match(r'https?://(?:www\.)?([^/:]+)', str(url))
    return m.group(1) if m else ''


SENT_NOTE = ('Reading from -1 (bad news for the business) to +1 (good news). '
             'Being measured only: it is not part of the composite score.')


def _num(v, fmt):
    return fmt.format(v) if isinstance(v, (int, float)) else '–'


def build(summary, log_text, sent=None):
    """(subject, plain-text body) for one run. *sent*: the run's sentiment report."""
    d = digest(summary, log_text)
    status, rundate, notes = d['status'], d['rundate'], d['notes']
    b = [f"Status: {status.upper()}   run date {rundate}   finished {d['finished']}   total {d['total']}", '']
    if status == 'skipped':
        return d['subject'], '\n'.join(b + ['Market closed — run skipped.'] + [f'  {n}' for n in notes]) + '\n'

    if d['unpublished']:
        b += ['!! ' + d['unpublished'], "!! Tonight's ratings are unreliable; both sites keep the last good report.",
              f'!! Re-run once the source recovers: scripts/run_daily.sh --from analyze --date {rundate}', '']

    if d['failed']:
        b.append('FAILED STEPS')
        for s in d['failed']:
            b.append(f"  {s['step']} rc={s['rc']} ({'blocking' if s.get('blocking') else 'non-blocking'})")
            b += [f'      {ln}' for ln in s['tail']]
        b.append('')
    if notes:
        b += ['NOTES'] + [f'  - {n}' for n in notes] + ['']

    b += ['FLAGS'] + ([f'  ! {f}' for f in d['flags']] or ['  none']) + ['']

    if d['pa']:
        b += ['YOUR PORTFOLIOS'] + [f'  {ln}' if ln else '' for ln in d['pa']] + ['']

    if sent:
        b += ['NEWS SENTIMENT', f'  {_sent_status(sent)}', f'  {SENT_NOTE}']
        for title, rows in _sent_groups(sent):
            b.append(f'  {title}')
            for r in rows:
                b.append(f"    {r['ticker']:<7} {_num(r.get('score'), '{:+.2f}')}  "
                         f"7d {_num(r.get('change_7d'), '{:+.2f}'):>5}  "
                         f"{(r.get('story') or {}).get('title') or ''}"[:160].rstrip())
        title, deep = _deep(sent)
        if deep:
            b.append(f'  {title}')
        for r in deep:
            b.append(f"    {r['ticker']:<7} {_num(r.get('deep_score'), '{:+.2f}')}  {r.get('overview') or ''}".rstrip())
            b += [f'            Sources disagree: {c}' for c in r.get('conflicts') or []]
        b.append('')

    b.append('CHECKS')
    if d['gate_lines']:
        b.append(f"  Gate N/A: {len(d['jumps'])} jump(s) ≥10 pts vs prior")
    if d['sp']:
        b.append(f"  Momentum: {d['sp']}")
    if d['sectors']:
        top = max(d['sectors'], key=lambda s: s[1])
        b.append(f'  Largest sector scoring {LEAN_SCORE:g}+: {top[0]} {top[1]:.1f}%')
    pairs = d['pairs']
    if pairs:
        b.append(f"  Correlated pairs r > {CORR_LIMIT}: {len(pairs)} — "
                 + ', '.join(f'{a}/{c}' for a, c, _ in pairs[:12]) + (' …' if len(pairs) > 12 else ''))
    if d['drops']:
        b.append(f"  Scores {BUY_SCORE:g}+ with a 2020 drawdown worse than {DRAWDOWN_LIMIT_PCT:.0f}% "
                 f"({len(d['drops'])}): " + ', '.join(d['drops']))
    if d['store']:
        b.append(f"  Snapshot store: {d['store']}")
    if d['db']:
        b.append(f"  Database: {d['db']}")
    if d['coverage']:
        b.append(f"  Coverage: {d['coverage']}")
    b += [f'  Publish: {ln}' for ln in d['publish']] or ['  Publish: not run']
    b.append('')

    if d['rq'] or d['skip']:
        b += ['RUN QUALITY'] + [f'  {ln[:400]}' for ln in d['rq'] + d['skip']] + ['']

    if d['gate_lines']:
        b += ['GATE N/A COVERAGE'] + d['gate_lines'] + ['']
    if d['mom_table']:
        b += ['MOMENTUM CHECK'] + d['mom_table'] + ([d['sp']] if d['sp'] else []) + ['']

    b.append('STEPS')
    for s in d['steps']:
        b.append(f"  {s['step']:<22} rc={str(s.get('rc')):<8} {_dur(s.get('seconds'))}")
    return d['subject'], '\n'.join(b) + '\n'


# ---------------------------------------------------------------- rich HTML
# Inline styles only: mail clients drop or rewrite <style> blocks unevenly.
_FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
_MONO = 'Menlo,Consolas,monospace'
_INK, _MUTED, _LINE, _SOFT = '#1f2328', '#656d76', '#d8dee4', '#f6f8fa'
_GREEN, _AMBER, _RED, _GREY = '#1a7f37', '#9a6700', '#cf222e', '#6e7781'
_STATUS_COLOR = {'ok': _GREEN, 'degraded': _AMBER, 'failed': _RED, 'skipped': _GREY}
# The log's bucket names, shown as the score lines they stand for (no rating words).
_BAND = {'BUY': f'{BUY_SCORE:g}+', 'LEAN BUY': f'{LEAN_SCORE:g}–{BUY_SCORE - 1:g}',
         'HOLD': '25–38', 'PASS': 'under 25'}

_GATE_ROW = re.compile(r'^\s+(\S.*?)\s{2,}(\w+)\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%\s+([+-]?[\d.]+)\s*(.*)$')
_MOM_ROW = re.compile(r'^(BUY|LEAN BUY|HOLD|PASS)\s+(\d+)\s+(-?[\d.]+%)\s+(-?[\d.]+%)\s+([+-]?[\d.]+%)\s+([\d.]+%)')
_PORTFOLIO = re.compile(r'^(\S.*?) \[([\w-]+)\]:\s+(.*)$')
_ITEM = re.compile(r'^([A-Z]{3,})\s+(.*)$')
_URL = re.compile(r'(https?://[^\s<]+)')
_TAG_COLOR = {'ACTION': _RED, 'CROSSED': _RED, 'NOTABLE': _AMBER, 'WATCH': _AMBER}

_TD = f'padding:5px 10px;border-bottom:1px solid {_LINE};vertical-align:top'
_TH = (f'padding:6px 10px;border-bottom:2px solid {_LINE};text-align:left;font-weight:600;'
       f'color:{_MUTED};font-size:11px;text-transform:uppercase;letter-spacing:.04em;white-space:nowrap')


def _e(text):
    return html.escape(str(text), quote=False)


def _link(text):
    """Escape, then make bare URLs clickable."""
    return _URL.sub(lambda m: f'<a href="{m.group(1)}" style="color:#0969da">{m.group(1)}</a>', _e(text))


def _pill(text, color):
    return (f'<span style="display:inline-block;padding:2px 9px;border-radius:10px;background:{color};'
            f'color:#fff;font-size:11px;font-weight:600;letter-spacing:.03em">{_e(text)}</span>')


def _chip(text):
    return (f'<span style="display:inline-block;margin:0 4px 4px 0;padding:1px 7px;border-radius:4px;'
            f'background:{_SOFT};border:1px solid {_LINE};font-size:12px;white-space:nowrap">{_e(text)}</span>')


def _h2(title, extra=''):
    return (f'<h2 style="margin:28px 0 10px;padding-bottom:6px;border-bottom:1px solid {_LINE};'
            f'font-size:15px;font-weight:600;color:{_INK}">{_e(title)}'
            + (f' <span style="font-weight:400;color:{_MUTED};font-size:13px">{_e(extra)}</span>' if extra else '')
            + '</h2>')


def _box(inner, color, bg):
    return (f'<div style="margin:12px 0;padding:10px 14px;border-left:4px solid {color};background:{bg};'
            f'border-radius:4px">{inner}</div>')


def _table(head, rows, align=None, mono=False):
    """head: column titles; rows: lists of cell HTML (already escaped); align: 'l'/'r' per column."""
    align = align or ['l'] * len(head)
    style = 'border-collapse:collapse;width:100%;font-size:12px' + (f';font-family:{_MONO}' if mono else '')
    th = ''.join(f'<th style="{_TH};text-align:{"right" if a == "r" else "left"}">{_e(h)}</th>'
                 for h, a in zip(head, align, strict=True))
    body = ''.join('<tr>' + ''.join(f'<td style="{_TD};text-align:{"right" if a == "r" else "left"}">{c}</td>'
                                    for c, a in zip(r, align, strict=True)) + '</tr>' for r in rows)
    return f'<table role="presentation" style="{style}"><tr>{th}</tr>{body}</table>'


def _signed(text, warn_above=None):
    """A +/- figure in green or red; red when its size passes warn_above."""
    try:
        v = float(text.rstrip('%'))
    except ValueError:
        return _e(text)
    if warn_above is not None:
        color = _RED if abs(v) >= warn_above else _MUTED
    else:
        color = _GREEN if v > 0 else _RED if v < 0 else _MUTED
    return f'<span style="color:{color}">{_e(text)}</span>'


def _portfolios_html(lines):
    """Portfolio alerts as one card per portfolio: stats chips, then tagged items."""
    out, title, footer, cards, cur = [], None, [], [], None
    for ln in lines:
        if not ln.strip() or ln.startswith('!!'):
            continue  # !! lines are already under Flags
        if not ln.startswith(' '):
            m = _PORTFOLIO.match(ln)
            if m:
                cur = {'name': m.group(1), 'id': m.group(2), 'head': m.group(3), 'stats': None, 'items': []}
                cards.append(cur)
            elif title is None and not cards:
                title = ln.strip()
            else:
                footer.append(ln.strip())
                cur = None
            continue
        s = ln.strip()
        if cur is None:
            footer.append(s)
        elif s.startswith('·') and cur['items']:
            cur['items'][-1][2].append(s.lstrip('· '))
        elif s.startswith('('):
            cur['items'].append(('', s, []))
        elif cur['stats'] is None and not _ITEM.match(s):
            cur['stats'] = s
        else:
            m = _ITEM.match(s)
            cur['items'].append((m.group(1), m.group(2), []) if m else ('', s, []))
    if title:
        out.append(f'<p style="margin:0 0 8px;color:{_MUTED};font-size:13px">{_e(title)}</p>')
    for c in cards:
        inner = (f'<div style="font-weight:600;font-size:14px">{_e(c["name"])} '
                 f'<span style="color:{_MUTED};font-weight:400;font-size:12px">[{_e(c["id"])}] · {_e(c["head"])}</span></div>')
        if c['stats']:
            inner += '<div style="margin-top:6px">' + ''.join(_chip(p) for p in re.split(r'\s{2,}|(?<=\d) (?=score )', c['stats'])) + '</div>'
        if c['items']:
            inner += '<table role="presentation" style="border-collapse:collapse;margin-top:6px;font-size:13px">'
            for tag, text, details in c['items']:
                badge = _pill(tag, _TAG_COLOR.get(tag, _GREY)) if tag else ''
                body = (f'<span style="color:{_MUTED}">{_e(text)}</span>' if not tag else _e(text))
                if details:
                    body += ('<ul style="margin:3px 0 0;padding-left:18px;color:' + _MUTED + ';font-size:12px">'
                             + ''.join(f'<li>{_e(x)}</li>' for x in details) + '</ul>')
                inner += (f'<tr><td style="padding:3px 8px 3px 0;vertical-align:top;white-space:nowrap">{badge}</td>'
                          f'<td style="padding:3px 0;vertical-align:top">{body}</td></tr>')
            inner += '</table>'
        out.append(f'<div style="margin:0 0 10px;padding:10px 14px;border:1px solid {_LINE};border-radius:6px">{inner}</div>')
    if footer:
        out.append(f'<p style="margin:4px 0 0;color:{_MUTED};font-size:12px">{_e(" · ".join(footer))}</p>')
    return ''.join(out)


def _gate_html(lines):
    rows, meta = [], []
    for ln in lines:
        m = _GATE_ROW.match(ln)
        if m:
            gate, cat, n, na, masked, missing, delta, flag = m.groups()
            flag = flag.replace('⚠', '').strip()
            rows.append([_e(gate), _e(cat), n, f'{na}%', f'{masked}%', f'{missing}%',
                         _signed(delta, warn_above=10), _pill(flag, _RED if 'JUMP' in flag else _AMBER) if flag else ''])
        elif 'Delta vs prior' in ln or 'gate(s)' in ln or 'records)' in ln or ln.strip().startswith('Masked ='):
            meta.append(ln.split('—', 1)[-1].strip())
    if not rows:
        return f'<pre style="font-family:{_MONO};font-size:11px">{_e(chr(10).join(lines))}</pre>'
    caption = ''.join(f'<p style="margin:0 0 4px;color:{_MUTED};font-size:12px">{_e(x)}</p>' for x in meta)
    return caption + _table(['Gate', 'Category', 'N/A', 'N/A %', 'Masked', 'Missing', 'Δ pts', 'Flag'], rows,
                            ['l', 'l', 'r', 'r', 'r', 'r', 'r', 'l'])


def _momentum_html(lines, sp):
    rows, spy = [], None
    for ln in lines:
        s = ln.strip()
        m = _MOM_ROW.match(s)
        if m:
            rows.append([f'<b>{_e(_BAND[m.group(1)])}</b>', m.group(2), _signed(m.group(3)), _signed(m.group(4)),
                         _signed(m.group(5)), m.group(6)])
        elif s.startswith('SPY '):
            spy = s
    if not rows:
        return f'<pre style="font-family:{_MONO};font-size:11px">{_e(chr(10).join(lines))}</pre>'
    out = _table(['Score', 'N', 'Mean ret', 'Median ret', 'vs SPY', 'Hit %'], rows, ['l', 'r', 'r', 'r', 'r', 'r'])
    foot = ' · '.join(x for x in (spy, ' '.join(sp.split()) if sp else None) if x)
    if foot:
        out += f'<p style="margin:6px 0 0;color:{_MUTED};font-size:12px">{_e(foot)}</p>'
    return out


def _sentiment_html(sent):
    small = f'margin:0 0 6px;color:{_MUTED};font-size:12px'
    out = [f'<p style="{small}">{_e(_sent_status(sent))}</p><p style="{small}">{_e(SENT_NOTE)}</p>']
    groups = _sent_groups(sent)
    if not groups and not sent.get('deep'):
        out.append('<p style="margin:0;font-size:13px">No stock had enough news to list.</p>')
    for title, rows in groups:
        cells = []
        for r in rows:
            story = r.get('story') or {}
            text = _e(story.get('title') or '')
            link = str(story.get('link') or '')
            if text and link.startswith(('https://', 'http://')):
                text = f'<a href="{html.escape(link)}" style="color:#0969da">{text}</a>'
            when = f' <span style="color:{_MUTED}">{_e(story["date"])}</span>' if story.get('date') else ''
            cells.append([f'<b>{_e(r["ticker"])}</b><div style="color:{_MUTED};font-size:11px">'
                          f'{_e((r.get("company") or "")[:28])}</div>',
                          _signed(_num(r.get('score'), '{:+.2f}')),
                          _signed(_num(r.get('change_7d'), '{:+.2f}')),
                          _num(r.get('composite'), '{:.0f}'), text + when])
        out.append(f'<div style="margin:14px 0 4px;font-size:13px;font-weight:600">{_e(title)}</div>'
                   + _table(['Stock', 'News', '7d', 'Score', 'Main story'], cells, ['l', 'r', 'r', 'r', 'l']))
    title, deep = _deep(sent)
    if deep:
        cells = []
        for r in deep:
            facts = ''.join(f'<li>{_e(ev.get("summary") or "")} {_sources(ev.get("sources") or [])}</li>'
                            for ev in (r.get('events') or [])[:4])
            split = ''.join(f'<div style="margin-top:4px;color:{_AMBER}">Sources disagree: {_e(c)}</div>'
                            for c in r.get('conflicts') or [])
            cells.append([f'<b>{_e(r["ticker"])}</b><div style="color:{_MUTED};font-size:11px">'
                          f'{_e((r.get("company") or "")[:28])}</div>',
                          _signed(_num(r.get('deep_score'), '{:+.2f}')),
                          f'{_e(r.get("overview") or "")}<ul style="margin:4px 0 0;padding-left:18px;'
                          f'color:{_MUTED}">{facts}</ul>{split}'])
        out.append(f'<div style="margin:14px 0 4px;font-size:13px;font-weight:600">{_e(title)}</div>'
                   f'<p style="{small}">Articles, SEC filings and web pages checked by Claude. '
                   'This reading is separate from the News figure above.</p>'
                   + _table(['Stock', 'Depth', 'What happened'], cells, ['l', 'r', 'l']))
    return ''.join(out)


def _sources(urls):
    links = [f'<a href="{html.escape(u)}" style="color:#0969da">{_e(_site(u))}</a>'
             for u in urls if str(u).startswith(('https://', 'http://'))]
    return f'({", ".join(links)})' if links else ''


def _rc_cell(rc):
    if rc == 0:
        return f'<span style="color:{_GREEN}">0</span>'
    if rc in ('skipped', 'dry-run'):
        return f'<span style="color:{_GREY}">{_e(rc)}</span>'
    return f'<b style="color:{_RED}">{_e(rc)}</b>'


def build_html(summary, log_text, sent=None):
    """The rich HTML body for one run: section headers, tables, coloured status."""
    d = digest(summary, log_text)
    status = d['status']
    color = _STATUS_COLOR.get(status, _GREY)
    p = []
    p.append(f'<div style="padding:16px 20px;border-radius:8px;background:{_SOFT};border-top:4px solid {color}">'
             f'<div style="font-size:12px;color:{_MUTED};text-transform:uppercase;letter-spacing:.06em">Stock model run</div>'
             f'<div style="margin-top:4px;font-size:22px;font-weight:600">{_e(d["rundate"])} &nbsp;{_pill(status.upper(), color)}</div>'
             f'<div style="margin-top:6px;font-size:13px;color:{_MUTED}">Finished {_e(d["finished"])} · '
             f'total {_e(d["total"])} · {len(d["steps"])} steps</div></div>')

    if status == 'skipped':
        p.append(_box('<b>Market closed — run skipped.</b>' + ''.join(f'<div>{_e(n)}</div>' for n in d['notes']),
                      _GREY, _SOFT))
        return _wrap(d['subject'], ''.join(p))

    if d['unpublished']:
        p.append(_box(f'<b style="color:{_RED}">Not published: {_e(d["unpublished"])}</b>'
                      "<div>Tonight's scores are unreliable; both sites keep the last good report.</div>"
                      f'<div>Re-run once the source recovers: <code style="font-family:{_MONO}">scripts/run_daily.sh '
                      f'--from analyze --date {_e(d["rundate"])}</code></div>', _RED, '#ffebe9'))

    if d['failed']:
        p.append(_h2('Failed steps', str(len(d['failed']))))
        for s in d['failed']:
            tail = (f'<pre style="margin:6px 0 0;font-family:{_MONO};font-size:11px;white-space:pre-wrap;color:{_MUTED}">'
                    f'{_e(chr(10).join(s["tail"]))}</pre>') if s['tail'] else ''
            p.append(_box(f'<b>{_e(s["step"])}</b> rc={_e(s["rc"])} '
                          f'<span style="color:{_MUTED}">({"blocking" if s.get("blocking") else "non-blocking"})</span>{tail}',
                          _RED, '#ffebe9'))
    if d['notes']:
        p.append(_h2('Notes'))
        p.append('<ul style="margin:0;padding-left:20px;font-size:13px">'
                 + ''.join(f'<li style="margin:2px 0">{_e(n)}</li>' for n in d['notes']) + '</ul>')

    p.append(_h2('Flags', str(len(d['flags'])) if d['flags'] else ''))
    if d['flags']:
        p.append(_box('<ul style="margin:0;padding-left:18px;font-size:13px">'
                      + ''.join(f'<li style="margin:3px 0">{_e(f)}</li>' for f in d['flags']) + '</ul>',
                      _AMBER, '#fff8c5'))
    else:
        p.append(f'<p style="margin:0;color:{_GREEN};font-size:13px">✓ No flags tonight</p>')

    if d['pa']:
        p.append(_h2('Your portfolios'))
        p.append(_portfolios_html(d['pa']))

    if sent:
        p.append(_h2('News sentiment', 'read by Claude'))
        p.append(_sentiment_html(sent))

    p.append(_h2('Checks'))
    checks = []
    if d['gate_lines']:
        n = len(d['jumps'])
        checks.append(('Gate N/A', f'<span style="color:{_RED if n else _GREEN}">{n} jump(s)</span> ≥10 pts vs prior'))
    if d['sp']:
        checks.append(('Momentum', _e(' '.join(d['sp'].split()))))
    if d['sectors']:
        top = max(d['sectors'], key=lambda s: s[1])
        checks.append((f'Largest sector, scores {LEAN_SCORE:g}+', f'{_e(top[0])} {top[1]:.1f}%'))
    if d['pairs']:
        checks.append((f'Correlated pairs r > {CORR_LIMIT}',
                       f'<b>{len(d["pairs"])}</b><div style="margin-top:4px">'
                       + ''.join(_chip(f'{a}/{c} {r:.2f}') for a, c, r in d['pairs']) + '</div>'))
    if d['drops']:
        checks.append((f'Scores {BUY_SCORE:g}+ with 2020 drawdown worse than {DRAWDOWN_LIMIT_PCT:.0f}%',
                       f'<b>{len(d["drops"])}</b><div style="margin-top:4px">'
                       + ''.join(_chip(t) for t in d['drops']) + '</div>'))
    if d['store']:
        checks.append(('Snapshot store', _e(d['store'])))
    if d['db']:
        checks.append(('Database', _e(d['db'])))
    if d['coverage']:
        checks.append(('Coverage', _e(d['coverage'])))
    checks += [('Publish', _link(ln)) for ln in d['publish']] or [('Publish', f'<span style="color:{_RED}">not run</span>')]
    p.append('<table role="presentation" style="border-collapse:collapse;width:100%;font-size:13px">'
             + ''.join(f'<tr><td style="{_TD};width:32%;color:{_MUTED}">{_e(k)}</td><td style="{_TD}">{v}</td></tr>'
                       for k, v in checks) + '</table>')

    if d['rq'] or d['skip']:
        p.append(_h2('Run quality'))
        p.append('<ul style="margin:0;padding-left:20px;font-size:13px">'
                 + ''.join(f'<li style="margin:3px 0">{_e(ln.removeprefix("RUN QUALITY: ")[:400])}</li>'
                           for ln in d['rq'] + d['skip']) + '</ul>')

    if d['mom_table']:
        p.append(_h2('Momentum check', 'trailing 252-day return by score band'))
        p.append(_momentum_html(d['mom_table'], d['sp']))
    if d['gate_lines']:
        p.append(_h2('Gate N/A coverage'))
        p.append(_gate_html(d['gate_lines']))

    p.append(_h2('Steps', f'{len(d["steps"])} · total {d["total"]}'))
    steps = d['steps']
    half = (len(steps) + 1) // 2
    cols = [steps[:half], steps[half:]]
    rows = []
    for i in range(half):
        row = []
        for col in cols:
            s = col[i] if i < len(col) else None
            row += ([_e(s['step']), _rc_cell(s.get('rc')), _dur(s.get('seconds'))] if s else ['', '', ''])
        rows.append(row)
    p.append(_table(['Step', 'rc', 'Time'] * (2 if steps[half:] else 1),
                    [r[:3] if not steps[half:] else r for r in rows],
                    ['l', 'r', 'r'] * (2 if steps[half:] else 1)))
    return _wrap(d['subject'], ''.join(p))


# Dark mode: every styled tag gets classes from the light colours in its inline
# style, and a prefers-color-scheme block remaps those classes. Clients that
# drop <style> (Gmail web) keep the inline light look; Apple Mail follows the
# system appearance.
_THEME = [  # (class, pattern on the inline style, dark-mode rule)
    ('bg', r'background:#ffffff', 'background:#0d1117'),
    ('tx', rf'(?<![-\w])color:{_INK}', 'color:#e6edf3'),
    ('mu', rf'(?<![-\w])color:{_MUTED}', 'color:#9198a1'),
    ('g', rf'(?<![-\w])color:{_GREEN}', 'color:#3fb950'),
    ('r', rf'(?<![-\w])color:{_RED}', 'color:#ff7b72'),
    ('lk', r'(?<![-\w])color:#0969da', 'color:#4493f8'),
    ('sf', rf'background:{_SOFT}', 'background:#161b22'),
    ('bd', _LINE, 'border-color:#30363d'),
    ('bxr', r'background:#ffebe9', 'background:#3a1d22'),
    ('bxa', r'background:#fff8c5', 'background:#362b0c'),
]
_STYLED = re.compile(r'<(\w+)( style="([^"]*)")')
_DARK_CSS = (':root{color-scheme:light dark;supported-color-schemes:light dark}'
             '@media (prefers-color-scheme: dark){'
             + ''.join(f'.{c}{{{rule} !important}}' for c, _, rule in _THEME) + '}')


def _themed(page):
    def tag(m):
        cls = [c for c, pat, _ in _THEME if re.search(pat, m.group(3))]
        return f'<{m.group(1)} class="{" ".join(cls)}"{m.group(2)}' if cls else m.group(0)
    return _STYLED.sub(tag, page)


def _wrap(title, inner, source='scripts/email_summary.py'):
    return _themed(
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        '<meta name="color-scheme" content="light dark"><meta name="supported-color-schemes" content="light dark">'
        f'<style>{_DARK_CSS}</style><title>{_e(title)}</title></head>'
        f'<body style="margin:0;padding:0;background:#ffffff">'
        f'<div style="max-width:760px;margin:0 auto;padding:20px 16px;font-family:{_FONT};color:{_INK};'
        f'font-size:14px;line-height:1.45;background:#ffffff">{inner}'
        f'<p style="margin:28px 0 0;color:{_MUTED};font-size:11px">Sent by {_e(source)}</p>'
        '</div></body></html>')


def message(subject, body, sender, to):
    """Plain text plus a monospace HTML copy (the watchdog email)."""
    msg = EmailMessage()
    msg['Subject'], msg['From'], msg['To'] = subject, sender, to
    msg.set_content(body)
    # Monospace, so the tables line up in a mail client.
    msg.add_alternative('<pre style="font-family:Menlo,Consolas,monospace;font-size:12px">'
                        f'{html.escape(body)}</pre>', subtype='html')
    return msg


def html_message(subject, html_body, sender, to):
    """The summary, triage and backtest emails: a single text/html part, no plain-text alternative."""
    msg = EmailMessage()
    msg['Subject'], msg['From'], msg['To'] = subject, sender, to
    msg.set_content(html_body, subtype='html')
    return msg


def send(msg, host, port, user, password, attempts=SEND_ATTEMPTS, wait=RETRY_WAIT_SEC, smtp=smtplib):
    """Send, retrying a transient failure once; a rejected login is not retried."""
    ctx = ssl.create_default_context()
    for attempt in range(1, attempts + 1):
        try:
            if port == 465:
                conn = smtp.SMTP_SSL(host, port, timeout=30, context=ctx)
            else:
                conn = smtp.SMTP(host, port, timeout=30)
            with conn as s:
                if port != 465:
                    s.starttls(context=ctx)
                s.login(user, password)
                s.send_message(msg)
            return
        except smtplib.SMTPAuthenticationError:
            raise
        except (smtplib.SMTPException, OSError) as exc:
            if attempt == attempts:
                raise
            print(f'email: attempt {attempt} failed ({exc}); retrying in {wait}s', file=sys.stderr)
            time.sleep(wait)


def load_sentiment(path):
    """The run's sentiment_<date>.json, or None (step off, failed or unreadable)."""
    try:
        with open(path, encoding='utf-8') as f:
            doc = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        print(f'email: cannot read {path}: {exc}; leaving out the sentiment section', file=sys.stderr)
        return None
    return doc if isinstance(doc, dict) else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--date', required=True, help='the run date, YYYY-MM-DD')
    ap.add_argument('--summary', help='run_summary JSON (default output/run_summary_<date>.json)')
    ap.add_argument('--log', help='daily log (default ~/Library/Logs/StockModel/daily_<date>.log)')
    ap.add_argument('--sentiment', help='sentiment JSON (default sentiment_<date>.json beside the summary)')
    ap.add_argument('--to', help='recipient (default EMAIL_TO, else SMTP_USER)')
    ap.add_argument('--print', dest='show', action='store_true', help='print the email instead of sending it')
    ap.add_argument('--html', metavar='PATH', help='also write the HTML body to PATH (to preview it in a browser)')
    a = ap.parse_args(argv)

    if os.environ.get('EMAIL_SUMMARY', '1') == '0' and not a.show:
        print('email: EMAIL_SUMMARY=0 — not sent')
        return 0
    summary_path = a.summary or os.path.join(REPO, 'output', f'run_summary_{a.date}.json')
    log_path = a.log or os.path.join(LOGDIR, f'daily_{a.date}.log')
    try:
        with open(summary_path, encoding='utf-8') as f:
            summary = json.load(f)
    except (OSError, ValueError) as exc:
        print(f'email: cannot read {summary_path}: {exc}', file=sys.stderr)
        return 1
    try:
        with open(log_path, encoding='utf-8', errors='replace') as f:
            log_text = f.read()
    except OSError as exc:
        print(f'email: no log at {log_path} ({exc}); sending the summary alone', file=sys.stderr)
        log_text = ''
    sent = load_sentiment(a.sentiment or os.path.join(os.path.dirname(os.path.abspath(summary_path)),
                                                      f'sentiment_{a.date}.json'))
    subject, body = build(summary, log_text, sent)
    html_body = build_html(summary, log_text, sent)

    user = os.environ.get('SMTP_USER', '').strip()
    password = os.environ.get('SMTP_APP_PASSWORD', '').strip()
    to = a.to or os.environ.get('EMAIL_TO', '').strip() or user
    if a.html:
        with open(a.html, 'w', encoding='utf-8') as f:
            f.write(html_body)
        print(f'email: wrote the HTML body to {a.html}')
    if a.show:
        print(f'To: {to or "(unset)"}\nSubject: {subject}\n\n{body}')
        return 0
    if not (user and password):
        print('email: SMTP_USER / SMTP_APP_PASSWORD not set (.env) — not sent')
        return 0
    host = os.environ.get('SMTP_HOST', '').strip() or DEFAULT_HOST
    port = int(os.environ.get('SMTP_PORT', '').strip() or DEFAULT_PORT)
    try:
        send(html_message(subject, html_body, user, to), host, port, user, password)
    except smtplib.SMTPAuthenticationError as exc:
        print(f'email: {host} rejected the login for {user} ({exc.smtp_code}) — '
              'check SMTP_APP_PASSWORD (an app-specific password, not the Apple ID one)', file=sys.stderr)
        return 1
    except (smtplib.SMTPException, OSError) as exc:
        print(f'email: send to {to} via {host}:{port} failed: {exc}', file=sys.stderr)
        return 1
    print(f'email: sent "{subject}" to {to}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
