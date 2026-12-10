#!/usr/bin/env python3
"""Email the morning triage report (scheduled-tasks/daily-triage/SKILL.md).

The triage task writes ``output/triage_<RUNDATE>.md`` and then calls this, so
every triage run (OK nights included) ends with one email. The report's first
line (``TRIAGE <RUNDATE>: <VERDICT>``) is the subject. The body is HTML only,
in the nightly summary's style and following light/dark mode: the verdict as
a coloured header, the Cause / Action taken / You need to / Health lines as a
table, then the details, where an ALL-CAPS line is a section heading, ``- ``
lines are a list and indented lines are a command or log block. ``--print``
shows the report as plain text.

The triage runs as a Claude desktop-app task, not under ``run_daily.sh``, so
nothing has exported ``.env``; this script reads it itself, with the same
rules (KEY=VALUE lines, # comments, a value already in the environment wins).
Sending reuses scripts/email_summary.py: the same SMTP_USER,
SMTP_APP_PASSWORD, SMTP_HOST, SMTP_PORT and EMAIL_TO settings (recipient
defaults to SMTP_USER). EMAIL_TRIAGE=0 turns it off.

    python scripts/email_triage.py output/triage_2026-11-27.md
    python scripts/email_triage.py output/triage_2026-11-27.md --print
"""
import argparse
import os
import re
import smtplib
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import email_summary as es  # noqa: E402
from scripts.email_summary import DEFAULT_HOST, DEFAULT_PORT, REPO, html_message, send  # noqa: E402

SUBJECT_MAX = 150


def load_env(path):
    """Export KEY=VALUE lines from ``path``; values already set win."""
    try:
        f = open(path, encoding='utf-8')
    except OSError:
        return
    with f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = (s.strip() for s in line.split('=', 1))
            if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', k) and k not in os.environ:
                os.environ[k] = v


def subject_and_body(text):
    lines = text.strip('\n').splitlines()
    first = next((ln.strip().lstrip('#').strip() for ln in lines if ln.strip()), '')
    subject = first[:SUBJECT_MAX] or 'TRIAGE: empty report'
    return subject, text if text.endswith('\n') else text + '\n'


# ---------------------------------------------------------------- rich HTML
_VERDICT_COLOR = {
    'OK': es._GREEN, 'SKIPPED': es._GREY, 'NO RUN EXPECTED': es._GREY,
    'STILL RUNNING': es._AMBER, 'DEGRADED': es._AMBER,
    'NEVER STARTED': es._RED, 'DIED': es._RED, 'FAILED': es._RED, 'TRIAGE ERROR': es._RED,
}
_HEAD_LINE = re.compile(r'^TRIAGE\s+(\S+):\s*(.*)$')
_KEY_LINE = re.compile(r'^(Cause|Action taken|You need to|Health):\s*(.*)$')
_CODE = re.compile(r'`([^`]+)`')


def _inline(text):
    """Escape, link bare URLs, and set `code` spans in monospace."""
    out = es._link(text)
    return _CODE.sub(lambda m: f'<code style="font-family:{es._MONO};font-size:12px;padding:1px 4px;border-radius:3px;'
                     f'background:{es._SOFT}">{m.group(1)}</code>', out)


def _heading(line):
    """'WHAT IS AFFECTED' or '## What is affected' -> (title, aside); else None."""
    s = line.strip()
    if s.startswith('#'):
        return s.lstrip('#').strip(), ''
    head, _, aside = s.partition('(')
    head = head.strip()
    if len(head) >= 4 and head == head.upper() and re.search(r'[A-Z]{3}', head) and not s.startswith('- '):
        title = head.rstrip(':').capitalize()
        return title, ('(' + aside) if aside else ''
    return None


def _details_html(lines):
    out, para, items, code = [], [], [], []

    def flush():
        if para:
            out.append('<p style="margin:6px 0;font-size:13px">' + '<br>'.join(_inline(x) for x in para) + '</p>')
            para.clear()
        if items:
            out.append('<ul style="margin:6px 0;padding-left:20px;font-size:13px">'
                       + ''.join(f'<li style="margin:3px 0">{_inline(x)}</li>' for x in items) + '</ul>')
            items.clear()
        if code:
            out.append(f'<pre style="margin:6px 0;padding:8px 10px;border-radius:6px;background:{es._SOFT};'
                       f'border:1px solid {es._LINE};font-family:{es._MONO};font-size:11.5px;white-space:pre-wrap;'
                       f'word-break:break-word">{es._e(chr(10).join(code))}</pre>')
            code.clear()
    for ln in lines:
        if not ln.strip():
            flush()
            continue
        if ln.startswith(('  ', '\t')) and not ln.lstrip().startswith('- '):
            if para or items:
                flush()
            code.append(ln.strip())
            continue
        if code:
            flush()
        h = _heading(ln)
        if h:
            flush()
            out.append(es._h2(*h))
        elif ln.lstrip().startswith('- '):
            if para:
                flush()
            items.append(ln.lstrip()[2:])
        else:
            if items:
                flush()
            para.append(ln.strip())
    flush()
    return ''.join(out)


def _quiet(value):
    """True for a bare 'none', 'nothing' or 'all clear' (shown green); anything longer is news."""
    return value.strip().strip('.').strip().lower() in ('none', 'nothing', 'all clear')


def build_html(text):
    """The triage report as an HTML page: verdict header, key lines table, details."""
    lines = text.strip('\n').splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    first = lines[0].strip().lstrip('#').strip() if lines else ''
    m = _HEAD_LINE.match(first)
    date, verdict = (m.group(1), m.group(2).strip()) if m else ('', first or 'empty report')
    color = next((c for k, c in _VERDICT_COLOR.items() if verdict.upper().startswith(k)), es._GREY)
    rest = lines[1:] if lines else []

    keys, i = [], 0
    while i < len(rest) and not rest[i].strip():
        i += 1
    extra = []  # lines in the key block that are not key lines (the OK night's duration line)
    while i < len(rest) and rest[i].strip():
        km = _KEY_LINE.match(rest[i].strip())
        if km:
            keys.append([km.group(1), km.group(2)])
        elif keys and rest[i].startswith((' ', '\t')):
            keys[-1][1] += ' ' + rest[i].strip()
        else:
            extra.append(rest[i])
        i += 1
    details = rest[i:]

    p = [f'<div style="padding:16px 20px;border-radius:8px;background:{es._SOFT};border-top:4px solid {color}">'
         f'<div style="font-size:12px;color:{es._MUTED};text-transform:uppercase;letter-spacing:.06em">'
         'Morning triage of the stock model run</div>'
         f'<div style="margin-top:4px;font-size:22px;font-weight:600">{es._e(date or "Triage")} &nbsp;'
         f'{es._pill(verdict.upper(), color)}</div></div>']
    need = next((v for k, v in keys if k == 'You need to'), None)
    if need and not _quiet(need):
        p.append(es._box(f'<b>You need to:</b> {_inline(need)}', es._RED if color == es._RED else es._AMBER,
                         '#ffebe9' if color == es._RED else '#fff8c5'))
    if keys:
        rows = []
        for k, v in keys:
            if k == 'You need to' and v is need and not _quiet(v):
                continue  # already in the callout above
            ok = _quiet(v)
            val = f'<span style="color:{es._GREEN}">{_inline(v)}</span>' if ok else _inline(v)
            rows.append(f'<tr><td style="{es._TD};width:22%;color:{es._MUTED};white-space:nowrap">{es._e(k)}</td>'
                        f'<td style="{es._TD}">{val}</td></tr>')
        p.append('<table role="presentation" style="border-collapse:collapse;width:100%;margin-top:16px;font-size:13px">'
                 + ''.join(rows) + '</table>')
    if extra:
        p.append(f'<div style="margin-top:12px">{_details_html(extra)}</div>')
    if any(ln.strip() for ln in details):
        if not _heading(next(ln for ln in details if ln.strip())):
            p.append(es._h2('Details'))
        p.append(_details_html(details))
    return es._wrap(first or 'Triage', ''.join(p), source='scripts/email_triage.py')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('report', help='the triage report (output/triage_<RUNDATE>.md)')
    ap.add_argument('--to', help='recipient (default EMAIL_TO, else SMTP_USER)')
    ap.add_argument('--print', dest='show', action='store_true', help='print the email instead of sending it')
    a = ap.parse_args(argv)

    load_env(os.path.join(REPO, '.env'))
    if os.environ.get('EMAIL_TRIAGE', '1') == '0' and not a.show:
        print('email: EMAIL_TRIAGE=0 — not sent')
        return 0
    try:
        with open(a.report, encoding='utf-8') as f:
            text = f.read()
    except OSError as exc:
        print(f'email: cannot read {a.report}: {exc}', file=sys.stderr)
        return 1
    subject, body = subject_and_body(text)

    user = os.environ.get('SMTP_USER', '').strip()
    password = os.environ.get('SMTP_APP_PASSWORD', '').strip()
    to = a.to or os.environ.get('EMAIL_TO', '').strip() or user
    if a.show:
        print(f'To: {to or "(unset)"}\nSubject: {subject}\n\n{body}')
        return 0
    if not (user and password):
        print('email: SMTP_USER / SMTP_APP_PASSWORD not set (.env) — not sent', file=sys.stderr)
        return 1
    host = os.environ.get('SMTP_HOST', '').strip() or DEFAULT_HOST
    port = int(os.environ.get('SMTP_PORT', '').strip() or DEFAULT_PORT)
    try:
        send(html_message(subject, build_html(text), user, to), host, port, user, password)
    except smtplib.SMTPAuthenticationError as exc:
        print(f'email: {host} rejected the login for {user} ({exc.smtp_code})', file=sys.stderr)
        return 1
    except (smtplib.SMTPException, OSError) as exc:
        print(f'email: send to {to} via {host}:{port} failed: {exc}', file=sys.stderr)
        return 1
    print(f'email: sent "{subject}" to {to}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
