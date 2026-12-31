#!/usr/bin/env python3
"""Email a scheduled job's outcome as rich HTML, in the nightly summary's style.

For the launchd jobs that have no report email of their own: the monthly
cleanup, and the launchers' own outcomes (a weekly catch-up that was skipped,
a launcher that crashed). The jobs with their own digest keep it: the nightly
(email_summary.py), the triage (email_triage.py), the weekly backtest
(email_backtest.py), the bond run and the currency check.

    python scripts/email_job.py --job "Monthly cleanup" --status ok \
        --headline "Freed 3.2 GB" --line "Free space=58.8 GB before, 62.0 GB after" \
        --details-file /path/to/log_tail.txt

The subject is ``<job> <date>: <STATUS>`` (``--date`` defaults to today, New
York). The body is a status pill, the headline, the ``--line KEY=VALUE`` rows
as a table, then the details file as a monospace block (last 80 lines). HTML
only, light and dark, like the other emails. ``--print`` shows it as plain
text instead of sending; ``--html PATH`` also writes the HTML.

SMTP settings come from .env through scripts/email_summary.py's sender
(SMTP_USER, SMTP_APP_PASSWORD, SMTP_HOST, SMTP_PORT, EMAIL_TO). Stdlib only.
Exit status: 0 sent (or printed), 1 not sent.
"""
import argparse
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import email_summary as es  # noqa: E402
from scripts.email_triage import load_env  # noqa: E402

STATUS_COLOR = {'ok': es._GREEN, 'skipped': es._GREY, 'degraded': es._AMBER, 'warning': es._AMBER,
                'failed': es._RED}
DETAIL_LINES = 80


def subject(job, date, status):
    return f'{job} {date}: {status.upper()}'


def build_html(job, date, status, headline='', lines=(), details=''):
    color = STATUS_COLOR.get(status.lower(), es._RED)
    p = [f'<div style="margin:0 0 6px;color:{es._MUTED};font-size:12px">{es._e(job)} · {es._e(date)}</div>',
         f'<div style="margin:0 0 12px">{es._pill(status.upper(), color)}</div>']
    if headline:
        p.append(f'<p style="margin:0 0 12px;font-size:15px;color:{es._INK}">{es._link(headline)}</p>')
    rows = [[es._e(k), es._link(v)] for k, v in lines]
    if rows:
        p.append(es._table(['Item', 'Value'], rows))
    tail = details.splitlines()[-DETAIL_LINES:]
    if tail:
        p.append(es._h2('Details', f'last {len(tail)} lines'))
        p.append(f'<pre style="margin:0;padding:10px;background:{es._SOFT};border:1px solid {es._LINE};'
                 f'border-radius:4px;font-family:{es._MONO};font-size:11px;white-space:pre-wrap;'
                 f'color:{es._INK}">{es._e(chr(10).join(tail))}</pre>')
    return es._wrap(subject(job, date, status), ''.join(p), source='scripts/email_job.py')


def plain(job, date, status, headline='', lines=(), details=''):
    out = [subject(job, date, status), '']
    if headline:
        out += [headline, '']
    out += [f'{k}: {v}' for k, v in lines]
    tail = details.splitlines()[-DETAIL_LINES:]
    if tail:
        out += ['', 'DETAILS'] + ['    ' + t for t in tail]
    return '\n'.join(out) + '\n'


def _pair(text):
    k, sep, v = text.partition('=')
    if not sep:
        raise argparse.ArgumentTypeError(f'--line needs KEY=VALUE, got {text!r}')
    return k.strip(), v.strip()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--job', required=True)
    ap.add_argument('--status', required=True, help='ok, skipped, warning, degraded or failed')
    ap.add_argument('--date', default=f'{datetime.now(ZoneInfo("America/New_York")):%Y-%m-%d}')
    ap.add_argument('--headline', default='')
    ap.add_argument('--line', type=_pair, action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--details-file')
    ap.add_argument('--to')
    ap.add_argument('--print', dest='show', action='store_true')
    ap.add_argument('--html', metavar='PATH')
    a = ap.parse_args(argv)
    details = ''
    if a.details_file:
        try:
            with open(a.details_file, encoding='utf-8', errors='replace') as f:
                details = f.read()
        except OSError as e:
            details = f'(could not read {a.details_file}: {e})'
    args = (a.job, a.date, a.status, a.headline, a.line, details)
    body = build_html(*args)
    if a.html:
        with open(a.html, 'w', encoding='utf-8') as f:
            f.write(body)
    if a.show:
        print(plain(*args), end='')
        return 0
    load_env(os.path.join(es.REPO, '.env'))
    user = os.environ.get('SMTP_USER', '')
    password = os.environ.get('SMTP_APP_PASSWORD', '')
    to = a.to or os.environ.get('EMAIL_TO') or user
    if not (user and password):
        print('email: SMTP_USER or SMTP_APP_PASSWORD missing; not sent', file=sys.stderr)
        return 1
    host = os.environ.get('SMTP_HOST') or es.DEFAULT_HOST
    port = int(os.environ.get('SMTP_PORT') or es.DEFAULT_PORT)
    try:
        es.send(es.html_message(subject(a.job, a.date, a.status), body, user, to), host, port, user, password)
    except Exception as e:  # noqa: BLE001 - report any send failure, never crash the job
        print(f'email: not sent ({type(e).__name__}: {e})', file=sys.stderr)
        return 1
    print(f'email: sent "{subject(a.job, a.date, a.status)}"')
    return 0


if __name__ == '__main__':
    sys.exit(main())
