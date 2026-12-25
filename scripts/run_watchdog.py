#!/usr/bin/env python3
"""Email an alert when the nightly run did not start, or died without finishing.

``run_daily.sh`` emails its own digest from ``finish()``, so every run that
reaches the end reports itself. A night it never reaches the end is silent:

- the Claude desktop app could not start the scheduled task (on 2026-11-30
  its sign-in had expired: ``OAuthError session_stale_relogin``, and the stock,
  bond and currency tasks all failed at 17:05 with nothing sent);
- the run started but was killed, crashed or hibernated before ``finish()``;
- an earlier run still held the lock, so tonight's exited at once.

This script is the check that does not depend on the Claude app. launchd
(``scheduled-tasks/mac-mini/com.stockmodel.runwatchdog.plist``) runs it at
18:00 on weekdays (has tonight's run started?) and 06:15 Tuesday to Saturday
(did last night's run finish?). Each run judges the latest trading session
whose run should have started by then (``EVENING_CHECK``), and is quiet when:

- that day was not a trading session (``market_open.market_status``);
- ``output/run_summary_<date>.json`` exists (the run emailed its own result);
- a ``run_daily.sh`` for that date holds the lock (still running).

Otherwise it emails once per date and kind (marker under
``output/.watchdog/``), naming what it found and, for a run that never
started, the Claude app's own log lines from that evening.

Mail uses ``email_summary``'s SMTP settings (``SMTP_USER``,
``SMTP_APP_PASSWORD``, ``SMTP_HOST``, ``SMTP_PORT``, ``EMAIL_TO``), read from
the repo's ``.env``. ``--print`` shows the verdict and email without sending
it; ``--date`` judges a given session.
"""

import argparse
import glob
import os
import re
import smtplib
import subprocess
import sys
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import email_summary as es  # noqa: E402
from scripts.market_open import market_status  # noqa: E402

REPO = es.REPO
LOGDIR = es.LOGDIR
ET = ZoneInfo('America/New_York')
LOCK = os.path.join(REPO, 'output', '.run_daily.lock')
MARKER_DIR = os.path.join(REPO, 'output', '.watchdog')
CLAUDE_LOGDIR = os.path.expanduser('~/Library/Logs/Claude')
TASK_ID = 'the-stock-analysis-model'
# The task fires at 17:00 plus up to 320 s of jitter; by 17:45 a run that is
# going to start has started. A run_daily start before SCHEDULED_AFTER on the
# run date is a manual morning run, not that evening's.
EVENING_CHECK = time(17, 45)
SCHEDULED_AFTER = time(16, 0)
START_RE = re.compile(r'^=== run_daily start (.+?) RUNDATE=(\d{4}-\d{2}-\d{2}) from=(\S+) dry_run=(\d)')
APP_LOG_RE = re.compile(r'OAuthError|session_stale_relogin|Failed to start|' + re.escape(TASK_ID))


def load_env(path=None):
    """KEY=VALUE lines into os.environ, a value already set wins (run_daily's rules)."""
    try:
        with open(path or os.path.join(REPO, '.env'), encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                k, v = line.split('=', 1)
                if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', k.strip()):
                    os.environ.setdefault(k.strip(), v.strip())
    except OSError:
        pass


def session_to_check(now):
    """The latest trading session whose evening run should have started by ``now`` (ET)."""
    day = now.date() if now.time() >= EVENING_CHECK else now.date() - timedelta(days=1)
    for _ in range(10):
        if market_status(day)[0]:
            return day
        day -= timedelta(days=1)
    return None


def _parse_start(stamp):
    """'Tue Dec  1 05:29:48 EST 2026' -> naive datetime (the zone word dropped)."""
    parts = stamp.split()
    if len(parts) == 6:
        parts.pop(4)
    try:
        return datetime.strptime(' '.join(parts), '%a %b %d %H:%M:%S %Y')
    except ValueError:
        return None


def evening_starts(log_text, day):
    """Full (from=preflight, not dry-run) starts for ``day`` at or after SCHEDULED_AFTER that day."""
    out = []
    for line in log_text.splitlines():
        m = START_RE.match(line)
        if not m or m.group(2) != day.isoformat() or m.group(4) != '0' or m.group(3) != 'preflight':
            continue
        ts = _parse_start(m.group(1))
        if ts and ts >= datetime.combine(day, SCHEDULED_AFTER):
            out.append(ts)
    return out


def lock_holder(lock=LOCK):
    """(pid, command line) of a live process holding the run lock, else None."""
    try:
        with open(lock, encoding='utf-8') as f:
            pid = int(f.read().strip())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return None
    try:
        cmd = subprocess.run(['ps', '-o', 'command=', '-p', str(pid)], capture_output=True,
                             text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        cmd = ''
    return pid, cmd


def holder_date(cmd):
    m = re.search(r'--date[ =](\d{4}-\d{2}-\d{2})', cmd or '')
    return m.group(1) if m else None


def app_log_lines(day, logdir=CLAUDE_LOGDIR, limit=12):
    """The Claude app's lines from ``day``'s evening about starting the task."""
    prefix = day.isoformat()
    hits = []
    for path in sorted(glob.glob(os.path.join(logdir, 'main*.log'))):
        try:
            with open(path, encoding='utf-8', errors='replace') as f:
                for line in f:
                    if line.startswith(prefix) and line[11:13] >= '16' and APP_LOG_RE.search(line):
                        hits.append(line.rstrip()[:300])
        except OSError:
            continue
    hits = sorted(set(hits))
    return hits[-limit:]


def verdict(day, summary_exists, starts, holder):
    """None when all is well, else (kind, headline)."""
    if summary_exists:
        return None
    if holder:
        hdate = holder_date(holder[1])
        if hdate == day.isoformat() or (hdate is None and starts):
            return None
        return ('blocked', f'the run lock is held by pid {holder[0]} (a run for {hdate or "an unknown date"}), '
                           f'so the {day} run cannot start')
    if starts:
        return ('died', f'the {day} run started at {starts[-1]:%H:%M} but stopped before writing its summary '
                        '(killed, crashed, slept, or refused by the lock)')
    return ('not_started', f'the {day} run never started')


def build_email(day, kind, headline, log_tail, app_lines):
    rerun = f'cd "/Volumes/LaCie/Projects/Workspace Folder"; scripts/run_daily.sh --date {day}'
    subject = {
        'not_started': f'Stock model: {day} run DID NOT START',
        'died': f'Stock model: {day} run DID NOT FINISH',
        'blocked': f'Stock model: {day} run BLOCKED',
    }[kind]
    b = [subject, '', f'Watchdog: {headline}.', '']
    if kind == 'not_started':
        b += ['The Claude desktop app starts this run as a scheduled task. If it cannot',
              '(an expired sign-in, the app not running, a failed session start), nothing',
              'runs and the nightly digest is never sent.', '']
        if app_lines:
            b += ['Claude app log that evening:'] + [f'  {ln}' for ln in app_lines] + ['']
            if any('session_stale_relogin' in ln or 'OAuthError' in ln for ln in app_lines):
                b += ['Cause: the app\'s sign-in had expired. Open the Claude app on the Mac mini',
                      'and sign in again, or tonight\'s tasks will fail the same way.', '']
        else:
            b += ['No Claude app log lines for the task that evening: the app may not have',
                  'been running, or the Mac was asleep or off.', '']
    if log_tail:
        b += ['Tail of the daily log:'] + [f'  {ln}' for ln in log_tail] + ['']
    if kind == 'blocked':
        b += ['Let the running job finish, or stop it, then run this session:']
    elif kind == 'died':
        b += ['To resume (the analysis checkpoint carries over), run detached as in the',
              'runbook\'s Step 1a:']
    else:
        b += ['To run it now (it takes 4-6 h; launch it detached as in the runbook\'s Step 1a):']
    b += [f'  {rerun}', '', 'Runbook: scheduled-tasks/daily-stock-analysis/SKILL.md']
    return subject, '\n'.join(b) + '\n'


def marker_path(day, kind, marker_dir=None):
    return os.path.join(marker_dir or MARKER_DIR, f'{day}_{kind}.sent')


def main(argv=None, now=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--date', help='the session to judge, YYYY-MM-DD (default: the latest due)')
    ap.add_argument('--print', dest='show', action='store_true', help='print instead of sending')
    ap.add_argument('--force', action='store_true', help='send even if already sent for this date')
    ap.add_argument('--test', action='store_true',
                    help='send a [TEST] alert as if the session never started (checks the mail path)')
    a = ap.parse_args(argv)
    load_env()

    now = now or datetime.now(ET)
    day = date.fromisoformat(a.date) if a.date else session_to_check(now)
    if day is None or not market_status(day)[0]:
        print(f'watchdog: {day} is not a trading session — nothing to check')
        return 0

    summary = os.path.join(REPO, 'output', f'run_summary_{day}.json')
    log_path = os.path.join(LOGDIR, f'daily_{day}.log')
    try:
        with open(log_path, encoding='utf-8', errors='replace') as f:
            log_text = f.read()
    except OSError:
        log_text = ''
    starts = evening_starts(log_text, day)
    if a.test:
        v, starts, a.force = ('not_started', f'the {day} run never started'), [], True
    else:
        v = verdict(day, os.path.exists(summary), starts, lock_holder())
    if v is None:
        print(f'watchdog: {day} OK (summary written or run in progress)')
        return 0
    kind, headline = v
    print(f'watchdog: {headline}')

    tail = [ln[:200] for ln in log_text.splitlines()[-15:]] if starts else []
    app_lines = app_log_lines(day) if kind == 'not_started' else []
    subject, body = build_email(day, kind, headline, tail, app_lines)
    if a.test:
        subject, body = f'[TEST] {subject}', 'This is a test of the run watchdog; nothing failed.\n\n' + body

    user = os.environ.get('SMTP_USER', '').strip()
    password = os.environ.get('SMTP_APP_PASSWORD', '').strip()
    to = os.environ.get('EMAIL_TO', '').strip() or user
    if a.show:
        print(f'To: {to or "(unset)"}\nSubject: {subject}\n\n{body}')
        return 0
    marker = marker_path(day, kind)
    if os.path.exists(marker) and not a.force:
        print(f'watchdog: already emailed ({marker})')
        return 0
    if not (user and password):
        print('watchdog: SMTP_USER / SMTP_APP_PASSWORD not set (.env) — not sent', file=sys.stderr)
        return 1
    host = os.environ.get('SMTP_HOST', '').strip() or es.DEFAULT_HOST
    port = int(os.environ.get('SMTP_PORT', '').strip() or es.DEFAULT_PORT)
    try:
        es.send(es.message(subject, body, user, to), host, port, user, password)
    except (smtplib.SMTPException, OSError) as exc:
        print(f'watchdog: send to {to} via {host}:{port} failed: {exc}', file=sys.stderr)
        return 1
    if a.test:
        print(f'watchdog: sent "{subject}" to {to}')
        return 0
    os.makedirs(MARKER_DIR, exist_ok=True)
    with open(marker, 'w', encoding='utf-8') as f:
        f.write(now.isoformat(timespec='seconds') + '\n')
    print(f'watchdog: sent "{subject}" to {to}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
