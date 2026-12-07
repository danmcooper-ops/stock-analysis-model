# tests/test_run_watchdog.py
"""scripts/run_watchdog.py: the alert for a nightly run that never started or
never finished (2026-11-30: the Claude app's expired sign-in stopped the
scheduled task and nothing was emailed). Nothing here opens a socket."""

from datetime import date, datetime

from scripts import run_watchdog as w

ET = w.ET
D = date(2026, 11, 30)  # a Monday session


def test_session_to_check_before_and_after_evening():
    # 06:15 Tuesday judges Monday; 18:00 Monday judges Monday; 12:00 Monday judges Friday.
    assert w.session_to_check(datetime(2026, 12, 1, 6, 15, tzinfo=ET)) == D
    assert w.session_to_check(datetime(2026, 11, 30, 18, 0, tzinfo=ET)) == D
    assert w.session_to_check(datetime(2026, 11, 30, 12, 0, tzinfo=ET)) == date(2026, 11, 27)
    # Thanksgiving (Thu 11-26) is skipped: Friday morning judges Wednesday.
    assert w.session_to_check(datetime(2026, 11, 27, 6, 15, tzinfo=ET)) == date(2026, 11, 25)


def test_evening_starts_ignores_morning_dry_and_resume_starts():
    log = '\n'.join([
        '=== run_daily start Mon Nov 30 05:29:48 EST 2026 RUNDATE=2026-11-30 from=preflight dry_run=0 ===',
        '=== run_daily start Mon Nov 30 17:05:30 EST 2026 RUNDATE=2026-11-30 from=preflight dry_run=1 ===',
        '=== run_daily start Mon Nov 30 18:00:00 EST 2026 RUNDATE=2026-11-30 from=publish dry_run=0 ===',
        '=== run_daily start Mon Nov 30 17:06:00 EST 2026 RUNDATE=2026-11-27 from=preflight dry_run=0 ===',
    ])
    assert w.evening_starts(log, D) == []
    log += '\n=== run_daily start Mon Nov 30 17:05:40 EST 2026 RUNDATE=2026-11-30 from=preflight dry_run=0 ==='
    assert w.evening_starts(log, D) == [datetime(2026, 11, 30, 17, 5, 40)]


def test_verdicts():
    start = [datetime(2026, 11, 30, 17, 5)]
    own = (123, 'bash scripts/run_daily.sh --from preflight --date 2026-11-30')
    other = (123, 'bash scripts/run_daily.sh --from preflight --date 2026-11-27')
    assert w.verdict(D, True, [], None) is None              # finished: it emailed itself
    assert w.verdict(D, False, start, own) is None           # still running
    assert w.verdict(D, False, [], None)[0] == 'not_started'
    assert w.verdict(D, False, start, None)[0] == 'died'
    assert w.verdict(D, False, [], other)[0] == 'blocked'


def test_app_log_lines_pick_that_evenings_failures(tmp_path):
    (tmp_path / 'main.log').write_text('\n'.join([
        '2026-11-30 09:00:00 [error] OAuthError (morning, not the run)',
        '2026-11-30 17:05:22 [error] Cannot start session x: OAuthError (session_stale_relogin detail=too old)',
        '2026-11-30 17:05:22 [info] unrelated line',
        '2026-12-01 17:05:22 [error] OAuthError (next day)',
    ]), encoding='utf-8')
    lines = w.app_log_lines(D, logdir=str(tmp_path))
    assert len(lines) == 1 and 'session_stale_relogin' in lines[0]


def test_email_names_the_expired_sign_in_and_the_rerun():
    app = ['2026-11-30 17:05:22 [error] Cannot start session x: OAuthError (session_stale_relogin)']
    subject, body = w.build_email(D, 'not_started', 'the 2026-11-30 run never started', [], app)
    assert subject == 'Stock model: 2026-11-30 run DID NOT START'
    assert 'sign in again' in body
    assert 'scripts/run_daily.sh --date 2026-11-30' in body


def _patch(monkeypatch, tmp_path, holder=None):
    monkeypatch.setattr(w, 'REPO', str(tmp_path))
    monkeypatch.setattr(w, 'LOGDIR', str(tmp_path))
    monkeypatch.setattr(w, 'MARKER_DIR', str(tmp_path / '.watchdog'))
    monkeypatch.setattr(w, 'CLAUDE_LOGDIR', str(tmp_path))
    monkeypatch.setattr(w, 'load_env', lambda: None)
    monkeypatch.setattr(w, 'lock_holder', lambda: holder)
    (tmp_path / 'output').mkdir()
    for k, v in {'SMTP_USER': 'me@example.com', 'SMTP_APP_PASSWORD': 'x', 'EMAIL_TO': ''}.items():
        monkeypatch.setenv(k, v)
    sent = []
    monkeypatch.setattr(w.es, 'send', lambda msg, *a, **k: sent.append(msg['Subject']))
    return sent


def test_main_sends_once_per_date(monkeypatch, tmp_path):
    sent = _patch(monkeypatch, tmp_path)
    now = datetime(2026, 12, 1, 6, 15, tzinfo=ET)
    assert w.main([], now=now) == 0
    assert w.main([], now=now) == 0
    assert sent == ['Stock model: 2026-11-30 run DID NOT START']


def test_main_quiet_when_summary_exists(monkeypatch, tmp_path):
    sent = _patch(monkeypatch, tmp_path)
    (tmp_path / 'output' / 'run_summary_2026-11-30.json').write_text('{}', encoding='utf-8')
    assert w.main([], now=datetime(2026, 12, 1, 6, 15, tzinfo=ET)) == 0
    assert sent == []


def test_main_test_mode_sends_without_a_marker(monkeypatch, tmp_path):
    sent = _patch(monkeypatch, tmp_path)
    (tmp_path / 'output' / 'run_summary_2026-11-30.json').write_text('{}', encoding='utf-8')
    now = datetime(2026, 12, 1, 6, 15, tzinfo=ET)
    assert w.main(['--test'], now=now) == 0
    assert w.main(['--test'], now=now) == 0
    assert sent == ['[TEST] Stock model: 2026-11-30 run DID NOT START'] * 2
    assert not (tmp_path / '.watchdog').exists()
