# tests/test_email_triage.py
"""scripts/email_triage.py: the morning triage email. Nothing opens a socket."""

import os

from scripts import email_triage as et


def test_subject_is_first_line():
    s, body = et.subject_and_body('TRIAGE 2026-11-27: OK\nHealth: all clear')
    assert s == 'TRIAGE 2026-11-27: OK'
    assert body.endswith('\n')


def test_subject_skips_blank_and_heading_marks():
    s, _ = et.subject_and_body('\n\n# TRIAGE 2026-11-27: FAILED\nCause: x\n')
    assert s == 'TRIAGE 2026-11-27: FAILED'


def test_empty_report_gets_a_subject():
    s, _ = et.subject_and_body('')
    assert s == 'TRIAGE: empty report'


def test_load_env_keeps_existing_values(tmp_path, monkeypatch):
    env = tmp_path / '.env'
    env.write_text('# c\nTRIAGE_T_A=from_file\nTRIAGE_T_B = b \nbad line\n')
    monkeypatch.setenv('TRIAGE_T_A', 'already')
    monkeypatch.delenv('TRIAGE_T_B', raising=False)
    et.load_env(str(env))
    assert os.environ['TRIAGE_T_A'] == 'already'
    assert os.environ['TRIAGE_T_B'] == 'b'
    monkeypatch.delenv('TRIAGE_T_B')


def test_print_mode_sends_nothing(tmp_path, capsys, monkeypatch):
    rpt = tmp_path / 'triage.md'
    rpt.write_text('TRIAGE 2026-11-27: OK\nHealth: all clear\n')
    monkeypatch.setattr(et, 'send', lambda *a, **k: (_ for _ in ()).throw(AssertionError('sent')))
    assert et.main([str(rpt), '--print', '--to', 'x@example.com']) == 0
    out = capsys.readouterr().out
    assert 'Subject: TRIAGE 2026-11-27: OK' in out


def test_send_called_with_settings(tmp_path, monkeypatch):
    rpt = tmp_path / 'triage.md'
    rpt.write_text('TRIAGE 2026-11-27: DIED\n')
    monkeypatch.setattr(et, 'load_env', lambda p: None)
    monkeypatch.setenv('SMTP_USER', 'me@example.com')
    monkeypatch.setenv('SMTP_APP_PASSWORD', 'pw')
    monkeypatch.delenv('EMAIL_TO', raising=False)
    monkeypatch.delenv('EMAIL_TRIAGE', raising=False)
    seen = {}
    monkeypatch.setattr(et, 'send', lambda msg, host, port, user, pw: seen.update(
        subject=msg['Subject'], to=msg['To'], host=host, port=port))
    assert et.main([str(rpt)]) == 0
    assert seen == {'subject': 'TRIAGE 2026-11-27: DIED', 'to': 'me@example.com',
                    'host': et.DEFAULT_HOST, 'port': et.DEFAULT_PORT}


def test_missing_credentials_is_an_error(tmp_path, monkeypatch):
    rpt = tmp_path / 'triage.md'
    rpt.write_text('TRIAGE 2026-11-27: OK\n')
    monkeypatch.setattr(et, 'load_env', lambda p: None)
    monkeypatch.delenv('SMTP_USER', raising=False)
    monkeypatch.delenv('SMTP_APP_PASSWORD', raising=False)
    monkeypatch.delenv('EMAIL_TRIAGE', raising=False)
    assert et.main([str(rpt)]) == 1


REPORT = """TRIAGE 2026-12-02: DEGRADED

Cause: Treasury moved the yield-curve address (sidemodel_bonds, rc=1).
Action taken: none. No allowed retry applies.
You need to: change one URL in `bonds/data/treasury_curve_client.py`.
Health: all clear

THE FIX (one URL)
In the client, request:
  https://home.treasury.gov/par-yield-curve-rates-{year}.xml
- Tested for 2026 <only>.
"""


def test_html_has_verdict_keys_and_details():
    page = et.build_html(REPORT)
    assert '2026-12-02' in page and '>DEGRADED</span>' in page
    assert '<b>You need to:</b>' in page and page.count('change one URL') == 1  # callout, not repeated in the table
    assert '>Cause</td>' in page and '>Health</td>' in page
    assert '>The fix <span' in page and '(one URL)' in page            # ALL-CAPS line -> heading
    assert '<pre' in page and 'par-yield-curve-rates-{year}.xml' in page  # indented -> code block
    assert '<li' in page and 'Tested for 2026 &lt;only&gt;.' in page     # list item, escaped
    assert '<code' in page and 'prefers-color-scheme' in page


def test_html_green_only_for_a_bare_quiet_value():
    page = et.build_html(REPORT)
    health = page.split('>Health</td>')[1].split('</tr>')[0]
    action = page.split('>Action taken</td>')[1].split('</tr>')[0]
    assert 'class="g"' in health and 'class="g"' not in action


def test_clean_ok_night_has_no_callout():
    page = et.build_html('TRIAGE 2026-12-08: OK\n\nHealth: all clear\nRun total 4h41m.\n')
    assert '>OK</span>' in page and 'You need to' not in page and 'Run total 4h41m.' in page


def test_sent_email_is_html_only(tmp_path, monkeypatch):
    rpt = tmp_path / 'triage.md'
    rpt.write_text(REPORT)
    monkeypatch.setattr(et, 'load_env', lambda p: None)
    monkeypatch.setenv('SMTP_USER', 'me@example.com')
    monkeypatch.setenv('SMTP_APP_PASSWORD', 'pw')
    monkeypatch.delenv('EMAIL_TRIAGE', raising=False)
    sent = []
    monkeypatch.setattr(et, 'send', lambda msg, *a: sent.append(msg))
    assert et.main([str(rpt)]) == 0
    assert sent[0].get_content_type() == 'text/html' and not sent[0].is_multipart()
