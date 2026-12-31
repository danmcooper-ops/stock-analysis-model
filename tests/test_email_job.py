"""scripts/email_job.py: the shared job-outcome email."""
from scripts import email_job as ej
from scripts import email_summary as es


def test_subject():
    assert ej.subject('Monthly cleanup', '2027-01-01', 'ok') == 'Monthly cleanup 2027-01-01: OK'


def test_html_has_pill_table_details_and_dark_mode():
    page = ej.build_html('Weekly backtest', '2026-12-28', 'skipped', 'Catch-up <skipped>',
                         [('Reason', 'summary already landed')], 'a\nb & c\n')
    assert es._GREY in page and 'SKIPPED' in page
    assert 'Catch-up &lt;skipped&gt;' in page
    assert 'summary already landed' in page
    assert 'b &amp; c' in page
    assert 'prefers-color-scheme: dark' in page
    assert '<!DOCTYPE html>' in page


def test_unknown_status_is_red_and_details_are_capped():
    page = ej.build_html('X', 'd', 'weird', details='\n'.join(str(i) for i in range(200)))
    assert es._RED in page
    assert 'last 80 lines' in page and '>119\n' not in page


def test_plain_and_print(capsys):
    assert ej.main(['--job', 'J', '--status', 'failed', '--date', '2026-12-28', '--line', 'A=1',
                    '--headline', 'boom', '--print']) == 0
    out = capsys.readouterr().out
    assert out.startswith('J 2026-12-28: FAILED\n') and 'A: 1' in out and 'boom' in out
