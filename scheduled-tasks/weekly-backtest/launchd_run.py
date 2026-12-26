"""Weekly backtest under launchd, without the Claude app (since 2026-12-27).

launchd (com.stockmodel.weekly) starts this every Sunday at 09:45 New York,
through the repo's Python: on the external LaCie drive macOS grants
removable-volume access per program, and Python has it where /bin/bash does
not. It does what the app task's runbook (SKILL.md) had Claude do:

1. Decide. Sunday always runs. On any other day the firing is a catch-up
   (launchd fires a missed Sunday once the Mac wakes): it runs only when no
   summary landed in the last 5 days, the nightly is not running, and it is
   a weekend or a weekday before 14:00 New York.
2. Run mac_run.sh in place, as a child (launchd has no 2 h limit), unless a
   live run already holds the lock. mac_run.sh emails the outcome itself.
3. Retry once, only when the run died without a RESULT for this RUNDATE, or
   failed at 04-prices with Yahoo throttling (10% or more `empty` results on
   a download pass). A second failure is left to the email and this log.

WEEKLY_FORCE=1 skips the decision, for a run by hand. SMOKE=1 and DRY_RUN=1
pass through to run.sh unchanged.

Every firing ends with an email: mac_run.sh mails each run it makes
(email_backtest.py), and this launcher mails, through scripts/email_job.py,
a firing that runs nothing (a skipped catch-up, a run already holding the
lock) or its own crash.

Everything it decides is printed to ~/Library/Logs/StockModel/weekly_launchd.log.
"""
import os
import re
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
W = os.path.expanduser("~/Library/Application Support/StockModel/backtest")
THROTTLE_SHARE = 0.10
CATCHUP_WEEKDAY_CUTOFF_HOUR = 14


def decide(now, weekly_rc, nightly_running):
    """(run, reason) for a firing at *now* (New York time)."""
    if now.weekday() == 6:
        return True, "Sunday"
    if weekly_rc == 2:
        return False, "catch-up skipped: GitHub could not be read (weekly-check rc=2)"
    if weekly_rc != 1:
        return False, "catch-up skipped: this week's summary already landed"
    if nightly_running:
        return False, "catch-up skipped: the nightly is running"
    if now.weekday() < 5 and now.hour >= CATCHUP_WEEKDAY_CUTOFF_HOUR:
        return False, "catch-up skipped: weekday after 14:00, the nightly starts at 17:05"
    return True, "catch-up: no summary in the last 5 days"


def throttled(prices_log_text):
    """True when any download pass came back 10% or more `empty`."""
    for ok, empty in re.findall(r"Done\.\s+ok=(\d+)\s.*?empty=(\d+)", prices_log_text):
        ok, empty = int(ok), int(empty)
        if ok + empty and empty / (ok + empty) >= THROTTLE_SHARE:
            return True
    return False


def should_retry(status_text, rundate, prices_log_text):
    """(retry, reason) after a run, from status.txt and logs/04-prices.log."""
    if f"RUNDATE {rundate}" not in status_text or "RESULT" not in status_text:
        return True, "the run ended without a RESULT for this RUNDATE"
    if "RESULT FAILED at 04-prices" in status_text and throttled(prices_log_text):
        return True, "04-prices failed with Yahoo throttling"
    return False, ""


def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _lock_live():
    try:
        pid = int(_read(os.path.join(W, ".weekly.lock")).strip())
    except ValueError:
        return False
    cmd = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
    return "mac_run.sh" in cmd


def log(msg):
    print(f"{datetime.now(NY):%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def notify(status, headline, lines=(), details=""):
    """Mail a launcher outcome that mac_run.sh does not mail itself."""
    if os.environ.get("SMOKE") == "1" or os.environ.get("DRY_RUN") == "1":
        log(f"(smoke/dry: no launcher email) {status}: {headline}")
        return
    args = [sys.executable, "scripts/email_job.py", "--job", "Weekly backtest", "--status", status,
            "--headline", headline] + [a for k, v in lines for a in ("--line", f"{k}={v}")]
    tmp = None
    if details:
        tmp = os.path.join(W, ".launcher_details.txt")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(details)
        args += ["--details-file", tmp]
    subprocess.call(args, cwd=REPO)


def main():
    try:
        return _main()
    except Exception:  # noqa: BLE001 - a crash must still end in an email
        import traceback
        tb = traceback.format_exc()
        print(tb, flush=True)
        notify("failed", "The weekly backtest launcher crashed before it could finish",
               details=tb)
        return 1


def _main():
    now = datetime.now(NY)
    nightly = subprocess.run(["pgrep", "-f", r"run_daily\.sh|analyze_stock\.py"],
                             capture_output=True).returncode == 0
    weekly_rc = None
    if now.weekday() != 6:
        weekly_rc = subprocess.run(
            [sys.executable, "scripts/check_eod_delivery.py", "--repo", "danmcooper-ops/stock-analysis-model",
             "--kind", "weekly", "--max-age-days", "5"], cwd=REPO).returncode
    run, reason = decide(now, weekly_rc, nightly)
    if os.environ.get("WEEKLY_FORCE") == "1" and not run:
        run, reason = True, f"WEEKLY_FORCE=1 (would have been: {reason})"
    log(f"decision: {'run' if run else 'skip'} ({reason})")
    if not run:
        notify("skipped", "This firing ran no backtest", [("Reason", reason)])
        return 0
    if _lock_live():
        log("a weekly run already holds the lock; not launching")
        notify("skipped", "A weekly run already holds the lock; this firing started nothing",
               [("Lock", os.path.join(W, ".weekly.lock"))])
        return 0
    rundate = f"{now:%Y-%m-%d}"
    env = dict(os.environ, RUNDATE=rundate)
    for attempt in (1, 2):
        log(f"attempt {attempt}: mac_run.sh RUNDATE {rundate}")
        rc = subprocess.call(["/bin/bash", os.path.join(HERE, "mac_run.sh")], cwd=REPO, env=env)
        status = _read(os.path.join(W, "status.txt"))
        result = next((line for line in status.splitlines() if line.startswith("RESULT")), "no RESULT")
        published = next((line for line in status.splitlines() if line.startswith("PUBLISHED")), "")
        log(f"attempt {attempt}: mac_run.sh exited {rc}; {result} {published}".rstrip())
        retry, why = should_retry(status, rundate, _read(os.path.join(W, "logs", "04-prices.log")))
        if not retry:
            return 0 if result.startswith("RESULT OK") else 1
        if attempt == 1:
            log(f"retrying once: {why}")
        else:
            log(f"second failure, not retried: {why}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
