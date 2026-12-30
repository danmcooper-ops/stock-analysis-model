"""Nightly stock-analysis run under launchd, without the Claude app (since 2026-12-30).

launchd (com.stockmodel.nightly) starts this on weekdays at 17:05 New York,
through the repo's Python: on the external LaCie drive macOS grants
removable-volume access per program, and Python has it where /bin/bash does
not. It does what the app task's runbook (SKILL.md) had Claude do, except the
written summary, which run_daily.sh's own digest email and the 06:30 triage
cover:

1. Decide. Only a weekday from 16:00 on runs. launchd also fires a missed job
   when the Mac wakes; the next morning that would analyze a session that has
   not traded yet, so it is skipped, and the run watchdog's email names the
   missed session and the command to run it.
2. Run scripts/run_daily.sh for today, in its own session, and wait for it.
   Unloading this job therefore never kills a run. A live run lock means
   another run is on: nothing is launched.
3. Retry once, after 10 minutes, only when the summary shows that a push or a
   publish failed (RETRIES). Every other failure is left to the triage.

It raises the open-file limit first: launchd gives a job 256, and the run
opens thousands of files.

For a test by hand: NIGHTLY_DRY=1 passes --dry-run (plan only, no retry), and
NIGHTLY_DATE=YYYY-MM-DD names the session and skips the decision.

Decisions go to ~/Library/Logs/StockModel/nightly_launchd.log, the run's own
log to daily_<date>.log there, and anything printed before that log opens to
run_daily_launchd.out (rewritten each night).
"""
import json
import os
import resource
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
LOGDIR = os.path.expanduser("~/Library/Logs/StockModel")
EARLIEST_HOUR = 16
OPEN_FILES = 65536
RETRY_WAIT_S = 600
# (step that failed, --from value), first match wins: archive also republishes.
RETRIES = (("archive_push", "archive"), ("publish", "publish"), ("publish_cloudflare", "publish"))


def log(msg):
    print(f"{datetime.now(NY):%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def decide(now):
    """(run, reason) for a firing at *now* (New York time)."""
    if now.weekday() >= 5:
        return False, "weekend; a missed run is the watchdog's to report"
    if now.hour < EARLIEST_HOUR:
        return False, "before 16:00, a late catch-up firing; a missed run is the watchdog's to report"
    return True, "weekday evening"


def retry_from(summary):
    """The --from value for the one retry, or None."""
    failed = {s.get("step") for s in (summary or {}).get("steps") or []
              if isinstance(s.get("rc"), int) and s["rc"] != 0}
    return next((frm for step, frm in RETRIES if step in failed), None)


def read_summary(path, since):
    """The run summary written after *since*, or None."""
    try:
        if os.path.getmtime(path) < since:
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def lock_pid(path):
    """PID of the live process holding the run lock, or None."""
    try:
        with open(path, encoding="utf-8") as f:
            pid = int(f.read().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def raise_file_limit():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = OPEN_FILES if hard == resource.RLIM_INFINITY else min(OPEN_FILES, hard)
    if soft != resource.RLIM_INFINITY and soft < want:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    return resource.getrlimit(resource.RLIMIT_NOFILE)[0]


def run(args, out_mode):
    """run_daily.sh with *args*: (exit code, start time)."""
    t0 = time.time()
    cmd = ["/bin/bash", os.path.join(REPO, "scripts", "run_daily.sh"), *args]
    with open(os.path.join(LOGDIR, "run_daily_launchd.out"), out_mode) as out:
        p = subprocess.Popen(cmd, cwd=REPO, stdin=subprocess.DEVNULL, stdout=out,
                             stderr=subprocess.STDOUT, start_new_session=True)
        log(f"launched pid {p.pid}: run_daily.sh {' '.join(args)}")
        return p.wait(), t0


def main():
    now = datetime.now(NY)
    dry = os.environ.get("NIGHTLY_DRY") == "1"
    day = os.environ.get("NIGHTLY_DATE")
    if day:
        log(f"decision: run (NIGHTLY_DATE={day})")
    else:
        go, reason = decide(now)
        log(f"decision: {'run' if go else 'skip'} ({reason})")
        if not go:
            return 0
        day = f"{now:%Y-%m-%d}"
    pid = lock_pid(os.path.join(REPO, "output", ".run_daily.lock"))
    if pid and not dry:
        log(f"a run already holds the lock (pid {pid}); not launching")
        return 0
    os.makedirs(LOGDIR, exist_ok=True)
    log(f"open-file limit {raise_file_limit()}")
    path = os.path.join(REPO, "output", f"run_summary_{day}.json")
    rc, t0 = run(["--date", day] + (["--dry-run"] if dry else []), "w")
    if dry:
        log(f"dry run exited {rc}")
        return rc
    summary = read_summary(path, t0)
    log(f"exited {rc}; status {summary.get('status') if summary else 'none (no summary: it died)'}")
    frm = retry_from(summary)
    if frm:
        log(f"retrying once from {frm} in {RETRY_WAIT_S // 60} min")
        time.sleep(RETRY_WAIT_S)
        rc, t0 = run(["--from", frm, "--date", day], "a")
        summary = read_summary(path, t0)
        log(f"retry exited {rc}; status {summary.get('status') if summary else 'none'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
