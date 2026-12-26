"""Daily triage under launchd, without the Claude app (since 2026-12-26).

launchd (com.stockmodel.triage) starts this Tuesday to Saturday at 06:30 New
York, through the repo's Python: on the external LaCie drive macOS grants
removable-volume access per program, and Python has it where /bin/bash does
not. The triage needs judgment, so this runs Claude Code headless
(``claude -p``) on the runbook next to this file (SKILL.md), in auto
permission mode as the app task did. Claude writes output/triage_<RUNDATE>.md;
this launcher then emails it with scripts/email_triage.py (rich HTML), so the
email does not depend on Claude's last step.

If Claude cannot run (not signed in, the CLI missing, a crash or the 60-minute
cap) or finishes without writing a report today, this script writes
output/triage_launchd_<today>.md itself and emails that, so every morning
still ends with one email.

TRIAGE_REPO overrides the checkout (for testing a branch copy against the live one).
TRIAGE_DRY=1 runs the whole triage but prints the email instead of sending it
(and the one retry the runbook allows is not launched), for a test by hand.
Output goes to ~/Library/Logs/StockModel/triage_launchd.log.
"""
import glob
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("TRIAGE_REPO") or os.path.dirname(os.path.dirname(HERE))
RUNBOOK = os.path.join(HERE, "SKILL.md")
PY = os.path.expanduser("~/.venvs/stock-model/bin/python")
MODEL = "claude-opus-5-5"
TIMEOUT_S = 60 * 60

PROMPT = f"""You are running the morning triage of the nightly stock-analysis run on
the Mac mini. This is an unattended scheduled run started by launchd: work
fully autonomously and never pause for confirmation.

The runbook lives in the repo, version-controlled. Read it now and follow it
exactly, from Step 1 to the end:

    {RUNBOOK}

If the runbook carries a DORMANT banner, obey it: run nothing and report it as
skipped. The only outward action allowed is the one detached
`scripts/run_daily.sh --from ...` retry the runbook permits. Do not push to
`main`, open PRs, or edit code or config.

Step 7 is different here: write the report, but do NOT run
`scripts/email_triage.py` to send it. The launcher that started you sends the
report as soon as you finish. You may run it with `--print` to check the
report reads well."""

DRY_NOTE = """

THIS IS A TEST RUN (TRIAGE_DRY=1). Do every step, but do NOT launch any retry
in Step 4: write what you would have launched into the report instead."""


def log(msg):
    print(f"{datetime.now(NY):%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def find_claude():
    for c in (shutil.which("claude"), os.path.expanduser("~/.local/bin/claude")):
        if c and os.access(c, os.X_OK):
            return c
    return None


def reports_since(t0):
    return [p for p in glob.glob(os.path.join(REPO, "output", "triage_*.md"))
            if os.path.getmtime(p) >= t0 and "triage_launchd_" not in p]


def fallback_report(today, problem, tail):
    lines = [f"TRIAGE {today}: TRIAGE DID NOT RUN", "",
             f"Cause: {problem}",
             "Action taken: none; this is the launchd launcher's own report.",
             "You need to: read ~/Library/Logs/StockModel/triage_launchd.log; "
             "if Claude is signed out, run `claude auth login` (or `claude setup-token`).",
             "", "LAST OUTPUT"]
    lines += ["    " + t for t in tail.splitlines()[-40:]] or ["    (none)"]
    return "\n".join(lines) + "\n"


def main():
    try:
        return _main()
    except Exception:  # noqa: BLE001 - a crash must still end in an email
        import traceback
        tb = traceback.format_exc()
        print(tb, flush=True)
        today = f"{datetime.now(NY):%Y-%m-%d}"
        path = os.path.join(REPO, "output", f"triage_launchd_{today}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(fallback_report(today, "the triage launcher crashed", tb))
        subprocess.call([PY, "scripts/email_triage.py", path], cwd=REPO)
        return 1


def _main():
    dry = os.environ.get("TRIAGE_DRY") == "1"
    today = f"{datetime.now(NY):%Y-%m-%d}"
    t0 = time.time()
    claude = find_claude()
    out, problem = "", None
    if not claude:
        problem = "the claude CLI was not found"
    else:
        cmd = [claude, "-p", PROMPT + (DRY_NOTE if dry else ""), "--permission-mode", "auto",
               "--model", MODEL, "--output-format", "text"]
        log(f"running {claude} -p (runbook {RUNBOOK}){' DRY' if dry else ''}")
        try:
            r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=TIMEOUT_S)
            out = (r.stdout or "") + (r.stderr or "")
            print(out, flush=True)
            log(f"claude exited {r.returncode}")
            if r.returncode != 0:
                problem = f"claude -p exited {r.returncode}"
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            problem = f"claude -p ran past {TIMEOUT_S // 60} minutes and was stopped"
    if problem is None and not reports_since(t0):
        problem = "claude finished but wrote no output/triage_<RUNDATE>.md"
    if problem is None:
        report = max(reports_since(t0), key=os.path.getmtime)
        rc = subprocess.call([PY, "scripts/email_triage.py", report] + (["--print"] if dry else []), cwd=REPO)
        log(f"triage report {os.path.basename(report)} {'printed' if dry else 'emailed'} (rc={rc})")
        return 0 if rc == 0 else 1
    log(f"fallback: {problem}")
    path = os.path.join(REPO, "output", f"triage_launchd_{today}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(fallback_report(today, problem, out))
    args = [PY, "scripts/email_triage.py", path] + (["--print"] if dry else [])
    rc = subprocess.call(args, cwd=REPO)
    log(f"fallback email {'printed' if dry else 'sent'} (rc={rc})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
