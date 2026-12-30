"""The nightly run's launchd launcher: when it runs, and what it retries."""
import importlib.util
import json
import os
import plistlib
from datetime import datetime
from zoneinfo import ZoneInfo

_D = os.path.join(os.path.dirname(__file__), "..", "scheduled-tasks", "daily-stock-analysis")
_spec = importlib.util.spec_from_file_location("nightly_launchd_run", os.path.join(_D, "launchd_run.py"))
lr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lr)
NY = ZoneInfo("America/New_York")


def test_runs_only_on_weekday_evenings():
    assert lr.decide(datetime(2026, 12, 30, 17, 5, tzinfo=NY))[0]
    assert not lr.decide(datetime(2026, 12, 31, 8, 0, tzinfo=NY))[0]    # woke the next morning
    assert not lr.decide(datetime(2027, 1, 2, 17, 5, tzinfo=NY))[0]     # Saturday


def steps(**rcs):
    return {"steps": [{"step": k, "rc": v} for k, v in rcs.items()]}


def test_retries_only_pushes_and_publishes():
    assert lr.retry_from(steps(analyze=0, archive_push=0, publish=0)) is None
    assert lr.retry_from(steps(archive_push=0, publish=1)) == "publish"
    assert lr.retry_from(steps(publish=0, publish_cloudflare=1)) == "publish"
    assert lr.retry_from(steps(archive_push=1, publish=1)) == "archive"
    assert lr.retry_from(steps(analyze=1, publish="skipped")) is None
    assert lr.retry_from(steps(coverage=4, archive_snapshot=2)) is None
    assert lr.retry_from(None) is None


def test_an_old_summary_does_not_count(tmp_path):
    p = tmp_path / "run_summary.json"
    p.write_text(json.dumps({"status": "ok"}))
    os.utime(p, (1000, 1000))
    assert lr.read_summary(str(p), 2000) is None
    assert lr.read_summary(str(p), 500) == {"status": "ok"}
    assert lr.read_summary(str(tmp_path / "none"), 0) is None


def test_lock_pid(tmp_path):
    lock = tmp_path / ".run_daily.lock"
    assert lr.lock_pid(str(lock)) is None
    lock.write_text(str(os.getpid()))
    assert lr.lock_pid(str(lock)) == os.getpid()


def test_plist_fires_weekdays_and_is_not_throttled():
    with open(os.path.join(_D, "com.stockmodel.nightly.plist"), "rb") as f:
        p = plistlib.load(f)
    assert [(d["Weekday"], d["Hour"], d["Minute"]) for d in p["StartCalendarInterval"]] == \
        [(d, 17, 5) for d in range(1, 6)]
    assert p["ProcessType"] == "Interactive" and p["AbandonProcessGroup"] is True
