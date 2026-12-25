"""The weekly backtest's launchd launcher: catch-up decision and retry rule."""
import importlib.util
import os
from datetime import datetime
from zoneinfo import ZoneInfo

_P = os.path.join(os.path.dirname(__file__), "..", "scheduled-tasks", "weekly-backtest", "launchd_run.py")
_spec = importlib.util.spec_from_file_location("weekly_launchd_run", _P)
lr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lr)
NY = ZoneInfo("America/New_York")


def at(day, hour):
    return datetime(2026, 12, day, hour, 0, tzinfo=NY)   # Dec 27 2026 is a Sunday


def test_sunday_always_runs():
    assert lr.decide(at(27, 9), None, True)[0]


def test_catchup_runs_when_week_missing_on_weekend_or_weekday_morning():
    assert lr.decide(at(26, 20), 1, False)[0]          # Saturday evening
    assert lr.decide(at(28, 10), 1, False)[0]          # Monday 10:00


def test_catchup_skips():
    assert not lr.decide(at(28, 10), 0, False)[0]      # summary already landed
    assert not lr.decide(at(28, 10), 2, False)[0]      # GitHub unreadable
    assert not lr.decide(at(26, 10), 1, True)[0]       # nightly running
    assert not lr.decide(at(28, 14), 1, False)[0]      # weekday 14:00 or later


def test_throttle_share():
    assert not lr.throttled("Done.  ok=4243  fresh=0  skipped=0  empty=27  errors=0")
    assert lr.throttled("Done.  ok=3000  fresh=0  skipped=0  empty=900  errors=0")
    assert not lr.throttled("no tally")


def test_retry_rule():
    ok = "RUNDATE 2026-12-27\nPUBLISHED pushed abc\nRESULT OK\n"
    assert not lr.should_retry(ok, "2026-12-27", "")[0]
    assert lr.should_retry("RUNDATE 2026-12-20\nRESULT OK\n", "2026-12-27", "")[0]     # stale status
    assert lr.should_retry("01-venv rc=0\n", "2026-12-27", "")[0]                      # died early
    failed = "RUNDATE 2026-12-27\nRESULT FAILED at 04-prices\n"
    assert lr.should_retry(failed, "2026-12-27", "Done.  ok=100  empty=900  errors=0")[0]
    assert not lr.should_retry(failed, "2026-12-27", "Done.  ok=4243  empty=27  errors=0")[0]
    assert not lr.should_retry("RUNDATE 2026-12-27\nRESULT FAILED at 06-measure\n", "2026-12-27", "")[0]
