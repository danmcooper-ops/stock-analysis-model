"""The daily triage's launchd launcher: fallback report and report detection."""
import importlib.util
import os
import time

_P = os.path.join(os.path.dirname(__file__), "..", "scheduled-tasks", "daily-triage", "launchd_run.py")
_spec = importlib.util.spec_from_file_location("triage_launchd_run", _P)
lr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lr)


def test_fallback_report_first_line_is_the_subject():
    text = lr.fallback_report("2026-12-26", "claude -p exited 1", "Not logged in\nRun claude auth login")
    first = text.splitlines()[0]
    assert first == "TRIAGE 2026-12-26: TRIAGE DID NOT RUN"
    assert "Cause: claude -p exited 1" in text
    assert "    Run claude auth login" in text


def test_reports_since_ignores_old_and_fallback_files(tmp_path, monkeypatch):
    monkeypatch.setattr(lr, "REPO", str(tmp_path))
    out = tmp_path / "output"
    out.mkdir()
    old = out / "triage_2026-12-23.md"
    old.write_text("x")
    os.utime(old, (1, 1))
    t0 = time.time() - 1
    (out / "triage_launchd_2026-12-26.md").write_text("x")
    assert lr.reports_since(t0) == []
    (out / "triage_2026-12-24.md").write_text("x")
    assert [os.path.basename(p) for p in lr.reports_since(t0)] == ["triage_2026-12-24.md"]


def test_runbook_path_is_next_to_the_launcher():
    assert lr.RUNBOOK.endswith(os.path.join("daily-triage", "SKILL.md"))
    assert os.path.exists(lr.RUNBOOK)
