import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_sweep", ROOT / "scripts" / "run_sweep.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)

SWEEP = {"name": "t", "base": "b.yaml",
         "grids": [{"model_name": ["q/A", "q/B"], "seq_len": [512], "micro_batch": [1, 2, 4]}]}


def fake(statuses, calls):
    def run_one(sweep, point, out_dir, timeout):
        calls.append(point["name"])
        summary = {"status": statuses.get(point["name"], "ok"), "phase": "done", "measured": {}}
        (out_dir / point["name"]).mkdir()
        (out_dir / point["name"] / "summary.json").write_text(json.dumps(summary))
        return summary
    return run_one


def test_real_grid():
    points = rs.expand(yaml.safe_load((ROOT / "configs" / "sweep_baseline_oom.yaml").read_text()))
    assert len(points) == len({p["name"] for p in points}) == 36
    batches = [p["micro_batch"] for p in points]
    assert batches == sorted(batches)


def test_oom_skips_larger_batches_of_that_line_only(tmp_path):
    calls = []
    rows, complete = rs.run_sweep(SWEEP, tmp_path, 9, fake({"A_s512_b2": "oom"}, calls))
    status = {r["name"]: r["status"] for r in rows}
    assert status["A_s512_b4"] == "skipped_after_oom"
    assert status["B_s512_b4"] == "ok"
    assert "A_s512_b4" not in calls
    assert complete


def test_resume_does_not_run_finished_points(tmp_path):
    rs.run_sweep(SWEEP, tmp_path, 9, fake({"A_s512_b2": "oom"}, []))
    calls = []
    rows, _ = rs.run_sweep(SWEEP, tmp_path, 9, fake({}, calls))
    assert calls == []
    assert len(rows) == 6


def test_resume_runs_failed_points_again_and_keeps_the_old_folder(tmp_path):
    (tmp_path / "A_s512_b1").mkdir()
    (tmp_path / "B_s512_b1").mkdir()
    (tmp_path / "B_s512_b1" / "summary.json").write_text('{"status": "error"}')
    calls = []
    _, complete = rs.run_sweep(SWEEP, tmp_path, 9, fake({}, calls))
    assert {"A_s512_b1", "B_s512_b1"} <= set(calls)
    assert complete
    assert len(list(tmp_path.glob("*.failed-*"))) == 2


@pytest.mark.parametrize("status", ["error", "crash", "timeout"])
def test_two_failures_in_a_row_stop_the_sweep(tmp_path, status):
    calls = []
    _, complete = rs.run_sweep(SWEEP, tmp_path, 9, fake({"A_s512_b1": status, "B_s512_b1": status}, calls))
    assert len(calls) == 2
    assert not complete


def test_one_failure_continues_but_is_not_complete(tmp_path):
    rows, complete = rs.run_sweep(SWEEP, tmp_path, 9, fake({"A_s512_b1": "error"}, []))
    assert len(rows) == 6
    assert not complete


def test_time_limit(tmp_path):
    calls = []
    _, complete = rs.run_sweep(SWEEP, tmp_path, 0, fake({}, calls))
    assert calls == []
    assert not complete


def test_uncommitted_code_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(SWEEP))
    monkeypatch.setattr(rs, "run_sweep", lambda *a: ([], True))
    for dirty, code in ((True, 1), (None, 1), (False, 0)):
        monkeypatch.setattr(rs, "git_state", lambda: {"git_dirty": dirty})
        assert rs.main([str(path), "--out", str(tmp_path)]) == code
