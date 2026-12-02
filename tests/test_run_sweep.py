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
    assert len(points) == len({p["name"] for p in points}) == 45
    batches = [p["micro_batch"] for p in points]
    assert batches == sorted(batches)


def test_oom_skips_larger_batches_of_that_line_only(tmp_path):
    calls = []
    rows, complete = rs.run_sweep(SWEEP, tmp_path, 9, run_one=fake({"A_s512_b2": "oom"}, calls))
    status = {r["name"]: r["status"] for r in rows}
    assert status["A_s512_b4"] == "skipped_after_oom"
    assert status["B_s512_b4"] == "ok"
    assert "A_s512_b4" not in calls
    assert complete


def test_resume_does_not_run_finished_points(tmp_path):
    rs.run_sweep(SWEEP, tmp_path, 9, run_one=fake({"A_s512_b2": "oom"}, []))
    calls = []
    rows, _ = rs.run_sweep(SWEEP, tmp_path, 9, run_one=fake({}, calls))
    assert calls == []
    assert len(rows) == 6


def test_resume_runs_failed_points_again_and_keeps_the_old_folder(tmp_path):
    (tmp_path / "A_s512_b1").mkdir()
    (tmp_path / "B_s512_b1").mkdir()
    (tmp_path / "B_s512_b1" / "summary.json").write_text('{"status": "error"}')
    calls = []
    _, complete = rs.run_sweep(SWEEP, tmp_path, 9, run_one=fake({}, calls))
    assert {"A_s512_b1", "B_s512_b1"} <= set(calls)
    assert complete
    assert len(list(tmp_path.glob("*.failed-*"))) == 2


@pytest.mark.parametrize("status", ["error", "crash", "timeout"])
def test_two_failures_in_a_row_stop_the_sweep(tmp_path, status):
    calls = []
    _, complete = rs.run_sweep(SWEEP, tmp_path, 9, run_one=fake({"A_s512_b1": status, "B_s512_b1": status}, calls))
    assert len(calls) == 2
    assert not complete


def test_skipped_and_finished_points_do_not_reset_the_failure_count(tmp_path):
    sweep = {**SWEEP, "grids": [{"model_name": ["q/A"], "seq_len": [1, 2, 3, 4], "micro_batch": [1, 2]}]}
    statuses = {"A_s1_b1": "ok", "A_s2_b1": "oom", "A_s1_b2": "error", "A_s4_b2": "error"}
    (tmp_path / "A_s3_b2").mkdir()
    (tmp_path / "A_s3_b2" / "summary.json").write_text('{"status": "ok"}')
    rows, complete = rs.run_sweep(sweep, tmp_path, 9, run_one=fake(statuses, []))
    assert [r["status"] for r in rows[-4:]] == ["error", "skipped_after_oom", "ok", "error"]
    assert not complete
    calls = []
    sweep["grids"][0]["seq_len"] = [1, 2, 3, 4, 5]
    for old in tmp_path.glob("A_s?_b?"):
        old.rename(f"{old}.old")
    (tmp_path / "A_s3_b2").mkdir()
    (tmp_path / "A_s3_b2" / "summary.json").write_text('{"status": "ok"}')
    rs.run_sweep(sweep, tmp_path, 9, run_one=fake(statuses, calls))
    assert calls[-1] == "A_s4_b2"


def test_point_time_limit(tmp_path):
    limits = []

    def run_one(sweep, point, out_dir, timeout):
        limits.append(timeout)
        return {"status": "ok"}

    rs.run_sweep(SWEEP, tmp_path, 120, max_point_minutes=20, run_one=run_one)
    assert limits == [1200] * 6
    limits.clear()
    rs.run_sweep(SWEEP, tmp_path, 5, max_point_minutes=20, run_one=run_one)
    assert all(290 < t <= 300 for t in limits)


def test_point_that_hangs_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "command", lambda *a: [rs.sys.executable, "-c", "import time; time.sleep(60)"])
    start = rs.time.monotonic()
    assert rs.run_point(SWEEP, {"name": "x"}, tmp_path, 0.5)["status"] == "timeout"
    assert rs.time.monotonic() - start < 10


def test_one_failure_continues_but_is_not_complete(tmp_path):
    rows, complete = rs.run_sweep(SWEEP, tmp_path, 9, run_one=fake({"A_s512_b1": "error"}, []))
    assert len(rows) == 6
    assert not complete


def test_time_limit(tmp_path):
    calls = []
    _, complete = rs.run_sweep(SWEEP, tmp_path, 0, run_one=fake({}, calls))
    assert calls == []
    assert not complete


def test_uncommitted_code_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(SWEEP))
    monkeypatch.setattr(rs, "run_sweep", lambda *a: ([], True))
    for dirty, code in ((True, 1), (None, 1), (False, 0)):
        monkeypatch.setattr(rs, "git_state", lambda: {"git_dirty": dirty})
        assert rs.main([str(path), "--out", str(tmp_path)]) == code


def test_run_list_with_repeats(tmp_path):
    sweep = yaml.safe_load((ROOT / "configs" / "m3_parity.yaml").read_text())
    points = rs.expand(sweep)
    assert len(points) == len({p["name"] for p in points}) == 18
    assert [p["name"] for p in points[:7]] == ["baseline_r1", "T1_r1", "T2_r1", "T1T2_r1", "TF32_r1", "eager_r1", "baseline_r2"]
    cmd = rs.command(sweep, points[3], tmp_path)
    for part in ("max_steps=40", "measure_from=10", 'precision="bf16-autocast"', "grad_ckpt=true", "run_name=T1T2_r1"):
        assert part in cmd
    from membudget.train import load_config

    cfg = load_config(ROOT / sweep["base"], [c for c in cmd[cmd.index("--config") + 2:]])
    assert (cfg["precision"], cfg["grad_ckpt"], cfg["max_steps"]) == ("bf16-autocast", True, 40)


def test_oom_in_a_run_list_does_not_skip_other_runs(tmp_path):
    sweep = {"name": "t", "base": "b.yaml", "repeats": 2, "runs": [{"name": "a"}, {"name": "b"}]}
    rows, _ = rs.run_sweep(sweep, tmp_path, 9, run_one=fake({"a_r1": "oom"}, []))
    assert [r["status"] for r in rows] == ["oom", "ok", "ok", "ok"]


def test_oom_of_one_technique_does_not_skip_another_with_the_same_model(tmp_path):
    same = {"model_name": "q/A", "seq_len": 8, "micro_batch": 4}
    sweep = {"name": "t", "base": "b.yaml", "runs": [{"name": "T1", **same}, {"name": "T2", **same, "grad_ckpt": True}]}
    rows, _ = rs.run_sweep(sweep, tmp_path, 9, run_one=fake({"T1_r1": "oom"}, []))
    assert [r["status"] for r in rows] == ["oom", "ok"]
    assert not any(part.startswith("line=") for part in rs.command(sweep, rs.expand(sweep)[0], tmp_path))


def test_memory_run_list():
    sweep = yaml.safe_load((ROOT / "configs" / "m3_memory.yaml").read_text())
    points = rs.expand(sweep)
    assert len(points) == len({p["name"] for p in points}) == 18
    for p in points:
        model, seq, batch, technique, _ = p["name"].split("_")
        assert p["model_name"].endswith(model)
        assert (f"s{p['seq_len']}", f"b{p['micro_batch']}") == (seq, batch)
        assert (p.get("precision") == "bf16-autocast") == ("T1" in technique)
        assert bool(p.get("grad_ckpt")) == ("T2" in technique)


def test_line_of_a_run_shows_peak_prediction_and_speed():
    ok = {"status": "ok", "prediction_error": -0.0012, "measured": {
        "peak_allocated_bytes": 3 * 2**30, "step_time_median_s": 0.1234, "tokens_per_s_median": 8157.4}}
    line = rs.describe("T1_r1", ok)
    for part in ("T1_r1", "ok", "3.00 GiB", "-0.12%", "123.4 ms", "8157 tokens/s"):
        assert part in line
    assert "oom backward" in rs.describe("x", {"status": "oom", "phase": "backward", "error": "e", "measured": {}})
    assert rs.describe("x", {"status": "skipped_after_oom"}).endswith("skipped_after_oom")
    assert "crash" in rs.describe("x", {"status": "crash", "error": "exit code 9"})


@pytest.mark.parametrize("name, count", [("m4_parity", 15), ("m4_memory", 19)])
def test_m4_lists_are_valid_configs(tmp_path, name, count):
    from membudget.train import check_implemented, load_config

    sweep = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    points = rs.expand(sweep)
    assert len(points) == len({p["name"] for p in points}) == count
    for point in points:
        cmd = rs.command(sweep, point, tmp_path)
        cfg = load_config(ROOT / sweep["base"], cmd[cmd.index("--config") + 2:])
        check_implemented(cfg)
        technique = point["name"].split("_")[0 if name == "m4_parity" else 3]
        assert ("T1" in technique) == (cfg["precision"] == "bf16-autocast")
        assert ("T2" in technique) == cfg["grad_ckpt"]
        assert ("T3" in technique) == (cfg["grad_accum"] > 1)
        assert ("T4" in technique) == (cfg["optimizer"] == "adamw8bit")


def test_lora_list(tmp_path):
    from membudget.train import check_implemented, load_config

    sweep = yaml.safe_load((ROOT / "configs" / "m4_lora.yaml").read_text())
    points = rs.expand(sweep)
    assert len(points) == len({p["name"] for p in points}) == 8
    for point in points:
        cmd = rs.command(sweep, point, tmp_path)
        cfg = load_config(ROOT / sweep["base"], cmd[cmd.index("--config") + 2:])
        check_implemented(cfg)
        assert (cfg["lora_rank"], cfg["lora_alpha"]) == (16, 32.0)
        assert cfg["max_steps"] == (40 if point["name"].startswith("LoRA_") else 20)


def test_m5_boundary_list(tmp_path):
    import csv

    from membudget.train import check_implemented, load_config

    sweep = yaml.safe_load((ROOT / "configs" / "m5_boundary.yaml").read_text())
    points = rs.expand(sweep)
    predicted = {r["name"]: r["prediction"] for r in csv.DictReader((ROOT / "results/predictions/2026-12-02_m5.csv").open())}
    assert len(points) == len(predicted) == 16
    for point in points:
        cmd = rs.command(sweep, point, tmp_path)
        cfg = load_config(ROOT / sweep["base"], cmd[cmd.index("--config") + 2:])
        check_implemented(cfg)
        assert cfg["model_name"] == "Qwen/Qwen3-4B" and cfg["max_steps"] == 10
        assert point["name"][:-3] in predicted
    assert sorted(predicted.values()) == ["fits"] * 8 + ["oom"] * 8


def test_two_process_points_start_torchrun(tmp_path):
    sweep = {"name": "t", "base": "b.yaml", "runs": [{"name": "z", "nproc": 2, "parallel": "zero3"}, {"name": "one"}]}
    points = rs.expand(sweep)
    two, one = rs.command(sweep, points[0], tmp_path), rs.command(sweep, points[1], tmp_path)
    assert two[1:6] == ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "-m"]
    assert "membudget.train" in two and not any(c.startswith("nproc=") for c in two)
    assert one[1:3] == ["-m", "membudget.train"]


def test_t5_list(tmp_path):
    import csv

    from membudget.train import check_implemented, load_config

    sweep = yaml.safe_load((ROOT / "configs" / "m6_t5.yaml").read_text())
    points = rs.expand(sweep)
    predicted = {r["name"] for r in csv.DictReader((ROOT / "results/predictions/2026-12-02_t5.csv").open())}
    assert len(points) == len(predicted) == 28
    for point in points:
        cmd = rs.command(sweep, point, tmp_path)
        cfg = load_config(ROOT / sweep["base"], cmd[cmd.index("--config") + 2:])
        check_implemented(cfg)
        assert point["name"][:-3] in predicted
        assert (point["nproc"] == 2) == (cfg["parallel"] != "none")
        assert point["nproc"] * cfg["micro_batch"] * cfg["grad_accum"] in (1, 2, 4)
