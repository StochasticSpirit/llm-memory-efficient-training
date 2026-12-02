import importlib.util
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from membudget import profiling, train

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("env_check", ROOT / "scripts" / "env_check.py")
ec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ec)


def frame(filename, line=1, name="f"):
    return {"filename": filename, "line": line, "name": name}


def alloc(addr, size, filename="x/transformers/qwen3.py", line=1):
    return {"action": "alloc", "addr": addr, "size": size, "frames": [frame("x/torch/nn.py"), frame(filename, line)]}


def free(addr):
    return {"action": "free_completed", "addr": addr, "size": 0}


def test_profile_run_writes_trace_tables_and_phase_times(tiny_cfg):
    code, s = train.run({**tiny_cfg, "profile": True})
    assert code == train.EXIT_OK, s.get("traceback")
    out = Path(s["run_dir"]) / "profile"
    assert {p.name for p in out.iterdir()} == {profiling.TRACE, "op_table.txt", "kernels.json"}
    events = json.loads((out / profiling.TRACE).read_text())["traceEvents"]
    for phase in train.PHASES:
        assert sum(e.get("name") == f"phase_{phase}" for e in events) == profiling.ACTIVE
    records = [json.loads(line) for line in (Path(s["run_dir"]) / "metrics.jsonl").read_text().splitlines()]
    for r in records:
        assert set(r["phase_time_s"]) == set(train.PHASES)
        assert sum(r["phase_time_s"].values()) <= r["step_time_s"]
    assert s["instrumented"] is True


def test_normal_run_is_not_instrumented(tiny_cfg):
    _, s = train.run(tiny_cfg)
    assert s["instrumented"] is False
    assert "phase_time_s" not in (Path(s["run_dir"]) / "metrics.jsonl").read_text()
    assert not (Path(s["run_dir"]) / "profile").exists()


def test_profile_does_not_change_the_training(tiny_cfg):
    runs = [train.run({**tiny_cfg, "run_name": n, "profile": p})[1] for n, p in (("a", False), ("b", True))]
    assert runs[0]["measured"]["final_loss"] == runs[1]["measured"]["final_loss"]


def test_too_few_steps_for_the_profile_are_refused(tiny_cfg):
    with pytest.raises(ValueError):
        train.run({**tiny_cfg, "profile": True, "max_steps": profiling.MIN_STEPS - 1})


def test_kernel_table_counts_only_kernels(tmp_path):
    events = [{"cat": "kernel", "name": "gemm", "dur": 5.0}, {"cat": "kernel", "name": "gemm", "dur": 7.0},
              {"cat": "kernel", "name": "norm", "dur": 20.0}, {"cat": "cpu_op", "name": "gemm", "dur": 99.0}, {"ph": "M"}]
    (tmp_path / "t.json").write_text(json.dumps({"traceEvents": events}))
    assert profiling.kernel_table(tmp_path / "t.json") == [
        {"name": "norm", "count": 1, "total_us": 20.0}, {"name": "gemm", "count": 2, "total_us": 12.0}]


def test_blocks_at_peak_in_the_middle():
    events = [alloc(1, 10), alloc(2, 30), free(2), alloc(3, 50), alloc(4, 5), free(3), alloc(5, 20)]
    peak, blocks = profiling.blocks_at_peak(events)
    assert peak == 65
    assert sorted(b["size"] for b in blocks) == [5, 10, 50]


def test_blocks_at_peak_at_the_end_and_address_reuse():
    peak, blocks = profiling.blocks_at_peak([alloc(1, 10), free(1), alloc(1, 40), alloc(2, 1)])
    assert peak == 41
    assert sorted(b["size"] for b in blocks) == [1, 40]


def test_blocks_at_peak_ignores_other_events():
    events = [{"action": "segment_alloc", "addr": 1, "size": 999}, free(7), alloc(1, 10),
              {"action": "free_requested", "addr": 1, "size": 10}, alloc(2, 10)]
    assert profiling.blocks_at_peak(events)[0] == 20
    assert profiling.blocks_at_peak([]) == (0, [])


def test_peak_report_groups_by_site():
    report = profiling.peak_report([alloc(1, 10, line=7), alloc(2, 10, line=7), alloc(3, 15, "y/membudget/train.py", 9),
                                    alloc(4, 1, "z/other.py")])
    assert report["peak_bytes"] == 36
    assert report["by_site"][0] == {"site": "qwen3.py:7 f", "bytes": 20, "blocks": 2, "largest": 10}
    assert [r["site"] for r in report["by_site"]] == ["qwen3.py:7 f", "train.py:9 f", "unknown"]
    assert report["largest_blocks"][0] == {"bytes": 15, "site": "train.py:9 f"}


@pytest.mark.parametrize("fail", [False, True])
def test_snapshot_is_written_also_after_an_oom(tmp_path, monkeypatch, fail):
    calls = []
    snapshot = {"device_traces": [[alloc(1, 10)]]}
    fake = SimpleNamespace(
        _record_memory_history=lambda **k: calls.append(k),
        _dump_snapshot=lambda path: Path(path).write_bytes(pickle.dumps(snapshot)),
    )
    monkeypatch.setattr(profiling.torch, "cuda",
                        SimpleNamespace(current_device=lambda: 0, memory=fake))
    try:
        with profiling.memory_snapshot(True, tmp_path):
            if fail:
                raise torch.OutOfMemoryError("out of memory")
    except torch.OutOfMemoryError:
        assert fail
    assert json.loads((tmp_path / "memory_peak.json").read_text())["peak_bytes"] == 10
    assert calls == [{"stacks": "python"}, {"enabled": None}]


def test_report_error_does_not_hide_an_oom(tmp_path, monkeypatch):
    fake = SimpleNamespace(_record_memory_history=lambda **k: None, _dump_snapshot=lambda path: Path(path).write_bytes(b"x"))
    monkeypatch.setattr(profiling.torch, "cuda", SimpleNamespace(current_device=lambda: 0, memory=fake))
    with pytest.raises(torch.OutOfMemoryError):
        with profiling.memory_snapshot(True, tmp_path):
            raise torch.OutOfMemoryError("out of memory")
    assert "error" in json.loads((tmp_path / "memory_peak.json").read_text())


def test_snapshot_does_nothing_on_the_cpu(tiny_cfg, monkeypatch):
    monkeypatch.setattr(profiling.torch.cuda.memory, "_record_memory_history", lambda **k: 1 / 0)
    _, s = train.run({**tiny_cfg, "mem_snapshot": True})
    assert s["status"] == "ok"
    assert not list(Path(s["run_dir"]).glob("memory_*"))


def test_profile_error_is_recorded_as_a_run_error(tiny_cfg, monkeypatch):
    monkeypatch.setattr(profiling, "kernel_table", lambda path: 1 / 0)
    code, s = train.run({**tiny_cfg, "profile": True})
    assert (code, s["status"]) == (train.EXIT_ERROR, "error")


GOOD = {"cuda_available": True, "compute_capability": "12.0", "git_dirty": False,
        "device_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "packages": {"bitsandbytes": "0.50.2"}}


def test_env_check_passes_on_a_good_machine():
    assert ec.find_problems(GOOD, 50, "/usr/bin/nsys") == ([], [])


@pytest.mark.parametrize("change, free, word", [
    ({"cuda_available": False}, 50, "no CUDA"), ({"compute_capability": "7.5"}, 50, "bf16"),
    ({"device_name": "NVIDIA X"}, 50, "PEAK_TFLOPS"), ({"packages": {"bitsandbytes": None}}, 50, "bitsandbytes"),
    ({"git_dirty": True}, 50, "uncommitted"), ({"git_dirty": None}, 50, "uncommitted"), ({}, 5, "disk")])
def test_env_check_finds_each_problem(change, free, word):
    problems, _ = ec.find_problems({**GOOD, **change}, free, "/usr/bin/nsys")
    assert len(problems) == 1
    assert word in problems[0]


def test_missing_nsys_is_only_a_note():
    problems, notes = ec.find_problems(GOOD, 50, None)
    assert problems == []
    assert "nsys" in notes[0]


def test_matmul_error_shows_the_precision():
    error = ec.matmul_error("cpu")
    assert error["torch.float32"] < 1e-5 < error["torch.bfloat16"] < 0.05


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the machine without a GPU")
def test_env_check_on_the_mac(capsys):
    assert ec.main() == 1
    assert "no CUDA device" in capsys.readouterr().out


@pytest.mark.parametrize("fail", [False, True])
def test_gpu_sampler_always_stops(tmp_path, monkeypatch, fail):
    log = []
    monkeypatch.setattr(profiling.subprocess, "Popen", lambda args, **k: (log.append(args[0]), SimpleNamespace(
        terminate=lambda: log.append("stop"), wait=lambda timeout: log.append("wait")))[1])
    try:
        with profiling.gpu_sampler(True, tmp_path):
            if fail:
                raise RuntimeError
    except RuntimeError:
        assert fail
    assert log == ["nvidia-smi", "stop", "wait"]
    with profiling.gpu_sampler(False, tmp_path):
        pass
    assert len(log) == 3
