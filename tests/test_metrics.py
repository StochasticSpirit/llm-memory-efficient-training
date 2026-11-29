import json
import time

import pytest

from membudget.metrics import (
    MEM_KEYS,
    JsonlLogger,
    Timer,
    flops_per_token,
    memory_stats,
    summarize,
)

STEP_TIMES = [2.10, 0.45, 0.40, 0.37, 0.38, 0.36, 0.37, 0.52, 0.37, 0.39]


def record(step, step_time_s, peak=None, retries=0):
    mem = {k: None for k in MEM_KEYS}
    if peak is not None:
        mem = {
            "allocated": peak // 2,
            "peak_allocated": peak,
            "reserved": peak,
            "peak_reserved": peak + 100,
            "alloc_retries": retries,
        }
    return {
        "step": step,
        "loss": 10.0 - step,
        "step_time_s": step_time_s,
        "tokens_per_s": 1024 / step_time_s,
        "mem": mem,
    }


def test_summarize_hand_example():
    out = summarize([record(i, t) for i, t in enumerate(STEP_TIMES)], measure_from=3)
    assert out["steps"] == 10
    assert out["measured_steps"] == 7
    assert out["step_time_median_s"] == pytest.approx(0.37)
    assert out["step_time_iqr_s"] == pytest.approx(0.015)
    assert out["step_time_p95_s"] == pytest.approx(0.481)
    assert out["tokens_per_s_median"] == pytest.approx(1024 / 0.37)
    assert out["final_loss"] == 1.0


def test_summarize_peak_includes_warmup():
    records = [record(0, 2.0, peak=900, retries=0)]
    records += [record(i, 0.4, peak=500, retries=2) for i in range(1, 6)]
    out = summarize(records, measure_from=3)
    assert out["peak_allocated_bytes"] == 900
    assert out["peak_reserved_bytes"] == 1000
    assert out["alloc_retries"] == 2


def test_summarize_cpu_has_no_memory_keys():
    out = summarize([record(i, 0.4) for i in range(5)], measure_from=1)
    assert "peak_allocated_bytes" not in out
    assert out["measured_steps"] == 4


def test_summarize_no_measured_steps():
    out = summarize([record(i, 0.4, peak=500) for i in range(3)], measure_from=5)
    assert out["measured_steps"] == 0
    assert "step_time_median_s" not in out
    assert out["peak_allocated_bytes"] == 500


def test_summarize_empty():
    assert summarize([], measure_from=0) == {}


def test_flops_per_token_toy():
    # 6 * 10 + 12 * 1 * 1 * 2 * 3 = 60 + 72
    assert flops_per_token(10, n_layers=1, n_heads=1, head_dim=2, seq_len=3) == 132


def test_flops_per_token_qwen3_0_6b():
    shape = dict(n_layers=28, n_heads=16, head_dim=128)
    assert flops_per_token(596_049_920, seq_len=1024, **shape) == 4_280_942_592
    assert flops_per_token(596_049_920, seq_len=2048, **shape) == 4_985_585_664


def test_timer_cpu():
    with Timer("cpu") as t:
        time.sleep(0.05)
    assert 0.05 <= t.seconds < 0.5


def test_memory_stats_cpu():
    assert memory_stats("cpu") == {k: None for k in MEM_KEYS}


def test_jsonl_logger_roundtrip(tmp_path):
    path = tmp_path / "run" / "metrics.jsonl"
    rows = [record(0, 0.5), record(1, 0.4)]
    with JsonlLogger(path) as log:
        for r in rows:
            log.log(r)
    lines = path.read_text().splitlines()
    assert [json.loads(line) for line in lines] == rows


def test_jsonl_logger_closes_on_error(tmp_path):
    path = tmp_path / "metrics.jsonl"
    with pytest.raises(RuntimeError):
        with JsonlLogger(path) as log:
            log.log({"step": 0})
            raise RuntimeError("crash in step 1")
    assert log.f.closed
    assert path.read_text() == '{"step": 0}\n'
