import json
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

from membudget import memory_model as mm, parallel, train
from test_memory_model import N_06, shape_06


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, cfg, port, world):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), LOCAL_RANK=str(rank),
                      WORLD_SIZE=str(world))
    code, _ = train.run(cfg)
    if code != train.EXIT_OK:
        raise SystemExit(code)


def run_two(cfg):
    mp.spawn(worker, args=(cfg, free_port(), 2), nprocs=2)
    run_dir = Path(cfg["out_dir"]) / cfg["run_name"]
    summary = json.loads((run_dir / "summary.json").read_text())
    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    return summary, records


def records(s):
    return [json.loads(line) for line in (Path(s["run_dir"]) / "metrics.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("mode", ["ddp", "zero1", "zero2", "zero3"])
def test_two_processes_equal_one_process_with_accumulation(tiny_cfg, mode):
    base = {**tiny_cfg, "max_steps": 8, "measure_from": 2}
    _, one = train.run({**base, "run_name": "one", "micro_batch": 1, "grad_accum": 2})
    summary, two = run_two({**base, "run_name": mode, "micro_batch": 1, "parallel": mode})
    assert summary["status"] == "ok" and summary["world_size"] == 2
    for a, b in zip(records(one), two):
        assert a["tokens"] == b["tokens"] == 2 * 64
        assert b["loss"] == pytest.approx(a["loss"], rel=1e-5)
        assert b["grad_norm"] == pytest.approx(a["grad_norm"], rel=1e-4)


def test_t3_on_top_of_ddp(tiny_cfg):
    base = {**tiny_cfg, "max_steps": 5, "measure_from": 2}
    _, one = train.run({**base, "run_name": "one", "micro_batch": 1, "grad_accum": 4})
    _, two = run_two({**base, "run_name": "two", "micro_batch": 1, "grad_accum": 2, "parallel": "ddp"})
    for a, b in zip(records(one), two):
        assert b["loss"] == pytest.approx(a["loss"], rel=1e-5)


def test_only_rank_0_writes_and_each_rank_has_a_peak(tiny_cfg):
    summary, two = run_two({**tiny_cfg, "run_name": "w", "max_steps": 3, "measure_from": 1, "parallel": "zero3"})
    files = {p.name for p in (Path(tiny_cfg["out_dir"]) / "w").iterdir()}
    assert files == {"config.yaml", "env.json", "metrics.jsonl", "summary.json"}
    assert len(summary["mem_after_load_by_rank"]) == 2
    assert all("peak_allocated_by_rank" in r for r in two)


def test_each_rank_gets_its_own_rows():
    batch = torch.arange(12).reshape(6, 2)
    parts = [parallel.my_rows(batch, r, 3) for r in range(3)]
    assert torch.equal(torch.cat(parts), batch)
    assert [p.shape[0] for p in parts] == [2, 2, 2]


@pytest.mark.parametrize("mode, weights, grads, state", [
    ("ddp", 4, 4, 8), ("zero1", 4, 4, 4), ("zero2", 2, 2, 4), ("zero3", 2, 2, 4)])
def test_static_bytes_per_parameter(mode, weights, grads, state):
    p = parallel.predict(shape_06(), {"parallel": mode, "precision": "fp32", "grad_ckpt": False, "grad_accum": 1}, 2, 0, False)
    assert p.grads == grads * N_06
    assert p.optimizer == state * N_06
    extra = {"zero2": 4 * N_06, "zero3": 4 * (shape_06().embed_params + shape_06().layer_matrix_params)}.get(mode, 0)
    assert p.weights == weights * N_06 + extra
    assert p.accumulated == (4 * N_06 if mode in ("ddp", "zero1") else 0)


@pytest.mark.parametrize("accum", [1, 2])
def test_ddp_buckets_are_counted_once(accum):
    cfg = {"parallel": "ddp", "precision": "fp32", "grad_ckpt": False, "grad_accum": accum}
    p = parallel.predict(shape_06(), cfg, 2, 2048, True)
    one = mm.predict(shape_06(), "fp32", "adamw", 2048, True, False, accum)
    assert p.accumulated == max(one.accumulated, 4 * N_06)
    assert p.phase_a == one.phase_a + p.accumulated - one.accumulated


T5_MEASURED = {  # peak_allocated_bytes of the 2x L4 runs, 2 Dec 2026
    ("ddp", 1): 14966192128, ("zero1", 1): 12583252480, ("zero2", 1): 11388533760,
    ("zero3", 1): 9690116096, ("ddp", 2): 20373980160, ("zero3", 2): 15098781696,
}


@pytest.mark.parametrize("mode, rows", T5_MEASURED)
def test_corrected_rules_agree_with_the_l4_runs(mode, rows):
    cfg = {"parallel": mode, "precision": "fp32", "grad_ckpt": False, "grad_accum": 1}
    p = parallel.predict(shape_06(), cfg, 2, rows * 1024, True)  # seq_len 1024
    assert abs(p.peak / T5_MEASURED[(mode, rows)] - 1) < 0.005


def bench_worker(rank, port, out):
    import importlib.util

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    spec = importlib.util.spec_from_file_location("bench", Path(__file__).parents[1] / "scripts" / "bench_collectives.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    bench.main(["--out", str(out), "--ops", "all_reduce,all_gather", "--repeats", "2"])


def test_collective_benchmark_on_two_processes(tmp_path):
    import csv

    mp.spawn(bench_worker, args=(free_port(), tmp_path / "c.csv"), nprocs=2)
    rows = list(csv.DictReader((tmp_path / "c.csv").open()))
    assert [r["op"] for r in rows] == ["all_reduce"] * 5 + ["all_gather"] * 5
    assert all(float(r["seconds"]) > 0 and float(r["bus_gb_per_s"]) > 0 for r in rows)


def test_alpha_beta_fit_by_hand():
    import importlib.util

    spec = importlib.util.spec_from_file_location("bench", Path(__file__).parents[1] / "scripts" / "bench_collectives.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    rows = [{"bytes": b, "seconds": 1e-4 + b / 20e9} for b in (2**20, 2**24, 2**28)]
    alpha, beta = bench.fit(rows)
    assert alpha == pytest.approx(1e-4) and 1 / beta == pytest.approx(20e9)
