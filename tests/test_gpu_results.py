import json
from pathlib import Path

import pytest

from membudget import memory_model as mm

ROOT = Path(__file__).resolve().parents[1] / "results" / "2026-12-01_baseline_oom"
RUNS = sorted(p.parent for p in ROOT.glob("Qwen3-*/summary.json"))


def load(run):
    s = json.loads((run / "summary.json").read_text())
    tokens = int(run.name.split("_s")[1].split("_")[0]) * int(run.name.split("_b")[1])
    return s, mm.predict(mm.ModelShape(**s["shape"]), tokens=tokens, cuda=True)


def test_all_runs_are_present():
    assert len(RUNS) == 40


@pytest.mark.parametrize("run", RUNS, ids=lambda r: r.name)
def test_prediction_against_gpu(run):
    s, p = load(run)
    assert s["mem_after_load"]["allocated"] == pytest.approx(p.after_load, rel=0.001)
    if s["status"] == "ok":
        assert s["measured"]["peak_allocated_bytes"] == pytest.approx(p.peak, rel=0.0005)
        assert s["mem_after_first_step"]["allocated"] == pytest.approx(p.between_steps, rel=0.001)


M3 = ROOT.parent / "2026-12-02_m3"
M3_RUNS = sorted(p.parent for p in [*M3.glob("m3_memory/*/summary.json"), *M3.glob("m3_parity/*_r1/summary.json")])


@pytest.mark.parametrize("run", [r for r in M3_RUNS if "eager" not in r.name], ids=lambda r: r.name)
def test_t1_t2_prediction_against_gpu(run):
    import yaml

    s, cfg = json.loads((run / "summary.json").read_text()), yaml.safe_load((run / "config.yaml").read_text())
    p = mm.predict(mm.ModelShape(**s["shape"]), cfg["precision"], tokens=cfg["micro_batch"] * cfg["seq_len"], cuda=True,
                   grad_ckpt=cfg["grad_ckpt"])
    assert s["measured"]["peak_allocated_bytes"] == pytest.approx(p.peak, rel=0.003)


M4 = ROOT.parent / "2026-12-02_m4"
M4_RUNS = sorted(p.parent for p in M4.glob("m4_*/*/summary.json"))


def test_all_m4_runs_are_present():
    assert len(M4_RUNS) == 15 + 19 + 8


@pytest.mark.parametrize("run", M4_RUNS, ids=lambda r: r.name)
def test_m4_prediction_against_gpu(run):
    import yaml

    s, cfg = json.loads((run / "summary.json").read_text()), yaml.safe_load((run / "config.yaml").read_text())
    p = mm.predict(mm.ModelShape(**s["shape"]), cfg["precision"], cfg["optimizer"], cfg["micro_batch"] * cfg["seq_len"],
                   cuda=True, grad_ckpt=cfg["grad_ckpt"], grad_accum=cfg["grad_accum"], lora_rank=cfg["lora_rank"])
    if s["status"] == "oom":
        assert not mm.fits(p, 94.97 * 2**30, 0.67 * 2**30)
        return
    assert s["measured"]["peak_allocated_bytes"] == pytest.approx(p.peak, rel=0.005)
