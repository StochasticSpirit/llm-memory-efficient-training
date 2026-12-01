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
