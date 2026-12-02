import copy
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_parity", ROOT / "scripts" / "check_parity.py")
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)
RULES = yaml.safe_load((ROOT / "configs" / "parity.yaml").read_text())


def make(**config):
    base = {"precision": "fp32", "grad_ckpt": False, "grad_accum": 1, "micro_batch": 1, "optimizer": "adamw", "lr": 1e-5,
            "allow_tf32": False, "max_steps": 40, "measure_from": 10, "seed": 0, "run_name": "x", "out_dir": "runs"}
    return {
        "config": {**base, **config},
        "summary": {"status": "ok", "git_commit": "c", "git_dirty": False, "device": "g", "n_params_loaded": 5,
                    "data_meta": {"sha256": "s"}, "instrumented": False},
        "records": [{"loss": 2.0, "grad_norm": 10.0} for _ in range(40)],
    }


def test_limits_are_the_decision_d3():
    assert RULES["limits_percent"] == {
        "same_math": {"step0_loss": 0.01, "step0_grad_norm": 0.1, "per_step_loss": 0.1},
        "optimizer": {"step0_loss": 0.01, "step0_grad_norm": 0.1, "per_step_loss": 2.0},
        "precision": {"step0_loss": 1.0, "step0_grad_norm": 5.0, "per_step_loss": 2.0}}


@pytest.mark.parametrize("techniques, group", [(["T1"], "precision"), (["T2"], "same_math"), (["T3"], "same_math"),
                                               (["T4"], "optimizer"), (["TF32"], "precision"), (["T1", "T2"], "precision")])
def test_group(techniques, group):
    assert cp.group_of(techniques, RULES) == group


def test_equal_runs_pass():
    assert cp.compare(make(), make(grad_ckpt=True), ["T2"], RULES)["result"] == "pass"


@pytest.mark.parametrize("check, step, key, factor", [("step0_loss", 0, "loss", 1.0002), ("step0_grad_norm", 0, "grad_norm", 1.002)])
@pytest.mark.parametrize("sign", [1, -1])
def test_step_0_outside_the_limit_fails(check, step, key, factor, sign):
    run = make(grad_ckpt=True)
    run["records"][step][key] *= 1 + sign * (factor - 1)
    result = cp.compare(make(), run, ["T2"], RULES)
    assert (result["result"], result["failed"]) == ("fail", [check])


def test_opposite_errors_do_not_cancel():
    run = make(grad_ckpt=True)
    for i in range(10, 40):
        run["records"][i]["loss"] *= 1.01 if i % 2 else 0.99
    result = cp.compare(make(), run, ["T2"], RULES)
    assert result["failed"] == ["per_step_loss"]
    assert result["percent"]["per_step_loss"] == pytest.approx(1.0)


def test_warmup_steps_are_not_in_the_mean():
    run = make(grad_ckpt=True)
    for i in range(1, 10):
        run["records"][i]["loss"] *= 2
    assert cp.compare(make(), run, ["T2"], RULES)["result"] == "pass"


def test_nan_fails():
    run = make(precision="bf16-autocast")
    run["records"][20]["loss"] = float("nan")
    assert cp.compare(make(), run, ["T1"], RULES)["result"] == "fail"


@pytest.mark.parametrize("change", [{"lr": 1e-4}, {"precision": "bf16-autocast"}, {"grad_ckpt": False}, {"max_steps": 20},
                                    {"measure_from": 5}, {"seed": 1}, {"micro_batch": 2}])
def test_wrong_config_is_invalid(change):
    assert cp.compare(make(), make(**{"grad_ckpt": True, **change}), ["T2"], RULES)["result"] == "invalid"


@pytest.mark.parametrize("key, value", [("status", "oom"), ("git_commit", "d"), ("git_dirty", True), ("device", "L4"),
                                        ("n_params_loaded", 6), ("data_meta", {"sha256": "t"}), ("instrumented", True)])
def test_wrong_run_is_invalid(key, value):
    run = make(grad_ckpt=True)
    run["summary"][key] = value
    assert cp.compare(make(), run, ["T2"], RULES)["result"] == "invalid"


def test_missing_steps_are_invalid():
    run = make(grad_ckpt=True)
    run["records"].pop()
    assert cp.compare(make(), run, ["T2"], RULES)["result"] == "invalid"


def test_t3_needs_the_same_tokens_for_each_step():
    assert cp.compare(make(micro_batch=4), make(grad_accum=4), ["T3"], RULES)["result"] == "pass"
    assert cp.compare(make(micro_batch=4), make(grad_accum=2), ["T3"], RULES)["result"] == "invalid"


def test_noise_of_equal_runs():
    a, b = make(), copy.deepcopy(make())
    b["records"][5]["loss"] = 2.02
    assert cp.noise(a, b, RULES)["max_percent"] == pytest.approx(1.0)
    assert cp.noise(a, make(precision="bf16-autocast"), RULES)["result"] == "invalid"
    assert cp.noise(a, make(lr=1), RULES)["result"] == "invalid"


def test_program(tmp_path, capsys):
    for name, run in (("a", make()), ("b", make(grad_ckpt=True)), ("c", make(grad_ckpt=True, lr=1))):
        d = tmp_path / name
        d.mkdir()
        (d / "config.yaml").write_text(yaml.safe_dump(run["config"]))
        (d / "summary.json").write_text(json.dumps(run["summary"]))
        (d / "metrics.jsonl").write_text("".join(json.dumps(r) + chr(10) for r in run["records"]))
    assert cp.main([str(tmp_path / "a"), str(tmp_path / "b"), "T2"]) == 0
    assert cp.main([str(tmp_path / "a"), str(tmp_path / "c"), "T2"]) == 1
    assert cp.main([str(tmp_path / "a"), str(tmp_path / "a"), "NOISE"]) == 0


def two_gpus(**config):
    run = make(parallel="ddp", **config)
    run["summary"]["world_size"] = 2
    return run


def test_two_gpus_equal_one_gpu_with_accumulation_2():
    ref = make(parallel="none", grad_accum=2)
    assert cp.group_of(["T5"], RULES) == "same_math"
    assert cp.compare(ref, two_gpus(), ["T5"], RULES)["result"] == "pass"


def test_two_gpus_against_one_gpu_without_accumulation_is_invalid():
    result = cp.compare(make(parallel="none"), two_gpus(), ["T5"], RULES)
    assert "the tokens of a step differ" in result["reasons"]
