import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from membudget import env, train


def losses(summary):
    lines = (Path(summary["run_dir"]) / "metrics.jsonl").read_text().splitlines()
    return [json.loads(line)["loss"] for line in lines]


def saved(summary):
    return json.loads((Path(summary["run_dir"]) / "summary.json").read_text())


def test_smoke_writes_four_files(tiny_cfg):
    code, s = train.run(tiny_cfg)
    assert code == train.EXIT_OK, s.get("traceback")
    assert {p.name for p in Path(s["run_dir"]).iterdir()} == {"config.yaml", "env.json", "metrics.jsonl", "summary.json"}
    assert (s["status"], s["phase"], s["step"]) == ("ok", "done", 5)
    assert s["measured"]["measured_steps"] == 4
    assert all(math.isfinite(x) for x in losses(s))


def test_loss_falls_on_repeated_data(tiny_cfg):
    tiny_cfg.update(max_steps=30, micro_batch=64, lr=3e-3)
    _, s = train.run(tiny_cfg)
    assert losses(s)[-1] < losses(s)[0] - 0.5


def test_same_seed_same_losses_other_seed_differs(tiny_cfg):
    out = [losses(train.run({**tiny_cfg, "run_name": n, "seed": seed})[1]) for n, seed in (("a", 0), ("b", 0), ("c", 1))]
    assert out[0] == out[1]
    assert out[0] != out[2]


def test_unknown_key_fails_in_file_and_in_override(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("micro_bach: 8\n")
    with pytest.raises(KeyError):
        train.load_config(bad)
    with pytest.raises(KeyError):
        train.load_config(None, ["micro_bach=8"])


def test_value_types():
    assert train.load_config(None, ["lr=1e-5"])["lr"] == 1e-5
    for bad in ("micro_batch=2.5", "micro_batch=true", "lr=fast", "grad_ckpt=1"):
        with pytest.raises(TypeError):
            train.load_config(None, [bad])
    with pytest.raises(ValueError):
        train.load_config(None, ["micro_batch"])


@pytest.mark.parametrize("change", [{"precision": "bf16-autocast"}, {"grad_ckpt": True}, {"grad_accum": 2},
                                    {"optimizer": "adamw8bit"}, {"lora_rank": 8}, {"parallel": "ddp"}])
def test_techniques_are_not_implemented_yet(tiny_cfg, change):
    with pytest.raises(NotImplementedError):
        train.run({**tiny_cfg, **change})


def test_same_run_name_keeps_first_result(tiny_cfg):
    _, s = train.run(tiny_cfg)
    first = losses(s)
    with pytest.raises(FileExistsError):
        train.run({**tiny_cfg, "seed": 1})
    assert losses(s) == first


def test_loss_not_finite_stops_the_run(tiny_cfg):
    code, s = train.run({**tiny_cfg, "lr": float("inf")})
    assert (code, saved(s)["status"]) == (train.EXIT_ERROR, "error")
    assert "FloatingPointError" in s["error"]
    assert s["step"] < 5


@pytest.mark.parametrize("phase", train.PHASES)
@pytest.mark.parametrize("error, status, exit_code", [
    (torch.OutOfMemoryError("CUDA out of memory"), "oom", 3),
    (RuntimeError("some defect"), "error", 1),
])
def test_failure_records_phase_and_step(tiny_cfg, monkeypatch, phase, error, status, exit_code):
    target = {
        "forward": (torch.nn.Module, "__call__"),
        "backward": (torch.Tensor, "backward"),
        "clip": (torch.nn.utils, "clip_grad_norm_"),
        "optimizer_step": (torch.optim.AdamW, "step"),
    }[phase]
    original, run = getattr(*target), train.Run(tiny_cfg)

    def fail_at_step_2(*args, **kwargs):
        if run.step == 2 and run.phase == phase:
            raise error
        return original(*args, **kwargs)

    monkeypatch.setattr(*target, fail_at_step_2)
    code, s = run.execute()
    assert code == exit_code
    assert [saved(s)[k] for k in ("status", "phase", "step")] == [status, phase, 2]
    assert len(losses(s)) == 2
    assert ("mem_at_oom" in s) == (status == "oom")


def checkpoint(tiny_cfg, path, lm_head):
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    config = train.build_model_config(tiny_cfg)
    config.dtype = torch.bfloat16
    AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).save_pretrained(path)
    file = path / "model.safetensors"
    tensors = load_file(file)
    embedding = tensors["model.embed_tokens.weight"]
    if lm_head != "absent":
        tensors["lm_head.weight"] = embedding.clone() if lm_head == "equal" else embedding + 1
    save_file(tensors, file, metadata={"format": "pt"})
    return {**tiny_cfg, "init_from_config": None, "model_name": str(path)}


@pytest.mark.parametrize("lm_head", ["absent", "equal"])
def test_pretrained_checkpoint_loads_tied_in_fp32_and_trains(tiny_cfg, tmp_path, lm_head):
    run = train.Run(checkpoint(tiny_cfg, tmp_path / "ckpt", lm_head))
    code, s = run.execute()
    assert code == train.EXIT_OK, s.get("traceback")
    assert run.model.lm_head.weight is run.model.model.embed_tokens.weight
    assert {p.dtype for p in run.model.parameters()} == {torch.float32}
    assert s["n_params_loaded"] == s["shape"]["n_params"]


def test_checkpoint_that_does_not_tie_is_refused(tiny_cfg, tmp_path):
    code, s = train.run(checkpoint(tiny_cfg, tmp_path / "ckpt", "different"))
    assert (code, s["status"], s["phase"]) == (train.EXIT_ERROR, "error", "load")
    assert "parameters" in s["error"]


@pytest.mark.parametrize("key", ["max_steps", "seq_len", "micro_batch"])
@pytest.mark.parametrize("value", [0, -4])
def test_sizes_below_one_are_refused(key, value):
    with pytest.raises(ValueError):
        train.load_config(None, [f"{key}={value}"])
    assert train.load_config(None, [f"{key}=1"])[key] == 1


def test_setup_error_still_writes_summary(tiny_cfg):
    code, s = train.run({**tiny_cfg, "init_from_config": None})
    assert (code, saved(s)["status"], saved(s)["phase"]) == (train.EXIT_ERROR, "error", "setup")


def test_token_outside_vocabulary_fails_before_load(tiny_cfg):
    np.save(tiny_cfg["data_path"], np.full(4096, 512, dtype=np.uint32))
    _, s = train.run(tiny_cfg)
    assert (s["status"], s["phase"]) == ("error", "data")
    assert "vocabulary" in s["error"]


def test_adamw_is_fused(tiny_cfg):
    run = train.Run(tiny_cfg)
    run.execute()
    assert run.opt.defaults["fused"] is True


def test_each_phase_has_its_own_peak(tiny_cfg, monkeypatch):
    run, peaks = train.Run(tiny_cfg), dict(zip(train.PHASES, (50, 90, 40, 70)))

    def fake_stats(device):
        peak = peaks.get(run.phase, 0)
        return {"allocated": 1, "peak_allocated": peak, "reserved": 2, "peak_reserved": peak + 5, "alloc_retries": 0}

    monkeypatch.setattr(train, "memory_stats", fake_stats)
    _, s = run.execute()
    assert run.records[0]["phase_peak_allocated"] == peaks
    assert s["measured"]["peak_allocated_bytes"] == 90
    assert s["measured"]["peak_reserved_bytes"] == 95


def test_peak_counter_is_reset_at_each_phase(tiny_cfg, monkeypatch):
    calls = []
    run = train.Run({**tiny_cfg, "max_steps": 1})
    monkeypatch.setattr(train, "reset_peak", lambda device: calls.append(run.phase))
    run.execute()
    assert calls == ["optimizer_init", *train.PHASES]


def test_exit_code_of_the_program(tiny_cfg, tmp_path):
    def call(*extra):
        return subprocess.run([sys.executable, "-m", "membudget.train", "--config", "configs/tiny_cpu.yaml",
                               f"data_path={tiny_cfg['data_path']}", f"out_dir={tmp_path}", *extra],
                              cwd=Path(__file__).parents[1], capture_output=True).returncode
    assert call("run_name=good") == 0
    assert call("run_name=bad", "data_path=missing.npy") == 1


def test_summary_has_the_prediction_for_its_tokens(tiny_cfg):
    _, s = train.run(tiny_cfg)
    assert s["prediction_has_activations"] is True
    assert s["prediction_bytes"]["logits"] == 3 * 2 * 64 * 512 * 4


def test_prediction_error_compares_with_the_measured_peak(tiny_cfg, monkeypatch):
    def fake(device):
        return {"allocated": 1, "peak_allocated": 1000, "reserved": 2, "peak_reserved": 2000, "alloc_retries": 0}

    monkeypatch.setattr(train, "memory_stats", fake)
    _, s = train.run(tiny_cfg)
    assert s["prediction_error"] == pytest.approx(s["prediction_bytes"]["peak"] / 1000 - 1)


def test_eager_attention_has_no_activation_prediction(tiny_cfg):
    _, s = train.run({**tiny_cfg, "attn_implementation": "eager"})
    assert s["status"] == "ok"
    assert s["prediction_has_activations"] is False
    assert "prediction_error" not in s


def test_model_revision(tmp_path, monkeypatch):
    commit = "c1899de289a04d12100db370d81485cdf75e47ca"
    path = str(tmp_path / "snapshots" / commit / "config.json")
    monkeypatch.setattr(env, "try_to_load_from_cache", lambda repo, file: path)
    assert env.model_revision("Qwen/Qwen3-0.6B") == commit
    monkeypatch.setattr(env, "try_to_load_from_cache", lambda repo, file: None)
    assert env.model_revision("Qwen/Qwen3-0.6B") is None
    assert env.model_revision(None) is None
    monkeypatch.undo()
    assert env.model_revision(str(tmp_path)) is None


def test_model_revision_with_the_real_cache_layout(tmp_path, monkeypatch):
    from huggingface_hub import try_to_load_from_cache

    commit = "c1899de289a04d12100db370d81485cdf75e47ca"
    repo = tmp_path / "models--Qwen--Qwen3-0.6B"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(commit)
    (repo / "snapshots" / commit).mkdir(parents=True)
    (repo / "snapshots" / commit / "config.json").write_text("{}")
    monkeypatch.setattr(env, "try_to_load_from_cache", lambda r, f: try_to_load_from_cache(r, f, cache_dir=tmp_path))
    assert env.model_revision("Qwen/Qwen3-0.6B") == commit


def test_env_record():
    info = env.collect()
    assert info["packages"]["torch"] == torch.__version__.split("+")[0]
    assert len(info["git_commit"]) == 40
    assert isinstance(info["git_dirty"], bool)


def test_git_state_outside_a_repo(tmp_path):
    assert env.git_state(tmp_path) == {"git_commit": None, "git_dirty": None}


def test_peak_tflops_lookup():
    assert env.lookup_peak_tflops("NVIDIA RTX PRO 6000 Blackwell Server Edition", "fp32") == 120.0
    assert env.lookup_peak_tflops("NVIDIA RTX PRO 6000 Blackwell Server Edition", "bf16") is None
    assert env.lookup_peak_tflops("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "fp32") is None
