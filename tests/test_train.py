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


def test_parallel_needs_torchrun(tiny_cfg, monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with pytest.raises(RuntimeError):
        train.run({**tiny_cfg, "parallel": "ddp"})


@pytest.mark.parametrize("change", [{"profile": True}, {"mem_snapshot": True}, {"lora_rank": 4}, {"optimizer": "adamw8bit"}])
def test_combinations_with_parallel_are_refused(tiny_cfg, change):
    with pytest.raises(NotImplementedError):
        train.run({**tiny_cfg, "parallel": "zero3", **change})


def test_unknown_parallel_mode_is_refused():
    with pytest.raises(ValueError):
        train.load_config(None, ["parallel=zero4"])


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


@pytest.mark.parametrize("key", ["max_steps", "seq_len", "micro_batch", "grad_accum"])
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
    assert env.lookup_peak_tflops("NVIDIA RTX PRO 6000 Blackwell Server Edition", "bf16") == 480.0
    assert env.lookup_peak_tflops("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "fp32") is None
    assert env.lookup_peak_tflops("NVIDIA L4", "fp32") == 30.3
    assert env.lookup_peak_tflops("NVIDIA L4", "bf16") == 121.0
    assert env.lookup_peak_tflops("NVIDIA L40S", "fp32") is None
    assert env.lookup_peak_tflops("RTX PRO 6000 Blackwell Server Edition", "fp32") is None


def test_the_derived_peak_is_labelled(tiny_cfg, monkeypatch):
    assert [env.peak_source(p) for p in (120.0, 480.0, None)] == ["datasheet", "derived", None]
    peaks = {"fp32": 120.0, "bf16": 480.0}
    monkeypatch.setattr(env, "lookup_peak_tflops", lambda name, mode: peaks[mode])
    for name, precision, source in (("a", "fp32", "datasheet"), ("b", "bf16-autocast", "derived")):
        _, s = train.run({**tiny_cfg, "run_name": name, "precision": precision})
        assert s["peak_tflops_source"] == source


def saved_dtypes(run, x):
    seen = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (seen.append((t.dtype, tuple(t.shape))), t)[1], lambda t: t):
        with run.autocast():
            run.model(input_ids=x, labels=x, use_cache=False)
    return seen


def started(cfg):
    run = train.Run(cfg)
    run.setup()
    return run, torch.randint(0, 512, (2, 64))


def test_t1_matmuls_run_in_bf16_and_weights_stay_fp32(tiny_cfg):
    run, x = started({**tiny_cfg, "precision": "bf16-autocast"})
    matrix = (64, 192)
    assert (torch.bfloat16, matrix) in saved_dtypes(run, x) or (torch.bfloat16, matrix[::-1]) in saved_dtypes(run, x)
    loss, *_ = run.train_step([x])
    assert {p.dtype for p in run.model.parameters()} == {torch.float32}
    assert {v.dtype for s in run.opt.state.values() for k, v in s.items() if k != "step"} == {torch.float32}


def test_baseline_saves_no_bf16_tensor(tiny_cfg):
    run, x = started(tiny_cfg)
    assert torch.bfloat16 not in {d for d, _ in saved_dtypes(run, x)}


def test_t1_gradients_are_fp32_and_close_to_the_baseline(tiny_cfg):
    grads = []
    for name, precision in (("a", "fp32"), ("b", "bf16-autocast")):
        run, x = started({**tiny_cfg, "run_name": name, "precision": precision})
        torch.manual_seed(1)
        x = torch.randint(0, 512, (2, 64))
        with run.autocast():
            loss = run.model(input_ids=x, labels=x, use_cache=False).loss
        loss.backward()
        grads.append(torch.cat([p.grad.flatten() for p in run.model.parameters()]))
    assert grads[1].dtype == torch.float32
    assert 0 < (grads[0] - grads[1]).norm() / grads[0].norm() < 0.1


def test_t2_gives_the_same_losses_and_gradient_norms(tiny_cfg):
    out = []
    for name, ckpt in (("a", False), ("b", True)):
        _, s = train.run({**tiny_cfg, "run_name": name, "grad_ckpt": ckpt, "max_steps": 20})
        lines = (Path(s["run_dir"]) / "metrics.jsonl").read_text().splitlines()
        out.append([(json.loads(line)["loss"], json.loads(line)["grad_norm"]) for line in lines])
    assert np.allclose(out[0], out[1], rtol=1e-5, atol=0)


@pytest.mark.parametrize("ckpt, calls", [(False, 1), (True, 2)])
def test_t2_runs_each_layer_two_times(tiny_cfg, monkeypatch, ckpt, calls):
    run, x = started({**tiny_cfg, "grad_ckpt": ckpt})
    mlp, count = run.model.model.layers[0].mlp, []
    original = mlp.forward
    mlp.forward = lambda h: (count.append(1), original(h))[1]
    run.train_step([x])
    assert len(count) == calls


def test_t2_saves_less_memory_than_the_baseline(tiny_cfg):
    size = {}
    for ckpt in (False, True):
        run, x = started({**tiny_cfg, "run_name": str(ckpt), "grad_ckpt": ckpt})
        size[ckpt] = len(saved_dtypes(run, x))
    assert size[True] < size[False] / 2


def test_t1_and_t2_together_run(tiny_cfg):
    code, s = train.run({**tiny_cfg, "precision": "bf16-autocast", "grad_ckpt": True})
    assert code == train.EXIT_OK, s.get("traceback")
    assert s["math_mode"] == "bf16"
    assert s["prediction_validated"] is False


@pytest.mark.parametrize("tf32, expected", [(True, "high"), (False, "highest")])
def test_tf32_sets_the_matmul_precision(tiny_cfg, tf32, expected):
    torch.set_float32_matmul_precision("medium")
    _, s = train.run({**tiny_cfg, "allow_tf32": tf32})
    assert torch.get_float32_matmul_precision() == expected
    assert s["math_mode"] == ("tf32" if tf32 else "fp32")
    torch.set_float32_matmul_precision("highest")


def test_unknown_precision_is_refused():
    with pytest.raises(ValueError):
        train.load_config(None, ["precision=bf16"])


def test_mfu_uses_the_peak_of_the_math_mode_and_hfu_counts_recompute(tiny_cfg, monkeypatch):
    monkeypatch.setattr(env, "lookup_peak_tflops", lambda name, mode: {"fp32": 1.0, "bf16": 4.0}.get(mode))
    _, a = train.run({**tiny_cfg, "run_name": "a"})
    assert a["hfu"] == a["mfu"]
    _, b = train.run({**tiny_cfg, "run_name": "b", "precision": "bf16-autocast", "grad_ckpt": True})
    assert b["peak_tflops"] == 4.0
    assert b["hfu"] / b["mfu"] == pytest.approx(1 + 2 * b["shape"]["n_params"] / b["flops_per_token"])
    _, c = train.run({**tiny_cfg, "run_name": "c", "allow_tf32": True})
    assert "mfu" not in c


def records_of(s):
    return [json.loads(line) for line in (Path(s["run_dir"]) / "metrics.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("ckpt", [False, True])
def test_t3_equals_one_large_batch(tiny_cfg, ckpt):
    runs = []
    for name, micro, accum in (("a", 4, 1), ("b", 1, 4), ("c", 2, 2)):
        cfg = {**tiny_cfg, "run_name": name, "micro_batch": micro, "grad_accum": accum, "max_steps": 16, "grad_ckpt": ckpt}
        code, s = train.run(cfg)
        assert code == train.EXIT_OK, s.get("traceback")
        runs.append(records_of(s))
    for other in runs[1:]:
        for x, y in zip(runs[0], other):
            assert x["tokens"] == y["tokens"] == 4 * 64
            assert x["loss"] == pytest.approx(y["loss"], rel=1e-5)
            assert x["grad_norm"] == pytest.approx(y["grad_norm"], rel=1e-4)


def test_t3_uses_the_rows_of_the_large_batch(tiny_cfg):
    from membudget.data import batches, load_blocks

    blocks = load_blocks(tiny_cfg["data_path"], 64)
    large, small = batches(blocks, 4, 0), batches(blocks, 1, 0)
    for _ in range(16):
        one = sorted(map(tuple, next(large)[1].tolist()))
        four = sorted(tuple(next(small)[1][0].tolist()) for _ in range(4))
        assert one == four


def test_t3_steps_the_optimizer_one_time(tiny_cfg, monkeypatch):
    run = train.Run({**tiny_cfg, "grad_accum": 3, "max_steps": 2})
    calls, original = [], torch.optim.AdamW.step
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self, *a: (calls.append(1), original(self, *a))[1])
    run.execute()
    assert len(calls) == 2


def test_peak_of_a_repeated_phase_is_the_largest(tiny_cfg, monkeypatch):
    run = train.Run({**tiny_cfg, "grad_accum": 3, "max_steps": 1})
    peaks = iter([0, 50, 20, 90, 30, 70, 10, 5, 5, 0])

    def fake(device):
        p = next(peaks)
        return {"allocated": 1, "peak_allocated": p, "reserved": 2, "peak_reserved": p + 1, "alloc_retries": 0}

    monkeypatch.setattr(train, "memory_stats", fake)
    run.execute()
    assert run.records[0]["phase_peak_allocated"] == {"forward": 90, "backward": 30, "clip": 5, "optimizer_step": 5}
    assert run.records[0]["mem"]["peak_allocated"] == 90


def test_error_in_the_second_micro_batch_records_the_phase(tiny_cfg, monkeypatch):
    run, calls, original = train.Run({**tiny_cfg, "grad_accum": 2}), [], torch.Tensor.backward

    def second_fails(self, *a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise torch.OutOfMemoryError("out of memory")
        return original(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "backward", second_fails)
    code, s = run.execute()
    assert (code, s["phase"], s["step"]) == (train.EXIT_OOM, "backward", 0)


def test_t4_builds_the_8bit_optimizer_with_the_same_settings(tiny_cfg, monkeypatch):
    from types import SimpleNamespace

    seen = []
    fake = SimpleNamespace(optim=SimpleNamespace(AdamW8bit=lambda params, **k: seen.append((len(list(params)), k))))
    monkeypatch.setitem(sys.modules, "bitsandbytes", fake)
    model = train.build_model(tiny_cfg, train.build_model_config(tiny_cfg))
    train.build_optimizer({**tiny_cfg, "optimizer": "adamw8bit"}, model)
    opt = train.build_optimizer(tiny_cfg, model)
    assert seen[0][0] == len(list(model.parameters()))
    for key in ("lr", "betas", "eps", "weight_decay"):
        assert seen[0][1][key] == opt.defaults[key]
    assert opt.defaults["fused"] and opt.defaults["betas"] == (0.9, 0.999)


@pytest.mark.parametrize("bad", ["optimizer=adam8", "optimizer=adamw-foreach"])
def test_unknown_optimizer_is_refused(bad):
    with pytest.raises(ValueError):
        train.load_config(None, [bad])


@pytest.mark.parametrize("key", ["nvtx", "gpu_samples", "profile", "mem_snapshot"])
def test_each_tool_marks_the_run_as_instrumented(tiny_cfg, key):
    run = train.Run({**tiny_cfg, key: True})
    assert run.summary["instrumented"] is True


def test_nvtx_names_each_phase(tiny_cfg, monkeypatch):
    from contextlib import nullcontext

    names = []
    monkeypatch.setattr(torch.cuda.nvtx, "range", lambda n: (names.append(n), nullcontext())[1])
    run = train.Run({**tiny_cfg, "nvtx": True, "max_steps": 1, "grad_accum": 2})
    run.execute()
    assert names == ["forward", "backward", "forward", "backward", "clip", "optimizer_step"]
