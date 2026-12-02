import json
from pathlib import Path

import pytest
import torch
from torch import nn

from membudget import lora, memory_model as mm, train
from test_memory_model import N_06, qwen3_config, shape_06


def tiny(tiny_cfg, **change):
    return {**tiny_cfg, "lora_rank": 4, "lora_alpha": 8.0, **change}


def test_count_by_hand_for_0_6b():
    assert lora.lora_params(shape_06(), 16) == 10_092_544


def test_count_equals_the_model():
    cfg = qwen3_config(h=64, i=192, L=3, a=4, vocab=500, kv=2, head_dim=16)
    from transformers import AutoModelForCausalLM

    model = lora.apply_lora(AutoModelForCausalLM.from_config(cfg), 4, 8)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == lora.lora_params(mm.shape_from_config(cfg), 4)
    assert len(trainable) == 2 * 7 * 3
    assert sum(isinstance(m, lora.LoRALinear) for m in model.modules()) == 21


def test_new_adapter_does_not_change_the_output():
    base = nn.Linear(6, 5)
    x = torch.randn(3, 6)
    expected = base(x)
    layer = lora.LoRALinear(base, rank=2, alpha=4)
    assert torch.equal(layer(x), expected)
    assert not base.weight.requires_grad


def test_adapter_by_hand():
    base = nn.Linear(3, 2, bias=False)
    layer = lora.LoRALinear(base, rank=2, alpha=6)
    with torch.no_grad():
        base.weight.copy_(torch.tensor([[1.0, 0, 0], [0, 1, 0]]))
        layer.lora_a.copy_(torch.tensor([[1.0, 1, 1], [0, 0, 1]]))
        layer.lora_b.copy_(torch.tensor([[1.0, 0], [0, 2.0]]))
    out = layer(torch.tensor([[1.0, 2, 3]]))
    # A x = (6, 3); B A x = (6, 6); scale = 6 / 2 = 3
    assert layer.scale == 3
    assert out.tolist() == [[1 + 3 * 6, 2 + 3 * 6]]


def test_step_0_loss_equals_the_full_fine_tune(tiny_cfg):
    def records(s):
        return [json.loads(line) for line in (Path(s["run_dir"]) / "metrics.jsonl").read_text().splitlines()]

    _, a = train.run({**tiny_cfg, "run_name": "a"})
    _, b = train.run(tiny({**tiny_cfg, "run_name": "b"}))
    assert records(a)[0]["loss"] == pytest.approx(records(b)[0]["loss"], rel=1e-6)
    assert records(b)[-1]["loss"] != records(a)[-1]["loss"]


def test_only_the_adapters_train(tiny_cfg):
    run = train.Run(tiny(tiny_cfg, max_steps=3))
    run.setup()
    before = {n: p.detach().clone() for n, p in run.model.named_parameters()}
    for _ in range(3):
        run.train_step([torch.randint(0, 512, (2, 64))])
    for n, p in run.model.named_parameters():
        assert torch.equal(p, before[n]) != ("lora_" in n), n
    assert any("lora_" in n for n in before)
    assert sum(len(s) > 0 for s in run.opt.state.values()) == 2 * 7 * 2
    in_optimizer = [p for g in run.opt.param_groups for p in g["params"]]
    assert len(in_optimizer) == 2 * 7 * 2
    assert all(p.requires_grad for p in in_optimizer)
    assert run.summary["trainable_params"] == lora.lora_params(mm.ModelShape(**run.summary["shape"]), 4)


def test_loss_falls(tiny_cfg):
    _, s = train.run(tiny(tiny_cfg, max_steps=30, micro_batch=64, lr=3e-3))
    losses = [json.loads(line)["loss"] for line in (Path(s["run_dir"]) / "metrics.jsonl").read_text().splitlines()]
    assert losses[-1] < losses[0] - 0.1


def test_lora_with_t1_and_t2_runs(tiny_cfg):
    code, s = train.run(tiny(tiny_cfg, precision="bf16-autocast", grad_ckpt=True))
    assert code == train.EXIT_OK, s.get("traceback")
    assert s["prediction_validated"] is False


def test_flops_of_lora(tiny_cfg):
    _, full = train.run({**tiny_cfg, "run_name": "a"})
    _, part = train.run(tiny({**tiny_cfg, "run_name": "b"}))
    n, t = full["shape"]["n_params"], part["trainable_params"]
    assert part["flops_per_token"] == full["flops_per_token"] - 2 * n + 6 * t


def test_static_memory_by_hand():
    p = mm.predict(shape_06(), lora_rank=16)
    t = 10_092_544
    assert (p.weights, p.grads, p.optimizer, p.embed_grad_temp) == (4 * (N_06 + t), 4 * t, 8 * t, 0)


def forward_memory(cfg, tokens, bf16):
    from torch.profiler import ProfilerActivity, profile
    from transformers import AutoModelForCausalLM

    model = lora.apply_lora(AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa"), 16, 32)
    x = torch.randint(0, 60, (1, tokens))
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            out = model(input_ids=x, labels=x, use_cache=False)  # noqa: F841
    return sum(e.nbytes() for e in prof.profiler.kineto_results.events() if e.name() == "[memory]")


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("h, i, a, g, d", [(1024, 3072, 16, 8, 128), (512, 900, 4, 2, 96), (320, 2048, 8, 8, 40),
                                           (640, 640, 6, 1, 64), (768, 1024, 12, 3, 128)])
def test_saved_activations_and_cast_cache_against_measured_layer(h, i, a, g, d, bf16):
    live = {(L, t): forward_memory(qwen3_config(h, i, L, a, vocab=64, kv=g, head_dim=d), t, bf16)
            for L in (1, 2) for t in (64, 128)}
    shape = mm.shape_from_config(qwen3_config(h, i, 1, a, vocab=64, kv=g, head_dim=d))
    per_token = (live[2, 128] - live[1, 128] - live[2, 64] + live[1, 64]) / 64
    assert per_token == mm.lora_activation_bytes(shape, 16, bf16)
    fixed = live[2, 64] - live[1, 64] - 64 * per_token
    expected = 2 * (shape.layer_matrix_params + lora.lora_params(shape, 16) // shape.n_layers) if bf16 else 0
    assert fixed == pytest.approx(expected, abs=64)


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("vocab, h, i, L, tokens", [(32_000, 128, 384, 6, 4), (20_000, 128, 384, 4, 256),
                                                    (4_000, 512, 2048, 4, 1024)])
def test_peak_of_a_lora_step_against_measured(vocab, h, i, L, tokens, bf16):
    from transformers import AutoModelForCausalLM
    from torch.profiler import ProfilerActivity, profile

    cfg = qwen3_config(h=h, i=i, L=L, a=4, vocab=vocab, kv=2, head_dim=32)
    torch.manual_seed(0)
    model = lora.apply_lora(AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa"), 16, 32)
    x = torch.randint(0, 60, (1, tokens))
    for measured in (False, True):
        model.zero_grad(set_to_none=True)
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                loss = model(input_ids=x, labels=x, use_cache=False).loss
            loss.backward()
            del loss
    live = peak = 0
    for e in sorted([e for e in prof.profiler.kineto_results.events() if e.name() == "[memory]"], key=lambda e: e.start_ns()):
        live += e.nbytes()
        peak = max(peak, live)
    p = mm.predict(mm.shape_from_config(cfg), "bf16-autocast" if bf16 else "fp32", tokens=tokens, lora_rank=16)
    assert peak == pytest.approx(p.peak - p.between_steps, rel=0.03)


def test_frozen_weights_are_not_in_the_autocast_cache():
    shape = shape_06()
    p = mm.predict(shape, "bf16-autocast", tokens=1024, grad_ckpt=True, lora_rank=16)
    full = mm.predict(shape, "bf16-autocast", tokens=1024, grad_ckpt=True)
    t = lora.lora_params(shape, 16)
    assert p.forward_extra - 2.5 * 1024 * shape.vocab * 4 == 2 * (shape.embed_params + t)
    assert full.forward_extra - p.forward_extra == 2 * (shape.n_layers * shape.layer_matrix_params) - 2 * t


@pytest.mark.parametrize("trains, casts", [(True, 1), (False, 3)])
def test_autocast_caches_only_weights_that_train(trains, casts):
    from torch.profiler import ProfilerActivity, profile

    layer = nn.Linear(64, 96, bias=False)
    layer.weight.requires_grad_(trains)
    x = torch.randn(4, 64)
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outputs = [layer(x) for _ in range(3)]  # noqa: F841
    weight_copy = 64 * 96 * 2
    events = [e for e in prof.profiler.kineto_results.events() if e.name() == "[memory]" and e.nbytes() == weight_copy]
    assert len(events) == casts
