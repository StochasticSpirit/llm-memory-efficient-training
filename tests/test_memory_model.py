from contextlib import nullcontext

import pytest
import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoConfig, AutoModelForCausalLM

from membudget import memory_model as mm

V, G, D = 151_936, 8, 128
QWEN3 = {
    "0.6B": dict(h=1024, i=3072, L=28, a=16, total=596_049_920),
    "1.7B": dict(h=2048, i=6144, L=28, a=16, total=1_720_574_976),
    "4B": dict(h=2560, i=9728, L=36, a=32, total=4_022_468_096),
}
N_06 = QWEN3["0.6B"]["total"]


def qwen3_config(h, i, L, a, vocab=V, kv=G, head_dim=D):
    return AutoConfig.for_model(
        "qwen3", vocab_size=vocab, hidden_size=h, intermediate_size=i, num_hidden_layers=L,
        num_attention_heads=a, num_key_value_heads=kv, head_dim=head_dim, tie_word_embeddings=True,
    )


def hand_count(h, i, L, a):
    per_layer = h * a * D + 2 * h * G * D + a * D * h + 3 * h * i + 2 * h + 2 * D
    return V * h + L * per_layer + h


@pytest.mark.parametrize("name", QWEN3)
def test_hand_count_equals_meta_count(name):
    m = QWEN3[name]
    shape = mm.shape_from_config(qwen3_config(m["h"], m["i"], m["L"], m["a"]))
    assert hand_count(m["h"], m["i"], m["L"], m["a"]) == m["total"]
    assert shape.n_params == m["total"]


def test_meta_count_equals_real_count_tiny():
    cfg = qwen3_config(h=64, i=128, L=2, a=4, vocab=1000, kv=2, head_dim=16)
    real = AutoModelForCausalLM.from_config(cfg)
    assert mm.shape_from_config(cfg).n_params == sum(p.numel() for p in real.parameters())


def test_shape_fields_0_6b():
    shape = mm.shape_from_config(qwen3_config(1024, 3072, 28, 16))
    assert (shape.n_layers, shape.hidden, shape.intermediate) == (28, 1024, 3072)
    assert (shape.n_heads, shape.n_kv_heads, shape.head_dim, shape.vocab) == (16, 8, 128, V)
    assert shape.tied_embeddings


def shape_06():
    return mm.ModelShape(N_06, 28, 1024, 3072, 16, 8, 128, V, True)


def test_fp32_adamw_bytes_per_param():
    p = mm.predict(shape_06(), "fp32", "adamw")
    assert p.after_load == 4 * N_06
    assert p.between_steps == 12 * N_06
    assert p.phase_b == 16 * N_06
    assert p.phase_a == 12 * N_06


def test_first_gpu_check_values_in_gib():
    g = mm.predict(shape_06(), "fp32", "adamw").as_gib()
    assert g["after_load"] == pytest.approx(2.22, abs=0.005)
    assert g["between_steps"] == pytest.approx(6.66, abs=0.005)
    assert g["phase_b"] == pytest.approx(8.88, abs=0.005)


def test_autocast_cast_cache_only_in_phase_a():
    p = mm.predict(shape_06(), "bf16-autocast", "adamw")
    norms = 28 * (2 * 1024 + 2 * 128) + 1024
    assert p.phase_a == 14 * N_06 - 2 * norms
    assert p.phase_b == 16 * N_06
    assert p.between_steps == 12 * N_06


def test_foreach_adamw_adds_temporary():
    assert mm.predict(shape_06(), "fp32", "adamw-foreach").phase_b == 20 * N_06


def test_8bit_adamw_phase_b():
    assert mm.predict(shape_06(), "fp32", "adamw8bit").phase_b == 8 * N_06 + mm.state_bytes(shape_06(), "adamw8bit")


def test_phase_c_adds_two_embedding_gradients_when_tied():
    shape = shape_06()
    assert shape.embed_params == 155_582_464
    p = mm.predict(shape, "fp32", "adamw")
    assert p.phase_c == 16 * N_06 + 8 * 155_582_464
    assert p.as_gib()["phase_c"] == pytest.approx(10.04, abs=0.005)


def test_phase_c_has_no_extra_when_not_tied():
    shape = shape_06()
    shape.tied_embeddings = False
    assert mm.predict(shape, "fp32", "adamw").phase_c == 16 * N_06


def test_peak_phase_names():
    p = mm.predict(shape_06(), "fp32", "adamw")
    assert (p.peak, p.peak_phase) == (p.phase_c, "backward_end")

    p.activations = 7 * N_06
    assert (p.peak, p.peak_phase) == (19 * N_06, "activations")

    p = mm.predict(shape_06(), "fp32", "adamw-foreach")
    assert (p.peak, p.peak_phase) == (20 * N_06, "optimizer_step")


@pytest.mark.parametrize("tied", [True, False])
def test_phase_c_against_measured_backward(tied):
    cfg = qwen3_config(h=256, i=768, L=8, a=4, vocab=32_000, kv=2, head_dim=64)
    cfg.tie_word_embeddings = tied
    shape = mm.shape_from_config(cfg)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    x = torch.randint(0, 32_000, (1, 4))
    loss = model(input_ids=x, labels=x).loss
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        loss.backward()
    events = [e for e in prof.profiler.kineto_results.events() if e.name() == "[memory]"]
    live = peak = 0
    for e in sorted(events, key=lambda e: e.start_ns()):
        live += e.nbytes()
        peak = max(peak, live)
    p = mm.predict(shape, "fp32", "adamw")
    assert peak == pytest.approx(p.grads + p.embed_grad_temp, rel=0.02)


def test_fits_boundary():
    p = mm.predict(shape_06(), "fp32", "adamw")
    need = p.peak + 600 + 100
    assert mm.fits(p, gpu_bytes=need, context_bytes=600, margin_bytes=100)
    assert not mm.fits(p, gpu_bytes=need - 1, context_bytes=600, margin_bytes=100)


def test_unknown_precision_or_optimizer_fails():
    with pytest.raises(KeyError):
        mm.predict(shape_06(), "fp8", "adamw")
    with pytest.raises(KeyError):
        mm.predict(shape_06(), "fp32", "lion")


def test_meta_model_uses_no_memory():
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(qwen3_config(1024, 3072, 28, 16))
    assert all(p.device.type == "meta" for p in model.parameters())


def cpu_live_after_forward(cfg, micro_batch, seq_len):
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa")
    x = torch.randint(0, 100, (micro_batch, seq_len))
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        loss = model(input_ids=x, labels=x, use_cache=False).loss  # noqa: F841
    return sum(e.nbytes() for e in prof.profiler.kineto_results.events() if e.name() == "[memory]")


@pytest.mark.parametrize("h, i, a, g, d", [(1024, 3072, 16, 8, 128), (2048, 6144, 16, 8, 128), (2560, 9728, 32, 8, 128),
                                           (512, 900, 4, 2, 96), (320, 2048, 8, 8, 40), (640, 640, 6, 1, 64)])
def test_activation_formula_against_measured_layer(h, i, a, g, d):
    live = [cpu_live_after_forward(qwen3_config(h, i, L, a, vocab=128, kv=g, head_dim=d), 2, 64) for L in (1, 2)]
    shape = mm.shape_from_config(qwen3_config(h, i, 1, a, vocab=128, kv=g, head_dim=d))
    assert (live[1] - live[0]) / 128 == shape.activation_bytes_per_token_layer


def test_activations_and_logits_by_hand():
    shape = shape_06()
    assert shape.activation_bytes_per_token_layer == 123_048
    p = mm.predict(shape, tokens=1024)
    assert p.activations == 1024 * (28 * 123_048 + 12 * 1024 + 12)
    assert p.logits == 3 * 1024 * V * 4
    assert p.phase_a == 12 * N_06 + p.activations + p.logits


def test_tokens_default_gives_part_1():
    p = mm.predict(shape_06())
    assert (p.activations, p.logits, p.workspace, p.rounding) == (0, 0, 0, 0)


@pytest.mark.parametrize("name, mib", [("0.6B", 0.5), ("1.7B", 1.0), ("4B", 108.25)])
def test_rounding_of_one_copy(name, mib):
    m = QWEN3[name]
    shape = mm.shape_from_config(qwen3_config(m["h"], m["i"], m["L"], m["a"]))
    assert shape.rounding_bytes == mib * 2**20


@pytest.mark.parametrize("mib, waste", [(95, 1), (94, 0), (94.5, 1.5), (9.5, 0), (10, 0), (11, 1), (96, 0)])
def test_allocator_rounding_rule(mib, waste):
    expected = waste if waste <= 1 else 0
    assert mm.block_waste(int(mib * 2**20)) == expected * 2**20


def test_cuda_terms_by_phase():
    p = mm.predict(shape_06(), cuda=True)
    w, r = 64 * 2**20, 2**19
    assert p.after_load == 4 * N_06 + r
    assert p.between_steps == 12 * N_06 + w + 3 * r
    assert p.phase_a == 12 * N_06 + w + 3 * r
    assert p.phase_b == 16 * N_06 + w + 4 * r
    assert p.phase_c == 16 * N_06 + 8 * shape_06().embed_params + w + 4 * r


def test_activations_only_for_the_validated_configuration():
    assert mm.is_validated("fp32", "adamw", False)
    assert mm.is_validated("bf16-autocast", "adamw", False)
    assert mm.is_validated("fp32", "adamw", True)
    assert not mm.is_validated("bf16-autocast", "adamw", True)
    assert not mm.is_validated("fp32", "adamw8bit", False)
    assert not mm.is_validated("fp32", "adamw", False, 4)


def measured_forward_backward(cfg, tokens, bf16, ckpt, accum=1):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa").train()
    if ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    x = torch.randint(0, 100, (1, tokens))
    for measured in (False, True):
        model.zero_grad(set_to_none=True)
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) if measured else nullcontext() as prof:
            for _ in range(accum):
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    loss = model(input_ids=x, labels=x, use_cache=False).loss / accum
                loss.backward()
                del loss
    live = peak = 0
    events = [e for e in prof.profiler.kineto_results.events() if e.name() == "[memory]"]
    for e in sorted(events, key=lambda e: e.start_ns()):
        live += e.nbytes()
        peak = max(peak, live)
    return peak


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("ckpt", [False, True])
@pytest.mark.parametrize("vocab, h, i, L, tokens", [(32_000, 128, 384, 6, 4), (512, 256, 768, 8, 1024),
                                                    (20_000, 128, 384, 4, 256), (512, 256, 1024, 4, 2048),
                                                    (512, 320, 640, 3, 1536), (2_000, 192, 1152, 5, 768),
                                                    (20_000, 320, 640, 3, 1536)])
def test_t1_t2_peak_against_measured_step(vocab, h, i, L, tokens, bf16, ckpt):
    cfg = qwen3_config(h=h, i=i, L=L, a=4, vocab=vocab, kv=2, head_dim=32)
    shape = mm.shape_from_config(cfg)
    p = mm.predict(shape, "bf16-autocast" if bf16 else "fp32", "adamw", tokens, grad_ckpt=ckpt)
    peak = max(p.phase_a, p.phase_c, p.phase_d, p.phase_f) - p.between_steps
    assert measured_forward_backward(cfg, tokens, bf16, ckpt) == pytest.approx(peak, rel=0.05)


@pytest.mark.parametrize("h, i, a, g, d", [(1024, 3072, 16, 8, 128), (2560, 9728, 32, 8, 128), (512, 900, 4, 2, 96),
                                           (320, 2048, 8, 8, 40), (640, 640, 6, 1, 64), (768, 1024, 12, 3, 128)])
def test_t1_activation_formula_against_measured_layer(h, i, a, g, d):
    live = {}
    for L in (1, 2):
        for tokens in (64, 128):
            cfg = qwen3_config(h, i, L, a, vocab=128, kv=g, head_dim=d)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                live[L, tokens] = cpu_live_after_forward(cfg, 1, tokens)
    per_token = (live[2, 128] - live[1, 128] - live[2, 64] + live[1, 64]) / 64
    shape = mm.shape_from_config(qwen3_config(h, i, 1, a, vocab=128, kv=g, head_dim=d))
    assert per_token == shape.activation_bytes_per_token_layer_bf16
    assert live[2, 64] - live[1, 64] - 64 * per_token == 2 * shape.layer_matrix_params


@pytest.mark.parametrize("bf16, factor", [(False, 12), (True, 10)])
@pytest.mark.parametrize("h, i, a, g, d", [(256, 768, 4, 2, 32), (512, 900, 4, 2, 96), (1024, 3072, 16, 8, 128)])
def test_memory_outside_the_layers(h, i, a, g, d, bf16, factor):
    cfg = qwen3_config(h, i, 1, a, vocab=128, kv=g, head_dim=d)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        per_token = (cpu_live_after_forward(cfg, 3, 128) - cpu_live_after_forward(cfg, 2, 128)) / 128
    shape = mm.shape_from_config(cfg)
    layer = shape.activation_bytes_per_token_layer_bf16 if bf16 else shape.activation_bytes_per_token_layer
    logits = 128 * 4
    assert per_token - layer - logits == factor * h + 12


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("vocab, h, i, L, tokens", [(4_000, 512, 2048, 4, 1024), (6_000, 512, 2048, 6, 1024),
                                                    (5_000, 384, 1536, 4, 1280), (3_000, 512, 1536, 3, 1536),
                                                    (4_000, 640, 1280, 4, 768)])
def test_recompute_and_forward_peak_with_a_large_embedding(vocab, h, i, L, tokens, bf16):
    cfg = qwen3_config(h=h, i=i, L=L, a=4, vocab=vocab, kv=2, head_dim=32)
    p = mm.predict(mm.shape_from_config(cfg), "bf16-autocast" if bf16 else "fp32", tokens=tokens, grad_ckpt=True)
    measured = measured_forward_backward(cfg, tokens, bf16, True)
    assert measured == pytest.approx(p.peak - p.between_steps, rel=0.03)


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("ckpt", [False, True])
@pytest.mark.parametrize("vocab, h, i, L, tokens", [(32_000, 128, 384, 6, 4), (20_000, 128, 384, 4, 256),
                                                    (4_000, 512, 2048, 4, 1024), (20_000, 320, 640, 3, 1536)])
def test_t3_peak_against_measured_step(vocab, h, i, L, tokens, ckpt, bf16):
    cfg = qwen3_config(h=h, i=i, L=L, a=4, vocab=vocab, kv=2, head_dim=32)
    shape = mm.shape_from_config(cfg)
    p = mm.predict(shape, "bf16-autocast" if bf16 else "fp32", tokens=tokens, grad_ckpt=ckpt, grad_accum=2)
    assert measured_forward_backward(cfg, tokens, bf16, ckpt, 2) == pytest.approx(p.peak - p.between_steps, rel=0.03)


def test_8bit_state_by_hand():
    s = shape_06()
    small = 28 * (2 * 1024 + 2 * 128) + 1024
    assert (s.small_params, s.matrix_params, s.n_tensors) == (small, N_06 - small, 310)
    assert mm.state_bytes(s, "adamw8bit") == 2 * (N_06 - small) + 8 * ((N_06 - small) // 256) + 8 * small + 2048 * 310
    assert mm.state_bytes(s, "adamw") == 8 * N_06


def test_number_of_tensors_is_the_number_in_the_model():
    cfg = qwen3_config(h=64, i=128, L=3, a=4, vocab=1000, kv=2, head_dim=16)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    shape = mm.shape_from_config(cfg)
    assert shape.n_tensors == len(list(model.parameters()))
    assert shape.matrix_params == sum(p.numel() for p in model.parameters() if p.dim() == 2)
