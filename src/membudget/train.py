"""Run one training job and record its memory, speed and loss.

Run it from the command line with a config file and ``key=value`` overrides::

    python -m membudget.train --config configs/baseline_fp32.yaml micro_batch=4

The run writes four files to ``out_dir/run_name``: ``config.yaml``, ``env.json``,
``metrics.jsonl`` (one record per step) and ``summary.json``. An out-of-memory
error is a result: the run stops, records the phase and exits with code 3.
"""

import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import yaml

from membudget import env, parallel
from membudget.lora import apply_lora, lora_params
from membudget import memory_model as mm
from membudget.data import batches, load_blocks, read_meta
from membudget.metrics import JsonlLogger, Timer, flops_per_token, memory_stats, reset_peak, summarize
from membudget.profiling import MIN_STEPS, gpu_sampler, memory_snapshot, nvtx_range, phase_range, torch_profiler

EXIT_OK, EXIT_ERROR, EXIT_OOM = 0, 1, 3
PHASES = ("forward", "backward", "clip", "optimizer_step")

DEFAULTS = {
    "model_name": None,
    "init_from_config": None,
    "data_path": "data/gsm8k_qwen3.npy",
    "seq_len": 1024,
    "micro_batch": 1,
    "max_steps": 20,
    "measure_from": 5,
    "lr": 1.0e-5,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "seed": 0,
    "attn_implementation": "sdpa",
    "device": "auto",
    "out_dir": "runs",
    "run_name": None,
    "profile": False,
    "mem_snapshot": False,
    "nvtx": False,
    "gpu_samples": False,
    "precision": "fp32",
    "grad_ckpt": False,
    "grad_accum": 1,
    "optimizer": "adamw",
    "allow_tf32": False,
    "lora_rank": 0,
    "lora_alpha": 32.0,
    "parallel": "none",
}
AT_LEAST_ONE = ("max_steps", "seq_len", "micro_batch", "grad_accum")
AT_LEAST_ZERO = ("lora_rank",)
PRECISIONS = ("fp32", "bf16-autocast")
OPTIMIZERS = ("adamw", "adamw8bit")
NOT_YET = {}


def check_value(key, value):
    """Check one config value and convert it to the type of its default.

    Args:
        key: The config key.
        value: The value from the file or the command line.

    Returns:
        The checked value.

    Raises:
        KeyError: If the key is not in ``DEFAULTS``.
        TypeError: If the value has the wrong type.
        ValueError: If the value is not permitted.
    """
    if key not in DEFAULTS:
        raise KeyError(f"unknown config key: {key}")
    default = DEFAULTS[key]
    if default is None:
        return value
    if isinstance(default, float) and not isinstance(value, bool):
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    if type(value) is not type(default):
        raise TypeError(f"{key}={value!r} must be {type(default).__name__}")
    if key == "precision" and value not in PRECISIONS:
        raise ValueError(f"precision={value} must be one of {PRECISIONS}")
    if key == "parallel" and value not in parallel.MODES:
        raise ValueError(f"parallel={value} must be one of {parallel.MODES}")
    if key == "optimizer" and value not in OPTIMIZERS:
        raise ValueError(f"optimizer={value} must be one of {OPTIMIZERS}")
    if key in AT_LEAST_ZERO and value < 0:
        raise ValueError(f"{key}={value} must be 0 or more")
    if key in AT_LEAST_ONE and value < 1:
        raise ValueError(f"{key}={value} must be at least 1")
    return value


def load_config(path=None, overrides=()):
    """Load a config file, apply the overrides and fill in the defaults.

    Args:
        path: Path of a YAML config file, or ``None``.
        overrides: Items such as ``"micro_batch=4"``. Each value is read as YAML.

    Returns:
        The full config as a dict.
    """
    values = dict(yaml.safe_load(Path(path).read_text()) or {}) if path else {}
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} must be key=value")
        values[key] = yaml.safe_load(raw)
    return {**DEFAULTS, **{k: check_value(k, v) for k, v in values.items()}}


def check_implemented(cfg):
    """Stop a config that asks for a combination that the code does not support.

    Raises:
        NotImplementedError: For example, for 8-bit AdamW or LoRA with a parallel mode.
    """
    todo = [f"{k}={cfg[k]}" for k, only in NOT_YET.items() if cfg[k] != only]
    if cfg["parallel"] != "none":
        todo += [f"{k} with parallel" for k in ("profile", "mem_snapshot", "lora_rank") if cfg[k]]
        todo += ["optimizer=adamw8bit with parallel"] if cfg["optimizer"] != "adamw" else []
    if todo:
        raise NotImplementedError("not implemented yet: " + ", ".join(todo))


def pick_device(name):
    """Return the device for ``name``. ``"auto"`` gives CUDA if it is available, else CPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def build_model_config(cfg):
    """Return the model config from ``init_from_config`` (for tests) or from ``model_name``.

    Raises:
        ValueError: If both keys are empty.
    """
    from transformers import AutoConfig

    if cfg["init_from_config"] is not None:
        spec = dict(cfg["init_from_config"])
        return AutoConfig.for_model(spec.pop("model_type"), **spec)
    if cfg["model_name"] is None:
        raise ValueError("set model_name or init_from_config")
    return AutoConfig.from_pretrained(cfg["model_name"])


def build_model(cfg, model_config):
    """Build the model in fp32: random weights from a config, or pretrained weights from the Hub."""
    from transformers import AutoModelForCausalLM

    kwargs = {"dtype": torch.float32, "attn_implementation": cfg["attn_implementation"]}
    if cfg["init_from_config"] is not None:
        return AutoModelForCausalLM.from_config(model_config, **kwargs)
    return AutoModelForCausalLM.from_pretrained(cfg["model_name"], **kwargs)


def make_run_dir(cfg):
    """Make the run directory and return its path.

    The name is ``run_name``, or a name from the model, sequence, batch and time.

    Raises:
        FileExistsError: If the directory exists. A run never writes over an old run.
    """
    model = (cfg["model_name"] or "random-init").split("/")[-1]
    auto = f"{model}_s{cfg['seq_len']}_b{cfg['micro_batch']}_{time.strftime('%Y%m%d-%H%M%S')}"
    out = Path(cfg["out_dir"]) / (cfg["run_name"] or auto)
    out.mkdir(parents=True, exist_ok=False)
    return out


def build_optimizer(cfg, model):
    """Make the optimizer for the trainable parameters.

    8-bit AdamW comes from bitsandbytes. AdamW (and ZeRO-1) comes from
    ``membudget.parallel.optimizer``. All use betas ``(0.9, 0.999)`` and eps ``1e-8``.
    """
    kwargs = {"lr": cfg["lr"], "weight_decay": cfg["weight_decay"], "betas": (0.9, 0.999), "eps": 1e-8}
    if cfg["optimizer"] == "adamw8bit":
        import bitsandbytes

        return bitsandbytes.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], **kwargs)
    return parallel.optimizer(cfg, [p for p in model.parameters() if p.requires_grad], kwargs)


def larger_peaks(old, new):
    """Return the new memory counters, with the larger of the old and new peak values."""
    if old is None or new["peak_allocated"] is None:
        return new
    return {**new, **{k: max(old[k], new[k]) for k in ("peak_allocated", "peak_reserved")}}


def merge_peaks(phase_mem):
    """Merge the memory counters of several phases (or ranks) into one record with the largest peaks."""
    merged = dict(list(phase_mem.values())[-1])
    if merged["peak_allocated"] is not None:
        for key in ("peak_allocated", "peak_reserved"):
            merged[key] = max(m[key] for m in phase_mem.values())
    return merged


def is_oom(error):
    """Return ``True`` if an error is a CUDA out-of-memory error."""
    return isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()


class Run:
    """One training run: setup, the step loop and the summary.

    Args:
        cfg: The full config from ``load_config``.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.rank, self.world, device = parallel.setup(cfg)
        self.device = device or pick_device(cfg["device"])
        self.phase, self.step = "setup", -1
        self.records = []
        self.out = Path(parallel.broadcast(str(make_run_dir(cfg)) if self.rank == 0 else None))
        self.logger = JsonlLogger(self.out / "metrics.jsonl") if self.rank == 0 else None
        self.summary = {"status": None, "run_dir": str(self.out), "prediction_has_activations": cfg["attn_implementation"] == "sdpa"}
        self.summary["instrumented"] = cfg["profile"] or cfg["mem_snapshot"] or cfg["nvtx"] or cfg["gpu_samples"]
        self.summary["world_size"], self.summary["parallel"] = self.world, cfg["parallel"]

    def setup(self):
        """Prepare the run: write the config, seed, predict the memory, load the data, the model and the optimizer.

        The memory prediction is written to the summary before the model is loaded.
        """
        cfg, summary = self.cfg, self.summary
        info = env.collect()
        if self.rank == 0:
            (self.out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            (self.out / "env.json").write_text(json.dumps(info, indent=2))

        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.set_float32_matmul_precision("high" if cfg["allow_tf32"] else "highest")
        summary["math_mode"] = "bf16" if cfg["precision"] != "fp32" else "tf32" if cfg["allow_tf32"] else "fp32"

        model_config = build_model_config(cfg)
        shape = mm.shape_from_config(model_config)
        summary["shape"] = vars(shape)
        summary["device"] = info["device_name"]
        summary["git_commit"], summary["git_dirty"] = info["git_commit"], info["git_dirty"]
        tokens = cfg["micro_batch"] * cfg["seq_len"] if summary["prediction_has_activations"] else 0
        cuda, ckpt = self.device.type == "cuda", cfg["grad_ckpt"]
        if cfg["parallel"] == "none":
            prediction = mm.predict(shape, cfg["precision"], cfg["optimizer"], tokens, cuda, ckpt, cfg["grad_accum"], cfg["lora_rank"])
        else:
            prediction = parallel.predict(shape, cfg, self.world, tokens, cuda)
        validated = mm.is_validated(cfg["precision"], cfg["optimizer"], ckpt, cfg["grad_accum"], cfg["lora_rank"])
        summary["prediction_validated"] = validated and cfg["parallel"] == "none"
        summary["prediction_bytes"] = prediction.as_dict()
        summary["flops_per_token"] = flops_per_token(
            shape.n_params, shape.n_layers, shape.n_heads, shape.head_dim, cfg["seq_len"]
        )
        summary["trainable_params"] = lora_params(shape, cfg["lora_rank"]) if cfg["lora_rank"] else shape.n_params
        if cfg["lora_rank"]:
            summary["flops_per_token"] += 6 * summary["trainable_params"] - 2 * shape.n_params
        summary["peak_tflops"] = env.lookup_peak_tflops(info["device_name"], summary["math_mode"])
        summary["peak_tflops_source"] = env.peak_source(summary["peak_tflops"])

        self.phase = "data"
        blocks = load_blocks(cfg["data_path"], cfg["seq_len"])
        if int(blocks.max()) >= shape.vocab:
            raise ValueError(f"token ID {int(blocks.max())} is not in the vocabulary of {shape.vocab}")
        summary["data_meta"] = read_meta(cfg["data_path"])
        self.batches = batches(blocks, cfg["micro_batch"] * self.world, cfg["seed"])

        self.phase = "load"
        model = build_model(cfg, model_config)
        summary["n_params_loaded"] = sum(p.numel() for p in model.parameters())
        if summary["n_params_loaded"] != shape.n_params:
            raise ValueError(f"loaded {summary['n_params_loaded']} parameters, predicted {shape.n_params}")
        if cfg["lora_rank"]:
            apply_lora(model, cfg["lora_rank"], cfg["lora_alpha"])
        self.model = model.to(self.device).train()
        if cfg["grad_ckpt"]:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model = parallel.wrap(self.model, cfg, self.device)
        summary["model_revision"] = env.model_revision(cfg["model_name"])
        summary["mem_after_load"] = memory_stats(self.device)
        summary["mem_after_load_by_rank"] = parallel.gather(summary["mem_after_load"])

        self.phase = "optimizer_init"
        self.opt = build_optimizer(cfg, self.model)

    def autocast(self):
        """Return the bf16 autocast context if ``precision`` is ``bf16-autocast``, else a disabled context."""
        on = self.cfg["precision"] == "bf16-autocast"
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=on)

    @contextmanager
    def in_phase(self, name):
        """Run a block as one named phase of the step.

        The phase name is kept for the OOM record. The peak memory of the phase is
        recorded, and the counter is reset for the next phase. With ``profile`` or
        ``nvtx``, the phase also gets a named range and a time.

        Args:
            name: ``forward``, ``backward``, ``clip`` or ``optimizer_step``.
        """
        self.phase, profiled = name, self.cfg["profile"]
        timer = Timer(self.device) if profiled else nullcontext()
        with timer, phase_range(profiled, name), nvtx_range(self.cfg["nvtx"], name):
            yield
        if profiled:
            self.phase_time[name] = self.phase_time.get(name, 0.0) + timer.seconds
        self.phase_mem[name] = larger_peaks(self.phase_mem.get(name), memory_stats(self.device))
        reset_peak(self.device)

    def train_step(self, micro_batches):
        """Run one optimizer step over one or more micro-batches.

        The loss of each micro-batch is divided by the number of micro-batches, so the
        summed gradient is the mean. The gradients are clipped and the optimizer steps
        once.

        Args:
            micro_batches: The token tensors of this rank for this step.

        Returns:
            A tuple ``(loss, grad_norm, seconds, phase_mem, phase_time)``. The loss is
            the mean over the ranks, and the time is the maximum over the ranks.
        """
        self.phase_mem, self.phase_time, losses, k = {}, {}, [], len(micro_batches)
        reset_peak(self.device)
        with Timer(self.device) as t:
            for i, x in enumerate(micro_batches):
                with parallel.gradient_sync(self.model, self.cfg, i == k - 1):
                    with self.in_phase("forward"), self.autocast():
                        loss = self.model(input_ids=x, labels=x, use_cache=False).loss / k
                    with self.in_phase("backward"):
                        loss.backward()
                losses.append(loss.detach())
                del loss
            with self.in_phase("clip"):
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["max_grad_norm"])
            with self.in_phase("optimizer_step"):
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
        parallel.enable_sync(self.model, self.cfg)
        self.phase = "log"
        loss = parallel.mean(sum(x.item() for x in losses))
        return loss, parallel.local(norm).item(), parallel.maximum(t.seconds), self.phase_mem, self.phase_time

    def loop(self, prof=None):
        """Run all steps and log one record per step.

        Raises:
            FloatingPointError: If the loss or the gradient norm is not finite.
        """
        for self.step in range(self.cfg["max_steps"]):
            epoch, micro_batches = None, []
            for _ in range(self.cfg["grad_accum"]):
                epoch, x = next(self.batches)
                micro_batches.append(parallel.my_rows(x, self.rank, self.world).to(self.device))
            loss, norm, seconds, phase_mem, phase_time = self.train_step(micro_batches)
            tokens = sum(x.numel() for x in micro_batches) * self.world
            ranks = parallel.gather(merge_peaks(phase_mem))
            record = {
                "step": self.step,
                "epoch": epoch,
                "loss": loss,
                "grad_norm": norm,
                "step_time_s": seconds,
                "tokens": tokens,
                "tokens_per_s": tokens / seconds,
                "mem": merge_peaks(dict(enumerate(ranks))),
                "phase_peak_allocated": {k: m["peak_allocated"] for k, m in phase_mem.items()},
            }
            if self.world > 1:
                record["peak_allocated_by_rank"] = [m["peak_allocated"] for m in ranks]
            if phase_time:
                record["phase_time_s"] = phase_time
            self.records.append(record)
            if self.logger:
                self.logger.log(record)
            if self.step == 0:
                self.summary["mem_after_first_step"] = memory_stats(self.device)
                self.summary["mem_after_first_step_by_rank"] = parallel.gather(self.summary["mem_after_first_step"])
            if not (math.isfinite(loss) and math.isfinite(norm)):
                raise FloatingPointError(f"loss {loss} or gradient norm {norm} is not finite")
            if prof:
                prof.step()
        self.phase = "done"

    def finish(self):
        """Summarize the run, compute the prediction error and the MFU, and write ``summary.json`` on rank 0."""
        summary = self.summary
        summary["phase"], summary["step"] = self.phase, self.step
        summary["measured"] = summarize(self.records, self.cfg["measure_from"])
        peak = summary["measured"].get("peak_allocated_bytes")
        if peak and summary["prediction_has_activations"]:
            summary["prediction_error"] = summary["prediction_bytes"]["peak"] / peak - 1
        speed = summary["measured"].get("tokens_per_s_median")
        if speed and summary.get("peak_tflops"):
            summary["mfu"] = summary["flops_per_token"] * speed / (summary["peak_tflops"] * 1e12 * self.world)
            fpt, recomputed = summary["flops_per_token"], 2 * summary["shape"]["n_params"] * self.cfg["grad_ckpt"]
            summary["hfu"] = summary["mfu"] * ((fpt + recomputed) / fpt)
        if self.rank == 0:
            (self.out / "summary.json").write_text(json.dumps(summary, indent=2))

    def execute(self):
        """Run the setup and the loop, and always write the summary.

        Returns:
            A tuple ``(exit_code, summary)``. The code is 0 for ok, 3 for out of memory
            and 1 for any other error.
        """
        code = EXIT_ERROR
        try:
            with memory_snapshot(self.cfg["mem_snapshot"] and self.device.type == "cuda", self.out):
                self.setup()
                samples = self.cfg["gpu_samples"] and self.device.type == "cuda"
                with torch_profiler(self.cfg["profile"], self.out / "profile") as prof, gpu_sampler(samples, self.out):
                    self.loop(prof)
            self.summary["status"], code = "ok", EXIT_OK
        except Exception as e:
            self.summary["status"] = "error"
            if is_oom(e):
                self.summary["status"], code = "oom", EXIT_OOM
                self.summary["mem_at_oom"] = memory_stats(self.device)
            self.summary["error"] = f"{type(e).__name__}: {e}"[:1000]
            self.summary["traceback"] = traceback.format_exc()
        finally:
            if self.logger:
                self.logger.close()
            self.finish()
            parallel.teardown()
        return code, self.summary


def run(cfg):
    """Check a config and run it.

    Returns:
        A tuple ``(exit_code, summary)``.

    Raises:
        NotImplementedError: If the config asks for an unsupported combination.
        ValueError: If ``profile`` is on with too few steps.
    """
    check_implemented(cfg)
    if cfg["profile"] and cfg["max_steps"] < MIN_STEPS:
        raise ValueError(f"profile=true needs max_steps of at least {MIN_STEPS}")
    return Run(cfg).execute()


def main(argv=None):
    """Read the command line, run the job and print a short summary on rank 0.

    Returns:
        The exit code of the run.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("overrides", nargs="*", help="key=value")
    args = ap.parse_args(argv)
    code, summary = run(load_config(args.config, args.overrides))
    keys = ("status", "phase", "step", "run_dir", "mfu", "error", "measured")
    if os.environ.get("RANK", "0") == "0":
        print(json.dumps({k: summary.get(k) for k in keys}, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
