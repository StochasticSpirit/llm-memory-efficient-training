"""Measure time, memory and throughput, and write the per-step log."""

import json
import time
from pathlib import Path

import numpy as np
import torch

MEM_KEYS = ("allocated", "peak_allocated", "reserved", "peak_reserved", "alloc_retries")


def is_cuda(device):
    """Return ``True`` if the device is a CUDA device."""
    return torch.device(device).type == "cuda"


class Timer:
    """A context manager that measures wall time on CPU or GPU.

    On a GPU, it synchronizes before the start and before the end, so the time
    includes all kernels that the block started. The result is in ``seconds``.

    Args:
        device: The device of the work to time.
    """
    def __init__(self, device):
        self.cuda = is_cuda(device)

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.cuda:
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.t0
        return False


def reset_peak(device):
    """Reset the peak memory counters of a CUDA device. On CPU, do nothing."""
    if is_cuda(device):
        torch.cuda.reset_peak_memory_stats(device)


def memory_stats(device):
    """Return the memory counters of a device.

    Returns:
        A dict with ``allocated``, ``peak_allocated``, ``reserved``,
        ``peak_reserved`` (bytes) and ``alloc_retries``. On CPU, all values are ``None``.
    """
    if not is_cuda(device):
        return {k: None for k in MEM_KEYS}
    return {
        "allocated": torch.cuda.memory_allocated(device),
        "peak_allocated": torch.cuda.max_memory_allocated(device),
        "reserved": torch.cuda.memory_reserved(device),
        "peak_reserved": torch.cuda.max_memory_reserved(device),
        "alloc_retries": torch.cuda.memory_stats(device).get("num_alloc_retries", 0),
    }


def flops_per_token(n_params, n_layers, n_heads, head_dim, seq_len):
    """Return the training FLOPs for one token.

    The value is ``6N`` for the matmuls of the forward and backward passes, plus
    ``12 * layers * heads * head_dim * seq_len`` for the attention scores.

    Args:
        n_params: Number of parameters ``N``.
        n_layers: Number of decoder layers.
        n_heads: Number of query heads.
        head_dim: Size of one head.
        seq_len: Sequence length.
    """
    return 6 * n_params + 12 * n_layers * n_heads * head_dim * seq_len


class JsonlLogger:
    """Write one JSON record per line to a file, and flush after each record.

    Args:
        path: Path of the output file. The parent directories are made if necessary.
    """
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open("w")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def log(self, record):
        """Write one record and flush it to the disk."""
        self.f.write(json.dumps(record) + "\n")
        self.f.flush()

    def close(self):
        """Close the file."""
        self.f.close()


def summarize(records, measure_from):
    """Summarize the per-step records of a run.

    The time and throughput use only the steps from ``measure_from``, so the
    warm-up steps are not included. The memory peaks use all steps.

    Args:
        records: The per-step records.
        measure_from: The first step that is measured.

    Returns:
        A dict with the median, IQR and p95 of the step time, the median tokens per
        second, the final loss and the peak memory. It is empty if there are no records.
    """
    if not records:
        return {}
    rows = [r for r in records if r["step"] >= measure_from]
    out = {"steps": len(records), "measured_steps": len(rows), "final_loss": records[-1]["loss"]}

    if rows:
        times = np.array([r["step_time_s"] for r in rows])
        q1, median, q3, p95 = np.percentile(times, [25, 50, 75, 95])
        out["step_time_median_s"] = float(median)
        out["step_time_iqr_s"] = float(q3 - q1)
        out["step_time_p95_s"] = float(p95)
        out["tokens_per_s_median"] = float(np.median([r["tokens_per_s"] for r in rows]))

    mems = [r["mem"] for r in records if r["mem"]["peak_allocated"] is not None]
    if mems:
        out["peak_allocated_bytes"] = max(m["peak_allocated"] for m in mems)
        out["peak_reserved_bytes"] = max(m["peak_reserved"] for m in mems)
        out["alloc_retries"] = max(m["alloc_retries"] for m in mems)
    return out
