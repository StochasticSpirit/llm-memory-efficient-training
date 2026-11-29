import json
import time
from pathlib import Path

import numpy as np
import torch

MEM_KEYS = ("allocated", "peak_allocated", "reserved", "peak_reserved", "alloc_retries")


def is_cuda(device):
    return torch.device(device).type == "cuda"


class Timer:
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
    if is_cuda(device):
        torch.cuda.reset_peak_memory_stats(device)


def memory_stats(device):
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
    return 6 * n_params + 12 * n_layers * n_heads * head_dim * seq_len


class JsonlLogger:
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
        self.f.write(json.dumps(record) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def summarize(records, measure_from):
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
