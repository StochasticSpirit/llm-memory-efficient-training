import contextlib
import json
import pickle
import subprocess
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

WAIT, WARMUP, ACTIVE = 1, 1, 3
MIN_STEPS = WAIT + WARMUP + ACTIVE
TRACE = "trace.pt.trace.json"


def kernel_table(trace_path):
    table = defaultdict(lambda: {"count": 0, "total_us": 0.0})
    for event in json.loads(Path(trace_path).read_text())["traceEvents"]:
        if event.get("cat") == "kernel":
            table[event["name"]]["count"] += 1
            table[event["name"]]["total_us"] += event["dur"]
    return sorted(({"name": k, **v} for k, v in table.items()), key=lambda r: -r["total_us"])


@contextlib.contextmanager
def torch_profiler(enabled, out_dir):
    if not enabled:
        yield None
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    def save(prof):
        prof.export_chrome_trace(str(out_dir / TRACE))
        sort_by = "self_device_time_total" if torch.cuda.is_available() else "self_cpu_time_total"
        (out_dir / "op_table.txt").write_text(prof.key_averages().table(sort_by=sort_by, row_limit=40))
        (out_dir / "kernels.json").write_text(json.dumps(kernel_table(out_dir / TRACE), indent=2))

    plan = schedule(wait=WAIT, warmup=WARMUP, active=ACTIVE, repeat=1)
    with profile(activities=activities, schedule=plan, on_trace_ready=save) as prof:
        yield prof


def phase_range(enabled, name):
    return record_function(f"phase_{name}") if enabled else contextlib.nullcontext()


def nvtx_range(enabled, name):
    return torch.cuda.nvtx.range(name) if enabled else contextlib.nullcontext()


SAMPLE_FIELDS = "timestamp,utilization.gpu,utilization.memory,power.draw,memory.used,clocks.sm"


@contextlib.contextmanager
def gpu_sampler(enabled, out_dir, interval_ms=100):
    if not enabled:
        yield
        return
    args = ["nvidia-smi", f"--query-gpu={SAMPLE_FIELDS}", "--format=csv,nounits", f"--loop-ms={interval_ms}"]
    with (Path(out_dir) / "gpu_samples.csv").open("w") as f:
        process = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT)
        try:
            yield
        finally:
            process.terminate()
            process.wait(timeout=10)


def site(frames):
    for frame in frames:
        if "transformers" in frame["filename"] or "membudget" in frame["filename"]:
            return f"{Path(frame['filename']).name}:{frame['line']} {frame['name']}"
    return "unknown"


def blocks_at_peak(events):
    live, total, peak, at_peak = {}, 0, 0, {}
    for event in events:
        if event["action"] == "alloc":
            live[event["addr"]] = event
            total += event["size"]
            if total > peak:
                peak, at_peak = total, None
        elif event["action"] == "free_completed" and event["addr"] in live:
            if at_peak is None:
                at_peak = dict(live)
            total -= live.pop(event["addr"])["size"]
    if at_peak is None:
        at_peak = dict(live)
    return peak, list(at_peak.values())


def peak_report(events, rows=40):
    peak, blocks = blocks_at_peak(events)
    sites = defaultdict(lambda: {"bytes": 0, "blocks": 0, "largest": 0})
    for block in blocks:
        row = sites[site(block.get("frames", []))]
        row["bytes"] += block["size"]
        row["blocks"] += 1
        row["largest"] = max(row["largest"], block["size"])
    ranked = sorted(({"site": k, **v} for k, v in sites.items()), key=lambda r: -r["bytes"])
    largest = sorted(blocks, key=lambda b: -b["size"])[:rows]
    return {
        "peak_bytes": peak,
        "by_site": ranked[:rows],
        "largest_blocks": [{"bytes": b["size"], "site": site(b.get("frames", []))} for b in largest],
    }


@contextlib.contextmanager
def memory_snapshot(enabled, out_dir):
    if not enabled:
        yield
        return
    out_dir = Path(out_dir)
    torch.cuda.memory._record_memory_history(stacks="python")
    try:
        yield
    finally:
        torch.cuda.memory._dump_snapshot(str(out_dir / "memory_snapshot.pickle"))
        torch.cuda.memory._record_memory_history(enabled=None)
        try:
            snapshot = pickle.loads((out_dir / "memory_snapshot.pickle").read_bytes())
            report = peak_report(snapshot["device_traces"][torch.cuda.current_device()])
        except Exception as e:
            report = {"error": f"{type(e).__name__}: {e}"}
        (out_dir / "memory_peak.json").write_text(json.dumps(report, indent=2))
