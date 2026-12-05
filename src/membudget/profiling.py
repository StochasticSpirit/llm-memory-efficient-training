"""Tools that show where the time and the memory of a step go.

* ``torch_profiler``: a Chrome trace and a kernel table for a few steps.
* ``nvtx_range`` and ``phase_range``: named ranges for Nsight Systems and the profiler.
* ``gpu_sampler``: GPU use, power and memory from ``nvidia-smi`` every 100 ms.
* ``memory_snapshot``: every allocation of the run, and a report of the blocks at the peak.
"""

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
    """Sum the time of each GPU kernel in a Chrome trace.

    Args:
        trace_path: Path of the trace JSON file.

    Returns:
        A list of dicts with ``name``, ``count`` and ``total_us``, the longest first.
    """
    table = defaultdict(lambda: {"count": 0, "total_us": 0.0})
    for event in json.loads(Path(trace_path).read_text())["traceEvents"]:
        if event.get("cat") == "kernel":
            table[event["name"]]["count"] += 1
            table[event["name"]]["total_us"] += event["dur"]
    return sorted(({"name": k, **v} for k, v in table.items()), key=lambda r: -r["total_us"])


@contextlib.contextmanager
def torch_profiler(enabled, out_dir):
    """Profile a few steps with the PyTorch profiler, if ``enabled``.

    The schedule skips one step, warms up for one step and records three steps.
    At the end it writes the trace, an operator table and a kernel table to ``out_dir``.

    Args:
        enabled: ``False`` to do nothing.
        out_dir: Directory for the output files.

    Yields:
        The profiler, or ``None``. Call ``prof.step()`` after each training step.
    """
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
    """Return a profiler range named ``phase_<name>`` if ``enabled``, else an empty context."""
    return record_function(f"phase_{name}") if enabled else contextlib.nullcontext()


def nvtx_range(enabled, name):
    """Return an NVTX range for Nsight Systems if ``enabled``, else an empty context."""
    return torch.cuda.nvtx.range(name) if enabled else contextlib.nullcontext()


SAMPLE_FIELDS = "timestamp,utilization.gpu,utilization.memory,power.draw,memory.used,clocks.sm"


@contextlib.contextmanager
def gpu_sampler(enabled, out_dir, interval_ms=100):
    """Sample the GPU with ``nvidia-smi`` every ``interval_ms`` while the block runs.

    The samples go to ``gpu_samples.csv`` in ``out_dir``.

    Args:
        enabled: ``False`` to do nothing.
        out_dir: Directory for the CSV file.
        interval_ms: Time between two samples.
    """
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
    """Return the first code line of a stack that is in ``transformers`` or ``membudget``.

    Args:
        frames: The stack frames of one allocation from a memory snapshot.

    Returns:
        A short ``file:line function`` text, or ``"unknown"``.
    """
    for frame in frames:
        if "transformers" in frame["filename"] or "membudget" in frame["filename"]:
            return f"{Path(frame['filename']).name}:{frame['line']} {frame['name']}"
    return "unknown"


def blocks_at_peak(events):
    """Replay the allocation events and find the blocks that are alive at the peak.

    Args:
        events: The device trace of a memory snapshot.

    Returns:
        A tuple ``(peak_bytes, blocks)``. ``blocks`` are the allocation events that
        are alive at the first moment of the peak.
    """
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
    """Group the blocks at the peak by code line.

    Args:
        events: The device trace of a memory snapshot.
        rows: The number of rows to keep in each list.

    Returns:
        A dict with the peak bytes, the bytes for each code line and the largest blocks.
    """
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
    """Record all CUDA allocations while the block runs, if ``enabled``.

    At the end it writes ``memory_snapshot.pickle`` (for pytorch.org/memory_viz)
    and ``memory_peak.json`` (from ``peak_report``) to ``out_dir``.

    Args:
        enabled: ``False`` to do nothing.
        out_dir: Directory for the output files.
    """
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
