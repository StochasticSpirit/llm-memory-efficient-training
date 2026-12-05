"""Run a list of training jobs one after the other, and collect the results.

Usage::

    python scripts/run_sweep.py configs/m4_memory.yaml --max-minutes 60

Each job runs in its own process, so an out-of-memory error stops only that
job. A job that finished before is not run again. After an OOM, the larger
points of the same line are skipped. The results go to ``results.csv``.
"""

import argparse
import csv
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from membudget.env import git_state

COLUMNS = ("name", "model_name", "seq_len", "micro_batch", "status", "phase", "step", "peak_allocated_bytes",
           "peak_reserved_bytes", "step_time_median_s", "tokens_per_s_median", "mfu", "error")


def expand(sweep):
    """Expand a sweep file into a list of jobs.

    ``grids`` give all combinations of their values, ordered by batch size.
    ``runs`` give single jobs, with ``common`` keys and ``repeats`` copies.

    Returns:
        A list of dicts. Each has the config keys, a ``name`` and a ``line``.
    """
    points = []
    for grid in sweep.get("grids", []):
        for values in itertools.product(*grid.values()):
            point = dict(zip(grid, values))
            model = point["model_name"].split("/")[-1]
            point["name"] = f"{model}_s{point['seq_len']}_b{point['micro_batch']}"
            point["line"] = (point["model_name"], point["seq_len"])
            points.append(point)
    points.sort(key=lambda p: p["micro_batch"])
    for repeat in range(1, sweep.get("repeats", 1) + 1):
        for run in sweep.get("runs", []):
            points.append({**sweep.get("common", {}), **run, "name": f"{run['name']}_r{repeat}",
                           "line": f"{run['name']}_r{repeat}"})
    return points


def command(sweep, point, out_dir):
    """Return the command line for one job. A job with ``nproc`` above 1 runs under ``torch.distributed.run``."""
    cmd = [sys.executable, "-m", "membudget.train", "--config", sweep["base"]]
    if point.get("nproc", 1) > 1:
        cmd[1:3] = ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={point['nproc']}", "-m", "membudget.train"]
    cmd += [f"{k}={json.dumps(v)}" for k, v in point.items() if k not in ("name", "line", "nproc")]
    return cmd + [f"run_name={point['name']}", f"out_dir={out_dir}"]


def run_point(sweep, point, out_dir, timeout):
    """Run one job and return its summary.

    Args:
        sweep: The sweep dict.
        point: The job.
        out_dir: The sweep directory.
        timeout: The time limit in seconds.

    Returns:
        The summary from ``summary.json``, or a summary with status ``timeout`` or ``crash``.
    """
    log = out_dir / f"{point['name']}.log"
    try:
        with log.open("w") as f:
            code = subprocess.run(command(sweep, point, out_dir), stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "error": f"more than {timeout} s"}
    path = out_dir / point["name"] / "summary.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"status": "crash", "error": f"exit code {code}, no summary.json; see {log}"}


def finished(run_dir):
    """Return the summary of a job that finished before, or ``None``.

    A directory from a job that did not finish is renamed, so the job can run again.
    """
    path = run_dir / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    if summary.get("status") in ("ok", "oom"):
        return summary
    if run_dir.exists():
        run_dir.rename(f"{run_dir}.failed-{time.time_ns()}")
    return None


def to_row(point, summary):
    """Return one CSV row for a job from its summary."""
    merged = {**summary, **summary.get("measured", {}), **point}
    return {c: merged.get(c) for c in COLUMNS}


def write_rows(rows, path):
    """Write all rows to a CSV file."""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def describe(name, summary):
    """Return one line of text with the status, peak, prediction error, step time and throughput of a job."""
    m, text = summary.get("measured") or {}, f"{name:28s} {summary['status']}"
    if summary["status"] != "ok":
        return f"{text} {summary.get('phase') or ''} {(summary.get('error') or '')[:80]}".rstrip()
    parts = []
    if m.get("peak_allocated_bytes"):
        parts.append(f"peak {m['peak_allocated_bytes'] / 2**30:6.2f} GiB")
    if summary.get("prediction_error") is not None:
        parts.append(f"prediction {100 * summary['prediction_error']:+5.2f}%")
    if m.get("step_time_median_s"):
        parts.append(f"step {1e3 * m['step_time_median_s']:7.1f} ms")
        parts.append(f"{m['tokens_per_s_median']:8.0f} tokens/s")
    return " | ".join([text, *parts])


def run_sweep(sweep, out_dir, max_minutes, max_point_minutes=20, run_one=run_point):
    """Run all jobs of a sweep within a time limit.

    Args:
        sweep: The sweep dict.
        out_dir: The sweep directory.
        max_minutes: The time limit of the whole sweep.
        max_point_minutes: The time limit of one job.
        run_one: The function that runs one job (a test can replace it).

    Returns:
        A tuple ``(rows, complete)``. ``complete`` is ``False`` if a job crashed or
        timed out, or if the sweep stopped after two failures.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    start, rows, oom, failures = time.monotonic(), [], set(), 0
    for point in expand(sweep):
        line = point["line"]
        done = None if line in oom else finished(out_dir / point["name"])
        if line in oom:
            summary = {"status": "skipped_after_oom"}
        elif done:
            summary = done
        else:
            left = max_minutes * 60 - (time.monotonic() - start)
            if left <= 0:
                print("time limit reached")
                return rows, False
            summary = run_one(sweep, point, out_dir, min(left, max_point_minutes * 60))
            failures = failures + 1 if summary["status"] in ("error", "crash", "timeout") else 0
        if summary["status"] == "oom":
            oom.add(line)
        rows.append(to_row(point, summary))
        write_rows(rows, out_dir / "results.csv")
        print(describe(point["name"], summary), flush=True)
        if failures == 2:
            print("two failures with no successful run between them: stop")
            return rows, False
    return rows, not any(r["status"] in ("error", "crash", "timeout") for r in rows)


def main(argv=None):
    """Read the command line and run the sweep, or print the commands with ``--dry-run``.

    Returns:
        0 if all jobs finished, else 1.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-minutes", type=float, default=180)
    ap.add_argument("--max-point-minutes", type=float, default=20)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    sweep = yaml.safe_load(Path(args.sweep).read_text())
    out_dir = Path(args.out or f"runs/{sweep['name']}")
    if args.dry_run:
        for point in expand(sweep):
            print(" ".join(command(sweep, point, out_dir)))
        print(len(expand(sweep)), "points")
        return 0
    if git_state()["git_dirty"] is not False and not args.allow_dirty:
        print("the repo has uncommitted changes: commit first")
        return 1
    _, complete = run_sweep(sweep, out_dir, args.max_minutes, args.max_point_minutes)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
