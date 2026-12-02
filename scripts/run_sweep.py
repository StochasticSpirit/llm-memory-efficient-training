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
    cmd = [sys.executable, "-m", "membudget.train", "--config", sweep["base"]]
    if point.get("nproc", 1) > 1:
        cmd[1:3] = ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={point['nproc']}", "-m", "membudget.train"]
    cmd += [f"{k}={json.dumps(v)}" for k, v in point.items() if k not in ("name", "line", "nproc")]
    return cmd + [f"run_name={point['name']}", f"out_dir={out_dir}"]


def run_point(sweep, point, out_dir, timeout):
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
    path = run_dir / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    if summary.get("status") in ("ok", "oom"):
        return summary
    if run_dir.exists():
        run_dir.rename(f"{run_dir}.failed-{time.time_ns()}")
    return None


def to_row(point, summary):
    merged = {**summary, **summary.get("measured", {}), **point}
    return {c: merged.get(c) for c in COLUMNS}


def write_rows(rows, path):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def describe(name, summary):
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
