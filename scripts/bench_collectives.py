import argparse
import csv
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

SIZES_MIB = (1, 4, 16, 64, 256)
FACTOR = {"all_reduce": lambda p: 2 * (p - 1) / p, "all_gather": lambda p: (p - 1) / p, "reduce_scatter": lambda p: (p - 1) / p}


def run(op, numel, device, world):
    if op == "all_reduce":
        x = torch.ones(numel, device=device)
        return lambda: dist.all_reduce(x)
    if op == "all_gather":
        x, out = torch.ones(numel // world, device=device), torch.empty(numel, device=device)
        return lambda: dist.all_gather_into_tensor(out, x)
    x, out = torch.ones(numel, device=device), torch.empty(numel // world, device=device)
    return lambda: dist.reduce_scatter_tensor(out, x)


def measure(op, size_bytes, device, world, repeats):
    call = run(op, size_bytes // 4, device, world)
    for _ in range(3):
        call()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    for _ in range(repeats):
        call()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats


def fit(rows):
    xs, ys = [r["bytes"] for r in rows], [r["seconds"] for r in rows]
    n, mx, my = len(xs), sum(xs) / len(xs), sum(ys) / len(ys)
    beta = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - beta * mx, beta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/collectives.csv")
    ap.add_argument("--ops", default="all_reduce,all_gather,reduce_scatter")
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args(argv)
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if cuda else "gloo")
    world, device = dist.get_world_size(), torch.device("cuda") if cuda else torch.device("cpu")
    rows = []
    for op in args.ops.split(","):
        for mib in SIZES_MIB:
            seconds = measure(op, mib * 2**20, device, world, args.repeats)
            busbw = mib * 2**20 * FACTOR[op](world) / seconds
            rows.append({"op": op, "bytes": mib * 2**20, "seconds": seconds, "bus_gb_per_s": busbw / 1e9})
    if dist.get_rank() == 0:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        for op in args.ops.split(","):
            alpha, beta = fit([r for r in rows if r["op"] == op])
            print(f"{op}: latency {alpha * 1e6:.0f} us, bandwidth {1 / beta / 1e9:.1f} GB/s")
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
