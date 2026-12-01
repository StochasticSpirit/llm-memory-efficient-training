import json
import shutil
import sys
from pathlib import Path

import torch

from membudget import env

MIN_FREE_GB = 20


def find_problems(info, free_gb, nsys):
    problems, notes = [], []
    if not info["cuda_available"]:
        problems.append("no CUDA device")
    else:
        major = int(info["compute_capability"].split(".")[0])
        if major < 8:
            problems.append(f"compute capability {info['compute_capability']} is less than 8.0: no bf16")
        if env.lookup_peak_tflops(info["device_name"], "fp32") is None:
            problems.append(f"{info['device_name']} is not in PEAK_TFLOPS: no MFU")
        if not nsys:
            notes.append("nsys not found: needed only for the T5 timelines")
    if info["packages"]["bitsandbytes"] is None:
        problems.append("bitsandbytes is not installed: needed for T4")
    if info["git_dirty"] is not False:
        problems.append("the repo has uncommitted changes, or git is not available")
    if free_gb < MIN_FREE_GB:
        problems.append(f"only {free_gb:.0f} GB of free disk, {MIN_FREE_GB} GB needed")
    return problems, notes


def matmul_error(device):
    a = torch.randn(1024, 1024, device=device)
    exact = a.double() @ a.double()
    return {
        str(dtype): float((a.to(dtype) @ a.to(dtype) - exact).norm() / exact.norm())
        for dtype in (torch.float32, torch.bfloat16)
    }


def main():
    info = env.collect()
    print(json.dumps(info, indent=2))
    problems, notes = find_problems(info, shutil.disk_usage(Path.home()).free / 1e9, shutil.which("nsys"))
    if info["cuda_available"]:
        print("matmul relative error:", matmul_error("cuda"))
    for note in notes:
        print("note:", note)
    for problem in problems:
        print("PROBLEM:", problem)
    print("all checks passed" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
