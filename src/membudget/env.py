import importlib.metadata
import platform
import subprocess
from pathlib import Path

import torch
from huggingface_hub import try_to_load_from_cache

PACKAGES = ("torch", "transformers", "datasets", "tokenizers", "safetensors", "numpy", "bitsandbytes")

PEAK_TFLOPS = {
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": {"fp32": 120.0, "bf16": 480.0},
    "NVIDIA L4": {"fp32": 30.3, "bf16": 121.0},
}
DERIVED_PEAKS = {480.0}


def command(args, cwd=None):
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=10, cwd=cwd)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_state(cwd=Path(__file__).parent):
    commit = command(["git", "rev-parse", "HEAD"], cwd)
    status = command(["git", "status", "--porcelain"], cwd)
    return {"git_commit": commit, "git_dirty": None if status is None else bool(status)}


def version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def model_revision(model_name):
    if model_name is None or Path(model_name).exists():
        return None
    path = try_to_load_from_cache(model_name, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


def lookup_peak_tflops(device_name, math_mode):
    return PEAK_TFLOPS.get(device_name, {}).get(math_mode)


def peak_source(peak):
    if peak is None:
        return None
    return "derived" if peak in DERIVED_PEAKS else "datasheet"


def collect():
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: version(p) for p in PACKAGES},
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_name": "cpu",
        **git_state(),
    }
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info["device_name"] = props.name
        info["total_memory_bytes"] = props.total_memory
        info["compute_capability"] = f"{props.major}.{props.minor}"
        info["driver"] = (command(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]) or "").split("\n")[0] or None
        info["device_count"] = torch.cuda.device_count()
    return info
