"""Record the software, the hardware and the git state of a run.

Each run writes this record to ``env.json``. The peak TFLOP/s values give the
denominator of the MFU.
"""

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
    """Run a short shell command and return its output.

    Args:
        args: The command and its arguments, as a list.
        cwd: Directory in which the command runs.

    Returns:
        The standard output without leading and trailing spaces, or ``None`` if the
        command fails, does not exist or takes more than 10 seconds.
    """
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=10, cwd=cwd)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_state(cwd=Path(__file__).parent):
    """Return the git commit and whether the working tree has uncommitted changes.

    Args:
        cwd: A directory inside the repository.

    Returns:
        A dict with ``git_commit`` (the full hash, or ``None``) and ``git_dirty``
        (``True``, ``False``, or ``None`` if git is not available).
    """
    commit = command(["git", "rev-parse", "HEAD"], cwd)
    status = command(["git", "status", "--porcelain"], cwd)
    return {"git_commit": commit, "git_dirty": None if status is None else bool(status)}


def version(package):
    """Return the installed version of a package, or ``None`` if it is not installed."""
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def model_revision(model_name):
    """Return the revision of a Hugging Face model in the local download cache.

    Args:
        model_name: A Hub name such as ``Qwen/Qwen3-0.6B``.

    Returns:
        The commit hash of the cached snapshot, or ``None`` for a local path, an
        empty name or a model that is not in the cache.
    """
    if model_name is None or Path(model_name).exists():
        return None
    path = try_to_load_from_cache(model_name, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


def lookup_peak_tflops(device_name, math_mode):
    """Return the dense peak TFLOP/s of a GPU for one math mode.

    Args:
        device_name: The exact name that ``torch.cuda.get_device_properties`` gives.
        math_mode: ``"fp32"`` or ``"bf16"``.

    Returns:
        The peak value, or ``None`` if the GPU or the mode is not in ``PEAK_TFLOPS``.
        The match is exact, so a similar name (for example L40S for L4) does not match.
    """
    return PEAK_TFLOPS.get(device_name, {}).get(math_mode)


def peak_source(peak):
    """Return where a peak value comes from: ``"datasheet"``, ``"derived"`` or ``None``."""
    if peak is None:
        return None
    return "derived" if peak in DERIVED_PEAKS else "datasheet"


def collect():
    """Collect the environment of the current process.

    Returns:
        A dict with the Python and package versions, the platform, the git state
        and, if CUDA is available, the GPU name, memory, compute capability, driver
        and number of GPUs.
    """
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
