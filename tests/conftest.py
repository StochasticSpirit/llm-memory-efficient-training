from pathlib import Path

import numpy as np
import pytest

from membudget.train import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tiny_cfg(tmp_path):
    data = tmp_path / "tiny.npy"
    np.save(data, np.random.default_rng(0).integers(0, 512, size=64 * 64, dtype=np.uint32))
    overrides = [f"data_path={data}", f"out_dir={tmp_path / 'runs'}", "run_name=r"]
    return load_config(ROOT / "configs" / "tiny_cpu.yaml", overrides)
