import json
from pathlib import Path

import numpy as np
import torch


def load_blocks(path, seq_len):
    tokens = np.load(path, mmap_mode="r") # opens a .npy file as a read-only memory-mapped array
    # 1 D uint array of N tokens
    n_blocks = len(tokens) // seq_len
    if n_blocks == 0:
        raise ValueError(f"{path} has {len(tokens)} tokens, fewer than seq_len={seq_len}")
    return tokens[: n_blocks * seq_len].reshape(n_blocks, seq_len) # takes the first K x seq_len tokens and drops the remainder

def batches(blocks, micro_batch, seed):
    if not 1 <= micro_batch <= len(blocks):
        raise ValueError(f"micro_batch={micro_batch} must be between 1 and {len(blocks)} blocks")
    rng = np.random.default_rng(seed)
    epoch = 0
    while True:
        order = rng.permutation(len(blocks))
        for start in range(0, len(order) - micro_batch + 1, micro_batch):
            idx = np.sort(order[start : start + micro_batch])
            yield epoch, torch.from_numpy(blocks[idx].astype(np.int64))
        epoch += 1


def read_meta(path):
    meta = Path(path).with_suffix(".json")
    return json.loads(meta.read_text()) if meta.exists() else None
