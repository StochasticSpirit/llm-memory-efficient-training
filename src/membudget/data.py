"""Load the packed token stream and give the batches of each step.

The stream is one 1-D array of token IDs. It is cut into blocks of ``seq_len``
tokens. A seeded permutation sets the order of the blocks in each epoch, so all
runs with the same seed see the same blocks in the same order.
"""

import json
from pathlib import Path

import numpy as np
import torch


def load_blocks(path, seq_len):
    """Read a token stream and cut it into blocks of equal length.

    Args:
        path: Path of the ``.npy`` file with the token stream.
        seq_len: Number of tokens in one block.

    Returns:
        A read-only array of shape ``[n_blocks, seq_len]``. The tokens after the
        last full block are not used.

    Raises:
        ValueError: If the stream has fewer tokens than ``seq_len``.
    """
    tokens = np.load(path, mmap_mode="r") # opens a .npy file as a read-only memory-mapped array
    # 1 D uint array of N tokens
    n_blocks = len(tokens) // seq_len
    if n_blocks == 0:
        raise ValueError(f"{path} has {len(tokens)} tokens, fewer than seq_len={seq_len}")
    return tokens[: n_blocks * seq_len].reshape(n_blocks, seq_len) # takes the first K x seq_len tokens and drops the remainder

def batches(blocks, micro_batch, seed):
    """Give batches of blocks in a seeded random order, with no end.

    Each epoch uses a new permutation of all blocks. Each block occurs one time in
    an epoch. The blocks that do not fill the last batch are not used in that epoch.

    Args:
        blocks: Array of shape ``[n_blocks, seq_len]`` from ``load_blocks``.
        micro_batch: Number of blocks in one batch.
        seed: Seed of the random order.

    Yields:
        Tuples ``(epoch, batch)``, where ``batch`` is an ``int64`` tensor of shape
        ``[micro_batch, seq_len]``.

    Raises:
        ValueError: If ``micro_batch`` is less than 1 or more than the number of blocks.
    """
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
    """Read the metadata file that ``prepare_data.py`` writes beside the stream.

    Args:
        path: Path of the ``.npy`` stream. The metadata has the same name with ``.json``.

    Returns:
        The metadata as a dict (with the SHA-256 of the stream), or ``None`` if the file does not exist.
    """
    meta = Path(path).with_suffix(".json")
    return json.loads(meta.read_text()) if meta.exists() else None
