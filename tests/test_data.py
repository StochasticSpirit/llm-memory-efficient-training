''' Verify data-loading pipeline against N_TOKENS and SEQ_LEN'''

import json
from itertools import islice

import numpy as np
import pytest
import torch

from membudget.data import batches, load_blocks, read_meta

SEQ_LEN = 16
N_TOKENS = 10 * SEQ_LEN + 5

@pytest.fixture
def stream(tmp_path):
    path = tmp_path / "stream.npy"
    tokens = np.arange(N_TOKENS, dtype=np.uint32)
    np.save(path, tokens)
    return path

# Return the next n items from iterator 'it' list
def take(it, n):
    return list(islice(it, n))

# Slice 165 tokens into (10, 16) and drop 5-token remainder
def test_load_blocks_shape_and_drop(stream):
    blocks = load_blocks(stream, SEQ_LEN)
    assert blocks.shape == (10, SEQ_LEN)
    assert blocks[0, 0] == 0
    assert blocks[-1, -1] == 10 * SEQ_LEN - 1

# Raise ValueError when SEQ_LEN is larger than stream
def test_load_blocks_too_short(stream):
    with pytest.raises(ValueError):
        load_blocks(stream, N_TOKENS + 1)

# Confirm shape, dtype and epoch
def test_batch_shape_and_dtype(stream):
    blocks = load_blocks(stream, SEQ_LEN)
    epoch, batch = next(batches(blocks, micro_batch=3, seed=0))
    assert epoch == 0
    assert batch.shape == (3, SEQ_LEN)
    assert batch.dtype == torch.int64

# Ensure deterministic shuffling across multiple epochs at same seed
def test_same_seed_same_batches(stream):
    blocks = load_blocks(stream, SEQ_LEN)
    a = take(batches(blocks, 2, seed=0), 12)
    b = take(batches(blocks, 2, seed=0), 12)
    assert all(ea == eb and torch.equal(xa, xb) for (ea, xa), (eb, xb) in zip(a, b))

# Confirm different seeds produce different block orderings within first epoch
def test_different_seed_different_batches(stream):
    blocks = load_blocks(stream, SEQ_LEN)
    a = take(batches(blocks, 2, seed=0), 5)
    b = take(batches(blocks, 2, seed=1), 5)
    assert not all(torch.equal(xa, xb) for (_, xa), (_, xb) in zip(a, b))

# Validate sampling w/o replacement. 5 batches of 2 should contain each of the 10 blocks one time.
def test_each_block_once_per_epoch(stream):
    blocks = load_blocks(stream, SEQ_LEN)
    first_tokens = [
        int(row[0])
        for epoch, batch in take(batches(blocks, 2, seed=0), 5)
        for row in batch
    ]
    assert sorted(first_tokens) == [i * SEQ_LEN for i in range(10)]

# Drop partial batch and reshuffle on next epoch
def test_partial_batch_dropped_and_new_order(stream):
    blocks = load_blocks(stream, SEQ_LEN)
    out = take(batches(blocks, 3, seed=0), 6)
    assert [e for e, _ in out] == [0, 0, 0, 1, 1, 1]
    epoch0 = [int(r[0]) for _, b in out[:3] for r in b]
    epoch1 = [int(r[0]) for _, b in out[3:] for r in b]
    assert len(set(epoch0)) == 9
    assert epoch0 != epoch1

# Raise ValueError when micro_batch exceeds total available blocks.
def test_micro_batch_too_large(stream):
    blocks = load_blocks(stream, SEQ_LEN)
    with pytest.raises(ValueError):
        next(batches(blocks, 11, seed=0))

# Confirm that read_metadata() returns None without a.json file and parses metadata once created.
def test_read_meta(stream):
    assert read_meta(stream) is None
    stream.with_suffix(".json").write_text(json.dumps({"n_tokens": N_TOKENS}))
    assert read_meta(stream) == {"n_tokens": N_TOKENS}
