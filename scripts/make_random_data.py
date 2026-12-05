"""Write a small random token stream for the CPU tests."""

import argparse
from pathlib import Path

import numpy as np


def main():
    """Write ``--n-tokens`` random token IDs below ``--vocab`` to ``--out``."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--n-tokens", type=int, default=64 * 256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/tiny_random.npy")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, rng.integers(0, args.vocab, size=args.n_tokens, dtype=np.uint32))
    print(out)


if __name__ == "__main__":
    main()
