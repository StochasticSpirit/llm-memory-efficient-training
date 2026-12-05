r"""Make the GSM8K token stream for the training runs.

Each example becomes ``Question: ...\nAnswer: ...`` plus the end-of-sequence
token. All examples go into one stream of ``uint32`` token IDs. The script also
writes a ``.json`` file with the counts and the SHA-256 of the stream.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    """Tokenize the dataset and write the stream and its metadata."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--dataset", default="openai/gsm8k")
    ap.add_argument("--subset", default="main")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="data/gsm8k_qwen3.npy")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ds = load_dataset(args.dataset, args.subset, split=args.split)
    eos = tok.eos_token_id

    stream = []
    for row in ds:
        text = f"Question: {row['question']}\nAnswer: {row['answer']}"
        stream.extend(tok(text, add_special_tokens=False)["input_ids"])
        stream.append(eos)
    arr = np.asarray(stream, dtype=np.uint32)

    # Write the .npy file and the .json metadata
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr)
    meta = {
        "tokenizer": args.tokenizer,
        "dataset": args.dataset,
        "subset": args.subset,
        "split": args.split,
        "n_examples": len(ds),
        "n_tokens": int(arr.size),
        "max_token_id": int(arr.max()),
        "vocab_size": len(tok), # number of items in tokenizer - smaller than 151,936
        "eos_token_id": eos,
        "sha256": hashlib.sha256(arr.tobytes()).hexdigest(), # raw bytes of the stream
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
