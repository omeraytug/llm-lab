"""Module 1: download Tiny Shakespeare and turn it into token ids.

Writes data/shakespeare_char/: train.bin and val.bin (uint16 ids, 90/10 split) and meta.json (the vocabulary).
If data/shakespeare_char/input.txt already exists (your own text, for example), it is used instead.
Source: the file Andrej Karpathy assembled for char-rnn (2015).
"""

import json
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "shakespeare_char"
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src = OUT / "input.txt"
    if not src.exists():
        print(f"downloading Tiny Shakespeare -> {src}")
        urllib.request.urlretrieve(URL, src)
    text = src.read_text(encoding="utf-8")
    print(f"{len(text):,} characters")

    # the tokenizer: every distinct character gets an id. Real LLMs use subword tokenizers (BPE, see module 3),
    # which give shorter sequences, but the model does not care what a token is.
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    print(f"vocabulary: {len(chars)} characters: {''.join(chars)!r}")

    ids = np.array([stoi[c] for c in text], dtype=np.uint16)
    n = int(0.9 * len(ids))
    ids[:n].tofile(OUT / "train.bin")
    ids[n:].tofile(OUT / "val.bin")
    (OUT / "meta.json").write_text(json.dumps({"vocab": chars}, ensure_ascii=False))
    print(f"train {n:,} tokens, val {len(ids) - n:,} tokens -> {OUT}")


if __name__ == "__main__":
    main()
