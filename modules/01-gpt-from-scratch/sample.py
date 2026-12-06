"""Module 1: generate text from the best checkpoint that train.py saved.

  uv run modules/01-gpt-from-scratch/sample.py --start "ROMEO:" --temperature 1.3 --top_k 10
"""

import argparse
from pathlib import Path

import torch

from gpt import GPT, GPTConfig

CKPT = Path(__file__).resolve().parents[2] / "out" / "shakespeare_char" / "ckpt.pt"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="\n")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--ckpt", type=Path, default=CKPT, help="e.g. out/baseline/ckpt.pt")
    a = p.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=device)
    model = GPT(GPTConfig(**ck["cfg"])).to(device).eval()
    model.load_state_dict(ck["model"])
    stoi = {c: i for i, c in enumerate(ck["vocab"])}
    torch.manual_seed(a.seed)
    idx = torch.tensor([[stoi[c] for c in a.start]], device=device)
    out = model.generate(idx, a.tokens, temperature=a.temperature, top_k=a.top_k)[0].tolist()
    print(f"[checkpoint from step {ck['step']}, val loss {ck['val']:.3f}]\n")
    print("".join(ck["vocab"][i] for i in out))


if __name__ == "__main__":
    main()
