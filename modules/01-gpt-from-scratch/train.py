"""Module 1: train the character-level GPT on Tiny Shakespeare. Run prepare.py first.

Writes to out/shakespeare_char/ (each run replaces the previous one):
  ckpt.pt        the checkpoint with the lowest validation loss
  log.csv        train/val loss, learning rate and throughput at every evaluation
  samples.jsonl  200 characters after "ROMEO:" at every evaluation, same seed each time
  uv run modules/01-gpt-from-scratch/train.py          # the full run (about an hour on an Apple laptop)
  uv run modules/01-gpt-from-scratch/train.py --tiny   # smoke test: does everything work?
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from gpt import GPT, GPTConfig

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "data" / "shakespeare_char", ROOT / "out" / "shakespeare_char"


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=5000)
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--tiny", action="store_true", help="small model, few steps: check everything works")
    a = p.parse_args()
    if a.tiny:
        a.iters, a.n_layer, a.n_head, a.n_embd, a.block, a.batch, a.eval_every = 300, 2, 2, 64, 64, 32, 100
    return a


def main():
    a = get_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(1337)
    vocab = json.loads((DATA / "meta.json").read_text())["vocab"]
    train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")

    def batch(split):
        d = train if split == "train" else val
        ix = torch.randint(len(d) - a.block - 1, (a.batch,))
        x = torch.stack([torch.from_numpy(d[i:i + a.block].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(d[i + 1:i + 1 + a.block].astype(np.int64)) for i in ix])   # x shifted by one
        return x.to(device), y.to(device)

    cfg = GPTConfig(vocab_size=len(vocab), block_size=a.block, n_layer=a.n_layer, n_head=a.n_head,
                    n_embd=a.n_embd, dropout=a.dropout)
    model = GPT(cfg).to(device)
    print(f"device {device} | {model.n_params():,} parameters | {a.iters} steps of {a.batch} x {a.block} tokens")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.1)
    warmup, min_lr = max(1, a.iters // 50), a.lr / 10

    def lr_at(step):   # linear warmup, then cosine decay to lr/10
        if step < warmup:
            return a.lr * (step + 1) / warmup
        u = (step - warmup) / max(1, a.iters - warmup)
        return min_lr + 0.5 * (a.lr - min_lr) * (1 + math.cos(math.pi * u))

    @torch.no_grad()
    def evaluate(n=50):
        model.eval()
        out = {s: torch.stack([model(*batch(s))[1] for _ in range(n)]).mean().item() for s in ("train", "val")}
        model.train()
        return out

    @torch.no_grad()
    def snapshot(step, ev):   # what the model writes now: same prompt and seed every time, so only the weights differ
        model.eval()
        g = torch.Generator(device=device).manual_seed(42)
        stoi = {c: i for i, c in enumerate(vocab)}
        idx = torch.tensor([[stoi[c] for c in "ROMEO:\n"]], device=device)   # needs these characters in the vocabulary
        text = "".join(vocab[i] for i in model.generate(idx, 200, temperature=0.8, generator=g)[0].tolist())
        samples.write(json.dumps({"step": step, "train": round(ev["train"], 4), "val": round(ev["val"], 4), "text": text}) + "\n"); samples.flush()
        model.train()

    OUT.mkdir(parents=True, exist_ok=True)
    log, samples = open(OUT / "log.csv", "w", newline=""), open(OUT / "samples.jsonl", "w")
    w = csv.writer(log)
    w.writerow(["step", "train", "val", "lr", "tok_per_s"])
    best, t0, tokens = float("inf"), time.time(), 0
    for step in range(a.iters + 1):
        if step % a.eval_every == 0 or step == a.iters:
            ev, dt = evaluate(), time.time() - t0
            tps = tokens / dt if dt else 0
            print(f"step {step:5d} | train {ev['train']:.3f} | val {ev['val']:.3f} | lr {lr_at(step):.2e} | {tps:,.0f} tok/s")
            w.writerow([step, f"{ev['train']:.4f}", f"{ev['val']:.4f}", f"{lr_at(step):.2e}", f"{tps:.0f}"]); log.flush()
            snapshot(step, ev)
            if ev["val"] < best:
                best = ev["val"]
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "vocab": vocab, "step": step, "val": best, "args": vars(a)}, OUT / "ckpt.pt")
            t0, tokens = time.time(), 0
        if step == a.iters:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = batch("train")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()                                          # gradients: how each weight moved the loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # avoid rare huge steps
        opt.step()
        tokens += a.batch * a.block

    log.close()
    samples.close()
    print(f"best val loss {best:.4f} -> {OUT / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
