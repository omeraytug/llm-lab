"""Module 1: compare training runs side by side (the experiments in the guide).

Reads every out/<run>/ folder that has a log.csv and a ckpt.pt and prints one row per run:
the settings that differ from the defaults, the best validation loss and where it happened,
the final losses (the gap shows overfitting), speed and training time.

  uv run modules/01-gpt-from-scratch/compare_runs.py                 # all runs in out/
  uv run modules/01-gpt-from-scratch/compare_runs.py baseline exp-*  # only these
"""

import argparse
import csv
import fnmatch
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parents[2] / "out"
DEFAULTS = {"iters": 5000, "n_layer": 6, "n_head": 6, "n_embd": 384, "block": 256, "batch": 64, "lr": 1e-3, "dropout": 0.2}


def summarize(run: Path):
    rows = list(csv.DictReader((run / "log.csv").read_text().splitlines()))
    if not rows:
        return None
    ck = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=True)
    a = ck["args"]
    changed = [f"{k}={a[k]}" for k, v in DEFAULTS.items() if a.get(k) != v]
    if a.get("tiny"):
        changed = ["--tiny"]
    # same count as GPT.n_params(): the tied head is the token embedding, the position table and the causal masks are left out
    n_params = sum(t.numel() for k, t in ck["model"].items()
                   if k not in ("pos_emb.weight", "head.weight") and not k.endswith(".mask"))
    step_tokens = a["eval_every"] * a["batch"] * a["block"]
    seconds = sum(step_tokens / float(r["tok_per_s"]) for r in rows[1:] if float(r["tok_per_s"]) > 0)
    last = rows[-1]
    return {
        "run": run.name,
        "settings": " ".join(changed) or "(defaults)",
        "params": f"{n_params / 1e6:.2f}M",
        "best val": f"{ck['val']:.4f}",
        "@ step": str(ck["step"]),
        "last step": last["step"],
        "final train": f"{float(last['train']):.4f}",
        "final val": f"{float(last['val']):.4f}",
        "gap": f"{float(last['val']) - float(last['train']):.3f}",
        "tok/s": f"{sum(float(r['tok_per_s']) for r in rows[1:]) / max(1, len(rows) - 1):,.0f}",
        "train time": f"{seconds / 60:.0f} min",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", help="folder names in out/ (wildcards allowed); default: all")
    a = p.parse_args()
    folders = sorted(d for d in OUT.iterdir() if (d / "log.csv").exists() and (d / "ckpt.pt").exists()) if OUT.exists() else []
    if a.runs:
        folders = [d for d in folders if any(fnmatch.fnmatch(d.name, pat) for pat in a.runs)]
    table = [s for s in map(summarize, folders) if s]
    if not table:
        print(f"no runs with log.csv and ckpt.pt in {OUT}")
        return
    cols = list(table[0])
    width = {c: max(len(c), *(len(r[c]) for r in table)) for c in cols}
    print("  ".join(c.ljust(width[c]) for c in cols))
    print("  ".join("-" * width[c] for c in cols))
    for r in table:
        print("  ".join(r[c].ljust(width[c]) for c in cols))


if __name__ == "__main__":
    main()
