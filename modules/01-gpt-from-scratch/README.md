# Module 1 · A GPT from scratch

A 10.65M-parameter character-level GPT trained on Tiny Shakespeare.
`guide-gpt-from-scratch-v1.html` at the repo root explains every line.

Run from the repo root:

```sh
uv run modules/01-gpt-from-scratch/prepare.py         # download Tiny Shakespeare, write data/shakespeare_char/
uv run modules/01-gpt-from-scratch/train.py --tiny    # smoke test, about 15 s
uv run modules/01-gpt-from-scratch/train.py           # the full run: 5,000 steps, about an hour on an Apple laptop
uv run modules/01-gpt-from-scratch/sample.py --start "ROMEO:" --temperature 0.8
```

Tests and lint (CI runs the same on every push and pull request):

```sh
uv run pytest        # ~3 s, offline: a small built-in corpus instead of the download
uv run ruff check .
```

`tests/test_guide_line_numbers.py` fails if a change shifts the lines the guide refers to by number.

Each training run writes to `out/shakespeare_char/` (`ckpt.pt`, `log.csv`, `samples.jsonl`) and replaces the
previous run, so copy that folder before starting an experiment.

| File | What it does |
|---|---|
| `prepare.py` | downloads the text, builds the 65-character vocabulary, writes the 90/10 train/val split as uint16 |
| `gpt.py` | the model: embeddings, 6 blocks of causal self-attention + MLP, tied output head, `generate()` |
| `train.py` | AdamW with warmup and cosine decay, evaluation every 250 steps, keeps the best checkpoint |
| `sample.py` | loads the checkpoint and generates text with temperature and top-k; `--ckpt out/<name>/ckpt.pt` picks another run |
| `compare_runs.py` | not in the guide: compares the runs in `out/` side by side, for the experiments |

The code was rebuilt from the guide's listings, which carry the original line numbers, so the guide's
"line N" references point at the right lines. The parts the guide doesn't show (imports, paths, model
setup, the `snapshot()` sampler) were filled in from its descriptions.

## Results

The full run reproduces the guide's run to within about 0.002 at every logged step:

| | Guide (M3 Pro) | MacBook Air M4 (8-core GPU, 16 GB) |
|---|---|---|
| Best val loss | 1.4589 at step 1,500 | 1.4594 at step 1,500 |
| Final train / val (step 5,000) | 0.6338 / 1.6885 | 0.6335 / 1.6884 |
| Speed | ~24,300 tok/s | ~12,000 tok/s (9.5k–14.8k; the fanless Air throttles) |
| Training time | ~56 min | ~116 min (about 2 h with evaluations) |

## Experiments

The guide's six experiments, run from the repo root. Every run overwrites `out/shakespeare_char/`, so keep the
main run in `out/baseline/` and copy each experiment to its own folder when it finishes. Times are for the M4 Air.

| # | Run | Command | Time | Best val | Notes |
|---|---|---|---|---|---|
| 1 | Temperature | `sample.py --temperature 0.3 / 0.8 / 1.3 --top_k 10` | seconds | n/a | |
| 2a | 2 layers | `train.py --n_layer 2` | ~45 min | | |
| 2b | 8 layers | `train.py --n_layer 8` | ~2 h 45 | | |
| 3 | Context 32 | `train.py --block 32` | ~20 min | | |
| 4 | No dropout, 10k steps | `train.py --dropout 0 --iters 10000` | ~4 h | | |
| 5a | lr 1e-2 | `train.py --lr 1e-2` | ~2 h | | |
| 5b | lr 1e-4 | `train.py --lr 1e-4` | ~2 h | | |
| 6 | Your own text | see the guide | depends on size | | |

`uv run modules/01-gpt-from-scratch/compare_runs.py` prints every run in `out/` side by side: settings, best val
loss and its step, final train/val and the gap between them, speed and training time.
