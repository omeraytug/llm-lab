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

The full run reproduces the guide's run. The M4 Air matches it to within about 0.002 at every logged step. The
RTX 4080 SUPER peaks at the same step within 0.004 and ends within 0.02: the weights and batches come from the
seeded CPU generator on both, but dropout masks come from the GPU's own generator, which differs between CUDA and
Apple's MPS.

| | Guide (M3 Pro) | MacBook Air M4 (8-core GPU, 16 GB) | Linux PC, RTX 4080 SUPER (16 GB) |
|---|---|---|---|
| Best val loss | 1.4589 at step 1,500 | 1.4594 at step 1,500 | 1.4625 at step 1,500 |
| Final train / val (step 5,000) | 0.6338 / 1.6885 | 0.6335 / 1.6884 | 0.6432 / 1.6734 |
| Speed | ~24,300 tok/s | ~12,000 tok/s (9.5k–14.8k; the fanless Air throttles) | ~82,000 tok/s (78k–87k) |
| Training time | ~56 min | ~116 min (about 2 h with evaluations) | ~17 min |

## Experiments

The guide's six experiments, run from the repo root. Every run overwrites `out/shakespeare_char/`, so keep the
main run in `out/baseline/` and copy each experiment to its own folder when it finishes (`NEXT_STEPS.md` has a
script that chains them). The runs were done on the RTX 4080 SUPER; the M4 Air times are estimates.

| # | Run | Command | Time (M4 Air) | Time (4080 SUPER) | Best val (step) | Notes |
|---|---|---|---|---|---|---|
| 0 | Baseline | `train.py` | ~2 h | 17 min | 1.4625 (1,500) | final train/val gap 1.03 |
| 1 | Temperature | `sample.py --temperature 0.3 / 0.8 / 1.3 --top_k 10` | seconds | seconds | n/a | 0.3 loops on a few phrases and one speaker; 0.8 varied, real words; 1.3 invents words ("Jnqueen", "innotherity") and breaks speaker labels; top-k 10 repairs most of them |
| 2a | 2 layers | `train.py --n_layer 2` | ~45 min | 5 min | 1.4851 (4,750) | 3.57M params, 3× faster. Only 0.023 behind 6 layers and still improving at the end; final gap 0.39 |
| 2b | 8 layers | `train.py --n_layer 8` | ~2 h 45 | 21 min | 1.4609 (1,500) | 14.19M params. Same best as 6 layers (the difference is noise); overfits hardest, final gap 1.46 |
| 3 | Context 32 | `train.py --block 32` | ~20 min | 2 min | 1.5523 (5,000) | 8× fewer tokens per step at the same tok/s. Only ~10 passes over the data, so it never overfits. Words and speaker labels survive, the sense drifts within a line |
| 4 | No dropout, 10k steps | `train.py --dropout 0 --iters 10000` | ~4 h | 29 min | 1.5511 (750) | Best at step 750, then val climbs to 4.62 while train falls to 0.07: the text is memorised (gap 4.55). The checkpoint keeps step 750 |
| 5a | lr 1e-2 | `train.py --lr 1e-2` | ~2 h | 16 min | 1.4664 (3,000) | No spikes or NaN: clipping, AdamW, warmup and pre-norm keep it stable. About 0.15 behind until step 1,500, catches up as the cosine decay brings lr down, overfits later |
| 5b | lr 1e-4 | `train.py --lr 1e-4` | ~2 h | 15 min | 1.6039 (5,000) | Smooth but slow: still falling at step 5,000, never overfits |
| 6 | Your own text | see the guide | depends on size | | | not run yet |

`uv run modules/01-gpt-from-scratch/compare_runs.py` prints every run in `out/` side by side: settings, best val
loss and its step, final train/val and the gap between them, speed and training time.
