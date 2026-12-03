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
| `sample.py` | loads the checkpoint and generates text with temperature and top-k |

The code was rebuilt from the guide's listings, which carry the original line numbers, so the guide's
"line N" references point at the right lines. The parts the guide doesn't show (imports, paths, model
setup, the `snapshot()` sampler) were filled in from its descriptions.
