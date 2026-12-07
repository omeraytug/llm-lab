# Module 1 · Next steps

The code is done and the full run matches the guide (best val loss 1.4594 on the Mac and 1.4625 on the PC vs 1.4589,
see [README](README.md#results)). Experiments 1–5 are done and in the [README](README.md#experiments). What's
left: experiment 6 and the guide's ten quiz questions.

- [x] 1 · Temperature (seconds; done on the PC)
- [x] Set up the Linux PC (RTX 4080 Super)
- [x] Baseline run on the PC
- [x] 2 · Depth, 3 · Context window, 4 · Overfitting, 5 · Learning rate (PC, one chain, about 1 h 50)
- [ ] 6 · Your own text
- [x] Fill in the experiments table in the [README](README.md#experiments)
- [ ] Quiz: the guide's "Check your understanding" (10 questions)
- [ ] Optional: `train.py --lr 3e-2` (or more) to see the instability that 1e-2 didn't show

## 1 · Temperature (any machine)

Uses the trained model in `out/shakespeare_char/` (or `--ckpt out/<name>/ckpt.pt`). Takes seconds.

```sh
S=modules/01-gpt-from-scratch/sample.py
uv run $S --start "ROMEO:" --temperature 0.3
uv run $S --start "ROMEO:" --temperature 0.8
uv run $S --start "ROMEO:" --temperature 1.3 --top_k 10
```

Expect repetition at 0.3, varied text at 0.8, invented words at 1.3 (mostly repaired by top-k).

## Set up the Linux PC

```sh
nvidia-smi                                           # top right must say "CUDA Version: 13.0" or higher
curl -LsSf https://astral.sh/uv/install.sh | sh      # skip if uv is already installed
git clone git@github.com:omeraytug/llm-lab.git && cd llm-lab
uv sync                                              # ~3 GB: PyTorch with CUDA 13.2 libraries
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
uv run pytest -q                                     # sanity check, a few seconds
```

The torch check must print `True NVIDIA GeForce RTX 4080 SUPER`. If it prints `False`, update the NVIDIA
driver (580 series or newer) and try again. Don't train until it says `True`, or it runs on the CPU.

## Experiments 2–5 (on the PC, one chain)

```sh
uv run modules/01-gpt-from-scratch/prepare.py

T=modules/01-gpt-from-scratch/train.py
run() { name=$1; shift; PYTHONUNBUFFERED=1 uv run $T "$@" && cp -rT out/shakespeare_char out/$name; }

{
run baseline &&
run exp-block-32 --block 32 &&
run exp-n_layer-2 --n_layer 2 &&
run exp-n_layer-8 --n_layer 8 &&
run exp-lr-1e-2 --lr 1e-2 &&
run exp-lr-1e-4 --lr 1e-4 &&
run exp-no-dropout-10k --dropout 0 --iters 10000
} 2>&1 | tee experiments.log

uv run modules/01-gpt-from-scratch/compare_runs.py
```

- `run <name> <flags>` trains with those flags, then copies `out/shakespeare_char/` to `out/<name>/`.
- The `{ ... }` sends the whole chain to `experiments.log`. Without it, `| tee` binds tighter than `&&` and only
  the last run is logged.
- `baseline` first: the PC's own copy of the main model, and a check that the GPU gets about 1.46 too.
- Watch the speed (tok/s) at step 250. On the 4080 SUPER it was ~82,000 tok/s: 17 min for a full run, about
  1 h 50 for the whole chain.
- To restore the main model afterwards: `cp -rT out/baseline out/shakespeare_char`.

| # | What to look for | The guide's expectation |
|---|---|---|
| 2 · Depth | params, best val, time | 3.57M and 14.19M params. 2 layers: ~3× faster, worse best val. 8 layers: slower, little gain on 1 MB of text |
| 3 · Context 32 | best val, samples | much faster steps, worse best val; words survive, longer structure (who is speaking) suffers |
| 4 · No dropout | train/val gap | train keeps falling, val bottoms out early and rises: the gap grows. The checkpoint keeps the best val step |
| 5 · Learning rate | curve shape | 1e-2: unstable (spikes, stalls or ends worse). 1e-4: smooth but slow, overfitting starts later |

To read the samples of a run, `out/<name>/samples.jsonl` has what the model wrote at every evaluation. To generate
more from a run, point `sample.py` at its checkpoint: `sample.py --ckpt out/<name>/ckpt.pt --start "ROMEO:"`
(the default is `out/shakespeare_char/ckpt.pt`).

## 6 · Your own text

1. Pick a plain-text file, ideally 1 MB or more (smaller overfits quickly). Any language works.
2. It must contain the characters `R`, `O`, `M`, `E`, `:` and newlines: training starts its progress
   samples from `ROMEO:` (`train.py` line 87).

```sh
mv data/shakespeare_char data/shakespeare_backup
mkdir data/shakespeare_char
cp my_text.txt data/shakespeare_char/input.txt
uv run modules/01-gpt-from-scratch/prepare.py
PYTHONUNBUFFERED=1 uv run modules/01-gpt-from-scratch/train.py && cp -rT out/shakespeare_char out/exp-own-text

# afterwards: put Shakespeare back
rm -r data/shakespeare_char && mv data/shakespeare_backup data/shakespeare_char
```

`sample.py --start` may only use characters that occur in your text.

## Wrap up

1. Fill in the "Best val" and "Notes" columns of the experiments table in the [README](README.md#experiments)
   from `compare_runs.py`, with the PC's times.
2. Answer the guide's ten "Check your understanding" questions (Beyond → Experiments and glossary) before
   opening the answers.
3. Commit the README update in its own PR.

Then module 1 is done. Next is module 2, inference basics: a KV cache for this same model, sampling strategies
and quantization.
