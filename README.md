# llm-lab

Building language models from scratch, one module at a time. Each module ends with something you ran yourself.

| # | Module | Where | You'll understand | Status |
|---|---|---|---|---|
| 0 | Setup | Mac, AWS sandbox | The workbench: uv, PyTorch on Apple silicon (MPS), GPU quotas, budgets, auto-stop | Mac ✅ · AWS planned |
| 1 | [GPT from scratch](modules/01-gpt-from-scratch/) | Mac | What a transformer computes; tokens, attention, the training loop, loss | ✅ |
| 2 | Inference basics | Mac | KV cache, sampling, quantization; why inference is memory-bound | planned |
| 3 | Pretraining at scale | AWS, 8×H100 | Distributed training, mixed precision, checkpoints; base model to chat model (nanochat) | planned |
| 4 | Fine-tuning on a real task | Mac (MLX), AWS (SageMaker) | SFT with LoRA vs. full fine-tuning, data formatting, evaluating on a held-out set | planned |
| 5 | GPU serving | AWS (EC2, SageMaker) | vLLM, continuous batching, KV-cache memory, time to first token, throughput, cost per million tokens | planned |
| 6 | Preference tuning and RL | Mac, AWS | DPO, GRPO with verifiable rewards, reward hacking | planned |

**[guide-gpt-from-scratch-v1.html](guide-gpt-from-scratch-v1.html)** explains module 1 line by line. Open it in a
browser: it includes the trained model and runs it in the page.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). Run from the repo root:

```sh
uv sync                                              # Python deps (PyTorch, NumPy)
uv run modules/01-gpt-from-scratch/prepare.py        # download Tiny Shakespeare
uv run modules/01-gpt-from-scratch/train.py          # train, about an hour on an Apple laptop
uv run modules/01-gpt-from-scratch/sample.py --start "ROMEO:"
```

`uv run pytest` runs the tests (offline, a few seconds). CI runs them and `ruff` on every push and pull request.
