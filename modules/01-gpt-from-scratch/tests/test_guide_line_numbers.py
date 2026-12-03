"""The guide (guide-gpt-from-scratch-v1.html) points at code by line number ("line 87 of train.py").
These anchors keep the code and the guide in sync: if a refactor or an autoformatter shifts lines, this fails."""

from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]

ANCHORS = [
    ("gpt.py", 17, "@dataclass"),
    ("gpt.py", 27, "class CausalSelfAttention(nn.Module):"),
    ("gpt.py", 47, 'att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))'),
    ("gpt.py", 52, "# in production you would call F.scaled_dot_product_attention"),
    ("gpt.py", 55, "class MLP(nn.Module):"),
    ("gpt.py", 67, "class Block(nn.Module):"),
    ("gpt.py", 81, "class GPT(nn.Module):"),
    ("gpt.py", 86, "self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)"),
    ("gpt.py", 91, "self.head.weight = self.tok_emb.weight"),
    ("gpt.py", 121, "logits = logits[:, -1, :] / temperature"),
    ("gpt.py", 125, "nxt = torch.multinomial("),
    ("train.py", 27, "def get_args():"),
    ("train.py", 48, 'device = "cuda" if torch.cuda.is_available()'),
    ("train.py", 49, "torch.manual_seed(1337)"),
    ("train.py", 54, "def batch(split):"),
    ("train.py", 66, "opt = torch.optim.AdamW("),
    ("train.py", 76, "def evaluate(n=50):"),
    ("train.py", 87, '"ROMEO:\\n"'),
    ("train.py", 97, "for step in range(a.iters + 1):"),
    ("train.py", 106, "torch.save("),
    ("train.py", 116, "torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)"),
    ("prepare.py", 30, "chars = sorted(set(text))"),
    ("prepare.py", 35, "n = int(0.9 * len(ids))"),
    ("sample.py", 16, "def main():"),
    ("sample.py", 29, "torch.manual_seed(a.seed)"),
]


@pytest.mark.parametrize(("file", "line", "text"), ANCHORS, ids=[f"{f}:{n}" for f, n, _ in ANCHORS])
def test_line_matches_the_guide(file, line, text):
    actual = (HERE / file).read_text().splitlines()[line - 1]
    assert text in actual, f"{file}:{line} is now {actual.strip()!r}; the guide expects it to contain {text!r}"
