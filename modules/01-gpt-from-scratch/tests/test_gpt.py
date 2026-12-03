import math

import pytest
import torch

from gpt import GPT, GPTConfig

SMALL = GPTConfig(vocab_size=65, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(SMALL).eval()


def test_default_config_matches_the_guide():
    m = GPT(GPTConfig())
    assert m.n_params() == 10_651_776                                     # the guide's headline number
    assert sum(p.numel() for p in m.parameters()) == 10_750_080           # including the position table


def test_weight_tying(model):
    assert model.head.weight is model.tok_emb.weight


def test_forward_shapes(model):
    idx = torch.randint(SMALL.vocab_size, (3, 10))
    logits, loss = model(idx)
    assert logits.shape == (3, 10, SMALL.vocab_size)
    assert loss is None
    _, loss = model(idx, idx)
    assert loss.dim() == 0


def test_untrained_loss_is_about_ln_vocab(model):
    """Small random weights give a near-uniform guess, so the loss starts near ln(65) = 4.17."""
    idx = torch.randint(SMALL.vocab_size, (8, SMALL.block_size))
    tgt = torch.randint(SMALL.vocab_size, (8, SMALL.block_size))
    _, loss = model(idx, tgt)
    assert loss.item() == pytest.approx(math.log(SMALL.vocab_size), abs=0.1)


def test_attention_is_causal(model):
    """Changing a later token must not change the predictions at earlier positions."""
    idx = torch.randint(SMALL.vocab_size, (1, 12))
    changed = idx.clone()
    changed[0, 8] = (idx[0, 8] + 1) % SMALL.vocab_size
    a, _ = model(idx)
    b, _ = model(changed)
    assert torch.allclose(a[:, :8], b[:, :8], atol=1e-6)
    assert not torch.allclose(a[:, 8:], b[:, 8:])


def test_generate_appends_tokens_and_crops_to_the_window(model):
    start = torch.zeros((1, 3), dtype=torch.long)
    out = model.generate(start, SMALL.block_size * 2)                  # longer than the context window
    assert out.shape == (1, 3 + SMALL.block_size * 2)
    assert torch.equal(out[:, :3], start)
    assert out.min() >= 0 and out.max() < SMALL.vocab_size


def test_top_k_1_is_greedy(model):
    idx = torch.tensor([[1, 2, 3]])
    out = model.generate(idx, 5, top_k=1)
    expected = idx
    for _ in range(5):
        logits, _ = model(expected)
        expected = torch.cat((expected, logits[:, -1].argmax(-1, keepdim=True)), dim=1)
    assert torch.equal(out, expected)


def test_generate_is_reproducible_with_a_seeded_generator(model):
    idx = torch.tensor([[1, 2, 3]])
    a = model.generate(idx, 20, generator=torch.Generator().manual_seed(42))
    b = model.generate(idx, 20, generator=torch.Generator().manual_seed(42))
    assert torch.equal(a, b)
