"""Module 1: a character-level GPT (decoder-only transformer), small enough to train on a laptop.

Follows the design of Andrej Karpathy's nanoGPT (MIT licence), simplified for reading:
explicit attention instead of a fused kernel, no torch.compile, no biases, a learned position table.
Used by train.py (training) and sample.py (generation).
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


# the model's shape: train.py builds it from the command-line flags, the checkpoint stores it
@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256     # the context window: how many tokens the model can see at once
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2


class CausalSelfAttention(nn.Module):
    """Every position asks a question (query), every earlier position offers a key and a value.
    The output is a weighted average of the values, weighted by how well each key answers the query."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)   # q, k, v in one matmul
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        # causal mask: position t may only attend to positions <= t (no peeking at the future)
        self.register_buffer("mask", torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)                                   # each (B, T, C)
        # split C into H heads of width D: each head can attend to something different
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))   # (B, H, T, D)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))                 # (B, H, T, T): query-key similarity
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))      # hide the future
        att = self.drop(F.softmax(att, dim=-1))                                 # each row sums to 1
        y = att @ v                                                             # (B, H, T, D): weighted values
        y = y.transpose(1, 2).contiguous().view(B, T, C)                        # heads back side by side
        return self.drop(self.proj(y))
        # in production you would call F.scaled_dot_product_attention(q, k, v, is_causal=True): same maths, fused kernel


class MLP(nn.Module):
    """Per-position 'thinking': widen 4x, non-linearity, narrow back. Most of the parameters live here."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False), nn.GELU(),
                                 nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False), nn.Dropout(cfg.dropout))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One transformer layer. Pre-norm and residual connections ('x + ...') keep deep stacks trainable."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(cfg.n_embd), CausalSelfAttention(cfg)
        self.ln2, self.mlp = nn.LayerNorm(cfg.n_embd), MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # communicate between positions
        x = x + self.mlp(self.ln2(x))    # compute within each position
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # token id -> vector
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)   # position -> vector (attention alone is order-blind)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)   # vector -> a score (logit) per vocabulary entry
        self.head.weight = self.tok_emb.weight                          # weight tying: same matrix in and out
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def n_params(self):
        return sum(p.numel() for p in self.parameters()) - self.pos_emb.weight.numel()

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))   # (B, T, C)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))                       # (B, T, vocab)
        if targets is None:
            return logits, None
        # the training signal: at every position, how surprised was the model by the real next token?
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None):
        """Autoregressive sampling: predict one token, append it, repeat. (No KV cache yet: module 2 adds one.)"""
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.block_size:]                 # crop to the context window
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / temperature             # only the last position predicts the next token
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1, generator=generator)
            idx = torch.cat((idx, nxt), dim=1)
        return idx
