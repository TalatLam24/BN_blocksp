"""Decoder-only transformer (dense baseline and block-sparse variant).

The same TransformerBlock/Transformer host both arms. The attention module is
chosen from ``config.attention``, so the dense and sparse models share every
weight except the attention internals (which are structurally identical).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .block_sparse import BlockSparseAttention
from .components import RMSNorm, apply_rope, precompute_rope
from .config import ModelConfig


class DenseAttention(nn.Module):
    """Full causal multi-head attention (the dense twin)."""

    def __init__(self, d_model: int, n_heads: int, rope_theta: float = 10000.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_theta = rope_theta

        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        block_ranges: list[tuple[int, int]] | None = None,
        force_all: bool = False,
        doc_start: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # block_ranges / force_all are accepted for a uniform signature; dense
        # attention ignores them. doc_start (B, L) marks the first position of
        # each token's document; when given, no token may attend across
        # document boundaries (T7).
        del block_ranges, force_all

        b, L, _ = x.shape
        H = self.n_heads
        d = self.head_dim

        q = self.wq(x).view(b, L, H, d).transpose(1, 2)
        k = self.wk(x).view(b, L, H, d).transpose(1, 2)
        v = self.wv(x).view(b, L, H, d).transpose(1, 2)

        cos, sin = precompute_rope(d, L, self.rope_theta, x.device, x.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        att = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(d)
        causal = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(causal, float("-inf"))
        if doc_start is not None:
            allowed = torch.arange(L, device=x.device)[None, None, None, :] >= doc_start[:, None, :, None]
            att = att.masked_fill(~allowed, float("-inf"))
        w = torch.softmax(att, dim=-1)
        o = torch.einsum("bhij,bhjd->bhid", w, v)

        o = o.transpose(1, 2).contiguous().view(b, L, self.d_model)
        return self.wo(o)


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward block (gate/up/down, no bias)."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, config.norm_eps)
        if config.attention == "block_sparse":
            self.attn = BlockSparseAttention(
                config.d_model, config.n_heads, config.block_size, config.top_k, config.rope_theta
            )
        else:
            self.attn = DenseAttention(config.d_model, config.n_heads, config.rope_theta)
        self.norm2 = RMSNorm(config.d_model, config.norm_eps)
        self.ffn = SwiGLUFFN(config.d_model, config.d_ff)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        block_ranges: list[tuple[int, int]] | None = None,
        force_all: bool = False,
        doc_start: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x), block_ranges, force_all, doc_start))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        # Tied LM head: reuse the embedding weight (D-55).
        self.lm_head = None if config.tie_embeddings else nn.Linear(
            config.d_model, config.vocab_size, bias=False
        )
        self._init_weights()

    def _init_weights(self) -> None:
        # Llama-style: small embeddings/projections keep the initial logits
        # small, so initial loss starts near ln(vocab) instead of overconfident.
        torch.nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for layer in self.layers:
            for module in layer.modules():
                if isinstance(module, nn.Linear):
                    torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if self.lm_head is not None:
            torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        block_ranges: list[tuple[int, int]] | None = None,
        force_all: bool = False,
        doc_start: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.tok_emb(idx)
        for layer in self.layers:
            if self.config.grad_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    layer, x, block_ranges, force_all, doc_start, use_reentrant=False
                )
            else:
                x = layer(x, block_ranges, force_all, doc_start)
        x = self.norm(x)
        if self.lm_head is None:
            return F.linear(x, self.tok_emb.weight)
        return self.lm_head(x)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
