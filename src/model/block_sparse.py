"""MoBA-style block-sparse attention layer.

Reference implementation. It is correct-first, not performance-first: the
gate, selection, and exact attention are computed explicitly so they can be
verified against the dense baseline (T1) and a manual gather (T3). A fast
kernel comes later (M8 efficiency); correctness must not depend on it.

The layer introduces no learned parameters beyond the four attention
projections, so dense and sparse arms have identical parameter counts.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .blocks import ruler_cut
from .components import apply_rope, precompute_rope


class BlockSparseAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        block_size: int = 512,
        top_k: int = 3,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.block_size = block_size
        self.top_k = top_k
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
        """Block-sparse causal attention.

        ``block_ranges`` is a list of ``(start, end)`` token ranges. If None,
        ruler-cut blocks of ``block_size`` are used. ``force_all=True`` selects
        every accessible block (T1 dense-equivalence mode). ``doc_start``
        (B, L) marks the first position of each token's document; when given,
        selection and attention are restricted to the token's own document
        (T7).
        """
        b, L, _ = x.shape
        H = self.n_heads
        d = self.head_dim

        q = self.wq(x).view(b, L, H, d).transpose(1, 2)
        k = self.wk(x).view(b, L, H, d).transpose(1, 2)
        v = self.wv(x).view(b, L, H, d).transpose(1, 2)

        cos, sin = precompute_rope(d, L, self.rope_theta, x.device, x.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if block_ranges is None:
            block_ranges = ruler_cut(L, self.block_size)

        # Map every token to its block index and offset within the block.
        block_of = torch.empty(L, dtype=torch.long, device=x.device)
        offset_of = torch.empty(L, dtype=torch.long, device=x.device)
        for bi, (s, e) in enumerate(block_ranges):
            block_of[s:e] = bi
            offset_of[s:e] = torch.arange(0, e - s, device=x.device)

        # Full-block mean-key summaries and cumulative key sums for the causal
        # prefix of the current block.
        block_means: list[torch.Tensor] = []
        block_cumsums: list[torch.Tensor] = []
        for s, e in block_ranges:
            kb = k[:, :, s:e, :]
            block_means.append(kb.mean(dim=2))
            block_cumsums.append(kb.cumsum(dim=2))

        out = torch.zeros(b, H, L, d, device=x.device, dtype=x.dtype)

        for i in range(L):
            bi = int(block_of[i])
            off = int(offset_of[i])
            q_i = q[:, :, i, :]  # (b, H, d)

            # Gate scores over accessible blocks 0..bi. History blocks use the
            # full mean; the current block uses the causal prefix mean.
            summaries = [block_means[j] for j in range(bi)]
            summaries.append(block_cumsums[bi][:, :, off, :] / (off + 1))
            sum_stack = torch.stack(summaries, dim=0)  # (bi+1, b, H, d)
            scores = torch.einsum("nbhd,bhd->nbh", sum_stack, q_i)  # (bi+1, b, H)

            # Token selection mask over positions 0..i, per (b, H).
            mask = torch.zeros(b, H, i + 1, dtype=torch.bool, device=x.device)
            if force_all:
                mask[...] = True
            else:
                # Own block always included.
                s_own = block_ranges[bi][0]
                mask[:, :, s_own : i + 1] = True

                # Top-(k-1) history blocks, selected per (b, H).
                k_hist = min(self.top_k - 1, bi)
                if k_hist > 0:
                    hist_scores = scores[:bi]  # (bi, b, H)
                    _, topk_idx = hist_scores.topk(k_hist, dim=0)  # (k_hist, b, H)
                    for kk in range(k_hist):
                        for bb in range(b):
                            for hh in range(H):
                                j = int(topk_idx[kk, bb, hh])
                                s, e = block_ranges[j]
                                mask[bb, hh, s:e] = True

            if doc_start is not None:
                # T7: zero out positions before this token's document start.
                for bb in range(b):
                    ds = int(doc_start[bb, i])
                    if ds > 0:
                        mask[bb, :, :ds] = False

            att = torch.einsum("bhd,bhsd->bhs", q_i, k[:, :, : i + 1, :]) / math.sqrt(d)
            att = att.masked_fill(~mask, float("-inf"))
            w = torch.softmax(att, dim=-1)
            out[:, :, i, :] = torch.einsum("bhs,bhsd->bhd", w, v[:, :, : i + 1, :])

        out = out.transpose(1, 2).contiguous().view(b, L, self.d_model)
        return self.wo(out)
