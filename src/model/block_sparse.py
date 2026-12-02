"""MoBA-style block-sparse attention layer.

Two implementations share this class:

- ``_forward_reference``: the original per-token loop. Correct-first; used
  for custom block ranges, non-divisible sequence lengths, and as the
  verified baseline that T1/T3 compare against.
- ``_forward_vectorized`` (M8): block-chunked, fully batched attention with
  no per-token Python loop. Queries are processed one block chunk at a time;
  selection (mean-key gate + top-k) keeps the exact per-position semantics of
  the reference, so outputs match the reference up to batched-op rounding.
  Used for the fast path (ruler-cut blocks, divisible length).

No learned parameters beyond the four attention projections, so dense and
sparse arms have identical parameter counts.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.utils.checkpoint

from .blocks import ruler_cut
from .components import apply_rope, precompute_rope
from .triton_bsa import BlockSparseTritonFn, triton_bsa_eligible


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

        ``block_ranges``: list of ``(start, end)`` token ranges. If None,
        ruler-cut blocks of ``block_size`` are used. ``force_all=True`` selects
        every accessible block (T1 dense-equivalence mode). ``doc_start``
        (B, L) marks each token's document start (T7).
        """
        b, L, _ = x.shape
        H = self.n_heads
        dh = self.head_dim

        q = self.wq(x).view(b, L, H, dh).transpose(1, 2)
        k = self.wk(x).view(b, L, H, dh).transpose(1, 2)
        v = self.wv(x).view(b, L, H, dh).transpose(1, 2)

        # RoPE in the attention operand dtype (under autocast q/k are fp16/bf16
        # even when the model parameters are fp32; a rope computed from
        # x.dtype would upcast them and silently disable the fast paths).
        cos, sin = precompute_rope(dh, L, self.rope_theta, x.device, q.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if block_ranges is None:
            block_ranges = ruler_cut(L, self.block_size)

        if L % self.block_size != 0 or any(
            (e - s) != self.block_size for s, e in block_ranges[:-1]
        ):
            out = self._forward_reference(q, k, v, block_ranges, force_all, doc_start)
        else:
            out = self._forward_vectorized(q, k, v, force_all, doc_start)

        out = out.transpose(1, 2).contiguous().view(b, L, self.d_model)
        return self.wo(out)

    # ------------------------------------------------------------------
    # Reference per-token path (verified against T1/T3)
    # ------------------------------------------------------------------

    def _forward_reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_ranges: list[tuple[int, int]],
        force_all: bool,
        doc_start: torch.Tensor | None,
    ) -> torch.Tensor:
        b, H, L, dh = q.shape

        block_of = torch.empty(L, dtype=torch.long, device=q.device)
        offset_of = torch.empty(L, dtype=torch.long, device=q.device)
        for bi, (s, e) in enumerate(block_ranges):
            block_of[s:e] = bi
            offset_of[s:e] = torch.arange(0, e - s, device=q.device)

        block_means: list[torch.Tensor] = []
        block_cumsums: list[torch.Tensor] = []
        for s, e in block_ranges:
            kb = k[:, :, s:e, :]
            block_means.append(kb.mean(dim=2))
            block_cumsums.append(kb.cumsum(dim=2))

        out = torch.zeros(b, H, L, dh, device=q.device, dtype=q.dtype)

        for i in range(L):
            bi = int(block_of[i])
            off = int(offset_of[i])
            q_i = q[:, :, i, :]

            summaries = [block_means[j] for j in range(bi)]
            summaries.append(block_cumsums[bi][:, :, off, :] / (off + 1))
            sum_stack = torch.stack(summaries, dim=0)
            scores = torch.einsum("nbhd,bhd->nbh", sum_stack, q_i)

            mask = torch.zeros(b, H, i + 1, dtype=torch.bool, device=q.device)
            if force_all:
                mask[...] = True
            else:
                s_own = block_ranges[bi][0]
                mask[:, :, s_own : i + 1] = True

                k_hist = min(self.top_k - 1, bi)
                if k_hist > 0:
                    hist_scores = scores[:bi]
                    _, topk_idx = hist_scores.topk(k_hist, dim=0)
                    for kk in range(k_hist):
                        for bb in range(b):
                            for hh in range(H):
                                j = int(topk_idx[kk, bb, hh])
                                s, e = block_ranges[j]
                                mask[bb, hh, s:e] = True

            if doc_start is not None:
                for bb in range(b):
                    ds = int(doc_start[bb, i])
                    if ds > 0:
                        mask[bb, :, :ds] = False

            att = torch.einsum("bhd,bhsd->bhs", q_i, k[:, :, : i + 1, :]) / math.sqrt(dh)
            att = att.masked_fill(~mask, float("-inf"))
            w = torch.softmax(att, dim=-1)
            out[:, :, i, :] = torch.einsum("bhs,bhsd->bhd", w, v[:, :, : i + 1, :])

        return out

    # ------------------------------------------------------------------
    # Vectorized block-chunked path (M8)
    # ------------------------------------------------------------------

    def _forward_vectorized(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        force_all: bool,
        doc_start: torch.Tensor | None,
    ) -> torch.Tensor:
        b, H, L, dh = q.shape
        bs = self.block_size
        nb = L // bs
        k_hist_n = min(self.top_k - 1, nb - 1)

        kb = k.reshape(b, H, nb, bs, dh)
        vb = v.reshape(b, H, nb, bs, dh)
        kmeans = kb.mean(dim=3)  # (b, H, nb, dh)

        # M8b fused Triton path (gated mode only; everything else falls back).
        if not force_all and triton_bsa_eligible(q, k):
            topk_idx, valid = self._gate_all_chunks(q, kmeans, nb, bs, k_hist_n)
            if doc_start is not None:
                doc = doc_start.to(device=q.device, dtype=torch.int64).contiguous()
                has_doc = True
            else:
                doc = torch.zeros(b, L, dtype=torch.int64, device=q.device)
                has_doc = False
            return BlockSparseTritonFn.apply(
                q.contiguous(), k.contiguous(), v.contiguous(),
                topk_idx, valid.to(torch.int8), doc, has_doc,
            )

        out = torch.zeros(b, H, L, dh, device=q.device, dtype=q.dtype)

        for c in range(nb):
            s = c * bs
            qc = q[:, :, s : s + bs, :]
            if self.training:
                # Checkpoint each chunk so the autograd graph keeps only one
                # chunk's intermediates alive during backward (the gathered
                # k/v tensors are large at 8K).
                chunk_out = torch.utils.checkpoint.checkpoint(
                    self._chunk_attention,
                    qc,
                    kb,
                    vb,
                    kmeans,
                    c,
                    force_all,
                    doc_start,
                    s,
                    use_reentrant=False,
                )
            else:
                chunk_out = self._chunk_attention(qc, kb, vb, kmeans, c, force_all, doc_start, s)
            out[:, :, s : s + bs, :] = chunk_out

        return out

    def _gate_all_chunks(
        self,
        q: torch.Tensor,
        kmeans: torch.Tensor,
        nb: int,
        bs: int,
        k_hist_n: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-chunk top-k gate for all chunks (same math as _chunk_attention)."""
        b, H, L, _ = q.shape
        qd = q.detach()
        kmeans_d = kmeans.detach()
        topk_idx = torch.empty(b, H, nb, bs, k_hist_n, dtype=torch.long, device=q.device)
        valid = torch.empty(b, H, nb, bs, k_hist_n, dtype=torch.bool, device=q.device)
        for c in range(nb):
            qc = qd[:, :, c * bs : (c + 1) * bs, :]
            scores = torch.einsum("bhld,bhjd->bhlj", qc, kmeans_d)  # (b,H,bs,nb)
            accessible = torch.arange(nb, device=q.device)[None, :] < c
            scores = scores.masked_fill(~accessible[None, None, :], float("-inf"))
            if k_hist_n > 0:
                topk_scores, tki = scores.topk(k_hist_n, dim=-1)  # (b,H,bs,k)
                topk_idx[:, :, c] = tki
                valid[:, :, c] = topk_scores != float("-inf")
        return topk_idx, valid

    def _chunk_attention(
        self,
        qc: torch.Tensor,
        kb: torch.Tensor,
        vb: torch.Tensor,
        kmeans: torch.Tensor,
        c: int,
        force_all: bool,
        doc_start: torch.Tensor | None,
        s: int,
    ) -> torch.Tensor:
        """One query-block chunk of block-sparse attention. Returns (b,H,bs,dh)."""
        b, H, bs, dh = qc.shape
        nb = kb.shape[2]
        k_hist_n = min(self.top_k - 1, nb - 1)

        off = torch.arange(bs, device=qc.device)
        causal_own = off[None, :] > off[:, None]
        bidx = torch.arange(b, device=qc.device).view(b, 1, 1, 1)
        hidx = torch.arange(H, device=qc.device).view(1, H, 1, 1)

        if force_all:
            K = kb.reshape(b, H, nb * bs, dh)[:, :, : (c + 1) * bs, :]
            V = vb.reshape(b, H, nb * bs, dh)[:, :, : (c + 1) * bs, :]
            att = torch.einsum("bhld,bhsd->bhls", qc, K) / math.sqrt(dh)
            key_pos = torch.arange((c + 1) * bs, device=qc.device)[None, None, None, :]
            query_pos = (s + off)[None, None, :, None]
            mask = key_pos > query_pos
            if doc_start is not None:
                allowed = key_pos >= doc_start[:, None, s : s + bs, None]
                mask = mask | ~allowed
        else:
            scores = torch.einsum("bhld,bhjd->bhlj", qc, kmeans)  # (b,H,bs,nb)
            accessible = torch.arange(nb, device=qc.device)[None, :] < c
            scores = scores.masked_fill(~accessible[None, None, :], float("-inf"))

            if k_hist_n > 0:
                topk_scores, topk_idx = scores.topk(k_hist_n, dim=-1)  # (b,H,bs,k)
                valid = topk_scores != float("-inf")  # (b,H,bs,k)
            else:
                topk_idx = torch.empty(b, H, bs, 0, dtype=torch.long, device=qc.device)
                valid = torch.empty(b, H, bs, 0, dtype=torch.bool, device=qc.device)

            # Gather selected history blocks: (b, H, bs, k, bs, dh)
            idx_b = bidx.expand(b, H, bs, k_hist_n)
            idx_h = hidx.expand(b, H, bs, k_hist_n)
            kh = kb[idx_b, idx_h, topk_idx]
            vh = vb[idx_b, idx_h, topk_idx]

            # Own block (full, causal-masked): (b, H, bs, 1, bs, dh)
            own = torch.full((b, H, bs, 1), c, dtype=torch.long, device=qc.device)
            own_b = bidx.expand(b, H, bs, 1)
            own_h = hidx.expand(b, H, bs, 1)
            ko = kb[own_b, own_h, own]
            vo = vb[own_b, own_h, own]

            K = torch.cat([kh, ko], dim=3).reshape(b, H, bs, k_hist_n * bs + bs, dh)
            V = torch.cat([vh, vo], dim=3).reshape(b, H, bs, k_hist_n * bs + bs, dh)

            att = torch.einsum("bhld,bhlsd->bhls", qc, K) / math.sqrt(dh)

            # History-slot validity (selected blocks must be real history).
            hist_invalid = (~valid)[:, :, :, :, None].expand(b, H, bs, k_hist_n, bs)
            hist_invalid = hist_invalid.reshape(b, H, bs, k_hist_n * bs)
            causal_own_full = causal_own[None, None].expand(b, H, bs, bs)
            mask = torch.cat([hist_invalid, causal_own_full], dim=3)

            # Document mask: key position per slot must be >= doc start.
            hist_keypos = topk_idx[:, :, :, :, None] * bs + off[None, None, None, None, :]
            own_keypos = (c * bs + off).expand(b, H, bs, 1, bs)
            key_pos = torch.cat([hist_keypos, own_keypos], dim=3)
            key_pos = key_pos.reshape(b, H, bs, k_hist_n * bs + bs)
            if doc_start is not None:
                allowed = key_pos >= doc_start[:, None, s : s + bs, None]
                mask = mask | ~allowed

        att = att.masked_fill(mask, float("-inf"))
        w = torch.softmax(att, dim=-1)
        if force_all:
            return torch.einsum("bhls,bhsd->bhld", w, V)
        return torch.einsum("bhls,bhlsd->bhld", w, V)
