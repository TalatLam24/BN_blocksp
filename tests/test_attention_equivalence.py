"""T1/T3/T4: attention correctness against an independent manual reference."""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from src.model.block_sparse import BlockSparseAttention
from src.model.blocks import ruler_cut
from src.model.components import apply_rope, precompute_rope
from src.model.config import ModelConfig
from src.model.transformer import Transformer


def test_dense_equivalence_force_all():
    """T1: sparse with all blocks selected equals dense, same weights/input."""
    base = ModelConfig.small()
    dense_cfg = replace(base, attention="dense")
    sparse_cfg = replace(base, attention="block_sparse")

    torch.manual_seed(0)
    dense = Transformer(dense_cfg)
    torch.manual_seed(0)
    sparse = Transformer(sparse_cfg)
    sparse.load_state_dict(dense.state_dict())

    dense.eval()
    sparse.eval()
    idx = torch.randint(0, base.vocab_size, (2, 24))

    with torch.no_grad():
        out_dense = dense(idx)
        out_sparse = sparse(idx, force_all=True)

    assert torch.allclose(out_dense, out_sparse, atol=1e-5), (
        out_dense - out_sparse
    ).abs().max()


def _manual_block_sparse(
    x: torch.Tensor,
    layer: BlockSparseAttention,
    block_ranges: list[tuple[int, int]],
    force_all: bool,
) -> torch.Tensor:
    """Independent, explicit reimplementation of the MoBA layer.

    Written to duplicate the *specification* (mean-key summaries, top-k gate,
    own-block inclusion, exact attention over selected tokens), not to reuse
    the module's internal selection code. Used as T3's reference.
    """
    b, L, d = x.shape
    H = layer.n_heads
    dh = layer.head_dim

    q = layer.wq(x).view(b, L, H, dh).transpose(1, 2)
    k = layer.wk(x).view(b, L, H, dh).transpose(1, 2)
    v = layer.wv(x).view(b, L, H, dh).transpose(1, 2)

    cos, sin = precompute_rope(dh, L, layer.rope_theta, x.device, x.dtype)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    # token -> block index
    block_of: dict[int, int] = {}
    for bi, (s, e) in enumerate(block_ranges):
        for t in range(s, e):
            block_of[t] = bi

    out = torch.zeros(b, H, L, dh, device=x.device, dtype=x.dtype)

    for i in range(L):
        bi = block_of[i]
        q_i = q[:, :, i, :]  # (b, H, dh)

        # Summaries for accessible blocks 0..bi (history full, own causal).
        summaries = []
        for j in range(bi):
            s, e = block_ranges[j]
            summaries.append(k[:, :, s:e, :].mean(dim=2))
        s_own, _ = block_ranges[bi]
        summaries.append(k[:, :, s_own : i + 1, :].mean(dim=2))

        scores = [(q_i * summaries[j]).sum(dim=-1) for j in range(bi + 1)]  # (b, H) each

        selected: set[int] = set()
        if force_all:
            selected = set(range(bi + 1))
        else:
            selected.add(bi)  # own block always included
            k_hist = min(layer.top_k - 1, bi)
            if k_hist > 0:
                hist_scores = torch.stack(scores[:bi], dim=0)  # (bi, b, H)
                _, topk_idx = hist_scores.topk(k_hist, dim=0)  # (k_hist, b, H)
                for kk in range(k_hist):
                    for bb in range(b):
                        for hh in range(H):
                            selected.add(int(topk_idx[kk, bb, hh]))

        # Gather selected tokens and compute exact attention.
        gathered_k = []
        gathered_v = []
        for j in sorted(selected):
            s, e = block_ranges[j]
            if j == bi:
                e = i + 1
            gathered_k.append(k[:, :, s:e, :])
            gathered_v.append(v[:, :, s:e, :])

        K = torch.cat(gathered_k, dim=2)  # (b, H, S, dh)
        V = torch.cat(gathered_v, dim=2)

        att = (q_i.unsqueeze(2) * K).sum(dim=-1) / math.sqrt(dh)  # (b, H, S)
        w = torch.softmax(att, dim=-1)
        out[:, :, i, :] = (w.unsqueeze(-1) * V).sum(dim=2)

    out = out.transpose(1, 2).contiguous().view(b, L, d)
    return layer.wo(out)


def test_sparse_matches_manual_gather():
    """T3: sparse output equals an explicit gather-and-softmax reference,
    for both partial (gated) and full (force-all) selection."""
    torch.manual_seed(1)
    d_model, n_heads = 32, 4
    L = 24
    block_size = 8
    layer = BlockSparseAttention(d_model, n_heads, block_size, top_k=3).eval()
    x = torch.randn(2, L, d_model)
    ranges = ruler_cut(L, block_size)

    with torch.no_grad():
        for force_all in (False, True):
            got = layer(x, ranges, force_all)
            ref = _manual_block_sparse(x, layer, ranges, force_all)
            assert torch.allclose(got, ref, atol=1e-5), (
                f"force_all={force_all}, max diff={(got - ref).abs().max()}"
            )


def test_own_block_is_always_selected():
    """T4: with top_k=1, a query attends only its own block.

    Perturbing a token in a *different* block must not change the output at a
    position in a later block, while perturbing a token inside the query's own
    block must change it.
    """
    torch.manual_seed(2)
    d_model, n_heads = 32, 4
    L = 16
    block_size = 8
    layer = BlockSparseAttention(d_model, n_heads, block_size, top_k=1).eval()
    ranges = ruler_cut(L, block_size)

    x = torch.randn(1, L, d_model)

    with torch.no_grad():
        out1 = layer(x, ranges)

        # Token 0 is in block 0; position 8 is the start of block 1, so with
        # top_k=1 position 8 attends only token 8 (its own block, causal).
        x2 = x.clone()
        x2[0, 0, :] += 1.0
        out2 = layer(x2, ranges)
        assert torch.allclose(out1[0, 8], out2[0, 8], atol=1e-5), (
            "position 8 changed when an out-of-block token was perturbed"
        )

        # Perturbing token 8 itself must change position 8's output.
        x3 = x.clone()
        x3[0, 8, :] += 1.0
        out3 = layer(x3, ranges)
        assert not torch.allclose(out1[0, 8], out3[0, 8], atol=1e-5), (
            "position 8 did not change when its own token was perturbed"
        )


def test_vectorized_path_matches_manual_gather():
    """T3 (M8): the block-chunked fast path (block_ranges=None) matches the
    manual per-token gather reference, gated and force-all."""
    torch.manual_seed(3)
    d_model, n_heads = 32, 4
    L = 24
    block_size = 8
    layer = BlockSparseAttention(d_model, n_heads, block_size, top_k=3).eval()
    x = torch.randn(2, L, d_model)
    ranges = ruler_cut(L, block_size)

    with torch.no_grad():
        for force_all in (False, True):
            got = layer(x, None, force_all)
            ref = _manual_block_sparse(x, layer, ranges, force_all)
            assert torch.allclose(got, ref, atol=1e-5), (
                f"force_all={force_all}, max diff={(got - ref).abs().max()}"
            )
