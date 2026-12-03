"""M8b: fused Triton kernels for block-sparse attention.

Forward and backward kernels with the exact semantics of the verified torch
path in ``block_sparse.py`` (gated mode): per-position top-k block selection,
causal mask inside the own block, document-boundary mask, softmax over the
selected slots.

Used through :class:`BlockSparseTritonFn` (an ``autograd.Function``). The
torch path remains the fallback whenever Triton is unavailable or the input
does not qualify (fp32, non-CUDA, force-all mode, odd shapes).

The kernels are dtype-generic for fp16/bf16. bf16 tensor-core dots need
Ampere+; the eligibility check excludes older GPUs for bf16.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - exercised on machines without triton
    triton = None
    tl = None
    HAS_TRITON = False

# Tile configs. Ampere+ (more shared memory) uses larger key subtiles, which
# reduces the number of scatter atomics in the backward. Turing's 64 KB limit
# needs the small tiles.
def _cfg_for(q: torch.Tensor) -> tuple[dict, dict]:
    if torch.cuda.get_device_capability(q.device)[0] >= 8:
        fwd = dict(BM=16, BN=64, DC=16, num_warps=4, num_stages=1)
        bwd = dict(BM=16, BN=64, DC=16, num_warps=8, num_stages=1)
    else:
        fwd = dict(BM=16, BN=32, DC=16, num_warps=4, num_stages=1)
        bwd = dict(BM=16, BN=16, DC=16, num_warps=4, num_stages=1)
    return fwd, bwd


@triton.jit
def _bsa_fwd_kernel(
    q_ptr, k_ptr, v_ptr, topk_ptr, valid_ptr, doc_ptr, out_ptr,
    m_ptr, l_ptr,
    L, nb, H,
    DH: tl.constexpr, BS: tl.constexpr, K_HIST: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, DC: tl.constexpr,
    HAS_DOC: tl.constexpr,
):
    pid = tl.program_id(0)
    nqt = BS // BM
    qt = pid % nqt
    tmp = pid // nqt
    c = tmp % nb
    tmp = tmp // nb
    h = tmp % H
    b = tmp // H

    s = c * BS
    i = qt * BM + tl.arange(0, BM)          # (BM,) query offset within chunk
    qpos = s + i                            # global query positions

    doc_row = tl.zeros((BM,), tl.int32)
    if HAS_DOC:
        doc_row = tl.load(doc_ptr + b * L + qpos).to(tl.int32)

    m = tl.full((BM,), float("-inf"), tl.float32)
    l = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DH), tl.float32)
    d_off = tl.arange(0, DH)

    scale = 1.0 / math.sqrt(DH)
    kh_base = ((b * H + h) * nb) * (BS * DH)
    q_row_base = ((b * H + h) * L + qpos)[:, None] * DH
    q_tile = tl.load(q_ptr + q_row_base + d_off[None, :])       # (BM, DH) in input dtype

    if K_HIST > 0:
        topk_base = ((b * H + h) * nb + c) * (BS * K_HIST)

        for j in tl.static_range(K_HIST):
            blk = tl.load(topk_ptr + topk_base + i * K_HIST + j).to(tl.int32)  # (BM,)
            vj = tl.load(valid_ptr + topk_base + i * K_HIST + j)               # (BM,)
            inv = (vj == 0)[:, None]                  # (BM, 1) bool
            blk_off = blk[:, None] * (BS * DH)        # (BM, 1)
            for kt in tl.range(0, BS // BN):
                kn = kt * BN + tl.arange(0, BN)                  # (BN,)
                keypos = blk[:, None] * BS + kn[None, :]         # (BM, BN)
                hist_mask = inv | (keypos < doc_row[:, None])
                scores = tl.zeros((BM, BN), tl.float32)
                for dc in tl.range(0, DH // DC):
                    dc0 = dc * DC + tl.arange(0, DC)
                    q_dc = tl.load(q_ptr + q_row_base + dc0[None, :])
                    k_off = kh_base + blk_off[:, :, None] + kn[None, None, :] * DH + dc0[None, :, None]
                    ktile = tl.load(k_ptr + k_off)                # (BM, DC, BN)
                    scores += tl.reshape(tl.dot(q_dc[:, None, :], ktile), (BM, BN))
                scores = scores * scale
                scores = tl.where(hist_mask, float("-inf"), scores)
                rowmax = tl.max(scores, axis=1)
                has_fin = rowmax != float("-inf")
                m_new = tl.where(has_fin, tl.maximum(m, rowmax), m)
                alpha = tl.where(has_fin, tl.exp(m - m_new), 1.0)
                p = tl.where(has_fin[:, None], tl.exp(scores - m_new[:, None]), 0.0)
                m = m_new
                l = l * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                p_in = p.to(q_tile.dtype)                        # (BM, BN)
                for dc in tl.range(0, DH // DC):
                    dc0 = dc * DC + tl.arange(0, DC)
                    v_off = kh_base + blk_off[:, :, None] + kn[None, :, None] * DH + dc0[None, None, :]
                    vtile = tl.load(v_ptr + v_off)               # (BM, BN, DC)
                    delta = tl.reshape(tl.dot(p_in[:, None, :], vtile), (BM, DC))
                    col = (dc0[:, None] == d_off[None, :])       # (DC, DH) bool
                    acc += tl.sum(delta[:, :, None] * col[None, :, :], axis=1)

    # Own block (fixed index c): causal + doc masks only, plain 2D dots.
    for kt in tl.range(0, BS // BN):
        kn = kt * BN + tl.arange(0, BN)                          # (BN,)
        keypos = c * BS + kn[None, :]                            # (1, BN)
        own_mask = (kn[None, :] > i[:, None]) | (keypos < doc_row[:, None])
        k_own = tl.load(k_ptr + kh_base + c * (BS * DH) + kn[:, None] * DH + d_off[None, :])
        scores = tl.dot(q_tile, tl.trans(k_own)) * scale         # (BM, BN) fp32
        scores = tl.where(own_mask, float("-inf"), scores)
        rowmax = tl.max(scores, axis=1)
        has_fin = rowmax != float("-inf")
        m_new = tl.where(has_fin, tl.maximum(m, rowmax), m)
        alpha = tl.where(has_fin, tl.exp(m - m_new), 1.0)
        p = tl.where(has_fin[:, None], tl.exp(scores - m_new[:, None]), 0.0)
        m = m_new
        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v_own = tl.load(v_ptr + kh_base + c * (BS * DH) + kn[:, None] * DH + d_off[None, :])
        acc += tl.dot(p.to(q_tile.dtype), v_own)                 # (BM, DH) fp32

    tl.store(out_ptr + q_row_base + d_off[None, :],
             (acc / l[:, None]).to(out_ptr.dtype.element_ty))
    stat_base = (b * H + h) * L + qpos
    tl.store(m_ptr + stat_base, m)
    tl.store(l_ptr + stat_base, l)


@triton.jit
def _bsa_bwd_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, o_ptr, topk_ptr, valid_ptr, doc_ptr,
    m_ptr, l_ptr, dq_ptr, dk_ptr, dv_ptr,
    L, nb, H,
    DH: tl.constexpr, BS: tl.constexpr, K_HIST: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, DC: tl.constexpr,
    HAS_DOC: tl.constexpr,
):
    pid = tl.program_id(0)
    nqt = BS // BM
    qt = pid % nqt
    tmp = pid // nqt
    c = tmp % nb
    tmp = tmp // nb
    h = tmp % H
    b = tmp // H

    s = c * BS
    i = qt * BM + tl.arange(0, BM)
    qpos = s + i

    doc_row = tl.zeros((BM,), tl.int32)
    if HAS_DOC:
        doc_row = tl.load(doc_ptr + b * L + qpos).to(tl.int32)

    scale = 1.0 / math.sqrt(DH)
    kh_base = ((b * H + h) * nb) * (BS * DH)
    q_row_base = ((b * H + h) * L + qpos)[:, None] * DH
    d_off = tl.arange(0, DH)
    stat_base = (b * H + h) * L + qpos

    q_tile = tl.load(q_ptr + q_row_base + d_off[None, :])        # (BM, DH)
    do_tile = tl.load(do_ptr + q_row_base + d_off[None, :])      # (BM, DH)
    o_tile = tl.load(o_ptr + q_row_base + d_off[None, :])        # (BM, DH)
    m_r = tl.load(m_ptr + stat_base)                             # (BM,) fp32
    l_r = tl.load(l_ptr + stat_base)                             # (BM,) fp32
    D = tl.sum(do_tile.to(tl.float32) * o_tile.to(tl.float32), axis=1)  # (BM,)
    dq_acc = tl.zeros((BM, DH), tl.float32)

    if K_HIST > 0:
        topk_base = ((b * H + h) * nb + c) * (BS * K_HIST)

        for j in tl.static_range(K_HIST):
            blk = tl.load(topk_ptr + topk_base + i * K_HIST + j).to(tl.int32)
            vj = tl.load(valid_ptr + topk_base + i * K_HIST + j)
            inv = (vj == 0)[:, None]
            blk_off = blk[:, None] * (BS * DH)
            for kt in tl.range(0, BS // BN):
                kn = kt * BN + tl.arange(0, BN)
                keypos = blk[:, None] * BS + kn[None, :]
                hist_mask = inv | (keypos < doc_row[:, None])
                scores = tl.zeros((BM, BN), tl.float32)
                for dc in tl.range(0, DH // DC):
                    dc0 = dc * DC + tl.arange(0, DC)
                    q_dc = tl.load(q_ptr + q_row_base + dc0[None, :])
                    k_off = kh_base + blk_off[:, :, None] + kn[None, None, :] * DH + dc0[None, :, None]
                    ktile = tl.load(k_ptr + k_off)               # (BM, DC, BN)
                    scores += tl.reshape(tl.dot(q_dc[:, None, :], ktile), (BM, BN))
                scores = scores * scale
                scores = tl.where(hist_mask, float("-inf"), scores)
                p_til = tl.exp(scores - m_r[:, None])            # (BM, BN) fp32
                p_norm = p_til / l_r[:, None]
                # e = dO . v - D
                e = tl.zeros((BM, BN), tl.float32)
                for dc in tl.range(0, DH // DC):
                    dc0 = dc * DC + tl.arange(0, DC)
                    do_dc = tl.load(do_ptr + q_row_base + dc0[None, :])
                    v_off = kh_base + blk_off[:, :, None] + kn[None, None, :] * DH + dc0[None, :, None]
                    vt = tl.load(v_ptr + v_off)                  # (BM, DC, BN)
                    e += tl.reshape(tl.dot(do_dc[:, None, :], vt), (BM, BN))
                e = e - D[:, None]
                ds = p_norm * e                                  # (BM, BN) fp32
                ds_s = ds * scale
                ds_in = ds_s.to(q_tile.dtype)
                # dq += ds_s @ k
                for dc in tl.range(0, DH // DC):
                    dc0 = dc * DC + tl.arange(0, DC)
                    k_off = kh_base + blk_off[:, :, None] + kn[None, :, None] * DH + dc0[None, None, :]
                    ktile = tl.load(k_ptr + k_off)              # (BM, BN, DC)
                    delta = tl.reshape(tl.dot(ds_in[:, None, :], ktile), (BM, DC))
                    col = (dc0[:, None] == d_off[None, :])       # (DC, DH) bool
                    dq_acc += tl.sum(delta[:, :, None] * col[None, :, :], axis=1)
                # dk += ds_s^T @ q  (scatter)
                for dc in tl.range(0, DH // DC):
                    dc0 = dc * DC + tl.arange(0, DC)
                    q_dc = tl.load(q_ptr + q_row_base + dc0[None, :])
                    k_off = kh_base + blk_off[:, :, None] + kn[None, :, None] * DH + dc0[None, None, :]
                    dk_tile = ds_s[:, :, None] * q_dc.to(tl.float32)[:, None, :]
                    tl.atomic_add(dk_ptr + k_off, dk_tile)
                # dv += p_norm^T @ dO  (scatter)
                for dc in tl.range(0, DH // DC):
                    dc0 = dc * DC + tl.arange(0, DC)
                    do_dc = tl.load(do_ptr + q_row_base + dc0[None, :])
                    v_off = kh_base + blk_off[:, :, None] + kn[None, :, None] * DH + dc0[None, None, :]
                    dv_tile = p_norm[:, :, None] * do_dc.to(tl.float32)[:, None, :]
                    tl.atomic_add(dv_ptr + v_off, dv_tile)

    # Own block: fixed index, 2D dots, atomic scatter into own-block keys.
    for kt in tl.range(0, BS // BN):
        kn = kt * BN + tl.arange(0, BN)
        keypos = c * BS + kn[None, :]
        own_mask = (kn[None, :] > i[:, None]) | (keypos < doc_row[:, None])
        k_own = tl.load(k_ptr + kh_base + c * (BS * DH) + kn[:, None] * DH + d_off[None, :])
        v_own = tl.load(v_ptr + kh_base + c * (BS * DH) + kn[:, None] * DH + d_off[None, :])
        scores = tl.dot(q_tile, tl.trans(k_own)) * scale
        scores = tl.where(own_mask, float("-inf"), scores)
        p_til = tl.exp(scores - m_r[:, None])
        p_norm = p_til / l_r[:, None]
        e = tl.dot(do_tile, tl.trans(v_own)) - D[:, None]
        ds = p_norm * e
        ds_s = ds * scale
        dq_acc += tl.dot(ds_s.to(q_tile.dtype), k_own)
        own_base = kh_base + c * (BS * DH) + kn[:, None] * DH + d_off[None, :]
        dk_own = tl.dot(tl.trans(ds_s.to(q_tile.dtype)), q_tile)      # (BN, DH)
        dv_own = tl.dot(tl.trans(p_norm.to(q_tile.dtype)), do_tile)   # (BN, DH)
        tl.atomic_add(dk_ptr + own_base, dk_own)
        tl.atomic_add(dv_ptr + own_base, dv_own)

    tl.store(dq_ptr + q_row_base + d_off[None, :], dq_acc)


def _triton_forward(q, k, v, topk_idx, valid, doc, cfg):
    b, H, L, dh = q.shape
    bs = 512  # from topk_idx shape
    nb = L // bs
    kb = k.reshape(b, H, nb, bs, dh).contiguous()
    vb = v.reshape(b, H, nb, bs, dh).contiguous()
    k_hist = topk_idx.shape[-1]
    out = torch.empty_like(q)
    grid = (b * H * nb * (bs // cfg["BM"]),)
    m = torch.empty(b * H * L, device=q.device, dtype=torch.float32)
    l = torch.empty(b * H * L, device=q.device, dtype=torch.float32)
    _bsa_fwd_kernel[grid](
        q, kb, vb, topk_idx, valid, doc, out, m, l,
        L, nb, H,
        DH=dh, BS=bs, K_HIST=k_hist, HAS_DOC=cfg["has_doc"],
        BM=cfg["BM"], BN=cfg["BN"], DC=cfg["DC"],
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    return out, m, l


def _triton_backward(q, k, v, dO, out, m, l, topk_idx, valid, doc, cfg):
    b, H, L, dh = q.shape
    bs = 512
    nb = L // bs
    kb = k.reshape(b, H, nb, bs, dh).contiguous()
    vb = v.reshape(b, H, nb, bs, dh).contiguous()
    k_hist = topk_idx.shape[-1]
    dq = torch.empty(b, H, L, dh, device=q.device, dtype=torch.float32)
    # fp32 atomic buffers: bf16 has no native atomicAdd on CUDA (Triton
    # emulates it with a slow CAS loop), so gradients accumulate in fp32.
    dk = torch.zeros(b, H, nb, bs, dh, device=q.device, dtype=torch.float32)
    dv = torch.zeros(b, H, nb, bs, dh, device=q.device, dtype=torch.float32)
    grid = (b * H * nb * (bs // cfg["BM"]),)
    _bsa_bwd_kernel[grid](
        q, kb, vb, dO.contiguous(), out, topk_idx, valid, doc,
        m, l, dq, dk, dv,
        L, nb, H,
        DH=dh, BS=bs, K_HIST=k_hist, HAS_DOC=cfg["has_doc"],
        BM=cfg["BM"], BN=cfg["BN"], DC=cfg["DC"],
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    return dq, dk.reshape(b, H, L, dh), dv.reshape(b, H, L, dh)


class BlockSparseTritonFn(torch.autograd.Function):
    """Fused block-sparse attention with a Triton forward and backward."""

    @staticmethod
    def forward(ctx, q, k, v, topk_idx, valid, doc, has_doc):
        fwd_cfg, _ = _cfg_for(q)
        fwd_cfg["has_doc"] = has_doc
        out, m, l = _triton_forward(q, k, v, topk_idx, valid, doc, fwd_cfg)
        ctx.has_doc = has_doc
        if any(t.requires_grad for t in (q, k, v)):
            ctx.save_for_backward(q, k, v, out, m, l, topk_idx, valid, doc)
        return out

    @staticmethod
    def backward(ctx, dO):
        q, k, v, out, m, l, topk_idx, valid, doc = ctx.saved_tensors
        _, bwd_cfg = _cfg_for(q)
        bwd_cfg["has_doc"] = ctx.has_doc
        dq, dk, dv = _triton_backward(q, k, v, dO, out, m, l, topk_idx, valid, doc, bwd_cfg)
        return dq.to(q.dtype), dk.to(q.dtype), dv.to(q.dtype), None, None, None, None


def triton_bsa_eligible(q: torch.Tensor, k: torch.Tensor) -> bool:
    """Whether the Triton fast path can handle this input."""
    if not HAS_TRITON or not q.is_cuda:
        return False
    if q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if q.dtype == torch.bfloat16 and torch.cuda.get_device_capability(q.device)[0] < 8:
        return False  # bf16 tensor-core dots need Ampere+
    return True
