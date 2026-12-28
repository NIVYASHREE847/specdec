"""Phase 6: one fused Triton kernel for tree attention, optionally over an INT4 KV cache.

Why fused? The PyTorch route builds a full mask, stores all attention scores and (for a
quantized cache) first writes a dequantized FP16 copy of the cache. Here one GPU program
walks over the cache block by block and does everything in registers:
    load block -> dequantize -> scores -> mask -> online softmax -> accumulate output

Online softmax: softmax needs the maximum and the sum over ALL keys, but we see one block
at a time. Keep a running maximum m, sum l and output acc. When a block raises the maximum,
rescale the old results by exp(m_old - m_new). The final answer is acc / l, the same as an
ordinary softmax.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kernels.quant import GROUP, QuantKV

NEG = -1.0e30  # finite "minus infinity": a fully masked first block must not create NaN


@triton.jit
def _online_softmax_step(q, k, v, allowed, scale, m, l, acc):
    s = tl.dot(q, k) * scale  # [BM, BN], accumulated in fp32
    s = tl.where(allowed, s, -1.0e30)
    m_new = tl.maximum(m, tl.max(s, 1))
    p = tl.exp(s - m_new[:, None])
    alpha = tl.exp(m - m_new)
    l = l * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l, acc


@triton.jit
def _attention_kernel(
    Q, K, V, MASK, OUT,
    QK, QK_SCALE, QK_LOW, QV, QV_SCALE, QV_LOW,
    M, N, S, SQ, scale,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, QUANT: tl.constexpr,
):
    bh = tl.program_id(0)
    head = bh % HQ
    kv = (bh // HQ) * HKV + head // (HQ // HKV)  # several query heads share one KV head
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    ch = tl.arange(0, D)
    row_ok = rows < M

    q = tl.load(Q + bh * M * D + rows[:, None] * D + ch[None, :], mask=row_ok[:, None], other=0.0)
    m = tl.full([BM], -1.0e30, tl.float32)
    l = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)

    if QUANT:
        half = D // 2
        byte = ch % half
        shift = tl.where(ch >= half, 4, 0)
        for start in range(0, SQ, BN):  # SQ is a multiple of BN = one key group per block
            cols = start + tl.arange(0, BN)
            g = kv * (SQ // BN) * D + (start // BN) * D + ch
            ks = tl.load(QK_SCALE + g).to(tl.float32)
            kl = tl.load(QK_LOW + g).to(tl.float32)
            kb = tl.load(QK + kv * SQ * half + cols[None, :] * half + byte[:, None]).to(tl.int32)
            k = ((kb >> shift[:, None]) & 15).to(tl.float32) * ks[:, None] + kl[:, None]
            t = kv * SQ + cols
            vs = tl.load(QV_SCALE + t).to(tl.float32)
            vl = tl.load(QV_LOW + t).to(tl.float32)
            vb = tl.load(QV + kv * SQ * half + cols[:, None] * half + byte[None, :]).to(tl.int32)
            v = ((vb >> shift[None, :]) & 15).to(tl.float32) * vs[:, None] + vl[:, None]
            allowed = row_ok[:, None] | (cols[None, :] >= 0)  # prefix: always visible
            m, l, acc = _online_softmax_step(q, k.to(q.dtype), v.to(q.dtype), allowed, scale, m, l, acc)

    P = S - N  # FP16 prefix length
    for start in range(0, S, BN):
        cols = start + tl.arange(0, BN)
        col_ok = cols < S
        k = tl.load(K + kv * S * D + cols[None, :] * D + ch[:, None], mask=col_ok[None, :], other=0.0)
        v = tl.load(V + kv * S * D + cols[:, None] * D + ch[None, :], mask=col_ok[:, None], other=0.0)
        in_tree = (cols >= P) & col_ok
        anc = tl.load(MASK + rows[:, None] * N + (cols[None, :] - P), mask=row_ok[:, None] & in_tree[None, :], other=0)
        allowed = col_ok[None, :] & ((cols[None, :] < P) | (anc != 0))
        m, l, acc = _online_softmax_step(q, k, v, allowed, scale, m, l, acc)

    out = (acc / l[:, None]).to(OUT.dtype.element_ty)
    tl.store(OUT + bh * M * D + rows[:, None] * D + ch[None, :], out, mask=row_ok[:, None])


def tree_attention(q, k, v, tree_mask, quant: QuantKV | None = None) -> torch.Tensor:
    """Same arguments and result as kernels.reference.tree_attention_ref, on a CUDA GPU."""
    B, HQ, M, D = q.shape
    HKV, S = k.shape[1], k.shape[2]
    if D & (D - 1) or HQ % HKV or tree_mask.shape[0] != M or tree_mask.shape[1] > S:
        raise ValueError("need: D a power of two, HQ divisible by HKV, tree_mask [M, N] with N <= S")
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    mask = tree_mask.to(torch.uint8).contiguous()
    out = torch.empty_like(q)
    BM = 16 if M <= 16 else 32
    z = quant
    parts = (z.k, z.k_scale, z.k_low, z.v, z.v_scale, z.v_low) if z else (q,) * 6  # unused if no quant
    _attention_kernel[(B * HQ, triton.cdiv(M, BM))](
        q, k, v, mask, out, *parts, M, tree_mask.shape[1], S, z.length if z else 0, D ** -0.5,
        HQ=HQ, HKV=HKV, D=D, BM=BM, BN=GROUP, QUANT=z is not None,
    )
    return out
