"""PyTorch reference for the Triton kernels: simple, FP32, used by the tests."""
from __future__ import annotations

import torch

from kernels.quant import QuantKV, dequantize_kv


def static_tree_attention_ref(q, K, V, n, tree_mask):
    """Static cache attention; require 0 <= n <= CAP - M. Empty rows return zero."""
    M, D = q.shape[-2:]
    cols = torch.arange(K.shape[1], device=q.device)
    live = cols < n + M
    step = (cols - n).clamp(0, M - 1)
    allowed = (cols < n)[None] | (live[None] & tree_mask[:, step])
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    r = q.shape[0] // K.shape[0]
    # Mask before matmul: zero probabilities alone do not suppress NaN values.
    k = K.to(dtype).masked_fill(~live[None, :, None], 0).repeat_interleave(r, 0)
    v = V.to(dtype).masked_fill(~live[None, :, None], 0).repeat_interleave(r, 0)
    scores = (q.to(dtype) @ k.transpose(-1, -2)) * D ** -0.5
    scores = scores.masked_fill(~allowed, -torch.inf)
    scores = torch.where(allowed.any(-1)[None, :, None], scores, 0)
    p = scores.softmax(-1).masked_fill(~allowed, 0)
    return (p @ v).to(q.dtype)


def tree_attention_ref(q, k, v, tree_mask, quant: QuantKV | None = None):
    """Attention of M tree tokens over [quantized prefix | FP16 prefix | tree tokens].

    q [B, Hq, M, D]; k, v [B, Hkv, S, D], whose last N entries are the tree tokens.
    tree_mask: bool [M, N], True = the column is an ancestor of the row, or the row itself.
    All prefix tokens are visible to every tree token.
    """
    out_dtype = q.dtype
    k, v = k.float(), v.float()
    if quant is not None:
        qk, qv = dequantize_kv(quant)
        k, v = torch.cat([qk, k], 2), torch.cat([qv, v], 2)
    r = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
    M, N = tree_mask.shape
    allowed = torch.cat([tree_mask.new_ones(M, k.shape[2] - N), tree_mask], 1)
    s = q.float() @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    return (s.masked_fill(~allowed, float("-inf")).softmax(-1) @ v).to(out_dtype)
