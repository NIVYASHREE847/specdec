"""PyTorch reference for the Triton kernels: simple, FP32, used by the tests."""
from __future__ import annotations

import torch

from kernels.quant import QuantKV, dequantize_kv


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
