"""Graph-safe static-cache attention (Triton 3.2); no host read of live length."""
import torch
import triton
import triton.language as tl


@triton.jit
def _static_attention(Q, K, V, N, MASK, OUT,
                      QH: tl.constexpr, QR: tl.constexpr, QD: tl.constexpr,
                      KH: tl.constexpr, KR: tl.constexpr, KD: tl.constexpr,
                      VH: tl.constexpr, VR: tl.constexpr, VD: tl.constexpr,
                      MR: tl.constexpr, MC: tl.constexpr,
                      M: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
                      BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    head = tl.program_id(0)
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    ch = tl.arange(0, BD)
    n = tl.load(N)
    q = tl.load(Q + head * QH + rows[:, None] * QR + ch[None, :] * QD,
                (rows[:, None] < M) & (ch[None, :] < D), other=0)
    maximum = tl.full((BM,), -float('inf'), tl.float32)
    total = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BD), tl.float32)
    for start in range(0, n + M, BN):
        cols = start + tl.arange(0, BN)
        live = cols < n + M
        k = tl.load(K + (head // R) * KH + cols[None, :] * KR + ch[:, None] * KD,
                    live[None, :] & (ch[:, None] < D), other=0)
        v = tl.load(V + (head // R) * VH + cols[:, None] * VR + ch[None, :] * VD,
                    live[:, None] & (ch[None, :] < D), other=0)
        ancestor = tl.load(MASK + rows[:, None] * MR + (cols[None, :] - n) * MC,
                           (rows[:, None] < M) & (cols[None, :] >= n) & live[None, :], other=0)
        allowed = (rows[:, None] < M) & live[None, :] & ((cols[None, :] < n) | ancestor)
        scores = tl.where(allowed, tl.dot(q, k) * (D ** -0.5), -float('inf'))
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        safe_max = tl.where(new_max == -float('inf'), 0., new_max)
        p = tl.exp(scores - safe_max[:, None])
        alpha = tl.exp(maximum - safe_max)
        total = total * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        maximum = new_max
    result = acc / tl.where(total > 0, total, 1)[:, None]
    tl.store(OUT + head * M * D + rows[:, None] * D + ch[None, :], result,
             (rows[:, None] < M) & (ch[None, :] < D))


def static_tree_attention(q, K, V, n, tree_mask):
    """q [HQ,M,D], K/V [HKV,CAP,D], device int64 scalar n, bool mask [M,M].

    Caller guarantees 0 <= n <= CAP-M. Strides, including sliced cache head
    strides, are passed unchanged. BF16 requires a GPU with BF16 support.
    """
    HQ, M, D = q.shape
    if (not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16)
            or K.dtype != q.dtype or V.dtype != q.dtype or K.shape != V.shape
            or K.shape[2] != D or HQ % K.shape[0] or M < 1 or K.shape[1] < M
            or tree_mask.shape != (M, M) or tree_mask.dtype != torch.bool
            or n.shape != () or n.dtype != torch.int64
            or any(t.device != q.device for t in (K, V, n, tree_mask))):
        raise ValueError("need CUDA FP16/BF16 Q/K/V, compatible GQA shapes, int64 scalar n and bool mask")
    out = torch.empty((HQ, M, D), device=q.device, dtype=q.dtype)
    _static_attention[(HQ, triton.cdiv(M, 16))](
        q, K, V, n, tree_mask, out, *q.stride(), *K.stride(), *V.stride(), *tree_mask.stride(),
        M, D, HQ // K.shape[0], max(16, triton.next_power_of_2(D)), 16, 64, num_warps=4)
    return out
