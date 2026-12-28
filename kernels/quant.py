"""INT4 KV-cache format (T4 has no FP8, so INT4 is the format we develop with).

Asymmetric 4-bit: x ~ code * scale + low, code in 0..15.
  keys    one (scale, low) per CHANNEL for each group of G tokens. A few key channels are
          always large; sharing a scale across channels would crush the small ones.
  values  one (scale, low) per TOKEN, because values vary more from token to token.
Two codes share a byte: byte j holds channel j (low bits) and channel j + D/2 (high bits).
The most recent tokens stay in FP16 and are not handled here.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

GROUP = 64  # tokens per key group; also the block size of the Triton kernel


@dataclass
class QuantKV:
    """Tensors for S quantized tokens; S is a multiple of GROUP. H = number of KV heads."""
    k: torch.Tensor  # uint8 [B, H, S, D/2]
    k_scale: torch.Tensor  # fp16 [B, H, S/GROUP, D]
    k_low: torch.Tensor
    v: torch.Tensor  # uint8 [B, H, S, D/2]
    v_scale: torch.Tensor  # fp16 [B, H, S]
    v_low: torch.Tensor

    @property
    def length(self) -> int:
        return self.k.shape[2]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in vars(self).values())


def pack(codes: torch.Tensor) -> torch.Tensor:
    lo, hi = codes.to(torch.uint8).chunk(2, -1)
    return lo | (hi << 4)


def unpack(packed: torch.Tensor) -> torch.Tensor:
    return torch.cat([packed & 15, packed >> 4], -1)


def _quantize(x: torch.Tensor, dim: int):
    low, high = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
    # Round the stored parameters first, so that codes match what the reader will use.
    low = low.half()
    scale = ((high - low.to(x.dtype)) / 15).clamp(min=1e-6).half()
    # Rounding the scale up must not push the largest value beyond FP16 (65504).
    scale = torch.where(low.float() + 15 * scale.float() > 65504, scale.float() * (1 - 2**-10), scale.float()).half()
    code = ((x - low.to(x.dtype)) / scale.to(x.dtype)).round().clamp(0, 15)
    return code, scale, low


def quantize_kv(k: torch.Tensor, v: torch.Tensor) -> QuantKV:
    """k, v [B, H, S, D] with S a multiple of GROUP and D even."""
    B, H, S, D = k.shape
    if S % GROUP or D % 2:
        raise ValueError(f"S must be a multiple of {GROUP} and D even, got S={S}, D={D}")
    kc, ks, kl = _quantize(k.float().view(B, H, S // GROUP, GROUP, D), 3)
    vc, vs, vl = _quantize(v.float(), -1)
    return QuantKV(pack(kc.view(B, H, S, D)), ks.squeeze(3), kl.squeeze(3), pack(vc), vs.squeeze(-1), vl.squeeze(-1))


def dequantize_kv(q: QuantKV, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    k = unpack(q.k).float() * q.k_scale.float().repeat_interleave(GROUP, 2) + q.k_low.float().repeat_interleave(GROUP, 2)
    v = unpack(q.v).float() * q.v_scale.float()[..., None] + q.v_low.float()[..., None]
    return k.to(dtype), v.to(dtype)
