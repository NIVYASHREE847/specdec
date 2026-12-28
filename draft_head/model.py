"""Phase 4: EAGLE-style draft head.

Idea: do not run a separate small LLM. Reuse the target's last hidden state h_t, which
already summarises the text, and let ONE transformer layer predict the next one:

    input at position t :  h_t  and  embedding of the known next token x_{t+1}
    output              :  estimate of h_{t+1}
    target's lm_head    :  turns that estimate into scores for x_{t+2}

The embedding and lm_head are the target's own frozen weights, so only the fusion
layer and one decoder layer are trained.

Blank slot: vLLM's EAGLE code gives the head an all-zero input for the very first token,
because no earlier hidden state exists. That slot still takes part in attention. We do the
same, so a head trained here behaves the same way inside vLLM. The cache therefore holds
one entry more than the number of positions fed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class HeadConfig:
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    rope_theta: float = 1e6
    rms_eps: float = 1e-6

    @classmethod
    def from_target(cls, c) -> "HeadConfig":
        return cls(c.hidden_size, c.intermediate_size, c.num_attention_heads, c.num_key_value_heads,
                   getattr(c, "rope_theta", 1e4), c.rms_norm_eps)

    to_dict = asdict


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

    def forward(self, x):
        y = x if x.dtype == torch.float64 else x.float()  # FP16 squares overflow
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight).to(x.dtype)


def apply_rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """x [B, heads, T, D], pos [B, T]."""
    d = x.shape[-1]
    inv = theta ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = pos[:, None, :, None].float() * inv
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    a, b = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


class DraftHead(nn.Module):
    def __init__(self, cfg: HeadConfig):
        super().__init__()
        self.cfg = cfg
        h, self.hd = cfg.hidden_size, cfg.hidden_size // cfg.num_heads
        self.fuse = nn.Linear(2 * h, h)
        self.norm1, self.norm2 = RMSNorm(h, cfg.rms_eps), RMSNorm(h, cfg.rms_eps)
        self.q = nn.Linear(h, cfg.num_heads * self.hd)
        self.k = nn.Linear(h, cfg.num_kv_heads * self.hd)
        self.v = nn.Linear(h, cfg.num_kv_heads * self.hd)
        self.o = nn.Linear(cfg.num_heads * self.hd, h, bias=False)
        self.gate = nn.Linear(h, cfg.intermediate_size, bias=False)
        self.up = nn.Linear(h, cfg.intermediate_size, bias=False)
        self.down = nn.Linear(cfg.intermediate_size, h, bias=False)

    def forward(self, feat, next_emb, pos, mask=None, past=None):
        """feat, next_emb [B, T, H]; pos [B, T].

        mask: bool, broadcastable to [B, 1, T, past+T], True = may attend. None = causal.
        past: (k, v) from earlier calls; without it the blank slot is added first. Returns (predicted features, new past).
        """
        B, T, _ = feat.shape
        c = self.cfg
        x = self.fuse(torch.cat([feat, next_emb], -1))
        first = past is None
        if first:
            x = torch.cat([torch.zeros_like(x[:, :1]), x], 1)
            pos = torch.cat([pos[:, :1] - 1, pos], 1)
            T += 1
            if mask is not None:  # visible to everyone; sees only itself
                mask = F.pad(F.pad(mask, (1, 0), value=True), (0, 0, 1, 0), value=False)
                mask[..., 0, 0] = True
        n = self.norm1(x)
        q = apply_rope(self.q(n).view(B, T, c.num_heads, self.hd).transpose(1, 2), pos, c.rope_theta)
        k = apply_rope(self.k(n).view(B, T, c.num_kv_heads, self.hd).transpose(1, 2), pos, c.rope_theta)
        v = self.v(n).view(B, T, c.num_kv_heads, self.hd).transpose(1, 2)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        new_past = (k, v)
        if mask is None:
            S = k.shape[2]
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
        r = c.num_heads // c.num_kv_heads
        a = F.scaled_dot_product_attention(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1), attn_mask=mask)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, -1))
        n = self.norm2(x)
        x = x + self.down(F.silu(self.gate(n)) * self.up(n))
        return (x[:, 1:] if first else x), new_past


def crop_past(past, length: int):
    """Keep the blank slot and the first `length` positions."""
    return None if past is None or length == 0 else (past[0][:, :, :length + 1], past[1][:, :, :length + 1])


def save_head(head: DraftHead, path, **extra) -> None:
    torch.save({"config": asdict(head.cfg), "state_dict": head.state_dict(), **extra}, path)


def load_head(path, device="cpu", dtype=torch.float32) -> DraftHead:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    head = DraftHead(HeadConfig(**ck["config"]))
    head.load_state_dict(ck["state_dict"])
    return head.to(device=device, dtype=dtype).eval()
