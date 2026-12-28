"""Training objective of the draft head: feature regression + token cross-entropy."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CHUNK = 512  # positions per vocabulary projection


def _vocab_loss(pred, goal, weight, bias):
    """Summed cross-entropy and number of top-1 matches for one chunk of positions."""
    with torch.no_grad():
        p = torch.softmax(F.linear(goal.to(weight.dtype), weight, bias).float(), -1)
    logits = F.linear(pred.to(weight.dtype), weight, bias).float()
    ce = -(p * torch.log_softmax(logits, -1)).sum()
    return ce, (logits.argmax(-1) == p.argmax(-1)).sum()


def head_loss(head, lm_head, embed, hidden, ids, loss_mask, noise: float = 0.0, feat_weight: float = 1.0,
              generator=None):
    """hidden [B, T, H]: the frozen target's last hidden states for ids [B, T].

    loss_mask [B, T]: True where hidden[t] is a position worth learning (response, not padding).
    Head input index t uses (h_t, x_{t+1}) and is compared with h_{t+1}.
    Padding must be on the right: causal attention then never sees it from real tokens.
    """
    B, T = ids.shape
    feat, goal, m = hidden[:, :-1], hidden[:, 1:], loss_mask[:, 1:]
    if noise:  # EAGLE trick: at inference the head reads its own imperfect features
        feat = feat + (torch.rand(feat.shape, device=feat.device, dtype=feat.dtype, generator=generator) * 2 - 1) * noise
    pos = torch.arange(T - 1, device=ids.device).expand(B, -1)
    pred, _ = head(feat, embed(ids[:, 1:]).to(feat.dtype), pos)
    pred, goal = pred[m], goal[m]  # [N, H], only the useful positions
    # One FP32 score table for 4000 positions x 152k tokens takes 2.3 GB, and several are needed.
    # Work in chunks and recompute each chunk during backward instead of storing it.
    parts = [checkpoint(_vocab_loss, a, b, lm_head.weight, lm_head.bias, use_reentrant=False)
             for a, b in zip(pred.split(CHUNK), goal.split(CHUNK))]
    ce = sum(c for c, _ in parts) / len(pred)
    acc = sum(n for _, n in parts) / len(pred)
    l1 = F.smooth_l1_loss(pred.float(), goal.float())
    return ce + feat_weight * l1, {"ce": ce.item(), "l1": l1.item(), "top1": acc.item()}
