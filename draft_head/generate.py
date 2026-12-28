"""Speculative decoding with the draft head proposing a chain of k tokens (batch 1, greedy)."""
from __future__ import annotations

import torch
from transformers import DynamicCache

from draft_head.model import crop_past
from reference.specdec import SpecStats, _finish, verify_greedy


@torch.inference_mode()
def generate_with_head(target, head, input_ids: torch.Tensor, max_new_tokens: int, k: int = 4, eos_ids=()):
    base_model, lm_head, embed = target.model, target.lm_head, target.get_input_embeddings()
    hd = next(head.parameters()).dtype
    eos, stats = set(eos_ids), SpecStats()
    end = len(input_ids) + max_new_tokens
    cache = DynamicCache()

    # Prefill gives the first token and the features the head needs.
    h = base_model(input_ids=input_ids[None], past_key_values=cache, use_cache=True).last_hidden_state
    seq = torch.cat([input_ids, lm_head(h[:, -1:])[0].argmax(-1)])
    feats, past, seen = h, None, 0  # feats: true features at positions seen .. len(seq)-2

    while len(seq) < end and not (eos and int(seq[-1]) in eos):
        base = len(seq)
        kk = min(k, end - base - 1)
        drafted = []
        if kk:
            pos = torch.arange(seen, base - 1, device=seq.device)[None]
            out, past = head(feats.to(hd), embed(seq[seen + 1:base])[None].to(hd), pos, past=past)
            seen = base - 1  # the head cache now holds only verified positions
            chain, f = past, out[:, -1:]
            for i in range(kk):
                tok = lm_head(f.to(h.dtype))[0].argmax(-1)
                drafted.append(tok)
                if i + 1 < kk:
                    f, chain = head(f, embed(tok)[None].to(hd), pos.new_tensor([[base - 1 + i]]), past=chain)
        drafted = torch.cat(drafted) if drafted else seq[:0]

        feed = torch.cat([seq[-1:], drafted])
        h = base_model(input_ids=feed[None], past_key_values=cache, use_cache=True,
                       cache_position=torch.arange(base - 1, base - 1 + len(feed), device=seq.device)).last_hidden_state
        n, nxt = verify_greedy(lm_head(h)[0], drafted)
        seq = torch.cat([seq, drafted[:n], seq.new_tensor([nxt])])
        cache.crop(base + n)
        feats = h[:, : n + 1]
        past = crop_past(past, seen)
        if stats.record(seq[base:].tolist(), n, kk, eos):
            break
    return _finish(seq, len(input_ids), max_new_tokens, eos), stats
