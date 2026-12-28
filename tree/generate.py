"""One-pass tree verification and exact accepted-path cache compaction."""
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache

from draft_head.model import crop_past
from integration.attention import QuantCache, kernel_attention
from tree.build import build_tree
from tree.masks import attention_mask, position_ids


@dataclass
class TreeStats:
    accepted: list[int] = field(default_factory=list)
    drafted: list[int] = field(default_factory=list)
    depths: list[int] = field(default_factory=list)
    widths: list[list[int]] = field(default_factory=list)
    paths: list[list[int]] = field(default_factory=list)
    produced: list[int] = field(default_factory=list)
    target_calls: int = 0

    @property
    def tau(self):
        """Tokens per verification pass, excluding prefill; EOS need not add a bonus."""
        return sum(self.produced) / len(self.produced) if self.produced else 0.0


def gather_path(cache, prefix_length, path):
    """Compact in place: gather O(path) temporaries, never copy the whole prefix.

    Each layer copies only accepted K/V entries into the suffix, then crops by
    views. The next model append still copies O(prefix) through DynamicCache.cat.
    path indexes the speculative suffix, not the verified prefix.
    """
    for keys, values in zip(cache.key_cache, cache.value_cache):
        index = torch.tensor(path, dtype=torch.long, device=keys.device) + prefix_length
        for tensor in (keys, values):
            selected = tensor.index_select(2, index)
            tensor[:, :, prefix_length:prefix_length + len(path)].copy_(selected)
    cache.crop(prefix_length + len(path))
    return cache


def walk_tree(nodes, logits, eos_ids=()):
    """Logit row zero follows the anchor; row i+1 follows node i."""
    children = {}
    for i, node in enumerate(nodes):
        children.setdefault(node.parent, {})[node.token] = i
    best, path, tokens, parent = logits.argmax(-1).tolist(), [], [], -1
    while True:
        token = best[parent + 1]
        child = children.get(parent, {}).get(token)
        tokens.append(token)
        if child is not None:
            path.append(child)
        if child is None or token in eos_ids:
            return path, tokens
        parent = child


@torch.inference_mode()
def generate_with_tree(target, head, input_ids, max_new_tokens, *, budget=16,
                       widths=(4, 2, 2, 1), adaptive=False, threshold=0.05,
                       max_depth=4, depth_cap=16, eos_ids=(), on_step=None,
                       attention="sdpa", kv="fp16"):
    """Greedy batch-one decoding; depth reserves room for the target bonus token.

    on_step(new_tokens, accepted, rejected_tokens) is called after the prefill and after
    every step, for streaming. If it returns False, generation stops early.
    attention: "sdpa" (PyTorch) or "kernel" (our Triton kernel) for the verification pass.
    kv: "fp16", or "int4" to store old tokens in 4 bits (lossy; needs attention="kernel").
    """
    if input_ids.ndim != 1 or len(input_ids) == 0 or max_new_tokens < 0:
        raise ValueError("need a nonempty 1-D prompt and nonnegative token limit")
    if budget < 0 or max_depth < 0 or depth_cap < 1 or not 0 <= threshold <= 1:
        raise ValueError("invalid tree limits")
    if any(w < 1 for w in widths):
        raise ValueError("widths must be positive")
    if attention not in ("sdpa", "kernel") or kv not in ("fp16", "int4") or (kv == "int4" and attention != "kernel"):
        raise ValueError("attention is sdpa or kernel, kv is fp16 or int4, and int4 needs the kernel")
    stats = TreeStats()
    if max_new_tokens == 0:
        return input_ids[:0], stats
    base_model, lm_head, embed = target.model, target.lm_head, target.get_input_embeddings()
    hd, device = next(head.parameters()).dtype, input_ids.device
    cache, eos = QuantCache() if kv == "int4" else DynamicCache(), set(eos_ids)
    backend = kernel_attention if attention == "kernel" else nullcontext
    h = base_model(input_ids=input_ids[None], past_key_values=cache, use_cache=True).last_hidden_state
    if kv == "int4":
        cache.compress()
    seq = torch.cat([input_ids, lm_head(h[:, -1:])[0].argmax(-1)])
    feats, past, seen = h, None, 0
    end = len(input_ids) + max_new_tokens
    if on_step and on_step([int(seq[-1])], 0, []) is False:
        return seq[len(input_ids):], stats
    while len(seq) < end and int(seq[-1]) not in eos:
        base = len(seq)
        depth = min(max_depth, end - base - 1)
        nodes = []
        if depth > 0 and budget > 0:
            out, past = head(feats.to(hd), embed(seq[seen + 1:base])[None].to(hd),
                             torch.arange(seen, base - 1, device=device)[None], past=past)
            seen = base - 1
            nodes = build_tree(head, lm_head, embed, out[:, -1:], past, base - 1,
                               budget=budget, widths=widths, adaptive=adaptive, threshold=threshold,
                               max_depth=depth, depth_cap=depth_cap, eos_ids=eos)
        feed = torch.cat([seq[-1:], seq.new_tensor([n.token for n in nodes])])
        parents = [-1] + [n.parent + 1 for n in nodes]
        depths = [0] + [n.depth for n in nodes]
        with backend(target):
            h = base_model(input_ids=feed[None], past_key_values=cache, use_cache=True,
                           attention_mask=attention_mask(parents, base - 1, h.dtype, device),
                           position_ids=position_ids(depths, base - 1, device),
                           cache_position=torch.arange(base - 1, base - 1 + len(feed), device=device)).last_hidden_state
        path, tokens = walk_tree(nodes, lm_head(h)[0], eos)
        stats.target_calls += 1
        stats.accepted.append(len(path))
        stats.drafted.append(len(nodes))
        stats.depths.append(max(depths))
        stats.widths.append([sum(n.depth == d for n in nodes) for d in range(1, max(depths) + 1)])
        stats.paths.append(path)
        stats.produced.append(len(tokens))
        seq = torch.cat([seq, seq.new_tensor(tokens)])
        gather_path(cache, base - getattr(cache, "offset", 0), path)
        if kv == "int4":
            cache.compress()
        feats = h[:, [0] + [i + 1 for i in path]]
        past = crop_past(past, seen)
        if on_step:
            used = set(path)
            if on_step(tokens, len(path), [n.token for i, n in enumerate(nodes) if i not in used]) is False:
                break
    return seq[len(input_ids):], stats
