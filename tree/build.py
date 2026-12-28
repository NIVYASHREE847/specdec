"""Breadth-first fixed and confidence-adaptive draft trees."""
from dataclasses import dataclass
import math

import torch

from tree.masks import ancestor_matrix, position_ids


@dataclass
class Node:
    token: int
    parent: int
    depth: int
    log_prob: float


def select_children(logits, parents, path_scores, depth, remaining, *, width=None,
                    threshold=0.05, depth_cap=32):
    """Rank cumulative probabilities globally; adaptive depth one has a top-1 fallback."""
    if remaining <= 0:
        return []
    if logits.dtype != torch.float64:
        logits = logits.float()  # FP16 is too coarse to rank path probabilities
    scores = logits.log_softmax(-1)
    scores = scores + scores.new_tensor(path_scores)[:, None]
    if width is not None:
        scores, tokens = scores.topk(min(width, scores.shape[-1]), dim=-1)
    else:
        tokens = torch.arange(scores.shape[-1], device=scores.device).expand_as(scores)
    flat = scores.flatten()
    limit = min(remaining, flat.numel(), depth_cap if width is None else remaining)
    values, indices = flat.topk(limit)
    cutoff = -math.inf if threshold == 0 else math.log(threshold)
    nodes = []
    for value, index in zip(values.tolist(), indices.tolist()):
        if width is None and value < cutoff and not (depth == 1 and not nodes):
            break
        row, col = divmod(index, scores.shape[-1])
        nodes.append(Node(int(tokens[row, col]), parents[row], depth, value))
    return nodes


@torch.inference_mode()
def build_tree(head, lm_head, embed, root_feature, past, base_position, *,
               budget=16, widths=(4, 2, 2, 1), adaptive=False, threshold=0.05,
               max_depth=4, depth_cap=16, eos_ids=()):
    """Draft one level per head call, then keep adaptive nodes across all depths.

    Expected acceptance is the sum of path probabilities. Keep the best budget
    nodes, favouring earlier (parent) nodes on ties. A child's score cannot exceed
    its parent's, so only retained nodes above the budget cutoff need expansion.
    Draft cache indices stay separate from the final, reindexed tree.
    """
    if budget < 0 or max_depth < 0 or depth_cap < 1 or not 0 <= threshold <= 1:
        raise ValueError("invalid tree limits")
    if any(w < 1 for w in widths):
        raise ValueError("widths must be positive")
    nodes, frontier, features = [], [-1], root_feature
    kept, cached = [], []
    prefix = 0 if past is None else past[0].shape[2]
    device, dtype = root_feature.device, root_feature.dtype
    target_dtype = next(lm_head.parameters()).dtype
    levels = max_depth if adaptive else min(max_depth, len(widths))
    eos = set(eos_ids)
    for depth in range(1, levels + 1):
        logits = lm_head(features.to(target_dtype))[0]
        children = select_children(logits, frontier,
                                   [0.0 if p == -1 else nodes[p].log_prob for p in frontier],
                                   depth, budget if adaptive else budget - len(nodes),
                                   width=None if adaptive else widths[depth - 1],
                                   threshold=threshold, depth_cap=depth_cap)
        if not children:
            break
        start = len(nodes)
        nodes.extend(children)
        if adaptive:
            kept = sorted(sorted(range(len(nodes)), key=lambda i: -nodes[i].log_prob)[:budget])
            if depth == levels:
                break
            cutoff = min(nodes[i].log_prob for i in kept) if len(kept) == budget else -math.inf
            expand = [i for i in kept if i >= start and nodes[i].token not in eos
                      and nodes[i].log_prob > cutoff
                      and (threshold == 0 or nodes[i].log_prob >= math.log(threshold))]
            if not expand:
                break
            parent_rows = {p: i for i, p in enumerate(frontier)}
            feat = features[:, [parent_rows[nodes[i].parent] for i in expand]]
            tokens = torch.tensor([nodes[i].token for i in expand], device=device)
            visible = ancestor_matrix([n.parent for n in nodes], device)[expand][:, cached + expand]
            mask = torch.cat([torch.ones(len(expand), prefix, dtype=torch.bool, device=device), visible], -1)
            features, past = head(feat, embed(tokens)[None].to(dtype),
                                  position_ids([depth - 1] * len(expand), base_position, device),
                                  mask=mask[None, None], past=past)
            cached.extend(expand)
            frontier = expand
            continue
        if depth == levels or len(nodes) == budget:
            break
        keep = [i for i, n in enumerate(children) if n.token not in eos]
        if not keep:
            break
        # Include even EOS leaves in this level's cache so node indices stay aligned.
        parent_rows = {p: i for i, p in enumerate(frontier)}
        feat = features[:, [parent_rows[n.parent] for n in children]]
        tokens = torch.tensor([n.token for n in children], device=device)
        visible = ancestor_matrix([n.parent for n in nodes], device)[start:]
        mask = torch.cat([torch.ones(len(children), prefix, dtype=torch.bool, device=device), visible], -1)
        predicted, past = head(feat, embed(tokens)[None].to(dtype),
                               position_ids([depth - 1] * len(children), base_position, device),
                               mask=mask[None, None], past=past)
        frontier = [start + i for i in keep]
        features = predicted[:, keep]
    if adaptive:
        indices = {-1: -1, **{old: new for new, old in enumerate(kept)}}
        return [Node(nodes[i].token, indices[nodes[i].parent], nodes[i].depth, nodes[i].log_prob)
                for i in kept]
    return nodes
