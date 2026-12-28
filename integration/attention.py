"""Use the Triton kernels inside a Hugging Face model during tree verification.

`kernel_attention(model)` swaps the attention function for one forward pass. On a GPU it calls
kernels.tree_attention; on a CPU it calls the PyTorch reference, so the logic is testable on a
laptop. `QuantCache` keeps old tokens in INT4 and the newest ones in FP16.

INT4 is lossy: with QuantCache the output can differ from FP16 greedy decoding.
"""
from __future__ import annotations

import contextlib
from dataclasses import fields

import torch
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from kernels.quant import GROUP, quantize_kv
from kernels.reference import tree_attention_ref

NAME = "specdec_tree"


def _attention(module, q, k, v, attention_mask, **kwargs):
    tree_mask = getattr(attention_mask, "tree_mask", None)
    if tree_mask is None:  # first layer: the last M columns are the tree tokens themselves
        tree_mask = attention_mask.tree_mask = attention_mask[0, 0, :, -q.shape[2]:] == 0
    if q.is_cuda:
        from kernels.tree_attention import tree_attention as fn
    else:
        fn = tree_attention_ref
    return fn(q, k, v, tree_mask, getattr(k, "quant", None)).transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS[NAME] = _attention


@contextlib.contextmanager
def kernel_attention(model):
    """Not thread safe: use one model from one thread at a time."""
    old = model.config._attn_implementation
    model.config._attn_implementation = NAME
    try:
        yield
    finally:
        model.config._attn_implementation = old


class QuantCache(DynamicCache):
    """key_cache/value_cache hold only the newest tokens; `offset` older ones are in INT4."""

    def __init__(self, window: int = GROUP):
        super().__init__()
        self.window, self.offset, self.quant = window, 0, []

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        k, v = super().update(key_states, value_states, layer_idx, cache_kwargs)
        if self.offset:
            k.quant = self.quant[layer_idx]  # read by _attention
        return k, v

    def compress(self):
        """Move whole groups of verified tokens to INT4, keeping at least `window` in FP16."""
        n = (self.key_cache[0].shape[2] - self.window) // GROUP * GROUP
        if n <= 0:
            return
        for i, (k, v) in enumerate(zip(self.key_cache, self.value_cache)):
            new = quantize_kv(k[:, :, :n], v[:, :, :n])
            if self.offset:
                old = self.quant[i]
                new = type(new)(*(torch.cat([getattr(old, f.name), getattr(new, f.name)], 2) for f in fields(new)))
                self.quant[i] = new
            else:
                self.quant.append(new)
            self.key_cache[i], self.value_cache[i] = k[:, :, n:].clone(), v[:, :, n:].clone()
        self.offset += n
