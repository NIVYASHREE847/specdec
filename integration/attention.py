"""Use the Triton kernels inside a Hugging Face model during tree verification.

`kernel_attention(model)` swaps the attention function for one forward pass. On a GPU it calls
kernels.tree_attention; on a CPU it calls the PyTorch reference, so the logic is testable on a
laptop. `QuantCache` keeps old tokens in INT4 and the newest ones in FP16.

`int4_history(model, prompt_lens)` gives the same view of the past in ONE pass over a whole text.
Training uses it, so the draft head learns from the features it will see with the INT4 cache.

INT4 is lossy: with QuantCache the output can differ from FP16 greedy decoding.
"""
from __future__ import annotations

import contextlib
from dataclasses import fields

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from kernels.quant import GROUP, dequantize_kv, quantize_kv
from kernels.reference import tree_attention_ref

NAME = "specdec_tree"


def _attention(module, q, k, v, attention_mask, **kwargs):
    if q.shape[0] != 1:  # the kernels see one shared mask and no padding
        raise ValueError("the tree decoder works on one text at a time (batch size 1)")
    tree_mask = getattr(attention_mask, "tree_mask", None)
    if tree_mask is None:  # first layer: the last M columns are the tree tokens themselves
        tree_mask = attention_mask.tree_mask = attention_mask[0, 0, :, -q.shape[2]:] == 0
    if q.is_cuda:
        from kernels.tree_attention import tree_attention as fn
    else:
        fn = tree_attention_ref
    return fn(q, k, v, tree_mask, getattr(k, "quant", None)).transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS[NAME] = _attention
TRAIN_NAME = "specdec_int4_history"


def reads_int4(T: int, prompt_lens: torch.Tensor, window: int = GROUP) -> torch.Tensor:
    """[B, T, T] bool: position t reads token s from INT4 (True) or FP16 (False).

    Same rule as QuantCache.compress when tokens arrive one at a time: a whole group moves to
    INT4 once `window` newer tokens exist. A decoding step that accepts several tokens compresses
    only after the step, so a few tokens after a group boundary still see that group in FP16.
    Training cannot know where steps end and ignores this small difference. The prompt itself is processed before any compression.
    """
    t = torch.arange(T, device=prompt_lens.device)
    group_end = (t // GROUP + 1) * GROUP
    return (group_end[None, None] + window <= t[None, :, None]) & (t[None, :, None] >= prompt_lens[:, None, None])


def _int4_history_attention(module, q, k, v, attention_mask, **kwargs):
    """Every position sees its old tokens in INT4 and its recent ones in FP16, under one softmax."""
    T, n = k.shape[2], k.shape[2] // GROUP * GROUP
    old = reads_int4(T, module.config.specdec_prompt_lens)
    mask = ~old & torch.ones(T, T, dtype=torch.bool, device=k.device).tril()
    if n:  # groups are whole before anyone reads them, so the incomplete last group is never needed
        qk, qv = dequantize_kv(quantize_kv(k[:, :, :n], v[:, :, :n]), k.dtype)
        k, v, mask = torch.cat([qk, k], 2), torch.cat([qv, v], 2), torch.cat([old[:, :, :n], mask], 2)
    r = q.shape[1] // k.shape[1]
    out = F.scaled_dot_product_attention(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1), attn_mask=mask[:, None])
    return out.transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS[TRAIN_NAME] = _int4_history_attention


@contextlib.contextmanager
def int4_history(model, prompt_lens: torch.Tensor):
    """For a full pass without a cache over right-padded texts. Not thread safe."""
    old = model.config._attn_implementation
    model.config._attn_implementation, model.config.specdec_prompt_lens = TRAIN_NAME, prompt_lens
    try:
        yield
    finally:
        model.config._attn_implementation = old
        del model.config.specdec_prompt_lens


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
