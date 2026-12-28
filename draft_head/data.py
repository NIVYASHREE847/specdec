"""Training text for the draft head: first turn of UltraChat conversations.

Hidden states are computed on the fly by the frozen target during training. Saving them
is not practical: 50k chats x ~500 tokens x 1536 values x 2 bytes is about 77 GB.
"""
from __future__ import annotations

import torch

DATASET = "HuggingFaceH4/ultrachat_200k"


def encode(tok, messages, max_len: int):
    """Return (ids, prompt_len) for one user/assistant exchange, or None if unusable."""
    if len(messages) < 2 or messages[0]["role"] != "user" or messages[1]["role"] != "assistant":
        return None
    prompt = tok.apply_chat_template(messages[:1], add_generation_prompt=True, tokenize=False)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(messages[1]["content"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    if len(p) > max_len // 2 or len(a) < 8:
        return None
    return (p + a)[:max_len], len(p)


def collate(items, pad_id: int):
    """Right-pad. loss_mask covers the response only, including the last prompt position,
    whose hidden state is what predicts the first response token."""
    T = max(len(ids) for ids, _ in items)
    ids = torch.full((len(items), T), pad_id, dtype=torch.long)
    att = torch.zeros_like(ids)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, (x, plen) in enumerate(items):
        ids[i, : len(x)] = torch.tensor(x)
        att[i, : len(x)] = 1
        mask[i, plen - 1: len(x)] = True
    return ids, att, mask


def batches(tok, batch_size: int, max_len: int, start: int = 0, limit: int | None = None):
    """Yield (index after this batch, batch). `start` resumes at the same example."""
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="train_sft")
    end = len(ds) if limit is None else min(limit, len(ds))
    buf = []
    for i in range(start, end):
        ex = encode(tok, ds[i]["messages"], max_len)
        if ex:
            buf.append(ex)
        if len(buf) == batch_size:
            yield i + 1, collate(buf, tok.pad_token_id)
            buf = []
    if buf:
        yield end, collate(buf, tok.pad_token_id)
