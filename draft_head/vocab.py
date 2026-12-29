"""Token ids sorted by how often they occur in the training answers.

    python -m draft_head.vocab --out checkpoints/draft_vocab.pt

The fast engine drafts only from the first N of them (tree/fast.py, draft_vocab). A rare word then costs
one missed draft, never a wrong answer. The counts come from training text, not from the benchmarks.
"""
import argparse
from pathlib import Path

import torch


def by_frequency(texts, size: int):
    """texts: lists of token ids. Returns (ids that occur, most frequent first; their counts)."""
    counts = torch.zeros(size, dtype=torch.long)
    for ids in texts:
        counts += torch.bincount(torch.tensor(ids, dtype=torch.long), minlength=size)
    order = counts.argsort(descending=True, stable=True)
    order = order[counts[order] > 0]
    return order, counts[order]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--examples", type=int, default=30_000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from draft_head.data import DATASET

    tok = AutoTokenizer.from_pretrained(args.target)
    chats = load_dataset(DATASET, split="train_sft").select(range(args.examples))["messages"]
    answers = [m[1]["content"] for m in chats if len(m) > 1]
    encoded = []
    for i in range(0, len(answers), 1000):
        encoded += tok(answers[i:i + 1000], add_special_tokens=False)["input_ids"]
    encoded.append([tok.eos_token_id] * len(answers))  # every answer ends with it
    ids, counts = by_frequency(encoded, len(tok))
    share = counts.cumsum(0) / counts.sum()
    for n in (4096, 8192, 16384, 32768):
        if n <= len(ids):
            print(f"the {n} most common tokens cover {100 * share[n - 1]:.2f} % of the answers")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ids, args.out)
    print(f"saved {len(ids)} ids to {args.out}")


if __name__ == "__main__":
    main()
