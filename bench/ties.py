"""Where do two engines' answers split, and was that a near-tie between two tokens?

    python -m bench.ties --texts bench/results/suite_texts.jsonl --skip 240 --engine tree

For every prompt whose answer differs from plain vLLM, this scores the common beginning with the
target and prints the gap between its two best next tokens. FP16 numbers from 16 to 32 are 0.0156
apart, so gaps of a few steps can flip through rounding. A large gap would mean a real bug.
"""
import argparse
import json
from pathlib import Path

import torch

from baseline.benchmark import RESULTS_DIR, append_csv


def first_split(a: list, b: list):
    """Index of the first difference, or None if the lists are equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def pairs(lines, engine):
    """(dataset, index, prompt, plain text, engine text) for every prompt both engines answered."""
    plain, other = {}, {}
    for r in map(json.loads, lines):
        key = (r["dataset"], r["index"])
        if r["engine"] == "vllm-plain":
            plain.setdefault(key, r)
        elif r["engine"] == engine:
            other.setdefault(key, r)
    return [(*k, plain[k]["prompt"], plain[k]["text"], other[k]["text"]) for k in plain if k in other]


@torch.inference_mode()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", type=Path, required=True)
    ap.add_argument("--skip", type=int, default=0, help="ignore this many first lines (older runs)")
    ap.add_argument("--engine", default="tree")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "ties.csv")
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    todo = pairs(args.texts.read_text(encoding="utf-8").splitlines()[args.skip:], args.engine)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).cuda().eval()
    rows = []
    for name, i, prompt, a, b in todo:
        if a == b:
            continue
        head = tok(tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False),
                   add_special_tokens=False)["input_ids"]
        end = [tok.eos_token_id]  # an answer that stopped earlier chose this token
        x, y = (tok(t, add_special_tokens=False)["input_ids"] + end for t in (a, b))
        pos = first_split(x, y)
        if pos is None:  # different characters, same tokens: nothing to score
            print(f"{name} {i}: different characters but the same tokens, not counted", flush=True)
            continue
        logits = model(torch.tensor([head + x[:pos]], device="cuda"), logits_to_keep=1).logits[0, -1].float()
        top = logits.topk(2)
        rows.append(dict(engine=args.engine, dataset=name, index=i, token=pos, top2_gap=round(float(top.values[0] - top.values[1]), 4),
                         split_is_top2=set(top.indices.tolist()) == {x[pos], y[pos]},
                         plain_token=repr(tok.decode([x[pos]])), engine_token=repr(tok.decode([y[pos]]))))
        print(*rows[-1].values(), flush=True)
    print(f"{len(rows)} of {len(todo)} answers differ")
    if rows:
        append_csv(args.out, list(rows[0]), rows)


if __name__ == "__main__":
    main()
