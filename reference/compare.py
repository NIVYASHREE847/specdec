"""Phase 3 check on a real GPU: speculative vs plain greedy decoding (PyTorch, batch 1).

Reports identical-output count, acceptance length tau and speed. This compares our
PyTorch loop with our PyTorch loop. It is NOT a comparison with vLLM.

    python -m reference.compare                  # Qwen2.5-1.5B target, 0.5B draft
    python -m reference.compare --k 2 4 6

Identity in FP16: a one-token pass and a (k+1)-token pass use different kernels and
round differently. When the two best tokens are almost tied, the argmax can flip. Every
mismatch is therefore printed with the gap between the target's two best logits.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

from baseline.benchmark import DEFAULT_PROMPTS, RESULTS_DIR, append_csv, load_prompts
from reference.specdec import generate_plain, generate_speculative

FIELDS = [
    "timestamp_utc", "gpu_name", "dtype", "target", "draft", "k", "batch_size", "prompts", "max_tokens",
    "warmup_runs", "runs", "plain_tok_s", "spec_tok_s", "speedup_vs_pytorch_plain",
    "tau", "acceptance_rate", "identical_outputs",
]


def first_difference(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


@torch.inference_mode()
def top2_gap(model, ids: torch.Tensor, out: torch.Tensor, pos: int) -> float:
    seq = torch.cat([ids, out[:pos]])
    top = model(seq[None], logits_to_keep=1).logits[0, -1].float().topk(2).values
    return float(top[0] - top[1])


def timed(fn, prompts, device):
    """Run fn on every prompt. Returns (outputs, tokens per second)."""
    outs, n = [], 0
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for ids in prompts:
        outs.append(fn(ids))
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n = sum(len(o[0]) for o in outs)
    return outs, n / dt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 4, 6])
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "reference_specdec.csv")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.dtype != "auto":
        dtype = getattr(torch, args.dtype)
    elif device == "cpu":
        dtype = torch.float32
    else:
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    tok = AutoTokenizer.from_pretrained(args.target)
    load = lambda name: AutoModelForCausalLM.from_pretrained(  # noqa: E731
        name, torch_dtype=dtype, attn_implementation="sdpa").to(device).eval()
    target, draft = load(args.target), load(args.draft)

    # one prompt from each category block instead of the first N of one category
    all_prompts = load_prompts(DEFAULT_PROMPTS)
    step = max(1, len(all_prompts) // args.num_prompts)
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], add_generation_prompt=True,
                                return_tensors="pt")[0].to(device)
        for p in all_prompts[::step][: args.num_prompts]
    ]

    def repeat(fn):
        for _ in range(args.warmup):
            timed(fn, prompts[:2], device)
        speeds = []
        for _ in range(args.runs):
            outs, s = timed(fn, prompts, device)
            speeds.append(s)
        return outs, statistics.median(speeds)

    plain, plain_s = repeat(lambda ids: (generate_plain(target, ids, args.max_tokens), None))
    print(f"plain greedy: {plain_s:.1f} tok/s", flush=True)

    rows = []
    for k in args.k:
        spec, spec_s = repeat(lambda ids: generate_speculative(target, draft, ids, args.max_tokens, k=k))
        same = 0
        for i, ((a, _), (b, _)) in enumerate(zip(plain, spec)):
            pos = first_difference(a.tolist(), b.tolist())
            if pos is None:
                same += 1
            else:
                print(f"  k={k} prompt {i}: differs at token {pos}, top-2 logit gap {top2_gap(target, prompts[i], a, pos):.4f}")
        acc = sum(sum(s.accepted) for _, s in spec)
        steps = sum(s.target_calls for _, s in spec)
        emitted = sum(sum(s.emitted) for _, s in spec)
        drafted = sum(sum(s.drafted) for _, s in spec)
        rows.append({
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu_name": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "dtype": str(dtype).split(".")[-1], "target": args.target, "draft": args.draft,
            "k": k, "batch_size": 1, "prompts": len(prompts), "max_tokens": args.max_tokens,
            "warmup_runs": args.warmup, "runs": args.runs, "plain_tok_s": plain_s, "spec_tok_s": spec_s,
            "speedup_vs_pytorch_plain": spec_s / plain_s, "tau": emitted / steps,
            "acceptance_rate": acc / drafted if drafted else 0.0, "identical_outputs": f"{same} of {len(prompts)}",
        })
        r = rows[-1]
        print(f"k={k}: {spec_s:.1f} tok/s ({r['speedup_vs_pytorch_plain']:.2f}x) tau={r['tau']:.2f} "
              f"accept={r['acceptance_rate']:.2f} identical={r['identical_outputs']}", flush=True)
    append_csv(args.out, FIELDS, rows)
    print(f"appended {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
