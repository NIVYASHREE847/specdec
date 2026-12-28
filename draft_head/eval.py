"""Acceptance length tau of the trained head on MT-Bench (first turns, greedy, batch 1).

    python -m draft_head.eval --head checkpoints/head/last.pt

tau = mean tokens per target forward pass. Plain decoding has tau = 1.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from baseline.benchmark import RESULTS_DIR, append_csv
from draft_head.generate import generate_with_head
from draft_head.model import load_head
from reference.compare import first_difference, top2_gap
from reference.specdec import generate_plain

FIELDS = ["timestamp_utc", "gpu_name", "dtype", "target", "head", "head_step", "method", "k", "prompts", "max_tokens",
          "tau", "acceptance_rate", "identical_outputs"]


def mt_bench_prompts():
    from datasets import load_dataset

    return [r["prompt"][0] for r in load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--num-prompts", type=int, default=80)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "tau.csv")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ck = torch.load(args.head, map_location="cpu", weights_only=True)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    tok = AutoTokenizer.from_pretrained(ck["target"])
    target = AutoModelForCausalLM.from_pretrained(ck["target"], torch_dtype=dtype).to("cuda").eval()
    head = load_head(args.head, "cuda", dtype)
    eos = {tok.eos_token_id}
    prompts = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt")[0].cuda()
               for p in mt_bench_prompts()[: args.num_prompts]]
    plain = [generate_plain(target, p, args.max_tokens, eos_ids=eos) for p in prompts]
    rows = []
    for k in args.k:
        acc = emitted = steps = drafted = same = 0
        for i, p in enumerate(prompts):
            out, st = generate_with_head(target, head, p, args.max_tokens, k=k, eos_ids=eos)
            acc += sum(st.accepted); steps += st.target_calls; emitted += sum(st.emitted); drafted += sum(st.drafted)
            pos = first_difference(plain[i].tolist(), out.tolist())
            same += pos is None
            if pos is not None:
                print(f"  k={k} prompt {i}: differs at token {pos}, top-2 logit gap {top2_gap(target, p, plain[i], pos):.4f}")
        rows.append({"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "gpu_name": torch.cuda.get_device_name(), "dtype": str(dtype).split(".")[-1], "target": ck["target"],
                     "head": args.head.name, "head_step": ck["step"], "method": "chain", "k": k, "prompts": len(prompts),
                     "max_tokens": args.max_tokens, "tau": emitted / max(steps, 1), "acceptance_rate": acc / max(drafted, 1),
                     "identical_outputs": f"{same} of {len(prompts)}"})
        print(f"k={k}: tau={rows[-1]['tau']:.3f} accept={rows[-1]['acceptance_rate']:.3f} identical={rows[-1]['identical_outputs']}")
    append_csv(args.out, FIELDS, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
