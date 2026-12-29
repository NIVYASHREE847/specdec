"""Milliseconds per step of the fast engine for several tree shapes. GPU only, needs no trained head.

    python -m tree.step_time

Speed = tau / step time, so this shows how many tokens per step each shape must bring to pay off.
"""
import argparse
import statistics
import time
from pathlib import Path

import torch

from baseline.benchmark import RESULTS_DIR, append_csv
from draft_head.model import DraftHead, HeadConfig
from tree.fast import FastTree


@torch.inference_mode()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--budgets", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--depths", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--vocab-sizes", type=int, nargs="+", default=[0, 8192, 32768], help="0 = all")
    ap.add_argument("--attention", nargs="+", default=["torch", "triton"])
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "step_time.csv")
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM

    target = AutoModelForCausalLM.from_pretrained(args.target, torch_dtype=torch.float16).cuda().eval()
    head = DraftHead(HeadConfig.from_target(target.config)).to("cuda", torch.float16).eval()
    prompt = torch.randint(0, 50_000, (200,), device="cuda")
    shapes = [(0, 1, 0)] + [(b, d, v) for v in args.vocab_sizes for d in args.depths for b in args.budgets]
    rows = []
    for attention in args.attention:
        for b, d, v in shapes:
            e = FastTree(target, head, budget=b, max_depth=d, max_len=1024, attention=attention,
                         draft_vocab=torch.arange(v) if v and b else None)
            e._prefill(prompt); e._record(512)
            times = []
            for _ in range(60):
                torch.cuda.synchronize(); t = time.perf_counter()
                e.recorded[512].replay(); e.out.tolist()
                times.append(1000 * (time.perf_counter() - t))
            rows.append(dict(gpu_name=torch.cuda.get_device_name(), target=args.target, attention=attention, budget=b, max_depth=d,
                             draft_vocab=v or "all", ms_per_step=round(statistics.median(times[10:]), 3)))
            print(*rows[-1].values(), flush=True)
            del e
    append_csv(args.out, list(rows[0]), rows)


if __name__ == "__main__":
    main()
