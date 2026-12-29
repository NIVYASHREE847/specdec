"""Where does the time of one fast step go? GPU only.

    python -m tree.profile_fast --head checkpoints/head/last.pt --budget 8 --max-depth 3

Prints and saves (1) the time of one replayed CUDA graph and (2) the GPU time and number of launches
per operation of the same step without a graph. (1) well above the sum of (2) would mean gaps between
launches; many launches with little time each mean that fusing kernels helps.
"""
import argparse
import statistics
import time
from pathlib import Path

import torch

from baseline.benchmark import RESULTS_DIR, append_csv
from draft_head.model import DraftHead, HeadConfig, load_head
from tree.fast import FastTree


@torch.inference_mode()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", type=Path, help="default: a head with random weights, which takes the same time")
    ap.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct", help="only used without --head")
    ap.add_argument("--budget", type=int, default=8)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--frontier", type=int)
    ap.add_argument("--attention", choices=["torch", "triton"], default="torch")
    ap.add_argument("--prompt-tokens", type=int, default=200)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "fast_profile.csv")
    args = ap.parse_args(argv)
    from torch.profiler import ProfilerActivity, profile
    from transformers import AutoModelForCausalLM

    name = torch.load(args.head, map_location="cpu", weights_only=True)["target"] if args.head else args.target
    target = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
    head = (load_head(args.head, "cuda", torch.float16) if args.head
            else DraftHead(HeadConfig.from_target(target.config)).to("cuda", torch.float16).eval())
    e = FastTree(target, head, budget=args.budget, max_depth=args.max_depth,
                 frontier=args.frontier, max_len=2048, attention=args.attention)
    e._prefill(torch.randint(0, 50_000, (args.prompt_tokens,), device="cuda"))
    e._record(512)

    def clock(fn):
        times = []
        for _ in range(30):
            torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - t))
        return statistics.median(times[5:])

    base = dict(target=name, budget=args.budget, max_depth=args.max_depth, frontier=args.frontier or "all", attention=args.attention)
    rows = [dict(base, what="whole step, graph", launches="", ms=clock(e.recorded[512].replay))]
    rows.append(dict(base, what="whole step, no graph", launches="", ms=clock(lambda: e._step(512))))
    drafting = clock(lambda: e._draft(512))
    rows.append(dict(base, what="drafting only, no graph", launches="", ms=drafting))
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(5):
            e._step(512)
        torch.cuda.synchronize()
    ops = [a for a in p.key_averages() if a.self_device_time_total > 0]
    ops.sort(key=lambda a: -a.self_device_time_total)
    rows.append(dict(base, what="sum of GPU work", launches=sum(a.count for a in ops) // 5,
                     ms=sum(a.self_device_time_total for a in ops) / 5000))
    rows += [dict(base, what=a.key[:80], launches=a.count // 5, ms=a.self_device_time_total / 5000) for a in ops[:25]]
    for r in rows:
        print(f"{r['ms']:9.3f} ms  {r['launches']!s:>6}  {r['what']}")
    append_csv(args.out, list(rows[0]), rows)


if __name__ == "__main__":
    main()
