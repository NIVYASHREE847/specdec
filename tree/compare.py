"""GPU benchmark: python -m tree.compare --head checkpoints/head/last.pt."""
import argparse
import statistics
import time
from pathlib import Path

import torch

from baseline.benchmark import RESULTS_DIR, append_csv
from draft_head.eval import mt_bench_prompts
from draft_head.generate import generate_with_head
from draft_head.model import load_head
from reference.compare import first_difference, timed, top2_gap
from reference.specdec import generate_plain
from tree.fast import FastTree
from tree.generate import generate_with_tree


# name: (method, attention, kv cache)
ROUTES = {"plain": ("plain", "sdpa", "fp16"), "chain": ("chain", "sdpa", "fp16"), "fixed": ("fixed", "sdpa", "fp16"),
          "adaptive": ("adaptive", "sdpa", "fp16"), "adaptive-kernel": ("adaptive", "kernel", "fp16"),
          "adaptive-int4": ("adaptive", "kernel", "int4"),
          # tree/fast.py: the whole step recorded as one CUDA graph
          "fast-plain": ("fast-plain", "graph", "fp16"), "fast": ("fast", "graph", "fp16"),
          "fast-kernel": ("fast", "triton", "fp16")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--budgets", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--widths", type=int, nargs="+", default=[4, 2, 2, 1])
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--max-depth", type=int, default=0, help="longest path of the trees; 0 = same as the budget")
    ap.add_argument("--frontier", type=int, help="fast route: most nodes per level that the head expands (default: all)")
    ap.add_argument("--draft-vocab", type=Path, help="fast routes: token ids from draft_head.vocab")
    ap.add_argument("--draft-vocab-size", type=int, help="use only the first N of them")
    ap.add_argument("--routes", nargs="+", default=list(ROUTES), choices=list(ROUTES))
    ap.add_argument("--first-prompt", type=int, default=0, help="tune on other prompts than you report on")
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "tree.csv")
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        ap.error("this benchmark requires a GPU")
    if min(args.budgets) < 1 or args.max_tokens < 1 or args.num_prompts < 1:
        ap.error("budgets, tokens and prompts must be positive")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ck = torch.load(args.head, map_location="cpu", weights_only=True)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    tok = AutoTokenizer.from_pretrained(ck["target"])
    target = AutoModelForCausalLM.from_pretrained(
        ck["target"], torch_dtype=dtype, attn_implementation="sdpa").cuda().eval()
    head = load_head(args.head, "cuda", dtype)
    prompts = [tok.apply_chat_template([{"role": "user", "content": p}],
               add_generation_prompt=True, return_tensors="pt")[0].cuda()
               for p in mt_bench_prompts()[args.first_prompt:args.first_prompt + args.num_prompts]]
    if not prompts:
        ap.error("--first-prompt is beyond the last prompt")
    eos = () if tok.eos_token_id is None else (tok.eos_token_id,)
    plain = [generate_plain(target, p, args.max_tokens, eos_ids=eos) for p in prompts]
    vocab = torch.load(args.draft_vocab, weights_only=True)[:args.draft_vocab_size] if args.draft_vocab else None
    rows = []
    for budget in args.budgets:
        for method, attention, kv in (ROUTES[r] for r in args.routes):
            if method in ("plain", "fast-plain") and budget != args.budgets[0]:
                continue  # plain decoding has no budget; measure it once
            depth = args.max_depth or budget
            engine = None  # frees the graphs and caches of the previous row
            if method.startswith("fast"):
                engine = FastTree(target, head, budget=budget if method == "fast" else 0, max_depth=depth,
                                  threshold=args.threshold, frontier=args.frontier, max_len=2048,
                                  attention="triton" if attention == "triton" else "torch",
                                  draft_vocab=vocab)
                engine.warm_up()

            def run(p):
                if engine:
                    return engine.generate(p, args.max_tokens, eos_ids=eos)
                if method == "plain":
                    return generate_plain(target, p, args.max_tokens, eos_ids=eos), None
                if method == "chain":
                    return generate_with_head(target, head, p, args.max_tokens, k=budget, eos_ids=eos)
                return generate_with_tree(target, head, p, args.max_tokens, budget=budget,
                                          widths=args.widths, adaptive=method == "adaptive",
                                          threshold=args.threshold, max_depth=depth,
                                          depth_cap=budget, eos_ids=eos, attention=attention, kv=kv)

            for _ in range(2):
                timed(run, prompts, "cuda")
            speeds, produced, steps, drafted, same = [], 0, 0, 0, 0
            for _ in range(5):
                outputs, speed = timed(run, prompts, "cuda")
                speeds.append(speed)
                for i, (out, st) in enumerate(outputs):
                    pos = first_difference(plain[i].tolist(), out.tolist())
                    same += pos is None
                    if pos is not None:
                        print(f"{method}/{attention}/{kv} budget={budget} prompt={i} differs at {pos}; "
                              f"top-2 gap={top2_gap(target, prompts[i], plain[i], pos):.6g}")
                    # Exclude the shared first token/prefill; account for accepted EOS.
                    produced += max(0, len(out) - 1)
                    steps += st.target_calls if st else max(0, len(out) - 1)
                    drafted += sum(st.drafted) if st else 0
            row = dict(timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       gpu_name=torch.cuda.get_device_name(), dtype=str(dtype), target=ck["target"],
                       head=str(args.head), method=method, attention=attention, kv=kv, budget=0 if method.endswith("plain") else budget,
                       widths=str(args.widths), max_depth=depth, frontier=args.frontier or "all", draft_vocab="all" if vocab is None else len(vocab), threshold=args.threshold, first_prompt=args.first_prompt, prompts=len(prompts), max_tokens=args.max_tokens,
                       warmup_runs=2, runs=5, tau=produced / steps if steps else 0,
                       average_nodes=drafted / steps if steps else 0,
                       tokens_s=statistics.median(speeds), identical_outputs=f"{same}/{5 * len(prompts)}")
            rows.append(row)
            print(row, flush=True)
    append_csv(args.out, list(rows[0]), rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
