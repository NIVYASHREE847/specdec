"""Start the whole demo with the real model on two GPUs (for example Kaggle T4 x2).

    python -m demo.run_real --head checkpoints/head/last.pt          # run test races, save them, stop
    python -m demo.run_real --head checkpoints/head/last.pt --hold   # keep it running on port 8080

GPU 0: plain vLLM. GPU 1: our tree server or our EAGLE head inside vLLM. The races go through the same gateway as the web page.
Each finished race becomes one line in bench/results/demo_races.jsonl.
"""
from __future__ import annotations

from contextlib import ExitStack
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

from baseline import serve
from baseline.benchmark import RESULTS_DIR
from baseline.client import parse_sse_line
from bench.suite import start_tree, stop_tree

PROMPTS = ["Explain how a bicycle stays upright, in simple words.",
           "Write a Python function that checks if a string is a palindrome.",
           "A shop sells pens at 3 for 2 euros. How much do 18 pens cost? Think step by step."]


def race(url: str, prompt: str, max_tokens: int) -> dict:
    """One race through the gateway. Raises if either side fails."""
    text, stats, kinds = {"baseline": "", "optimized": ""}, {}, {"accepted": 0, "target": 0, "rejected": 0}
    with httpx.stream("POST", f"{url}/api/race", json={"prompt": prompt, "max_tokens": max_tokens},
                      timeout=httpx.Timeout(180, connect=5), trust_env=False) as r:
        if r.status_code != 200:
            raise RuntimeError(f"gateway answered HTTP {r.status_code}")
        for line in r.iter_lines():
            e = parse_sse_line(line)
            if e is None:
                continue
            if e["type"] == "error":
                raise RuntimeError(f"{e['side']}: {e['message']}")
            if e["type"] == "stats":
                stats[e["side"]] = e
                continue
            text[e["side"]] += e["text"]
            for t in e.get("specdec", []):
                kinds["accepted" if t["accepted"] else "target"] += 1
            kinds["rejected"] += len(e.get("rejected", []))
    if len(stats) != 2:
        raise RuntimeError(f"race ended with results from {sorted(stats)} only")
    return {"prompt": prompt, "identical": text["baseline"] == text["optimized"], "tokens": kinds,
            **{f"{s}_{k}": stats[s][k] for s in text for k in ("tokens_per_second", "output_tokens", "ttft_s", "tpot_s")},
            "text": text}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", type=Path)
    ap.add_argument("--optimized", choices=["tree", "vllm-eagle"], default="tree")
    ap.add_argument("--head-vllm", type=Path)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--tree-args", default="--budget 16 --threshold 0.02 --max-depth 3")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--hold", action="store_true", help="keep the demo running until Ctrl+C")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "demo_races.jsonl")
    args = ap.parse_args(argv)
    if args.optimized == "tree" and not args.head:
        ap.error("tree needs --head")
    if args.optimized == "vllm-eagle" and not args.head_vllm:
        ap.error("vllm-eagle needs --head-vllm")
    if args.k < 1:
        ap.error("--k must be positive")
    tree = argparse.Namespace(head=args.head, port=8001, tree_args=args.tree_args)
    cleanup = ExitStack()
    try:
        vllm = serve.start(serve.ServeConfig(port=8000, gpu=0))
        cleanup.callback(serve.stop, 8000, vllm)
        if args.optimized == "tree":
            opt = start_tree(tree, gpu_index=1)
            cleanup.callback(stop_tree, opt)
        else:
            extra = ["--speculative-config", json.dumps({"method": "eagle", "model": str(args.head_vllm),
                                                       "num_speculative_tokens": args.k})]
            opt = serve.start(serve.ServeConfig(port=8001, gpu=1, extra_args=extra))
            cleanup.callback(serve.stop, 8001, opt)
        gate = subprocess.Popen([sys.executable, "-m", "uvicorn", "demo.gateway:app", "--host", "127.0.0.1", "--port", str(args.port),
                                 "--log-level", "warning"], cwd=serve.REPO_ROOT,
                                env={**os.environ, "BASELINE_URL": serve.base_url(8000), "OPTIMIZED_URL": serve.base_url(8001),
                                     "MODEL": serve.DEFAULT_MODEL, "OPTIMIZED_ENGINE": args.optimized})
        cleanup.callback(stop_tree, gate)
        url = serve.base_url(args.port)
        serve.wait_healthy(url, 60, gate)
        race(url, "Say hello.", 16)  # warm-up, not saved
        args.out.parent.mkdir(parents=True, exist_ok=True)
        for p in PROMPTS:
            r = race(url, p, args.max_tokens)
            if args.optimized == "vllm-eagle":
                r["tokens"] = None  # vLLM does not report per-token draft outcomes
            with open(args.out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **r, "optimized_engine": args.optimized}) + "\n")
            print(f"baseline {r['baseline_tokens_per_second']:.1f} tok/s, ours {r['optimized_tokens_per_second']:.1f} tok/s, "
                  f"identical={r['identical']}, {r['tokens']}", flush=True)
        if args.hold:
            print(f"demo page: {url} (Ctrl+C stops it)", flush=True)
            gate.wait()
    except KeyboardInterrupt:
        pass
    finally:
        cleanup.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
