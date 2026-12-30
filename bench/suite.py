"""Speed on MT-Bench, HumanEval and GSM8K, and whether each engine gives the same text as plain vLLM.

    python -m bench.suite --head checkpoints/head/last.pt --head-vllm /tmp/head_vllm

Engines run one after another on the same GPU and get the same prompts:
  vllm-plain   the baseline, also the reference text
  vllm-eagle   our head as a chain inside vLLM (--k drafts)
  tree         our adaptive tree server (one request at a time, so batch size 1 only)

Answers end at the model's end-of-text token, like in real use. Reported speed = median of the
measured runs. `identical_outputs` counts all measured runs against the first plain run. The plain row
is therefore a control: it shows how often plain vLLM agrees with itself. List vllm-plain a second time
at the end of --engines to see whether the GPU got slower or faster during the job.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from baseline import serve
from baseline.benchmark import RESULTS_DIR, append_csv
from baseline.client import stream_chat
from common import gpu
from common.metrics import median_over_runs, summarize_run

FIELDS = ["timestamp_utc", "gpu_name", "model", "engine", "settings", "dataset", "prompts", "batch_size", "max_tokens",
          "warmup_runs", "runs", "ttft_ms", "tpot_ms", "e2e_ms", "tok_s_per_request", "throughput_tok_s",
          "output_tokens_per_run", "identical_outputs"]
DATASETS = {  # name: (repo, config, split, row -> user message)
    "mt_bench": ("HuggingFaceH4/mt_bench_prompts", None, "train", lambda r: r["prompt"][0]),
    "humaneval": ("openai/openai_humaneval", None, "test",
                  lambda r: "Complete this Python function. Return the full function.\n\n```python\n" + r["prompt"] + "```"),
    "gsm8k": ("openai/gsm8k", "main", "test", lambda r: r["question"] + "\nThink step by step."),
}


def spread(rows: list, n: int) -> list:
    """n items spread evenly over the dataset, because neighbouring prompts are often alike."""
    n = min(n, len(rows))
    return [rows[i * len(rows) // n] for i in range(n)]


def load_prompts(name: str, n: int) -> list[str]:
    from datasets import load_dataset

    repo, config, split, to_text = DATASETS[name]
    return [to_text(r) for r in spread(list(load_dataset(repo, config, split=split)), n)]


async def one_run(url, model, prompts, max_tokens, batch_size, timeout=600):
    """Send all prompts, at most `batch_size` at a time. Returns (summary, texts)."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    gate = asyncio.Semaphore(batch_size)
    limits = httpx.Limits(max_connections=batch_size + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10), limits=limits) as client:
        async def ask(p):
            async with gate:  # the clock of a request starts when it is sent
                return await stream_chat(client, url, model, p, max_tokens, ignore_eos=False)

        t0 = time.perf_counter()
        results = await asyncio.gather(*map(ask, prompts))
        wall = time.perf_counter() - t0
    return summarize_run(results, wall), [r.text for r in results]


def measure(url, model, prompts, max_tokens, batch_size, warmup, runs):
    for _ in range(warmup):
        asyncio.run(one_run(url, model, prompts, max_tokens, batch_size))
    done = [asyncio.run(one_run(url, model, prompts, max_tokens, batch_size)) for _ in range(runs)]
    return [s for s, _ in done], [t for _, t in done]


def gpu_state() -> str:
    try:
        return subprocess.run(["nvidia-smi", "-i", "0", "--format=csv,noheader",
                               "--query-gpu=clocks.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active"],
                              capture_output=True, text=True, timeout=20).stdout.strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def start_tree(args, gpu_index: int = 0) -> subprocess.Popen:
    serve.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = serve.LOG_DIR / f"tree_{args.port}.log"
    cmd = [sys.executable, "-m", "integration.server", "--head", str(args.head), "--port", str(args.port), *shlex.split(args.tree_args)]
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=serve.REPO_ROOT,
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_index)}, start_new_session=os.name == "posix")
    try:
        serve.wait_healthy(serve.base_url(args.port), 600, proc, log)
    except BaseException:
        stop_tree(proc)
        raise
    return proc


def stop_tree(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=serve.DEFAULT_MODEL)
    ap.add_argument("--engines", nargs="+", default=["vllm-plain", "vllm-eagle", "tree"], choices=["vllm-plain", "vllm-eagle", "tree"])
    ap.add_argument("--head", type=Path)
    ap.add_argument("--head-vllm", type=Path)
    ap.add_argument("--k", type=int, nargs="+", default=[2], help="several values: vllm-eagle runs once for each")
    ap.add_argument("--tensor-parallel", type=int, default=1, help="GPUs that vLLM splits the model over")
    ap.add_argument("--tree-args", default="--budget 16 --threshold 0.02 --max-depth 3")
    ap.add_argument("--vllm-args", default="", help="extra flags for every vLLM server, plain and EAGLE alike; they win over ours")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--num-prompts", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "suite.csv")
    ap.add_argument("--texts", type=Path, default=RESULTS_DIR / "suite_texts.jsonl")
    args = ap.parse_args(argv)
    if args.engines[0] != "vllm-plain":
        ap.error("vllm-plain must come first: its text is the reference")
    if min(args.batch_sizes) < 1:
        ap.error("--batch-sizes must be positive")
    if "vllm-eagle" in args.engines and not args.head_vllm:
        ap.error("vllm-eagle needs --head-vllm")
    if "tree" in args.engines and not args.head:
        ap.error("tree needs --head")

    prompts = {d: load_prompts(d, args.num_prompts) for d in args.datasets}
    info, url, reference = gpu.gpu_info(0), serve.base_url(args.port), {}
    args.texts.parent.mkdir(parents=True, exist_ok=True)
    for engine, k in [(e, k) for e in args.engines for k in (args.k if e == "vllm-eagle" else [None])]:
        rows, settings = [], ""
        if engine == "tree":
            settings, proc = args.tree_args, start_tree(args)
        else:
            extra = []
            if engine == "vllm-eagle":
                settings = f"k={k}"
                extra = ["--speculative-config", json.dumps({"method": "eagle", "model": str(args.head_vllm), "num_speculative_tokens": k,
                                                             **({"draft_tensor_parallel_size": 1} if args.tensor_parallel > 1 else {})})]
            if args.tensor_parallel > 1:
                settings = f"{settings} tensor_parallel={args.tensor_parallel}".strip()
            settings = f"{settings} {args.vllm_args}".strip()
            proc = serve.start(serve.ServeConfig(model=args.model, port=args.port, tensor_parallel=args.tensor_parallel,
                                                 extra_args=[*shlex.split(args.vllm_args), *extra]))
        try:
            for name, ps in prompts.items():
                for bs in args.batch_sizes:
                    if engine == "tree" and bs > 1:
                        continue  # it would only measure the waiting line
                    stats, texts = measure(url, args.model, ps, args.max_tokens, bs, args.warmup, args.runs)
                    ref = reference.setdefault(name, texts[0])
                    same = sum(a == b for t in texts for a, b in zip(ref, t))
                    rows.append({"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                 "gpu_name": info.name if info else "unknown", "model": args.model, "engine": engine,
                                 "settings": settings, "dataset": name, "prompts": len(ps), "batch_size": bs,
                                 "max_tokens": args.max_tokens, "warmup_runs": args.warmup, "runs": args.runs,
                                 **median_over_runs(stats), "output_tokens_per_run": stats[0]["output_tokens"],
                                 "identical_outputs": f"{same} of {len(ps) * args.runs}"})
                    r = rows[-1]
                    print("gpu clock, temperature, power, throttle reasons:", gpu_state(), flush=True)
                    print(f"{engine} {name} bs={bs}: TPOT {r['tpot_ms']:.2f} ms, {r['tok_s_per_request']:.1f} tok/s, "
                          f"identical {r['identical_outputs']}", flush=True)
                    with open(args.texts, "a", encoding="utf-8") as fh:
                        for i, (p, t) in enumerate(zip(ps, texts[0])):
                            fh.write(json.dumps({"engine": engine, "dataset": name, "batch_size": bs, "index": i,
                                                 "prompt": p, "text": t}) + "\n")
        finally:
            stop_tree(proc) if engine == "tree" else serve.stop(args.port, proc)
        append_csv(args.out, FIELDS, rows)  # after every engine, so a later failure loses nothing
    return 0


if __name__ == "__main__":
    sys.exit(main())
