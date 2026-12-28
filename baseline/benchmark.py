"""Phase 2 benchmark: TTFT, TPOT, tok/s, throughput, peak GPU memory -> CSV.

Protocol (fixed for every engine we compare, baseline and optimized):
  * greedy decoding (temperature 0), exactly --max-tokens output tokens (ignore_eos)
  * for each batch size B in --batch-sizes: send B requests concurrently = one run
  * --warmup runs are discarded (CUDA graphs, allocator, caches), then --runs runs
  * prompts rotate through the 32-prompt set (they repeat at large batch sizes);
    prefix caching is off on the server, so a repeat gives no speed advantage
  * reported value = median over the measured runs of the per-run median

One-shot from a notebook cell (starts vLLM, benchmarks, stops it, pushes to Hub):
    !python -m baseline.benchmark --launch-server --push-to-hub

Against an already running server:
    !python -m baseline.serve start
    !python -m baseline.benchmark
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import sys
import time
from pathlib import Path

import httpx

from baseline import serve
from baseline.client import poll_kv_usage, stream_chat
from common import gpu, hub
from common.metrics import BenchmarkError, median_over_runs, summarize_run

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "bench" / "results"
DEFAULT_PROMPTS = REPO_ROOT / "bench" / "prompts" / "baseline_prompts.jsonl"

CSV_FIELDS = [
    "timestamp_utc", "label", "model", "gpu_name", "dtype", "vllm_version", "engine_flags",
    "batch_size", "max_tokens", "warmup_runs", "runs",
    "ttft_ms", "tpot_ms", "e2e_ms", "tok_s_per_request", "throughput_tok_s",
    "peak_gpu_mem_mb", "gpu_total_mb", "peak_kv_cache_usage_pct",
]
RUN_FIELDS = [
    "timestamp_utc", "label", "gpu_name", "batch_size", "run_idx",
    "ttft_ms", "tpot_ms", "e2e_ms", "tok_s_per_request", "throughput_tok_s",
    "output_tokens", "min_output_tokens", "wall_s", "peak_gpu_mem_mb", "peak_kv_cache_usage_pct",
]


def load_prompts(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        raise ValueError(f"no prompts in {path}")
    return rows


def select_prompts(prompts: list[dict], batch_size: int, run_idx: int) -> list[str]:
    """Deterministic, rotating window: consecutive runs use different prompts."""
    start = (run_idx * batch_size) % len(prompts)
    return [prompts[(start + i) % len(prompts)]["prompt"] for i in range(batch_size)]


def _round(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if math.isnan(v) else round(v, 3)
    return v


def append_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with open(path, newline="", encoding="utf-8") as fh:
            header = next(csv.reader(fh), [])
        if header != fields:
            raise ValueError(f"{path} has a different header; move it away or pass another --out")
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: _round(r.get(k)) for k in fields})


async def run_once(client: httpx.AsyncClient, url: str, model: str, prompts: list[str],
                   max_tokens: int, gpu_index: int) -> dict:
    stop = asyncio.Event()
    kv_task = asyncio.create_task(poll_kv_usage(client, url, stop))
    with gpu.PeakMemorySampler(gpu_index) as mem:
        t0 = time.perf_counter()
        results = await asyncio.gather(*(stream_chat(client, url, model, p, max_tokens) for p in prompts))
        wall = time.perf_counter() - t0
    stop.set()
    kv = await kv_task
    s = summarize_run(results, wall)  # raises BenchmarkError on any failed request
    s["peak_gpu_mem_mb"] = mem.peak_mb
    s["peak_kv_cache_usage_pct"] = kv * 100 if kv is not None else None
    return s


def check_length(run: dict, max_tokens: int) -> dict:
    """Every request must produce exactly max_tokens, or runs are not comparable."""
    if run["output_tokens"] != max_tokens * run["num_requests"]:
        raise BenchmarkError(f"expected {max_tokens} tokens per request, but one returned {run['min_output_tokens']} "
                             "(prompt + max_tokens > max_model_len?)")
    return run


async def benchmark(args, url: str, model: str, gpu_index: int, common: dict) -> tuple[list, list]:
    prompts = load_prompts(args.prompts)
    rows, run_rows = [], []
    limits = httpx.Limits(max_connections=max(args.batch_sizes) + 8)
    timeout = httpx.Timeout(args.request_timeout, connect=10.0)
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        for bs in args.batch_sizes:
            for w in range(args.warmup):
                check_length(await run_once(client, url, model, select_prompts(prompts, bs, w), args.max_tokens, gpu_index),
                             args.max_tokens)
            runs = []
            for r in range(args.runs):
                s = await run_once(client, url, model, select_prompts(prompts, bs, args.warmup + r),
                                   args.max_tokens, gpu_index)
                check_length(s, args.max_tokens)
                runs.append(s)
                run_rows.append({**common, "batch_size": bs, "run_idx": r, **s})
                print(f"  bs={bs:<3} run {r + 1}/{args.runs}: TTFT {s['ttft_ms']:.1f} ms | "
                      f"TPOT {s['tpot_ms']:.2f} ms | throughput {s['throughput_tok_s']:.1f} tok/s")
            med = median_over_runs(runs)
            mems = [r["peak_gpu_mem_mb"] for r in runs if r["peak_gpu_mem_mb"] is not None]
            kvs = [r["peak_kv_cache_usage_pct"] for r in runs if r["peak_kv_cache_usage_pct"] is not None]
            rows.append({
                **common, "batch_size": bs, "max_tokens": args.max_tokens,
                "warmup_runs": args.warmup, "runs": args.runs, **med,
                "peak_gpu_mem_mb": max(mems) if mems else None,
                "peak_kv_cache_usage_pct": max(kvs) if kvs else None,
            })
    return rows, run_rows


def print_table(rows: list[dict]) -> None:
    hdr = f"{'batch':>5} {'TTFT ms':>9} {'TPOT ms':>9} {'tok/s/req':>10} {'thru tok/s':>11} {'peak MB':>9} {'KV %':>6}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for r in rows:
        mem = f"{r['peak_gpu_mem_mb']:.0f}" if r["peak_gpu_mem_mb"] is not None else "n/a"
        kv = f"{r['peak_kv_cache_usage_pct']:.1f}" if r["peak_kv_cache_usage_pct"] is not None else "n/a"
        print(f"{r['batch_size']:>5} {r['ttft_ms']:>9.1f} {r['tpot_ms']:>9.2f} {r['tok_s_per_request']:>10.1f} "
              f"{r['throughput_tok_s']:>11.1f} {mem:>9} {kv:>6}")


def server_identity(url: str, expected_model: str) -> str:
    models = httpx.get(f"{url}/v1/models", timeout=10).json()
    ids = [m["id"] for m in models.get("data", [])]
    if expected_model not in ids:
        raise RuntimeError(f"server serves {ids}, not {expected_model!r} (pass --model)")
    try:
        return httpx.get(f"{url}/version", timeout=10).json().get("version", "unknown")
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    serve.add_serve_args(ap)
    ap.add_argument("--launch-server", action="store_true", help="start vLLM here and stop it at the end")
    ap.add_argument("--speculative-config", help="JSON passed to the vLLM server; needs --launch-server")
    ap.add_argument("--server-timeout", type=float, default=900)
    ap.add_argument("--label", default="vllm-baseline")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--request-timeout", type=float, default=600)
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "baseline.csv")
    ap.add_argument("--runs-out", type=Path, default=RESULTS_DIR / "baseline_runs.csv")
    ap.add_argument("--push-to-hub", action="store_true", help="upload bench/results to SPECDEC_HUB_REPO")
    args = ap.parse_args(argv)
    if args.speculative_config and not args.launch_server:
        ap.error("--speculative-config needs --launch-server")

    url = serve.base_url(args.port)
    proc = None
    try:
        if args.launch_server:
            proc = serve.start(serve.config_from_args(
                args, ["--speculative-config", args.speculative_config] if args.speculative_config else []), timeout=args.server_timeout)
        elif not serve.is_healthy(url):
            print(f"ERROR: no healthy server at {url}. Start one with `python -m baseline.serve start` "
                  f"or pass --launch-server.")
            return 1
        vllm_version = server_identity(url, args.model)
        meta = serve.read_meta(args.port) or {}
        gpu_index = meta.get("gpu", args.gpu)
        info = gpu.gpu_info(gpu_index)
        common = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "label": args.label,
            "model": args.model,
            "gpu_name": info.name if info else meta.get("gpu_name", "unknown"),
            "gpu_total_mb": round(info.total_mb) if info else meta.get("gpu_total_mb"),
            "dtype": meta.get("dtype_resolved", "unknown"),
            "vllm_version": vllm_version,
            "engine_flags": " ".join(meta.get("command", [])[3:]) if meta else "unknown (server not started by serve.py)",
        }
        print(f"benchmarking {args.model} on {common['gpu_name']} ({common['dtype']}, vLLM {vllm_version})")
        print(f"batch sizes {args.batch_sizes}, {args.warmup} warm-up + {args.runs} measured runs, "
              f"{args.max_tokens} output tokens/request")
        rows, run_rows = asyncio.run(benchmark(args, url, args.model, gpu_index, common))
    finally:
        if proc is not None:
            serve.stop(args.port, proc)

    append_csv(args.out, CSV_FIELDS, rows)
    append_csv(args.runs_out, RUN_FIELDS, run_rows)
    print_table(rows)
    print(f"\nappended {len(rows)} rows to {args.out}")
    print(f"appended {len(run_rows)} per-run rows to {args.runs_out}")
    if args.push_to_hub:
        hub.try_push(args.out.parent, message=f"{args.label} benchmark on {rows[0]['gpu_name']}")
        log = serve.log_path(args.port)
        if log.exists():
            hub.try_push(log, message="vLLM server log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
