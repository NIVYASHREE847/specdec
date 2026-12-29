"""Speed of the Triton kernels against PyTorch, for one attention call.

    python -m kernels.bench            # writes bench/results/kernels.csv (needs a CUDA GPU)

Shapes follow Qwen2.5-1.5B: 12 query heads, 2 KV heads, 128 channels. Four routes:
    torch_fp16   PyTorch SDPA over an FP16 cache (repeat KV heads, build the full mask)
    triton_fp16  our tree attention over the same FP16 cache
    torch_int4   dequantize the INT4 cache to FP16, then PyTorch SDPA
    triton_int4  our fused kernel, which reads the INT4 cache directly
Both INT4 routes keep the newest WINDOW tokens in FP16. Inputs are random, so this measures
speed and memory only, not model quality.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from baseline.benchmark import RESULTS_DIR, append_csv
from kernels.quant import GROUP, dequantize_kv, quantize_kv

HQ, HKV, D, WINDOW = 12, 2, 128, 64
FIELDS = ["timestamp_utc", "gpu_name", "route", "batch_size", "tree_tokens", "cache_tokens", "warmup_calls",
          "runs", "calls_per_run", "median_ms", "min_ms", "max_ms", "speedup_vs_torch_same_cache", "cache_mb"]


def torch_attention(q, k, v, tree_mask, quant=None):
    """What a PyTorch model does: same arguments and result as the Triton kernel."""
    if quant is not None:
        qk, qv = dequantize_kv(quant, dtype=q.dtype)
        k, v = torch.cat([qk, k], 2), torch.cat([qv, v], 2)
    M, N = tree_mask.shape
    mask = torch.cat([tree_mask.new_ones(M, k.shape[2] - N), tree_mask], 1)
    r = q.shape[1] // k.shape[1]
    return F.scaled_dot_product_attention(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1), attn_mask=mask)


def torch_static_attention(q, K, V, n, tree_mask):
    """The fast engine's torch verification route over the capacity bucket."""
    HQ, M, D = q.shape
    HKV, CAP, _ = K.shape
    cols = torch.arange(CAP, device=q.device)
    allowed = (cols < n)[None] | ((cols < n + M)[None] & tree_mask[:, (cols - n).clamp(0, M - 1)])
    scores = (q.reshape(HKV, -1, D) * D ** -0.5) @ K.transpose(1, 2)
    p = scores.float().view(HKV, HQ // HKV, M, CAP).masked_fill(~allowed, -torch.inf).softmax(-1).to(q.dtype)
    return (p.view(HKV, -1, CAP) @ V).view(HQ, M, D)


def make_inputs(batch: int, cache: int, tree: int, device: str, dtype=torch.float16):
    """Return (q, tree_mask, {"fp16": (k, v, None), "int4": (k, v, quant)}, cache size in MB)."""
    if cache <= WINDOW or (cache - WINDOW) % GROUP:
        raise ValueError(f"cache must be {WINDOW} + a positive multiple of {GROUP}")
    torch.manual_seed(0)
    q = torch.randn(batch, HQ, tree, D, device=device, dtype=dtype)
    k = torch.randn(batch, HKV, cache + tree, D, device=device, dtype=dtype)
    v = torch.randn(batch, HKV, cache + tree, D, device=device, dtype=dtype)
    mask = torch.eye(tree, dtype=torch.bool, device=device)
    for i in range(1, tree):  # binary tree: the parent of node i is (i - 1) // 2
        mask[i] |= mask[(i - 1) // 2]
    old = cache - WINDOW
    quant = quantize_kv(k[:, :, :old], v[:, :, :old])
    recent = k[:, :, old:].contiguous(), v[:, :, old:].contiguous()
    per_token = 2 * batch * HKV * D * k.element_size()
    mb = {"fp16": cache * per_token / 2**20, "int4": (quant.nbytes() + WINDOW * per_token) / 2**20}
    return q, mask, {"fp16": (k, v, None), "int4": (*recent, quant)}, mb


def time_calls(fn, runs: int, calls: int, warmup: int) -> list[float]:
    """Milliseconds per call for each run. The warm-up also covers Triton compilation."""
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(calls):
            fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1000 / calls)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--cache", type=int, nargs="+", default=[512, 2048, 8192])
    ap.add_argument("--tree", type=int, default=16)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--calls", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "kernels.csv")
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        sys.exit("kernels.bench needs a CUDA GPU")

    from kernels.tree_attention import tree_attention

    rows = []
    with torch.no_grad():
        for batch in args.batch_sizes:
            for cache in args.cache:
                q, mask, inputs, mb = make_inputs(batch, cache, args.tree, "cuda")
                for kind, (k, v, quant) in inputs.items():
                    want = torch_attention(q, k, v, mask, quant)
                    # a fast wrong answer is worthless: check before timing
                    torch.testing.assert_close(tree_attention(q, k, v, mask, quant), want, atol=2e-2, rtol=2e-2)
                    base = None
                    for name, fn in (("torch", torch_attention), ("triton", tree_attention)):
                        ms = time_calls(lambda: fn(q, k, v, mask, quant), args.runs, args.calls, args.warmup)
                        med = statistics.median(ms)
                        base = base or med
                        rows.append(dict(zip(FIELDS, [
                            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), torch.cuda.get_device_name(),
                            f"{name}_{kind}", batch, args.tree, cache, args.warmup, args.runs, args.calls,
                            med, min(ms), max(ms), base / med, mb[kind]])))
                        print(f"bs={batch:<3} cache={cache:<5} {name}_{kind:<5} {med:8.3f} ms  {base / med:5.2f}x  "
                              f"{mb[kind]:7.1f} MB", flush=True)
    from kernels.static_tree_attention import static_tree_attention
    # Batch one, FP16 for T4; include the non-power-of-two verification sizes.
    for M in (17, 33):
        for length in (512, 2048):
            q = torch.randn(HQ, M, D, device="cuda", dtype=torch.float16)
            k = torch.randn(HKV, 4096, D, device="cuda", dtype=q.dtype)
            v = torch.randn_like(k)
            n = torch.tensor(length, device="cuda", dtype=torch.int64)
            mask = torch.ones(M, M, device="cuda", dtype=torch.bool).tril()
            want = torch_static_attention(q, k, v, n, mask)
            torch.testing.assert_close(static_tree_attention(q, k, v, n, mask), want, atol=5e-3, rtol=5e-3)
            base = None
            for name, fn in (("torch_static", torch_static_attention), ("triton_static", static_tree_attention)):
                ms = time_calls(lambda: fn(q, k, v, n, mask), args.runs, args.calls, args.warmup)
                med = statistics.median(ms)
                base = base or med
                mb = (k.numel() + v.numel()) * k.element_size() / 2**20
                rows.append(dict(zip(FIELDS, [
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), torch.cuda.get_device_name(),
                    name, 1, M, length, args.warmup, args.runs, args.calls,
                    med, min(ms), max(ms), base / med, mb])))
                print(f"{name} M={M} n={length} CAP=4096 {med:.3f} ms {base / med:.2f}x", flush=True)
    append_csv(args.out, FIELDS, rows)
    print(f"appended {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
