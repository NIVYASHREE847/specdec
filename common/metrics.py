"""Latency / throughput metrics for one streamed generation request.

Definitions (all measured on the client, so HTTP overhead is included and is
identical for the baseline and the optimized server):

  TTFT  time to first token  = first_token_t - send_t
        (prefill cost + queueing; what the user waits before text appears)
  TPOT  time per output token = (end_t - first_token_t) / (output_tokens - 1)
        (decode speed; the first token is excluded because TTFT already covers it)
  E2E   end-to-end latency    = end_t - send_t
  tok/s per request           = output_tokens / E2E   (speed one user sees)
  throughput                  = sum(output_tokens of all requests in a batch) / wall time
                                (speed of the whole server)

Speculative decoding mainly lowers TPOT. The project goal is TPOT / tok/s.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

METRIC_KEYS = ["ttft_ms", "tpot_ms", "e2e_ms", "tok_s_per_request", "throughput_tok_s"]


class BenchmarkError(RuntimeError):
    """Raised when a run contains failed requests. Numbers are never reported from a bad run."""


@dataclass
class RequestResult:
    send_t: float
    end_t: float
    first_token_t: float | None
    output_tokens: int
    text: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.first_token_t is not None and self.output_tokens > 0

    @property
    def ttft_s(self) -> float:
        return self.first_token_t - self.send_t

    @property
    def e2e_s(self) -> float:
        return self.end_t - self.send_t

    @property
    def tpot_s(self) -> float:
        if self.output_tokens < 2:
            return math.nan
        return (self.end_t - self.first_token_t) / (self.output_tokens - 1)


def nan_median(xs) -> float:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return statistics.median(xs) if xs else math.nan


def summarize_run(results: list[RequestResult], wall_s: float) -> dict:
    """Aggregate one batch of concurrent requests (= one run)."""
    bad = [r for r in results if not r.ok]
    if bad:
        msgs = "; ".join(sorted({r.error or "no tokens received" for r in bad}))
        raise BenchmarkError(f"{len(bad)}/{len(results)} requests failed: {msgs}")
    total = sum(r.output_tokens for r in results)
    return {
        "ttft_ms": nan_median(r.ttft_s for r in results) * 1e3,
        "tpot_ms": nan_median(r.tpot_s for r in results) * 1e3,
        "e2e_ms": nan_median(r.e2e_s for r in results) * 1e3,
        "tok_s_per_request": nan_median(r.output_tokens / r.e2e_s for r in results),
        "throughput_tok_s": total / wall_s,
        "output_tokens": total,
        "min_output_tokens": min(r.output_tokens for r in results),
        "num_requests": len(results),
        "wall_s": wall_s,
    }


def median_over_runs(runs: list[dict], keys: list[str] = METRIC_KEYS) -> dict:
    """Median across runs of each per-run metric (project rule: median of 5 runs)."""
    if not runs:
        raise ValueError("no runs to aggregate")
    return {k: nan_median(r[k] for r in runs) for k in keys}
