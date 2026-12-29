"""Async streaming client for any OpenAI-compatible server (vLLM baseline now,
our optimized server later). Same client for both = fair comparison.

Streaming (Server-Sent Events, SSE): the server sends `data: {json}` lines as
tokens are produced. We timestamp the first non-empty text chunk (TTFT) and the
end of the stream. The exact token count comes from the final `usage` chunk
(`stream_options.include_usage`), not from counting chunks, because one chunk
can carry more than one token.
"""
from __future__ import annotations

import asyncio
import json
import re
import time

import httpx

from common.metrics import RequestResult

DONE = object()  # sentinel for "data: [DONE]"


def parse_sse_line(line: str):
    """Return parsed JSON, DONE, or None (blank line / comment / other field)."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[len("data:"):].strip()
    if payload == "[DONE]":
        return DONE
    if not payload:
        return None
    return json.loads(payload)


def chat_payload(model: str, prompt: str, max_tokens: int, ignore_eos: bool = True) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,  # greedy: output must be identical baseline vs optimized
        # vLLM takes missing settings from the model's generation_config.json. Qwen2.5 sets 1.1 there,
        # which changes the scores even at temperature 0, so the output would not be plain greedy.
        "repetition_penalty": 1.0,
        "seed": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        # vLLM extension: keep generating past EOS so every request emits exactly
        # max_tokens tokens -> runs are comparable and TPOT is not skewed by short answers.
        "ignore_eos": ignore_eos,
    }


async def stream_chat(client: httpx.AsyncClient, base_url: str, model: str, prompt: str,
                      max_tokens: int, ignore_eos: bool = True) -> RequestResult:
    payload = chat_payload(model, prompt, max_tokens, ignore_eos)
    send_t = time.perf_counter()
    first_t = None
    usage_tokens = None
    finished = False
    parts: list[str] = []
    try:
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode(errors="replace")[:300]
                return RequestResult(send_t, time.perf_counter(), None, 0, error=f"HTTP {r.status_code}: {body}")
            async for line in r.aiter_lines():
                data = parse_sse_line(line)
                if data is None:
                    continue
                if data is DONE:
                    finished = True
                    break
                if data.get("error") or data.get("object") == "error":
                    return RequestResult(send_t, time.perf_counter(), first_t, 0, "".join(parts),
                                         error=f"server error in stream: {str(data)[:300]}")
                for ch in data.get("choices") or []:
                    text = (ch.get("delta") or {}).get("content")
                    if text:
                        if first_t is None:
                            first_t = time.perf_counter()
                        parts.append(text)
                if data.get("usage"):
                    usage_tokens = data["usage"].get("completion_tokens")
    except httpx.HTTPError as e:
        return RequestResult(send_t, time.perf_counter(), first_t, 0, "".join(parts),
                             error=f"{type(e).__name__}: {e}")
    end_t = time.perf_counter()
    if not finished:
        return RequestResult(send_t, end_t, first_t, 0, "".join(parts), error="stream ended without [DONE]")
    if usage_tokens is None:
        return RequestResult(send_t, end_t, first_t, 0, "".join(parts), error="no usage chunk in stream")
    return RequestResult(send_t, end_t, first_t, int(usage_tokens), "".join(parts))


_KV_RE = re.compile(
    r"^vllm:(?:gpu_cache_usage_perc|kv_cache_usage_perc)(?:\{[^}]*\})?\s+([0-9.eE+\-]+)\s*$"
)


def parse_kv_usage(metrics_text: str) -> float | None:
    """KV-cache usage fraction (0..1) from vLLM's Prometheus /metrics text.

    vLLM 0.8.5 (V0 and V1): vllm:gpu_cache_usage_perc. Later releases: vllm:kv_cache_usage_perc.
    """
    vals = [float(m.group(1)) for line in metrics_text.splitlines() if (m := _KV_RE.match(line))]
    return max(vals) if vals else None


async def poll_kv_usage(client: httpx.AsyncClient, base_url: str, stop: asyncio.Event,
                        interval_s: float = 0.1) -> float | None:
    peak = None
    while not stop.is_set():
        try:
            r = await client.get(f"{base_url}/metrics", timeout=2.0)
            v = parse_kv_usage(r.text)
            if v is not None:
                peak = v if peak is None else max(peak, v)
        except httpx.HTTPError:
            pass
        try:
            await asyncio.wait_for(stop.wait(), interval_s)
        except asyncio.TimeoutError:
            pass
    return peak
