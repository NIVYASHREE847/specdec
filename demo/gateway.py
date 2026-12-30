"""Small streaming race gateway. Run: python -m uvicorn demo.gateway:app --port 8080."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import time

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

from baseline.client import DONE, chat_payload, parse_sse_line
from common.metrics import RequestResult


class RaceInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    prompt: str = Field(min_length=1, max_length=16000)
    max_tokens: int = Field(default=256, ge=1, le=2048)

    @field_validator("prompt")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("prompt must not be blank")
        return value


def create_app() -> FastAPI:
    app = FastAPI()
    engine = os.getenv("OPTIMIZED_ENGINE", "tree")
    if engine not in ("tree", "vllm-eagle"):
        raise ValueError("invalid OPTIMIZED_ENGINE")
    registry = CollectorRegistry()
    tokens = Counter("demo_output_tokens", "Exact successful completion tokens from usage", ["side"], registry=registry)
    ttft = Histogram("demo_ttft_seconds", "Time to first nonempty text", ["side"], registry=registry)
    tpot = Histogram("demo_tpot_seconds", "Time per output token excluding first", ["side"],
                     buckets=(.001, .005, .01, .025, .05, .1, .25, .5, 1, 5), registry=registry)
    drafts = Counter("demo_draft_tokens", "Observed draft annotations (target tokens excluded)",
                     ["side", "outcome"], registry=registry)
    acceptance = Gauge("demo_draft_acceptance_ratio", "Latest successful request with observed drafts",
                       ["side"], registry=registry)

    @app.get("/")
    async def index():
        return FileResponse(Path(__file__).parent / "static" / "index.html",
                            headers={"Cache-Control": "no-cache"})  # a changed page must show at once

    @app.get("/api/config")
    async def config():
        return {"optimized_engine": engine}

    @app.get("/health")
    async def health():
        # Gateway liveness only: a backend may be unavailable and the other still usable.
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    async def backend(client, queue, side, url, payload):
        start = time.perf_counter()
        first = None
        count = None
        accepted = rejected = 0
        saw_annotations = False
        done = False
        try:
            async with client.stream("POST", url.rstrip("/") + "/v1/chat/completions", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    data = parse_sse_line(line)
                    if data is None:
                        continue
                    if data is DONE:
                        done = True
                        break
                    if data.get("error") or data.get("object") == "error":
                        raise ValueError("server error in stream: " + str(data)[:300])
                    choices = data.get("choices") or []
                    delta = (choices[0].get("delta") or {}) if choices else {}
                    text = delta.get("content") or ""
                    if not isinstance(text, str):
                        raise ValueError("invalid content")
                    event = {"type": "token", "side": side, "text": text}
                    if "specdec" in delta and engine == "tree":
                        annotations = delta["specdec"]
                        if not isinstance(annotations, list) or any(
                            not isinstance(x, dict) or not isinstance(x.get("text"), str)
                            or type(x.get("accepted")) is not bool for x in annotations
                        ):
                            raise ValueError("invalid specdec annotations")
                        event["specdec"] = annotations
                        accepted += sum(x["accepted"] for x in annotations)
                        saw_annotations = True
                    if "rejected" in delta and engine == "tree":
                        values = delta["rejected"]
                        if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
                            raise ValueError("invalid rejected annotations")
                        event["rejected"] = values
                        rejected += len(values)
                        saw_annotations = True
                    if text:
                        first = first or time.perf_counter()
                    usage = data.get("usage")
                    if text or "specdec" in event or "rejected" in event:
                        # With continuous_usage_stats every chunk carries the exact count so far.
                        n = (usage or {}).get("completion_tokens")
                        if type(n) is int and n > 0:
                            event["live_tokens_per_second"] = n / (time.perf_counter() - start)
                        await queue.put(event)
                    if usage is not None and not choices:  # the final usage chunk
                        count = data["usage"].get("completion_tokens")
                        if type(count) is not int or count < 0:
                            raise ValueError("invalid completion_tokens in usage")
            if not done:
                raise ValueError("stream ended without [DONE]")
            if count is None:
                raise ValueError("no usage chunk in stream; exact throughput unavailable")
            if count > 0 and first is None:
                raise ValueError("usage reports tokens but no answer text arrived")
            result = RequestResult(start, time.perf_counter(), first, count)
            stats = {
                "type": "stats", "side": side, "output_tokens": count, "exact_usage": True,
                "e2e_s": result.e2e_s, "tokens_per_second": count / result.e2e_s,
                "ttft_s": result.ttft_s if first is not None else None,
                "tpot_s": result.tpot_s if first is not None and count > 1 else None,
                "acceptance": accepted / (accepted + rejected) if accepted + rejected else None,
            }
            tokens.labels(side).inc(count)
            if first is not None:
                ttft.labels(side).observe(result.ttft_s)
            if stats["tpot_s"] is not None:
                tpot.labels(side).observe(stats["tpot_s"])
            if saw_annotations:
                drafts.labels(side, "accepted").inc(accepted)
                drafts.labels(side, "rejected").inc(rejected)
            if stats["acceptance"] is not None:
                acceptance.labels(side).set(stats["acceptance"])
            await queue.put(stats)
        except Exception as exc:
            await queue.put({"type": "error", "side": side, "message": f"{type(exc).__name__}: {exc}"[:500]})

    @app.post("/api/race")
    async def race(body: RaceInput):
        urls = {"baseline": os.getenv("BASELINE_URL", "http://127.0.0.1:8000"),
                "optimized": os.getenv("OPTIMIZED_URL", "http://127.0.0.1:8001")}
        payload = chat_payload(os.getenv("MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
                               body.prompt, body.max_tokens, ignore_eos=False)
        payload["stream_options"]["continuous_usage_stats"] = True  # for the live meters

        async def stream():
            queue = asyncio.Queue(maxsize=64)
            # trust_env=False prevents proxy settings from redirecting local backend traffic.
            async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=5), trust_env=False) as client:
                tasks = [asyncio.create_task(backend(client, queue, side, url, payload))
                         for side, url in urls.items()]
                try:
                    finished = 0
                    while finished < 2:
                        try:
                            event = await asyncio.wait_for(queue.get(), timeout=10)
                        except asyncio.TimeoutError:
                            yield ": keepalive\n\n"
                            continue
                        if event["type"] in ("stats", "error"):
                            finished += 1
                        event["optimized_engine"] = engine
                        yield "data: " + json.dumps(event, allow_nan=False) + "\n\n"
                finally:
                    # StreamingResponse cancels this generator on browser disconnect.
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


app = create_app()
