"""Streaming client tests against a fake OpenAI-compatible server (no GPU, no network)."""
import asyncio
import json

import httpx
import pytest

from baseline.client import DONE, chat_payload, parse_kv_usage, parse_sse_line, stream_chat


def sse(*events) -> bytes:
    out = []
    for e in events:
        out.append("data: " + (e if isinstance(e, str) else json.dumps(e)) + "\n\n")
    return "".join(out).encode()


def chunk(text=None, role=None, usage=None):
    delta = {}
    if role:
        delta["role"] = role
    if text is not None:
        delta["content"] = text
    d = {"choices": [{"index": 0, "delta": delta}] if (text is not None or role) else []}
    if usage:
        d["usage"] = usage
    return d


def test_parse_sse_line():
    assert parse_sse_line("") is None
    assert parse_sse_line(": keep-alive") is None
    assert parse_sse_line("data: [DONE]") is DONE
    assert parse_sse_line('data: {"a": 1}') == {"a": 1}


def test_payload_is_greedy_and_fixed_length():
    p = chat_payload("m", "hi", 7)
    assert p["temperature"] == 0.0 and p["ignore_eos"] is True and p["max_tokens"] == 7
    assert p["stream"] is True and p["stream_options"] == {"include_usage": True}


def run(coro):
    return asyncio.run(coro)


def make_client(body: bytes, status: int = 200, seen: list | None = None):
    def handler(request: httpx.Request):
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(status, content=body, headers={"content-type": "text/event-stream"})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_stream_chat_counts_tokens_from_usage_and_joins_text():
    body = sse(
        chunk(text="", role="assistant"),  # vLLM's first chunk: role only, empty text
        chunk(text="Hel"),
        chunk(text="lo"),
        chunk(text=" world"),
        chunk(usage={"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}),
        "[DONE]",
    )
    seen = []

    async def go():
        async with make_client(body, seen=seen) as c:
            return await stream_chat(c, "http://fake", "m", "hi", 4)

    r = run(go())
    assert r.ok, r.error
    assert r.text == "Hello world"
    assert r.output_tokens == 4  # from usage, not from the 3 text chunks
    assert r.send_t <= r.first_token_t <= r.end_t
    assert seen[0]["messages"] == [{"role": "user", "content": "hi"}]


def test_stream_chat_http_error_is_reported():
    async def go():
        async with make_client(b'{"error":"bad"}', status=400) as c:
            return await stream_chat(c, "http://fake", "m", "hi", 4)

    r = run(go())
    assert not r.ok and r.error.startswith("HTTP 400")


def test_stream_chat_missing_usage_is_an_error():
    async def go():
        async with make_client(sse(chunk(text="a"), "[DONE]")) as c:
            return await stream_chat(c, "http://fake", "m", "hi", 4)

    r = run(go())
    assert not r.ok and "usage" in r.error


@pytest.mark.parametrize("name", ["gpu_cache_usage_perc", "kv_cache_usage_perc"])
def test_parse_kv_usage_v0_and_v1_names(name):
    text = (
        f"# HELP vllm:{name} KV usage\n"
        f"# TYPE vllm:{name} gauge\n"
        f'vllm:{name}{{engine="0",model_name="m"}} 0.25\n'
        f'vllm:{name}{{engine="1",model_name="m"}} 0.5\n'
        "vllm:num_requests_running 3.0\n"
    )
    assert parse_kv_usage(text) == 0.5


def test_parse_kv_usage_absent():
    assert parse_kv_usage("vllm:num_requests_running 3.0\n") is None
