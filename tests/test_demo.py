"""CPU demo tests: real HTTP streaming on loopback, no external services."""
import asyncio
from contextlib import contextmanager
import json
import re
import socket
import threading
import time

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
import httpx
import pytest
import uvicorn

from demo.gateway import create_app
from tests.fake_server import FakeServer


@contextmanager
def live_server(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(.01)
    assert server.started, "local server did not start"
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(5)
        sock.close()
        assert not thread.is_alive(), "local server did not stop"


def encode(data):
    return "data: " + (data if isinstance(data, str) else json.dumps(data)) + "\n\n"


@pytest.fixture
def backends():
    app = FastAPI()
    seen = []
    started = {name: threading.Event() for name in ("hold_a", "hold_b")}
    closed = {name: threading.Event() for name in started}
    arrivals = 0
    gate = None

    @app.post("/{mode}/v1/chat/completions")
    async def completion(mode: str, request: Request):
        nonlocal arrivals, gate
        seen.append(await request.json())

        async def stream():
            nonlocal arrivals, gate
            if mode == "concurrent":
                gate = gate or asyncio.Event()
                arrivals += 1
                if arrivals == 2:
                    gate.set()
                await asyncio.wait_for(gate.wait(), 2)
            try:
                if mode in started:
                    started[mode].set()
                delta = {"content": "" if mode == "zero" else "<script>alert(1)</script> hello"}
                if mode == "annotated":
                    delta["specdec"] = [{"text": "<script>alert(1)</script>", "accepted": True},
                                        {"text": " hello", "accepted": False}]
                    delta["rejected"] = ["<img src=x>"]
                yield encode({"choices": [{"delta": delta}]})
                if mode in started:
                    while True:
                        await asyncio.sleep(.05)
                        yield ": waiting\n\n"
                if mode == "slow":
                    await asyncio.sleep(.1)
                if mode == "error":
                    yield encode({"error": {"message": "deliberate midstream failure"}})
                    return
                if mode != "missing_usage":
                    usage = {"bad_usage": True, "zero": 0, "one": 1}.get(mode, 7)
                    yield encode({"choices": [], "usage": {"completion_tokens": usage}})
                if mode != "truncated":
                    yield encode("[DONE]")
            finally:
                if mode in closed:
                    closed[mode].set()

        return StreamingResponse(stream(), media_type="text/event-stream")

    with live_server(app) as url:
        yield url, seen, started, closed


def configure(monkeypatch, baseline, optimized):
    monkeypatch.setenv("BASELINE_URL", baseline)
    monkeypatch.setenv("OPTIMIZED_URL", optimized)
    monkeypatch.setenv("MODEL", "test-model")
    return create_app()


def race(client):
    response = client.post("/api/race", json={"prompt": "hello", "max_tokens": 16})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def terminal(events, side):
    return [e for e in events if e["side"] == side and e["type"] in ("stats", "error")]


def test_both_succeed_and_concurrent(monkeypatch, backends):
    url, seen, _, _ = backends
    with TestClient(configure(monkeypatch, url + "/concurrent", url + "/concurrent")) as client:
        events = race(client)
    assert len(seen) == 2
    for payload in seen:
        assert payload["temperature"] == 0
        assert payload["model"] == "test-model"
        assert payload["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}
        assert payload["max_tokens"] == 16
    for side in ("baseline", "optimized"):
        stats, = terminal(events, side)
        assert stats["type"] == "stats" and stats["exact_usage"]
        assert stats["output_tokens"] == 7  # One chunk contains seven tokens per usage.
        assert stats["tokens_per_second"] == pytest.approx(7 / stats["e2e_s"])
        assert stats["tpot_s"] == pytest.approx((stats["e2e_s"] - stats["ttft_s"]) / 6)
        assert stats["acceptance"] is None


def test_existing_fake_server(monkeypatch):
    with FakeServer() as fake:
        url = f"http://127.0.0.1:{fake.port}"
        with TestClient(configure(monkeypatch, url, url)) as client:
            events = race(client)
        assert all(terminal(events, side)[0]["output_tokens"] == 16 for side in ("baseline", "optimized"))


def test_one_backend_down(monkeypatch, backends):
    url, *_ = backends
    # Reserve an unused port without listening; avoid relying on a particular free port.
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        down = f"http://127.0.0.1:{unused.getsockname()[1]}"
        with TestClient(configure(monkeypatch, down, url + "/ok")) as client:
            events = race(client)
    assert terminal(events, "baseline")[0]["type"] == "error"
    assert terminal(events, "optimized")[0]["type"] == "stats"


@pytest.mark.parametrize("mode,message", [("error", "midstream failure"), ("missing_usage", "no usage"),
                                          ("truncated", "without [DONE]"), ("bad_usage", "invalid completion_tokens")])
def test_backend_stream_failures(monkeypatch, backends, mode, message):
    url, *_ = backends
    with TestClient(configure(monkeypatch, url + "/ok", url + "/" + mode)) as client:
        events = race(client)
        metrics = client.get("/metrics").text
    assert terminal(events, "baseline")[0]["type"] == "stats"
    error, = terminal(events, "optimized")
    assert error["type"] == "error" and message in error["message"]
    assert any(e["type"] == "token" and e["side"] == "optimized" for e in events)
    assert 'demo_output_tokens_total{side="optimized"}' not in metrics


def test_specdec_and_metrics(monkeypatch, backends):
    url, *_ = backends
    with TestClient(configure(monkeypatch, url + "/ok", url + "/annotated")) as client:
        assert client.get("/health").json() == {"status": "ok"}
        events = race(client)
        metrics = client.get("/metrics")
    token = next(e for e in events if e["side"] == "optimized" and e["type"] == "token")
    assert token["specdec"] == [{"text": "<script>alert(1)</script>", "accepted": True},
                                {"text": " hello", "accepted": False}]
    assert token["rejected"] == ["<img src=x>"]
    assert terminal(events, "optimized")[0]["acceptance"] == .5
    assert "text/plain" in metrics.headers["content-type"]
    for side in ("baseline", "optimized"):
        assert f'demo_output_tokens_total{{side="{side}"}} 7.0' in metrics.text
        assert f'demo_ttft_seconds_count{{side="{side}"}} 1.0' in metrics.text
        assert f'demo_tpot_seconds_count{{side="{side}"}} 1.0' in metrics.text
    assert 'demo_draft_tokens_total{outcome="accepted",side="optimized"} 1.0' in metrics.text
    assert 'demo_draft_tokens_total{outcome="rejected",side="optimized"} 1.0' in metrics.text
    assert 'demo_draft_acceptance_ratio{side="optimized"} 0.5' in metrics.text


@pytest.mark.parametrize("mode,count", [("zero", 0), ("one", 1)])
def test_small_usage_counts_and_valid_limits(monkeypatch, backends, mode, count):
    url, *_ = backends
    with TestClient(configure(monkeypatch, url + "/" + mode, url + "/" + mode)) as client:
        response = client.post("/api/race", json={"prompt": "x" * 16000, "max_tokens": 2048})
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    for side in ("baseline", "optimized"):
        stats, = terminal(events, side)
        assert stats["type"] == "stats" and stats["output_tokens"] == count
        assert stats["tpot_s"] is None
        assert (stats["ttft_s"] is None) == (count == 0)


@pytest.mark.parametrize("body", [{}, {"prompt": ""}, {"prompt": "  \n"}, {"prompt": "x" * 16001},
    {"prompt": 42}, {"prompt": "x", "max_tokens": 0}, {"prompt": "x", "max_tokens": 2049},
    {"prompt": "x", "max_tokens": True}, {"prompt": "x", "max_tokens": 1.5},
    {"prompt": "x", "max_tokens": "12"}, {"prompt": "x", "unknown": "x"}])
def test_validation(body):
    with TestClient(create_app()) as client:
        assert client.post("/api/race", json=body).status_code == 422


def test_disconnect_cancels_both_upstreams(monkeypatch, backends):
    url, _, started, closed = backends
    app = configure(monkeypatch, url + "/hold_a", url + "/hold_b")
    with live_server(app) as gateway:
        with httpx.Client(timeout=5, trust_env=False) as client:
            with client.stream("POST", gateway + "/api/race", json={"prompt": "hello"}) as response:
                assert response.status_code == 200
                assert next(response.iter_lines()).startswith("data: ")
                assert all(event.wait(2) for event in started.values())
            assert all(event.wait(3) for event in closed.values()), "disconnect left an upstream running"


def test_html_is_local_and_uses_safe_text_insertion():
    with TestClient(create_app()) as client:
        response = client.get("/")
    assert response.status_code == 200
    html = response.text
    assert not re.search(r"https?://|(?:src|href)\s*=\s*['\"]//", html, re.I)
    assert "innerHTML" not in html and "insertAdjacentHTML" not in html and "document.write" not in html
    assert "span.textContent=text" in html
    assert "live_tokens_per_second" in html and "exact_usage" in html
    assert "fetch('/api/race'" in html


@pytest.mark.parametrize("first", ["baseline", "optimized"])
@pytest.mark.parametrize("mode", ["ok", "error"])
def test_eagle_engine_and_independent_completion(monkeypatch, backends, first, mode):
    url, *_ = backends
    monkeypatch.setenv("OPTIMIZED_ENGINE", "vllm-eagle")
    urls = {side: url + ("/" + mode if side == first else "/slow")
            for side in ("baseline", "optimized")}
    with TestClient(configure(monkeypatch, **urls)) as client:
        assert client.get("/api/config").json() == {"optimized_engine": "vllm-eagle"}
        events = race(client)
    ends = [e for e in events if e["type"] in ("stats", "error")]
    assert [e["side"] for e in ends] == [first, "optimized" if first == "baseline" else "baseline"]
    assert ends[0]["type"] == ("stats" if mode == "ok" else "error")
    assert ends[1]["type"] == "stats"
    for e in events:
        assert e["optimized_engine"] == "vllm-eagle"
        assert "live_tokens_per_second" not in e and "specdec" not in e and "rejected" not in e
        if e["type"] == "stats":
            assert e["acceptance"] is None
            assert e["output_tokens"] == 7
            assert e["tokens_per_second"] == pytest.approx(7 / e["e2e_s"])


def test_page_handles_completion_orders_and_failures():
    # Execute the real page script with a tiny DOM stub; no browser packages needed.
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable for page script test")
    script = Path("demo/static/index.html").read_text(encoding="utf-8").split("<script>")[1].split("</script>")[0]
    harness = r"""
const assert = require('node:assert/strict');
class Element {
  constructor() { this.textContent='';this.dataset={};this.children=[];this.hidden=false;this.classList={add(){},remove(){}}; }
  append(...items) { this.children.push(...items); }
  querySelector(selector) { return element(selector, this); }
  addEventListener() {}
}
const maps=new Map();
function element(selector, parent='root') {
  if(!maps.has(parent)) maps.set(parent,new Map());
  const map=maps.get(parent);
  if(!map.has(selector)) map.set(selector,new Element());
  return map.get(selector);
}
global.document={querySelector:selector=>element(selector),createElement:()=>new Element()};
global.fetch=()=>new Promise(()=>{});
"""
    checks = r"""
for(const first of sides) for(const failed of [true,false]) {
  reset();setEngine('vllm-eagle');
  assert.equal($('.legend').hidden,true);
  assert.equal($('#engine-note').hidden,false);
  assert.match($('#optimized h2').textContent,/EAGLE/);
  const other=sides.find(s=>s!==first);
  const stats=side=>({type:'stats',side,output_tokens:7,tokens_per_second:14,exact_usage:true,ttft_s:.1,tpot_s:.1,acceptance:null});
  receive({type:'token',side:first,text:'several tokens'});
  assert.equal(state[first].stats,null);
  receive(failed?{type:'error',side:first,message:'test failure'}:stats(first));
  const status=$('#'+first).querySelector('.state').textContent;
  receive({type:'token',side:other,text:'several tokens'});
  receive(stats(other));
  assert.equal($('#'+first).querySelector('.state').textContent,status);
  assert.equal(state[other].stats.output_tokens,7);
  if(failed) assert.match($('#speedup').textContent,/unavailable/);
  else assert.match($('#speedup').textContent,/1.00/);
  receive({type:'token',side:first,text:'late'});
  assert.equal(state[first].text,'several tokens');
}
setEngine('tree');
assert.equal($('.legend').hidden,false);
assert.equal($('#engine-note').hidden,true);
"""
    subprocess.run([node, "-e", harness + script + checks], check=True, capture_output=True, text=True)


def test_live_rate_uses_the_servers_token_count(monkeypatch):
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat():
        async def stream():
            for total in (3, 8):  # chunks hold several tokens
                await asyncio.sleep(.02)
                body = {"choices": [{"delta": {"content": "x"}}], "usage": {"completion_tokens": total}}
                yield "data: " + json.dumps(body) + "\n\n"
            yield 'data: {"choices": [], "usage": {"completion_tokens": 8}}\n\ndata: [DONE]\n\n'
        return StreamingResponse(stream(), media_type="text/event-stream")

    with live_server(app) as url, TestClient(configure(monkeypatch, baseline=url, optimized=url)) as client:
        events = race(client)
    for side in ("baseline", "optimized"):
        chunks = [e for e in events if e["side"] == side and e["type"] == "token"]
        final = next(e for e in events if e["side"] == side and e["type"] == "stats")
        assert len(chunks) == 2 and all(e["live_tokens_per_second"] > 0 for e in chunks)
        assert final["output_tokens"] == 8
        # 8 tokens slightly before the end: the live rate can only be a little above the final one
        assert chunks[-1]["live_tokens_per_second"] >= final["tokens_per_second"]
