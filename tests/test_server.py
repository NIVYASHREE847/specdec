import asyncio
from types import SimpleNamespace

import httpx
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")

from baseline.client import stream_chat  # noqa: E402
from draft_head.model import DraftHead, HeadConfig  # noqa: E402
from integration import server  # noqa: E402
from reference.specdec import generate_plain  # noqa: E402
from tests.test_specdec import tiny  # noqa: E402

PROMPT = torch.tensor([[1, 2, 3, 4]])


class ByteTok:
    """Tokens are single bytes of UTF-8, so many characters need two tokens."""
    table = "aé b日c€d".encode() + bytes(range(97, 123))
    eos_token_id = 49

    def apply_chat_template(self, messages, **kw):
        return PROMPT

    def decode(self, ids, **kw):
        return b"".join(self.table[i % len(self.table)].to_bytes(1, "big") for i in ids if i != 49).decode(errors="replace")


@pytest.fixture(scope="module")
def parts():
    target = tiny(0)
    torch.manual_seed(1)
    return target, DraftHead(HeadConfig.from_target(target.config)).double().eval()


def client(parts, **kw):
    app = server.create_app(*parts, ByteTok(), "m", adaptive=True, threshold=0, budget=12, **kw)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app))


def test_stream_matches_greedy_and_benchmark_client(parts):
    async def go():
        async with client(parts) as c:
            return await asyncio.gather(*(stream_chat(c, "http://x", "m", "hi", n) for n in (1, 2, 30)))
    for n, r in zip((1, 2, 30), asyncio.run(go())):
        assert r.ok, r.error
        assert r.output_tokens == n
        assert r.text == ByteTok().decode(generate_plain(parts[0], PROMPT[0], n).tolist())


def test_detokenizer_never_splits_a_character():
    d = server.Detokenizer(ByteTok())
    pieces = [d.push(i) for i in range(12)]
    assert "".join(pieces) == "aé b日c€d"[:len("".join(pieces))] and not any("\ufffd" in p for p in pieces)


def test_bad_requests_are_rejected(parts):
    async def go():
        base = {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 4, "stream": True}
        async with client(parts, max_model_len=20) as c:
            return [(await c.post("http://x/v1/chat/completions", json={**base, **ch})).status_code
                    for ch in ({"temperature": 1}, {"stream": False}, {"model": "z"}, {"max_tokens": 17}, {"max_tokens": 0}, {})]
    assert asyncio.run(go()) == [400, 400, 404, 400, 422, 200]


def test_failure_reaches_the_client_and_server_recovers(parts, monkeypatch):
    async def go():
        async with client(parts) as c:
            with monkeypatch.context() as m:
                m.setattr(server, "generate_with_tree", lambda *a, **k: 1 / 0)
                bad = await stream_chat(c, "http://x", "m", "hi", 5)
            return bad, await stream_chat(c, "http://x", "m", "hi", 5)
    bad, good = asyncio.run(go())
    assert "ZeroDivisionError" in bad.error and good.ok


def test_disconnect_stops_generation_and_frees_the_gpu(parts, monkeypatch):
    steps = []
    real = server.generate_with_tree

    def slow(*a, on_step, **k):
        def step(*args):
            steps.append(1)
            import time
            time.sleep(0.01)
            return on_step(*args)
        return real(*a, on_step=step, **k)

    monkeypatch.setattr(server, "generate_with_tree", slow)

    async def go():
        app = server.create_app(*parts, ByteTok(), "m", adaptive=True, budget=1, max_depth=1)
        route = next(r for r in app.routes if getattr(r, "path", "") == "/v1/chat/completions")
        req = server.ChatRequest(model="m", messages=[{"role": "user", "content": "x"}], max_tokens=200, stream=True, ignore_eos=True)
        it = (await route.endpoint(req)).body_iterator
        for _ in range(4):
            await it.__anext__()
        await it.aclose()
        n = len(steps)
        await asyncio.sleep(0.1)
        assert len(steps) == n < 60  # stopped, not running on in the background
        chunks = [c async for c in (await route.endpoint(SimpleNamespace(**{**req.model_dump(), "max_tokens": 3}))).body_iterator]
        assert chunks[-1] == "data: [DONE]\n\n"
    asyncio.run(asyncio.wait_for(go(), 30))


def test_client_that_stops_reading_does_not_block_others(parts):
    async def go():
        app = server.create_app(*parts, ByteTok(), "m", adaptive=True, budget=4)
        chat = next(r for r in app.routes if getattr(r, "path", "") == "/v1/chat/completions").endpoint
        req = server.ChatRequest(model="m", messages=[{"role": "user", "content": "x"}], max_tokens=20, stream=True, ignore_eos=True)
        stalled = (await chat(req)).body_iterator
        for _ in range(2):  # generation has started, then the client stops reading
            await stalled.__anext__()
        other = [c async for c in (await chat(req)).body_iterator]
        assert other[-1] == "data: [DONE]\n\n"
        assert [c async for c in stalled][-1] == "data: [DONE]\n\n"  # and the slow client still gets everything
    asyncio.run(asyncio.wait_for(go(), 20))
