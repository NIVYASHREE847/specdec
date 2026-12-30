"""A download in parts must survive broken requests and refuse wrong data."""
import hashlib

import httpx
import pytest

from common import fetch

DATA = bytes(range(256)) * 5


@pytest.fixture
def server(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request.headers["Range"])
        if len(calls) == 2:
            raise httpx.ReadError("broken")
        a, b = map(int, request.headers["Range"][6:].split("-"))
        return httpx.Response(206, content=DATA[a:b + 1])

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    return calls


def test_retries_and_joins(server, tmp_path):
    p = fetch.fetch_in_parts("http://x/f", tmp_path / "f", len(DATA), hashlib.sha256(DATA).hexdigest(), part=500, wait=0)
    assert p.read_bytes() == DATA and len(server) == 4  # 3 parts, one repeated


def test_wrong_checksum(server, tmp_path):
    with pytest.raises(ValueError, match="checksum"):
        fetch.fetch_in_parts("http://x/f", tmp_path / "f", len(DATA), "0" * 64, part=500, wait=0)
