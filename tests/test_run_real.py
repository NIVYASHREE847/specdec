"""The real gateway process and the race client, with two fake model servers behind them."""
import json
import socket

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("prometheus_client")

from demo import run_real  # noqa: E402
from tests.fake_server import FakeServer  # noqa: E402


def test_races_run_through_the_real_gateway(tmp_path, monkeypatch):
    stopped = []
    with FakeServer() as a, FakeServer() as b, socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        real_url = run_real.serve.base_url
        monkeypatch.setattr(run_real.serve, "base_url", lambda p: real_url({8000: a.port, 8001: b.port}.get(p, p)))
        monkeypatch.setattr(run_real.serve, "start", lambda cfg: "vllm")
        monkeypatch.setattr(run_real.serve, "stop", lambda p, proc: stopped.append(proc))
        monkeypatch.setattr(run_real, "start_tree", lambda args, gpu_index: f"tree on {gpu_index}")
        real_stop = run_real.stop_tree
        monkeypatch.setattr(run_real, "stop_tree", lambda p: stopped.append(p) if isinstance(p, str) else real_stop(p))
        out = tmp_path / "races.jsonl"
        assert run_real.main(["--head", "h", "--port", str(port), "--max-tokens", "6", "--out", str(out)]) == 0
    rows = [json.loads(x) for x in open(out, encoding="utf-8")]
    assert len(rows) == len(run_real.PROMPTS) and all(r["identical"] and r["optimized_output_tokens"] == 6 for r in rows)
    assert stopped == ["tree on 1", "vllm"]
