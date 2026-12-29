"""The real gateway process and the race client, with two fake model servers behind them."""
import json
import socket

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("prometheus_client")

from demo import run_real  # noqa: E402
from tests.fake_server import FakeServer  # noqa: E402


@pytest.mark.parametrize("engine,k", [("tree", None), ("vllm-eagle", None), ("vllm-eagle", 4)])
def test_races_run_through_the_real_gateway(tmp_path, monkeypatch, engine, k):
    stopped, configs = [], []
    with FakeServer() as a, FakeServer() as b, socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        real_url = run_real.serve.base_url
        monkeypatch.setattr(run_real.serve, "base_url", lambda p: real_url({8000: a.port, 8001: b.port}.get(p, p)))
        monkeypatch.setattr(run_real.serve, "start", lambda cfg: configs.append(cfg) or f"vllm {cfg.port}")
        monkeypatch.setattr(run_real.serve, "stop", lambda p, proc: stopped.append(proc))
        monkeypatch.setattr(run_real, "start_tree", lambda args, gpu_index: f"tree on {gpu_index}")
        real_stop = run_real.stop_tree
        monkeypatch.setattr(run_real, "stop_tree", lambda p: stopped.append(p) if isinstance(p, str) else real_stop(p))
        out = tmp_path / "races.jsonl"
        flags = ["--head", "h"] if engine == "tree" else ["--optimized", engine, "--head-vllm", "exported head"]
        if k is not None:
            flags += ["--k", str(k)]
        assert run_real.main([*flags, "--port", str(port), "--max-tokens", "6", "--out", str(out)]) == 0
    rows = [json.loads(x) for x in open(out, encoding="utf-8")]
    assert len(rows) == len(run_real.PROMPTS) and all(r["identical"] and r["optimized_output_tokens"] == 6 for r in rows)
    assert all(r["optimized_engine"] == engine for r in rows)
    assert stopped == (["tree on 1"] if engine == "tree" else ["vllm 8001"]) + ["vllm 8000"]
    assert (configs[0].port, configs[0].gpu, configs[0].extra_args) == (8000, 0, [])
    if engine == "vllm-eagle":
        assert (configs[1].port, configs[1].gpu) == (8001, 1)
        assert configs[1].extra_args[0] == "--speculative-config"
        assert json.loads(configs[1].extra_args[1]) == {
            "method": "eagle", "model": "exported head", "num_speculative_tokens": k or 2}
        assert all(r["tokens"] is None for r in rows)


@pytest.mark.parametrize("flags", [[], ["--optimized", "vllm-eagle"],
                                  ["--head", "h", "--k", "0"]])
def test_invalid_options_start_nothing(monkeypatch, flags):
    monkeypatch.setattr(run_real.serve, "start", lambda cfg: pytest.fail("unexpected start"))
    with pytest.raises(SystemExit):
        run_real.main(flags)


@pytest.mark.parametrize("failure", ["optimized", "gateway", "health", "race", "cleanup"])
def test_failure_cleanup(monkeypatch, failure):
    stopped = []
    def fail():
        raise RuntimeError("deliberate")
    def start(cfg):
        if cfg.port == 8001 and failure == "optimized":
            fail()  # serve.start owns cleanup until it returns
        return cfg.port
    monkeypatch.setattr(run_real.serve, "start", start)
    monkeypatch.setattr(run_real.serve, "stop", lambda port, proc: stopped.append(port))
    monkeypatch.setattr(run_real.subprocess, "Popen", lambda *a, **kw: fail() if failure == "gateway" else "gate")
    monkeypatch.setattr(run_real.serve, "wait_healthy", lambda *a: fail() if failure == "health" else None)
    monkeypatch.setattr(run_real, "race", lambda *a: fail())
    def stop_gate(proc):
        stopped.append(proc)
        if failure == "cleanup":
            fail()
    monkeypatch.setattr(run_real, "stop_tree", stop_gate)
    with pytest.raises(RuntimeError, match="deliberate"):
        run_real.main(["--optimized", "vllm-eagle", "--head-vllm", "h"])
    assert stopped == ({"optimized": [8000], "gateway": [8001, 8000]}.get(failure, ["gate", 8001, 8000]))


@pytest.mark.parametrize("failure", ["metadata", "health"])
def test_vllm_partial_start_is_stopped(monkeypatch, tmp_path, failure):
    stopped = []
    monkeypatch.setattr(run_real.serve, "LOG_DIR", tmp_path)
    monkeypatch.setattr(run_real.serve, "is_healthy", lambda url: False)
    monkeypatch.setattr(run_real.serve.gpu, "compute_capability", lambda gpu: None)
    def info(gpu):
        if failure == "metadata":
            raise RuntimeError("deliberate")
    monkeypatch.setattr(run_real.serve.gpu, "gpu_info", info)
    proc = type("Process", (), {"pid": 123})()
    monkeypatch.setattr(run_real.serve.subprocess, "Popen", lambda *a, **kw: proc)
    monkeypatch.setattr(run_real.serve, "stop", lambda port, p: stopped.append((port, p)))
    def unhealthy(*a):
        raise RuntimeError("deliberate")
    monkeypatch.setattr(run_real.serve, "wait_healthy", unhealthy)
    with pytest.raises(RuntimeError, match="deliberate"):
        run_real.serve.start(run_real.serve.ServeConfig(port=8001, gpu=1))
    assert stopped == [(8001, proc)]
