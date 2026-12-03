"""Run the real benchmark entry point against the fake server (CPU only)."""
import csv

from baseline import benchmark, serve
from tests.fake_server import MODEL, FakeServer


def test_benchmark_end_to_end_writes_csv(tmp_path, monkeypatch, capsys):
    # The fake server was not started by serve.py, so there is no meta json.
    monkeypatch.setattr(serve, "read_meta", lambda port: None)
    out, runs_out = tmp_path / "baseline.csv", tmp_path / "runs.csv"
    with FakeServer() as srv:
        rc = benchmark.main([
            "--port", str(srv.port), "--model", MODEL,
            "--batch-sizes", "1", "4", "--runs", "3", "--warmup", "1", "--max-tokens", "8",
            "--out", str(out), "--runs-out", str(runs_out), "--label", "fake",
        ])
    assert rc == 0
    rows = list(csv.DictReader(open(out, newline="")))
    assert [r["batch_size"] for r in rows] == ["1", "4"]
    for r in rows:
        assert r["label"] == "fake" and r["vllm_version"] == "fake-0.0"
        assert float(r["ttft_ms"]) > 0 and float(r["tpot_ms"]) > 0
        assert float(r["throughput_tok_s"]) > 0
        assert float(r["peak_kv_cache_usage_pct"]) == 12.5
    assert len(list(csv.DictReader(open(runs_out, newline="")))) == 2 * 3
    assert "thru tok/s" in capsys.readouterr().out


def test_benchmark_refuses_wrong_model(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "read_meta", lambda port: None)
    with FakeServer() as srv:
        try:
            benchmark.main(["--port", str(srv.port), "--model", "other/model", "--out", str(tmp_path / "x.csv")])
        except RuntimeError as e:
            assert "not 'other/model'" in str(e)
        else:
            raise AssertionError("expected RuntimeError")
