import csv
import json

import pytest

from bench import suite
from tests.fake_server import MODEL, FakeServer


def test_spread_covers_the_dataset():
    assert suite.spread(list(range(80)), 4) == [0, 20, 40, 60]
    assert suite.spread([1, 2], 5) == [1, 2]


def test_engines_are_compared_with_the_first_plain_run(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, "load_prompts", lambda name, n: [f"{name} {i}" for i in range(n)])
    stopped = []
    monkeypatch.setattr(suite.serve, "start", lambda cfg: "vllm")
    monkeypatch.setattr(suite.serve, "stop", lambda port, proc: stopped.append(proc))
    monkeypatch.setattr(suite, "start_tree", lambda args: "tree")
    monkeypatch.setattr(suite, "stop_tree", stopped.append)
    real, seen = suite.one_run, []

    async def one_run(url, model, prompts, max_tokens, batch_size):
        s, texts = await real(url, model, prompts, max_tokens, batch_size)
        seen.append(1)
        if len(stopped) == 1:  # second engine: one wrong answer in every run
            texts[0] += "!"
        return s, texts

    monkeypatch.setattr(suite, "one_run", one_run)
    out, texts = tmp_path / "s.csv", tmp_path / "t.jsonl"
    with FakeServer() as srv:
        assert suite.main(["--port", str(srv.port), "--model", MODEL, "--head", "h", "--head-vllm", "v", "--datasets", "gsm8k",
                           "--num-prompts", "3", "--max-tokens", "8", "--runs", "2", "--batch-sizes", "1", "2",
                           "--out", str(out), "--texts", str(texts)]) == 0
    rows = list(csv.DictReader(open(out, newline="")))
    assert [(r["engine"], r["batch_size"], r["identical_outputs"]) for r in rows] == [
        ("vllm-plain", "1", "6 of 6"), ("vllm-plain", "2", "6 of 6"),
        ("vllm-eagle", "1", "4 of 6"), ("vllm-eagle", "2", "4 of 6"), ("tree", "1", "6 of 6")]
    assert all(float(r["tok_s_per_request"]) > 0 for r in rows) and stopped == ["vllm", "vllm", "tree"]
    assert len([json.loads(x) for x in open(texts, encoding="utf-8")]) == 15 and len(seen) == 15


@pytest.mark.parametrize("argv", [["--engines", "tree", "--head", "h"], ["--engines", "vllm-plain", "tree"], ["--engines", "vllm-plain", "vllm-eagle"]])
def test_bad_arguments_stop_early(argv):
    with pytest.raises(SystemExit):
        suite.main(argv)
