"""Offline adversarial CPU regressions. Bug tests assert the intended behavior, without xfail."""
from contextlib import nullcontext
import asyncio
import base64
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest
import torch
import transformers

from draft_head.model import DraftHead, HeadConfig, load_head
from reference.specdec import generate_plain
from tree.fast import FastTree


@pytest.fixture(autouse=True)
def offline_single_thread(monkeypatch):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    yield
    torch.set_num_threads(old)


def models(seed=0, kind="llama", vocab=13):
    torch.manual_seed(seed)
    cls, model = ((transformers.LlamaConfig, transformers.LlamaForCausalLM) if kind == "llama"
                  else (transformers.Qwen2Config, transformers.Qwen2ForCausalLM))
    cfg = cls(vocab_size=vocab, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
              eos_token_id=None, bos_token_id=None)
    target = model(cfg).double().eval()
    head = DraftHead(HeadConfig.from_target(cfg)).double().eval()
    return target, head


def fast(target, head, **kw):
    return FastTree(target, head, max_len=80, buckets=(16, 32, 48), graphs=False, **kw)


@pytest.mark.parametrize("kind", ["llama", "qwen"])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("shortlist", [[5], [5, 5, 5], [8, 2, 8], list(range(13)), None])
@pytest.mark.parametrize("attention", ["torch", "triton"])
def test_shortlists_tokens_acceptance_and_reuse(kind, seed, shortlist, attention):
    target, head = models(seed, kind)
    engine = fast(target, head, budget=7, max_depth=4, threshold=0,
                  draft_vocab=shortlist, attention=attention)
    for prompt in [torch.tensor([1, 3, 2]), torch.tensor([6]), torch.arange(23) % 13]:
        expected = generate_plain(target, prompt, 12).tolist()
        seen, drafts = [], []
        original = engine._draft

        def capture(S):
            result = original(S)
            drafts.append(tuple(x.clone() for x in result))
            return result

        engine._draft = capture
        try:
            out, stats = engine.generate(prompt, 12, on_step=lambda n, a, r: seen.append((n, a, r)))
        finally:
            engine._draft = original
        assert out.tolist() == expected
        assert sum(stats.produced) == 11
        assert stats.target_calls == len(seen) - 1 == len(drafts)
        assert stats.accepted == [a for _, a, _ in seen[1:]]
        offset = 1
        for (new, accepted, rejected), (tokens, scores, depths, ancestors) in zip(seen[1:], drafts):
            valid = scores.isfinite()
            paths = [tokens[ancestors[i]].tolist() for i in range(len(tokens)) if valid[i]]
            matching = [p for p in paths if p == expected[offset:offset + len(p)]]
            # At the final truncation, a longer accepted path can extend beyond the requested answer.
            if offset + engine.D <= len(expected):
                assert accepted == min(max(map(len, matching), default=0), len(new))
            assert 0 <= accepted <= len(new)
            if shortlist is not None:
                assert set(new[:accepted] + rejected) <= set(shortlist)
                assert set(tokens[valid].tolist()) <= set(shortlist)
            offset += len(new)


@pytest.mark.parametrize("shortlist", [[], [-1], [13], [0, 2, 13], [-1, 0, 0]])
def test_invalid_shortlist_rejected(shortlist):
    target, head = models()
    with pytest.raises(ValueError, match="draft_vocab"):
        fast(target, head, budget=7, draft_vocab=shortlist)


@pytest.mark.parametrize("budget", [0, 1, 7])
@pytest.mark.parametrize("attention", ["torch", "triton"])
def test_limits_eos_and_deep_acceptance(budget, attention):
    target, head = models()
    # A constant, uniquely best token makes every singleton-shortlist draft correct.
    target.lm_head = torch.nn.Linear(16, 13, bias=True).double()
    with torch.no_grad():
        target.lm_head.weight.zero_()
        target.lm_head.bias.zero_()
        target.lm_head.bias[5] = 20
    engine = fast(target, head, budget=budget, max_depth=4, threshold=0,
                  draft_vocab=[5, 5], attention=attention)
    prompt = torch.tensor([1, 2, 3])
    for limit in range(11):
        for eos in [(), (5,), (2, 3, 8, 9)]:
            calls = []
            out, stats = engine.generate(prompt, limit, eos_ids=eos,
                                         on_step=lambda n, a, r: calls.append((n, a, r)))
            count = min(limit, 1) if 5 in eos else limit
            assert out.tolist() == [5] * count
            assert sum(map(lambda c: len(c[0]), calls)) == count
            assert sum(stats.produced) == max(count - 1, 0)
            assert stats.accepted == [a for _, a, _ in calls[1:]]
            if budget:
                assert all(a == min(budget, 4, len(n)) for n, a, _ in calls[1:])
            else:
                assert not any(stats.accepted)
    assert len(engine.generate(torch.ones(engine.capacity - 5, dtype=torch.long), 5)[0]) == 5
    with pytest.raises(ValueError, match="longer"):
        engine.generate(torch.ones(engine.capacity - 5, dtype=torch.long), 6)


@pytest.mark.parametrize("attention", ["torch", "triton"])
def test_graph_capture_restore_and_route_on_cpu(monkeypatch, attention):
    target, head = models()
    actual = fast(target, head, budget=7, max_depth=4, draft_vocab=[2, 2, 5], attention=attention)
    control = fast(target, head, budget=7, max_depth=4, draft_vocab=[2, 5], attention=attention)
    captures = []

    class Graph:
        def __init__(self):
            self.S = None
        def pool(self):
            return object()
        def replay(self):
            actual._step(self.S)

    def context(graph, **kwargs):
        graph.S = captures[-1]
        return nullcontext()

    record = actual._record
    def wrapped(S):
        captures.append(S)
        record(S)
    monkeypatch.setattr(actual, "_record", wrapped)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", context)
    actual.graphs = True
    actual.warm_up()
    for size in [1, 9, 24, 39, 1]:
        prompt = torch.arange(size) % 13
        a, sa = actual.generate(prompt, 12)
        b, sb = control.generate(prompt, 12)
        assert torch.equal(a, b) and sa == sb
    assert captures == actual.buckets  # reuse recorded graphs rather than recording per request


def test_frequency_and_slim_roundtrip(tmp_path):
    from dataclasses import asdict
    from draft_head.slim import slim
    from draft_head.vocab import by_frequency
    ids, counts = by_frequency([[], [4, 4, 2], [2, 8]], 13)
    assert ids.tolist() == [2, 4, 8] and counts.tolist() == [2, 2, 1]
    assert by_frequency([], 13)[0].numel() == 0
    _, head = models()
    ck = dict(config=asdict(head.cfg), target="local", step=123, state_dict=head.state_dict(), optimizer={"large": 1})
    small = slim(ck)
    assert set(small) == {"config", "target", "step", "state_dict"}
    path = tmp_path / "head.pt"
    torch.save(small, path)
    restored = load_head(path, dtype=torch.float16)
    for name, weight in head.state_dict().items():
        assert torch.equal(restored.state_dict()[name], weight.half())


def mock_suite(monkeypatch, tmp_path, counts=(10, 30, 20)):
    from bench import suite
    stopped = []
    monkeypatch.setattr(suite, "load_prompts", lambda *a: ["prompt"])
    monkeypatch.setattr(suite.gpu, "gpu_info", lambda *a: None)
    monkeypatch.setattr(suite, "gpu_state", lambda: "offline")
    monkeypatch.setattr(suite.serve, "start", lambda *a: "process")
    monkeypatch.setattr(suite.serve, "stop", lambda *a: stopped.append(a))
    stats = [dict(ttft_ms=n, tpot_ms=n, e2e_ms=n, tok_s_per_request=n, throughput_tok_s=n, output_tokens=n) for n in counts]
    monkeypatch.setattr(suite, "measure", lambda *a: (stats, [["text"] for _ in counts]))
    argv = ["--engines", "vllm-plain", "--datasets", "gsm8k", "--runs", str(len(counts)),
            "--out", str(tmp_path / "suite.csv"), "--texts", str(tmp_path / "texts.jsonl")]
    return suite, argv, stopped


def test_suite_csv_speed_medians_and_first_run_token_count(monkeypatch, tmp_path):
    suite, argv, stopped = mock_suite(monkeypatch, tmp_path)
    assert suite.main(argv) == 0
    row = list(csv.DictReader((tmp_path / "suite.csv").open()))[0]
    assert stopped
    assert float(row["tpot_ms"]) == 20
    assert float(row["output_tokens_per_run"]) == 10
    assert row["identical_outputs"] == "3 of 3"


def test_suite_stops_process_after_measurement_failure(monkeypatch, tmp_path):
    suite, argv, stopped = mock_suite(monkeypatch, tmp_path)
    def broken(*args):
        raise RuntimeError("measurement failed")
    monkeypatch.setattr(suite, "measure", broken)
    with pytest.raises(RuntimeError, match="measurement failed"):
        suite.main(argv)
    assert len(stopped) == 1
    assert not (tmp_path / "suite.csv").exists()


def test_start_tree_stops_on_failed_healthcheck(monkeypatch, tmp_path):
    from bench import suite
    stopped = []
    monkeypatch.setattr(suite.serve, "LOG_DIR", tmp_path)
    monkeypatch.setattr(suite.subprocess, "Popen", lambda *a, **kw: "process")
    monkeypatch.setattr(suite, "stop_tree", stopped.append)
    def failed(*a):
        raise RuntimeError("not healthy")
    monkeypatch.setattr(suite.serve, "wait_healthy", failed)
    with pytest.raises(RuntimeError, match="not healthy"):
        suite.start_tree(SimpleNamespace(head="h", port=1, tree_args=""))
    assert stopped == ["process"]


def mock_server_main(monkeypatch):
    from integration import server
    import draft_head.model
    import uvicorn
    seen = {}
    target, head = models()
    monkeypatch.setattr(torch, "load", lambda p, **kw: torch.tensor([5, 2, 8, 1]) if p == "vocab.pt" else {"target": "local"})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    monkeypatch.setattr(type(target), "cuda", lambda self: self)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: target)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: object())
    monkeypatch.setattr(draft_head.model, "load_head", lambda *a: head)
    monkeypatch.setattr(FastTree, "warm_up", lambda self: seen.update(engine=self))
    monkeypatch.setattr(server, "create_app", lambda *a, **kw: seen.update(app=kw) or object())
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: None)
    return server, seen


@pytest.mark.parametrize("attention,expected", [("kernel", "triton"), ("sdpa", "torch")])
def test_server_shortlist_size_and_attention_wired(monkeypatch, attention, expected):
    server, seen = mock_server_main(monkeypatch)
    server.main(["--draft-vocab", "vocab.pt", "--draft-vocab-size", "2", "--attention", attention])
    assert seen["engine"].ids.tolist() == [2, 5]
    assert seen["engine"].attention == expected
    assert seen["app"]["max_model_len"] == 4096


@pytest.mark.parametrize("flags", [
    ["--draft-vocab", "vocab.pt", "--draft-vocab-size", "-1"],
    ["--draft-vocab-size", "2"],
    ["--engine", "reference", "--draft-vocab", "vocab.pt"],
])
def test_server_rejects_ineffective_shortlist_options(monkeypatch, flags):
    server, seen = mock_server_main(monkeypatch)
    with pytest.raises(SystemExit):
        server.main(flags)


def test_start_tree_preserves_quoted_vocab_path(monkeypatch, tmp_path):
    from bench import suite
    seen = []
    monkeypatch.setattr(suite.serve, "LOG_DIR", tmp_path)
    monkeypatch.setattr(suite.subprocess, "Popen", lambda cmd, **kw: seen.append(cmd) or object())
    monkeypatch.setattr(suite.serve, "wait_healthy", lambda *a: None)
    suite.start_tree(SimpleNamespace(head="head.pt", port=8001,
                                    tree_args='--draft-vocab "folder with spaces/vocab.pt" --draft-vocab-size 2'))
    cmd = seen[0]
    assert cmd[cmd.index("--draft-vocab") + 1] == "folder with spaces/vocab.pt"


@pytest.mark.parametrize("script", ["race.sh", "check.sh"])
def test_colab_propagates_failed_python_exit(tmp_path, script):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("Bash unavailable")
    root = Path(__file__).resolve().parents[1]
    source = (root / "colab" / script).read_text()
    # Execute actual control flow with all external work replaced by an offline shell stub.
    source = source.replace('/tmp/venv/bin/python', './fail-python')
    source = source.replace('/tmp/o1.txt', './o1.txt').replace('/tmp/o2.txt', './o2.txt')
    source = source.replace('cd "$(dirname "$0")/.." || exit 1', 'cd "$1" || exit 1')
    if script == "race.sh":
        source = source.replace('if [ ! -f $HEAD ]; then', 'if false; then')
    (tmp_path / "fail-python").write_text('#!/bin/bash\necho "Error: injected failure" >&2\nexit 17\n', newline="\n")
    (tmp_path / "fail-python").chmod(0o755)
    (tmp_path / "check.sh").write_text('nvidia-smi() { :; }\n' + source, newline="\n")
    def bashpath(p):
        s = p.as_posix()
        return '/' + s[0].lower() + s[2:] if len(s) > 1 and s[1] == ':' else s
    result = subprocess.run([bash, bashpath(tmp_path / "check.sh"), bashpath(tmp_path)],
                            env={**os.environ, "STAGE": "race"}, capture_output=True, text=True, timeout=20)
    assert "injected failure" in result.stderr + result.stdout
    assert result.returncode != 0, result.stdout + result.stderr


def test_server_honors_all_model_eos_ids():
    import httpx
    from integration.server import create_app
    target, head = models()
    target.generation_config.eos_token_id = [5, 6]
    target.lm_head = torch.nn.Linear(16, 13, bias=True).double()
    with torch.no_grad():
        target.lm_head.weight.zero_()
        target.lm_head.bias.zero_()
        target.lm_head.bias[6] = 20
    engine = fast(target, head, budget=7, max_depth=3, draft_vocab=[6])
    class Tok:
        eos_token_id = 5
        def apply_chat_template(self, *a, **kw):
            return torch.tensor([[1, 2, 3]])
        def decode(self, ids, **kw):
            return ''.join(str(i) for i in ids if i not in (5, 6))
    app = create_app(target, head, Tok(), "local", generate=engine.generate)
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://local") as c:
            return await c.post('/v1/chat/completions', json=dict(model="local", messages=[dict(role="user", content="x")],
                                                                max_tokens=8, stream=True))
    response = asyncio.run(request())
    events = [json.loads(s[6:]) for s in response.text.splitlines() if s.startswith('data: {')]
    usage = [e['usage'] for e in events if 'usage' in e][-1]
    assert usage['completion_tokens'] == 1, response.text
    assert any(c.get('finish_reason') == 'stop' for e in events for c in e.get('choices', []))


def test_eos_inside_accepted_step_counts_only_emitted_tokens():
    target, head = models()
    prompt = torch.tensor([1, 3, 2])
    expected = generate_plain(target, prompt, 10).tolist()
    assert expected[0] != expected[1]
    engine = fast(target, head, budget=13, max_depth=4, threshold=0, draft_vocab=list(range(13)))
    calls = []
    out, stats = engine.generate(prompt, 10, eos_ids=(expected[1],),
                                 on_step=lambda n, a, r: calls.append((n, a, r)))
    assert out.tolist() == expected[:2]
    assert stats.accepted == [1] and stats.produced == [1]
    assert calls[1][1] == 1


def test_suite_rejects_zero_batch_without_hanging():
    from bench.suite import one_run
    async def run():
        # No HTTP request can start: the semaphore never admits even the first prompt.
        with pytest.raises(ValueError):
            await asyncio.wait_for(one_run("http://unused", "local", ["prompt"], 8, 0), timeout=0.2)
    asyncio.run(run())


def test_ties_handles_different_texts_with_identical_tokenization(monkeypatch, tmp_path):
    from bench import ties
    from tokenizers import Tokenizer, models as tm, normalizers
    # Real tokenizer, no vocabulary or model downloaded. Unicode normalization is many-to-one.
    backend = Tokenizer(tm.WordLevel({"[UNK]": 0, "[EOS]": 1, "prompt": 2, "é": 3}, unk_token="[UNK]"))
    backend.normalizer = normalizers.NFC()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]")
    monkeypatch.setattr(tok, "apply_chat_template", lambda *a, **kw: "prompt")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    target, _ = models(vocab=4)
    monkeypatch.setattr(type(target), "cuda", lambda self: self)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: target)
    original = torch.tensor
    def cpu_tensor(*a, **kw):
        if kw.get('device') == 'cuda':
            kw['device'] = 'cpu'
        return original(*a, **kw)
    monkeypatch.setattr(torch, 'tensor', cpu_tensor)
    rows = [dict(engine=e, dataset='d', index=0, prompt='prompt', text=t)
            for e, t in [('vllm-plain', 'é'), ('tree', 'e\u0301')]]
    path = tmp_path / 'texts.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
    assert tok('é')['input_ids'] == tok('e\u0301')['input_ids']
    ties.main(['--texts', str(path), '--out', str(tmp_path / 'ties.csv')])
    assert not (tmp_path / 'ties.csv').exists()


@pytest.mark.parametrize('failure', ['optimized', 'gateway', 'health', 'race', 'cleanup'])
def test_demo_cleanup_all_acquired_processes(monkeypatch, tmp_path, failure):
    from demo import run_real
    stopped = []
    def fail():
        raise RuntimeError('injected failure')
    monkeypatch.setattr(run_real.serve, 'start', lambda cfg: 'baseline')
    monkeypatch.setattr(run_real.serve, 'stop', lambda *a: stopped.append('baseline'))
    monkeypatch.setattr(run_real, 'start_tree', lambda *a, **kw: fail() if failure == 'optimized' else 'tree')
    monkeypatch.setattr(run_real.subprocess, 'Popen', lambda *a, **kw: fail() if failure == 'gateway' else 'gateway')
    monkeypatch.setattr(run_real.serve, 'wait_healthy', lambda *a: fail() if failure == 'health' else None)
    monkeypatch.setattr(run_real, 'race', lambda *a: fail())
    def stop(proc):
        stopped.append(proc)
        if failure == 'cleanup' and proc == 'gateway':
            fail()
    monkeypatch.setattr(run_real, 'stop_tree', stop)
    with pytest.raises(RuntimeError, match='injected failure'):
        run_real.main(['--head', 'local.pt', '--out', str(tmp_path / 'races.jsonl')])
    expected = {'optimized': ['baseline'], 'gateway': ['tree', 'baseline']}.get(failure, ['gateway', 'tree', 'baseline'])
    assert stopped == expected


def test_stop_tree_escalates_and_reaps_process():
    from bench.suite import stop_tree
    events = []
    class Process:
        def poll(self):
            return None
        def send_signal(self, sig):
            events.append('terminate')
        def wait(self, timeout=None):
            events.append(('wait', timeout))
            if timeout is not None:
                raise subprocess.TimeoutExpired('fake', timeout)
            return 0
        def kill(self):
            events.append('kill')
    stop_tree(Process())
    assert events == ['terminate', ('wait', 30), 'kill', ('wait', None)]


def test_submit_preserves_command_and_propagates_push_failure(monkeypatch, tmp_path):
    from kaggle_jobs import submit
    (tmp_path / 'test.py').write_text('print("offline")')
    monkeypatch.setattr(submit, 'ROOT', tmp_path)
    monkeypatch.setattr(submit, 'source_files', lambda: [Path('test.py')])
    monkeypatch.setattr(submit.tempfile, 'tempdir', str(tmp_path))
    commands = ['-m pytest tests', '-c "print(123)"']
    monkeypatch.setattr(sys, 'argv', ['submit.py', '--hours', '0.5', '--attach', 'previous', 'test', *commands])
    def push(cmd, **kw):
        assert cmd[0] == 'kaggle' and cmd[-1] == '1800'
        folder = Path(cmd[cmd.index('-p') + 1])
        script = (folder / 'run.py').read_text(encoding='utf-8')
        compile(script, 'run.py', 'exec')
        assert f'for c in {commands!r}:' in script
        meta = json.loads((folder / 'kernel-metadata.json').read_text())
        assert meta['kernel_sources'] == ['niviivin/specdec-previous']
        assert meta['is_private'] is True
        data = script.split('base64.b64decode("""', 1)[1].split('"""', 1)[0]
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(data))) as archive:
            assert archive.getnames() == ['test.py']
        return subprocess.CompletedProcess(cmd, 17)
    monkeypatch.setattr(submit.subprocess, 'run', push)
    with pytest.raises(SystemExit) as exc:
        submit.main()
    assert exc.value.code == 17
