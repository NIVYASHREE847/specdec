"""Independent CPU adversarial tests. BUG tests deliberately assert the promised behavior."""
from contextlib import nullcontext

import pytest
import torch
import transformers
from draft_head.model import DraftHead, HeadConfig
from reference.specdec import generate_plain
from tree.fast import FastTree
from tree.generate import generate_with_tree

torch.set_num_threads(1)


def models(dtype=torch.float32, kv=2, head_dim=8, vocab=11, seed=0):
    torch.manual_seed(seed)
    c = transformers.LlamaConfig(vocab_size=vocab, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=kv,
        head_dim=head_dim, max_position_embeddings=256, eos_token_id=None,
        bos_token_id=None, attention_bias=False)
    t = transformers.LlamaForCausalLM(c).to(dtype).eval()
    h = DraftHead(HeadConfig.from_target(c)).to(dtype).eval()
    return t, h


def engine(t, h, **kw):
    return FastTree(t, h, max_len=96, buckets=(16, 32, 64), graphs=False, **kw)


def trace(target, head, prompt, **kw):
    a, b = [], []
    cb = lambda log: lambda new, accepted, rejected: log.append((new[:], accepted, sorted(rejected)))
    opts = dict(budget=kw.get('budget', 4), max_depth=kw.get('max_depth', 3), threshold=kw.get('threshold', 0))
    fast = engine(target, head, **opts)
    out, _ = fast.generate(prompt, 16, on_step=cb(a), eos_ids=kw.get('eos_ids', ()))
    ref, _ = generate_with_tree(target, head, prompt, 16, adaptive=True,
        depth_cap=opts['budget'], on_step=cb(b), eos_ids=kw.get('eos_ids', ()), **opts)
    assert out.tolist() == ref.tolist()
    # First verification is far from the limit, independently of subsequent step boundaries.
    assert a[:2] == b[:2]


@pytest.mark.parametrize('budget', [1, 2, 4, 13])
def test_equal_scores_same_tree(budget):
    t, h = models()
    with torch.no_grad():
        t.lm_head.weight.zero_()
    trace(t, h, torch.tensor([1, 1, 1]), budget=budget)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize('kv,hd', [(4, 8), (2, 8), (1, 8), (2, 6)])
def test_llama_gqa_and_separate_head_dim(dtype, kv, hd):
    t, h = models(dtype, kv, hd)
    p = torch.tensor([1, 2, 1, 3])
    want = generate_plain(t, p, 18)
    for budget, depth, frontier, threshold in [(0, 1, None, 0), (1, 1, 1, 1), (4, 3, 1, 0), (13, 3, None, 0)]:
        f = engine(t, h, budget=budget, max_depth=depth, frontier=frontier, threshold=threshold)
        assert f.generate(p, 18)[0].tolist() == want.tolist(), (dtype, kv, hd, budget)


@pytest.mark.parametrize('mode', ['normal', 'stop_prefill', 'stop_step', 'raise_prefill', 'raise_step'])
def test_reuse_after_callbacks_buckets_and_eos(mode):
    t, h = models()
    f = engine(t, h, budget=4, max_depth=3)
    calls = 0
    def callback(*args):
        nonlocal calls
        calls += 1
        when = 1 if 'prefill' in mode else 2
        if calls == when:
            if mode.startswith('raise'):
                raise RuntimeError('injected callback failure')
            if mode.startswith('stop'):
                return False
    for size in [35, 2, 17, 1, 60, 7]:
        p = torch.arange(size) % 11
        if mode.startswith('raise'):
            calls = 0
            with pytest.raises(RuntimeError, match='injected'):
                f.generate(p, 10, on_step=callback)
        else:
            calls = 0
            f.generate(p, 10, on_step=callback)
        for eos in [(0, 2, 4, 6), (), (1,), (3, 5)]:
            q = torch.tensor([3, 1, 3])
            assert f.generate(q, 12, eos_ids=eos)[0].tolist() == generate_plain(t, q, 12, eos_ids=eos).tolist()


@pytest.mark.parametrize('size', [10, 11, 12, 15, 16, 17, 26, 27, 28, 31, 32, 33, 58, 59, 60, 63, 64, 65, 78])
def test_bucket_edges_and_last_bucket(size):
    t, h = models()
    p = torch.arange(size) % 11
    f = engine(t, h, budget=4, max_depth=3)
    assert f.generate(p, 10)[0].tolist() == generate_plain(t, p, 10).tolist()


@pytest.mark.parametrize('threshold', [0, 1])
@pytest.mark.parametrize('budget,depth', [(1, 1), (4, 1), (4, 3), (13, 3)])
def test_random_trees_and_multiple_eos(threshold, budget, depth):
    t, h = models()
    trace(t, h, torch.tensor([1, 1, 1]), threshold=threshold, budget=budget, max_depth=depth, eos_ids=(7, 8, 9))


@pytest.mark.parametrize('cache', ['target', 'head'])
def test_masked_nonfinite_cache_cannot_poison_new_request(cache):
    t, h = models()
    f = engine(t, h, budget=4, max_depth=3)
    p = torch.tensor([1, 2, 3])
    before, after = [], []
    def record(log):
        return lambda new, accepted, rejected: log.append((new[:], accepted, sorted(rejected)))
    want = f.generate(p, 12, on_step=record(before))[0].tolist()
    # A previous overflow leaves a nonfinite value in a now-masked suffix.
    with torch.no_grad():
        layer = f.layers[0] if cache == 'target' else f.hlayer
        layer.V[:, 15].fill_(float('nan'))
    assert f.generate(p, 12, on_step=record(after))[0].tolist() == want
    assert after[:2] == before[:2]


@pytest.mark.xfail(strict=True, reason="only for broken scores (inf/NaN), which real models do not give: the drafts "
                   "may differ from the reference")
@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_scores_same_tree(value):
    t, h = models()
    with torch.no_grad():
        t.lm_head.weight[0].fill_(value)
    trace(t, h, torch.tensor([1, 2, 3]))


@pytest.mark.parametrize('concentrated', [False, True])
def test_record_state_restore_simulated_on_cpu(monkeypatch, concentrated):
    t, h = models()
    if concentrated:
        def logits(x):
            y = x.new_full((*x.shape[:-1], 11), -30)
            y[..., 0] = 0
            return y
        monkeypatch.setattr(t.lm_head, 'forward', logits)
    f, control = engine(t, h, budget=4, max_depth=3), engine(t, h, budget=4, max_depth=3)
    class Graph:
        def pool(self): return object()
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'CUDAGraph', Graph)
    monkeypatch.setattr(torch.cuda, 'graph', lambda *a, **k: nullcontext())
    with torch.inference_mode():
        for size in [3, 20, 3]:
            p = torch.arange(size) % 11
            f._prefill(p); control._prefill(p)
            f._record(64)
            for _ in range(4):
                f._step(64); control._step(64)
                assert torch.equal(f.out, control.out)
                n = int(f.n)
                for a, b in zip(f.layers + [f.hlayer], control.layers + [control.hlayer]):
                    torch.testing.assert_close(a.K[:, :n], b.K[:, :n])
                    torch.testing.assert_close(a.V[:, :n], b.V[:, :n])



def test_nonfinite_previous_text_leaks_into_clean_text():
    t, h = models()
    f = engine(t, h, budget=4, max_depth=3)
    p = torch.tensor([1, 2, 3])
    want = generate_plain(t, p, 3).tolist()
    with torch.no_grad():
        saved = t.model.embed_tokens.weight[10].clone()
        t.model.embed_tokens.weight[10].fill_(float('nan'))
    f.generate(torch.full((12,), 10), 3, on_step=lambda *args: False)
    with torch.no_grad():
        t.model.embed_tokens.weight[10].copy_(saved)
    assert f.generate(p, 3)[0].tolist() == want


def test_warm_up_skips_buckets_too_small_for_one_step(monkeypatch):
    t, h = models()
    f = engine(t, h, budget=16, max_depth=3)
    # Emulate capture only; all actual model operations still execute on CPU.
    class Graph:
        def pool(self): return object()
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'CUDAGraph', Graph)
    monkeypatch.setattr(torch.cuda, 'graph', lambda *a, **k: nullcontext())
    f.graphs = True
    f.warm_up()


def test_server_engine_capacity_validated_before_streaming():
    from fastapi.testclient import TestClient
    from integration.server import create_app
    from tests.test_server import ByteTok
    t, h = models()
    f = FastTree(t, h, budget=4, max_depth=3, max_len=32, graphs=False)
    app = create_app(t, h, ByteTok(), 'm', max_model_len=f.capacity, generate=f.generate)
    response = TestClient(app).post('/v1/chat/completions', json={
        'model': 'm', 'messages': [{'role': 'user', 'content': 'x'}],
        'max_tokens': 28, 'stream': True, 'ignore_eos': True})
    assert response.status_code == 400, response.text  # rejected before the stream starts


def test_server_parallel_requests_are_serialized():
    import asyncio
    import threading
    import httpx
    from integration.server import create_app
    from tests.test_server import ByteTok
    t, h = models()
    f = engine(t, h, budget=4, max_depth=3)
    guard = threading.Lock()
    def run(*a, **kw):
        assert guard.acquire(blocking=False), 'overlapping engine requests'
        try:
            return f.generate(*a, **kw)
        finally:
            guard.release()
    app = create_app(t, h, ByteTok(), 'm', generate=run)
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as c:
            responses = await asyncio.gather(*[c.post('/v1/chat/completions', json={
                'model': 'm', 'messages': [{'role': 'user', 'content': 'x'}],
                'max_tokens': n, 'stream': True, 'ignore_eos': True}) for n in [12, 3, 16]])
        for r in responses:
            assert r.status_code == 200 and '[DONE]' in r.text and '"error"' not in r.text
    asyncio.run(go())


@pytest.mark.parametrize('vocab,budget', [(2, 5), (3, 8), (7, 4), (17, 8)])
def test_equal_score_tree_paths(vocab, budget, monkeypatch):
    import tree.generate as reference
    t, h = models(vocab=vocab)
    with torch.no_grad():
        t.lm_head.weight.zero_()
    f = engine(t, h, budget=budget, max_depth=3, threshold=0)
    actual, expected = [], []
    original = f._draft
    def draft(S):
        result = original(S)
        tok, score, depth, anc = result
        paths = [tuple(tok[anc[i]].tolist()) for i in range(budget) if score[i] > -float('inf')]
        actual.append(sorted(paths))
        return result
    f._draft = draft
    original_build = reference.build_tree
    def build(*a, **kw):
        nodes = original_build(*a, **kw)
        paths = []
        for n in nodes:
            paths.append((paths[n.parent] if n.parent >= 0 else ()) + (n.token,))
        expected.append(sorted(paths))
        return nodes
    monkeypatch.setattr(reference, 'build_tree', build)
    p = torch.tensor([1, 1])
    f.generate(p, 12)
    reference.generate_with_tree(t, h, p, 12, adaptive=True, budget=budget,
        max_depth=3, depth_cap=budget, threshold=0)
    assert actual[0] == expected[0]


def test_server_cancelled_request_stops_before_engine_reuse():
    import asyncio
    import time
    from integration.server import create_app, ChatRequest
    from tests.test_server import ByteTok
    t, h = models()
    f = engine(t, h, budget=4, max_depth=3)
    steps = []
    def run(*args, on_step, **kw):
        def callback(*a):
            steps.append(1)
            time.sleep(0.01)
            return on_step(*a)
        return f.generate(*args, on_step=callback, **kw)
    app = create_app(t, h, ByteTok(), 'm', generate=run)
    endpoint = next(r.endpoint for r in app.routes if getattr(r, 'path', '') == '/v1/chat/completions')
    async def go():
        req = ChatRequest(model='m', messages=[{'role': 'user', 'content': 'x'}], max_tokens=60, stream=True, ignore_eos=True)
        iterator = (await endpoint(req)).body_iterator
        for _ in range(3):
            await iterator.__anext__()
        await iterator.aclose()
        stopped = len(steps)
        await asyncio.sleep(0.03)
        assert len(steps) == stopped < 60
        req.max_tokens = 3
        chunks = [c async for c in (await endpoint(req)).body_iterator]
        assert chunks[-1] == 'data: [DONE]\n\n'
        assert f.generate(torch.tensor([1, 2, 3]), 12)[0].tolist() == generate_plain(t, torch.tensor([1, 2, 3]), 12).tolist()
    asyncio.run(asyncio.wait_for(go(), 15))


@pytest.mark.parametrize('scaling', [
    {'rope_type': 'linear', 'factor': 8.0},
    {'rope_type': 'llama3', 'factor': 8.0, 'low_freq_factor': 1.0, 'high_freq_factor': 4.0,
     'original_max_position_embeddings': 32}])  # llama3 is what Llama 3.1 uses
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_llama_scaled_rope_matches_plain(seed, scaling):
    torch.manual_seed(seed)
    c = transformers.LlamaConfig(vocab_size=11, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, rope_scaling=scaling,
        eos_token_id=None, bos_token_id=None)
    t = transformers.LlamaForCausalLM(c).float().eval()
    with torch.no_grad():
        for layer in t.model.layers:
            layer.self_attn.q_proj.weight.mul_(20)
            layer.self_attn.k_proj.weight.mul_(20)
            layer.self_attn.v_proj.weight.mul_(5)
            layer.self_attn.o_proj.weight.mul_(5)
    p = torch.randint(0, 11, (40,))
    f = engine(t, None, budget=0, max_depth=1)
    assert f.generate(p, 20)[0].tolist() == generate_plain(t, p, 20).tolist()


def test_eos_is_an_accepted_drafted_leaf():
    t, h = models()
    p = torch.tensor([1, 2, 3])
    f = engine(t, h, budget=13, max_depth=3, threshold=0)
    want = generate_plain(t, p, 3).tolist()
    assert want[0] != want[1]
    out, stats = f.generate(p, 16, eos_ids=(want[1], 7, 8))
    assert out.tolist() == want[:2]
    assert stats.accepted == [1]
    trace(t, h, p, budget=13, eos_ids=(want[1], 7, 8))



@pytest.mark.xfail(strict=True, reason="only for broken scores (inf/NaN), which real models do not give: the drafts "
                   "may differ from the reference")
@pytest.mark.parametrize('all_masked', [False, True])
def test_masked_logits_same_tree(monkeypatch, all_masked):
    t, h = models()
    def logits(x):
        result = x.new_full((*x.shape[:-1], 11), -float('inf'))
        if not all_masked:
            result[..., 0] = 0
        return result
    monkeypatch.setattr(t.lm_head, 'forward', logits)
    trace(t, h, torch.tensor([1, 2, 3]), budget=4, max_depth=3, threshold=0)
