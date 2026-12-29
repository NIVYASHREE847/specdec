"""The fast engine must give the same tokens AND the same trees as the readable reference (CPU)."""
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from tests.test_tree_fuzz import N_PROMPTS, setup  # noqa: E402, F401
from tree.fast import FastTree  # noqa: E402
from tree.generate import generate_with_tree  # noqa: E402


def log(calls):
    return lambda new, accepted, rejected: calls.append((list(new), accepted, sorted(rejected)))


@pytest.mark.parametrize("budget", [0, 16, 32])
def test_triton_cpu_matches_torch(setup, budget):
    target, head, prompts, _ = setup
    engines = [FastTree(target, head, budget=budget, max_depth=3, max_len=96,
                        buckets=(48, 64), attention=a) for a in ("torch", "triton")]
    for prompt in prompts[:3]:
        logs = [[], []]
        results = [e.generate(prompt, 24, on_step=log(l)) for e, l in zip(engines, logs)]
        assert results[0][0].tolist() == results[1][0].tolist()
        assert results[0][1] == results[1][1]
        assert logs[0] == logs[1]


def test_same_tokens_and_same_trees_as_the_reference(setup):
    target, head, prompts, want = setup
    rng, deep = random.Random(1), 0
    for case in range(40):
        B, D, thr = rng.randrange(1, 13), rng.randrange(1, 6), rng.choice([0, 0.02, 0.1, 0.4, 1])
        fast = FastTree(target, head, budget=B, max_depth=D, threshold=thr, max_len=96, buckets=(24, 40))
        for i in rng.sample(range(N_PROMPTS), 3):  # one engine, several texts: old state must not leak
            eos = {int(want[i][rng.randrange(24)])} if rng.random() < 0.4 else set()
            a, b = [], []
            ref, rs = generate_with_tree(target, head, prompts[i], 24, budget=B, adaptive=True, threshold=thr,
                                         max_depth=D, depth_cap=B, eos_ids=eos, on_step=log(a))
            out, st = fast.generate(prompts[i], 24, eos_ids=eos, on_step=log(b))
            assert out.tolist() == ref.tolist(), (case, i)
            # near the token limit the reference drafts shorter trees, so compare the steps before it
            full = [k for k in range(len(a)) if sum(len(x[0]) for x in a[:k]) + D + 1 <= 24]
            assert [a[k] for k in full] == [b[k] for k in full], (case, i)
            deep = max([deep, *st.accepted])
    assert deep >= 4


def test_no_drafts_is_plain_greedy(setup):
    target, _, prompts, want = setup
    fast = FastTree(target, None, budget=0, max_len=64, buckets=())
    for p, w in zip(prompts, want):
        out, st = fast.generate(p, 24)
        assert out.tolist() == w.tolist()
        assert st.tau == 1 and st.target_calls == 23


def test_small_frontier_is_still_exact(setup):
    target, head, prompts, want = setup
    fast = FastTree(target, head, budget=12, max_depth=4, threshold=0, frontier=2, max_len=64)
    for p, w in zip(prompts, want):
        assert fast.generate(p, 24)[0].tolist() == w.tolist()


def test_limits_and_early_stop(setup):
    target, head, prompts, want = setup
    fast = FastTree(target, head, budget=4, max_depth=3, max_len=40)
    for n in range(0, 8):
        assert fast.generate(prompts[0], n)[0].tolist() == want[0][:n].tolist()
    assert len(fast.generate(prompts[0], 24, on_step=lambda *a: False)[0]) == 1
    with pytest.raises(ValueError):
        fast.generate(prompts[0], 40)


def test_server_streams_the_same_answer_with_the_fast_engine(setup):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from integration import server
    from tests.test_server import ByteTok

    target, head, _, _ = setup
    fast = FastTree(target, head, budget=4, max_depth=3, threshold=0.02, max_len=200)
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "stream": True}

    def lines(app):  # ids and times differ between requests
        text = TestClient(app).post("/v1/chat/completions", json=body).text
        import json
        return [json.loads(x[6:]).get("choices") for x in text.splitlines() if x.startswith("data: {")]

    a = lines(server.create_app(target, head, ByteTok(), "m", adaptive=True, budget=4, max_depth=3, threshold=0.02))
    b = lines(server.create_app(target, head, ByteTok(), "m", generate=fast.generate))
    content = [["".join(c["delta"].get("content", "") for x in y for c in x)] for y in (a, b)]
    assert content[0] == content[1] and len(a) > 3


@pytest.mark.parametrize("V,k", [(151, 5), (4000, 8), (4001, 8), (9999, 16)])
def test_top_scores_equals_log_softmax_topk(V, k):
    from tree.fast import top_scores

    x = torch.randn(6, V, generator=torch.Generator().manual_seed(V)) * 5
    x[0, 100:100 + k] = torch.arange(k) + 50.0  # all winners in one chunk
    values, ids = top_scores(x, k)
    want = x.log_softmax(-1).topk(k, -1)
    torch.testing.assert_close(values, want.values)
    assert ids.tolist() == want.indices.tolist()


def test_small_draft_vocabulary_is_still_exact(setup):
    target, head, prompts, want = setup
    common = torch.stack(want).flatten().bincount().argsort(descending=True)[:20]
    fast = FastTree(target, head, budget=6, max_depth=3, max_len=64, draft_vocab=common)
    drafted = set()
    for p, w in zip(prompts, want):
        out, _ = fast.generate(p, 24, on_step=lambda new, n, rejected: drafted.update(rejected + new[:n]))
        assert out.tolist() == w.tolist()
    assert drafted and drafted <= set(common.tolist())  # and it really limits the drafts


def test_vocabulary_is_sorted_by_frequency():
    from draft_head.vocab import by_frequency

    ids, counts = by_frequency([[3, 3, 1], [3, 5, 5]], 8)
    assert ids.tolist() == [3, 5, 1] and counts.tolist() == [3, 2, 1]
