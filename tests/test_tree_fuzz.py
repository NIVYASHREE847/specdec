"""Claude's independent checks of Astra's Phase 5 tree decoder (CPU).

A partly trained head is used on purpose: it is often right, sometimes wrong, so long paths,
side branches and rejections all happen.
"""
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from draft_head.generate import generate_with_head  # noqa: E402
from draft_head.loss import head_loss  # noqa: E402
from draft_head.model import DraftHead, HeadConfig  # noqa: E402
from reference.specdec import generate_plain  # noqa: E402
from tests.test_specdec import VOCAB, tiny  # noqa: E402
from tree.build import select_children  # noqa: E402
from tree.generate import generate_with_tree  # noqa: E402

N_PROMPTS = 12


@pytest.fixture(scope="module")
def setup():
    target = tiny(0)
    with torch.no_grad():
        target.lm_head.weight *= 60  # random models are never confident; real LLMs often are
    torch.manual_seed(2)
    head = DraftHead(HeadConfig.from_target(target.config)).double()
    prompts = torch.randint(0, VOCAB, (N_PROMPTS, 6), generator=torch.Generator().manual_seed(5))
    want = [generate_plain(target, p, 24) for p in prompts]
    ids = torch.stack([torch.cat([p, w]) for p, w in zip(prompts, want)])[:8]  # 4 prompts stay unseen
    hidden = target.model(ids).last_hidden_state.detach()
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
    for _ in range(220):
        loss, _ = head_loss(head, target.lm_head, target.get_input_embeddings(), hidden, ids, torch.ones_like(ids).bool())
        opt.zero_grad(); loss.backward(); opt.step()
    return target, head.eval(), prompts, want


def test_random_settings_stay_identical(setup):
    target, head, prompts, want = setup
    rng = random.Random(0)
    longest = {True: 0, False: 0}  # longest accepted path, adaptive and fixed
    side_branch = rejected = False
    for case in range(200):
        i, n = rng.randrange(N_PROMPTS), rng.randrange(1, 25)
        eos = {int(want[i][rng.randrange(24)])} if rng.random() < 0.4 else set()
        adaptive = rng.random() < 0.6
        out, st = generate_with_tree(
            target, head, prompts[i], n, budget=rng.randrange(0, 25), adaptive=adaptive,
            widths=tuple(rng.randrange(1, 4) for _ in range(rng.randrange(1, 9))),
            threshold=rng.choice([0, 0.01, 0.05, 0.3, 1]), max_depth=rng.randrange(0, 9),
            depth_cap=rng.randrange(1, 9), eos_ids=eos)
        expect = want[i][:n].tolist()
        stop = next((j + 1 for j, t in enumerate(expect) if t in eos), n)
        assert out.tolist() == expect[:stop], f"case {case}"
        assert sum(st.produced) == len(out) - 1  # the first token comes from the prefill
        longest[adaptive] = max([longest[adaptive], *st.accepted])
        side_branch |= any(p and p[0] > 0 for p in st.paths)
        rejected |= any(a < d for a, d in zip(st.accepted, st.depths))
    assert min(longest.values()) >= 4 and side_branch and rejected  # the interesting cases really happened


def test_width_one_tree_equals_chain(setup):
    target, head, prompts, _ = setup
    for p in prompts[:4]:
        a, chain = generate_with_head(target, head, p, 24, k=4)
        b, tree = generate_with_tree(target, head, p, 24, budget=4, widths=(1, 1, 1, 1), max_depth=4)
        assert a.tolist() == b.tolist()
        assert chain.accepted == tree.accepted and chain.emitted == tree.produced


def test_wider_tree_never_needs_more_target_calls_overall(setup):
    target, head, prompts, _ = setup
    calls = {w: sum(generate_with_tree(target, head, p, 24, budget=64, widths=w, max_depth=3)[1].target_calls for p in prompts)
             for w in [(1, 1, 1), (4, 2, 2)]}
    assert calls[(4, 2, 2)] <= calls[(1, 1, 1)]


def test_ranking_is_not_done_in_half_precision():
    """FP16 logits are normal on T4, but the probabilities must be computed more precisely."""
    logits = torch.randn(1, 5000, generator=torch.Generator().manual_seed(0)).half()
    got = [n.log_prob for n in select_children(logits, [-1], [-1.2345], 1, 5, width=5)]
    want = (logits[0].double().log_softmax(-1) - 1.2345).topk(5).values.tolist()
    assert got == pytest.approx(want, abs=1e-4)


def test_adaptive_depth_varies_with_confidence(setup):
    """The novel part: one setting must produce both shallow and deep trees."""
    target, head, prompts, _ = setup
    depths = [d for p in prompts for d in generate_with_tree(
        target, head, p, 24, budget=16, adaptive=True, threshold=0.05, max_depth=8, depth_cap=8)[1].depths[:-2]]
    assert min(depths) <= 3 and max(depths) >= 6


class MarkovHead(torch.nn.Module):
    """Predicts the same distribution everywhere, so the best possible tree is known."""

    def __init__(self, probs):
        super().__init__()
        self.feature = torch.tensor(probs, dtype=torch.float64).log()

    def forward(self, feat, emb, pos, mask=None, past=None):
        x = feat[:, None]
        k = x if past is None else torch.cat([past[0], x], 2)
        return self.feature.expand_as(feat), (k, k)


@pytest.mark.parametrize("top", [0.3, 0.6, 0.9])
@pytest.mark.parametrize("budget", [4, 8, 16])
def test_adaptive_tree_spends_its_budget_on_the_likeliest_nodes(top, budget):
    """Expected accepted tokens = sum of path probabilities. The adaptive tree must reach the optimum."""
    import heapq
    import math

    from tree.build import build_tree

    V, depth = 8, 8
    probs = [top] + [(1 - top) / (V - 1)] * (V - 1)
    heap, best = [(-p, 1) for p in probs], []
    heapq.heapify(heap)
    while len(best) < budget:  # brute-force best-first search
        p, d = heapq.heappop(heap)
        best.append(-p)
        if d < depth:
            for q in probs:
                heapq.heappush(heap, (p * q, d + 1))
    lm = torch.nn.Linear(V, V, bias=False).double()
    lm.weight.data = torch.eye(V).double()
    head = MarkovHead(probs)
    nodes = build_tree(head, lm, torch.nn.Embedding(V, V).double(), head.feature[None, None], None, 0,
                       adaptive=True, threshold=0, budget=budget, max_depth=depth, depth_cap=budget)
    assert len(nodes) <= budget
    assert all(n.parent < i for i, n in enumerate(nodes))
    assert sum(math.exp(n.log_prob) for n in nodes) == pytest.approx(sum(best), rel=1e-9)
