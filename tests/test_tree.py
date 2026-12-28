"""CPU float64 checks of tree visibility, drafting, verification and rollback."""
import pytest
import torch
from transformers import DynamicCache

from draft_head.model import DraftHead, HeadConfig
from reference.specdec import generate_plain
from tests.test_specdec import tiny
from tree.build import Node, build_tree, select_children
from tree.generate import gather_path, generate_with_tree, walk_tree
from tree.masks import ancestor_matrix, attention_mask, position_ids


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def pair(seed=0):
    target = tiny(seed, vocab=11)
    torch.manual_seed(seed + 100)
    head = DraftHead(HeadConfig.from_target(target.config)).double().eval()
    return target, head


def test_masks():
    parents = [-1, -1, 0, 1, 2]
    expected = torch.tensor([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 0, 1, 0, 0],
                             [0, 1, 0, 1, 0], [1, 0, 1, 0, 1]], dtype=torch.bool)
    assert torch.equal(ancestor_matrix(parents), expected)
    mask = attention_mask(parents, 3, torch.float64)
    assert mask.shape == (1, 1, 5, 8) and mask.dtype == torch.float64
    assert (mask[..., :3] == 0).all()
    assert torch.equal(mask[0, 0, :, 3:] == 0, expected)
    assert position_ids([1, 1, 2, 2, 3], 7).tolist() == [[8, 8, 9, 9, 10]]
    with pytest.raises(ValueError):
        ancestor_matrix([-1, 1])


@torch.inference_mode()
def test_tree_logits_and_noncontiguous_cache():
    target, _ = pair()
    prefix, tokens = torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6, 7, 8])
    parents, depths = [-1, -1, 0, 1, 3], [1, 1, 2, 2, 3]
    cache = DynamicCache()
    target(prefix[None], past_key_values=cache, use_cache=True)
    out = target(tokens[None], past_key_values=cache, use_cache=True,
                 attention_mask=attention_mask(parents, len(prefix), torch.float64),
                 position_ids=position_ids(depths, len(prefix) - 1),
                 cache_position=torch.arange(3, 8))
    for i in range(len(tokens)):
        path, p = [], i
        while p != -1:
            path.insert(0, p)
            p = parents[p]
        seq = torch.cat([prefix, tokens[path]])
        torch.testing.assert_close(out.logits[:, i], target(seq[None]).logits[:, -1], rtol=1e-10, atol=1e-10)
    pointers = [t.data_ptr() for t in cache.key_cache]
    gather_path(cache, len(prefix), [1, 3, 4])
    assert pointers == [t.data_ptr() for t in cache.key_cache]
    fresh = target(torch.cat([prefix, tokens[[1, 3, 4]]])[None], use_cache=True).past_key_values
    for actual, want in zip(cache.key_cache + cache.value_cache, fresh.key_cache + fresh.value_cache):
        torch.testing.assert_close(actual, want, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(target(torch.tensor([[9]]), past_key_values=cache).logits,
                               target(torch.tensor([[9]]), past_key_values=fresh).logits)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("adaptive,threshold,widths", [(False, 0.05, (1, 1, 1)),
                          (False, 0.05, (4, 2, 2, 1)), (True, 0, ()),
                          (True, 0.08, ()), (True, 1, ())])
def test_identity(seed, adaptive, threshold, widths):
    target, head = pair(seed)
    prompt = torch.tensor([1, 2, 3, 4])
    want = generate_plain(target, prompt, 15)
    for count in (0, 1, 2, 3, 15):
        for eos in ((), {int(want[0])}, {int(want[1])}, {int(want[6])}):
            out, st = generate_with_tree(target, head, prompt, count, adaptive=adaptive,
                                          threshold=threshold, widths=widths, budget=9,
                                          max_depth=5, depth_cap=4, eos_ids=eos)
            assert torch.equal(out, generate_plain(target, prompt, count, eos_ids=eos))
            assert all(n <= 9 for n in st.drafted)
            assert all(sum(w) == n for w, n in zip(st.widths, st.drafted))
            left = count - 1
            for depth, produced in zip(st.depths, st.produced):
                assert depth <= left - 1
                assert produced <= left
                left -= produced


def test_nonfirst_branch_and_eos_walk():
    target, head = pair()
    prompt = torch.tensor([1, 2, 3])
    out, st = generate_with_tree(target, head, prompt, 18, widths=(11, 2), budget=22)
    assert torch.equal(out, generate_plain(target, prompt, 18))
    assert any(path and path[0] > 0 for path in st.paths), "must accept a non-first root child"
    nodes = [Node(2, -1, 1, -1), Node(3, -1, 1, -2), Node(4, 1, 2, -3)]
    logits = torch.nn.functional.one_hot(torch.tensor([3, 0, 4, 5]), 6).double()
    assert walk_tree(nodes, logits) == ([1, 2], [3, 4, 5])
    assert walk_tree(nodes, logits, {3}) == ([1], [3])
    assert walk_tree(nodes, logits, {4}) == ([1, 2], [3, 4])
    assert walk_tree(nodes, logits, {5}) == ([1, 2], [3, 4, 5])


class ConstantHead(torch.nn.Module):
    """A controlled distribution with a real head-compatible cache and call log."""
    def __init__(self, probabilities):
        super().__init__()
        self.register_buffer("feature", torch.tensor(probabilities, dtype=torch.float64).log())
        self.calls = []

    def forward(self, feat, emb, pos, mask=None, past=None):
        self.calls.append((pos.clone(), mask.clone()))
        x = feat[:, None]
        k = x if past is None else torch.cat([past[0], x], 2)
        return self.feature.expand_as(feat), (k, k)


def test_adaptive_shape_and_level_batching():
    lm = torch.nn.Linear(4, 4, bias=False).double()
    with torch.no_grad():
        lm.weight.copy_(torch.eye(4))
    embed = torch.nn.Embedding(4, 4).double()
    results = []
    for probs in ([0.97, 0.01, 0.01, 0.01], [0.25] * 4):
        head = ConstantHead(probs)
        root = head.feature[None, None]
        nodes = build_tree(head, lm, embed, root, None, 3, adaptive=True,
                           threshold=0.2, budget=8, depth_cap=4, max_depth=6)
        results.append(nodes)
        assert len(nodes) <= 8
        assert len(head.calls) <= max(n.depth for n in nodes)
        for pos, mask in head.calls:
            assert (pos == pos[0, 0]).all()
            assert mask.dtype == torch.bool
            # Same-depth siblings never see one another.
            n = pos.shape[1]
            assert torch.equal(mask[0, 0, :, -n:], torch.eye(n, dtype=torch.bool))
    assert [n.depth for n in results[0]] == [1, 2, 3, 4, 5, 6]
    assert [n.depth for n in results[1]] == [1, 1, 1, 1]
    fallback = select_children(torch.zeros(1, 4), [-1], [0], 1, 2, threshold=1)
    assert len(fallback) == 1


@torch.inference_mode()
def test_batched_head_matches_separate_paths():
    target, head = pair()
    feat = torch.randn(1, 3, 32, dtype=torch.float64)
    emb = target.get_input_embeddings()(torch.tensor([[1, 2, 3]]))
    predicted, past = head(feat, emb, torch.arange(3)[None])
    root = predicted[:, -1:]
    calls = []
    hook = head.register_forward_pre_hook(lambda module, args, kwargs: calls.append(
        (args[0].shape[1], kwargs["mask"].clone(), kwargs["past"][0].shape[2])), with_kwargs=True)
    nodes = build_tree(head, target.lm_head, target.get_input_embeddings(), root, past, 3,
                       widths=(3, 2, 2), budget=30, max_depth=3)
    hook.remove()
    assert [c[0] for c in calls] == [3, 6]  # exactly one call per expanded level
    ancestors = ancestor_matrix([n.parent for n in nodes])
    start = 0
    for width, mask, cached in calls:
        assert cached == 1 + 3 + start  # blank slot + verified positions + tree
        assert mask[..., :4].all()
        assert torch.equal(mask[0, 0, :, 4:], ancestors[start:start + width, :start + width])
        start += width
    for node in nodes:
        path, p = [], node.parent
        while p != -1:
            path.insert(0, p)
            p = nodes[p].parent
        feature, branch = root, past
        score = 0.0
        for i in path:
            ancestor = nodes[i]
            score += target.lm_head(feature)[0, 0].log_softmax(-1)[ancestor.token].item()
            feature, branch = head(feature, target.get_input_embeddings()(
                torch.tensor([[ancestor.token]])), torch.tensor([[3 + ancestor.depth - 1]]), past=branch)
        score += target.lm_head(feature)[0, 0].log_softmax(-1)[node.token].item()
        assert node.log_prob == pytest.approx(score, abs=1e-10)


def test_eos_leaf_and_truncated_fixed_level():
    lm = torch.nn.Linear(4, 4, bias=False).double()
    with torch.no_grad():
        lm.weight.copy_(torch.eye(4))
    embed = torch.nn.Embedding(4, 4).double()
    head = ConstantHead([0.7, 0.2, 0.08, 0.02])
    nodes = build_tree(head, lm, embed, head.feature[None, None], None, 0,
                       widths=(2, 3, 3), max_depth=3, budget=4, eos_ids={0})
    assert len(nodes) == 4
    assert [n.depth for n in nodes] == [1, 1, 2, 2]
    assert all(n.parent == 1 for n in nodes[2:])
    assert nodes[2].log_prob >= nodes[3].log_prob
    head.calls.clear()
    nodes = build_tree(head, lm, embed, head.feature[None, None], None, 0,
                       widths=(1, 1), max_depth=2, budget=4, eos_ids={0})
    assert len(nodes) == 1 and not head.calls


@pytest.mark.parametrize("budget", [0, 1, 2, 8])
def test_budget_and_zero_work(budget):
    target, head = pair()
    calls = []
    hook = target.model.register_forward_hook(lambda *args: calls.append(1))
    out, st = generate_with_tree(target, head, torch.tensor([1]), 0, budget=budget)
    assert not calls and len(out) == 0
    out, st = generate_with_tree(target, head, torch.tensor([1]), 10, budget=budget)
    hook.remove()
    assert all(n <= budget for n in st.drafted)
    assert len(calls) == st.target_calls + 1
    assert torch.equal(out, generate_plain(target, torch.tensor([1]), 10))
