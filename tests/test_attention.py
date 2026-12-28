"""The kernel route inside a real (tiny) model. On a CPU the PyTorch reference stands in for Triton."""
from dataclasses import dataclass

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from draft_head.model import DraftHead, HeadConfig  # noqa: E402
from integration import attention  # noqa: E402
from kernels.quant import GROUP, dequantize_kv, quantize_kv  # noqa: E402
from kernels.reference import tree_attention_ref  # noqa: E402
from reference.specdec import generate_plain  # noqa: E402
from tests.test_specdec import VOCAB, tiny  # noqa: E402
from tree.generate import generate_with_tree  # noqa: E402


@pytest.fixture(scope="module")
def parts():
    target = tiny(0)
    torch.manual_seed(1)
    return target, DraftHead(HeadConfig.from_target(target.config)).double().eval()


def prompt(n, seed=0):
    return torch.randint(0, VOCAB, (n,), generator=torch.Generator().manual_seed(seed))


@dataclass
class Lossless:
    """Same interface as QuantKV, but keeps the numbers: any error left is a bookkeeping error."""
    k: torch.Tensor
    v: torch.Tensor


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def ref(q, k, v, mask, quant=None):
        seen.append((k.shape[2], 0 if quant is None else quant.k.shape[2]))
        if isinstance(quant, Lossless):
            k, v, quant = torch.cat([quant.k, k], 2), torch.cat([quant.v, v], 2), None
        return tree_attention_ref(q, k, v, mask, quant)

    monkeypatch.setattr(attention, "tree_attention_ref", ref)
    return seen


@pytest.mark.parametrize("n,budget,adaptive", [(1, 0, True), (5, 6, True), (90, 12, True), (70, 9, False)])
def test_kernel_route_gives_greedy_output(parts, calls, n, budget, adaptive):
    target, head = parts
    before = target.config._attn_implementation
    want = generate_plain(target, prompt(n), 40)
    got, _ = generate_with_tree(target, head, prompt(n), 40, budget=budget, adaptive=adaptive, threshold=0, attention="kernel")
    assert torch.equal(got, want) and calls  # the kernel route really ran
    assert target.config._attn_implementation == before


@pytest.mark.parametrize("n,new", [(3, 200), (127, 80), (128, 80), (129, 80), (300, 90)])
def test_moving_tokens_to_the_old_cache_loses_nothing(parts, calls, monkeypatch, n, new):
    monkeypatch.setattr(attention, "quantize_kv", lambda k, v: Lossless(k.clone(), v.clone()))
    target, head = parts
    want = generate_plain(target, prompt(n), new)
    got, _ = generate_with_tree(target, head, prompt(n), new, budget=10, adaptive=True, threshold=0, attention="kernel", kv="int4")
    assert torch.equal(got, want)
    assert max(old for _, old in calls) >= (n + new - 2 * GROUP) // GROUP * GROUP > 0
    assert all(old % GROUP == 0 and recent >= min(GROUP, n) for recent, old in calls)


def test_real_int4_runs_and_cache_holds_the_right_tokens(parts):
    target, head = parts
    out, _ = generate_with_tree(target, head, prompt(200), 60, budget=8, adaptive=True, attention="kernel", kv="int4")
    assert len(out) == 60
    cache = attention.QuantCache()
    k, v = torch.randn(1, 2, 300, 16), torch.randn(1, 2, 300, 16)
    for a, b in ((0, 150), (150, 300)):
        cache.update(k[:, :, a:b], v[:, :, a:b], 0)
        cache.compress()
    assert cache.offset == 192 and cache.key_cache[0].shape[2] == 108
    want = dequantize_kv(quantize_kv(k[:, :, :192], v[:, :, :192]))
    for got, w in zip(dequantize_kv(cache.quant[0]), want):
        torch.testing.assert_close(got, w)


def test_model_is_restored_after_an_error(parts):
    target, _ = parts
    before = target.config._attn_implementation
    with pytest.raises(RuntimeError), attention.kernel_attention(target):
        raise RuntimeError
    assert target.config._attn_implementation == before


def test_int4_without_kernel_is_rejected(parts):
    with pytest.raises(ValueError, match="int4 needs"):
        generate_with_tree(*parts, prompt(3), 5, kv="int4")
