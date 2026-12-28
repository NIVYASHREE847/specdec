import pytest

torch = pytest.importorskip("torch")

from kernels.bench import make_inputs, torch_attention  # noqa: E402
from kernels.reference import tree_attention_ref  # noqa: E402


@pytest.mark.parametrize("batch,cache,tree", [(1, 128, 1), (2, 192, 7), (1, 512, 16)])
def test_torch_route_matches_reference(batch, cache, tree):
    q, mask, inputs, mb = make_inputs(batch, cache, tree, "cpu", torch.float32)
    for k, v, quant in inputs.values():
        torch.testing.assert_close(torch_attention(q, k, v, mask, quant), tree_attention_ref(q, k, v, mask, quant),
                                   atol=1e-4, rtol=1e-4)
    assert inputs["fp16"][0].shape[2] == inputs["int4"][0].shape[2] + inputs["int4"][2].length == cache + tree


def test_tree_mask_holds_exactly_the_ancestors():
    mask = make_inputs(1, 128, 7, "cpu")[1]
    assert mask[6].nonzero().flatten().tolist() == [0, 2, 6]
    assert mask[3].nonzero().flatten().tolist() == [0, 1, 3]


def test_cache_size_is_counted_from_real_tensors():
    k, v, _ = make_inputs(1, 8192, 16, "cpu")[2]["fp16"]
    mb = make_inputs(1, 8192, 16, "cpu")[3]
    assert mb["fp16"] == pytest.approx((k[:, :, :8192].numel() + v[:, :, :8192].numel()) * 2 / 2**20)
    assert 0.25 < mb["int4"] / mb["fp16"] < 0.3


@pytest.mark.parametrize("cache", [64, 100])
def test_bad_cache_length_is_rejected(cache):
    with pytest.raises(ValueError, match="multiple"):
        make_inputs(1, cache, 4, "cpu")
