import pytest

torch = pytest.importorskip("torch")

from kernels.quant import GROUP, dequantize_kv, pack, quantize_kv, unpack  # noqa: E402
from kernels.reference import tree_attention_ref  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def make(B=1, HQ=12, HKV=2, M=8, S=100, D=128, SQ=0, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    parent = [-1] + [int(torch.randint(-1, i, (1,), generator=g)) for i in range(1, M)]
    anc = torch.eye(M, dtype=torch.bool)
    for i, p in enumerate(parent):
        if p >= 0:
            anc[i] |= anc[p]
    q, k, v = r(B, HQ, M, D), r(B, HKV, S, D), r(B, HKV, S, D)
    quant = quantize_kv(r(B, HKV, SQ, D).to(device), r(B, HKV, SQ, D).to(device)) if SQ else None
    return q.to(device).half(), k.to(device).half(), v.to(device).half(), anc.to(device), quant


def test_pack_roundtrip():
    c = torch.randint(0, 16, (2, 3, 8))
    assert torch.equal(unpack(pack(c)), c.to(torch.uint8))


def test_quantization_error_is_at_most_half_a_step():
    k, v = torch.randn(1, 2, 2 * GROUP, 16), torch.randn(1, 2, 2 * GROUP, 16)
    k[..., 3] *= 50  # an outlier channel must not damage the others
    z = quantize_kv(k, v)
    k2, v2 = dequantize_kv(z)
    ks = z.k_scale.float().repeat_interleave(GROUP, 2)
    assert ((k - k2).abs() <= 0.52 * ks + 2e-3 * k.abs()).all()
    assert ((v - v2).abs() <= 0.52 * z.v_scale.float()[..., None] + 2e-3 * v.abs()).all()
    assert (k - k2)[..., :3].abs().max() < 0.25


def test_constant_input_does_not_divide_by_zero():
    x = torch.full((1, 1, GROUP, 4), 0.5)
    k, v = dequantize_kv(quantize_kv(x, x))
    torch.testing.assert_close(k, x)
    torch.testing.assert_close(v, x)


def test_memory_is_close_to_a_quarter_of_fp16():
    x = torch.randn(1, 2, 1024, 128)
    assert quantize_kv(x, x).nbytes() / (2 * x.numel() * 2) < 0.29


def test_reference_matches_pytorch_sdpa():
    q, k, v, anc, _ = make(HQ=4, HKV=2, D=16)
    M = anc.shape[0]
    full = torch.cat([anc.new_ones(M, k.shape[2] - M), anc], 1)
    want = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float().repeat_interleave(2, 1), v.float().repeat_interleave(2, 1), attn_mask=full)
    torch.testing.assert_close(tree_attention_ref(q.float(), k, v, anc), want)


@gpu
@pytest.mark.parametrize("B,M,S,SQ,HKV", [
    (1, 1, 1, 0, 2), (1, 8, 8, 0, 2), (1, 8, 100, 0, 2), (2, 33, 200, 0, 12), (1, 70, 70, 0, 2),
    (1, 8, 72, 64, 2), (2, 33, 130, 512, 2), (1, 64, 64, 2048, 4), (4, 16, 80, 1024, 2),
])
def test_triton_matches_reference(B, M, S, SQ, HKV):
    from kernels.tree_attention import tree_attention

    q, k, v, anc, quant = make(B=B, M=M, S=S, SQ=SQ, HKV=HKV, device="cuda", seed=M + S)
    torch.testing.assert_close(tree_attention(q, k, v, anc, quant), tree_attention_ref(q, k, v, anc, quant),
                               atol=5e-3, rtol=5e-3)
