import pytest

torch = pytest.importorskip("torch")
from kernels.reference import static_tree_attention_ref

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def inputs(HQ, HKV, M, D, n, device, dtype, sliced=False):
    torch.manual_seed(13 + M + n)
    q = torch.randn(HQ, M, D, device=device, dtype=dtype)
    k = torch.randn(HKV, 512, D, device=device, dtype=dtype)
    v = torch.randn_like(k)
    if sliced:
        k, v = k[:, :384], v[:, :384]
    mask = torch.rand(M, M, device=device) > 0.6
    mask[0] = False  # n=0: fully masked row, including whole initial tiles
    return q, k, v, torch.tensor(n, device=device, dtype=torch.int64), mask


@pytest.mark.parametrize("HQ,HKV,M,D,n", [(1, 1, 1, 8, 0), (6, 2, 17, 24, 1), (4, 4, 33, 64, 65), (4, 1, 7, 16, 0)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_static_reference_sdpa(HQ, HKV, M, D, n, dtype):
    q, k, v, nt, mask = inputs(HQ, HKV, M, D, n, "cpu", dtype, True)
    calc = torch.float64 if dtype == torch.float64 else torch.float32
    full = torch.cat([mask.new_ones(M, n), mask], -1)
    want = torch.nn.functional.scaled_dot_product_attention(
        q.to(calc), k[:, :n + M].to(calc).repeat_interleave(HQ // HKV, 0),
        v[:, :n + M].to(calc).repeat_interleave(HQ // HKV, 0), attn_mask=full).to(dtype)
    k[:, n + M:] = float('nan')
    v[:, n + M:] = float('nan')
    torch.testing.assert_close(static_tree_attention_ref(q, k, v, nt, mask), want)


@gpu
@pytest.mark.parametrize("n", [0, 1, 63, 64, 65, 257])
@pytest.mark.parametrize("M,D,HKV,sliced", [(1, 32, 1, False), (17, 64, 2, True), (33, 128, 4, True)])
@pytest.mark.parametrize("tail", [1000., float('nan')])
def test_static_kernel(n, M, D, HKV, sliced, tail):
    from kernels.static_tree_attention import static_tree_attention
    q, k, v, nt, mask = inputs(4, HKV, M, D, n, "cuda", torch.float16, sliced)
    k[:, n + M:] = tail
    v[:, n + M:] = tail
    torch.testing.assert_close(static_tree_attention(q, k, v, nt, mask),
                               static_tree_attention_ref(q, k, v, nt, mask), atol=5e-3, rtol=5e-3)


@gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_static_initial_masked_block(dtype):
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("BF16 requires Ampere or newer")
    from kernels.static_tree_attention import static_tree_attention
    q, k, v, n, mask = inputs(4, 2, 70, 24, 0, "cuda", dtype, True)
    mask.zero_()
    mask[1:, 69] = True
    k[:, 70:] = float('nan')
    v[:, 70:] = float('nan')
    torch.testing.assert_close(static_tree_attention(q, k, v, n, mask),
                               static_tree_attention_ref(q, k, v, n, mask), atol=1e-2, rtol=1e-2)


@gpu
def test_static_graph_reads_changed_length():
    from kernels.static_tree_attention import static_tree_attention
    q, k, v, n, mask = inputs(4, 2, 33, 64, 0, "cuda", torch.float16, True)
    original_k, original_v = k.clone(), v.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        static_tree_attention(q, k, v, n, mask)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = static_tree_attention(q, k, v, n, mask)
    for length in (0, 1, 63, 64, 65, 257, 0):
        n.fill_(length)
        k.copy_(original_k); v.copy_(original_v)
        k[:, length + 33:] = float('nan')
        v[:, length + 33:] = float('nan')
        graph.replay()
        torch.testing.assert_close(out, static_tree_attention_ref(q, k, v, n, mask), atol=5e-3, rtol=5e-3)
