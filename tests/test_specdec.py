"""Phase 3 tests on tiny random Qwen2 models (CPU, no downloads)."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from reference.specdec import (  # noqa: E402
    CachedModel, generate_plain, generate_speculative, verify_greedy, verify_sampling,
)

VOCAB = 50


def tiny(seed, vocab=VOCAB, layers=2):
    torch.manual_seed(seed)
    cfg = transformers.Qwen2Config(
        vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        bos_token_id=None, eos_token_id=None,
    )
    # float64 removes rounding differences between one-token and many-token passes
    return transformers.Qwen2ForCausalLM(cfg).double().eval()


def noisy_copy(model, scale):
    """A draft that agrees with the target often, but not always."""
    import copy

    d = copy.deepcopy(model)
    torch.manual_seed(123)
    with torch.no_grad():
        for p in d.parameters():
            p.add_(torch.randn_like(p) * p.std() * scale)
    return d


@pytest.fixture(scope="module")
def target():
    return tiny(0)


@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("draft_kind", ["same", "noisy", "unrelated"])
def test_greedy_output_is_identical(target, k, draft_kind):
    draft = {"same": lambda: target, "noisy": lambda: noisy_copy(target, 0.2), "unrelated": lambda: tiny(9)}[draft_kind]()
    for seed in range(3):
        ids = torch.randint(0, VOCAB, (7,), generator=torch.Generator().manual_seed(seed))
        want = generate_plain(target, ids, 40)
        got, stats = generate_speculative(target, draft, ids, 40, k=k)
        assert got.tolist() == want.tolist()
        assert sum(a + 1 for a in stats.accepted) == 40
    if draft_kind == "same":
        assert stats.acceptance_rate == 1.0
        assert stats.target_calls == -(-40 // (k + 1))


def test_noisy_draft_exercises_all_acceptance_paths(target):
    ids = torch.randint(0, VOCAB, (7,), generator=torch.Generator().manual_seed(3))
    got, stats = generate_speculative(target, noisy_copy(target, 0.2), ids, 40, k=4)
    assert {0, 4} < set(stats.accepted)  # full rejection, full acceptance and partial ones all ran
    assert got.tolist() == generate_plain(target, ids, 40).tolist()


def test_plain_matches_full_recompute(target):
    ids = torch.arange(5)
    seq = ids
    for _ in range(15):
        seq = torch.cat([seq, target(seq[None]).logits[0, -1].argmax()[None]])
    assert generate_plain(target, ids, 15).tolist() == seq[5:].tolist()


def test_rollback_restores_cache(target):
    seq = torch.arange(10)
    m = CachedModel(target)
    m.forward(seq, 1)
    m.rollback(6)
    other = torch.cat([seq[:6], torch.tensor([40, 41, 42])])
    torch.testing.assert_close(m.forward(other, 3), target(other[None]).logits[0, -3:])


def test_eos_stops_at_the_same_token(target):
    ids = torch.arange(7)
    eos = {generate_plain(target, ids, 30)[11].item()}
    want = generate_plain(target, ids, 30, eos_ids=eos)
    got, _ = generate_speculative(target, target, ids, 30, k=5, eos_ids=eos)
    assert got.tolist() == want.tolist() and got[-1].item() in eos


def test_verify_greedy():
    logits = torch.nn.functional.one_hot(torch.tensor([3, 4, 5, 6]), 8).float()
    assert verify_greedy(logits, torch.tensor([3, 4, 5])) == (3, 6)
    assert verify_greedy(logits, torch.tensor([3, 0, 5])) == (1, 4)
    assert verify_greedy(logits[:1], torch.tensor([], dtype=torch.long)) == (0, 3)


def test_sampling_follows_target_distribution():
    """First output token must follow p even though the draft samples from q."""
    p = torch.tensor([[0.5, 0.3, 0.15, 0.05], [0.25, 0.25, 0.25, 0.25]])
    q = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    g = torch.Generator().manual_seed(0)
    n = 20_000
    counts = torch.zeros(4)
    accepted = 0
    for d in torch.multinomial(q[0], n, replacement=True, generator=g):
        a, nxt = verify_sampling(p, q, d[None], g)
        counts[int(d) if a == 1 else nxt] += 1
        accepted += a
    assert (counts / n - p[0]).abs().max() < 0.015  # > 4 standard errors
    assert abs(accepted / n - torch.minimum(p[0], q[0]).sum().item()) < 0.015


def test_sampling_generation_runs(target):
    g = torch.Generator().manual_seed(0)
    out, _ = generate_speculative(target, noisy_copy(target, 0.2), torch.arange(7), 25, k=3, temperature=1.0, generator=g)
    assert len(out) == 25 and out.max() < VOCAB
