import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from draft_head.generate import generate_with_head  # noqa: E402
from draft_head.loss import head_loss  # noqa: E402
from draft_head.model import DraftHead, HeadConfig, load_head, save_head  # noqa: E402
from reference.specdec import generate_plain  # noqa: E402
from tests.test_specdec import VOCAB, tiny  # noqa: E402


@pytest.fixture(scope="module")
def pair():
    target = tiny(0)
    torch.manual_seed(1)
    return target, DraftHead(HeadConfig.from_target(target.config)).double()


def test_cached_head_equals_full_pass(pair):
    _, head = pair
    f, e = torch.randn(1, 9, 32).double(), torch.randn(1, 9, 32).double()
    pos = torch.arange(9)[None]
    full, _ = head(f, e, pos)
    a, past = head(f[:, :5], e[:, :5], pos[:, :5])
    b, past = head(f[:, 5:8], e[:, 5:8], pos[:, 5:8], past=past)
    c, _ = head(f[:, 8:], e[:, 8:], pos[:, 8:], past=past)
    torch.testing.assert_close(torch.cat([a, b, c], 1), full)


@pytest.mark.parametrize("k", [1, 3, 5])
def test_head_generation_is_identical_to_greedy(pair, k):
    target, head = pair
    for s in range(3):
        ids = torch.randint(0, VOCAB, (6,), generator=torch.Generator().manual_seed(s))
        got, st = generate_with_head(target, head, ids, 30, k=k)
        assert got.tolist() == generate_plain(target, ids, 30).tolist()


def test_training_overfits_and_raises_acceptance(pair):
    """End-to-end check of alignment: after training on greedy text, drafts must be accepted."""
    target, _ = pair
    torch.manual_seed(2)
    head = DraftHead(HeadConfig.from_target(target.config)).double()
    prompts = torch.randint(0, VOCAB, (8, 6), generator=torch.Generator().manual_seed(5))
    ids = torch.stack([torch.cat([p, generate_plain(target, p, 24)]) for p in prompts])
    hidden = target.model(ids).last_hidden_state.detach()
    mask = torch.ones_like(ids, dtype=torch.bool)
    before = sum(generate_with_head(target, head, p, 24, k=4)[1].tau for p in prompts) / 8
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
    for _ in range(250):
        loss, info = head_loss(head, target.lm_head, target.get_input_embeddings(), hidden, ids, mask)
        opt.zero_grad(); loss.backward(); opt.step()
    outs = [generate_with_head(target, head, p, 24, k=4) for p in prompts]
    after = sum(st.tau for _, st in outs) / 8
    assert info["top1"] > 0.9
    assert after > before + 1
    assert all(o.tolist() == ids[i, 6:].tolist() for i, (o, _) in enumerate(outs))


def test_loss_ignores_padding(pair):
    target, head = pair
    ids = torch.randint(0, VOCAB, (1, 12))
    hidden = target.model(ids).last_hidden_state.detach()
    mask = torch.arange(12)[None] < 8
    args = (head, target.lm_head, target.get_input_embeddings())
    a, _ = head_loss(*args, hidden, ids, mask)
    ids2, hidden2 = ids.clone(), hidden.clone()
    ids2[:, 8:] = 0
    hidden2[:, 8:] = 7.0
    b, _ = head_loss(*args, hidden2, ids2, mask)
    # position 7's target feature is unaffected; its input uses x_7, still real
    torch.testing.assert_close(a, b)


def test_save_and_load(pair, tmp_path):
    _, head = pair
    save_head(head, tmp_path / "h.pt", step=3)
    again = load_head(tmp_path / "h.pt", dtype=torch.float64)
    for a, b in zip(head.parameters(), again.parameters()):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
