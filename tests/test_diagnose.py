import torch

from draft_head.diagnose import depth_counts, teacher_forced


def test_depth_counts():
    # step 1: 2 of 3 right; step 2: none right; step 3: only 1 draft was made and it was right
    assert depth_counts([2, 0, 1], [3, 3, 1], 3) == [(2, 3), (1, 1), (0, 1)]


def test_teacher_forced_compares_the_same_position():
    """A head that returns the true NEXT feature must score 100 %, any other shift must not."""
    H, V = 16, 16
    feats = torch.eye(H)[torch.randperm(H, generator=torch.Generator().manual_seed(0))]

    class Target:
        lm_head = staticmethod(lambda x: x)

        def model(self, input_ids):
            return type("O", (), {"last_hidden_state": feats[None, : input_ids.shape[1]]})

        def get_input_embeddings(self):
            return lambda ids: torch.zeros(len(ids), H)

    class Head(torch.nn.Module):
        def __init__(self, shift):
            super().__init__()
            self.p, self.shift = torch.nn.Parameter(torch.zeros(1)), shift

        def forward(self, f, e, pos):
            return feats[None, self.shift: self.shift + f.shape[1]], None

    ids = torch.arange(10)
    assert teacher_forced(Target(), Head(1), ids, 3) == (6, 6)
    assert teacher_forced(Target(), Head(0), ids, 3) == (0, 6)
