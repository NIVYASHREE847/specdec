"""Tree visibility and shared sibling positions (batch size one)."""
import torch


def ancestor_matrix(parents, device=None):
    """Return bool [N,N]: ancestors and self are visible; parents precede children."""
    parents = list(parents)
    mask = torch.eye(len(parents), dtype=torch.bool, device=device)
    for i, p in enumerate(parents):
        if p < -1 or p >= i:
            raise ValueError("parents must be -1 or an earlier node")
        if p >= 0:
            mask[i] |= mask[p]
    return mask


def attention_mask(parents, prefix_length, dtype, device=None):
    """Additive [1,1,N,prefix+N] mask in the target's floating dtype."""
    if prefix_length < 0:
        raise ValueError("negative prefix length")
    ancestors = ancestor_matrix(parents).to(device)  # built on the CPU: one transfer, not one GPU call per node
    visible = torch.cat([torch.ones(len(parents), prefix_length, dtype=torch.bool,
                                    device=device), ancestors], -1)
    return torch.zeros(visible.shape, dtype=dtype, device=device).masked_fill(
        ~visible, torch.finfo(dtype).min)[None, None]


def position_ids(depths, base_position, device=None):
    """Depth one follows the last verified token at base_position."""
    return (torch.as_tensor(depths, dtype=torch.long, device=device) + base_position)[None]
