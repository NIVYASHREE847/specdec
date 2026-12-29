"""Shrink a training checkpoint for sharing: FP16 weights only, no optimizer state.

    python -m draft_head.slim checkpoints/head/last.pt head_1.5b.pt
"""
import sys

import torch


def slim(ck: dict) -> dict:
    return {"config": ck["config"], "target": ck["target"], "step": ck["step"],
            "state_dict": {k: v.half() for k, v in ck["state_dict"].items()}}


if __name__ == "__main__":
    torch.save(slim(torch.load(sys.argv[1], map_location="cpu", weights_only=True)), sys.argv[2])
