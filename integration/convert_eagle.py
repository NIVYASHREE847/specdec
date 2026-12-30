"""Convert a public EAGLE-1 head (github.com/SafeAILab/EAGLE) to the format vLLM 0.8.5 can load.

    python -m integration.convert_eagle --target unsloth/Meta-Llama-3.1-8B-Instruct \\
        --eagle yuhuili/EAGLE-LLaMA3.1-Instruct-8B --out /tmp/eagle8b

The public file has no output layer because EAGLE reuses the target's. vLLM needs it inside the
checkpoint (see load_weights in vllm/model_executor/models/eagle.py), so it is copied from the
target. The input order [embedding, hidden] is already the one vLLM uses. This head was trained
by the EAGLE authors, not by this project.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def convert(state: dict, lm_head: torch.Tensor, config: dict) -> tuple[dict, dict]:
    """Return (tensors, config) in vLLM's EAGLE layout."""
    out = {k if k.startswith("fc.") else f"model.{k}": v for k, v in state.items()}
    if out["model.embed_tokens.weight"].shape != lm_head.shape:
        raise ValueError(f"head and target differ: {tuple(out['model.embed_tokens.weight'].shape)} and {tuple(lm_head.shape)}")
    out["lm_head.weight"] = lm_head
    inner = {k: v for k, v in config.items() if k not in ("_name_or_path", "transformers_version", "bias")}
    inner.update(num_hidden_layers=1, skip_prenorm=True, skip_output_norm=True)
    cfg = {"model_type": "eagle", "architectures": ["EAGLEModel"], "eagle_fc_bias": "fc.bias" in state,
           "model": inner, "torch_dtype": "float16"}
    return {k: v.detach().clone().contiguous() for k, v in out.items()}, cfg


def read_tensor(repo: str, name: str) -> torch.Tensor:
    """Read one tensor of a sharded safetensors model, without loading the rest."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    index = json.loads(Path(hf_hub_download(repo, "model.safetensors.index.json")).read_text())
    with safe_open(hf_hub_download(repo, index["weight_map"][name]), framework="pt") as f:
        return f.get_tensor(name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--eagle", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    from safetensors.torch import save_file

    from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

    from common.fetch import fetch_in_parts

    info = HfApi().get_paths_info(args.eagle, "pytorch_model.bin")[0]
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / "download.tmp"
    fetch_in_parts(hf_hub_url(args.eagle, "pytorch_model.bin"), raw, info.size, info.lfs.sha256)
    state = torch.load(raw, map_location="cpu", weights_only=True)
    raw.unlink()
    config = json.loads(Path(hf_hub_download(args.eagle, "config.json")).read_text())
    tensors, cfg = convert(state, read_tensor(args.target, "lm_head.weight"), config)
    save_file({k: v.half() for k, v in tensors.items()}, args.out / "model.safetensors", metadata={"format": "pt"})
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
