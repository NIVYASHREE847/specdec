"""Export our draft head as an EAGLE checkpoint that vLLM 0.8.5 can load.

    python -m integration.export_vllm --head checkpoints/head/last.pt --out checkpoints/head_vllm
    python -m baseline.serve start --port 8001 -- --speculative-config \\
        '{"method": "eagle", "model": "checkpoints/head_vllm", "num_speculative_tokens": 4}'

vLLM's EAGLE model concatenates [embedding, hidden]; ours is [hidden, embedding], so the two
halves of the fusion matrix are swapped. vLLM runs the head as a chain. It has no support for
our adaptive tree. EAGLE needs vLLM's V0 engine in this version (VLLM_USE_V1=0).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def to_vllm(head_state: dict, embed: torch.Tensor, lm_head: torch.Tensor, target_config: dict) -> tuple[dict, dict]:
    """Return (tensors, config) in vLLM's EAGLE layout."""
    s = head_state
    feat, emb = s["fuse.weight"].chunk(2, 1)
    L = "model.layers.0."
    out = {
        "fc.weight": torch.cat([emb, feat], 1), "fc.bias": s["fuse.bias"],
        L + "input_layernorm.weight": s["norm1.weight"], L + "post_attention_layernorm.weight": s["norm2.weight"],
        L + "self_attn.o_proj.weight": s["o.weight"],
        "model.embed_tokens.weight": embed, "lm_head.weight": lm_head,
    }
    for n in "qkv":
        for kind in ("weight", "bias"):
            out[f"{L}self_attn.{n}_proj.{kind}"] = s[f"{n}.{kind}"]
    for ours, theirs in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
        out[f"{L}mlp.{theirs}.weight"] = s[f"{ours}.weight"]
    inner = {k: v for k, v in target_config.items() if k not in ("_name_or_path", "transformers_version", "layer_types")}
    inner.update(num_hidden_layers=1, architectures=["Qwen2ForCausalLM"],
                 skip_prenorm=False,  # we keep the norm before attention
                 skip_output_norm=True)  # our output already is a final hidden state
    config = {"model_type": "eagle", "architectures": ["EAGLEModel"], "eagle_fc_bias": True, "model": inner,
              "torch_dtype": inner.get("torch_dtype")}
    return {k: v.detach().clone().contiguous() for k, v in out.items()}, config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    ck = torch.load(args.head, map_location="cpu", weights_only=True)
    target = AutoModelForCausalLM.from_pretrained(ck["target"], torch_dtype=torch.float16)
    if target.config.model_type != "qwen2":
        raise SystemExit("export supports Qwen2 targets; Llama has no bias on q/k/v, so its head must be trained without bias")
    tensors, config = to_vllm(ck["state_dict"], target.get_input_embeddings().weight, target.lm_head.weight,
                              target.config.to_dict())
    args.out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.half() for k, v in tensors.items()}, args.out / "model.safetensors", metadata={"format": "pt"})
    (args.out / "config.json").write_text(json.dumps(config, indent=2, default=str))
    print(f"wrote {args.out} (head step {ck['step']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
