"""Find out why the draft head is accepted as often as it is. Needs a GPU.

    python -m draft_head.diagnose --head checkpoints/head/last.pt

Two kinds of numbers go to bench/results/head_diagnosis.csv:
  teacher_forced  the head reads TRUE features at every position. Measured on UltraChat text it
                  never trained on, and on the target's own greedy MT-Bench answers.
                  Low on both: the head needs more training. Low on MT-Bench only: wrong kind of text.
  chain depth d   real drafting: how often draft d is right, given that drafts 1..d-1 were right.
                  A fall with depth means errors build up when the head reads its own output.
Both run with the head in FP32 and FP16. A gap between them would be a rounding problem.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from baseline.benchmark import RESULTS_DIR, append_csv
from draft_head.data import batches
from draft_head.generate import generate_with_head
from draft_head.model import load_head
from reference.specdec import generate_plain

FIELDS = ["timestamp_utc", "gpu_name", "target", "head_step", "head_dtype", "text", "measure", "depth", "correct", "total", "rate"]


@torch.inference_mode()
def teacher_forced(target, head, ids: torch.Tensor, start: int):
    """(matches, positions): does the head agree with the target's top choice from position `start` on?"""
    h = target.model(input_ids=ids[None]).last_hidden_state
    dt = next(head.parameters()).dtype
    pos = torch.arange(len(ids) - 1, device=ids.device)[None]
    pred, _ = head(h[:, :-1].to(dt), target.get_input_embeddings()(ids[1:])[None].to(dt), pos)
    want = target.lm_head(h[0, start + 1:]).argmax(-1)
    got = target.lm_head(pred[0, start:].to(h.dtype)).argmax(-1)
    return int((want == got).sum()), len(want)


def depth_counts(accepted, drafted, k: int, emitted=None):
    """[(right, tried)] per depth. Draft d is tried only when drafts 1..d-1 were accepted.

    A step that emits no extra token ended on an accepted end-of-text draft: later drafts were never judged.
    """
    if emitted is not None:
        drafted = [a if e == a else n for a, n, e in zip(accepted, drafted, emitted)]
    return [(sum(a >= d for a in accepted), sum(a >= d - 1 and n >= d for a, n in zip(accepted, drafted)))
            for d in range(1, k + 1)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--num-prompts", type=int, default=80)
    ap.add_argument("--heldout-start", type=int, default=200_000, help="UltraChat index beyond all training examples")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "head_diagnosis.csv")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from draft_head.eval import mt_bench_prompts

    ck = torch.load(args.head, map_location="cpu", weights_only=True)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    tok = AutoTokenizer.from_pretrained(ck["target"])
    target = AutoModelForCausalLM.from_pretrained(ck["target"], torch_dtype=dtype).to("cuda").eval()
    eos = {tok.eos_token_id}
    prompts = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt")[0].cuda()
               for p in mt_bench_prompts()[: args.num_prompts]]
    texts = {"mt_bench_greedy": [(torch.cat([p, generate_plain(target, p, args.max_tokens, eos_ids=eos)]), len(p) - 1)
                                 for p in prompts], "ultrachat_heldout": []}
    for _, (ids, att, mask) in batches(tok, 1, 512, args.heldout_start, args.heldout_start + args.num_prompts):
        texts["ultrachat_heldout"].append((ids[0].cuda(), int(mask[0].nonzero()[0])))
    rows = []

    def add(hd, text, measure, depth, right, total):
        rows.append({"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "gpu_name": torch.cuda.get_device_name(), "target": ck["target"], "head_step": ck["step"],
                     "head_dtype": str(hd).split(".")[-1], "text": text, "measure": measure, "depth": depth,
                     "correct": right, "total": total, "rate": right / max(total, 1)})
        print(f"{rows[-1]['head_dtype']} {text} {measure} depth={depth}: {right}/{total} = {rows[-1]['rate']:.3f}", flush=True)

    for hd in (torch.float32, dtype):
        head = load_head(args.head, "cuda", hd)
        for name, items in texts.items():
            pairs = [teacher_forced(target, head, ids, s) for ids, s in items]
            add(hd, name, "teacher_forced", 1, sum(a for a, _ in pairs), sum(b for _, b in pairs))
        acc, drafted, emitted = [], [], []
        for p in prompts:
            _, st = generate_with_head(target, head, p, args.max_tokens, k=args.k, eos_ids=eos)
            acc += st.accepted; drafted += st.drafted; emitted += st.emitted
        for d, (right, total) in enumerate(depth_counts(acc, drafted, args.k, emitted), 1):
            add(hd, "mt_bench_greedy", "chain", d, right, total)
    append_csv(args.out, FIELDS, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
