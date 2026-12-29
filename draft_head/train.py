"""Train the draft head on one GPU. Safe to stop and resume.

    python -m draft_head.train --examples 50000 --max-minutes 480
    python -m draft_head.train --resume        # continue from checkpoints/head/last.pt
    python -m draft_head.train --init old.pt --start 50000 --examples 170000   # new run, more data

The target stays frozen (FP16 on T4). The head trains in FP32 with FP16 autocast and
gradient scaling, because T4 has no BF16.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from common import hub
from draft_head.data import batches
from draft_head.loss import head_loss
from draft_head.model import DraftHead, HeadConfig
from integration.attention import int4_history

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_SETTINGS = ("target", "examples", "batch_size", "max_len", "lr", "noise", "start", "kv")  # fixed for a whole run


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--examples", type=int, default=50_000)
    ap.add_argument("--start", type=int, default=0, help="first example; --examples is the index to stop at")
    ap.add_argument("--kv", choices=["fp16", "int4"], default="fp16",
                    help="int4: co-train, the target reads its old tokens from an INT4 cache")
    ap.add_argument("--init", type=Path, help="start a new run from the weights of this head")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--max-minutes", type=float, default=480, help="stop and save before the session ends")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--dir", type=Path, default=REPO_ROOT / "checkpoints" / "head")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--push-to-hub", action="store_true")
    args = ap.parse_args(argv)
    if args.init and args.resume:
        ap.error("use --init for a new run or --resume for an old one, not both")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    last = args.dir / "last.pt"
    ck = None
    if args.resume:  # a resumed run must continue with the settings it started with
        ck = torch.load(last, map_location="cpu", weights_only=True)
        ck["settings"] = {"start": 0, "kv": "fp16", **ck["settings"]}  # older checkpoints lack these
        for k in RUN_SETTINGS:
            if getattr(args, k) != ck["settings"][k]:
                print(f"resume: using saved {k}={ck['settings'][k]} instead of {getattr(args, k)}")
            setattr(args, k, ck["settings"][k])
    if args.start >= args.examples:
        ap.error("--start must be below --examples")
    t0 = time.time()
    torch.manual_seed(0)
    dev = "cuda"
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(args.target, torch_dtype=dtype).to(dev).eval().requires_grad_(False)
    head = DraftHead(HeadConfig.from_target(target.config)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=not bf16)
    step, idx = 0, args.start
    args.dir.mkdir(parents=True, exist_ok=True)
    if args.init:
        init = torch.load(args.init, map_location="cpu", weights_only=True)
        if init["target"] != args.target:
            ap.error(f"--init head belongs to {init['target']}")
        head.load_state_dict(init["state_dict"])
        print(f"starting from the weights of {args.init} (step {init['step']})")
    if ck:
        head.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        step, idx = ck["step"], ck["idx"]
        torch.set_rng_state(ck["rng"])
        if ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        print(f"resumed at step {step}, example {idx}")
    total = math.ceil((args.examples - args.start) / args.batch_size)

    def save():
        tmp = last.with_suffix(".tmp")
        torch.save({"config": asdict(head.cfg), "state_dict": head.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "idx": idx, "target": args.target,
                    "settings": {k: getattr(args, k) for k in RUN_SETTINGS}, "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}, tmp)
        tmp.replace(last)  # never leave a half-written checkpoint
        if args.push_to_hub:
            hub.try_push(args.dir, message=f"draft head step {step}")

    log_path = args.dir / "train_log.csv"
    new = not (args.resume and log_path.exists())
    skipped = 0
    with open(log_path, "w" if new else "a", newline="") as fh:
        log = csv.writer(fh)
        if new:
            log.writerow(["step", "example", "ce", "l1", "top1", "lr", "minutes"])
        for idx, (ids, att, mask) in batches(tok, args.batch_size, args.max_len, idx, args.examples):
            ids, att, mask = ids.to(dev), att.to(dev), mask.to(dev)
            view = int4_history(target, mask.int().argmax(1) + 1) if args.kv == "int4" else nullcontext()
            with torch.no_grad(), view:
                hidden = target.model(ids, attention_mask=att).last_hidden_state
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, args.lr, 200)
            with torch.autocast("cuda", dtype=dtype):
                loss, info = head_loss(head, target.lm_head, target.get_input_embeddings(), hidden, ids, mask, args.noise)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            skipped += int(not torch.isfinite(norm))
            scaler.step(opt)  # skipped automatically when gradients overflow
            scaler.update()
            step += 1
            mins = (time.time() - t0) / 60
            if step % args.log_every == 0:
                log.writerow([step, idx, *(round(info[k], 4) for k in ("ce", "l1", "top1")), opt.param_groups[0]["lr"], round(mins, 2)])
                fh.flush()
                print(f"step {step}/{total} ce={info['ce']:.3f} l1={info['l1']:.3f} top1={info['top1']:.3f} "
                      f"skipped={skipped} {mins:.1f} min", flush=True)
            if step % args.save_every == 0:
                save()
            if mins > args.max_minutes:
                print("time limit reached; run again with --resume")
                break
    save()
    print(f"saved {last} at step {step}")
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, "
              f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved")
    return 0


if __name__ == "__main__":
    sys.exit(main())
