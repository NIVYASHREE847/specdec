"""Our own OpenAI-compatible server for the adaptive tree decoder.

    python -m integration.server --head checkpoints/head/last.pt --port 8001

vLLM 0.8.5 cannot run a draft tree, so the tree lives here. Limits, on purpose: greedy only,
one request at a time (others wait), streaming chat completions only. Each chunk also carries
`delta.specdec` (which tokens were drafted and accepted) and `delta.rejected` for the demo.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
import uuid

import anyio
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from tree.generate import generate_with_tree


class ChatRequest(BaseModel):
    model: str
    messages: list[dict] = Field(min_length=1)
    max_tokens: int = Field(ge=1)
    temperature: float = 0.0
    stream: bool = False
    ignore_eos: bool = False


class Detokenizer:
    """Turn a token stream into text pieces. One character may need several tokens, so a
    piece is held back while the text still ends in an incomplete character."""

    def __init__(self, tok):
        self.tok, self.ids, self.start, self.read = tok, [], 0, 0

    def _decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def push(self, token: int, final: bool = False) -> str:
        self.ids.append(token)
        before = self._decode(self.ids[self.start:self.read])
        now = self._decode(self.ids[self.start:])
        if now.endswith("\ufffd") and not final:
            return ""
        self.start, self.read = self.read, len(self.ids)
        return now[len(before):]


def create_app(target, head, tok, model_name: str, max_model_len: int = 4096, generate=None, **tree_options) -> FastAPI:
    """generate(ids, max_tokens, eos_ids=, on_step=) runs one request; default: the reference decoder."""
    app = FastAPI()
    run_tree = generate or (lambda ids, n, **kw: generate_with_tree(target, head, ids, n, **kw, **tree_options))
    gpu = asyncio.Lock()
    device = next(target.parameters()).device
    # The model may have several end tokens (Qwen: <|im_end|> and <|endoftext|>); vLLM stops at each of them too.
    ends = getattr(getattr(target, "generation_config", None), "eos_token_id", None)
    ends = tok.eos_token_id if ends is None else ends
    ends = tuple(ends) if isinstance(ends, (list, tuple)) else (ends,)

    @app.get("/health")
    async def health():
        return {}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    @app.get("/version")
    async def version():
        return {"version": "specdec-tree"}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest):
        if req.model != model_name:
            raise HTTPException(404, f"this server serves {model_name}")
        if req.temperature != 0 or not req.stream:
            raise HTTPException(400, "only temperature=0 with stream=true is supported")
        ids = tok.apply_chat_template(req.messages, add_generation_prompt=True, return_tensors="pt")[0].to(device)
        if len(ids) + req.max_tokens > max_model_len:
            raise HTTPException(400, f"prompt ({len(ids)}) + max_tokens ({req.max_tokens}) exceeds {max_model_len}")
        eos = () if req.ignore_eos else ends
        rid = "chatcmpl-" + uuid.uuid4().hex

        async def stream():
            def sse(choices, **extra):
                body = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model_name}
                return "data: " + json.dumps({**body, "choices": choices, **extra}) + "\n\n"

            yield sse([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
            loop, queue, cancelled = asyncio.get_running_loop(), asyncio.Queue(), threading.Event()
            send = lambda item: loop.call_soon_threadsafe(queue.put_nowait, item)  # noqa: E731

            def on_step(tokens, accepted, rejected):
                send((tokens, accepted, rejected))
                return not cancelled.is_set()

            def work():
                try:
                    out, _ = run_tree(ids, req.max_tokens, eos_ids=eos, on_step=on_step)
                    send(len(out))
                except Exception as e:  # goes to the client as an error event, never hidden
                    send(e)

            async def run():
                # The lock covers GPU work only. Sending happens outside it, so a client that
                # stops reading cannot block the others. The queue is bounded by max_tokens.
                async with gpu:
                    if not cancelled.is_set():
                        await asyncio.to_thread(work)

            job = asyncio.create_task(run())
            try:
                detok, count = Detokenizer(tok), 0
                while not isinstance(item := await queue.get(), int):
                    if isinstance(item, Exception):
                        yield "data: " + json.dumps({"error": {"message": f"{type(item).__name__}: {item}"}}) + "\n\n"
                        return
                    tokens, accepted, rejected = item
                    count += len(tokens)
                    last = count >= req.max_tokens
                    parts = [{"text": detok.push(t, t in eos or (last and i == len(tokens) - 1)), "accepted": i < accepted}
                             for i, t in enumerate(tokens)]
                    delta = {"content": "".join(p["text"] for p in parts), "specdec": parts,
                             "rejected": [tok.decode([t]) for t in rejected]}
                    yield sse([{"index": 0, "delta": delta, "finish_reason": None}],
                              usage={"prompt_tokens": len(ids), "completion_tokens": count, "total_tokens": len(ids) + count})
                reason = "length" if req.ignore_eos or detok.ids[-1] not in eos else "stop"
                yield sse([{"index": 0, "delta": {}, "finish_reason": reason}])
                yield sse([], usage={"prompt_tokens": len(ids), "completion_tokens": item, "total_tokens": len(ids) + item})
                yield "data: [DONE]\n\n"
            finally:  # also runs when the browser disconnects
                cancelled.set()
                with anyio.CancelScope(shield=True):  # `run` frees the lock once the GPU work has really stopped
                    await job

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", default=os.environ.get("HEAD_PATH", "checkpoints/head/last.pt"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--threshold", type=float, default=0.02)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--engine", choices=["fast", "reference"], default="fast",
                    help="fast = tree/fast.py (CUDA graph), reference = tree/generate.py")
    ap.add_argument("--draft-vocab", help="fast engine: token ids from draft_head.vocab, drafts use only these")
    ap.add_argument("--draft-vocab-size", type=int, help="use only the first N of them")
    ap.add_argument("--attention", choices=["sdpa", "kernel"], default="kernel", help="kernel = our Triton kernel")
    ap.add_argument("--kv", choices=["fp16", "int4"], default="fp16", help="reference engine only; int4 is lossy")
    args = ap.parse_args(argv)
    if args.engine == "fast" and args.kv == "int4":
        ap.error("the INT4 cache needs --engine reference")
    if args.engine != "fast" and (args.draft_vocab or args.draft_vocab_size is not None):
        ap.error("--draft-vocab needs --engine fast")
    if args.draft_vocab_size is not None and (not args.draft_vocab or args.draft_vocab_size < 1):
        ap.error("--draft-vocab-size must be positive and needs --draft-vocab")

    import uvicorn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from draft_head.model import load_head

    name = torch.load(args.head, map_location="cpu", weights_only=True)["target"]
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    target = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation="sdpa").cuda().eval()
    head, tok = load_head(args.head, "cuda", dtype), AutoTokenizer.from_pretrained(name)
    options = {"budget": args.budget, "threshold": args.threshold, "max_depth": args.max_depth}
    if args.engine == "fast":
        from tree.fast import FastTree

        vocab = torch.load(args.draft_vocab, weights_only=True)[:args.draft_vocab_size] if args.draft_vocab else None

        engine = FastTree(target, head, max_len=4096 + args.budget + args.max_depth + 1,
                          attention="triton" if args.attention == "kernel" else "torch", draft_vocab=vocab, **options)
        engine.warm_up()
        app = create_app(target, head, tok, name, max_model_len=engine.capacity, generate=engine.generate)
    else:
        app = create_app(target, head, tok, name, adaptive=True, attention=args.attention, kv=args.kv, **options)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
