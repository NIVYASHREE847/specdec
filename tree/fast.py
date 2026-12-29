"""Fast adaptive-tree decoding: one step = draft + verify + accept, entirely on the GPU.

tree/generate.py is the readable reference. It launches thousands of small GPU operations from
Python and waits for the GPU several times per step. This version gives the same tree and the same
tokens, but every tensor in a step has a fixed shape and a fixed address:

  * static KV cache: tokens are written in place, nothing is concatenated
  * padded tree: always `budget` slots; slots below the confidence threshold are marked invalid
  * decisions (which nodes to keep, which path is accepted) are tensor operations, not Python

So the step can be recorded once as a CUDA graph and replayed with one call. The CPU reads back one
small result tensor per step. On a CPU the same step runs as ordinary PyTorch, which is how it is tested.

Works for one text at a time and for Qwen2 or Llama style models.
"""
from __future__ import annotations

import math

import torch

from tree.generate import TreeStats


def _rope_table(length, d, theta, device, dtype):
    inv = theta ** (-torch.arange(0, d, 2, device=device, dtype=torch.float32) / d)
    ang = torch.arange(length, device=device).float()[:, None] * inv
    return ang.cos().to(dtype), ang.sin().to(dtype)


def _target_rope(model, length, device, dtype):
    """The model's own table, including its position scaling (Llama 3.1 needs it)."""
    rope = model.rotary_emb
    if getattr(rope, "rope_type", "default") in ("dynamic", "longrope"):
        raise ValueError(f"rope type {rope.rope_type} changes with the text length; a fixed table would be wrong")
    cos, sin = rope(torch.zeros(1, device=device, dtype=dtype), torch.arange(length, device=device)[None])
    half = cos.shape[-1] // 2  # HF repeats both halves
    return cos[0, :, :half].clone(), sin[0, :, :half].clone()


def top_scores(logits, k, chunk=400):
    """Exactly logits.log_softmax(-1).topk(k), but it reads the big matrix only twice.

    topk makes many passes over all 152,000 scores. Split them into chunks instead: the k best scores
    can only be in the k chunks with the highest maximum. So one max per chunk, then two small topk.
    """
    M, V = logits.shape
    exact = logits if logits.dtype == torch.float64 else logits.float()  # FP16 to FP32 loses nothing
    total = exact.logsumexp(-1, keepdim=True)
    if V <= chunk * k:
        values, ids = exact.topk(k, -1)
        return values - total, ids
    if V % chunk:
        logits = torch.nn.functional.pad(logits, (0, chunk - V % chunk), value=-math.inf)
    blocks = logits.view(M, -1, chunk)
    best = blocks.amax(-1).topk(k, -1).indices
    values, i = blocks.gather(1, best[..., None].expand(M, k, chunk)).flatten(1).topk(k, -1)
    ids = best.gather(1, i // chunk) * chunk + i % chunk
    return values.to(total.dtype) - total, ids


def _rotate(x, cos, sin):  # x [heads, M, D]
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


class _Layer:
    """One decoder layer (target or draft head) that writes to a static cache."""

    def __init__(self, norm1, q, k, v, o, norm2, gate, up, down, hq, hkv, d, cap, device, dtype):
        self.m = (norm1, q, k, v, o, norm2, gate, up, down)
        self.hq, self.hkv, self.d = hq, hkv, d
        self.K = torch.zeros(hkv, cap, d, device=device, dtype=dtype)
        self.V = torch.zeros_like(self.K)

    def __call__(self, x, cos, sin, cols, blocked, static=None):
        """x [M, H]; cols [M] cache columns to write; blocked [M, S], True = may not attend."""
        norm1, wq, wk, wv, wo, norm2, gate, up, down = self.m
        M, S = blocked.shape
        n = norm1(x)
        q = _rotate(wq(n).view(M, self.hq, self.d).transpose(0, 1), cos, sin)
        k = _rotate(wk(n).view(M, self.hkv, self.d).transpose(0, 1), cos, sin)
        v = wv(n).view(M, self.hkv, self.d).transpose(0, 1)
        self.K.index_copy_(1, cols, k)
        self.V.index_copy_(1, cols, v)
        if static is not None:
            n, mask = static
            if q.is_cuda:
                from kernels.static_tree_attention import static_tree_attention
            else:
                from kernels.reference import static_tree_attention_ref as static_tree_attention
            a = static_tree_attention(q, self.K[:, :S], self.V[:, :S], n, mask)
        else:
            r = self.hq // self.hkv  # r query heads share one KV head: fold them into the rows
            s = (q.reshape(self.hkv, r * M, self.d) * self.d ** -0.5) @ self.K[:, :S].transpose(1, 2)
            s = s if s.dtype == torch.float64 else s.float()
            s = s.view(self.hkv, r, M, S).masked_fill(blocked, -math.inf).softmax(-1).to(x.dtype)
            a = s.view(self.hkv, r * M, S) @ self.V[:, :S]
        x = x + wo(a.view(self.hq, M, self.d).transpose(0, 1).reshape(M, -1))
        n = norm2(x)
        return x + down(torch.nn.functional.silu(gate(n)) * up(n))


class FastTree:
    def __init__(self, target, head, *, budget=16, max_depth=3, threshold=0.02, max_len=4096,
                 frontier=None, buckets=(512, 1024, 2048), graphs=None, attention="torch", draft_vocab=None):
        """budget=0 gives plain greedy decoding with the same engine (the fair 'no drafts' control).

        frontier: how many nodes per level the head may expand (default: all, like the reference).
        graphs: record CUDA graphs; default on a GPU.
        draft_vocab: ids of common tokens; drafts come only from these, which makes scoring them much cheaper.
            Verification always uses the full vocabulary, so the output does not change.
        attention: torch or triton for target verification only (CPU uses the reference).
        """
        if budget < 0 or max_depth < 1 or not 0 <= threshold <= 1 or max_len < budget + max_depth + 3:
            raise ValueError("invalid tree limits")
        if attention not in ("torch", "triton"):
            raise ValueError("attention must be torch or triton")
        self.attention = attention
        c, p = target.config, next(target.parameters())
        dev, dt = p.device, p.dtype
        self.dev, self.B, self.D, self.max_len = dev, budget, max_depth, max_len
        self.F = min(frontier or budget, budget)
        self.W = max_depth + 1  # most tokens one step can add
        self.cut = math.log(threshold) if threshold > 0 else -math.inf
        self.graphs = dev.type == "cuda" if graphs is None else graphs
        self.buckets = [b for b in sorted(buckets) if budget + 2 <= b < max_len] + [max_len]
        self.norm, self.lm_head, self.embed = target.model.norm, target.lm_head, target.get_input_embeddings()
        self.ids = None
        if budget and draft_vocab is not None:
            self.ids = torch.as_tensor(draft_vocab, dtype=torch.long, device=dev).unique()
            w = self.lm_head.weight
            if len(self.ids) == 0 or self.ids[0] < 0 or self.ids[-1] >= w.shape[0]:
                raise ValueError("draft_vocab must hold token ids of the target")
            self.draft_weight = w.detach()[self.ids].clone()
            self.draft_bias = None if self.lm_head.bias is None else self.lm_head.bias.detach()[self.ids].clone()
        self.V = self.lm_head.weight.shape[0] if self.ids is None else len(self.ids)
        hq, hkv = c.num_attention_heads, c.num_key_value_heads
        d = getattr(c, "head_dim", None) or c.hidden_size // hq
        self.layers = [_Layer(l.input_layernorm, a.q_proj, a.k_proj, a.v_proj, a.o_proj, l.post_attention_layernorm,
                              f.gate_proj, f.up_proj, f.down_proj, hq, hkv, d, max_len, dev, dt)
                       for l in target.model.layers for a, f in [(l.self_attn, l.mlp)]]
        self.hextra = self.W + max_depth * max(self.F, 1) + 1  # head columns beyond the target's
        with torch.no_grad():
            self.rope = _target_rope(target.model, max_len + self.hextra, dev, dt)
        if budget:
            h = head
            hc, self.hdt = h.cfg, next(h.parameters()).dtype
            hd = hc.hidden_size // hc.num_heads
            self.fuse = h.fuse
            self.hlayer = _Layer(h.norm1, h.q, h.k, h.v, h.o, h.norm2, h.gate, h.up, h.down, hc.num_heads,
                                 hc.num_kv_heads, hd, max_len + self.hextra, dev, self.hdt)
            self.hrope = _rope_table(max_len + self.hextra, hd, hc.rope_theta, dev, self.hdt)
        # state that survives between steps
        self.n = torch.zeros((), dtype=torch.long, device=dev)  # verified tokens in the target cache
        self.cc = torch.ones((), dtype=torch.long, device=dev)  # features the head has not seen yet
        self.cf = torch.zeros(self.W, c.hidden_size, device=dev, dtype=dt)  # those features
        self.ct = torch.zeros(self.W, dtype=torch.long, device=dev)  # and the token after each
        self.anchor = torch.zeros(1, dtype=torch.long, device=dev)  # newest token, not in the cache yet
        self.eos = torch.full((4,), -1, dtype=torch.long, device=dev)
        self.out = torch.zeros(1 + self.W + 3 * budget, dtype=torch.long, device=dev)
        self.recorded, self.pool = {}, None

    @property
    def capacity(self):
        """Longest prompt + answer; the rest of max_len is room for draft tokens."""
        return self.max_len - self.B - self.W

    # ---- forward passes ----
    def _target(self, tokens, pos, cols, blocked, verify=False):
        static = (self.n, ~blocked.index_select(1, cols)) if verify and self.attention == "triton" else None
        x = self.embed(tokens)
        cos, sin = self.rope[0][pos], self.rope[1][pos]
        for layer in self.layers:
            x = layer(x, cos, sin, cols, blocked, static)
        return self.norm(x)

    def _head(self, feat, tokens, pos, cols, blocked):
        x = self.fuse(torch.cat([feat.to(self.hdt), self.embed(tokens).to(self.hdt)], -1))
        return self.hlayer(x, self.hrope[0][pos], self.hrope[1][pos], cols, blocked)

    def _scores(self, h):
        return self.lm_head(h.to(self.lm_head.weight.dtype))

    def _draft_scores(self, h, k):
        if self.ids is None:
            return top_scores(self._scores(h), k)
        x = torch.nn.functional.linear(h.to(self.draft_weight.dtype), self.draft_weight, self.draft_bias)
        s, t = top_scores(x, k)
        return s, self.ids[t]

    # ---- one step ----
    def _draft(self, S):
        """Return (tokens, scores, depth, ancestors) of the kept nodes, parents before children."""
        B, F, D, n, dev = self.B, self.F, self.D, self.n, self.dev
        ar = torch.arange(self.W, device=dev)
        allcols = torch.arange(S + self.hextra, device=dev)
        pos = n - self.cc + ar  # unused rows hold garbage; the nodes below overwrite or never see them
        y = self._head(self.cf, self.ct, pos, pos + 1, allcols[None] > (pos + 1)[:, None])
        feat = y.index_select(0, self.cc[None] - 1)  # plain [] with a 0-d tensor would wait for the GPU
        N, k = D * B, min(B, self.V)
        eye, slots = torch.eye(N, dtype=torch.bool, device=dev), torch.eye(D * F, dtype=torch.bool, device=dev)
        score = torch.zeros(1, device=dev, dtype=torch.float64 if y.dtype == torch.float64 else torch.float32)
        anc, seen = eye.new_zeros(1, N), eye.new_zeros(1, D * F)
        T, P, A = [], [], []
        for d in range(1, D + 1):
            s, t = self._draft_scores(feat, k)
            s, i = (s + score[:, None]).flatten().topk(min(B, s.numel()))
            row, tok = i // k, t.flatten()[i]
            if len(s) < B:  # tiny vocabularies only
                pad = B - len(s)
                s = torch.cat([s, s.new_full((pad,), -math.inf)])
                row, tok = (torch.cat([z, z.new_zeros(pad)]) for z in (row, tok))
            strong = s >= self.cut
            valid = strong | (torch.arange(B, device=dev) == 0) if d == 1 else strong  # always try the best token
            anc = anc[row] | eye[(d - 1) * B:d * B]
            T.append(tok); P.append(s.masked_fill(~valid, -math.inf)); A.append(anc)
            if d == D:
                break
            grow = P[-1].masked_fill(~strong | (tok[:, None] == self.eos).any(-1), -math.inf)
            score, pick = grow.topk(F)
            row, anc = row[pick], anc[pick]
            mine = torch.arange((d - 1) * F, d * F, device=dev)
            seen = seen[row] | slots[mine]
            blocked = (allcols > n).repeat(F, 1)  # column 0 is the blank slot, so 0..n are verified
            blocked.index_copy_(1, n + 1 + torch.arange(D * F, device=dev), ~seen)
            feat = self._head(feat[row], tok[pick], (n + d - 1).expand(F), n + 1 + mine, blocked)
        T, P, A = torch.cat(T), torch.cat(P), torch.cat(A)
        # Stable sort: on equal scores the parent, which comes first, wins. So no kept node loses its parent.
        keep = P.sort(descending=True, stable=True).indices[:B].sort().values
        depth = torch.arange(D, device=dev).repeat_interleave(B)[keep] + 1
        return T[keep], P[keep], depth, A[keep][:, keep]

    def _step(self, S):
        B, W, n, dev = self.B, self.W, self.n, self.dev
        cols = n + torch.arange(1 + B, device=dev)
        blocked = (torch.arange(S, device=dev) > n).repeat(1 + B, 1)
        if not B:
            tok = self._scores(self._target(self.anchor, n[None], cols, blocked, verify=True)).argmax(-1)
            self.anchor.copy_(tok); self.n.add_(1)
            self.out.copy_(torch.cat([tok.new_zeros(1), tok, tok.new_zeros(W - 1)]))
            return
        tok, score, depth, anc = self._draft(S)
        blocked[1:].index_copy_(1, cols[1:], ~anc)
        blocked[0].index_fill_(0, cols[1:], True)
        h = self._target(torch.cat([self.anchor, tok]), n + torch.cat([depth.new_zeros(1), depth]), cols, blocked, verify=True)
        best = self._scores(h).argmax(-1)
        # A node's parent row: its deepest strict ancestor, or the anchor (row 0).
        rows = torch.arange(B, device=dev)
        strict = anc & (rows[None] != rows[:, None])
        parent = (strict * (rows + 1)).amax(-1)
        good = (score > -math.inf) & (tok == best[parent])
        path = ~(anc & ~good).any(-1)  # accepted = the node and all its ancestors are right
        p = path.sum()
        first = (~path).to(torch.uint8).sort(stable=True).indices[:self.D]  # path nodes, by depth
        if len(first) < self.D:
            first = torch.cat([first, first.new_zeros(self.D - len(first))])
        rows = torch.cat([first.new_zeros(1), first + 1])
        bonus = best.index_select(0, rows.index_select(0, p[None]))
        for layer in self.layers:  # move the accepted path right behind the verified tokens
            for c in (layer.K, layer.V):
                c.index_copy_(1, n + torch.arange(1, W, device=dev), c.index_select(1, n + rows[1:]))
        new = torch.where(torch.arange(W, device=dev) == p, bonus, torch.cat([tok[first], bonus]))
        self.out.copy_(torch.cat([p[None], new, tok, (score > -math.inf).long(), path.long()]))
        self.cf.copy_(h[rows]); self.ct.copy_(new); self.cc.copy_(p + 1)
        self.anchor.copy_(bonus); self.n.add_(p + 1)

    def _run(self, length):
        S = next(b for b in self.buckets if length + 1 + self.B <= b)
        if not self.graphs:
            return self._step(S)
        if S not in self.recorded:
            self._record(S)
        self.recorded[S].replay()

    @torch.inference_mode()
    def _record(self, S):
        state = (self.n, self.cc, self.cf, self.ct, self.anchor)
        saved = [x.clone() for x in state]
        # A step writes only to columns >= n (and head columns it will write again), so running it twice is safe
        # once the state is restored.
        self._step(S)  # warm-up outside the graph, so libraries allocate their buffers first
        for x, y in zip(state, saved):
            x.copy_(y)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            self._step(S)
        self.pool = self.pool or g.pool()
        for x, y in zip(state, saved):
            x.copy_(y)
        self.recorded[S] = g

    @torch.inference_mode()
    def warm_up(self):
        """Record all graphs now, so that no request has to wait for it."""
        for S in self.buckets if self.graphs else ():
            if S not in self.recorded:
                self.n.fill_(1); self.cc.fill_(1); self.anchor.zero_(); self.ct.zero_()
                self._record(S)

    # ---- a whole text ----
    def _prefill(self, ids):
        P, dev = len(ids), self.dev
        for layer in self.layers + ([self.hlayer] if self.B else []):
            layer.K.zero_(); layer.V.zero_()  # a stored NaN would survive the mask, because 0 * NaN = NaN
        pos = torch.arange(P, device=dev)
        h = self._target(ids, pos, pos, pos[None] > pos[:, None])
        first = self._scores(h[-1:]).argmax(-1)
        if self.B:
            layer = self.hlayer  # blank slot: zero input at position -1, column 0
            zero = torch.zeros(1, self.cf.shape[1], device=dev, dtype=self.hdt)
            layer(zero, *self._minus_one(), pos[:1], pos[:1][None] > 0)
            if P > 1:
                q = pos[:-1]
                self._head(h[:-1], ids[1:], q, q + 1, pos[None] > (q + 1)[:, None])
            self.cf[0].copy_(h[-1]); self.ct[0].copy_(first[0])
        self.cc.fill_(1); self.n.fill_(P); self.anchor.copy_(first)
        return int(first)

    def _minus_one(self):
        cos, sin = self.hrope
        return cos[1:2], -sin[1:2]  # cos(-x) = cos(x), sin(-x) = -sin(x)

    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens, eos_ids=(), on_step=None):
        """Greedy decoding. Same arguments, results and on_step calls as generate_with_tree."""
        if input_ids.ndim != 1 or len(input_ids) == 0 or max_new_tokens < 0:
            raise ValueError("need a nonempty 1-D prompt and nonnegative token limit")
        if len(input_ids) + max_new_tokens > self.capacity:
            raise ValueError(f"prompt and answer are longer than {self.capacity} tokens")
        if len(eos_ids) > len(self.eos):
            raise ValueError("too many end tokens")
        stats = TreeStats()
        if max_new_tokens == 0:
            return input_ids[:0], stats
        eos = set(eos_ids)
        self.eos.copy_(torch.tensor((list(eos_ids) + [-1] * 4)[:4], device=self.dev))
        made = [self._prefill(input_ids)]
        length = len(input_ids)
        if on_step and on_step(made[:], 0, []) is False:
            return input_ids.new_tensor(made), stats
        while len(made) < max_new_tokens and made[-1] not in eos:
            self._run(length)
            r = self.out.tolist()  # the only wait for the GPU in a step
            p, new = r[0], r[1:1 + r[0] + 1]
            length += p + 1
            new = new[:max_new_tokens - len(made)]
            stop = next((i + 1 for i, t in enumerate(new) if t in eos), len(new))
            new = new[:stop]
            tok, valid, path = (r[1 + self.W + i * self.B:1 + self.W + (i + 1) * self.B] for i in range(3))
            stats.target_calls += 1
            stats.accepted.append(min(p, len(new)))
            stats.drafted.append(sum(valid))
            stats.produced.append(len(new))
            made += new
            if on_step and on_step(new, min(p, len(new)), [t for t, v, a in zip(tok, valid, path) if v and not a]) is False:
                break
        return input_ids.new_tensor(made), stats
