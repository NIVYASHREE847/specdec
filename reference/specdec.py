"""Phase 3: reference speculative decoding in plain PyTorch (batch size 1).

One step:
  1. DRAFT   a small model proposes k tokens, one at a time.
  2. VERIFY  the target model scores all k tokens in ONE forward pass.
  3. ACCEPT  greedy: keep draft tokens while they equal the target's argmax.
             sampling: keep token d with probability min(1, p(d)/q(d)).
  4. BONUS   the target's own scores give one more token for free: a correction
             after a rejection, or an extra token when all k were accepted.
  5. ROLLBACK  drop the KV-cache entries of rejected tokens.

Cache invariant: a cache may lag behind the token sequence. Each forward pass
feeds exactly the tokens the cache has not seen, so no case needs special code.
This file is written for clarity. It is the correctness reference for later phases.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from transformers import DynamicCache


@dataclass
class SpecStats:
    accepted: list[int] = field(default_factory=list)  # accepted draft tokens per step
    drafted: list[int] = field(default_factory=list)  # proposed draft tokens per step
    emitted: list[int] = field(default_factory=list)  # output tokens per step
    target_calls: int = 0

    def record(self, new_tokens: list[int], accepted: int, drafted: int, eos: set[int]) -> bool:
        """Log one step. Tokens after EOS are thrown away, so they do not count.

        Returns True when the step produced EOS.
        """
        stop = next((i + 1 for i, t in enumerate(new_tokens) if t in eos), None)
        used = len(new_tokens) if stop is None else stop
        self.target_calls += 1
        self.accepted.append(min(accepted, used))
        self.drafted.append(drafted)
        self.emitted.append(used)
        return stop is not None

    @property
    def tau(self) -> float:
        """Mean output tokens per target forward pass."""
        return sum(self.emitted) / len(self.emitted) if self.emitted else 0.0

    @property
    def acceptance_rate(self) -> float:
        n = sum(self.drafted)
        return sum(self.accepted) / n if n else 0.0


class CachedModel:
    """A causal LM plus a KV cache that can be rolled back."""

    def __init__(self, model):
        self.model = model
        self.cache = DynamicCache()
        self.length = 0  # tokens currently in the cache

    def forward(self, seq: torch.Tensor, n_logits: int) -> torch.Tensor:
        """Feed the unseen suffix of `seq` (1-D); return logits [n_logits, vocab]."""
        new = seq[self.length:]
        if len(new) < n_logits:
            raise ValueError(f"need {n_logits} logits but only {len(new)} tokens are uncached")
        out = self.model(
            input_ids=new.unsqueeze(0),
            attention_mask=torch.ones(1, len(seq), dtype=torch.long, device=seq.device),
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=n_logits,
        )
        self.cache = out.past_key_values
        self.length = len(seq)
        return out.logits[0, -n_logits:]

    def rollback(self, length: int) -> None:
        if length < self.length:
            self.cache.crop(length)
            self.length = length


def to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if logits.dtype != torch.float64:
        logits = logits.float()  # FP16 is too coarse for probabilities
    return torch.softmax(logits / temperature, dim=-1)


def verify_greedy(target_logits: torch.Tensor, draft: torch.Tensor) -> tuple[int, int]:
    """target_logits [k+1, V], draft [k] -> (number accepted, next token)."""
    best = target_logits.argmax(-1)
    k = len(draft)
    n = int((best[:k] == draft).long().cumprod(0).sum())
    return n, int(best[n])


def verify_sampling(p: torch.Tensor, q: torch.Tensor, draft: torch.Tensor,
                    generator: torch.Generator | None = None) -> tuple[int, int]:
    """Rejection sampling: output tokens are distributed exactly as the target's p.

    p [k+1, V] target probabilities, q [k, V] draft probabilities, draft [k].
    """
    for i, d in enumerate(draft.tolist()):
        u = torch.rand((), generator=generator, device=p.device)
        if u * q[i, d] < p[i, d]:  # accept with probability min(1, p/q)
            continue
        residual = (p[i] - q[i]).clamp(min=0)  # what the draft under-proposed
        if residual.sum() <= 0:  # p == q up to rounding
            residual = p[i]
        return i, int(torch.multinomial(residual, 1, generator=generator))
    return len(draft), int(torch.multinomial(p[-1], 1, generator=generator))


def _finish(seq: torch.Tensor, prompt_len: int, max_new: int, eos: set[int]) -> torch.Tensor:
    out = seq[prompt_len:prompt_len + max_new]
    for i, t in enumerate(out.tolist()):
        if t in eos:
            return out[: i + 1]
    return out


@torch.inference_mode()
def generate_plain(target, input_ids: torch.Tensor, max_new_tokens: int, temperature: float = 0.0,
                   eos_ids=(), generator: torch.Generator | None = None) -> torch.Tensor:
    """Ordinary decoding, one target pass per token. input_ids is 1-D."""
    tm, seq, eos = CachedModel(target), input_ids, set(eos_ids)
    for _ in range(max_new_tokens):
        logits = tm.forward(seq, 1)[0]
        if temperature == 0:
            tok = int(logits.argmax())
        else:
            tok = int(torch.multinomial(to_probs(logits, temperature), 1, generator=generator))
        seq = torch.cat([seq, seq.new_tensor([tok])])
        if tok in eos:
            break
    return seq[len(input_ids):]


@torch.inference_mode()
def generate_speculative(target, draft, input_ids: torch.Tensor, max_new_tokens: int, k: int = 4,
                         temperature: float = 0.0, eos_ids=(),
                         generator: torch.Generator | None = None) -> tuple[torch.Tensor, SpecStats]:
    """Speculative decoding. Greedy output equals generate_plain(temperature=0)."""
    tm, dm = CachedModel(target), CachedModel(draft)
    seq, eos, stats = input_ids, set(eos_ids), SpecStats()
    end = len(input_ids) + max_new_tokens
    while len(seq) < end:
        base = len(seq)
        kk = min(k, end - base - 1)  # the target always adds one token itself
        cand, qs = seq, []
        for _ in range(kk):
            logits = dm.forward(cand, 1)[0]
            if temperature == 0:
                tok = int(logits.argmax())
            else:
                q = to_probs(logits, temperature)
                qs.append(q)
                tok = int(torch.multinomial(q, 1, generator=generator))
            cand = torch.cat([cand, cand.new_tensor([tok])])
        drafted = cand[base:]

        t_logits = tm.forward(cand, kk + 1)
        if temperature == 0:
            n, nxt = verify_greedy(t_logits, drafted)
        else:
            q = torch.stack(qs) if qs else t_logits.new_zeros(0, t_logits.shape[-1])
            n, nxt = verify_sampling(to_probs(t_logits, temperature), q, drafted, generator)

        seq = torch.cat([seq, drafted[:n], seq.new_tensor([nxt])])
        tm.rollback(base + n)
        dm.rollback(base + n)
        if stats.record(seq[base:].tolist(), n, kk, eos):
            break
    return _finish(seq, len(input_ids), max_new_tokens, eos), stats
