"""Prefix reuse and sampled generation on a runner's caches.

The attention cache is indexed by position, so its rows below any point stay valid. Recurrent state
cannot be cut back, so a path of tokens carries CPU copies of it at some positions, and a request resumes
from the deepest copy inside the prefix it shares with the path. A runner without recurrent state resumes
from any position.

A runner provides `recurrent_state()`, `attention_kv` (rows of positions in dimension 1), `prefill`,
`decode_step`, `reset_state`, `max_seq_len` and `decode_backend`. `attention_kv` is None when every
cache is recurrent.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import Event
from typing import Callable, Collection, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import torch

from water.runtime.sampling import SamplingParams, make_generator, sample_token

State = Tuple[torch.Tensor, ...]


def _host_available_bytes() -> int:
    with open("/proc/meminfo", "r", encoding="ascii") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def _host_copy(t: torch.Tensor) -> torch.Tensor:
    """A CPU copy of `t`. From a GPU it goes to pinned memory, in stream order and without waiting for it."""
    if t.device.type != "cuda":
        return t.clone()
    out = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    return out.copy_(t, non_blocking=True)


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@dataclass
class TokenPath:
    """Tokens already in the caches, with recurrent-state copies keyed by token count."""

    ids: List[int] = field(default_factory=list)
    states: Dict[int, State] = field(default_factory=dict)
    prompt_ends: Set[int] = field(default_factory=set)
    kv: Optional[torch.Tensor] = None  # CPU copy of the attention rows while parked

    def reusable(self, prompt: Sequence[int], any_position: bool = False) -> int:
        """Deepest resumable position that leaves at least one prompt token to compute."""
        limit = min(common_prefix(self.ids, prompt), len(prompt) - 1)
        if any_position:
            return limit
        return max((p for p in self.states if p <= limit), default=0)

    def truncate(self, n: int) -> None:
        del self.ids[n:]
        self.states = {p: s for p, s in self.states.items() if p <= n}
        self.prompt_ends = {p for p in self.prompt_ends if p <= n}

    def thin(self, max_states: int) -> None:
        """Drop the copies whose loss costs the least recomputation, prompt ends last."""
        while len(self.states) > max_states:
            pos = sorted(self.states)
            gap = {p: (pos[i + 1] if i + 1 < len(pos) else len(self.ids) + 1) - (pos[i - 1] if i else 0) for i, p in enumerate(pos)}
            drop = min(pos, key=lambda p: (p in self.prompt_ends, gap[p]))
            del self.states[drop]
            self.prompt_ends.discard(drop)


class PrefixSession:
    """Owns the runner caches: one active path on the GPU and other conversations parked in host RAM."""

    def __init__(self, runner, eos_ids: Collection[int]) -> None:
        self.runner = runner
        self.recurrent = bool(runner.recurrent_state())
        self.eos_ids = set(int(t) for t in eos_ids)
        self.path = TokenPath()
        self.parked: List[TokenPath] = []  # least recently used first

    # -- state copies ---------------------------------------------------------------------------
    def _state_bytes(self) -> int:
        return sum(t.nbytes for t in self.runner.recurrent_state())

    def _save(self, prompt_end: bool = False) -> None:
        if not self.recurrent:
            return
        n = len(self.path.ids)
        if n not in self.path.states:
            self.path.states[n] = tuple(_host_copy(t) for t in self.runner.recurrent_state())
        if prompt_end:
            self.path.prompt_ends.add(n)
        # State copies may take an eighth of the RAM the host can still give.
        have = len(self.path.states) * self._state_bytes()
        self.path.thin(max(2, (_host_available_bytes() + have) // 8 // self._state_bytes()))

    def _park(self) -> None:
        """Keep the active path in host RAM. Parked paths together take at most a quarter of what is available."""
        kv = self.runner.attention_kv
        n = len(self.path.ids)
        state_b = self._state_bytes()
        need = (n * kv[:, 0].nbytes if kv is not None else 0) + len(self.path.states) * state_b
        held = [(p.kv.nbytes if p.kv is not None else 0) + len(p.states) * state_b for p in self.parked]
        limit = (_host_available_bytes() + sum(held)) // 4
        while held and sum(held) + need > limit:
            held.pop(0)
            self.parked.pop(0)
        if need <= limit:
            self.path.kv = _host_copy(kv[:, :n]) if kv is not None else None
            self.parked.append(self.path)

    def _resume(self, prompt: Sequence[int]) -> int:
        """Make the caches hold the longest reusable prefix of `prompt` and return its length."""
        best = self.path
        n = best.reusable(prompt, not self.recurrent)
        for cand in self.parked:
            m = cand.reusable(prompt, not self.recurrent)
            if m > n:
                best, n = cand, m
        if best is not self.path or n < len(self.path.ids) // 2:
            if best is not self.path:
                self.parked = [p for p in self.parked if p is not best]
            if self.path.ids:
                self._park()
            if best is self.path:
                # The parked object keeps this path. Continue on a copy that shares its state tensors.
                best = TokenPath(list(best.ids), dict(best.states), set(best.prompt_ends))
            else:
                if best.kv is not None:
                    self.runner.attention_kv[:, :n].copy_(best.kv[:, :n], non_blocking=True)
                best.kv = None
            self.path = best
        self.path.truncate(n)
        if n == 0:
            self.runner.reset_state()
        elif self.recurrent:
            for dst, src in zip(self.runner.recurrent_state(), self.path.states[n]):
                dst.copy_(src, non_blocking=True)
        return n

    def clear(self) -> None:
        """Forget every conversation, so that the next request starts from empty caches."""
        self.path = TokenPath()
        self.parked = []

    # -- generation -----------------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        prompt: Sequence[int],
        max_new_tokens: int,
        sampling: SamplingParams,
        cancel: Optional[Event] = None,
        prefill: Optional[Callable[[int, int, Callable[[int], bool]], Optional[torch.Tensor]]] = None,
        reply_start: Optional[int] = None,
    ) -> Iterator[Tuple[List[int], Dict[str, object]]]:
        """Yield ([token], stats) for each sampled token. The caches match `path` at every yield.

        `prefill(start, end, on_chunk)` computes `prompt[start:end]` when token ids alone do not determine it.
        `prompt` then carries a negative id, unique to the content, in place of each such token.

        `reply_start` is where the chat template opened the reply. The next turn may write that part in
        another way, for example without the thinking, so the state is also kept there.
        """
        r = self.runner
        t0 = time.perf_counter()
        prompt = [int(t) for t in prompt]
        try:
            reused = self._resume(prompt)

            def on_chunk(end: int) -> bool:
                self.path.ids = prompt[:end]
                self._save(prompt_end=end in ends)
                return cancel is None or not cancel.is_set()

            ends = [len(prompt)]
            if self.recurrent and reply_start is not None and reused < reply_start < len(prompt):
                ends.insert(0, reply_start)
            start = reused
            for end in ends:
                if prefill is not None:
                    logits = prefill(start, end, on_chunk)
                else:
                    logits = r.prefill(prompt[start:end], pos0=start, on_chunk=on_chunk)
                if logits is None:
                    return
                if len(self.path.ids) < end:  # a single-token prefill has no chunk
                    on_chunk(end)
                start = end
        except BaseException:
            # The caches may hold a partial chunk.
            self.path = TokenPath()
            raise
        gen = make_generator(logits.device, sampling.seed)
        counts: Dict[int, int] = {}
        if sampling.has_penalties:
            for t in (t for t in prompt if t >= 0):
                counts[t] = counts.get(t, 0) + 1
        prefill_ms = 0.0
        t1 = t0
        n_new = 0
        while n_new < max_new_tokens and not (cancel is not None and cancel.is_set()):
            tok = sample_token(logits.reshape(-1, logits.shape[-1])[-1], sampling, counts, gen)
            n_new += 1
            now = time.perf_counter()
            if n_new == 1:
                prefill_ms, t1 = (now - t0) * 1000.0, now
            decode_s = now - t1
            stats = {
                "prefill_ms": round(prefill_ms, 1),
                "prefix_cached_tokens": reused,
                "decode_s": decode_s,
                "steps": n_new,
                "decode_tok_s": round((n_new - 1) / decode_s, 1) if n_new > 1 else 0.0,
                "n_generated": n_new,
                "backend": r.decode_backend,
            }
            pos = len(self.path.ids)
            stop = tok in self.eos_ids or n_new == max_new_tokens or pos >= r.max_seq_len
            if pos < r.max_seq_len:
                # The step runs while the caller streams `tok`. The last token enters the caches too,
                # because the next turn's prompt contains it.
                logits = r.decode_step(tok, pos)
                self.path.ids.append(tok)
                if sampling.has_penalties:
                    counts[tok] = counts.get(tok, 0) + 1
            if stop:
                self._save()
            yield [tok], stats
            if stop:
                return
