"""Prefix reuse and sampled generation on a runner's caches, with or without drafts.

The attention cache is indexed by position, so its rows below any point stay valid. Recurrent state
cannot be cut back, so a path of tokens carries CPU copies of it at some positions, and a request resumes
from the deepest copy inside the prefix it shares with the path. Caches without recurrent state resume
from any position, or from the last `slack` ones when they keep part of their rows in rings.

A runner provides `caches` (see `RunnerCaches`), `prefill`, `decode_step`, `max_seq_len`, `decode_backend` and
`pending`, the accepted tokens that its recurrent state has yet to read. To use a drafter it also provides
`enable_drafts`, `check` and `accept`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import Event
from typing import Any, Callable, Collection, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import torch

from water.runtime.sampling import SamplingParams, make_generator, sample_token

State = Tuple[torch.Tensor, ...]
Prefill = Callable[[int, int, Callable[[int], bool]], Optional[torch.Tensor]]


def host_available_bytes() -> int:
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
    kv: Any = None  # CPU copy of the attention rows while parked
    kv_bytes: int = 0
    draft: Any = None  # CPU copy of what the drafter has read, while parked

    def reusable(self, prompt: Sequence[int], slack: Optional[int] = 0) -> int:
        """Deepest resumable position that leaves at least one prompt token to compute."""
        limit = min(common_prefix(self.ids, prompt), len(prompt) - 1)
        if slack is None or (slack and len(self.ids) - limit <= slack):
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


class RunnerCaches:
    """The caches of a runner with `attention_rows` (tensors with positions in dimension 1) and `recurrent_state`."""

    def __init__(self, runner) -> None:
        self.runner = runner
        self.slack = 0 if runner.recurrent_state() else None

    def state(self) -> State:
        return self.runner.recurrent_state()

    def rows_bytes(self, n: int) -> int:
        return n * sum(t[:, 0].nbytes for t in self.runner.attention_rows)

    def copy_rows(self, n: int) -> State:
        return tuple(_host_copy(t[:, :n]) for t in self.runner.attention_rows)

    def load_rows(self, rows: State, n: int) -> None:
        for dst, src in zip(self.runner.attention_rows, rows):
            dst[:, :n].copy_(src[:, :n], non_blocking=True)

    def cut(self, n: int, state: Optional[State]) -> int:
        """Keep the first `n` tokens, with the recurrent `state` there. Returns how many are kept."""
        if n == 0:
            self.runner.reset_state()
        elif state is not None:
            for dst, src in zip(self.state(), state):
                dst.copy_(src, non_blocking=True)
        self.runner.pending = []
        return n


class PrefixSession:
    """Owns the runner caches: one active path on the GPU and other conversations parked in host RAM."""

    def __init__(self, runner, eos_ids: Collection[int], drafter=None) -> None:
        self.runner, self.caches, self.drafter = runner, runner.caches, drafter
        self.recurrent = self.caches.slack == 0
        self.eos_ids = set(int(t) for t in eos_ids)
        self.path = TokenPath()
        self.parked: List[TokenPath] = []  # least recently used first
        if drafter is not None:
            runner.enable_drafts(drafter)

    # -- state copies ---------------------------------------------------------------------------
    def _state_bytes(self) -> int:
        return sum(t.nbytes for t in self.caches.state()) if self.recurrent else 0

    def _save(self, prompt_end: bool = False) -> None:
        if not self.recurrent:
            return
        n = len(self.path.ids) - len(self.runner.pending)
        if n not in self.path.states:
            self.path.states[n] = tuple(_host_copy(t) for t in self.caches.state())
        if prompt_end:
            self.path.prompt_ends.add(n)
        # State copies may take an eighth of the RAM the host can still give.
        have = len(self.path.states) * self._state_bytes()
        self.path.thin(max(2, (host_available_bytes() + have) // 8 // self._state_bytes()))

    def _park(self) -> None:
        """Keep the active path in host RAM. Parked paths together take at most a quarter of what is available."""
        path, n, state_b = self.path, len(self.path.ids), self._state_bytes()
        rows_b = self.caches.rows_bytes(n) + (self.drafter.nbytes if self.drafter is not None else 0)
        need = rows_b + len(path.states) * state_b
        held = [p.kv_bytes + len(p.states) * state_b for p in self.parked]
        limit = (host_available_bytes() + sum(held)) // 4
        while held and sum(held) + need > limit:
            held.pop(0)
            self.parked.pop(0)
        if need <= limit:
            path.kv, path.kv_bytes = self.caches.copy_rows(n), rows_b
            path.draft = self.drafter.save() if self.drafter is not None else None
            self.parked.append(path)

    def _resume(self, prompt: Sequence[int]) -> int:
        """Make the caches hold the longest reusable prefix of `prompt` and return its length."""
        slack = self.caches.slack
        best = self.path
        n = best.reusable(prompt, slack)
        for cand in self.parked:
            m = cand.reusable(prompt, slack)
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
                self.caches.load_rows(best.kv, n)
                if self.drafter is not None:
                    self.drafter.load(best.draft)
                best.kv, best.kv_bytes, best.draft = None, 0, None
            self.path = best
        n = self.caches.cut(n, self.path.states.get(n))
        self.path.truncate(n)
        if self.drafter is not None:
            self.drafter.cut(n) if n else self.drafter.forget()
        return n

    def clear(self) -> None:
        """Forget every conversation, so that the next request starts from empty caches."""
        self.path = TokenPath()
        self.parked = []

    # -- generation -----------------------------------------------------------------------------
    def _read(self, prompt: List[int], prefill: Optional[Prefill], cancel: Optional[Event], reply_start: Optional[int]):
        """Bring the caches to the end of `prompt`: `(tokens reused, last logits)`, or None for the logits if cancelled."""
        try:
            reused = self._resume(prompt)
            ends = [len(prompt)]
            if self.recurrent and reply_start is not None and reused < reply_start < len(prompt):
                ends.insert(0, reply_start)

            def on_chunk(end: int) -> bool:
                self.path.ids = prompt[:end]
                self._save(prompt_end=end in ends)
                return cancel is None or not cancel.is_set()

            start, logits = reused, None
            for end in ends:
                if prefill is not None:
                    logits = prefill(start, end, on_chunk)
                else:
                    logits = self.runner.prefill(prompt[start:end], pos0=start, on_chunk=on_chunk)
                if logits is None:
                    break
                if len(self.path.ids) < end:  # a single-token prefill has no chunk
                    on_chunk(end)
                start = end
            return reused, logits
        except BaseException:
            self.path = TokenPath()  # the caches may hold a partial chunk
            raise

    @torch.no_grad()
    def hold(self, ids: Sequence[int]) -> int:
        """Make the caches hold `ids` without generating, and return how many tokens they hold."""
        self._read([int(t) for t in ids], None, None, None)
        return len(self.path.ids)

    @torch.no_grad()
    def generate(
        self,
        prompt: Sequence[int],
        max_new_tokens: int,
        sampling: SamplingParams,
        cancel: Optional[Event] = None,
        prefill: Optional[Prefill] = None,
        reply_start: Optional[int] = None,
    ) -> Iterator[Tuple[List[int], Dict[str, object]]]:
        """Yield (new tokens, stats) after each step. The caches match `path` at every yield.

        `prefill(start, end, on_chunk)` computes `prompt[start:end]` when token ids alone do not determine it.
        `prompt` then carries a negative id, unique to the content, in place of each such token.

        `reply_start` is where the chat template opened the reply. The next turn may write that part in
        another way, for example without the thinking, so the state is also kept there.
        """
        t0 = time.perf_counter()
        prompt = [int(t) for t in prompt]
        reused, logits = self._read(prompt, prefill, cancel, reply_start)
        if logits is None:
            return
        generator = make_generator(logits.device, sampling.seed)
        counts: Optional[Dict[int, int]] = None
        if sampling.has_penalties:
            counts = {}
            for t in (t for t in prompt if t >= 0):
                counts[t] = counts.get(t, 0) + 1
        first = sample_token(logits.reshape(-1, logits.shape[-1])[-1], sampling, counts, generator)
        t1 = time.perf_counter()
        steps = self._drafted if self.drafter is not None else self._single
        made, accepted, passes = 0, 0, -1  # the first token needs no step
        for tokens, kept in steps(first, max_new_tokens, sampling, counts, generator, cancel):
            made, accepted, passes = made + len(tokens), accepted + kept, passes + 1
            decode_s = time.perf_counter() - t1
            yield tokens, {
                "prefill_ms": round((t1 - t0) * 1000.0, 1),
                "prefix_cached_tokens": reused,
                "decode_s": decode_s,
                "decode_tok_s": round((made - 1) / decode_s, 1) if made > 1 else 0.0,
                "steps": passes,
                "n_generated": made,
                "accepted_drafts": accepted,
                "backend": self.runner.decode_backend,
            }

    def _single(self, token: int, limit: int, sampling: SamplingParams, counts, generator, cancel) -> Iterator[Tuple[List[int], int]]:
        """One token per step. The step for the next one runs while the caller streams this one."""
        r, made = self.runner, 0
        while made < limit and not (cancel is not None and cancel.is_set()):
            made += 1
            pos = len(self.path.ids)
            stop = token in self.eos_ids or made == limit or pos >= r.max_seq_len
            logits = None
            if pos < r.max_seq_len:
                # The last token enters the caches too, because the next turn's prompt contains it.
                logits = r.decode_step(token, pos)
                self.path.ids.append(token)
                if counts is not None:
                    counts[token] = counts.get(token, 0) + 1
            if stop:
                self._save()
            yield [token], 0
            if stop:
                return
            token = sample_token(logits.reshape(-1, logits.shape[-1])[-1], sampling, counts, generator)

    def _drafted(self, token: int, limit: int, sampling: SamplingParams, counts, generator, cancel) -> Iterator[Tuple[List[int], int]]:
        """Check a block of guesses per step and keep those the model agrees with."""
        r, made, out, kept = self.runner, 0, [token], 0
        while True:
            ends = next((i + 1 for i, t in enumerate(out) if t in self.eos_ids), None)
            out = out[: min(limit - made, ends or len(out))]
            made += len(out)
            pos = len(self.path.ids)
            stop = ends is not None or made >= limit or pos + self.drafter.width > r.max_seq_len
            if stop:
                self._save()
            yield out, kept
            if stop or (cancel is not None and cancel.is_set()):
                return
            if counts is not None:
                counts[token] = counts.get(token, 0) + 1
            draft = self.drafter.propose(token)
            best, logits, features = r.check(draft, pos)
            nodes, token = draft.accepted(best, logits, sampling, counts, generator)
            tokens = [draft.tokens[i] for i in nodes]
            r.accept(pos, nodes, tokens)
            self.path.ids.extend(tokens)
            self.drafter.ingest(pos, features[:, : len(nodes)] if nodes == list(range(len(nodes))) else features[:, nodes])
            if counts is not None:
                for t in tokens[1:]:
                    counts[t] = counts.get(t, 0) + 1
            out, kept = [*tokens[1:], token], len(nodes) - 1
