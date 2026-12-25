"""Speculative text generation on `MetalMuse`: prefix reuse, tree-verified drafts and sampling.

Each round guesses up to 15 tokens, runs them through the model at once, and keeps the longest path the model itself
would have chosen, plus one token. The guesses come from the DFlash-2 drafter, or from the text so far when its end
repeats an earlier passage, as it does when code is edited.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Collection, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from water.runtime.draft_tree import best_first_tree
from water.metal.dflash import MetalDFlash
from water.metal.muse import Batch, MetalMuse
from water.metal.muse_state import StateStore
from water.metal.session import Sampling, Stats, sample
from water.targets.metal import MetalBackend



@dataclass
class MuseStats(Stats):
    rounds: Counter = field(default_factory=Counter)  # source of the guess -> rounds
    accepted: Counter = field(default_factory=Counter)  # source of the guess -> guessed tokens kept
    restored_tokens: int = 0  # part of `reused_tokens` that came from disk
    first_token_seconds: float = 0.0


class KeepLoaded:
    """Keeps the model in memory until it was idle for `idle_seconds`. macOS otherwise swaps it out during any pause,
    and the next request waits for the disk."""

    REFRESH_SECONDS = 0.5  # macOS lets go about a second after the last request

    def __init__(self, be: MetalBackend, idle_seconds: float) -> None:
        self._be, self._idle, self._used = be, idle_seconds, time.monotonic()
        self._wake, self._lock, self._held = threading.Event(), threading.Lock(), False
        threading.Thread(target=self._run, daemon=True).start()

    def touch(self) -> None:
        with self._lock:
            self._used = time.monotonic()
            if not self._held:
                self._be.hold()
                self._held = True
        self._wake.set()

    def _run(self) -> None:
        while True:
            self._wake.wait()
            time.sleep(self.REFRESH_SECONDS)
            with self._lock:
                if time.monotonic() - self._used < self._idle:
                    self._be.refresh()
                else:
                    self._be.unhold()
                    self._held = False
                    self._wake.clear()


class CopyGuess:
    """Continues the text from the latest place where its last `match` tokens occurred before."""

    def __init__(self, match: int) -> None:
        self.match = match
        self.text: List[int] = []
        self._ends: Dict[Tuple[int, ...], int] = {}

    def sync(self, text: Sequence[int]) -> None:
        """Take `text` as the current text. Only what differs from the last call is indexed again."""
        same = next((i for i, (a, b) in enumerate(zip(text, self.text)) if a != b), min(len(text), len(self.text)))
        if same < len(self.text):
            self.text, self._ends, same = [], {}, 0
        self.extend(text[same:])

    def extend(self, tokens: Sequence[int]) -> None:
        for token in tokens:
            if len(self.text) >= self.match:  # indexed one token late, so a lookup never finds the end itself
                self._ends[tuple(self.text[-self.match:])] = len(self.text)
            self.text.append(token)

    def guess(self, count: int) -> List[int]:
        at = self._ends.get(tuple(self.text[-self.match:])) if len(self.text) >= self.match else None
        return [] if at is None else self.text[at:at + count]


class MuseSession:
    """One live conversation, plus the saved states of others in `store`."""

    def __init__(self, model: MetalMuse, drafter: Optional[MetalDFlash], store: Optional[StateStore], stop_tokens: Collection[int],
                 *, copy_match: int, seed: int, idle_seconds: float = 0.0) -> None:
        """`copy_match` tokens must repeat before the text is copied; 0 turns copying off. The model stays in memory for
        `idle_seconds` after the last request."""
        self.model, self.drafter, self.store, self.stop_tokens = model, drafter, store, frozenset(stop_tokens)
        self._rng = np.random.default_rng(seed)
        self._cached: List[int] = []  # tokens whose rows are in the cache
        self._copy = CopyGuess(copy_match) if copy_match else None
        self.stats = MuseStats()
        self._loaded = KeepLoaded(model.be, idle_seconds) if idle_seconds else None
        if self._loaded:
            self._loaded.touch()
        self._seconds = {id(b): self._time(b) for b in (model.check, model.prompt)}
        model.rewind(0)

    def _time(self, batch: Batch) -> float:
        for _ in range(2):  # the first run also brings the weights into GPU memory
            self.model.run(batch, [0] * batch.tokens, 0)
        return self.model.be.last_gpu_seconds

    # -- prompt ------------------------------------------------------------------------------------
    def _feed(self, tokens: Sequence[int], cancelled: Callable[[], bool]) -> None:
        """Put `tokens` in the cache after `_cached`, in whichever batches take less time."""
        m, at = self.model, 0
        while at < len(tokens) and not cancelled():
            left = len(tokens) - at
            checks = -(-min(left, m.prompt.tokens) // m.check.tokens)
            batch = m.check if checks * self._seconds[id(m.check)] < self._seconds[id(m.prompt)] else m.prompt
            part = list(tokens[at:at + batch.tokens])
            if self._loaded:
                self._loaded.touch()
            m.run(batch, part, len(self._cached))
            if self.drafter is not None:
                self.drafter.ingest(batch, len(self._cached), range(len(part)))
            self._cached += part
            at += len(part)

    def _prepare(self, prompt: List[int], checkpoints: Sequence[int], cancelled: Callable[[], bool]) -> None:
        """Bring the cache to prompt[:-1] from the live cache, a saved state, or nothing."""
        m, end = self.model, len(prompt) - 1
        shared = next((i for i, (a, b) in enumerate(zip(prompt, self._cached)) if a != b), min(end, len(self._cached)))
        shared = min(shared, end)
        live = shared if m.can_continue_at(shared) else 0
        saved, kept = self.store.longest(prompt, end) if self.store else (None, 0)
        if self.store and len(self._cached) - live > m.prompt.tokens:
            self.store.save(self._cached)  # it may come back, and reading these tokens again takes longer than saving
            saved, kept = self.store.longest(prompt, end)  # saving may have dropped an old state
        if kept > live:
            self._cached = []  # nothing is valid if the load fails
            m.rewind(0)
            self._cached, live = self.store.load(saved), kept
            self.stats.restored_tokens = kept
        m.rewind(live)
        self._cached = self._cached[:live]
        self.stats.reused_tokens = len(self._cached)
        stops = {c for c in checkpoints if live < c < end}
        if self.store:  # what two conversations share, a third may share too
            fork = self.store.fork(prompt, end)
            stops |= {fork} if live + m.prompt.tokens < fork < end else set()
        for stop in sorted(stops) if self.store else ():
            self._feed(prompt[len(self._cached):stop], cancelled)
            if not cancelled():
                self.store.save(self._cached)
        self._feed(prompt[len(self._cached):end], cancelled)

    # -- generation --------------------------------------------------------------------------------
    def _choose(self, batch: Batch, row: int, how: Sampling) -> int:
        if how.temperature == 0:
            return int(self.model.top3(batch)[row, 0])
        return sample(self.model.softcap(self.model.raw_logits(batch, row)), how, self._rng)

    def _guess(self, token: int, base: int) -> Tuple[str, Batch, List[int], Sequence[int]]:
        """(source, batch, tokens with `token` first, parents)."""
        m = self.model
        copied = self._copy.guess(m.check.tokens - 1) if self._copy else []
        if copied:
            return "copy", m.check, [token] + copied, range(-1, len(copied))
        if self.drafter is None:
            return "none", m.check, [token], (-1,)
        ids, scores = self.drafter.draft(token, base)
        return "drafter", m.tree, *best_first_tree(token, ids[1:], scores[1:], m.tree.tokens)

    def _generate(self, token: int, how: Sampling) -> Iterator[List[int]]:
        """New tokens, a round at a time. The cache then holds everything but the last one."""
        m = self.model
        while True:
            base = len(self._cached)
            source, batch, tokens, parents = self._guess(token, base)
            if batch is m.tree:
                m.run_tree(tokens, base, parents)
            else:
                m.run(batch, tokens, base)
            path, new = [0], [self._choose(batch, 0, how)]
            while True:
                child = next((i for i in range(path[-1] + 1, len(tokens)) if parents[i] == path[-1] and tokens[i] == new[-1]), None)
                if child is None:
                    break
                path.append(child)
                new.append(self._choose(batch, child, how))
            if batch is m.tree:
                m.keep_path(path)
            if self.drafter is not None:
                self.drafter.ingest(batch, base, path)
            self._cached += [tokens[i] for i in path]
            self.stats.rounds[source] += 1
            self.stats.accepted[source] += len(path) - 1
            if self._copy:
                self._copy.extend(new)
            token = new[-1]
            yield new

    def forget(self) -> None:
        """Drop the live cache, so that the next prompt is read from the start or from a saved state."""
        self._cached = []

    def complete(self, prompt: Sequence[int], max_new_tokens: int, how: Sampling, checkpoints: Sequence[int] = (),
                 cancelled: Callable[[], bool] = lambda: False) -> Iterator[int]:
        """Yield new tokens until a stop token (not yielded), `max_new_tokens`, the end of the context, or `cancelled()`.

        The cache is saved to disk at prompt lengths `checkpoints`, for later prompts that share only that much.
        """
        prompt, room = list(prompt), self.model.context - len(prompt) + 1
        if not prompt or room <= 0:
            raise ValueError(f"a prompt of {len(prompt)} tokens does not fit the {self.model.context}-token context")
        if any(not 0 <= t < self.model.cfg["vocab_size"] for t in prompt):
            raise ValueError("prompt token outside the vocabulary")
        self.stats = stats = MuseStats(prompt_tokens=len(prompt))
        start = time.perf_counter()
        self._prepare(prompt, checkpoints, cancelled)
        stats.prefill_seconds = time.perf_counter() - start
        if cancelled():
            stats.finish = "cancelled"
            return
        if self._copy:
            self._copy.sync(prompt)
        limit = min(max_new_tokens, room)
        stats.finish = "context" if room < max_new_tokens else "length"
        for new in self._generate(prompt[-1], how):
            now = time.perf_counter() - start
            stats.first_token_seconds = stats.first_token_seconds or now
            stats.decode_seconds = now - stats.prefill_seconds
            if self._loaded:
                self._loaded.touch()
            for token in new:
                if stats.new_tokens == limit:
                    return
                stats.new_tokens += 1
                if token in self.stop_tokens:
                    stats.finish = "stop"
                    return
                yield token
            if cancelled():
                stats.finish = "cancelled"
                return
            if stats.new_tokens == limit:
                return
