"""Text generation on a `MetalDecoder`: prefix reuse, sampling, stop tokens and streamed text."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Callable, Collection, Iterator, List, Sequence

import numpy as np

from water.metal_decoder import MetalDecoder

GREEDY_BURST = 8  # greedy tokens per host round trip; the GPU feeds itself between them
TOP_P_CANDIDATES = 1024  # sorted first, then eight times as many until they hold enough mass


@dataclass(frozen=True)
class Sampling:
    """Temperature 0 is greedy. `top_k` (0: off) keeps the k most likely tokens; then `top_p` keeps the smallest set of
    most likely tokens with at least that mass."""

    temperature: float
    top_p: float
    top_k: int = 0

    def __post_init__(self) -> None:
        if self.temperature < 0 or not 0 < self.top_p <= 1 or self.top_k < 0:
            raise ValueError(f"{self}: needs temperature >= 0, 0 < top_p <= 1 and top_k >= 0")


@dataclass
class Stats:
    prompt_tokens: int = 0
    reused_tokens: int = 0
    prefill_seconds: float = 0.0
    new_tokens: int = 0
    decode_seconds: float = 0.0
    finish: str = field(default="")  # "stop", "length" or "context"


def sample(logits: np.ndarray, how: Sampling, rng: np.random.Generator) -> int:
    if how.temperature == 0:
        return int(logits.argmax())
    if 0 < how.top_k < logits.size:
        top = np.argpartition(logits, logits.size - how.top_k)[logits.size - how.top_k:]
        return int(top[sample(logits[top], replace(how, top_k=0), rng)])
    p = np.exp((logits - logits.max()) / np.float32(how.temperature))
    total = float(p.sum(dtype=np.float64))
    if how.top_p == 1:
        cdf = np.cumsum(p, dtype=np.float64)
        return min(int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right")), p.size - 1)
    k = min(TOP_P_CANDIDATES, p.size)
    while True:
        top = np.argpartition(p, p.size - k)[p.size - k:]
        if k == p.size or p[top].sum(dtype=np.float64) >= how.top_p * total:
            break
        k = min(8 * k, p.size)
    top = top[np.argsort(-p[top], kind="stable")]
    cdf = np.cumsum(p[top], dtype=np.float64)
    keep = min(int(np.searchsorted(cdf, how.top_p * total)) + 1, top.size)
    return int(top[min(int(np.searchsorted(cdf[:keep], rng.random() * cdf[keep - 1], side="right")), keep - 1)])


class MetalSession:
    """One conversation. The cache keeps every token it has seen, so a longer prompt costs only its new part."""

    def __init__(self, decoder: MetalDecoder, stop_tokens: Collection[int], seed: int) -> None:
        self.decoder, self.stop_tokens = decoder, frozenset(stop_tokens)
        self._rng = np.random.default_rng(seed)
        self._cached: List[int] = []
        self.stats = Stats()

    def _generate(self, prompt: List[int], limit: int, how: Sampling) -> Iterator[int]:
        """New tokens, before any stop handling. Every token fed to the model is recorded in `_cached`."""
        token, pos = prompt[-1], len(prompt) - 1
        while limit > 0:
            if how.temperature == 0:
                burst = self.decoder.generate(token, pos, min(GREEDY_BURST, limit))
            else:
                burst = [sample(self.decoder.step(token, pos), how, self._rng)]
            for new in burst:
                self._cached.append(token)
                token, pos, limit = new, pos + 1, limit - 1
                yield new

    def complete(self, prompt: Sequence[int], max_new_tokens: int, how: Sampling) -> Iterator[int]:
        """Yield new tokens until a stop token (not yielded), `max_new_tokens`, or the end of the context."""
        prompt, room = list(prompt), self.decoder.cap - len(prompt) + 1
        if not prompt or room <= 0:
            raise ValueError(f"a prompt of {len(prompt)} tokens does not fit the {self.decoder.cap}-token context")
        if any(not 0 <= t < self.decoder.cfg["vocab_size"] for t in prompt):
            raise ValueError("prompt token outside the vocabulary")
        shared = next((i for i, (a, b) in enumerate(zip(prompt, self._cached)) if a != b), min(len(prompt), len(self._cached)))
        shared = min(shared, len(prompt) - 1)  # the last token is decoded again for its logits
        self.stats = stats = Stats(prompt_tokens=len(prompt), reused_tokens=shared)
        start = time.perf_counter()
        self._cached = self._cached[:shared]
        self.decoder.prefill(prompt[shared:-1], shared)
        self._cached += prompt[shared:-1]
        stats.prefill_seconds = time.perf_counter() - start
        stats.finish = "context" if room < max_new_tokens else "length"
        start = time.perf_counter()
        for token in self._generate(prompt, min(max_new_tokens, room), how):
            stats.new_tokens += 1
            stats.decode_seconds = time.perf_counter() - start
            if token in self.stop_tokens:
                stats.finish = "stop"
                return
            yield token


def stream_text(tokens: Iterator[int], decode: Callable[[List[int]], str]) -> Iterator[str]:
    """Text pieces of a token stream. A character split over several tokens is held back until it is complete."""
    pending: List[int] = []
    shown = ""
    for token in tokens:
        pending.append(token)
        text = decode(pending)
        if text.endswith("\ufffd"):
            continue
        yield text[len(shown):]
        shown = text
        if text.endswith("\n"):  # keep the re-decoded window short
            pending, shown = [], ""
    if pending:
        yield decode(pending)[len(shown):]
