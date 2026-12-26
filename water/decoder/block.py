"""The decoder captured as a CUDA graph for a fixed number of tokens: one step, the check of a drafted block, or a step of several requests."""
from __future__ import annotations

import time
import functools
from typing import Callable, List, Optional, Sequence, Tuple, TypeVar

import torch

from water.decoder.caches import LaneRows, PackedCache
from water.decoder.parts import Drafted, Span, Workspace
from water.kv.kv_cache import SlotKVCache

T = TypeVar("T")


def capture(body: Callable[[], T], device: torch.device, runs: int = 3) -> Tuple[torch.cuda.CUDAGraph, T]:
    """The graph of `body` and what it returned. It first runs on a side stream, so that its kernels are compiled."""
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(runs):
            body()
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = body()
    torch.cuda.synchronize(device)
    return graph, out


class TokenGraph:
    """`n` tokens after the cached ones. With `drafted`, each token sees the cache and the tokens its mask names."""

    def __init__(self, decoder, n: int, drafted: bool = False, taps: Sequence[int] = ()) -> None:
        dev = decoder.device
        self.decoder, self.n, self.taps = decoder, n, list(taps)
        self._order = torch.arange(n, device=dev, dtype=torch.int32)
        self._rows = self._order.clone()
        self._causal = torch.ones((n, n), device=dev, dtype=torch.uint8).tril()
        # A packed cache takes the new keys apart from the old ones, which needs a mask even for one token.
        self._packed = [m.cache for m in decoder.mixers if isinstance(getattr(m, "cache", None), PackedCache)]
        # Recurrent layers read tokens in order, so their blocks are chains and need no mask. The accepted tokens
        # of a block wait in one of two sets of buffers while the next block fills the other, with a graph for each.
        self._recurrent = decoder.kv is None and bool(decoder.recurrent_state())
        chained = drafted and self._recurrent
        self._accepted = torch.zeros(1, device=dev, dtype=torch.int32) if chained else None
        self._phases = 2 if chained else 1
        self._phase = 0
        masked = (drafted and not chained) or bool(self._packed)
        self._angles = self._order.clone() if drafted and not chained else None
        self._mask = self._causal.clone() if masked else None
        self._host = torch.zeros((1, n), dtype=torch.long, pin_memory=dev.type == "cuda")
        self._embed = decoder.layout.embed
        self._input = self._embed.rows(self._host) if self._embed.in_host_memory else torch.zeros((1, n), device=dev, dtype=torch.long)
        self._ws = Workspace(dev, n)
        self._memory = {i: torch.zeros((n, m.width), device=dev, dtype=decoder.dtype) for i, m in decoder.memories.items()}
        self._graphs = []
        self.logits = self.best = self.features = None

    def body(self, phase: int) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        embeds = self._embed.finish(self._input) if self._embed.in_host_memory else self._embed(self._input)
        draft = None if self._accepted is None else Drafted(self._accepted, phase)
        span = Span(self._rows, self._ws, self._angles, self._mask, taps=dict.fromkeys(self.taps), memory=self._memory, draft=draft)
        logits = self.decoder.layout.lm_head(self.decoder.forward(embeds, span))[0]
        return logits, logits.argmax(dim=-1), torch.cat([span.taps[i] for i in self.taps], dim=-1) if self.taps else None

    @torch.no_grad()
    def capture(self) -> None:
        """Leaves the caches with the tokens of the capture in them."""
        self._graphs = [capture(functools.partial(self.body, phase), self.decoder.device) for phase in range(self._phases)]

    @torch.no_grad()
    def run(self, ids: List[int], start: int, depths: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None,
            pending: Sequence[int] = ()) -> torch.Tensor:
        """Logits `(n, V)` of `ids` in the rows from `start` on. The next run overwrites them.

        A tree gives the `depths` of its tokens, which count from `start`, and a `mask` of each token's ancestors.
        `pending` are the accepted tokens of the last block, which recurrent state has yet to read.
        """
        if self._accepted is not None:
            if mask is not None:
                raise ValueError("a model with recurrent state checks chains of drafted tokens, not trees")
            self.decoder.advance(pending)
            self._accepted.fill_(len(pending))
            self._phase = 1 - self._phase
        for i, rows in self.decoder.recall(ids).items():
            self._memory[i].copy_(rows)
        self._host[0] = torch.tensor(ids)
        if self._embed.in_host_memory:
            self._input.copy_(self._embed.rows(self._host))
        else:
            self._input.copy_(self._host)  # waits, because the next run writes to the same host memory
        torch.add(self._order, start, out=self._rows)
        if self._angles is not None:
            torch.add(self._order if depths is None else depths, start, out=self._angles)
            self._mask.copy_(self._causal if mask is None else mask)
        if self._packed:
            self.decoder.kv.publish()
            for cache in self._packed:
                cache.set_pending(self.n)
        graph, (self.logits, self.best, self.features) = self._graphs[self._phase]
        graph.replay()
        if self._accepted is None:
            self.decoder.advance(ids)
        return self.logits

    def benchmark(self, steps: int, warm_up: int) -> Tuple[float, float]:
        """`(steps per second, milliseconds per step)` without reading the results."""
        for i in range(warm_up):
            self.run([1] * self.n, i * self.n)
        torch.cuda.synchronize(self.decoder.device)
        t = time.perf_counter()
        for i in range(warm_up, warm_up + steps):
            torch.add(self._order, i * self.n, out=self._rows)
            self._graphs[0][0].replay()
        torch.cuda.synchronize(self.decoder.device)
        t = time.perf_counter() - t
        return steps / t, t / steps * 1000.0


class BatchGraph:
    """The next token of each of several requests. Launching a batch one kernel at a time keeps the GPU waiting for the host.

    The graph holds the addresses of the slots' buffers, so it serves these slots until one of them has to grow.
    """

    @torch.no_grad()
    def __init__(self, decoder, slots: Sequence[SlotKVCache], ids: Sequence[int]) -> None:
        dev, n = decoder.device, len(slots)
        self.slots, self.capacities = list(slots), [slot.make_room(1) for slot in slots]
        self._decoder, self._embed = decoder, decoder.layout.embed
        pin = dev.type == "cuda"
        self._host = torch.zeros((1, n), dtype=torch.long, pin_memory=pin)
        self._host_rows = torch.zeros((n, 4), dtype=torch.int32, pin_memory=pin)
        self._starts = torch.zeros((n, 4), device=dev, dtype=torch.int32)
        self._rows = torch.zeros(n, device=dev, dtype=torch.int32)
        self._input = self._embed.rows(self._host) if self._embed.in_host_memory else torch.zeros((1, n), device=dev, dtype=torch.long)
        self._ws = Workspace(dev, n)
        self._caches = {i: LaneRows(i, slots, self._starts) for i in range(len(decoder.mixers))}
        self._write_inputs(ids)  # the run that compiles the kernels computes this step, and the next one writes the same rows again
        self._graph, self._logits = capture(self._body, dev, runs=1)

    def serves(self, slots: Sequence[SlotKVCache]) -> bool:
        """Whether these are the captured slots, in place. Grows them where the next token needs it."""
        return len(slots) == len(self.slots) and all(a is b for a, b in zip(slots, self.slots)) and [s.make_room(1) for s in slots] == self.capacities

    def _body(self) -> torch.Tensor:
        embeds = self._embed.finish(self._input) if self._embed.in_host_memory else self._embed(self._input)
        return self._decoder.layout.lm_head(self._decoder.forward(embeds, Span(self._rows, self._ws, caches=self._caches)))[0]

    def _write_inputs(self, ids: Sequence[int]) -> None:
        self._host[0] = torch.tensor(ids)
        self._host_rows[:] = torch.tensor([slot.seq_len for slot in self.slots], dtype=torch.int32)[:, None]
        self._input.copy_(self._embed.rows(self._host) if self._embed.in_host_memory else self._host)
        self._starts.copy_(self._host_rows)  # these copies wait, because the next step writes to the same host memory
        self._rows.copy_(self._starts[:, 0])

    @torch.no_grad()
    def run(self, ids: Sequence[int]) -> torch.Tensor:
        """Append one token to each slot. Logits `(slots, V)`, which the next run overwrites."""
        self._write_inputs(ids)
        self._graph.replay()
        for slot in self.slots:
            slot.seq_len += 1
        return self._logits
