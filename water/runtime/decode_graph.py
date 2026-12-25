"""Capture and replay of a one-token decode step as a CUDA graph."""

from __future__ import annotations

import time
from typing import Callable, Optional, Tuple

import torch


class DecodeBuffers:
    """The inputs of a captured step: its token `(1, 1)` and its position `(1,)`."""

    def __init__(self, device: torch.device) -> None:
        self.tok_buf = torch.zeros((1, 1), device=device, dtype=torch.long)
        self.pos0_i32 = torch.zeros((1,), device=device, dtype=torch.int32)

    def set_step(self, token_id: int, pos: int) -> None:
        self.tok_buf.fill_(token_id)
        self.pos0_i32.fill_(pos)


class CUDAGraphRunner:
    """Warmup, capture, replay, and benchmark a single-token decode callable."""

    def __init__(
        self,
        device: torch.device,
        buffers: Optional[DecodeBuffers] = None,
    ) -> None:
        self.device = device
        self.buffers = buffers if buffers is not None else DecodeBuffers(device)
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._logits_buf: Optional[torch.Tensor] = None

    @property
    def is_captured(self) -> bool:
        return self._graph is not None

    def clear(self) -> None:
        self._graph = None
        self._logits_buf = None

    @torch.no_grad()
    def capture(
        self,
        step_fn: Callable[[], torch.Tensor],
        reset_fn: Callable[[], None],
        n_warmup: int = 3,
    ) -> None:
        """Warm up on a side stream, capture `step_fn`, and leave caches clean."""
        reset_fn()
        self.buffers.set_step(1, 0)

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(n_warmup):
                _ = step_fn()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        reset_fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._logits_buf = step_fn()
        torch.cuda.synchronize(self.device)
        self._graph = graph
        reset_fn()

    @torch.no_grad()
    def replay(self, token_id: int, pos: int) -> torch.Tensor:
        """Replay the captured graph at `(token_id, pos)` and return static logits."""
        if self._graph is None or self._logits_buf is None:
            raise RuntimeError("CUDAGraphRunner.capture() must be called before replay()")
        self.buffers.set_step(token_id, pos)
        self._graph.replay()
        return self._logits_buf

    @torch.no_grad()
    def benchmark(
        self,
        reset_fn: Callable[[], None],
        n_steps: int = 128,
        warmup: int = 16,
    ) -> Tuple[float, float]:
        """Return `(tok_per_sec, ms_per_tok)` for steady-state CUDA Graph replay."""
        if self._graph is None or self._logits_buf is None:
            raise RuntimeError("CUDAGraphRunner.capture() must be called before benchmark()")
        reset_fn()

        tok = 1
        for i in range(warmup):
            logits = self.replay(tok, i)
            tok = int(logits[0, -1].argmax().item())
        torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        for i in range(warmup, warmup + n_steps):
            self.buffers.set_step(tok, i)
            self._graph.replay()
        torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        return n_steps / dt, (dt / n_steps) * 1000.0


__all__ = ["CUDAGraphRunner", "DecodeBuffers"]
