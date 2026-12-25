"""What every layer of the shared decoder uses: the tokens of one pass, scratch memory, projections and gated MLPs."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from water.codecs.trellis2d.linear import PROMPT_ROWS, Trellis2DLinear
from water.codecs.trellis2d.ops import fused_rmsnorm_bf16, fused_silu_mul_bf16


class Workspace:
    """Scratch of one chunk size, shared by the layers. A tensor is made on first use and keeps its address."""

    def __init__(self, device: torch.device, n: int) -> None:
        self.device = device
        self.n = n
        self._tensors: Dict[Tuple[Any, ...], torch.Tensor] = {}

    def __call__(self, name: str, *shape: int, dtype: torch.dtype) -> torch.Tensor:
        key = (name, shape, dtype)
        if key not in self._tensors:
            self._tensors[key] = torch.empty(shape, device=self.device, dtype=dtype)
        return self._tensors[key]


@dataclass
class Drafted:
    """A block whose tokens may be rejected, for layers with recurrent state: they read the accepted ones with the next block."""

    accepted: torch.Tensor  # int32 `(1,)`: how many tokens of the last block to read first
    phase: int  # which of two sets of buffers takes this block; the other one holds the last block


@dataclass
class Span:
    """The tokens of one pass. A captured graph keeps the addresses of its tensors, which change in place."""

    rows: torch.Tensor  # int32 `(n,)`: the consecutive cache rows of the tokens
    ws: Workspace
    angles: Optional[torch.Tensor] = None  # int32 `(n,)`: rows of the rotary table, where they differ from `rows`
    mask: Optional[torch.Tensor] = None  # uint8 `(n, n)`: which tokens of the span each one sees; without it, those before it
    caches: Mapping[int, Any] = field(default_factory=dict)  # by layer, instead of the layer's own cache
    taps: Dict[int, Optional[torch.Tensor]] = field(default_factory=dict)  # receives the outputs of the layers named here
    end: Optional[int] = None  # row after the last token, where it is known: a captured graph runs at any
    memory: Mapping[int, torch.Tensor] = field(default_factory=dict)  # by layer, the table rows of the tokens' n-grams
    draft: Optional[Drafted] = None

    @property
    def n(self) -> int:
        return self.ws.n


class Overlap:
    """A second stream for work that the main one does not need yet. Only a captured step uses it: a prompt fills the GPU by itself."""

    def __init__(self, device: torch.device) -> None:
        self._stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def _used(self, span: Span) -> bool:
        return span.end is None and self._stream is not None

    @contextlib.contextmanager
    def fork(self, span: Span) -> Iterator[None]:
        """Launch the body beside what follows it, once everything launched so far is done."""
        if not self._used(span):
            yield
            return
        self._stream.wait_stream(torch.cuda.current_stream(self._stream.device))
        with torch.cuda.stream(self._stream):
            yield

    def join(self, span: Span) -> None:
        """Let what follows wait for the body of `fork`."""
        if self._used(span):
            torch.cuda.current_stream(self._stream.device).wait_stream(self._stream)


def apply_linear(linear: nn.Module, x: torch.Tensor, residual: Optional[torch.Tensor]) -> torch.Tensor:
    if isinstance(linear, Trellis2DLinear):
        return linear(x, residual=residual)
    y = linear(x)
    return y if residual is None else y + residual


def row_stride(t: torch.Tensor) -> int:
    """Elements between two tokens of `t` `(1, n, C)`, which may be a slice of a wider projection."""
    return t.stride(1)


def width_of(linear: nn.Module) -> int:
    return linear.N if isinstance(linear, Trellis2DLinear) else linear.out_features


class Projections:
    """Sibling projections of one input, taken out of their module and fused where the pack allows it."""

    def __init__(self, parent: nn.Module, names: Sequence[str]) -> None:
        mods = [getattr(parent, n) for n in names]
        if Trellis2DLinear.can_fuse_vertical(mods):
            groups = [mods]
        elif len(mods) == 3 and Trellis2DLinear.can_fuse_vertical(mods[1:]):
            groups = [mods[:1], mods[1:]]
        else:
            groups = [[m] for m in mods]
        self.parts = [(Trellis2DLinear.fuse_vertical(g) if len(g) > 1 else g[0], [width_of(m) for m in g]) for g in groups]
        for n in names:
            delattr(parent, n)

    @property
    def fused(self) -> bool:
        return len(self.parts) == 1

    def _outputs(self, h: torch.Tensor, normed: Optional[torch.Tensor], norm: torch.Tensor, eps: float) -> List[torch.Tensor]:
        """Outputs for the layer input `h`, whose norm is computed inside the projection unless `normed` has it."""
        first = self.parts[0][0]
        if normed is None and self.fused and isinstance(first, Trellis2DLinear):
            return [first.forward_from_rmsnorm(h, norm, eps)]
        x = fused_rmsnorm_bf16(h, norm, eps) if normed is None else normed
        return [linear(x) for linear, _ in self.parts]

    def split(self, *inputs) -> List[torch.Tensor]:
        """One output per projection."""
        return [piece for y, (_, widths) in zip(self._outputs(*inputs), self.parts) for piece in y.split(widths, dim=-1)]

    def joined(self, *inputs) -> torch.Tensor:
        """All outputs side by side in one tensor."""
        ys = self._outputs(*inputs)
        return ys[0] if len(ys) == 1 else torch.cat(ys, dim=-1)


class GatedMLP:
    """`down(act(gate(x)) * up(x))`."""

    def __init__(self, module: nn.Module, gate: str, up: str, down: str, act: str, kernels) -> None:
        self.gate_up, self.down = Projections(module, (gate, up)), getattr(module, down)
        self.act, self.silu, self.kernels = act, act in ("silu", "swish"), kernels

    def __call__(self, h, normed, norm, eps: float, residual) -> torch.Tensor:
        first, down, packed = self.gate_up.parts[0][0], self.down, isinstance(self.down, Trellis2DLinear)
        if self.silu and packed and self.gate_up.fused and isinstance(first, Trellis2DLinear) and h.shape[1] >= PROMPT_ROWS:
            # The kernel that reads the product of a prompt applies the activation.
            x = first.forward_from_rmsnorm(h, norm, eps, silu_mul=True) if normed is None else first(normed, silu_mul=True)
            return down(x, residual=residual)
        gu = self.gate_up.joined(h, normed, norm, eps)
        if self.silu:
            return down.forward_from_silu_mul(gu, residual=residual) if packed else apply_linear(down, fused_silu_mul_bf16(gu), residual)
        _, n, width = gu.shape
        x = torch.empty((1, n, width // 2), device=gu.device, dtype=gu.dtype)
        self.kernels.gated_act(gu.data_ptr(), x.data_ptr(), width // 2, n)
        return apply_linear(down, x, residual)
