"""Backend interface: compile, buffers, launch, graph capture and replay, memory probe.

The interface stops at the launch. Kernel sources, tile shapes, group sizes and matrix instructions
belong to each target, so nothing here can slow a tuned kernel down. Nothing is fused or reordered:
a graph replays the launches it was given, in order, with the overlap its author declared.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence, Tuple

Size3 = Tuple[int, int, int]


@dataclass(frozen=True)
class MemoryInfo:
    """Bytes the accelerator can still allocate, and its total budget."""

    free: int
    total: int
    unified: bool


@dataclass(frozen=True)
class Buffer:
    """A view of device memory. `handle` belongs to the backend that made it."""

    handle: Any
    nbytes: int
    offset: int = 0

    def view(self, offset: int, nbytes: int) -> "Buffer":
        if offset < 0 or offset + nbytes > self.nbytes:
            raise ValueError(f"view [{offset}, {offset + nbytes}) outside a {self.nbytes}-byte buffer")
        return Buffer(self.handle, nbytes, self.offset + offset)


@dataclass(frozen=True)
class Launch:
    """One kernel launch: `groups` groups of `group_size` threads.

    `args` holds Buffers and ctypes scalars in kernel order. `wait` orders the launch after all earlier
    ones in its graph; `wait=False` declares that it may overlap them.
    """

    kernel: Any
    args: Tuple[Any, ...]
    groups: Size3
    group_size: Size3
    shared_bytes: int = 0
    wait: bool = True


class Graph(ABC):
    """A captured launch list that replays without per-launch Python work."""

    @abstractmethod
    def replay(self, times: int = 1) -> None:
        """Enqueue the launches `times` times."""


class Backend(ABC):
    name: str

    @abstractmethod
    def arch(self) -> str:
        """Device architecture; with the source it keys compiled kernels."""

    @abstractmethod
    def memory(self) -> MemoryInfo: ...

    @abstractmethod
    def compile(self, source: str) -> Any:
        """Compile kernel source for this device, cached by (arch, source)."""

    @abstractmethod
    def kernel(self, module: Any, name: str) -> Any: ...

    @abstractmethod
    def alloc(self, nbytes: int) -> Buffer:
        """Zero-filled device memory."""

    @abstractmethod
    def write(self, buf: Buffer, data: Any) -> None:
        """Copy host bytes in. The caller synchronizes with launches that use `buf`."""

    @abstractmethod
    def read(self, buf: Buffer) -> bytes: ...

    @abstractmethod
    def launch(self, launch: Launch) -> None: ...

    @abstractmethod
    def capture(self, launches: Sequence[Launch]) -> Graph: ...

    @abstractmethod
    def synchronize(self) -> None: ...
