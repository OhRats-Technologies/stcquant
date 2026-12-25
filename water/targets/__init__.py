"""Hardware targets. `get_backend` imports only the one asked for."""

from __future__ import annotations

from water.targets.base import Backend, Buffer, Graph, Launch, MemoryInfo  # noqa: F401

TARGETS = ("cuda", "metal")


def get_backend(name: str) -> Backend:
    if name == "cuda":
        from water.targets.cuda import CudaBackend

        return CudaBackend()
    if name == "metal":
        from water.targets.metal import MetalBackend

        return MetalBackend()
    raise ValueError(f"unknown target {name!r}; expected one of {TARGETS}")
