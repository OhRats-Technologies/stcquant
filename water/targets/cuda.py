"""CUDA backend: today's NVRTC, `cuLaunchKernel` and `torch.cuda.graph` path behind the interface.

Buffers are torch allocations and launches go to torch's current stream, so interface code and the
existing runners can share memory, streams and one captured graph.
"""

from __future__ import annotations

import ctypes
from typing import Any, Sequence

import torch

from water.targets.base import Backend, Buffer, Graph, Launch, MemoryInfo
from water.targets.cuda_load import compile_source, driver


class CudaGraph(Graph):
    def __init__(self, graph: "torch.cuda.CUDAGraph") -> None:
        self._graph = graph

    def replay(self, times: int = 1) -> None:
        for _ in range(times):
            self._graph.replay()


class CudaBackend(Backend):
    name = "cuda"

    def __init__(self, device: str = "cuda") -> None:
        if driver is None or not torch.cuda.is_available():
            raise RuntimeError("the cuda target needs an NVIDIA GPU, CUDA torch and the cuda.bindings package")
        self.device = torch.device(device)
        torch.empty(1, device=self.device)

    def arch(self) -> str:
        major, minor = torch.cuda.get_device_capability(self.device)
        return f"sm_{major}{minor}"

    def memory(self) -> MemoryInfo:
        free, total = torch.cuda.mem_get_info(self.device)
        return MemoryInfo(int(free), int(total), unified=False)

    def compile(self, source: str) -> Any:
        return compile_source(source, "backend", self.device)[0]

    def kernel(self, module: Any, name: str) -> Any:
        err, fn = driver.cuModuleGetFunction(module, name.encode("utf-8"))
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleGetFunction({name}) failed: {err}")
        return fn

    def alloc(self, nbytes: int) -> Buffer:
        return Buffer(torch.zeros(nbytes, device=self.device, dtype=torch.uint8), nbytes)

    def _slice(self, buf: Buffer) -> torch.Tensor:
        return buf.handle[buf.offset : buf.offset + buf.nbytes]

    def write(self, buf: Buffer, data: Any) -> None:
        src = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        self._slice(buf)[: src.numel()].copy_(src)

    def read(self, buf: Buffer) -> bytes:
        return self._slice(buf).cpu().numpy().tobytes()

    def launch(self, launch: Launch) -> None:
        # One stream runs in order, which satisfies `wait` either way. Overlap needs an explicit
        # `torch.cuda.stream` around the launch, as in the existing runners.
        args = [
            ctypes.c_uint64(a.handle.data_ptr() + a.offset) if isinstance(a, Buffer) else a for a in launch.args
        ]
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        stream = torch.cuda.current_stream(self.device).cuda_stream
        (err,) = driver.cuLaunchKernel(
            launch.kernel, *launch.groups, *launch.group_size, launch.shared_bytes, stream, ptrs, 0
        )
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernel failed: {err}")

    def capture(self, launches: Sequence[Launch]) -> Graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for item in launches:
                self.launch(item)
        return CudaGraph(graph)

    def synchronize(self) -> None:
        torch.cuda.synchronize(self.device)
