"""Metal backend: native launches through `kernels/metal_host.mm`, compiled once and called with ctypes."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
import weakref
from ctypes import POINTER, byref, c_char_p, c_double, c_int, c_uint32, c_uint64, c_void_p
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from water.targets.base import Backend, Buffer, Graph, Launch, MemoryInfo

_HOST_SOURCE = Path(__file__).resolve().parents[2] / "kernels" / "metal_host.mm"
_CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "ohrats-water" / "kernels"

_SIGNATURES = {
    "wm_error": (c_char_p, []),
    "wm_open": (c_void_p, []),
    "wm_device_name": (c_char_p, [c_void_p]),
    "wm_memory": (None, [c_void_p, POINTER(c_uint64), POINTER(c_uint64), POINTER(c_uint64)]),
    "wm_shared_limit": (c_uint64, [c_void_p]),
    "wm_compile": (c_void_p, [c_void_p, c_char_p]),
    "wm_pipeline": (c_void_p, [c_void_p, c_void_p, c_char_p, POINTER(c_uint32), POINTER(c_uint32)]),
    "wm_pipeline_limits": (None, [c_void_p, POINTER(c_uint32), POINTER(c_uint32)]),
    "wm_alloc": (c_void_p, [c_void_p, c_uint64]),
    "wm_hold": (c_int, [c_void_p, POINTER(c_void_p), c_int]),
    "wm_refresh": (None, [c_void_p]),
    "wm_unhold": (None, [c_void_p]),
    "wm_contents": (c_void_p, [c_void_p]),
    "wm_release": (None, [c_void_p]),
    "wm_graph_new": (c_void_p, []),
    "wm_graph_free": (None, [c_void_p]),
    "wm_graph_add": (None, [
        c_void_p, c_void_p, c_int, POINTER(c_void_p), POINTER(c_uint64), c_void_p, c_uint32,
        POINTER(c_uint32), POINTER(c_uint32), c_uint32, c_int,
    ]),
    "wm_graph_replay": (c_int, [c_void_p, c_void_p, c_int]),
    "wm_synchronize": (c_int, [c_void_p, POINTER(c_double)]),
}


def _load_host() -> ctypes.CDLL:
    if sys.platform != "darwin":
        raise RuntimeError("the metal target needs macOS")
    key = hashlib.sha256(_HOST_SOURCE.read_bytes()).hexdigest()[:16]
    lib_path = _CACHE_DIR / f"metal_host_{key}.dylib"
    if not lib_path.is_file():
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = lib_path.with_suffix(f".{os.getpid()}.tmp")
        subprocess.check_call([
            "xcrun", "clang++", "-std=c++17", "-O3", "-fobjc-arc", "-shared", "-fPIC", str(_HOST_SOURCE),
            "-framework", "Metal", "-framework", "Foundation", "-o", str(tmp),
        ])
        os.replace(tmp, lib_path)
    lib = ctypes.CDLL(str(lib_path))
    for name, (res, args) in _SIGNATURES.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    return lib


class _Memory:
    """Owns one MTLBuffer."""

    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self._lib, self.handle = lib, handle
        self.address = lib.wm_contents(handle)

    def __del__(self) -> None:
        self._lib.wm_release(self.handle)


def pack_params(scalars: Sequence[Any]) -> bytes:
    """Lay ctypes scalars out as the kernel's `Params` struct (natural alignment, declaration order)."""
    fields = [(f"f{i}", type(s)) for i, s in enumerate(scalars)]
    record = type("Params", (ctypes.Structure,), {"_fields_": fields})
    return bytes(record(*[s.value for s in scalars]))


class MetalGraph(Graph):
    def __init__(self, backend: "MetalBackend", launches: Sequence[Launch]) -> None:
        self._backend, lib = backend, backend._lib
        self._handle = lib.wm_graph_new()
        self._keep: List[Any] = list(launches)
        for item in launches:
            buffers = [a for a in item.args if isinstance(a, Buffer)]
            scalars = item.args[len(buffers):]
            if any(isinstance(s, Buffer) for s in scalars):
                raise ValueError("Metal launches take all buffers before the scalars")
            params = pack_params(scalars) if scalars else b""
            backend.check_bindings(item.kernel, len(buffers), len(params))
            lib.wm_graph_add(
                self._handle, item.kernel, len(buffers),
                (c_void_p * len(buffers))(*[b.handle.handle for b in buffers]),
                (c_uint64 * len(buffers))(*[b.offset for b in buffers]),
                params, len(params), (c_uint32 * 3)(*item.groups), (c_uint32 * 3)(*item.group_size),
                item.shared_bytes, int(item.wait),
            )

    def replay(self, times: int = 1) -> None:
        self._backend._check(self._backend._lib.wm_graph_replay(self._backend._ctx, self._handle, times) == 0)

    def __del__(self) -> None:
        self._backend._lib.wm_graph_free(self._handle)


class MetalBackend(Backend):
    name = "metal"

    def __init__(self) -> None:
        self._lib = _load_host()
        self._ctx = self._lib.wm_open()
        self._check(self._ctx)
        self._modules: Dict[str, int] = {}
        self._kernels: Dict[Tuple[int, str], int] = {}
        self._bindings: Dict[int, Tuple[str, int, int]] = {}
        self.last_gpu_seconds = 0.0
        self._memories: "weakref.WeakSet[_Memory]" = weakref.WeakSet()

    def _check(self, ok: Any) -> None:
        if not ok:
            raise RuntimeError(f"Metal: {self._lib.wm_error().decode('utf-8', 'replace')}")

    def arch(self) -> str:
        return self._lib.wm_device_name(self._ctx).decode()

    def memory(self) -> MemoryInfo:
        used, budget, _ = self._memory()
        return MemoryInfo(max(0, budget - used), budget, unified=True)

    def _memory(self) -> Tuple[int, int, int]:
        vals = c_uint64(), c_uint64(), c_uint64()
        self._lib.wm_memory(self._ctx, *[byref(v) for v in vals])
        return tuple(v.value for v in vals)  # type: ignore[return-value]

    def compile(self, source: str) -> int:
        # Metal keeps its own on-disk pipeline cache, so only the handles are cached here.
        if source not in self._modules:
            module = self._lib.wm_compile(self._ctx, source.encode("utf-8"))
            self._check(module)
            self._modules[source] = module
        return self._modules[source]

    def kernel(self, module: int, name: str) -> int:
        if (module, name) not in self._kernels:
            slots, last_bytes = c_uint32(), c_uint32()
            fn = self._lib.wm_pipeline(self._ctx, module, name.encode("utf-8"), byref(slots), byref(last_bytes))
            self._check(fn)
            self._bindings[fn] = (name, slots.value, last_bytes.value)
            width, _ = self.kernel_limits(fn)
            if width != 32:
                raise RuntimeError(f"{name} runs {width}-wide; Water packs need 32 lanes")
            self._kernels[(module, name)] = fn
        return self._kernels[(module, name)]

    def check_bindings(self, kernel: int, buffers: int, param_bytes: int) -> None:
        """Metal ignores a missing or shifted argument and the kernel then reads zeros, so check the count here."""
        name, slots, last_bytes = self._bindings[kernel]
        if buffers + (param_bytes > 0) != slots:
            raise ValueError(f"{name} declares {slots} buffer slots, launched with {buffers} buffers and {param_bytes} scalar bytes")
        if param_bytes and param_bytes != last_bytes:
            raise ValueError(f"{name} reads {last_bytes} bytes of scalars, launched with {param_bytes}")

    def kernel_limits(self, kernel: int) -> Tuple[int, int]:
        """(SIMD width, maximum threads per group) of a compiled kernel."""
        width, threads = c_uint32(), c_uint32()
        self._lib.wm_pipeline_limits(kernel, byref(width), byref(threads))
        return width.value, threads.value

    def shared_limit(self) -> int:
        """Threadgroup memory of this device, in bytes."""
        return self._lib.wm_shared_limit(self._ctx)

    def alloc(self, nbytes: int) -> Buffer:
        handle = self._lib.wm_alloc(self._ctx, nbytes)
        self._check(handle)
        memory = _Memory(self._lib, handle)
        self._memories.add(memory)
        return Buffer(memory, nbytes)

    def hold(self) -> None:
        """Keep every live buffer in memory, not swapped out, while `refresh` is called at least every second."""
        handles = [m.handle for m in self._memories]
        self._check(self._lib.wm_hold(self._ctx, (c_void_p * len(handles))(*handles), len(handles)) == 0)

    def refresh(self) -> None:
        self._lib.wm_refresh(self._ctx)

    def unhold(self) -> None:
        self._lib.wm_unhold(self._ctx)

    def write(self, buf: Buffer, data: Any) -> None:
        src = memoryview(data).cast("B")
        if src.nbytes > buf.nbytes:
            raise ValueError(f"{src.nbytes} bytes into a {buf.nbytes}-byte buffer")
        self.host_view(buf)[: src.nbytes] = src

    def host_view(self, buf: Buffer) -> memoryview:
        """Unified memory: the bytes of `buf` as the CPU sees them. Valid while `buf` is alive."""
        return memoryview((ctypes.c_ubyte * buf.nbytes).from_address(buf.handle.address + buf.offset)).cast("B")

    def read(self, buf: Buffer) -> bytes:
        return bytes(self.host_view(buf))

    def launch(self, launch: Launch) -> None:
        self.capture([launch]).replay()

    def capture(self, launches: Sequence[Launch]) -> Graph:
        return MetalGraph(self, launches)

    def synchronize(self) -> None:
        """Wait for all launches; `last_gpu_seconds` then holds their summed GPU time."""
        gpu = c_double()
        status = self._lib.wm_synchronize(self._ctx, byref(gpu))
        self.last_gpu_seconds = gpu.value
        self._check(status == 0)
