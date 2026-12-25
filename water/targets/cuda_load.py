"""NVRTC compile, disk cache and module loading for the synthesized CUDA kernels."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import re
import os
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
try:
    from cuda.bindings import driver, nvrtc
except ImportError:
    driver = None  # type: ignore[assignment]
    nvrtc = None  # type: ignore[assignment]

from water.codecs.emit import CODEC_SPECS
from water.targets.cuda_synth import synthesize_rate_cuda

_KERNEL_CACHE_DIR = Path(
    os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
) / "ohrats-water" / "kernels"

_MOD_CACHE: Dict[str, object] = {}
_FN_CACHE: Dict[Tuple[str, str], object] = {}
_STREAMS: Dict[Tuple[int, int, int], int] = {}  # handle of each stream PyTorch has named


def choose_k_splits(M: int, K: int, sm_count: int) -> int:
    """Wave-aware Split-K selector targeting ~2.5-3.5 waves of `sm_count` CTAs."""
    n_m32 = (M + 31) // 32
    m_blks = max(1, (n_m32 + 3) // 4)
    n_k128 = max(1, K // 128)
    target_ctas = max(1, int(round(sm_count * 3.0)))
    if m_blks >= target_ctas or n_k128 < 8:
        return 1
    ks = max(1, (target_ctas + m_blks - 1) // m_blks)
    # Keep at least 4 k128 tiles per split so that adding the splits stays cheap
    return max(1, min(ks, n_k128 // 4, 8))


def _find_cuda_include() -> str:
    import glob
    import sys

    cands: List[str] = []
    for sp in sys.path:
        if not sp or not os.path.isdir(sp):
            continue
        cands.extend(sorted(glob.glob(os.path.join(sp, "nvidia", "*", "include")), reverse=True))
        cands.append(os.path.join(sp, "triton", "backends", "nvidia", "include"))
    cands.extend(("/opt/cuda/include", "/usr/local/cuda/include", "/usr/include"))
    for cand in cands:
        if os.path.isfile(os.path.join(cand, "cuda_fp16.h")):
            return cand
    return "/opt/cuda/include"


def compile_rate_module(rate: float, device: Optional[torch.device] = None):
    """Compile (or load from disk cache) the NVRTC module for `rate`."""
    return compile_source(synthesize_rate_cuda(rate), CODEC_SPECS[rate].tag, device or torch.device("cuda"))


def compile_source(src: str, tag: str, dev: torch.device, fast_math: bool = True):
    """Compile CUDA C++ (or load its cached PTX) and return `(module, cache key)`."""
    if nvrtc is None:
        raise RuntimeError(f"Compiling water_{tag}.cu needs the cuda-bindings package (NVRTC); it is not installed.")
    major, minor = torch.cuda.get_device_capability(dev)
    arch = f"sm_{major}{minor}"
    key = hashlib.sha1(f"{arch}{'' if fast_math else '|precise'}|{src}".encode("utf-8")).hexdigest()[:16]

    if key in _MOD_CACHE:
        return _MOD_CACHE[key], key

    _KERNEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ptx_path = _KERNEL_CACHE_DIR / f"water_{tag}_{arch}_{key}.ptx"

    if ptx_path.is_file():
        ptx_bytes = ptx_path.read_bytes()
    else:
        inc = _find_cuda_include()
        err, prog = nvrtc.nvrtcCreateProgram(src.encode("utf-8"), f"water_{tag}.cu".encode("utf-8"), 0, [], [])
        assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS
        opts = [
            f"--gpu-architecture={arch}".encode("utf-8"),
            f"-I{inc}".encode("utf-8"),
        ]
        if fast_math:
            opts.insert(1, b"--use_fast_math")
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, log_sz = nvrtc.nvrtcGetProgramLogSize(prog)
            buf = bytearray(log_sz)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            nvrtc.nvrtcDestroyProgram(prog)
            raise RuntimeError(f"NVRTC compile error in water_{tag}.cu:\n{buf.decode('utf-8', errors='replace')}")
        _, sz = nvrtc.nvrtcGetPTXSize(prog)
        ptx = bytearray(sz)
        nvrtc.nvrtcGetPTX(prog, ptx)
        nvrtc.nvrtcDestroyProgram(prog)
        ptx_bytes = bytes(ptx)
        try:
            ptx_path.write_bytes(ptx_bytes)
        except OSError:
            pass

    torch.empty(1, device=dev)
    err, mod = driver.cuModuleLoadData(ptx_bytes)
    assert err == driver.CUresult.CUDA_SUCCESS, f"cuModuleLoadData failed: {err}"
    _MOD_CACHE[key] = mod
    return mod, key


def compile_file(name: str, dev: torch.device, fast_math: bool = True):
    """Compile `kernels/<name>.cu` (or load its cached PTX) and return the module."""
    path = Path(__file__).resolve().parents[2] / "kernels" / f"{name}.cu"
    return compile_source(path.read_text(encoding="utf-8"), name, dev, fast_math)[0]


def module_fns(mod, names: Sequence[str]) -> Dict[str, object]:
    """The kernels `names` of a compiled module."""
    fns: Dict[str, object] = {}
    for name in names:
        err, fns[name] = driver.cuModuleGetFunction(mod, name.encode("utf-8"))
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"kernel {name} is missing: {err}")
    return fns


@functools.lru_cache(maxsize=None)
def file_kernels(name: str, dev: torch.device) -> Dict[str, object]:
    """Every kernel of `kernels/<name>.cu` by its name."""
    source = (Path(__file__).resolve().parents[2] / "kernels" / f"{name}.cu").read_text(encoding="utf-8")
    return module_fns(compile_file(name, dev, fast_math=False), re.findall(r'^extern "C" __global__ void (\w+)', source, re.M))


def get_synthesized_fn(rate: float, fn_name: str, device: Optional[torch.device] = None):
    return _module_fn(*compile_rate_module(rate, device=device), fn_name)


def get_source_fn(src: str, tag: str, fn_name: str, dev: torch.device, fast_math: bool = True):
    """Compile `src` once and return its `extern "C"` kernel `fn_name`."""
    return _module_fn(*compile_source(src, tag, dev, fast_math), fn_name)


def argument_slots(args: Sequence[object]) -> List[int]:
    """The 8 bytes of each kernel argument: a tensor's address, an integer, the bits of an FP32 number, 0 for None."""
    slots = []
    for a in args:
        a = a.value if isinstance(a, ctypes._SimpleCData) else a
        if isinstance(a, torch.Tensor):
            slots.append(a.data_ptr())
        elif isinstance(a, float):
            slots.append(struct.unpack("<I", struct.pack("<f", a))[0])
        else:
            slots.append(int(a or 0) & 0xFFFFFFFFFFFFFFFF)
    return slots


def current_stream(dev: torch.device) -> int:
    """The handle of the stream PyTorch launches on now, also while it captures a CUDA graph.

    `torch.cuda.current_stream` makes a new object per call, 28 us that a prompt would pay thousands of times.
    """
    found = torch._C._cuda_getCurrentStream(torch.cuda.current_device() if dev.index is None else dev.index)
    if found not in _STREAMS:
        _STREAMS[found] = torch.cuda.Stream(stream_id=found[0], device_index=found[1], device_type=found[2]).cuda_stream
    return _STREAMS[found]


def launch(fn, blocks: int, threads: int, args: Sequence[object], dev: Optional[torch.device] = None, rows: int = 1, smem: int = 0,
           stream: Optional[int] = None) -> None:
    """Launch `rows` rows of `blocks` blocks on `stream`, or on the current one of `dev` (also while a CUDA graph is captured).

    `smem` is the shared memory in bytes that the kernel sizes at run time.
    """
    slots = (ctypes.c_uint64 * len(args))(*argument_slots(args))
    first = ctypes.addressof(slots)
    ptrs = (ctypes.c_void_p * len(args))(*(first + 8 * i for i in range(len(args))))
    err = driver.cuLaunchKernel(fn, blocks, rows, 1, threads, 1, 1, smem, current_stream(dev) if stream is None else stream, ptrs, 0)
    err = err[0] if isinstance(err, tuple) else err
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernel failed: {err}")


def _module_fn(mod, key: str, fn_name: str):
    ck = (key, fn_name)
    if ck not in _FN_CACHE:
        err, fn = driver.cuModuleGetFunction(mod, fn_name.encode("utf-8"))
        assert err == driver.CUresult.CUDA_SUCCESS, f"cuModuleGetFunction({fn_name}) failed: {err}"
        _FN_CACHE[ck] = fn
    return _FN_CACHE[ck]


def get_moe_grouped_prefill_fn(rate: float, device: Optional[torch.device] = None):
    """Return the compiled grouped zero-materialization Tensor Core MoE prefill kernel for `rate`."""
    spec = CODEC_SPECS[float(rate)]
    return get_synthesized_fn(float(rate), f"water_moe_{spec.tag}_grouped_tc_bf16", device=device)


def group_by_expert(experts: torch.Tensor, num_experts: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Order the pairs of `experts` `(tokens, k)` int32 by expert, for the grouped kernels.

    Returns, all int32: the token of each sorted pair, its place in `experts`, and where each expert starts
    (`num_experts + 1` values).
    """
    order, pairs = torch.sort(experts.reshape(-1))
    first = torch.arange(num_experts + 1, device=order.device, dtype=order.dtype)
    starts = torch.searchsorted(order, first, out_int32=True)
    return (pairs // experts.shape[1]).to(torch.int32), pairs.to(torch.int32), starts


def quantize_codebook_i8(cb_u32: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Pre-quantize a packed half2 Trellis2D codebook (uint32) to packed int8x2 (uint16) + scale."""
    cb_f32 = cb_u32.view(torch.float16).to(torch.float32)
    max_abs = float(cb_f32.abs().max().item())
    cb_scale = max(max_abs / 127.0, 1e-12)
    cb_i8 = torch.clamp(torch.round(cb_f32 / cb_scale), -127, 127).to(torch.int8).contiguous()
    return cb_i8.view(torch.uint16), cb_scale


def get_moe_grouped_prefill_i8_fn(rate: float, device: Optional[torch.device] = None):
    """Return the compiled INT8 Tensor Core (m16n8k32) grouped MoE prefill kernel for `rate`."""
    spec = CODEC_SPECS[float(rate)]
    return get_synthesized_fn(float(rate), f"water_moe_{spec.tag}_grouped_i8_bf16", device=device)
