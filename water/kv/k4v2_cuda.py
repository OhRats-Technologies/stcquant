"""NVRTC loader and launcher for kernels/k4v2_flash.cu (K4V2 packed FlashDecode).

The CUDA kernels replace the Triton packed-block branch of flash_decode_k4v2 for
Water K4V2 (K=2 stages x 2 bits, V=1 stage x 2 bits, D=128, 16 query heads per
KV head). They write normalized per-split MID_V0 / MID_VM and MID_LSE; the
C_v0 / C_vbms epilogue runs once after split reduction.

The launcher is CUDA-Graph safe: it only submits a kernel launch on the current
stream with pointers to pre-allocated tensors, no synchronizations and no
allocations.
"""

from __future__ import annotations

import ctypes
import glob
import os

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CU_PATH = os.path.join(_ROOT, "kernels", "k4v2_flash.cu")

_BACKEND = None


def _include_dirs() -> list:
    dirs = ["/usr/local/cuda/include", "/usr/include"]
    torch_dir = os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))
    dirs += sorted(glob.glob(os.path.join(torch_dir, "nvidia", "*", "include")))
    return [d for d in dirs if os.path.isdir(d)]


class _K4V2CudaBackend:
    """In-memory NVRTC compiler + CUDA driver launcher for kernels/k4v2_flash.cu."""

    def __init__(self, cu_path: str):
        from cuda.bindings import driver, nvrtc

        self.driver = driver
        if not torch.cuda.is_initialized():
            torch.cuda.init()
        # Force the CUDA primary context so the driver API can load the module.
        torch.empty(1, device="cuda")
        maj, minor = torch.cuda.get_device_capability()
        src = open(cu_path, "rb").read()
        err, prog = nvrtc.nvrtcCreateProgram(src, b"k4v2_flash.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram(k4v2) failed: {err}")
        opts = [f"--gpu-architecture=compute_{maj}{minor}".encode(), b"--use_fast_math"]
        opts += [f"-I{d}".encode() for d in _include_dirs()]
        err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, log_sz = nvrtc.nvrtcGetProgramLogSize(prog)
            log = bytearray(log_sz)
            nvrtc.nvrtcGetProgramLog(prog, log)
            nvrtc.nvrtcDestroyProgram(prog)
            raise RuntimeError(f"NVRTC compile(k4v2) failed:\n{log.decode(errors='replace')}")
        _, ptx_sz = nvrtc.nvrtcGetPTXSize(prog)
        ptx = bytearray(ptx_sz)
        nvrtc.nvrtcGetPTX(prog, ptx)
        nvrtc.nvrtcDestroyProgram(prog)

        err, self.mod = driver.cuModuleLoadData(bytes(ptx))
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleLoadData(k4v2) failed: {err}")
        self.fns = {}
        for name in (b"k4v2_nm_w4", b"k4v2_nm_w8", b"k4v2_nm_w16", b"k4v2_nm_reduce_cuda"):
            err, fn = driver.cuModuleGetFunction(self.mod, name)
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuModuleGetFunction({name.decode()}) failed: {err}")
            self.fns[name.decode()] = fn
        self.w16_dsmem = 16 * 16 * 128 * 2
        res_attr = driver.cuFuncSetAttribute(
            self.fns["k4v2_nm_w16"],
            driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            self.w16_dsmem,
        )
        err_attr = res_attr[0] if isinstance(res_attr, tuple) else res_attr
        self.supports_w16 = (err_attr == driver.CUresult.CUDA_SUCCESS)

    def launch(
        self, fn_name: str, grid_x: int, grid_y: int, block_x: int, stream: int, c_args: list, smem_bytes: int = 0
    ) -> None:
        fn = self.fns[fn_name]
        ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
        res = self.driver.cuLaunchKernel(fn, grid_x, grid_y, 1, block_x, 1, 1, smem_bytes, stream, ptrs, 0)
        err = res[0] if isinstance(res, tuple) else res
        if err != self.driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernel({fn_name}) failed: {err}")


def _get_backend() -> _K4V2CudaBackend:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = _K4V2CudaBackend(_CU_PATH)
    return _BACKEND


def _ptr(t: torch.Tensor) -> ctypes.c_uint64:
    return ctypes.c_uint64(t.data_ptr())


def k4v2_nm_launch(
    n_q_tokens: int,
    qk0: torch.Tensor, qk1: torch.Tensor, qkbms: torch.Tensor,
    kp0: torch.Tensor, ka0: torch.Tensor, kt0: torch.Tensor,
    kp1: torch.Tensor, ka1: torch.Tensor, kt1: torch.Tensor,
    vp0: torch.Tensor, va0: torch.Tensor, vt0: torch.Tensor,
    km: torch.Tensor, ku: torch.Tensor,
    vm: torch.Tensor, vu: torch.Tensor,
    nblk_t: torch.Tensor,
    mid_v0: torch.Tensor, mid_vm: torch.Tensor, mid_lse: torch.Tensor,
    scale: float, h_kv: int, l_q: int, num_packed_splits: int, mid_row_stride: int,
) -> None:
    """Launch k4v2_nm_w{4,8} over the packed full-attention blocks of one layer."""
    backend = _get_backend()
    stream = torch.cuda.current_stream().cuda_stream
    c_args = [
        _ptr(qk0), _ptr(qk1), _ptr(qkbms),
        _ptr(kp0), _ptr(ka0), _ptr(kt0),
        _ptr(kp1), _ptr(ka1), _ptr(kt1),
        _ptr(vp0), _ptr(va0), _ptr(vt0),
        _ptr(km), _ptr(ku), _ptr(vm), _ptr(vu),
        _ptr(nblk_t),
        _ptr(mid_v0), _ptr(mid_vm), _ptr(mid_lse),
        ctypes.c_float(scale), ctypes.c_int32(h_kv), ctypes.c_int32(l_q),
        ctypes.c_int32(num_packed_splits), ctypes.c_int32(mid_row_stride),
    ]
    smem = backend.w16_dsmem if n_q_tokens == 16 else 0
    backend.launch(
        f"k4v2_nm_w{n_q_tokens}",
        h_kv * (l_q // n_q_tokens), num_packed_splits, n_q_tokens * 32, stream, c_args, smem_bytes=smem,
    )


def supports_w16() -> bool:
    return bool(_get_backend().supports_w16)


def k4v2_nm_reduce_launch(
    mid_v0: torch.Tensor,
    mid_vm: torch.Tensor,
    mid_lse: torch.Tensor,
    mid_o: torch.Tensor,
    red_ab: torch.Tensor,
    red_olast: torch.Tensor,
    h_q: int,
    l_q: int,
    total_splits: int,
) -> None:
    """Launch 512-CTA CUDA split reduction into BF16 red_ab + red_olast."""
    backend = _get_backend()
    stream = torch.cuda.current_stream().cuda_stream
    c_args = [
        _ptr(mid_v0), _ptr(mid_vm), _ptr(mid_lse), _ptr(mid_o),
        _ptr(red_ab), _ptr(red_olast), ctypes.c_int32(total_splits),
    ]
    backend.launch("k4v2_nm_reduce_cuda", h_q * l_q, 1, 128, stream, c_args)
