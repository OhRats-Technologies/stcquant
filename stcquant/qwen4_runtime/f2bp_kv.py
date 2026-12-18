"""Sealed F2BP-KV (F2BP-2+2, 4.125 bpw) + QSA Top-2048 Sparse Decode runtime."""
import ctypes
import os
import subprocess
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from stcquant.f2bp_codec import F2BP2_S_INIT, fwht_gpu, get_f2bp2_kernel

_LIB_QF = None
_RHT_SIGNS_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
_BIT_SHIFTS_CACHE: Dict[str, torch.Tensor] = {}


def _nvcc_bin() -> str:
    for p in ("/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc", "nvcc"):
        if os.path.exists(p) or p == "nvcc":
            return p
    return "nvcc"


def load_qsa_f2bp_lib():
    global _LIB_QF
    if _LIB_QF is not None:
        return _LIB_QF
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    src = os.path.join(root, "patches", "qsa_f2bp_kv.cu")
    so = os.path.join(root, "patches", "libqsa_f2bp_kv_sm86.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(
            [_nvcc_bin(), "-O3", "-shared", "-Xcompiler", "-fPIC",
             "-gencode", "arch=compute_86,code=sm_86", src, "-o", so],
            check=True,
        )
    lib = ctypes.CDLL(so)
    lib.qsa_f2bp_num_splits.restype = ctypes.c_int
    lib.launch_f2bp_kv_dequant.argtypes = (
        [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    )
    lib.launch_f2bp_kv_dequant_indices.argtypes = (
        [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    lib.launch_f2bp_kv_pre_hot.argtypes = (
        [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_float] * 2
        + [ctypes.c_void_p] * 2 + [ctypes.c_int]
        + [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    )
    lib.launch_qsa_prep_and_topk.argtypes = (
        [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float]
        + [ctypes.c_void_p] * 2 + [ctypes.c_int]
        + [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    lib.launch_qsa_prep_and_topk_i8.argtypes = (
        [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float]
        + [ctypes.c_void_p] * 2 + [ctypes.c_int]
        + [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    lib.launch_qsa_f2bp_attn_verify.argtypes = (
        [ctypes.c_void_p] * 22 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    )
    _LIB_QF = lib
    return lib


def _rht256_signs_exact(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic ±1 signs bit-identical to rht_sign() in patches/qsa_f2bp_kv.cu."""
    key = str(device)
    if key in _RHT_SIGNS_CACHE:
        return _RHT_SIGNS_CACHE[key]
    idx = np.arange(256, dtype=np.uint32)

    def _gen(seed: int) -> torch.Tensor:
        h = (idx * np.uint32(0x9E3779B1)) ^ np.uint32(seed)
        h ^= (h >> np.uint32(16))
        h = (h * np.uint32(0x85EBCA6B))
        h ^= (h >> np.uint32(13))
        s = np.where((h & np.uint32(1)) != 0, 1.0, -1.0).astype(np.float32)
        return torch.from_numpy(s).to(device)

    res = (_gen(0x12345678), _gen(0x9ABCDEF0))
    _RHT_SIGNS_CACHE[key] = res
    return res


@torch.no_grad()
def rht256_fwd_exact(x: torch.Tensor) -> torch.Tensor:
    s1, s2 = _rht256_signs_exact(x.device)
    y = x.float().reshape(-1, 256)
    y = fwht_gpu(y * s1)
    y = fwht_gpu(y * s2)
    return y.reshape_as(x)


@torch.no_grad()
def _pack_code_to_u32(code_TN: torch.Tensor, N: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack CODE (256, NS) uint8 (bit0=c, bit1=a) into A, C of shape (N, 8) uint32."""
    dev = code_TN.device
    key = str(dev)
    if key not in _BIT_SHIFTS_CACHE:
        _BIT_SHIFTS_CACHE[key] = (1 << torch.arange(32, device=dev, dtype=torch.int64))
    shifts = _BIT_SHIFTS_CACHE[key]  # (32,)
    # code_TN[:, :N].T -> (N, 256) -> (N, 8, 32)
    c_mat = code_TN[:, :N].T.contiguous().view(N, 8, 32)
    c_bits = (c_mat & 1).to(torch.int64)
    a_bits = ((c_mat >> 1) & 1).to(torch.int64)
    # Sum weighted by 2^b and cast to uint32 (bit-exact for 32-bit unsigned)
    C_u32 = (c_bits * shifts).sum(dim=-1).to(torch.uint32)
    A_u32 = (a_bits * shifts).sum(dim=-1).to(torch.uint32)
    return A_u32, C_u32


@torch.no_grad()
def encode_f2bp22_vectors(x_rot: torch.Tensor) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Encode (N, 256) float32/bf16 vectors (ALREADY in RHT-256 domain) into 2-stage F2BP-2+2.
    Returns (A0, C0, S0, A1, C1, S1): A/C are (N, 8) uint32, S are (N,) float16."""
    N, D = x_rot.shape
    assert D == 256
    dev = x_rot.device
    kern, nw, y0_t, lv_t = get_f2bp2_kernel(F2BP2_S_INIT)
    NS = ((N + 63) // 64) * 64
    zt = torch.empty((256, NS), device=dev, dtype=torch.float32)
    code = torch.empty((256, NS), device=dev, dtype=torch.uint8)
    yout = torch.empty((256, NS), device=dev, dtype=torch.uint8)
    bp = torch.empty((256 * nw, NS), device=dev, dtype=torch.uint32)
    zu = torch.empty((NS,), device=dev, dtype=torch.float32)
    uu = torch.empty((NS,), device=dev, dtype=torch.float32)
    grid = (NS // 64,)

    xf = x_rot.float()

    # Stage 0
    rms0 = xf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    zt[:, :N].copy_((xf / rms0).T)
    kern[grid](zt, y0_t, lv_t, code, yout, bp, zu, uu, N, NS, 256, BLOCK_N=64, num_warps=4)
    A0, C0 = _pack_code_to_u32(code, N)
    s0 = ((zu[:N] / uu[:N].clamp_min(1e-12)) * rms0.squeeze(-1)).to(torch.float16)
    recon0 = lv_t[yout[:, :N].long()].T * s0.float().unsqueeze(-1)

    # Stage 1 (residual)
    res = xf - recon0
    rms1 = res.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    zt[:, :N].copy_((res / rms1).T)
    kern[grid](zt, y0_t, lv_t, code, yout, bp, zu, uu, N, NS, 256, BLOCK_N=64, num_warps=4)
    A1, C1 = _pack_code_to_u32(code, N)
    s1 = ((zu[:N] / uu[:N].clamp_min(1e-12)) * rms1.squeeze(-1)).to(torch.float16)

    return A0, C0, s0, A1, C1, s1


class F2BPKVCache:
    """Sealed F2BP-KV (F2BP-2+2, 4.125 bpw) + 1024-slot BF16 hot ring for all 10 Qwen4 attention layers.

    VRAM at max_len=262144, 10 layers, HKV=2, D=256:
      - Cold F2BP-2+2 store: 10 * 2(KV) * 2(HKV) * 262144 * 132 B = 1.29 GiB (vs 5.00 GiB BF16!)
      - Hot BF16 ring (1024 slots): 10 * 2 * 2 * 1024 * 256 * 2 B = 20 MiB
    """

    def __init__(self, attn_layer_ids, max_len: int, hkv: int = 2, device: torch.device = torch.device("cuda")):
        self.attn_layer_ids = list(attn_layer_ids)
        self.max_len = int(max_len)
        self.hkv = int(hkv)
        self.device = device
        self.lib = load_qsa_f2bp_lib()
        self.sealed_len = torch.zeros((1,), dtype=torch.int64, device=device)

        self.layers = {}
        for li in self.attn_layer_ids:
            self.layers[li] = {
                "KA0": torch.empty((hkv, max_len, 8), dtype=torch.uint32, device=device),
                "KC0": torch.empty((hkv, max_len, 8), dtype=torch.uint32, device=device),
                "KS0": torch.empty((hkv, max_len), dtype=torch.float16, device=device),
                "KA1": torch.empty((hkv, max_len, 8), dtype=torch.uint32, device=device),
                "KC1": torch.empty((hkv, max_len, 8), dtype=torch.uint32, device=device),
                "KS1": torch.empty((hkv, max_len), dtype=torch.float16, device=device),
                "VA0": torch.empty((hkv, max_len, 8), dtype=torch.uint32, device=device),
                "VC0": torch.empty((hkv, max_len, 8), dtype=torch.uint32, device=device),
                "VS0": torch.empty((hkv, max_len), dtype=torch.float16, device=device),
                "VA1": torch.empty((hkv, max_len, 8), dtype=torch.uint32, device=device),
                "VC1": torch.empty((hkv, max_len, 8), dtype=torch.uint32, device=device),
                "VS1": torch.empty((hkv, max_len), dtype=torch.float16, device=device),
                "HOT_K": torch.zeros((hkv, 1024, 256), dtype=torch.bfloat16, device=device),
                "HOT_V": torch.zeros((hkv, 1024, 256), dtype=torch.bfloat16, device=device),
            }

    def reset(self):
        self.sealed_len.zero_()
        for d in self.layers.values():
            d["HOT_K"].zero_()
            d["HOT_V"].zero_()

    @torch.no_grad()
    def seal_unrotated_range(self, layer_idx: int, k_bf16: torch.Tensor, v_bf16: torch.Tensor, start_pos: int):
        """Encode unrotated BF16 k_bf16, v_bf16 of shape (1, HKV, N, 256) into cold F2BP-2+2 at [start_pos..start_pos+N)."""
        d = self.layers[layer_idx]
        N = int(k_bf16.shape[2])
        if N <= 0:
            return
        k_rot = rht256_fwd_exact(k_bf16[0].reshape(self.hkv * N, 256))
        v_rot = rht256_fwd_exact(v_bf16[0].reshape(self.hkv * N, 256))
        kv_rot = torch.cat([k_rot, v_rot], dim=0)  # (2 * HKV * N, 256)
        A0, C0, S0, A1, C1, S1 = encode_f2bp22_vectors(kv_rot)
        half = self.hkv * N
        end_pos = start_pos + N

        d["KA0"][:, start_pos:end_pos].copy_(A0[:half].view(self.hkv, N, 8))
        d["KC0"][:, start_pos:end_pos].copy_(C0[:half].view(self.hkv, N, 8))
        d["KS0"][:, start_pos:end_pos].copy_(S0[:half].view(self.hkv, N))
        d["KA1"][:, start_pos:end_pos].copy_(A1[:half].view(self.hkv, N, 8))
        d["KC1"][:, start_pos:end_pos].copy_(C1[:half].view(self.hkv, N, 8))
        d["KS1"][:, start_pos:end_pos].copy_(S1[:half].view(self.hkv, N))

        d["VA0"][:, start_pos:end_pos].copy_(A0[half:].view(self.hkv, N, 8))
        d["VC0"][:, start_pos:end_pos].copy_(C0[half:].view(self.hkv, N, 8))
        d["VS0"][:, start_pos:end_pos].copy_(S0[half:].view(self.hkv, N))
        d["VA1"][:, start_pos:end_pos].copy_(A1[half:].view(self.hkv, N, 8))
        d["VC1"][:, start_pos:end_pos].copy_(C1[half:].view(self.hkv, N, 8))
        d["VS1"][:, start_pos:end_pos].copy_(S1[half:].view(self.hkv, N))

    @torch.no_grad()
    def seal_hot_range(self, start_pos: int, end_pos: int):
        """Seal already-RHT256-rotated hot ring slots [start_pos, end_pos) into cold F2BP-2+2 for all layers."""
        N = end_pos - start_pos
        if N <= 0:
            return
        idx = torch.arange(start_pos, end_pos, device=self.device) & 1023
        for li in self.attn_layer_ids:
            d = self.layers[li]
            k_rot = d["HOT_K"].index_select(1, idx).reshape(self.hkv * N, 256)
            v_rot = d["HOT_V"].index_select(1, idx).reshape(self.hkv * N, 256)
            kv_rot = torch.cat([k_rot, v_rot], dim=0)
            A0, C0, S0, A1, C1, S1 = encode_f2bp22_vectors(kv_rot)
            half = self.hkv * N
            d["KA0"][:, start_pos:end_pos].copy_(A0[:half].view(self.hkv, N, 8))
            d["KC0"][:, start_pos:end_pos].copy_(C0[:half].view(self.hkv, N, 8))
            d["KS0"][:, start_pos:end_pos].copy_(S0[:half].view(self.hkv, N))
            d["KA1"][:, start_pos:end_pos].copy_(A1[:half].view(self.hkv, N, 8))
            d["KC1"][:, start_pos:end_pos].copy_(C1[:half].view(self.hkv, N, 8))
            d["KS1"][:, start_pos:end_pos].copy_(S1[:half].view(self.hkv, N))

            d["VA0"][:, start_pos:end_pos].copy_(A0[half:].view(self.hkv, N, 8))
            d["VC0"][:, start_pos:end_pos].copy_(C0[half:].view(self.hkv, N, 8))
            d["VS0"][:, start_pos:end_pos].copy_(S0[half:].view(self.hkv, N))
            d["VA1"][:, start_pos:end_pos].copy_(A1[half:].view(self.hkv, N, 8))
            d["VC1"][:, start_pos:end_pos].copy_(C1[half:].view(self.hkv, N, 8))
            d["VS1"][:, start_pos:end_pos].copy_(S1[half:].view(self.hkv, N))
        self.sealed_len.fill_(end_pos)

    @torch.no_grad()
    def dequant_range(self, layer_idx: int, start_pos: int, end_pos: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dequantize cold F2BP-2+2 [start_pos, end_pos) -> unrotated BF16 (1, HKV, N, 256) for prefill SDPA."""
        N = end_pos - start_pos
        d = self.layers[layer_idx]
        k_out = torch.empty((1, self.hkv, N, 256), dtype=torch.bfloat16, device=self.device)
        v_out = torch.empty((1, self.hkv, N, 256), dtype=torch.bfloat16, device=self.device)
        cs = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.launch_f2bp_kv_dequant(
            d["KA0"].data_ptr(), d["KC0"].data_ptr(), d["KS0"].data_ptr(),
            d["KA1"].data_ptr(), d["KC1"].data_ptr(), d["KS1"].data_ptr(),
            k_out.data_ptr(), start_pos, self.max_len, self.hkv, N, cs,
        )
        self.lib.launch_f2bp_kv_dequant(
            d["VA0"].data_ptr(), d["VC0"].data_ptr(), d["VS0"].data_ptr(),
            d["VA1"].data_ptr(), d["VC1"].data_ptr(), d["VS1"].data_ptr(),
            v_out.data_ptr(), start_pos, self.max_len, self.hkv, N, cs,
        )
        return k_out, v_out

    @torch.no_grad()
    def dequant_indices(self, layer_idx: int, indices_i32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dequantize ONLY selected cold F2BP-2+2 slots indices_i32 (N,) -> unrotated BF16 (1, HKV, N, 256)."""
        idx = indices_i32.to(dtype=torch.int32, device=self.device).contiguous()
        N = int(idx.numel())
        if N <= 0:
            empty = torch.empty((1, self.hkv, 0, 256), dtype=torch.bfloat16, device=self.device)
            return empty, empty
        d = self.layers[layer_idx]
        k_out = torch.empty((1, self.hkv, N, 256), dtype=torch.bfloat16, device=self.device)
        v_out = torch.empty((1, self.hkv, N, 256), dtype=torch.bfloat16, device=self.device)
        cs = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.launch_f2bp_kv_dequant_indices(
            d["KA0"].data_ptr(), d["KC0"].data_ptr(), d["KS0"].data_ptr(),
            d["KA1"].data_ptr(), d["KC1"].data_ptr(), d["KS1"].data_ptr(),
            idx.data_ptr(), k_out.data_ptr(), self.max_len, self.hkv, N, cs,
        )
        self.lib.launch_f2bp_kv_dequant_indices(
            d["VA0"].data_ptr(), d["VC0"].data_ptr(), d["VS0"].data_ptr(),
            d["VA1"].data_ptr(), d["VC1"].data_ptr(), d["VS1"].data_ptr(),
            idx.data_ptr(), v_out.data_ptr(), self.max_len, self.hkv, N, cs,
        )
        return k_out, v_out
