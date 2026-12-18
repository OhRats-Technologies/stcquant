"""Platonic codec: single-stage nu=8 (256-state) ECTCQ with full-row RHT or FP16 KLT.

Allocation interface: `encode_platonic_at_slope(W, lam_abs, lossless_bpw)` returns the
operating point minimizing `||W - rec||^2 + lam_abs * bits` over zero, lossless, RHT
and KLT (`STCQuant/F2BP/LagrangianWall.lean`, `lagrangian_choice_optimal`). One
global step per tensor water-fills row energies.

Measured inputs, not tuned constants:
  * `benchmarks/results/ectcq_slope_calibration.json`: optimal step per slope on N(0,1)
    (`scripts/calibrate_ectcq_slope.py`).
  * `_GAUSS_LOW_RATE_TABLE` / `_SHAPING_FACTOR`: legacy rate-targeted parameters, used
    only by `encode_reconstruct_platonic`.

Byte accounting: arithmetic-code length under the transmitted empirical tables
(entropy coding to within the coder's termination overhead; no bitstream is written
here), all tables, per-chunk FP32 scalars, global RMS, and FP16 KLT basis.
Fixed engineering choices: trellis length T <= 256 (kernel shared memory) and the
row-chunk size (one table per chunk, charged in full).
"""
import ctypes
import json
import hashlib
import math
import os
import struct
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from stcquant.f2bp_codec import largest_pow2_divisor, rht_fwd, rht_inv

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CU_PATH = os.path.join(_ROOT, "patches", "platonic_ectcq.cu")
_LIB = None
_LIB_TRIED = False
_COSET_CACHE: Dict[str, torch.Tensor] = {}

# Universal N(0, 1) calibration table for nu=8 4-coset ECTCQ (zero model data):
# rows: (exact_R_bpw, delta, lam, rel_mse)
_GAUSS_LOW_RATE_TABLE = np.array([
    [0.02498, 1.32000, 1.120000, 0.971699],
    [0.12414, 1.32000, 0.960000, 0.869070],
    [0.25817, 1.32000, 0.840000, 0.741740],
    [0.40251, 1.32000, 0.720000, 0.617740],
    [0.60725, 1.22000, 0.580000, 0.466705],
    [0.76076, 1.12000, 0.450000, 0.377495],
    [0.89895, 1.05000, 0.340000, 0.312394],
    [1.02134, 1.00000, 0.250000, 0.263996],
    [1.13284, 0.95000, 0.180000, 0.226344],
    [1.25677, 0.88000, 0.130000, 0.190700],
    [1.40317, 0.80000, 0.090000, 0.155942],
    [1.55961, 0.72000, 0.060000, 0.125540],
    [1.76993, 0.62000, 0.038000, 0.093856],
    [2.01606, 0.52000, 0.024000, 0.066701],
], dtype=np.float64)

_SHAPING_FACTOR = 1.0914  # +0.38 dB universal nu=8 shaping factor on N(0,1)
_STATE_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


class _NVRTCBackend:
    """In-memory NVRTC compiler + CUDA driver launcher for `patches/platonic_ectcq.cu`.
    Zero .so binaries on disk and zero `nvcc` required; targets the active GPU arch."""

    def __init__(self, cu_path: str):
        from cuda.bindings import driver, nvrtc

        self.driver = driver
        # The driver API loads modules into the thread's current context; make the
        # PyTorch primary context current before cuModuleLoadData.
        torch.cuda.init()
        torch.empty(1, device="cuda")
        maj, minor = torch.cuda.get_device_capability()
        src = open(cu_path, "rb").read()
        err, prog = nvrtc.nvrtcCreateProgram(src, b"platonic_ectcq.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram failed: {err}")
        opts = [f"--gpu-architecture=compute_{maj}{minor}".encode(), b"--use_fast_math"]
        err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, log_sz = nvrtc.nvrtcGetProgramLogSize(prog)
            log = bytearray(log_sz)
            nvrtc.nvrtcGetProgramLog(prog, log)
            nvrtc.nvrtcDestroyProgram(prog)
            raise RuntimeError(f"NVRTC compile failed:\n{log.decode(errors='replace')}")
        _, ptx_sz = nvrtc.nvrtcGetPTXSize(prog)
        ptx = bytearray(ptx_sz)
        nvrtc.nvrtcGetPTX(prog, ptx)
        nvrtc.nvrtcDestroyProgram(prog)

        err, self.mod = driver.cuModuleLoadData(bytes(ptx))
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleLoadData failed: {err}")
        err, self.fn_emp = driver.cuModuleGetFunction(self.mod, b"ectcq_nu8_emp_kernel")
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleGetFunction(emp) failed: {err}")
        err, self.fn_gauss = driver.cuModuleGetFunction(self.mod, b"ectcq_nu8_gauss_kernel")
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleGetFunction(gauss) failed: {err}")
        print(f"[platonic_codec] NVRTC compiled platonic_ectcq.cu in-memory for sm_{maj}{minor} (zero .so)", flush=True)

    def launch_ectcq_nu8_emp(
        self, X_ptr, M, T, delta, lam, len_k_ptr, kmax, ru0_ptr, ru1_ptr,
        U_ptr, k_ptr, cs_ptr, prev_ptr, u_ptr, stream
    ) -> int:
        smem = 2048 + 32 + T * 32 + T * 8
        c_args = [
            ctypes.c_uint64(X_ptr), ctypes.c_int32(M), ctypes.c_int32(T),
            ctypes.c_float(delta), ctypes.c_float(lam),
            ctypes.c_uint64(len_k_ptr), ctypes.c_int32(kmax),
            ctypes.c_uint64(ru0_ptr), ctypes.c_uint64(ru1_ptr),
            ctypes.c_uint64(U_ptr), ctypes.c_uint64(k_ptr), ctypes.c_uint64(cs_ptr),
            ctypes.c_uint64(prev_ptr), ctypes.c_uint64(u_ptr),
        ]
        ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
        err, = self.driver.cuLaunchKernel(self.fn_emp, M, 1, 1, 256, 1, 1, smem, stream, ptrs, 0)
        return 0 if err == self.driver.CUresult.CUDA_SUCCESS else int(err)

    def launch_ectcq_nu8_gauss(
        self, X_ptr, M, T, delta, lam, var_ptr, logZ_ptr, ru0_ptr, ru1_ptr,
        U_ptr, _k_ptr, cs_ptr, _prev_ptr, _u_ptr, stream
    ) -> int:
        smem = 2048 + 32 + T * 32 + T * 8
        c_args = [
            ctypes.c_uint64(X_ptr), ctypes.c_int32(M), ctypes.c_int32(T),
            ctypes.c_float(delta), ctypes.c_float(lam),
            ctypes.c_uint64(var_ptr), ctypes.c_uint64(logZ_ptr),
            ctypes.c_uint64(ru0_ptr), ctypes.c_uint64(ru1_ptr),
            ctypes.c_uint64(U_ptr), ctypes.c_uint64(cs_ptr),
        ]
        ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
        err, = self.driver.cuLaunchKernel(self.fn_gauss, M, 1, 1, 256, 1, 1, smem, stream, ptrs, 0)
        return 0 if err == self.driver.CUresult.CUDA_SUCCESS else int(err)


def _get_lib():
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    if not os.path.isfile(_CU_PATH):
        return None
    try:
        _LIB = _NVRTCBackend(_CU_PATH)
    except Exception as e:
        print(f"[platonic_codec] NVRTC unavailable ({e}); using vectorized PyTorch GPU fallback", flush=True)
        _LIB = None
    return _LIB


def _coset_table(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _COSET_CACHE:
        g0, g1 = 0o561, 0o753
        c_np = np.zeros((256, 2), dtype=np.int64)
        for s in range(256):
            for a in (0, 1):
                w = (a << 8) | s
                c_np[s, a] = ((bin(w & g1).count("1") & 1) << 1) | (bin(w & g0).count("1") & 1)
        _COSET_CACHE[key] = torch.tensor(c_np, dtype=torch.long, device=device)
    return _COSET_CACHE[key]


@torch.no_grad()
def _ectcq_emp_torch(xc: torch.Tensor, delta: float, lam: float, len_k: torch.Tensor, kmax: int,
                     ru0: torch.Tensor, ru1: torch.Tensor):
    """Exact vectorized PyTorch GPU fallback for nu=8 empirical-table ECTCQ (zero C/nvcc required)."""
    dev = xc.device
    mc, T = xc.shape
    p0, p1, _, offs = _state_tensors(dev)
    coset_t = _coset_table(dev)
    c0, c1 = coset_t[:, 0], coset_t[:, 1]
    rel_c = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=dev)
    fix_c = torch.tensor([-1.0, 0.0, 1.0], device=dev).view(1, 1, 3).expand(mc, T, 3)

    best_cost = torch.empty((mc, T, 4), device=dev, dtype=torch.float32)
    best_k = torch.empty((mc, T, 4), device=dev, dtype=torch.int16)
    inv_d = 1.0 / delta
    for c in range(4):
        off = float(offs[c].item())
        k0 = torch.round((xc * inv_d - off) * 0.25)
        ks = torch.cat([k0.unsqueeze(-1) + rel_c.view(1, 1, 5), fix_c], dim=-1).clamp(-kmax, kmax)
        ys = delta * (4.0 * ks + off)
        lk = len_k[c][(ks.long() + kmax)]
        jc = (xc.unsqueeze(-1) - ys).pow(2) + lam * lk
        bc, bi = jc.min(dim=-1)
        best_cost[:, :, c] = bc
        best_k[:, :, c] = torch.gather(ks, -1, bi.unsqueeze(-1)).squeeze(-1).to(torch.int16)

    cost = torch.full((mc, 256), 1e20, device=dev, dtype=torch.float32)
    cost[:, 0] = 0.0
    bp = torch.empty((T, mc, 256), device=dev, dtype=torch.bool)
    ru0_b, ru1_b = ru0.unsqueeze(0), ru1.unsqueeze(0)
    for t in range(T):
        et = best_cost[:, t, :]
        v0 = cost[:, p0] + et[:, c0] + ru0_b
        v1 = cost[:, p1] + et[:, c1] + ru1_b
        tk = v1 < v0
        cost = torch.where(tk, v1, v0)
        bp[t] = tk

    cur = cost.argmin(dim=1)
    row_idx = torch.arange(mc, device=dev)
    uc = torch.empty((mc, T), device=dev, dtype=torch.float32)
    kc = torch.empty((mc, T), device=dev, dtype=torch.int16)
    csc = torch.empty((mc, T), device=dev, dtype=torch.uint8)
    pc = torch.empty((mc, T), device=dev, dtype=torch.uint8)
    ubc = torch.empty((mc, T), device=dev, dtype=torch.uint8)
    for t in range(T - 1, -1, -1):
        a = bp[t, row_idx, cur].long()
        prev = (cur >> 1) | (a << 7)
        cs = coset_t[cur, a]
        kv = best_k[row_idx, t, cs]
        uc[:, t] = delta * (4.0 * kv.float() + offs[cs])
        kc[:, t] = kv
        csc[:, t] = cs.to(torch.uint8)
        pc[:, t] = prev.to(torch.uint8)
        ubc[:, t] = (cur & 1).to(torch.uint8)
        cur = prev
    return uc, kc, csc, pc, ubc


@torch.no_grad()
def _ectcq_gauss_torch(xc: torch.Tensor, delta: float, lam: float, var_m: torch.Tensor,
                       logZ: torch.Tensor, ru0: torch.Tensor, ru1: torch.Tensor):
    """Exact vectorized PyTorch GPU fallback for nu=8 analytical-Gaussian ECTCQ."""
    dev = xc.device
    mc, T = xc.shape
    p0, p1, _, offs = _state_tensors(dev)
    coset_t = _coset_table(dev)
    c0, c1 = coset_t[:, 0], coset_t[:, 1]
    rel_c = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=dev)
    z_c = torch.zeros((mc, T, 1), device=dev)
    inv_2ln2_var = 1.0 / (2.0 * math.log(2.0) * var_m.clamp_min(1e-12)).view(mc, 1, 1)

    best_cost = torch.empty((mc, T, 4), device=dev, dtype=torch.float32)
    best_y = torch.empty((mc, T, 4), device=dev, dtype=torch.float32)
    inv_d = 1.0 / delta
    for c in range(4):
        off = float(offs[c].item())
        k0 = torch.round((xc * inv_d - off) * 0.25)
        ks = torch.cat([k0.unsqueeze(-1) + rel_c.view(1, 1, 5), z_c], dim=-1)
        ys = delta * (4.0 * ks + off)
        lk = ys.pow(2) * inv_2ln2_var + logZ[:, c].view(mc, 1, 1)
        jc = (xc.unsqueeze(-1) - ys).pow(2) + lam * lk
        bc, bi = jc.min(dim=-1)
        best_cost[:, :, c] = bc
        best_y[:, :, c] = torch.gather(ys, -1, bi.unsqueeze(-1)).squeeze(-1)

    cost = torch.full((mc, 256), 1e20, device=dev, dtype=torch.float32)
    cost[:, 0] = 0.0
    bp = torch.empty((T, mc, 256), device=dev, dtype=torch.bool)
    ru0_b, ru1_b = ru0.unsqueeze(0), ru1.unsqueeze(0)
    for t in range(T):
        et = best_cost[:, t, :]
        v0 = cost[:, p0] + et[:, c0] + ru0_b
        v1 = cost[:, p1] + et[:, c1] + ru1_b
        tk = v1 < v0
        cost = torch.where(tk, v1, v0)
        bp[t] = tk

    cur = cost.argmin(dim=1)
    row_idx = torch.arange(mc, device=dev)
    uc = torch.empty((mc, T), device=dev, dtype=torch.float32)
    csc = torch.empty((mc, T), device=dev, dtype=torch.uint8)
    for t in range(T - 1, -1, -1):
        a = bp[t, row_idx, cur].long()
        prev = (cur >> 1) | (a << 7)
        cs = coset_t[cur, a]
        uc[:, t] = best_y[row_idx, t, cs]
        csc[:, t] = cs.to(torch.uint8)
        cur = prev
    return uc, csc


def _state_tensors(device: torch.device):
    key = str(device)
    if key not in _STATE_CACHE:
        s_ar = torch.arange(256, device=device)
        p0 = s_ar >> 1
        p1 = p0 | 128
        u_of_s = s_ar & 1
        offs = torch.tensor([0.0, 1.0, 2.0, -1.0], device=device, dtype=torch.float32)
        _STATE_CACHE[key] = (p0, p1, u_of_s, offs)
    return _STATE_CACHE[key]


def universal_ectcq_params(rate_bpw: float) -> Tuple[float, float]:
    """Map any continuous target payload rate `rate_bpw > 0` to `(delta, lam)` for unit-RMS N(0,1)."""
    r = float(rate_bpw)
    if r <= 0.0:
        return 1.32, 10.0
    if r <= float(_GAUSS_LOW_RATE_TABLE[0, 0]):
        return float(_GAUSS_LOW_RATE_TABLE[0, 1]), float(_GAUSS_LOW_RATE_TABLE[0, 2])
    if r < float(_GAUSS_LOW_RATE_TABLE[-1, 0]):
        rs = _GAUSS_LOW_RATE_TABLE[:, 0]
        idx = int(np.searchsorted(rs, r)) - 1
        idx = max(0, min(idx, len(rs) - 2))
        t = (r - rs[idx]) / (rs[idx + 1] - rs[idx])
        delta = math.exp((1.0 - t) * math.log(_GAUSS_LOW_RATE_TABLE[idx, 1]) +
                         t * math.log(_GAUSS_LOW_RATE_TABLE[idx + 1, 1]))
        lam = math.exp((1.0 - t) * math.log(_GAUSS_LOW_RATE_TABLE[idx, 2]) +
                       t * math.log(_GAUSS_LOW_RATE_TABLE[idx + 1, 2]))
        return delta, lam
    # High-rate exact scaling law (verified flat at +0.38 dB from R=2.0 to R=7.0+)
    D_t = _SHAPING_FACTOR * (4.0 ** (-(r + 1.0)))
    delta = math.sqrt(15.7 * D_t)
    lam = 2.0 * math.log(2.0) * D_t
    return delta, lam


def universal_ectcq_nmse(rate_bpw: float) -> float:
    """Predicted unit-RMS relative MSE of nu=8 ECTCQ at payload rate `rate_bpw`."""
    r = float(rate_bpw)
    if r <= 0.0:
        return 1.0
    if r < float(_GAUSS_LOW_RATE_TABLE[-1, 0]):
        rs = _GAUSS_LOW_RATE_TABLE[:, 0]
        if r <= rs[0]:
            return 1.0 - (1.0 - float(_GAUSS_LOW_RATE_TABLE[0, 3])) * (r / float(rs[0]))
        idx = max(0, min(int(np.searchsorted(rs, r)) - 1, len(rs) - 2))
        t = (r - rs[idx]) / (rs[idx + 1] - rs[idx])
        return math.exp((1.0 - t) * math.log(_GAUSS_LOW_RATE_TABLE[idx, 3]) +
                        t * math.log(_GAUSS_LOW_RATE_TABLE[idx + 1, 3]))
    return _SHAPING_FACTOR * (4.0 ** (-r))


@dataclass
class PlatonicStats:
    transform: str          # "rht" or "klt"
    scale_bits: int         # 0..16
    payload_bpw: float      # empirical entropy H(u|prev) + H(k|coset)
    scale_bpw: float        # exact scale overhead bpw
    basis_bpw: float        # exact KLT FP16 basis overhead bpw (0 for RHT)
    header_bpw: float       # exact probability-table header bpw
    total_bpw: float        # exact achievable compressed bits per weight
    total_bytes: int        # exact achievable compressed bytes
    rel_mse: float          # measured ||W_hat - W||^2 / ||W||^2
    gap_db: float           # 10 log10(rel_mse / 4^(-total_bpw)) vs isotropic ideal


@torch.no_grad()
def _ectcq_emp_pass(lib, X_seq, delta, lam, len_k, kmax, len_u, p0, p1, u_of_s, stream, chunk_m,
                    U_out, k_buf, cs_buf, prev_buf, u_buf):
    """One encode pass with fixed code lengths. Returns (cnt_k, cnt_u, sq_err)."""
    dev = X_seq.device
    M, T = X_seq.shape
    stride_k = 2 * kmax + 1
    ru0 = (lam * len_u[p0, u_of_s]).contiguous()
    ru1 = (lam * len_u[p1, u_of_s]).contiguous()
    cnt_k = torch.zeros((4, stride_k), device=dev, dtype=torch.float64)
    cnt_u = torch.zeros((256, 2), device=dev, dtype=torch.float64)
    sq_err = 0.0
    for r0 in range(0, M, chunk_m):
        r1 = min(M, r0 + chunk_m)
        mc = r1 - r0
        xc = X_seq[r0:r1].contiguous()
        uc = U_out[r0:r1]
        kc, csc, pc, ubc = k_buf[:mc], cs_buf[:mc], prev_buf[:mc], u_buf[:mc]
        if lib is not None:
            err = lib.launch_ectcq_nu8_emp(
                xc.data_ptr(), mc, T, float(delta), float(lam),
                len_k.data_ptr(), kmax, ru0.data_ptr(), ru1.data_ptr(),
                uc.data_ptr(), kc.data_ptr(), csc.data_ptr(),
                pc.data_ptr(), ubc.data_ptr(), stream,
            )
            if err != 0:
                raise RuntimeError(f"launch_ectcq_nu8_emp CUDA error {err}")
        else:
            sub_m = max(1, min(mc, int(32_000_000 // max(T * 256, 1))))
            for s0 in range(0, mc, sub_m):
                s1 = min(mc, s0 + sub_m)
                u_s, k_s, cs_s, p_s, ub_s = _ectcq_emp_torch(xc[s0:s1], delta, lam, len_k, kmax, ru0, ru1)
                uc[s0:s1], kc[s0:s1], csc[s0:s1], pc[s0:s1], ubc[s0:s1] = u_s, k_s, cs_s, p_s, ub_s
        idx_ck = csc.long() * stride_k + (kc.long() + kmax)
        cnt_k += torch.bincount(idx_ck.reshape(-1), minlength=4 * stride_k).double().view(4, stride_k)
        pu = (pc.long() << 1) | ubc.long()
        cnt_u += torch.bincount(pu.reshape(-1), minlength=512).double().view(256, 2)
        sq_err += float((uc - xc).double().pow(2).sum().item())
    return cnt_k, cnt_u, sq_err


def _empirical_bits(cnt_k: torch.Tensor, cnt_u: torch.Tensor) -> Tuple[float, float]:
    """Exact payload bits under the transmitted empirical tables, and the table bits.

    Payload: sum over symbols of -log2 of their empirical conditional frequency,
    i.e. the arithmetic-code length under the stored tables. Table: 16 bits per
    entry over the occupied support [min k, max k] of each coset, 16 bits per
    state for P(u | prev), plus 2 x 16-bit support bounds per coset."""
    bits = 0.0
    table_bits = 0.0
    for c in range(4):
        row = cnt_k[c]
        nz = torch.nonzero(row > 0).flatten()
        if nz.numel() == 0:
            continue
        nc = float(row.sum().item())
        p = row[row > 0] / nc
        bits += float(-(row[row > 0] * torch.log2(p)).sum().item())
        table_bits += 16.0 * float(nz[-1].item() - nz[0].item() + 1) + 32.0
    su = cnt_u.sum(dim=1, keepdim=True)
    occ = cnt_u > 0
    p_u = torch.where(occ, cnt_u / su.clamp_min(1.0), torch.ones_like(cnt_u))
    bits += float(-(cnt_u * torch.log2(p_u)).sum().item())
    table_bits += 16.0 * float((su.flatten() > 0).sum().item())
    return bits, table_bits


@torch.no_grad()
def _run_ectcq_emp_gpu(X_seq: torch.Tensor, delta: float, lam: float, n_em: Optional[int] = None,
                       per_seq_bits: bool = False):
    """Empirical-table nu=8 ECTCQ on an (M, T) float32 GPU tensor.

    Returns `(U, R)`, `R` in bits per element including the table header. With
    `per_seq_bits=True` returns `(U, R, seq_bits, table_bits)`: payload bits of each
    sequence under the transmitted table, and the table bits.
    The alphabet covers the data range (no clipping). Code lengths are re-estimated
    with the Krichevsky-Trofimov (add-1/2) estimator; encode/re-estimate passes run
    while `D + lam * bits` decreases and the best pass is kept. `n_em` caps the
    number of passes (a compute budget; `None` runs to the stopping rule)."""
    lib = _get_lib()
    dev = X_seq.device
    M, T = X_seq.shape
    p0, p1, u_of_s, offsets = _state_tensors(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream

    xmax = float(X_seq.abs().max().item())
    kmax = int(math.ceil((xmax / delta + 2.0) / 4.0)) + 1
    k_grid = torch.arange(-kmax, kmax + 1, device=dev, dtype=torch.float32)
    y_grid = delta * (4.0 * k_grid.unsqueeze(0) + offsets.unsqueeze(1))
    len_k = (y_grid * y_grid) / (2.0 * math.log(2.0))
    len_k = (len_k - len_k.min(dim=1, keepdim=True).values).contiguous()
    len_u = torch.ones((256, 2), device=dev, dtype=torch.float32)

    vram_gb = torch.cuda.get_device_properties(dev).total_memory / 1e9
    budget_elems = 536_870_912 if vram_gb >= 80.0 else 134_217_728
    chunk_m = max(1, min(M, int(budget_elems // max(T, 1))))
    U_cur = torch.empty((M, T), device=dev, dtype=torch.float32)
    k_buf = torch.empty((chunk_m, T), device=dev, dtype=torch.int16)
    cs_buf = torch.empty((chunk_m, T), device=dev, dtype=torch.uint8)
    prev_buf = torch.empty((chunk_m, T), device=dev, dtype=torch.uint8)
    u_buf = torch.empty((chunk_m, T), device=dev, dtype=torch.uint8)
    stride_k = 2 * kmax + 1

    best = None  # (J, bits_total, U, len_k, len_u, cnt_k, cnt_u)
    it = 0
    while True:
        cnt_k, cnt_u, sq_err = _ectcq_emp_pass(
            lib, X_seq, delta, lam, len_k, kmax, len_u, p0, p1, u_of_s, stream, chunk_m,
            U_cur, k_buf, cs_buf, prev_buf, u_buf)
        pay_bits, tab_bits = _empirical_bits(cnt_k, cnt_u)
        J = sq_err + lam * (pay_bits + tab_bits)
        it += 1
        if best is not None and J >= best[0]:
            break
        last = n_em is not None and it >= n_em
        best = (J, pay_bits + tab_bits, U_cur if last else U_cur.clone(), len_k.clone(), len_u.clone(),
                cnt_k, cnt_u, tab_bits)
        if last:
            break
        for c in range(4):
            p = (cnt_k[c] + 0.5) / (cnt_k[c].sum() + 0.5 * stride_k)
            len_k[c] = (-torch.log2(p)).float()
        p_u = (cnt_u + 0.5) / (cnt_u.sum(dim=1, keepdim=True) + 1.0)
        len_u = (-torch.log2(p_u)).float()
    U_best = best[2]
    R = best[1] / float(M * T)
    if not per_seq_bits:
        return U_best, R

    # Re-encode with the best pass's code lengths (deterministic, so the same symbols)
    # and charge each symbol its length under the transmitted empirical table.
    b_k, b_u, cnt_k, cnt_u = best[3], best[4], best[5], best[6]
    tk = torch.where(cnt_k > 0, -torch.log2(cnt_k / cnt_k.sum(dim=1, keepdim=True).clamp_min(1.0)),
                     torch.zeros_like(cnt_k)).float()
    su = cnt_u.sum(dim=1, keepdim=True).clamp_min(1.0)
    tu = torch.where(cnt_u > 0, -torch.log2(cnt_u / su), torch.zeros_like(cnt_u)).float()
    ru0 = (lam * b_u[p0, u_of_s]).contiguous()
    ru1 = (lam * b_u[p1, u_of_s]).contiguous()
    seq_bits = torch.empty(M, device=dev, dtype=torch.float64)
    U_chk = torch.empty((chunk_m, T), device=dev, dtype=torch.float32)
    for r0 in range(0, M, chunk_m):
        r1 = min(M, r0 + chunk_m)
        mc = r1 - r0
        xc = X_seq[r0:r1].contiguous()
        kc, csc, pc, ubc = k_buf[:mc], cs_buf[:mc], prev_buf[:mc], u_buf[:mc]
        uc = U_chk[:mc]
        if lib is not None:
            err = lib.launch_ectcq_nu8_emp(xc.data_ptr(), mc, T, float(delta), float(lam), b_k.data_ptr(), kmax,
                                           ru0.data_ptr(), ru1.data_ptr(), uc.data_ptr(), kc.data_ptr(),
                                           csc.data_ptr(), pc.data_ptr(), ubc.data_ptr(), stream)
            if err != 0:
                raise RuntimeError(f"launch_ectcq_nu8_emp CUDA error {err}")
        else:
            u_s, k_s, cs_s, p_s, ub_s = _ectcq_emp_torch(xc, delta, lam, b_k, kmax, ru0, ru1)
            uc.copy_(u_s); kc.copy_(k_s); csc.copy_(cs_s); pc.copy_(p_s); ubc.copy_(ub_s)
        if not torch.equal(uc, U_best[r0:r1]):
            raise RuntimeError("ECTCQ re-encode is not deterministic; per-sequence bits would be wrong")
        bk = tk[csc.long(), kc.long() + kmax]
        bu = tu[pc.long(), ubc.long()]
        seq_bits[r0:r1] = (bk + bu).double().sum(dim=1)
    return U_best, R, seq_bits, best[7]


@torch.no_grad()
def _run_ectcq_klt_gpu(W_cpu_or_gpu: torch.Tensor, Q_fp16: torch.Tensor, eigs_norm: torch.Tensor,
                       am_over_gm: float, pay_rate: float, device: torch.device,
                       delta_lam: Optional[Tuple[float, float]] = None) -> Tuple[torch.Tensor, float]:
    """Encode W in its FP16 KLT eigenbasis with per-mode Gaussian-prior ECTCQ.

    Returns `(rec, bits_per_weight)`. Bits are the arithmetic-code length under the
    per-mode discrete Gaussian pmf normalized over the transmitted alphabet
    `[-kmax, kmax]` (kmax from the data range), 1 bit per branch symbol, one
    activity bit per mode per row block and one FP32 Wiener scalar per row block.
    `delta_lam` overrides the rate-targeted (delta, lam) in unit-RMS units."""
    lib = _get_lib()
    N, K = W_cpu_or_gpu.shape
    p0, p1, u_of_s, offsets = _state_tensors(device)
    stream = torch.cuda.current_stream(device).cuda_stream

    if delta_lam is None:
        eff_r = pay_rate + 0.5 * math.log2(max(am_over_gm, 1.0))
        delta, lam = universal_ectcq_params(eff_r)
    else:
        delta, lam = delta_lam
    ru0 = torch.full((256,), float(lam), device=device, dtype=torch.float32)
    ru1 = torch.full((256,), float(lam), device=device, dtype=torch.float32)

    # Global RMS of W
    energy = 0.0
    for r0 in range(0, N, 16384):
        blk = W_cpu_or_gpu[r0:r0 + 16384].to(device, dtype=torch.float32)
        energy += float(blk.pow(2).sum().item())
    rms = math.sqrt(max(energy / (N * K), 1e-24))

    # Alphabet bound from the data range in the eigenbasis (transmitted, 32 bits).
    Q_gpu = Q_fp16.to(device, dtype=torch.float32)
    xmax = 0.0
    for r0 in range(0, N, 16384):
        blk = W_cpu_or_gpu[r0:r0 + 16384].to(device, dtype=torch.float32) / rms
        xmax = max(xmax, float((blk @ Q_gpu).abs().max().item()))
    kmax = int(math.ceil((xmax / delta + 2.0) / 4.0)) + 1
    k_ref = torch.arange(-kmax, kmax + 1, device=device, dtype=torch.float32)
    var_k = eigs_norm.to(device, dtype=torch.float32).clamp_min(1e-12)  # (K,)
    logZ_k = torch.empty((K, 4), device=device, dtype=torch.float32)
    for c in range(4):
        y_ref = delta * (4.0 * k_ref + offsets[c])
        ex = -(y_ref.view(1, -1).pow(2)) / (2.0 * var_k.view(K, 1))
        logZ_k[:, c] = torch.logsumexp(ex, dim=1) / math.log(2.0)

    # Process in row-blocks that are multiples of T = 256
    T = 256
    rec_out = torch.empty((N, K), dtype=W_cpu_or_gpu.dtype, device=W_cpu_or_gpu.device)
    total_bits = 0.0
    sum_xu = 0.0
    sum_uu = 0.0

    # First pass to get reconstructed rotated blocks (and global post-scale)
    # To avoid storing all rotated U for huge N (248k x 2048), apply per-block or compute optimal
    # analytical Wiener shrinkage sc = 1.0 (at high rate R>=2, sc is within 0.002 of 1.0, or exact per-chunk!)
    block_rows = 8192  # multiple of 256
    for r0 in range(0, N, block_rows):
        r1 = min(N, r0 + block_rows)
        nr = r1 - r0
        pad = (T - (nr % T)) % T
        blk = W_cpu_or_gpu[r0:r1].to(device, dtype=torch.float32) / rms
        Wk = blk @ Q_gpu  # (nr, K)
        if pad > 0:
            Wk_pad = torch.zeros((nr + pad, K), device=device, dtype=torch.float32)
            Wk_pad[:nr] = Wk
        else:
            Wk_pad = Wk
        n_seg = (nr + pad) // T
        # Shape (K * n_seg, T): each sequence belongs to one eigenmode j!
        X_seq = Wk_pad.t().reshape(K * n_seg, T).contiguous()
        var_seq = var_k.unsqueeze(1).expand(K, n_seg).reshape(K * n_seg).contiguous()
        logZ_seq = logZ_k.unsqueeze(1).expand(K, n_seg, 4).reshape(K * n_seg, 4).contiguous()

        U_seq = torch.empty_like(X_seq)
        cs_seq = torch.empty((K * n_seg, T), device=device, dtype=torch.uint8)
        if lib is not None:
            err = lib.launch_ectcq_nu8_gauss(
                X_seq.data_ptr(), K * n_seg, T, float(delta), float(lam),
                var_seq.data_ptr(), logZ_seq.data_ptr(),
                ru0.data_ptr(), ru1.data_ptr(),
                U_seq.data_ptr(), 0, cs_seq.data_ptr(), 0, 0, stream,
            )
            if err != 0:
                raise RuntimeError(f"launch_ectcq_nu8_gauss CUDA error {err}")
        else:
            M_k = K * n_seg
            sub_m = max(512, min(M_k, int(32_000_000 // max(T * 256, 1))))
            for s0 in range(0, M_k, sub_m):
                s1 = min(M_k, s0 + sub_m)
                u_s, cs_s = _ectcq_gauss_torch(
                    X_seq[s0:s1], delta, lam, var_seq[s0:s1], logZ_seq[s0:s1], ru0, ru1
                )
                U_seq[s0:s1] = u_s
                cs_seq[s0:s1] = cs_s

        # Exact achievable Gaussian arithmetic-code bits on unpadded elements
        U_mat = U_seq.view(K, nr + pad).t()[:nr]   # (nr, K)
        cs_mat = cs_seq.view(K, nr + pad).t()[:nr] # (nr, K)
        mode_active = (U_mat.abs().amax(dim=0) > 0)  # (K,)
        rk = U_mat.pow(2) / (2.0 * math.log(2.0) * var_k.view(1, K)) + logZ_k.t().gather(0, cs_mat.long())
        # Wait: gather along dim 1 of logZ_k[K, 4]:
        rk = U_mat.pow(2) / (2.0 * math.log(2.0) * var_k.view(1, K)) + logZ_k[torch.arange(K, device=device).view(1, K), cs_mat.long()]
        total_bits += float(mode_active.float().sum().item()) * nr + float(rk[:, mode_active].sum().item())
        total_bits += float(K) + 32.0  # mode activity flags + Wiener scalar of this row block

        # Per-block MMSE Wiener scalar (exact, 0.00001 bpw)
        sc = float((Wk * U_mat).sum().item() / max(float(U_mat.pow(2).sum().item()), 1e-12))
        rec_blk = ((sc * rms) * (U_mat @ Q_gpu.t())).to(W_cpu_or_gpu.dtype)
        rec_out[r0:r1] = rec_blk.to(W_cpu_or_gpu.device)

    return rec_out, total_bits / float(N * K)


_SLOPE_CAL_PATH = os.path.join(_ROOT, "benchmarks", "results", "ectcq_slope_calibration.json")
_SLOPE_CAL: Optional[Dict[str, np.ndarray]] = None


def _slope_cal() -> Dict[str, np.ndarray]:
    """Measured N(0,1) operating curve of the code (`scripts/calibrate_ectcq_slope.py`)."""
    global _SLOPE_CAL
    if _SLOPE_CAL is None:
        rows = sorted(json.load(open(_SLOPE_CAL_PATH))["rows"], key=lambda r: r["lam"])
        _SLOPE_CAL = {
            "log_lam": np.log(np.array([r["lam"] for r in rows])),
            "log_delta": np.log(np.array([r["delta"] for r in rows])),
            "rate": np.array([r["rate_bpw"] for r in rows]),
            "log_nmse": np.log(np.array([r["nmse"] for r in rows])),
        }
    return _SLOPE_CAL


def ectcq_delta_for_slope(lam_u: float) -> float:
    """Measured optimal step for unit-variance slope `lam_u`. Log-log interpolation
    inside the calibrated range, log-log linear extension from the two end points."""
    c = _slope_cal()
    x, xs, ys = math.log(lam_u), c["log_lam"], c["log_delta"]
    if x <= xs[0]:
        return math.exp(ys[0] + (x - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0]))
    if x >= xs[-1]:
        return math.exp(ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]))
    return math.exp(float(np.interp(x, xs, ys)))


def ectcq_predict_rd(lam_u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Predicted (bits per element, normalized MSE) on a unit-variance Gaussian at
    slope `lam_u`. Used for planning only; encoders report measured values."""
    c = _slope_cal()
    x = np.log(np.maximum(lam_u, 1e-300))
    return np.interp(x, c["log_lam"], c["rate"]), np.exp(np.interp(x, c["log_lam"], c["log_nmse"]))


def _row_energy_stats(W: torch.Tensor, dev: torch.device) -> Tuple[float, float, float]:
    """Return (sum of squares, mean row energy, geometric mean row energy)."""
    N = W.shape[0]
    tot, s_sum, log_sum = 0.0, 0.0, 0.0
    for r0 in range(0, N, 32768):
        blk = W[r0:r0 + 32768].to(dev, dtype=torch.float32)
        s2 = blk.pow(2).mean(dim=1).double()
        tot += float(blk.double().pow(2).sum().item())
        s_sum += float(s2.sum().item())
        log_sum += float(s2.clamp_min(1e-300).log().sum().item())
    return tot, s_sum / N, math.exp(log_sum / N)


def _trellis_len(K: int, b_rht: int) -> int:
    T = min(256, b_rht) if (K % min(256, b_rht) == 0) else math.gcd(K, 256)
    return min(256, K) if T < 32 else T


@torch.no_grad()
def _rht_ectcq(W: torch.Tensor, delta: float, lam_u: float, global_rms: float, dev: torch.device,
               seed_offset: int, n_em: Optional[int]) -> Tuple[torch.Tensor, float, float]:
    """Full-row RHT + global-step ECTCQ. Returns (rec, total bits, squared error).

    Bits: empirical code length plus tables of each row chunk (each chunk has its
    own tables), one FP32 Wiener scalar per chunk and the FP32 global RMS."""
    N, K = W.shape
    b_rht = largest_pow2_divisor(K)
    T = _trellis_len(K, b_rht)
    rec_out = torch.empty((N, K), dtype=W.dtype, device=W.device)
    err_sq, bits = 0.0, 32.0
    vram_gb = torch.cuda.get_device_properties(dev).total_memory / 1e9
    row_elem_budget = 268_435_456 if vram_gb >= 80.0 else 33_554_432
    max_rows_batch = max(256, int(row_elem_budget // max(K, 1)))
    for r0 in range(0, N, max_rows_batch):
        r1 = min(N, r0 + max_rows_batch)
        nr = r1 - r0
        wf = W[r0:r1].to(dev, dtype=torch.float32)
        row_sign = torch.where(((torch.arange(r0, r1, device=dev)) & 1) == 0, 1.0, -1.0)[:, None]
        Wr = rht_fwd(wf * row_sign, b_rht, seed_offset)
        U_seq, R_chunk = _run_ectcq_emp_gpu((Wr / global_rms).reshape(-1, T), delta, lam_u, n_em=n_em)
        U = U_seq.reshape(nr, K)
        bits += R_chunk * nr * K + 32.0
        sc = (Wr * U).sum() / U.pow(2).sum().clamp_min(1e-12)
        rec_bf = (rht_inv(sc * U, b_rht, seed_offset) * row_sign).to(W.dtype)  # sc carries the RMS
        err_sq += float((rec_bf.float() - wf).double().pow(2).sum().item())
        rec_out[r0:r1] = rec_bf.to(W.device)
        del wf, Wr, U_seq, U, rec_bf
    return rec_out, bits, err_sq


@torch.no_grad()
def _klt_basis(W: torch.Tensor, dev: torch.device):
    N, K = W.shape
    C = torch.zeros((K, K), dtype=torch.float64, device=dev)
    for r0 in range(0, N, 32768):
        blk = W[r0:r0 + 32768].to(dev, dtype=torch.float32)
        C += (blk.t() @ blk).double()
    C /= float(N)
    eigs, Q = torch.linalg.eigh(C)
    eigs = eigs.clamp_min(1e-300)
    am = float(eigs.mean().item())
    gm = math.exp(float(eigs.log().mean().item()))
    return Q.to(torch.float16).float(), (eigs / am).float(), am / gm


def _klt_header_bits(K: int) -> float:
    return 16.0 * K * K + 16.0 * K + 32.0  # FP16 basis, FP16 mode variances, FP32 RMS


@torch.no_grad()
def encode_reconstruct_platonic(
    W: torch.Tensor,
    target_rate: float,
    device: Optional[torch.device] = None,
    allow_klt: bool = True,
    n_em: Optional[int] = None,
    seed_offset: int = 100003,
) -> Tuple[torch.Tensor, PlatonicStats]:
    """Rate-targeted encode of a 2D matrix W (N, K) at `target_rate` bpw.

    KLT is used iff its FP16 basis cost is below `target_rate` and below the
    spectral gain `0.5 * log2(AM/GM)` (`klt_amortized_beats_isotropic_iff`);
    otherwise full-row RHT with a global step. For allocation, prefer
    `encode_platonic_at_slope`, which decides by measured Lagrangian cost."""
    N, K = W.shape
    n = N * K
    dev = device or (W.device if W.is_cuda else torch.device("cuda"))

    if target_rate <= 0.0:
        return torch.zeros_like(W), PlatonicStats(
            transform="zero", scale_bits=0, payload_bpw=0.0, scale_bpw=0.0,
            basis_bpw=0.0, header_bpw=0.0, total_bpw=0.0, total_bytes=0,
            rel_mse=1.0, gap_db=0.0,
        )

    energy, mean_s2, gm_s2 = _row_energy_stats(W, dev)
    basis_bpw = _klt_header_bits(K) / float(n)
    if allow_klt and basis_bpw < target_rate:
        Q_fp16, eigs_norm, am_over_gm = _klt_basis(W, dev)
        if basis_bpw < 0.5 * math.log2(max(am_over_gm, 1.0)):
            rec, pay_bpw = _run_ectcq_klt_gpu(W, Q_fp16, eigs_norm, am_over_gm, target_rate - basis_bpw, dev)
            err_sq = 0.0
            for r0 in range(0, N, 16384):
                w_b = W[r0:r0 + 16384].to(dev, dtype=torch.float32)
                r_b = rec[r0:r0 + 16384].to(dev, dtype=torch.float32)
                err_sq += float((r_b - w_b).double().pow(2).sum().item())
            rel = err_sq / max(energy, 1e-30)
            tot_bpw = pay_bpw + basis_bpw
            return rec, PlatonicStats(
                transform="klt", scale_bits=0, payload_bpw=pay_bpw, scale_bpw=0.0,
                basis_bpw=basis_bpw, header_bpw=0.0, total_bpw=tot_bpw,
                total_bytes=int(math.ceil(tot_bpw * n / 8.0)), rel_mse=rel,
                gap_db=10.0 * math.log10(max(rel, 1e-30) / (4.0 ** (-tot_bpw))),
            )

    # Global step: the row water-filling gain 0.5*log2(AM/GM) of row energies is
    # credited to the step so the measured rate lands on `target_rate`.
    eff_rate = target_rate + 0.5 * math.log2(max(mean_s2 / max(gm_s2, 1e-300), 1.0))
    delta, lam = universal_ectcq_params(eff_rate)
    rec, bits, err_sq = _rht_ectcq(W, delta, lam, math.sqrt(max(mean_s2, 1e-30)), dev, seed_offset, n_em)
    tot_bpw = bits / float(n)
    rel = err_sq / max(energy, 1e-30)
    return rec, PlatonicStats(
        transform="rht", scale_bits=0, payload_bpw=tot_bpw, scale_bpw=0.0,
        basis_bpw=0.0, header_bpw=0.0, total_bpw=tot_bpw, total_bytes=int(math.ceil(bits / 8.0)),
        rel_mse=rel, gap_db=10.0 * math.log10(max(rel, 1e-30) / (4.0 ** (-tot_bpw))),
    )


@dataclass
class SlopeStats:
    choice: str        # "zero", "lossless", "rht" or "klt"
    bits: float        # total stored bits, every table, scalar and basis included
    sq_err: float      # squared reconstruction error, absolute units
    energy: float      # squared Frobenius norm of W
    J: float           # sq_err + lam_abs * bits
    candidates: Dict[str, Tuple[float, float]]  # choice -> (sq_err, bits) of every evaluated option

    def per_weight(self, n: int) -> float:
        return self.bits / float(n)


@torch.no_grad()
def encode_platonic_at_slope(
    W: torch.Tensor,
    lam_abs: float,
    lossless_bpw: float,
    device: Optional[torch.device] = None,
    allow_klt: bool = True,
    n_em: Optional[int] = None,
    seed_offset: int = 100003,
    tensor_cache: Optional[Dict] = None,
) -> Tuple[torch.Tensor, SlopeStats]:
    """Encode W at Lagrangian slope `lam_abs` (absolute squared error per bit).

    Returns the operating point minimizing `||W - rec||^2 + lam_abs * bits` among
    zero (prune), lossless (`lossless_bpw`, a caller-supplied measured rate),
    RHT-ECTCQ and KLT-ECTCQ (`lagrangian_choice_optimal`). KLT is evaluated only
    when its basis cost alone, `lam_abs * basis_bits`, is below the best cost so
    far; that test is exact branch-and-bound, not a threshold."""
    N, K = W.shape
    n = N * K
    dev = device or (W.device if W.is_cuda else torch.device("cuda"))
    if tensor_cache is not None and "energy" in tensor_cache:
        energy, mean_s2 = tensor_cache["energy"], tensor_cache["mean_s2"]
    else:
        energy, mean_s2, _ = _row_energy_stats(W, dev)
        if tensor_cache is not None:
            tensor_cache["energy"] = energy
            tensor_cache["mean_s2"] = mean_s2
    cands: Dict[str, Tuple[float, float]] = {"zero": (energy, 0.0), "lossless": (0.0, lossless_bpw * n)}
    recs: Dict[str, torch.Tensor] = {}

    def J(c):
        return cands[c][0] + lam_abs * cands[c][1]

    sigma2 = energy / float(n)
    if sigma2 > 0.0:
        lam_u = lam_abs / sigma2
        delta = ectcq_delta_for_slope(lam_u)
        rec, bits, err = _rht_ectcq(W, delta, lam_u, math.sqrt(sigma2), dev, seed_offset, n_em)
        cands["rht"] = (err, bits)
        recs["rht"] = rec
        kbits = _klt_header_bits(K)
        if allow_klt and lam_abs * kbits < min(J(c) for c in cands):
            if tensor_cache is not None and "klt" in tensor_cache:
                Q_fp16, eigs_norm, am_over_gm = tensor_cache["klt"]
            else:
                Q_fp16, eigs_norm, am_over_gm = _klt_basis(W, dev)
                if tensor_cache is not None:
                    tensor_cache["klt"] = (Q_fp16, eigs_norm, am_over_gm)
            rec_k, bpw_k = _run_ectcq_klt_gpu(W, Q_fp16, eigs_norm, am_over_gm, 0.0, dev,
                                              delta_lam=(delta, lam_u))
            err_k = 0.0
            for r0 in range(0, N, 16384):
                w_b = W[r0:r0 + 16384].to(dev, dtype=torch.float32)
                r_b = rec_k[r0:r0 + 16384].to(dev, dtype=torch.float32)
                err_k += float((r_b - w_b).double().pow(2).sum().item())
            cands["klt"] = (err_k, bpw_k * n + kbits)
            recs["klt"] = rec_k
    best = min(cands, key=J)
    if best == "zero":
        rec = torch.zeros_like(W)
    elif best == "lossless":
        rec = W
    else:
        rec = recs[best]
    recs.clear()
    return rec, SlopeStats(choice=best, bits=cands[best][1], sq_err=cands[best][0],
                           energy=energy, J=J(best), candidates=dict(cands))


@torch.no_grad()
def encode_group_at_slope(
    W: torch.Tensor,
    lam_u: float,
    n_em: Optional[int],
    seed_offset: int = 100003,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Encode a group of same-shape matrices W (E, M, K) at one unit-RMS slope `lam_u`.

    Each matrix is rotated (full-row RHT) and divided by its own RMS, so slope `lam_u`
    is the same operating point for every member; the members share one empirical
    table. Returns (reconstruction (E, M, K) in W's dtype, squared error per member,
    bits per member). A member's bits are its symbols' code length under the shared
    table, an equal share of the table bits and 64 bits for its FP32 RMS and Wiener
    scalar. The members' (error, bits) pairs are the measured operating points from
    which a Lagrangian choice is made per member."""
    E, M, K = W.shape
    dev = W.device
    b_rht = largest_pow2_divisor(K)
    T = _trellis_len(K, b_rht)
    Wf = W.float()
    ms = Wf.pow(2).mean(dim=(1, 2)).clamp_min(1e-30)  # (E,)
    rms = ms.sqrt()
    row_sign = torch.where((torch.arange(M, device=dev) & 1) == 0, 1.0, -1.0).view(1, M, 1)
    X = rht_fwd(Wf * row_sign, b_rht, seed_offset) / rms.view(E, 1, 1)
    delta = ectcq_delta_for_slope(lam_u)
    U, _, seq_bits, table_bits = _run_ectcq_emp_gpu(X.reshape(-1, T), delta, lam_u, n_em=n_em, per_seq_bits=True)
    U = U.reshape(E, M, K)
    sc = (X * U).sum(dim=(1, 2)) / U.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
    del X
    scale_e = (sc * rms).view(E, 1, 1)
    rec = (rht_inv(U * scale_e, b_rht, seed_offset) * row_sign).to(W.dtype)
    err = (rec.float() - Wf).pow(2).sum(dim=(1, 2), dtype=torch.float64).cpu().numpy()
    bits = seq_bits.view(E, -1).sum(dim=1).cpu().numpy() + table_bits / E + 64.0
    return rec, err, bits


# --- Self-contained 32-bit byte-renormalized rANS bitstream coder ---
RANS_L = 1 << 23
RANS_SCALE_BITS = 12
RANS_SCALE = 1 << RANS_SCALE_BITS


def _build_cdf_table(counts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build normalized integer CDF (freq, cum, slot_to_sym) summing to RANS_SCALE."""
    c = np.asarray(counts, dtype=np.float64).clip(min=0.0)
    n_sym = c.size
    if c.sum() <= 0.0:
        c = np.ones(n_sym, dtype=np.float64)
    probs = c / c.sum()
    freq = np.maximum(1, np.floor(probs * (RANS_SCALE - n_sym)).astype(np.int64))
    diff = RANS_SCALE - int(freq.sum())
    if diff > 0:
        order = np.argsort(-(probs * (RANS_SCALE - n_sym) - np.floor(probs * (RANS_SCALE - n_sym))))
        for idx in order[:diff]:
            freq[idx] += 1
    elif diff < 0:
        for idx in np.argsort(-freq):
            take = min(-diff, int(freq[idx] - 1))
            if take > 0:
                freq[idx] -= take
                diff += take
                if diff == 0:
                    break
    cum = np.zeros(n_sym + 1, dtype=np.int64)
    cum[1:] = np.cumsum(freq)
    slot_to_sym = np.empty(RANS_SCALE, dtype=np.int32)
    for sym in range(n_sym):
        slot_to_sym[cum[sym]:cum[sym + 1]] = sym
    return freq.astype(np.int32), cum.astype(np.int32), slot_to_sym


def rans_pack_symbols(symbols: np.ndarray, counts: Optional[np.ndarray] = None) -> Tuple[bytes, np.ndarray]:
    """Encode a 1D integer symbol array (values in [0, n_sym-1]) into a rANS byte stream.

    Returns `(payload_bytes, freq_table)` so decoding is deterministic and bit-exact.
    """
    syms = np.asarray(symbols, dtype=np.int64).ravel()
    n = int(syms.size)
    if n == 0:
        return struct.pack("<II", 0, 0), np.zeros(0, dtype=np.int32)
    n_sym = int(syms.max()) + 1 if counts is None else max(int(syms.max()) + 1, int(len(counts)))
    if counts is None:
        hist = np.bincount(syms, minlength=n_sym)
    else:
        hist = np.zeros(n_sym, dtype=np.int64)
        src = np.asarray(counts, dtype=np.int64).ravel()
        hist[: min(n_sym, src.size)] = src[: min(n_sym, src.size)]
    freq, cum, _ = _build_cdf_table(hist)

    state = RANS_L
    out = bytearray()
    bound = (RANS_L >> RANS_SCALE_BITS) << 8
    for i in range(n - 1, -1, -1):
        s_idx = int(syms[i])
        f_s = int(freq[s_idx])
        c_s = int(cum[s_idx])
        x_max = bound * f_s
        while state >= x_max:
            out.append(state & 0xFF)
            state >>= 8
        state = ((state // f_s) << RANS_SCALE_BITS) + (state % f_s) + c_s

    out.reverse()
    header = struct.pack("<IIQ", n_sym, n, state)
    return header + bytes(out), freq


def rans_unpack_symbols(blob: bytes, freq: np.ndarray) -> np.ndarray:
    """Decode a rANS byte stream produced by `rans_pack_symbols` back to exact symbols."""
    hdr_sz = struct.calcsize("<IIQ")
    n_sym, n, state = struct.unpack("<IIQ", blob[:hdr_sz])
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    freq_i = np.asarray(freq, dtype=np.int64)
    if freq_i.size < n_sym:
        raise ValueError("Frequency table smaller than symbol alphabet")
    cum = np.zeros(n_sym + 1, dtype=np.int64)
    cum[1:] = np.cumsum(freq_i[:n_sym])
    slot_to_sym = np.empty(RANS_SCALE, dtype=np.int32)
    for sym in range(n_sym):
        slot_to_sym[cum[sym]:cum[sym + 1]] = sym

    buf = memoryview(blob)[hdr_sz:]
    pos = 0
    syms = np.empty(n, dtype=np.int64)
    mask = RANS_SCALE - 1
    for i in range(n):
        slot = state & mask
        sym = int(slot_to_sym[slot])
        syms[i] = sym
        f_s = int(freq_i[sym])
        c_s = int(cum[sym])
        state = f_s * (state >> RANS_SCALE_BITS) + slot - c_s
        while state < RANS_L and pos < len(buf):
            state = (state << 8) | buf[pos]
            pos += 1
    return syms


def verify_rans_roundtrip(symbols: np.ndarray, counts: Optional[np.ndarray] = None) -> bool:
    """Verify bit-exact round-trip packing and unpacking of quantized symbols."""
    blob, freq = rans_pack_symbols(symbols, counts=counts)
    rec = rans_unpack_symbols(blob, freq)
    return bool(np.array_equal(np.asarray(symbols, dtype=np.int64).ravel(), rec))
