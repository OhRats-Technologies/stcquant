"""Bit-exact GPU-accelerated rANS bitstream packer and unpacker for Water ECTCQ.

Compiles `kernels/rans.cu` in-memory via NVRTC (zero `.so` binaries on disk).
Every packed tensor is stored as a flat dictionary of PyTorch tensors suitable for
direct `safetensors.torch.save_file` serialization and bit-exact GPU reconstruction.
"""
import ctypes
import math
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from water.codecs.rht import largest_pow2_divisor, rht2_inv, rht_fwd, rht_inv
from water.codecs.ectcq import (
    _ectcq_emp_pass,
    _ectcq_emp_torch,
    _empirical_bits,
    _get_lib as _get_ectcq_lib,
    _row_energy_stats,
    _state_tensors,
    _trellis_len,
    ectcq_delta_for_slope,
)

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_RANS_CU = os.path.join(_ROOT, "kernels", "rans.cu")
_RANS_LIB = None


class _NVRTCRansBackend:
    """In-memory NVRTC compiler + CUDA driver launcher for `kernels/rans.cu`."""

    def __init__(self, cu_path: str):
        from cuda.bindings import driver, nvrtc

        self.driver = driver
        maj, minor = torch.cuda.get_device_capability()
        src = open(cu_path, "rb").read()
        err, prog = nvrtc.nvrtcCreateProgram(src, b"rans.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram(rans) failed: {err}")
        opts = [f"--gpu-architecture=compute_{maj}{minor}".encode()]
        err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, log_sz = nvrtc.nvrtcGetProgramLogSize(prog)
            log = bytearray(log_sz)
            nvrtc.nvrtcGetProgramLog(prog, log)
            nvrtc.nvrtcDestroyProgram(prog)
            raise RuntimeError(f"NVRTC compile(rans) failed:\n{log.decode(errors='replace')}")
        _, ptx_sz = nvrtc.nvrtcGetPTXSize(prog)
        ptx = bytearray(ptx_sz)
        nvrtc.nvrtcGetPTX(prog, ptx)
        nvrtc.nvrtcDestroyProgram(prog)

        err, self.mod = driver.cuModuleLoadData(bytes(ptx))
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleLoadData(rans) failed: {err}")
        err, self.fn_enc = driver.cuModuleGetFunction(self.mod, b"rans_encode_kernel")
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleGetFunction(enc) failed: {err}")
        err, self.fn_dec = driver.cuModuleGetFunction(self.mod, b"rans_decode_kernel")
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleGetFunction(dec) failed: {err}")

    def launch_encode(
        self, u_ptr, prev_ptr, k_ptr, cs_ptr, M, T, kmax, stride_k, k_bits, n_lanes,
        freq_u0_ptr, freq_k_ptr, cum_k_ptr, lane_buf_ptr, max_lane_bytes,
        lane_states_ptr, lane_lengths_ptr, stream,
    ) -> None:
        c_args = [
            ctypes.c_uint64(u_ptr), ctypes.c_uint64(prev_ptr),
            ctypes.c_uint64(k_ptr), ctypes.c_uint64(cs_ptr),
            ctypes.c_int32(M), ctypes.c_int32(T), ctypes.c_int32(kmax),
            ctypes.c_int32(stride_k), ctypes.c_int32(k_bits), ctypes.c_int32(n_lanes),
            ctypes.c_uint64(freq_u0_ptr), ctypes.c_uint64(freq_k_ptr), ctypes.c_uint64(cum_k_ptr),
            ctypes.c_uint64(lane_buf_ptr), ctypes.c_int32(max_lane_bytes),
            ctypes.c_uint64(lane_states_ptr), ctypes.c_uint64(lane_lengths_ptr),
        ]
        ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
        threads = 128
        blocks = (n_lanes + threads - 1) // threads
        err, = self.driver.cuLaunchKernel(self.fn_enc, blocks, 1, 1, threads, 1, 1, 0, stream, ptrs, 0)
        if err != self.driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"rans_encode_kernel failed: {err}")

    def launch_decode(
        self, payload_ptr, lane_offs_ptr, lane_states_ptr, M, T, kmax, stride_k, k_bits, n_lanes,
        delta, freq_u0_ptr, freq_k_ptr, cum_k_ptr, lut_k_ptr, U_out_ptr, stream,
    ) -> None:
        c_args = [
            ctypes.c_uint64(payload_ptr), ctypes.c_uint64(lane_offs_ptr), ctypes.c_uint64(lane_states_ptr),
            ctypes.c_int32(M), ctypes.c_int32(T), ctypes.c_int32(kmax),
            ctypes.c_int32(stride_k), ctypes.c_int32(k_bits), ctypes.c_int32(n_lanes), ctypes.c_float(delta),
            ctypes.c_uint64(freq_u0_ptr), ctypes.c_uint64(freq_k_ptr),
            ctypes.c_uint64(cum_k_ptr), ctypes.c_uint64(lut_k_ptr),
            ctypes.c_uint64(U_out_ptr),
        ]
        ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
        threads = 128
        blocks = (n_lanes + threads - 1) // threads
        err, = self.driver.cuLaunchKernel(self.fn_dec, blocks, 1, 1, threads, 1, 1, 0, stream, ptrs, 0)
        if err != self.driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"rans_decode_kernel failed: {err}")


def _get_rans_lib() -> _NVRTCRansBackend:
    global _RANS_LIB
    if _RANS_LIB is None:
        _RANS_LIB = _NVRTCRansBackend(_RANS_CU)
    return _RANS_LIB


# Precision of the k | coset tables. 2^16 slots hold every alphabet an int16 trellis
# index can produce (stride_k = 2 * kmax + 1 <= 65535), so the table is always valid.
K_TABLE_BITS = 16
KMAX_LIMIT = 32767


def _k_table(counts: np.ndarray, bits: int) -> np.ndarray:
    """Integer frequencies summing to 2^bits; observed symbols get at least 1, unobserved 0."""
    scale = 1 << bits
    c = np.asarray(counts, dtype=np.float64).clip(min=0.0)
    obs = c > 0
    n_obs = int(obs.sum())
    freq = np.zeros(c.size, dtype=np.int64)
    if n_obs == 0:
        freq[c.size // 2] = scale
        return freq
    if n_obs > scale:
        raise ValueError(f"{n_obs} observed symbols exceed the {bits}-bit rANS table")
    p = c / c.sum()
    freq[obs] = np.maximum(1, np.floor(p[obs] * (scale - n_obs)).astype(np.int64))
    diff = scale - int(freq.sum())
    idx_obs = np.flatnonzero(obs)
    if diff > 0:
        frac = p[idx_obs] * (scale - n_obs) - np.floor(p[idx_obs] * (scale - n_obs))
        order = idx_obs[np.argsort(-frac)]
        np.add.at(freq, order[np.arange(diff) % order.size], 1)
    while diff < 0:
        i = int(np.argmax(freq))
        take = min(-diff, int(freq[i]) - 1)
        freq[i] -= take
        diff += take
    assert int(freq.sum()) == scale
    return freq


def _build_conditional_tables(
    cnt_u: np.ndarray, cnt_k: np.ndarray, bits: int = K_TABLE_BITS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """rANS tables from empirical counts:
      freq_u0: (256,) uint16 in [1, 4095], 12-bit binary context u | prev_state
      freq_k : (4, stride_k) int32 summing to 2^bits per coset
      cum_k  : (4, stride_k) int32
    """
    tot_u = cnt_u[:, 0] + cnt_u[:, 1]
    p0 = np.where(tot_u > 0, cnt_u[:, 0] / np.maximum(tot_u, 1.0), 0.5)
    freq_u0 = np.clip(np.rint(p0 * 4096.0).astype(np.int64), 1, 4095).astype(np.uint16)
    stride_k = cnt_k.shape[1]
    freq_k = np.empty((4, stride_k), dtype=np.int32)
    cum_k = np.zeros((4, stride_k), dtype=np.int32)
    for c in range(4):
        f = _k_table(cnt_k[c], bits)
        freq_k[c] = f
        cum_k[c, 1:] = np.cumsum(f)[:-1]
    return freq_u0, freq_k, cum_k


def _k_lut(freq_k: np.ndarray, bits: int) -> np.ndarray:
    lut = np.empty((4, 1 << bits), dtype=np.uint16)
    for c in range(4):
        lut[c] = np.repeat(np.arange(freq_k.shape[1], dtype=np.uint16), freq_k[c].astype(np.int64))
    return lut


@torch.no_grad()
def pack_rht_ectcq(
    W: torch.Tensor,
    lam_u: float,
    n_em: int,
    seed_offset: int = 100003,
    n_lanes: int = 256,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, Dict[str, float]]:
    """Quantize 2D matrix W (N, K) with full-row RHT + nu=8 ECTCQ and pack into GPU rANS bytes.

    Returns `(packed_tensors, rec_bf16, stats)` where `unpack_rht_ectcq(packed_tensors)`
    reconstructs `rec_bf16` bit-for-bit identically.
    """
    N, K = W.shape
    dev = device or (W.device if W.is_cuda else torch.device("cuda"))
    b_rht = largest_pow2_divisor(K)
    T = _trellis_len(K, b_rht)
    delta = ectcq_delta_for_slope(lam_u)

    Wf = W.to(dev, dtype=torch.float32)
    energy = float(Wf.double().pow(2).sum().item())
    global_rms = math.sqrt(max(energy / float(N * K), 1e-30))
    row_sign = torch.where((torch.arange(N, device=dev) & 1) == 0, 1.0, -1.0)[:, None]
    Wr = rht_fwd(Wf * row_sign, b_rht, seed_offset)
    X_seq = (Wr / global_rms).reshape(-1, T).contiguous()
    M = X_seq.shape[0]

    # 1. Run EM passes to find optimal (len_k, len_u) tables
    ectcq_lib = _get_ectcq_lib()
    p0, p1, u_of_s, offsets = _state_tensors(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    xmax = float(X_seq.abs().max().item())
    kmax = int(math.ceil((xmax / delta + 2.0) / 4.0)) + 1
    if kmax > KMAX_LIMIT:
        raise ValueError(f"kmax={kmax} exceeds the int16 trellis index range; store this tensor losslessly")
    stride_k = 2 * kmax + 1
    k_grid = torch.arange(-kmax, kmax + 1, device=dev, dtype=torch.float32)
    y_grid = delta * (4.0 * k_grid.unsqueeze(0) + offsets.unsqueeze(1))
    len_k = (y_grid * y_grid) / (2.0 * math.log(2.0))
    len_k = (len_k - len_k.min(dim=1, keepdim=True).values).contiguous()
    len_u = torch.ones((256, 2), device=dev, dtype=torch.float32)

    U_buf = torch.empty((M, T), device=dev, dtype=torch.float32)
    k_buf = torch.empty((M, T), device=dev, dtype=torch.int16)
    cs_buf = torch.empty((M, T), device=dev, dtype=torch.uint8)
    prev_buf = torch.empty((M, T), device=dev, dtype=torch.uint8)
    u_buf = torch.empty((M, T), device=dev, dtype=torch.uint8)

    best = None
    for it in range(n_em):
        cnt_k, cnt_u, sq_err = _ectcq_emp_pass(
            ectcq_lib, X_seq, delta, lam_u, len_k, kmax, len_u, p0, p1, u_of_s,
            stream, M, U_buf, k_buf, cs_buf, prev_buf, u_buf,
        )
        pay_bits, tab_bits = _empirical_bits(cnt_k, cnt_u)
        J = sq_err + lam_u * (pay_bits + tab_bits)
        if best is not None and J >= best[0]:
            break
        best = (J, len_k.clone(), len_u.clone(), cnt_k.cpu().numpy(), cnt_u.cpu().numpy(), pay_bits, tab_bits)
        if it + 1 >= n_em:
            break
        for c in range(4):
            p = (cnt_k[c] + 0.5) / (cnt_k[c].sum() + 0.5 * stride_k)
            len_k[c] = (-torch.log2(p)).float()
        p_u = (cnt_u + 0.5) / (cnt_u.sum(dim=1, keepdim=True) + 1.0)
        len_u = (-torch.log2(p_u)).float()

    # Re-run deterministic best pass so (U_buf, k_buf, cs_buf, prev_buf, u_buf) match best tables
    _, b_k, b_u, cnt_k_np, cnt_u_np, pay_bits, tab_bits = best
    _ectcq_emp_pass(
        ectcq_lib, X_seq, delta, lam_u, b_k, kmax, b_u, p0, p1, u_of_s,
        stream, M, U_buf, k_buf, cs_buf, prev_buf, u_buf,
    )

    U = U_buf.reshape(N, K)
    sc = float(((Wr * U).sum() / U.pow(2).sum().clamp_min(1e-12)).item())
    rec = (rht_inv(sc * U, b_rht, seed_offset) * row_sign).to(W.dtype)
    sq_err_abs = float((rec.float() - Wf).double().pow(2).sum().item())

    # 2. Build rANS tables (12-bit u | prev, 16-bit k | coset) and encode all M sequences on GPU
    freq_u0_np, freq_k_np, cum_k_np = _build_conditional_tables(cnt_u_np, cnt_k_np)
    freq_u0_g = torch.from_numpy(freq_u0_np).to(dev)
    freq_k_g = torch.from_numpy(freq_k_np).to(dev)
    cum_k_g = torch.from_numpy(cum_k_np).to(dev)

    lanes = max(1, min(int(n_lanes), M))
    rans = _get_rans_lib()
    # Conservative initial capacity per lane (doubles automatically if any lane overflows)
    est_bytes_per_lane = max(256, int(math.ceil((pay_bits / 8.0) / lanes * 1.5)) + 512)
    while True:
        lane_buf = torch.empty((lanes, est_bytes_per_lane), device=dev, dtype=torch.uint8)
        lane_states = torch.empty(lanes, device=dev, dtype=torch.uint32)
        lane_lengths = torch.empty(lanes, device=dev, dtype=torch.uint32)
        rans.launch_encode(
            u_buf.data_ptr(), prev_buf.data_ptr(), k_buf.data_ptr(), cs_buf.data_ptr(),
            M, T, kmax, stride_k, K_TABLE_BITS, lanes,
            freq_u0_g.data_ptr(), freq_k_g.data_ptr(), cum_k_g.data_ptr(),
            lane_buf.data_ptr(), est_bytes_per_lane,
            lane_states.data_ptr(), lane_lengths.data_ptr(), stream,
        )
        torch.cuda.synchronize(dev)
        lengths_np = lane_lengths.cpu().numpy().astype(np.int64)
        max_len = int(lengths_np.max())
        if max_len <= est_bytes_per_lane:
            break
        est_bytes_per_lane = max(est_bytes_per_lane * 2, max_len + 256)

    # Compact variable-length lanes into one flat uint8 payload
    lane_buf_cpu = lane_buf.cpu().numpy()
    lane_offs_np = np.zeros(lanes + 1, dtype=np.uint32)
    lane_offs_np[1:] = np.cumsum(lengths_np, dtype=np.uint64).astype(np.uint32)
    total_payload = int(lane_offs_np[-1])
    payload_np = np.empty(total_payload, dtype=np.uint8)
    for b in range(lanes):
        ln = int(lengths_np[b])
        o0 = int(lane_offs_np[b])
        payload_np[o0:o0 + ln] = lane_buf_cpu[b, :ln]

    packed = {
        "mode": torch.tensor([2], dtype=torch.uint8),  # 0=zero, 1=lossless_bf16, 2=rht_ectcq_rans
        "shape": torch.tensor([N, K, T, kmax, lanes, seed_offset], dtype=torch.int32),
        "scalars": torch.tensor([delta, sc], dtype=torch.float32),
        "freq_u0": torch.from_numpy(freq_u0_np),
        # Stored as uint16 unless one symbol holds all 2^16 slots.
        "freq_k": torch.from_numpy(freq_k_np.astype(np.uint16) if freq_k_np.max() < 65536 else freq_k_np),
        "k_bits": torch.tensor([K_TABLE_BITS], dtype=torch.uint8),
        "lane_states": lane_states.cpu(),
        "lane_offs": torch.from_numpy(lane_offs_np),
        "payload": torch.from_numpy(payload_np),
    }
    packed_bytes = sum(t.numel() * t.element_size() for t in packed.values())
    stats = {
        "packed_bytes": float(packed_bytes),
        "packed_bpw": 8.0 * packed_bytes / float(N * K),
        "entropy_bpw": (pay_bits + tab_bits) / float(N * K),
        "overhead_bpw": 8.0 * packed_bytes / float(N * K) - (pay_bits + tab_bits) / float(N * K),
        "sq_err": sq_err_abs,
        "rel_mse": sq_err_abs / max(energy, 1e-30),
    }
    return packed, rec.cpu(), stats


@torch.no_grad()
def unpack_rht_ectcq(
    packed: Dict[str, torch.Tensor],
    dtype: torch.dtype = torch.bfloat16,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Bit-exact GPU decoder for a tensor packed by `pack_rht_ectcq`."""
    dev = device or torch.device("cuda")
    mode = int(packed["mode"].item())
    N, K, T, kmax, lanes, seed_offset = [int(x) for x in packed["shape"].tolist()]
    if mode == 0:
        return torch.zeros((N, K), dtype=dtype, device=dev)
    if mode == 1:
        return packed["raw"].to(device=dev, dtype=dtype)

    delta, sc = [float(x) for x in packed["scalars"].tolist()]
    freq_u0_g = packed["freq_u0"].to(dev)
    freq_k_t = packed["freq_k"].cpu()
    # Packs without `k_bits` use the 12-bit format written before the alphabet fix.
    k_bits = int(packed["k_bits"].item()) if "k_bits" in packed else 12
    freq_k_np = freq_k_t.numpy().astype(np.int64).astype(np.int32)
    stride_k = freq_k_np.shape[1]
    cum_k_np = np.zeros_like(freq_k_np)
    cum_k_np[:, 1:] = np.cumsum(freq_k_np, axis=1)[:, :-1]
    lut_k_np = _k_lut(freq_k_np, k_bits)

    freq_k_g = torch.from_numpy(freq_k_np).to(dev)
    cum_k_g = torch.from_numpy(cum_k_np).to(dev)
    lut_k_g = torch.from_numpy(lut_k_np).to(dev)
    payload_g = packed["payload"].to(dev)
    lane_offs_g = packed["lane_offs"].to(dev)
    lane_states_g = packed["lane_states"].to(dev)

    M = (N * K) // T
    U_out = torch.empty((M, T), device=dev, dtype=torch.float32)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _get_rans_lib().launch_decode(
        payload_g.data_ptr(), lane_offs_g.data_ptr(), lane_states_g.data_ptr(),
        M, T, kmax, stride_k, k_bits, lanes, delta,
        freq_u0_g.data_ptr(), freq_k_g.data_ptr(), cum_k_g.data_ptr(), lut_k_g.data_ptr(),
        U_out.data_ptr(), stream,
    )
    del payload_g, lane_offs_g, lane_states_g, freq_u0_g, freq_k_g, cum_k_g, lut_k_g
    b_rht = largest_pow2_divisor(K)
    col_inv = (1.0 / packed["col_scale"].to(dev, dtype=torch.float32))[None, :] if "col_scale" in packed else None
    row_inv = (1.0 / packed["row_scale"].to(dev, dtype=torch.float32))[:, None] if "row_scale" in packed else None
    U_mat = U_out.reshape(N, K)
    if mode == 3:
        b_n = largest_pow2_divisor(N)
        blk = rht2_inv(sc * U_mat, b_n, b_rht, seed_offset)
        if row_inv is not None:
            blk = blk * row_inv
        if col_inv is not None:
            blk = blk * col_inv
        rec = blk.to(dtype)
    else:
        row_sign = torch.where((torch.arange(N, device=dev) & 1) == 0, 1.0, -1.0)[:, None]
        if N * K >= 128_000_000:
            rec = torch.empty((N, K), dtype=dtype, device=dev)
            for r0 in range(0, N, 16384):
                r1 = min(N, r0 + 16384)
                blk = rht_inv(sc * U_mat[r0:r1], b_rht, seed_offset) * row_sign[r0:r1]
                if row_inv is not None:
                    blk = blk * row_inv[r0:r1]
                if col_inv is not None:
                    blk = blk * col_inv
                rec[r0:r1] = blk.to(dtype)
        else:
            blk = rht_inv(sc * U_mat, b_rht, seed_offset) * row_sign
            if row_inv is not None:
                blk = blk * row_inv
            if col_inv is not None:
                blk = blk * col_inv
            rec = blk.to(dtype)
    del U_out, U_mat
    return rec
