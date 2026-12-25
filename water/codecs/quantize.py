"""Model-agnostic Water quantization engine: discovery, planning, packing, and loading.

Makes zero assumptions about model architecture (LLMs, VLMs, audio/voice, diffusion,
or arbitrary PyTorch state_dicts). Any safetensors checkpoint is treated as a flat
mapping of named tensors:
  - 2D floating-point tensors above `min_dim` are Water-coded units (zero / lossless / ECTCQ-rANS).
  - All other tensors (1D norms, biases, small tensors, excluded patterns) are stored verbatim.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from water.codecs.ectcq import (
    _ectcq_emp_pass,
    _empirical_bits,
    _get_lib as _get_ectcq_lib,
    _state_tensors,
    _trellis_len,
    ectcq_delta_for_slope,
)
from water.codecs.rans import (
    KMAX_LIMIT,
    K_TABLE_BITS,
    _build_conditional_tables,
    _get_rans_lib,
    unpack_rht_ectcq,
)
from water.planning.plan import Units, solve
from water.codecs.rht import largest_pow2_divisor, rht2_fwd, rht2_inv, rht_fwd, rht_inv

MANIFEST_FORMAT = "water-v1"
MANIFEST_CODEC = "ectcq-nu8-rans16"


def discover_safetensors(model_dir: str) -> Dict[str, str]:
    """Return `{tensor_name: relative_shard_filename}` for any sharded or single-file checkpoint."""
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        return dict(json.load(open(idx_path))["weight_map"])

    wmap: Dict[str, str] = {}
    shards = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    for sh in shards:
        with safe_open(os.path.join(model_dir, sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                wmap[k] = sh
    return wmap


class SafeTensorReader:
    """Thread-safe lazy reader over a safetensors directory."""

    def __init__(self, model_dir: str, weight_map: Optional[Dict[str, str]] = None):
        self.model_dir = model_dir
        self.weight_map = weight_map if weight_map is not None else discover_safetensors(model_dir)
        self._lock = threading.Lock()
        self._handles: Dict[str, object] = {}

    def _handle(self, shard: str):
        with self._lock:
            h = self._handles.get(shard)
            if h is None:
                h = safe_open(os.path.join(self.model_dir, shard), framework="pt", device="cpu")
                self._handles[shard] = h
            return h

    def get_shape_dtype(self, key: str) -> Tuple[Tuple[int, ...], str]:
        h = self._handle(self.weight_map[key])
        sl = h.get_slice(key)
        return tuple(sl.get_shape()), str(sl.get_dtype())

    def get_tensor(self, key: str) -> torch.Tensor:
        with self._lock:
            sh = self.weight_map[key]
            h = self._handles.get(sh)
            if h is None:
                h = safe_open(os.path.join(self.model_dir, sh), framework="pt", device="cpu")
                self._handles[sh] = h
            return h.get_tensor(key)


def _dtype_bytes(dtype_str: str) -> int:
    s = dtype_str.upper()
    if any(x in s for x in ("F64", "I64", "FLOAT64", "INT64")):
        return 8
    if any(x in s for x in ("F32", "I32", "U32", "FLOAT32", "INT32")):
        return 4
    if any(x in s for x in ("BF16", "F16", "I16", "U16", "BFLOAT16", "FLOAT16", "INT16")):
        return 2
    return 1


def _is_float_dtype(dtype_str: str) -> bool:
    s = dtype_str.upper()
    return any(x in s for x in ("F16", "BF16", "F32", "F64", "FLOAT"))


def scan_unit_stats(
    model_dir: str,
    out_npz: str,
    quantiles: int = 32,
    min_dim: int = 128,
    exclude_regex: Optional[str] = None,
) -> dict:
    """Scan any safetensors checkpoint on CPU and save generic unit row-energy stats."""
    reader = SafeTensorReader(model_dir)
    q = (np.arange(quantiles) + 0.5) / quantiles
    excl = re.compile(exclude_regex) if exclude_regex else None

    names: List[str] = []
    rows: List[int] = []
    cols: List[int] = []
    msq: List[float] = []
    quants: List[np.ndarray] = []
    raw_bpw: List[float] = []
    passthrough: List[str] = []
    fixed_bytes = 0

    for k in sorted(reader.weight_map):
        shp, dt = reader.get_shape_dtype(k)
        elem_b = _dtype_bytes(dt)
        n_el = int(math.prod(shp)) if shp else 1
        is_unit = (
            len(shp) == 2
            and shp[0] >= min_dim
            and shp[1] >= min_dim
            and _is_float_dtype(dt)
            and (excl is None or excl.search(k) is None)
        )
        if not is_unit:
            passthrough.append(k)
            fixed_bytes += n_el * elem_b
            continue

        W = reader.get_tensor(k)
        s2 = W.float().pow(2).mean(dim=-1).double()
        ms = float(s2.mean().item())
        v = (s2 / max(ms, 1e-300)).numpy()
        names.append(k)
        rows.append(int(shp[0]))
        cols.append(int(shp[1]))
        msq.append(ms)
        quants.append(np.quantile(v, q).astype(np.float32))
        raw_bpw.append(float(8 * elem_b))
        del W

    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez(
        out_npz,
        names=np.array(names),
        rows=np.array(rows, dtype=np.int64),
        cols=np.array(cols, dtype=np.int64),
        mean_sq=np.array(msq, dtype=np.float64),
        quantiles=np.stack(quants) if quants else np.zeros((0, quantiles), dtype=np.float32),
        lossless_bpw=np.array(raw_bpw, dtype=np.float64),
        passthrough=np.array(passthrough),
        fixed_bytes=np.array([fixed_bytes], dtype=np.int64),
    )
    return {
        "num_units": len(names),
        "num_passthrough": len(passthrough),
        "fixed_bytes": fixed_bytes,
        "unit_raw_bytes": int(sum(r * c * (b / 8.0) for r, c, b in zip(rows, cols, raw_bpw))),
    }


def load_generic_units(
    stats_npz: str,
    sensitivities_json: Optional[str] = None,
) -> Tuple[Units, int, List[str]]:
    """Build `water.planning.plan.Units` from generic `unit_stats.npz` and optional sensitivity map."""
    st = np.load(stats_npz, allow_pickle=False)
    names = st["names"]
    rows = st["rows"].astype(np.float64)
    cols = st["cols"].astype(np.float64)
    numel = rows * cols
    mean_sq = st["mean_sq"].astype(np.float64)
    quantiles = st["quantiles"]
    lossless_bpw = st["lossless_bpw"].astype(np.float64)
    fixed_bytes = int(st["fixed_bytes"][0])
    passthrough = [str(x) for x in st["passthrough"]]

    w = np.ones(len(names), dtype=np.float64)
    if sensitivities_json and os.path.isfile(sensitivities_json):
        sens = json.load(open(sensitivities_json))
        by_tensor = sens.get("tensors", sens.get("units", {}))
        by_prefix = sens.get("prefixes", {})
        default_w = float(sens.get("default_w", 1.0))
        for i, n in enumerate(names):
            ns = str(n)
            if ns in by_tensor:
                val = by_tensor[ns]
                w[i] = float(val["w_per_weight"] if isinstance(val, dict) else val)
            else:
                matched = None
                for pfx, val in by_prefix.items():
                    if ns.startswith(pfx):
                        matched = float(val["w_per_weight"] if isinstance(val, dict) else val)
                        break
                w[i] = matched if matched is not None else default_w

    units = Units(
        names=names,
        kinds=np.array(["tensor"] * len(names)),
        numel=numel,
        mean_sq=mean_sq,
        quantiles=quantiles,
        w=w,
        lossless_bpw=lossless_bpw,
    )
    return units, fixed_bytes, passthrough


def solve_generic_plan(
    units: Units,
    target_bytes: float,
    fixed_bytes: float,
    bisect_iters: int = 48,
) -> dict:
    """Solve one-multiplier reverse water-filling for any dense / generic model."""
    return solve(units, target_bytes, fixed_bytes, bisect_iters)


def make_zero_or_lossless(W: torch.Tensor, choice: int) -> Dict[str, torch.Tensor]:
    N, K = W.shape
    if choice == 0:
        return {
            "mode": torch.tensor([0], dtype=torch.uint8),
            "shape": torch.tensor([N, K, 0, 0, 0, 0], dtype=torch.int32),
        }
    raw = W.detach().cpu().contiguous()
    return {
        "mode": torch.tensor([1], dtype=torch.uint8),
        "shape": torch.tensor([N, K, 0, 0, 0, 0], dtype=torch.int32),
        "raw": raw,
    }


@torch.no_grad()
def _solve_kfac_scales(
    Wf: torch.Tensor,
    col_rms: Optional[np.ndarray],
    row_rms: Optional[np.ndarray],
    n_iters: int = 4,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float]:
    """Solve 1-sided or 2-sided K-FAC Cauchy-Schwarz diagonal scales `(row_scale_fp16, col_scale_fp16, gain)`.

    Implements `Water.Codec.Preconditioning` (`kfac_col_step_le`, `kfac_row_step_le`,
    `kfac_two_sided_scale_invariant`). Returns `(row_scale_fp16, col_scale_fp16, gain)` on GPU.
    """
    N, K = Wf.shape
    dev = Wf.device
    has_c = col_rms is not None and len(col_rms) == K
    has_r = row_rms is not None and len(row_rms) == N
    if not has_c and not has_r:
        return None, None, 1.0

    # Baseline energy and isotropic K-FAC factor L2(1, 1)
    c2_0 = torch.zeros(K, device=dev, dtype=torch.float64)
    for r0 in range(0, N, 16384):
        c2_0 += Wf[r0:r0 + 16384].double().pow(2).sum(dim=0)
    e_orig = float(c2_0.sum().item())
    if e_orig <= 0.0:
        return None, None, 1.0

    s = None
    if has_c:
        s = torch.as_tensor(col_rms, device=dev, dtype=torch.float64)
        s_med = float(torch.median(s).item())
        s = s.clamp_min(max(1e-12, 1e-6 * s_med))
    g = None
    if has_r:
        g = torch.as_tensor(row_rms, device=dev, dtype=torch.float64)
        g_med = float(torch.median(g).item())
        g = g.clamp_min(max(1e-12, 1e-6 * g_med))

    r_vec = torch.ones(N, device=dev, dtype=torch.float64)
    d_vec = torch.ones(K, device=dev, dtype=torch.float64)

    def _l2_val(rv: torch.Tensor, dv: torch.Tensor) -> float:
        rv2 = rv * rv
        dv2 = dv * dv
        e_sc = 0.0
        for r0 in range(0, N, 16384):
            r1 = min(N, r0 + 16384)
            blk2 = Wf[r0:r1].double().pow(2)
            e_sc += float((rv2[r0:r1, None] * blk2 * dv2[None, :]).sum().item())
        fg = float(((g * g) / rv2).sum().item()) if g is not None else float(N)
        fs = float(((s * s) / dv2).sum().item()) if s is not None else float(K)
        return e_sc * fg * fs

    l2_iso = _l2_val(r_vec, d_vec)
    iters = n_iters if (has_c and has_r) else 1

    for _ in range(iters):
        if has_c:
            c2 = torch.zeros(K, device=dev, dtype=torch.float64)
            rv2 = r_vec * r_vec
            for r0 in range(0, N, 16384):
                r1 = min(N, r0 + 16384)
                c2 += (rv2[r0:r1, None] * Wf[r0:r1].double().pow(2)).sum(dim=0)
            c = torch.sqrt(c2 / float(N))
            c_med = float(torch.median(c).item())
            c = c.clamp_min(max(1e-12, 1e-6 * c_med))
            d_vec = torch.sqrt(s / c)
            d_vec = d_vec / max(float(torch.median(d_vec).item()), 1e-12)
        if has_r:
            a2 = torch.empty(N, device=dev, dtype=torch.float64)
            dv2 = d_vec * d_vec
            for r0 in range(0, N, 16384):
                r1 = min(N, r0 + 16384)
                a2[r0:r1] = (Wf[r0:r1].double().pow(2) * dv2[None, :]).sum(dim=1)
            a = torch.sqrt(a2 / float(K))
            a_med = float(torch.median(a).item())
            a = a.clamp_min(max(1e-12, 1e-6 * a_med))
            r_vec = torch.sqrt(g / a)
            r_vec = r_vec / max(float(torch.median(r_vec).item()), 1e-12)

    # Energy-preserving normalization (`kfac_two_sided_scale_invariant`)
    rv2 = r_vec * r_vec
    dv2 = d_vec * d_vec
    e_sc = 0.0
    for r0 in range(0, N, 16384):
        r1 = min(N, r0 + 16384)
        e_sc += float((rv2[r0:r1, None] * Wf[r0:r1].double().pow(2) * dv2[None, :]).sum().item())
    if e_sc > 0.0:
        if has_c and has_r:
            alpha = (e_orig / e_sc) ** 0.25
            r_vec = r_vec * alpha
            d_vec = d_vec * alpha
        elif has_c:
            d_vec = d_vec * math.sqrt(e_orig / e_sc)
        else:
            r_vec = r_vec * math.sqrt(e_orig / e_sc)

    row_fp16 = r_vec.clamp(1e-2, 1e2).to(torch.float16) if has_r else None
    col_fp16 = d_vec.clamp(1e-2, 1e2).to(torch.float16) if has_c else None
    r_eval = row_fp16.to(torch.float64) if row_fp16 is not None else torch.ones(N, device=dev, dtype=torch.float64)
    d_eval = col_fp16.to(torch.float64) if col_fp16 is not None else torch.ones(K, device=dev, dtype=torch.float64)
    l2_opt = _l2_val(r_eval, d_eval)
    gain = float(l2_iso / max(l2_opt, 1e-30))
    return row_fp16, col_fp16, max(gain, 1.0)


@torch.no_grad()
def prepare_rht(
    W: torch.Tensor,
    dev: torch.device,
    seed_offset: int = 100003,
    col_rms: Optional[np.ndarray] = None,
    row_rms: Optional[np.ndarray] = None,
) -> dict:
    """Compute shared RHT once per 2D tensor for reuse across all target budgets.

    When `col_rms` (input RMS `s_j`) and/or `row_rms` (output-gradient RMS `g_i`) are
    supplied, applies exact 1-sided or 2-sided K-FAC Cauchy-Schwarz diagonal preconditioning
    (`Water.Codec.Preconditioning`) before RHT.
    """
    N, K = W.shape
    b_rht = largest_pow2_divisor(K)
    T = _trellis_len(K, b_rht)
    Wf = W.to(dev, dtype=torch.float32, non_blocking=True)

    row_scale_cpu = None
    col_scale_cpu = None
    row_fp16, col_fp16, _gain = _solve_kfac_scales(Wf, col_rms, row_rms)
    if row_fp16 is not None or col_fp16 is not None:
        r_f32 = row_fp16.to(torch.float32)[:, None] if row_fp16 is not None else None
        d_f32 = col_fp16.to(torch.float32)[None, :] if col_fp16 is not None else None
        for r0 in range(0, N, 16384):
            r1 = min(N, r0 + 16384)
            if r_f32 is not None:
                Wf[r0:r1].mul_(r_f32[r0:r1])
            if d_f32 is not None:
                Wf[r0:r1].mul_(d_f32)
        if row_fp16 is not None:
            row_scale_cpu = row_fp16.cpu()
        if col_fp16 is not None:
            col_scale_cpu = col_fp16.cpu()
        del row_fp16, col_fp16, r_f32, d_f32

    energy = 0.0
    for r0 in range(0, N, 16384):
        blk = Wf[r0:r0 + 16384]
        energy += float(blk.double().pow(2).sum().item())
    sigma2 = energy / float(N * K)
    if sigma2 <= 0.0:
        del Wf
        return {"zero": True, "N": N, "K": K, "dtype": W.dtype}
    global_rms = math.sqrt(max(sigma2, 1e-30))
    b_n = largest_pow2_divisor(N)
    use_two_sided = (N < 65536 and K < 65536 and b_n >= 16)
    if use_two_sided:
        mode = 3
        row_sign = None
        X_mat = rht2_fwd(Wf, b_n, b_rht, seed_offset)
        del Wf
    else:
        mode = 2
        row_sign = torch.where((torch.arange(N, device=dev) & 1) == 0, 1.0, -1.0)[:, None]
        Wf.mul_(row_sign)
        # Chunked row-wise RHT keeps peak VRAM low on 1B+ embed/lm_head matrices
        if N * K >= 256_000_000:
            X_mat = torch.empty_like(Wf)
            for r0 in range(0, N, 16384):
                r1 = min(N, r0 + 16384)
                X_mat[r0:r1] = rht_fwd(Wf[r0:r1], b_rht, seed_offset)
            del Wf
        else:
            X_mat = rht_fwd(Wf, b_rht, seed_offset)
            del Wf
    X_mat.div_(global_rms)
    X_seq = X_mat.reshape(-1, T).contiguous()
    del X_mat
    xmax = 0.0
    for r0 in range(0, X_seq.shape[0], 65536):
        mval = float(X_seq[r0:r0 + 65536].abs().max().item())
        if mval > xmax:
            xmax = mval
    return {
        "zero": False,
        "N": N,
        "K": K,
        "dtype": W.dtype,
        "mode": mode,
        "b_n": b_n,
        "b_rht": b_rht,
        "T": T,
        "M": X_seq.shape[0],
        "seed_offset": seed_offset,
        "X_seq": X_seq,
        "row_sign": row_sign,
        "global_rms": global_rms,
        "sigma2": sigma2,
        "xmax": xmax,
        "col_scale": col_scale_cpu,
        "row_scale": row_scale_cpu,
    }


@torch.no_grad()
def pack_from_rht(
    prep: dict,
    W_cpu: torch.Tensor,
    lam_abs: float,
    n_em: int,
    dev: torch.device,
    state_tensors: tuple,
    ectcq_lib,
    rans_lib,
    verify: bool = False,
    n_lanes: int = 256,
) -> Dict[str, torch.Tensor]:
    """Encode a prepared RHT tensor at slope `lam_abs` using nu=8 ECTCQ + 16-bit rANS."""
    if prep["zero"]:
        return make_zero_or_lossless(W_cpu, 0)

    N, K, T, M = prep["N"], prep["K"], prep["T"], prep["M"]
    b_rht, seed_offset = prep["b_rht"], prep["seed_offset"]
    X_seq, row_sign = prep["X_seq"], prep["row_sign"]
    global_rms, sigma2, xmax = prep["global_rms"], prep["sigma2"], prep["xmax"]

    lam_u = lam_abs / sigma2
    delta = ectcq_delta_for_slope(lam_u)
    kmax = int(math.ceil((xmax / delta + 2.0) / 4.0)) + 1
    if kmax > KMAX_LIMIT:
        return make_zero_or_lossless(W_cpu, 1)

    p0, p1, u_of_s, offsets = state_tensors
    cur_stream = torch.cuda.current_stream(dev)
    stream_ptr = cur_stream.cuda_stream
    stride_k = 2 * kmax + 1
    k_grid = torch.arange(-kmax, kmax + 1, device=dev, dtype=torch.float32)
    y_grid = delta * (4.0 * k_grid.unsqueeze(0) + offsets.unsqueeze(1))
    len_k = (y_grid * y_grid) / (2.0 * math.log(2.0))
    len_k = (len_k - len_k.min(dim=1, keepdim=True).values).contiguous()
    len_u = torch.ones((256, 2), device=dev, dtype=torch.float32)

    em_chunk_m = max(1, min(M, (16 * 1024 * 1024) // max(T, 1)))
    U_buf = torch.empty((M, T), device=dev, dtype=torch.float32)
    k_buf = torch.empty((M, T), device=dev, dtype=torch.int16)
    cs_buf = torch.empty((M, T), device=dev, dtype=torch.uint8)
    prev_buf = torch.empty((M, T), device=dev, dtype=torch.uint8)
    u_buf = torch.empty((M, T), device=dev, dtype=torch.uint8)

    best = None
    for it in range(n_em):
        cnt_k, cnt_u, sq_err = _ectcq_emp_pass(
            ectcq_lib, X_seq, delta, lam_u, len_k, kmax, len_u, p0, p1, u_of_s,
            stream_ptr, em_chunk_m, U_buf, k_buf, cs_buf, prev_buf, u_buf,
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

    _, b_k, b_u, cnt_k_np, cnt_u_np, pay_bits, tab_bits = best
    ru0_b = (lam_u * b_u[p0, u_of_s]).contiguous()
    ru1_b = (lam_u * b_u[p1, u_of_s]).contiguous()
    err = ectcq_lib.launch_ectcq_nu8_emp(
        X_seq.data_ptr(), M, T, float(delta), float(lam_u),
        b_k.data_ptr(), kmax, ru0_b.data_ptr(), ru1_b.data_ptr(),
        U_buf.data_ptr(), k_buf.data_ptr(), cs_buf.data_ptr(),
        prev_buf.data_ptr(), u_buf.data_ptr(), stream_ptr,
    )
    if err != 0:
        raise RuntimeError(f"launch_ectcq_nu8_emp final pass CUDA error {err}")

    xx_sum = 0.0
    num_sum = 0.0
    den_sum = 0.0
    for r0 in range(0, M, 65536):
        r1 = min(M, r0 + 65536)
        xf = X_seq[r0:r1].reshape(-1)
        uf = U_buf[r0:r1].reshape(-1)
        xx_sum += float(torch.dot(xf, xf).item())
        num_sum += float(torch.dot(xf, uf).item())
        den_sum += float(torch.dot(uf, uf).item())
    sc = float(global_rms * (xx_sum / num_sum)) if num_sum > 1e-12 else 0.0
    rec_cpu = None
    mode = int(prep.get("mode", 2))
    b_n = int(prep.get("b_n", largest_pow2_divisor(N)))
    col_scale_cpu = prep.get("col_scale")
    row_scale_cpu = prep.get("row_scale")
    if verify:
        U = U_buf.reshape(N, K)
        col_inv = (1.0 / col_scale_cpu.to(dev, dtype=torch.float32))[None, :] if col_scale_cpu is not None else None
        row_inv = (1.0 / row_scale_cpu.to(dev, dtype=torch.float32))[:, None] if row_scale_cpu is not None else None
        if mode == 3:
            rec_full = rht2_inv(sc * U, b_n, b_rht, seed_offset)
            if row_inv is not None:
                rec_full = rec_full * row_inv
            if col_inv is not None:
                rec_full = rec_full * col_inv
            rec_cpu = rec_full.to(prep["dtype"]).cpu()
            del rec_full
        else:
            rec_cpu = torch.empty((N, K), dtype=prep["dtype"], device="cpu")
            for r0 in range(0, N, 16384):
                r1 = min(N, r0 + 16384)
                rec_blk = rht_inv(sc * U[r0:r1], b_rht, seed_offset) * row_sign[r0:r1]
                if row_inv is not None:
                    rec_blk = rec_blk * row_inv[r0:r1]
                if col_inv is not None:
                    rec_blk = rec_blk * col_inv
                rec_cpu[r0:r1] = rec_blk.to(prep["dtype"]).cpu()
                del rec_blk
    del U_buf

    try:
        freq_u0_np, freq_k_np, cum_k_np = _build_conditional_tables(cnt_u_np, cnt_k_np)
    except ValueError:
        return make_zero_or_lossless(W_cpu, 1)

    freq_u0_g = torch.from_numpy(freq_u0_np).to(dev, non_blocking=True)
    freq_k_g = torch.from_numpy(freq_k_np).to(dev, non_blocking=True)
    cum_k_g = torch.from_numpy(cum_k_np).to(dev, non_blocking=True)

    lanes = max(1, min(int(n_lanes), M))
    est_bytes_per_lane = max(256, int(math.ceil((pay_bits / 8.0) / lanes * 1.5)) + 512)
    while True:
        lane_buf = torch.empty((lanes, est_bytes_per_lane), device=dev, dtype=torch.uint8)
        lane_states = torch.empty(lanes, device=dev, dtype=torch.uint32)
        lane_lengths = torch.empty(lanes, device=dev, dtype=torch.uint32)
        rans_lib.launch_encode(
            u_buf.data_ptr(), prev_buf.data_ptr(), k_buf.data_ptr(), cs_buf.data_ptr(),
            M, T, kmax, stride_k, K_TABLE_BITS, lanes,
            freq_u0_g.data_ptr(), freq_k_g.data_ptr(), cum_k_g.data_ptr(),
            lane_buf.data_ptr(), est_bytes_per_lane,
            lane_states.data_ptr(), lane_lengths.data_ptr(), stream_ptr,
        )
        cur_stream.synchronize()
        lengths_np = lane_lengths.cpu().numpy().astype(np.int64)
        max_len = int(lengths_np.max())
        if max_len <= est_bytes_per_lane:
            break
        est_bytes_per_lane = max(est_bytes_per_lane * 2, max_len + 256)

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
        "mode": torch.tensor([mode], dtype=torch.uint8),
        "shape": torch.tensor([N, K, T, kmax, lanes, seed_offset], dtype=torch.int32),
        "scalars": torch.tensor([delta, sc], dtype=torch.float32),
        "freq_u0": torch.from_numpy(freq_u0_np),
        "freq_k": torch.from_numpy(freq_k_np.astype(np.uint16) if freq_k_np.max() < 65536 else freq_k_np),
        "k_bits": torch.tensor([K_TABLE_BITS], dtype=torch.uint8),
        "lane_states": lane_states.cpu(),
        "lane_offs": torch.from_numpy(lane_offs_np),
        "payload": torch.from_numpy(payload_np),
    }
    if col_scale_cpu is not None:
        packed["col_scale"] = col_scale_cpu
    if row_scale_cpu is not None:
        packed["row_scale"] = row_scale_cpu
    del k_buf, cs_buf, prev_buf, u_buf, lane_buf, lane_states, lane_lengths
    if verify:
        rec_dec = unpack_rht_ectcq(packed, dtype=prep["dtype"], device=dev).cpu()
        if not torch.equal(rec_cpu, rec_dec):
            raise RuntimeError(f"Bit-exact round-trip check failed (shape=({N},{K}), lam_u={lam_u})")
    return packed


def packed_byte_size(packed: Dict[str, torch.Tensor]) -> int:
    return int(sum(t.numel() * t.element_size() for t in packed.values()))


def add_packed_tensor(out: Dict[str, torch.Tensor], name: str, packed: Dict[str, torch.Tensor]) -> None:
    for k, v in packed.items():
        out[f"{name}.__water__.{k}"] = v.contiguous().cpu()


def atomic_save_safetensors(tensors: Dict[str, torch.Tensor], path: str) -> int:
    tmp = path + ".tmp"
    save_file(tensors, tmp)
    os.replace(tmp, path)
    return os.path.getsize(path)


_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "torch.bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "torch.float16": torch.float16,
    "float32": torch.float32,
    "torch.float32": torch.float32,
}


@torch.no_grad()
def iter_water_tensors(
    water_dir: str,
    device: Optional[torch.device] = None,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Stream `(tensor_name, reconstructed_tensor)` from any `water-v1` directory."""
    manifest = json.load(open(os.path.join(water_dir, "water_manifest.json")))
    wmap: Dict[str, str] = manifest["weight_map"]
    tmeta: Dict[str, dict] = manifest["tensors"]
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    by_shard: Dict[str, List[str]] = {}
    for name, sh in wmap.items():
        by_shard.setdefault(sh, []).append(name)

    for sh, names in by_shard.items():
        with safe_open(os.path.join(water_dir, sh), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for name in names:
                meta = tmeta.get(name, {})
                mode = meta.get("mode", "raw")
                if mode == "raw":
                    yield name, f.get_tensor(name).to(dev)
                    continue
                prefix = f"{name}.__water__."
                packed = {k[len(prefix):]: f.get_tensor(k) for k in keys if k.startswith(prefix)}
                dt = _DTYPE_MAP.get(str(meta.get("dtype", "bfloat16")), torch.bfloat16)
                yield name, unpack_rht_ectcq(packed, dtype=dt, device=dev)


def load_water_state_dict(
    water_dir: str,
    device: Optional[torch.device] = None,
    to_cpu: bool = True,
) -> Dict[str, torch.Tensor]:
    """Reconstruct a complete PyTorch state_dict from any `water-v1` checkpoint."""
    sd: Dict[str, torch.Tensor] = {}
    for name, tensor in iter_water_tensors(water_dir, device=device):
        sd[name] = tensor.cpu() if to_cpu else tensor
    return sd
