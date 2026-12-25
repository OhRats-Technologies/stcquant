#!/usr/bin/env python3
"""Parallel single-GPU multi-tier Qwen4-35B-A3B Water Quant packer.

Optimizations:
  - Parallel Probit-MM planning across CPU cores + disk cache (plans_cache.npz).
  - Multi-stream GPU + multi-threaded CPU overlap (CUDA streams per worker thread).
  - Shared RHT transform per tensor across all 10 tiers.
  - Skips redundant inverse-RHT when verify=False (still bit-exact verifies 1 tensor/shard).
  - Background layer prefetching into RAM + async multi-threaded atomic safetensors writes.
  - Fully resumable at shard granularity (atomic .tmp -> rename) + 1 Hub commit per tier.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
import gc
import json
import math
import os
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import HfApi
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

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
from water.planning.plan import (
    CHOICES,
    Units,
    load_probit_flip_model,
    solve_probit_mm,
    subtract_frozen_floor,
)
from water.codecs.rht import largest_pow2_divisor, rht_fwd, rht_inv

DEFAULT_TIERS = [
    ("water-37.5g", 37.45),
    ("water-34.4g", 34.40),
    ("water-30.4g", 30.40),
    ("water-24.6g", 24.62),
    ("water-20.6g", 20.59),
    ("water-18.6g", 18.55),
    ("water-16.5g", 16.50),
    ("water-13.9g", 13.94),
    ("water-10g", 10.00),
    ("water-8g", 8.00),
]

DEFAULT_MODEL_DIR = "/models/Qwen4-35B-A3B"


def load_units(stats_path: str, sens_path: str, packed_json: str) -> Units:
    st = np.load(stats_path)
    sens = json.load(open(sens_path))
    su = sens["units"]
    exp_path = sens["experts_npz"]
    if not os.path.exists(exp_path):
        cand = os.path.join(os.path.dirname(sens_path), os.path.basename(exp_path))
        if os.path.exists(cand):
            exp_path = cand
    w_exp = np.load(exp_path)["w_expert"]
    pk = json.load(open(packed_json))["pack"]
    eng_bpw, routed_bpw, trunk_bpw = pk["category_bits_per_weight"]
    names, kinds = st["names"], st["kinds"]
    w = np.zeros(len(names))
    ll = np.zeros(len(names))
    for i, (n, k) in enumerate(zip(names, kinds)):
        k = str(k)
        if k.startswith("expert."):
            _, L, e = k.split(".")
            w[i], ll[i] = w_exp[int(L), int(e)], routed_bpw
        elif k == "engram":
            w[i], ll[i] = su["engram"]["w_per_weight"], eng_bpw
        elif k == "head":
            w[i], ll[i] = (
                su["embed" if str(n) == "model.embed_tokens.weight" else "lm_head"]["w_per_weight"],
                trunk_bpw,
            )
        else:
            w[i], ll[i] = su[k]["w_per_weight"], trunk_bpw
    numel = st["rows"].astype(np.float64) * st["cols"].astype(np.float64)
    return Units(
        names=names,
        kinds=kinds,
        numel=numel,
        mean_sq=st["mean_sq"],
        quantiles=st["quantiles"],
        w=w,
        lossless_bpw=ll,
    )


def summarize(units: Units, plan: Dict) -> Dict:
    out = {}
    groups = {
        "trunk": np.array([str(k).startswith("trunk.") or str(k) in ("head", "head_dense") for k in units.kinds]),
        "routed": np.array([str(k).startswith("expert.") for k in units.kinds]),
        "engram": np.array([str(k) == "engram" for k in units.kinds]),
    }
    for g, m in groups.items():
        out[g] = {
            "bpw": float(plan["bits"][m].sum() / units.numel[m].sum()),
            **{c: int((plan["choice"][m] == j).sum()) for j, c in enumerate(CHOICES)},
        }
    em = groups["routed"]
    ek = units.kinds[em]
    zero = plan["choice"][em] == 0
    per_expert: Dict[str, int] = {}
    for k, z in zip(ek, zero):
        per_expert[str(k)] = per_expert.get(str(k), 0) + int(z)
    out["pruned_experts"] = sum(1 for v in per_expert.values() if v == 2)
    return out


def _solve_one_tier_worker(job_args):
    subdir, target_gb, bisect_iters, mm_iters = job_args
    res = os.path.join(ROOT, "benchmarks", "results")
    stats_path = os.path.join(ROOT, "artifacts", "water", "unit_stats.npz")
    frozen_json = os.path.join(res, "qwen4_fisher_sensitivity_frozen.json")
    ctrl_frozen_json = os.path.join(res, "qwen4_fisher_control_frozen.json")
    free_json = os.path.join(res, "qwen4_fisher_sensitivity.json")
    ctrl_free = [
        os.path.join(res, "qwen4_fisher_control_free.json"),
        os.path.join(res, "qwen4_fisher_control_free_s7.json"),
    ]
    route_flip_npz = os.path.join(res, "qwen4_route_flip_model.npz")
    packed_json = os.path.join(res, "qwen4_lossless_bf16.json")

    units_raw = load_units(stats_path, frozen_json, packed_json)
    units = subtract_frozen_floor(units_raw, frozen_json, ctrl_frozen_json)
    flip_model = load_probit_flip_model(units_raw, frozen_json, ctrl_frozen_json, free_json, ctrl_free, route_flip_npz)
    fixed = float(json.load(open(packed_json))["other_unquant_bytes"])
    plan = solve_probit_mm(units, target_gb * 1e9, fixed, bisect_iters, flip_model, mm_iters)
    summary = summarize(units, plan)
    return {
        "subdir": subdir,
        "target_gb": target_gb,
        "mu": float(plan["mu"]),
        "pred_bytes": float(plan["pred_bytes"]),
        "probit_loss": float(plan["probit_loss"]),
        "alpha_probit": float(flip_model.alpha),
        "choice": plan["choice"].astype(np.uint8),
        "w_eff": plan["w_eff"].astype(np.float64),
        "summary": summary,
    }


def load_or_solve_plans(out_root: str, bisect_iters: int, mm_iters: int) -> Tuple[List[dict], float]:
    cache_json = os.path.join(out_root, "plans_cache.json")
    cache_npz = os.path.join(out_root, "plans_cache.npz")
    if os.path.exists(cache_json) and os.path.exists(cache_npz):
        meta = json.load(open(cache_json))
        arrs = np.load(cache_npz)
        if meta.get("bisect_iters") == bisect_iters and meta.get("mm_iters") == mm_iters:
            tiers = []
            for entry in meta["tiers"]:
                sd = entry["subdir"]
                tdir = os.path.join(out_root, sd)
                os.makedirs(tdir, exist_ok=True)
                tiers.append({
                    **entry,
                    "dir": tdir,
                    "choice": arrs[f"{sd}__choice"],
                    "w_eff": arrs[f"{sd}__w_eff"],
                })
            print(f"[plan] Loaded {len(tiers)} cached Probit-MM plans from {cache_json}", flush=True)
            return tiers, float(meta["alpha_probit"])

    tP = time.time()
    jobs = [(sd, gb, bisect_iters, mm_iters) for sd, gb in DEFAULT_TIERS]
    n_procs = min(len(jobs), os.cpu_count() or 8)
    print(f"[plan] Solving {len(jobs)} Probit-MM plans in parallel across {n_procs} CPU workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_procs) as ex:
        results = list(ex.map(_solve_one_tier_worker, jobs))

    tiers = []
    meta_tiers = []
    npz_dict = {}
    alpha_probit = results[0]["alpha_probit"]
    for r in results:
        sd = r["subdir"]
        tdir = os.path.join(out_root, sd)
        os.makedirs(tdir, exist_ok=True)
        npz_dict[f"{sd}__choice"] = r["choice"]
        npz_dict[f"{sd}__w_eff"] = r["w_eff"]
        meta_entry = {
            "subdir": sd,
            "target_gb": r["target_gb"],
            "mu": r["mu"],
            "pred_bytes": r["pred_bytes"],
            "probit_loss": r["probit_loss"],
            "summary": r["summary"],
        }
        meta_tiers.append(meta_entry)
        tiers.append({**meta_entry, "dir": tdir, "choice": r["choice"], "w_eff": r["w_eff"]})
        print(
            f"[plan] {sd:12s} | target={r['target_gb']:5.2f} GB | pred={r['pred_bytes']/1e9:5.2f} GB | mu={r['mu']:.3e}",
            flush=True,
        )

    np.savez(cache_npz, **npz_dict)
    tmp_j = cache_json + ".tmp"
    with open(tmp_j, "w") as f:
        json.dump(
            {
                "bisect_iters": bisect_iters,
                "mm_iters": mm_iters,
                "alpha_probit": alpha_probit,
                "tiers": meta_tiers,
            },
            f,
            indent=2,
        )
    os.replace(tmp_j, cache_json)
    print(f"[plan] All {len(tiers)} plans solved & cached in {time.time()-tP:.1f}s", flush=True)
    return tiers, alpha_probit


def add_packed_prefix(out: Dict[str, torch.Tensor], prefix: str, packed: Dict[str, torch.Tensor]):
    for k, v in packed.items():
        out[f"{prefix}.__water__.{k}"] = v.contiguous().cpu()


def make_zero_or_lossless(W: torch.Tensor, choice: int) -> Dict[str, torch.Tensor]:
    N, K = W.shape
    if choice == 0:
        return {
            "mode": torch.tensor([0], dtype=torch.uint8),
            "shape": torch.tensor([N, K, 0, 0, 0, 0], dtype=torch.int32),
        }
    raw = W.to(dtype=torch.bfloat16, device="cpu").contiguous()
    return {
        "mode": torch.tensor([1], dtype=torch.uint8),
        "shape": torch.tensor([N, K, 0, 0, 0, 0], dtype=torch.int32),
        "raw": raw,
    }


@torch.no_grad()
def prepare_rht(W: torch.Tensor, dev: torch.device, seed_offset: int = 100003) -> dict:
    N, K = W.shape
    b_rht = largest_pow2_divisor(K)
    T = _trellis_len(K, b_rht)
    Wf = W.to(dev, dtype=torch.float32, non_blocking=True)
    energy = float(Wf.double().pow(2).sum().item())
    sigma2 = energy / float(N * K)
    if sigma2 <= 0.0:
        del Wf
        return {"zero": True, "N": N, "K": K}
    global_rms = math.sqrt(max(sigma2, 1e-30))
    row_sign = torch.where((torch.arange(N, device=dev) & 1) == 0, 1.0, -1.0)[:, None]
    Wr = rht_fwd(Wf * row_sign, b_rht, seed_offset)
    del Wf
    X_seq = (Wr / global_rms).reshape(-1, T).contiguous()
    xmax = float(X_seq.abs().max().item())
    return {
        "zero": False,
        "N": N,
        "K": K,
        "dtype": W.dtype,
        "b_rht": b_rht,
        "T": T,
        "M": X_seq.shape[0],
        "seed_offset": seed_offset,
        "Wr": Wr,
        "X_seq": X_seq,
        "row_sign": row_sign,
        "sigma2": sigma2,
        "xmax": xmax,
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
    if prep["zero"]:
        return make_zero_or_lossless(W_cpu, 0)

    N, K, T, M = prep["N"], prep["K"], prep["T"], prep["M"]
    b_rht, seed_offset = prep["b_rht"], prep["seed_offset"]
    Wr, X_seq, row_sign = prep["Wr"], prep["X_seq"], prep["row_sign"]
    sigma2, xmax = prep["sigma2"], prep["xmax"]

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

    # Bound EM chunk size to ~16M elements so bincount int64 intermediates stay ~128 MB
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

    # Final deterministic pass directly into full (M, T) buffers without int64 bincount overhead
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

    U = U_buf.reshape(N, K)
    sc = float(((Wr * U).sum() / U.pow(2).sum().clamp_min(1e-12)).item())
    rec_cpu = None
    if verify:
        rec_cpu = (rht_inv(sc * U, b_rht, seed_offset) * row_sign).to(prep["dtype"]).cpu()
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
        "mode": torch.tensor([2], dtype=torch.uint8),
        "shape": torch.tensor([N, K, T, kmax, lanes, seed_offset], dtype=torch.int32),
        "scalars": torch.tensor([delta, sc], dtype=torch.float32),
        "freq_u0": torch.from_numpy(freq_u0_np),
        "freq_k": torch.from_numpy(freq_k_np.astype(np.uint16) if freq_k_np.max() < 65536 else freq_k_np),
        "k_bits": torch.tensor([K_TABLE_BITS], dtype=torch.uint8),
        "lane_states": lane_states.cpu(),
        "lane_offs": torch.from_numpy(lane_offs_np),
        "payload": torch.from_numpy(payload_np),
    }
    if verify:
        rec_dec = unpack_rht_ectcq(packed, dtype=prep["dtype"], device=dev).cpu()
        if not torch.equal(rec_cpu, rec_dec):
            raise RuntimeError(f"Bit-exact round-trip check failed (shape=({N},{K}), lam_u={lam_u})")
    return packed


def atomic_save(tensors: Dict[str, torch.Tensor], path: str) -> int:
    tmp = path + ".tmp"
    save_file(tensors, tmp)
    os.replace(tmp, path)
    return os.path.getsize(path)


def upload_folder_with_retry(api: HfApi, folder_path: str, path_in_repo: str, repo_id: str, msg: str, retries: int = 8):
    for attempt in range(retries):
        try:
            api.upload_folder(
                folder_path=folder_path,
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="model",
                commit_message=msg,
            )
            return
        except Exception as e:
            if attempt + 1 >= retries:
                raise
            is_429 = "429" in str(e) or "Too Many Requests" in str(e)
            wait_s = 180 * (attempt + 1) if is_429 else 15 * (attempt + 1)
            print(f"[upload retry {attempt+1}/{retries}] {path_in_repo}: {e} (sleep {wait_s}s)", flush=True)
            time.sleep(wait_s)


class StreamPool:
    """Thread-local CUDA stream pool so worker threads overlap GPU kernels + CPU rANS tables."""
    def __init__(self, dev: torch.device):
        self.dev = dev
        self._tls = threading.local()

    def get(self) -> torch.cuda.Stream:
        s = getattr(self._tls, "stream", None)
        if s is None:
            s = torch.cuda.Stream(device=self.dev)
            self._tls.stream = s
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out-root", default="/home/fer/water_pack_out")
    ap.add_argument("--repo-id", default="OhRats/Qwen4-35B-A3B-Water")
    ap.add_argument("--bisect-iters", type=int, default=48)
    ap.add_argument("--mm-iters", type=int, default=4)
    ap.add_argument("--em-passes", type=int, default=8)
    ap.add_argument("--gpu-workers", type=int, default=6)
    ap.add_argument("--io-workers", type=int, default=4)
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    dev = torch.device("cuda")
    t0 = time.time()

    # 0. Parallel planning + cache
    tiers, alpha_probit = load_or_solve_plans(args.out_root, args.bisect_iters, args.mm_iters)
    stats = np.load(os.path.join(ROOT, "artifacts", "water", "unit_stats.npz"))
    u_idx = {str(n): i for i, n in enumerate(stats["names"])}

    # Pre-compile NVRTC kernels and state tensors on main thread before spawning workers
    ectcq_lib = _get_ectcq_lib()
    rans_lib = _get_rans_lib()
    state_tensors = _state_tensors(dev)
    streams = StreamPool(dev)

    wmap = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    handle_lock = threading.Lock()
    handles: Dict[str, object] = {}

    def get_tensor(key: str) -> torch.Tensor:
        sh = wmap[key]
        with handle_lock:
            if sh not in handles:
                handles[sh] = safe_open(os.path.join(args.model_dir, sh), framework="pt", device="cpu")
            h = handles[sh]
            return h.get_tensor(key)

    io_pool = ThreadPoolExecutor(max_workers=args.io_workers)
    prefetch_pool = ThreadPoolExecutor(max_workers=2)
    pending_io_futs = []

    def drain_io():
        nonlocal pending_io_futs
        if pending_io_futs:
            wait(pending_io_futs)
            for f in pending_io_futs:
                f.result()
            pending_io_futs = []

    def submit_saves(active_tiers: List[dict], outs: Dict[str, Dict[str, torch.Tensor]], fname: str):
        # Drain previous layer's saves so at most 1 layer of output sits in RAM
        drain_io()
        for t in active_tiers:
            sd = t["subdir"]
            path = os.path.join(t["dir"], fname)
            pending_io_futs.append(io_pool.submit(atomic_save, outs[sd], path))

    def pack_big_tensor_parallel(
        W: torch.Tensor,
        unit_i: int,
        ckpt_k: str,
        active_tiers: List[dict],
        outs: Dict[str, Dict[str, torch.Tensor]],
        verify_flags: Dict[str, bool],
        max_streams: int,
    ):
        need_rht = any(int(t["choice"][unit_i]) == 2 for t in active_tiers)
        prep = prepare_rht(W, dev) if need_rht else None
        torch.cuda.synchronize(dev)

        def _do_tier(t):
            sd = t["subdir"]
            ch = int(t["choice"][unit_i])
            if ch in (0, 1):
                return sd, make_zero_or_lossless(W, ch), False
            lam_abs = t["mu"] / max(float(t["w_eff"][unit_i]), 1e-30)
            do_ver = not verify_flags[sd]
            s = streams.get()
            with torch.cuda.stream(s):
                packed = pack_from_rht(
                    prep, W, lam_abs, args.em_passes, dev,
                    state_tensors, ectcq_lib, rans_lib, verify=do_ver,
                )
            return sd, packed, do_ver

        with ThreadPoolExecutor(max_workers=min(max_streams, len(active_tiers))) as ex:
            for sd, packed, did_ver in ex.map(_do_tier, active_tiers):
                add_packed_prefix(outs[sd], ckpt_k, packed)
                if did_ver:
                    verify_flags[sd] = True

        if prep is not None:
            del prep
        torch.cuda.empty_cache()

    # 1. Embed + lm_head (large 508M tensors -> 2 streams max to keep VRAM ~14 GB)
    fname = "embed_head.safetensors"
    active = [t for t in tiers if not os.path.exists(os.path.join(t["dir"], fname))]
    if active:
        tS = time.time()
        outs = {t["subdir"]: {} for t in active}
        vflags = {t["subdir"]: False for t in active}
        for ckpt_k, u_name in [
            ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"),
            ("lm_head.weight", "lm_head.weight"),
        ]:
            if ckpt_k in wmap and u_name in u_idx:
                W = get_tensor(ckpt_k)
                pack_big_tensor_parallel(W, u_idx[u_name], ckpt_k, active, outs, vflags, max_streams=1)
                del W
        submit_saves(active, outs, fname)
        del outs; gc.collect(); torch.cuda.empty_cache()
        print(f"[embed_head] packed {len(active)} tiers in {time.time()-tS:.1f}s (total {(time.time()-t0)/60:.1f}m)", flush=True)
    else:
        print("[embed_head] all tiers already saved", flush=True)

    # Helper to prefetch all CPU tensors for layer L into RAM
    def load_layer_tensors(L: int) -> Dict[str, torch.Tensor]:
        prefix_L = f"model.language_model.layers.{L}."
        data = {}
        for ckpt_k in sorted(k for k in wmap if k.startswith(prefix_L)):
            if "ngram_embedding" in ckpt_k:
                continue
            data[ckpt_k] = get_tensor(ckpt_k)
        return data

    # 2. Layers 0..39 with prefetching + 6-stream expert parallelism
    next_layer_fut = None
    for L in range(40):
        fname = f"layer_{L:02d}.safetensors"
        active = [t for t in tiers if not os.path.exists(os.path.join(t["dir"], fname))]
        if not active:
            if next_layer_fut is not None:
                next_layer_fut.result()
                next_layer_fut = None
            print(f"[layer {L:02d}/39] all tiers already saved", flush=True)
            continue

        layer_data = next_layer_fut.result() if next_layer_fut is not None else load_layer_tensors(L)
        next_layer_fut = None
        if L + 1 < 40:
            next_fname = f"layer_{L+1:02d}.safetensors"
            if any(not os.path.exists(os.path.join(t["dir"], next_fname)) for t in tiers):
                next_layer_fut = prefetch_pool.submit(load_layer_tensors, L + 1)

        tL = time.time()
        outs = {t["subdir"]: {} for t in active}
        vflags = {t["subdir"]: False for t in active}
        vlock = threading.Lock()
        out_lock = threading.Lock()

        for ckpt_k, W_tensor in layer_data.items():
            if ckpt_k.endswith(".mlp.experts.gate_up_proj") or ckpt_k.endswith(".mlp.experts.down_proj"):
                part = ckpt_k.rsplit(".", 1)[-1]
                n_exp = W_tensor.shape[0]

                def _pack_expert(e: int):
                    ui = u_idx[f"layers.{L}.experts.{e}.{part}"]
                    We = W_tensor[e]
                    need_rht = any(int(t["choice"][ui]) == 2 for t in active)
                    s = streams.get()
                    results_e = []
                    with torch.cuda.stream(s):
                        prep = prepare_rht(We, dev) if need_rht else None
                        for t in active:
                            sd = t["subdir"]
                            ch = int(t["choice"][ui])
                            if ch in (0, 1):
                                packed = make_zero_or_lossless(We, ch)
                            else:
                                lam_abs = t["mu"] / max(float(t["w_eff"][ui]), 1e-30)
                                do_ver = False
                                with vlock:
                                    if not vflags[sd]:
                                        vflags[sd] = True
                                        do_ver = True
                                packed = pack_from_rht(
                                    prep, We, lam_abs, args.em_passes, dev,
                                    state_tensors, ectcq_lib, rans_lib, verify=do_ver,
                                )
                            results_e.append((sd, packed))
                        if prep is not None:
                            del prep
                    with out_lock:
                        pfx = f"{ckpt_k}.{e}"
                        for sd, packed in results_e:
                            add_packed_prefix(outs[sd], pfx, packed)

                with ThreadPoolExecutor(max_workers=args.gpu_workers) as ex:
                    list(ex.map(_pack_expert, range(n_exp)))
            else:
                mk = "model." + ckpt_k[len("model.language_model."):]
                if mk in u_idx:
                    pack_big_tensor_parallel(
                        W_tensor, u_idx[mk], ckpt_k, active, outs, vflags,
                        max_streams=min(args.gpu_workers, 4),
                    )
                else:
                    for t in active:
                        outs[t["subdir"]][ckpt_k] = W_tensor

        del layer_data
        submit_saves(active, outs, fname)
        del outs; gc.collect(); torch.cuda.empty_cache()
        print(
            f"[layer {L:02d}/39] packed {len(active)} tiers in {time.time()-tL:.1f}s "
            f"(total {(time.time()-t0)/60:.1f}m)",
            flush=True,
        )

    # 3. Engram 128 shards grouped into 16 upload shards (3 streams per shard -> ~10 GB VRAM)
    eng_i = u_idx["engram"]
    for g in range(16):
        fname = f"engram_{g:02d}.safetensors"
        active = [t for t in tiers if not os.path.exists(os.path.join(t["dir"], fname))]
        if not active:
            print(f"[engram {g:02d}/15] all tiers already saved", flush=True)
            continue
        tE = time.time()
        outs = {t["subdir"]: {} for t in active}
        vflags = {t["subdir"]: False for t in active}
        for s_idx in range(g * 8, (g + 1) * 8):
            k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            W = get_tensor(k)
            pack_big_tensor_parallel(W, eng_i, k, active, outs, vflags, max_streams=2)
            del W
        submit_saves(active, outs, fname)
        del outs; gc.collect(); torch.cuda.empty_cache()
        print(
            f"[engram {g:02d}/15] packed {len(active)} tiers in {time.time()-tE:.1f}s "
            f"(total {(time.time()-t0)/60:.1f}m)",
            flush=True,
        )

    drain_io()
    io_pool.shutdown(wait=True)
    prefetch_pool.shutdown(wait=True)

    # 4. Write water_manifest.json per tier
    total_sec = time.time() - t0
    for t in tiers:
        tdir = t["dir"]
        shard_sizes = {
            fn: os.path.getsize(os.path.join(tdir, fn))
            for fn in sorted(os.listdir(tdir))
            if fn.endswith(".safetensors")
        }
        manifest = {
            "format": "water-ectcq-nu8-rans-v1",
            "target_gb": t["target_gb"],
            "predicted_gb": t["pred_bytes"] / 1e9,
            "mu": t["mu"],
            "alpha_probit": alpha_probit,
            "probit_loss": t["probit_loss"],
            "summary": t["summary"],
            "shard_sizes_bytes": shard_sizes,
            "total_uploaded_gb": sum(shard_sizes.values()) / 1e9,
            "seconds": total_sec,
        }
        with open(os.path.join(tdir, "water_manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[manifest] {t['subdir']}: {len(shard_sizes)} shards, {manifest['total_uploaded_gb']:.2f} GB", flush=True)

    # 5. Upload each tier in 1 single commit per tier (10 commits total)
    if not args.no_upload:
        api = HfApi()
        api.create_repo(args.repo_id, repo_type="model", exist_ok=True)
        for t in tiers:
            sd = t["subdir"]
            tU = time.time()
            print(f"[upload] pushing {sd} -> {args.repo_id}/{sd} ...", flush=True)
            upload_folder_with_retry(
                api, t["dir"], sd, args.repo_id,
                f"Add {sd} (16-bit ECTCQ-rANS, 58 files)",
            )
            print(f"[upload] {sd} done in {time.time()-tU:.1f}s", flush=True)

    print(f"[ALL DONE] 10 tiers packed and uploaded in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
