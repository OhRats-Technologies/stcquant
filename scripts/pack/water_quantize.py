#!/usr/bin/env python3
"""Universal single-GPU multi-tier Water quantizer for any safetensors neural network.

Makes zero assumptions about model architecture (LLMs, VLMs, voice/audio, diffusion,
or arbitrary PyTorch checkpoints). Preserves the source shard layout (1 output shard
per source shard), writes a minimal `water-v1` manifest (`water_manifest.json`), and
optionally uploads each tier to Hugging Face Hub in 1 single commit per tier.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import gc
import json
import os
import sys
import threading
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from water.codecs.ectcq import _get_lib as _get_ectcq_lib, _state_tensors
from water.codecs.quantize import (
    MANIFEST_CODEC,
    MANIFEST_FORMAT,
    SafeTensorReader,
    add_packed_tensor,
    atomic_save_safetensors,
    discover_safetensors,
    load_generic_units,
    make_zero_or_lossless,
    pack_from_rht,
    packed_byte_size,
    _solve_kfac_scales,
    prepare_rht,
    scan_unit_stats,
    solve_generic_plan,
)
from water.codecs.rans import _get_rans_lib


class StreamPool:
    def __init__(self, dev: torch.device):
        self.dev = dev
        self._tls = threading.local()

    def get(self) -> torch.cuda.Stream:
        s = getattr(self._tls, "stream", None)
        if s is None:
            s = torch.cuda.Stream(device=self.dev)
            self._tls.stream = s
        return s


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


def parse_targets(spec: str) -> List[Tuple[str, float]]:
    """Parse comma-separated target GBs like '12,16,20,24' or 'water-12g:12.0,water-16g:16.0'."""
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            name, gb = item.split(":", 1)
            out.append((name.strip(), float(gb)))
        else:
            gb = float(item)
            out.append((f"water-{gb:g}g", gb))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="Local directory containing safetensors checkpoint")
    ap.add_argument("--out-root", required=True, help="Output root directory for packed tiers")
    ap.add_argument("--targets", required=True, help="Comma-separated GB targets (e.g. '10,14,17,22,30')")
    ap.add_argument("--source", default=None, help="Source model identifier stored in water_manifest.json")
    ap.add_argument("--stats-npz", default=None, help="Path to cached unit_stats.npz (auto-generated if missing)")
    ap.add_argument("--sensitivities", default=None, help="Optional sensitivities.json (defaults to uniform w=1)")
    ap.add_argument("--act-rms", default=None, help="Optional act_rms.npz for Cauchy-Schwarz preconditioning (auto-detected in out-root)")
    ap.add_argument("--grad-rms", default=None, help="Optional grad_rms.npz for two-sided K-FAC preconditioning (auto-detected in out-root)")
    ap.add_argument("--exclude", default=None, help="Optional regex for tensor names to store verbatim")
    ap.add_argument("--min-dim", type=int, default=128, help="Minimum 2D dimension to Water-code")
    ap.add_argument("--quantiles", type=int, default=32)
    ap.add_argument("--bisect-iters", type=int, default=48)
    ap.add_argument("--em-passes", type=int, default=8)
    ap.add_argument("--gpu-workers", type=int, default=4)
    ap.add_argument("--io-workers", type=int, default=4)
    ap.add_argument("--repo-id", default=None, help="Optional HF repo ID to upload completed tiers")
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    dev = torch.device("cuda")
    t0 = time.time()

    stats_npz = args.stats_npz or os.path.join(args.out_root, "unit_stats.npz")
    if not os.path.isfile(stats_npz):
        tS = time.time()
        print(f"[scan] Scanning {args.model_dir} -> {stats_npz} ...", flush=True)
        info = scan_unit_stats(
            args.model_dir, stats_npz,
            quantiles=args.quantiles, min_dim=args.min_dim, exclude_regex=args.exclude,
        )
        print(
            f"[scan] {info['num_units']} units ({info['unit_raw_bytes']/1e9:.2f} GB raw), "
            f"{info['num_passthrough']} passthrough ({info['fixed_bytes']/1e9:.2f} GB) in {time.time()-tS:.1f}s",
            flush=True,
        )

    units, fixed_bytes, passthrough = load_generic_units(stats_npz, args.sensitivities)
    act_rms_path = args.act_rms or os.path.join(args.out_root, "act_rms.npz")
    act_rms = dict(np.load(act_rms_path)) if os.path.isfile(act_rms_path) else {}
    grad_rms_path = args.grad_rms or os.path.join(args.out_root, "grad_rms.npz")
    grad_rms = dict(np.load(grad_rms_path)) if os.path.isfile(grad_rms_path) else {}
    if act_rms or grad_rms:
        print(
            f"[precond] Loaded K-FAC preconditioning stats: col_rms={len(act_rms)} ({act_rms_path}), "
            f"row_rms={len(grad_rms)} ({grad_rms_path})",
            flush=True,
        )
        # Exact KKT sensitivity adjustment: w_precond = w_iso / G_kfac (cached to precond_gains.json)
        gains_cache = os.path.join(args.out_root, "precond_gains.json")
        sig = {
            "act_mtime": round(os.path.getmtime(act_rms_path), 2) if os.path.isfile(act_rms_path) else 0.0,
            "grad_mtime": round(os.path.getmtime(grad_rms_path), 2) if os.path.isfile(grad_rms_path) else 0.0,
        }
        gains = None
        if os.path.isfile(gains_cache):
            gc_data = json.load(open(gains_cache))
            if gc_data.get("sig") == sig:
                gains = gc_data.get("gains", {})
        if gains is None:
            tG = time.time()
            wmap_tmp = discover_safetensors(args.model_dir)
            reader_tmp = SafeTensorReader(args.model_dir, wmap_tmp)
            gains = {}
            for uname in units.names:
                ks = str(uname)
                cr, rr = act_rms.get(ks), grad_rms.get(ks)
                if cr is None and rr is None:
                    continue
                Wt = reader_tmp.get_tensor(ks).to(dev, dtype=torch.float32)
                _, _, g_val = _solve_kfac_scales(Wt, cr, rr)
                gains[ks] = float(g_val)
                del Wt
            with open(gains_cache + ".tmp", "w") as f:
                json.dump({"sig": sig, "gains": gains}, f, indent=2)
            os.replace(gains_cache + ".tmp", gains_cache)
            med_g = float(np.median(list(gains.values()))) if gains else 1.0
            print(f"[precond] Computed KKT preconditioning gains for {len(gains)} tensors (median={med_g:.2f}x) in {time.time()-tG:.1f}s", flush=True)
        for idx_u, uname in enumerate(units.names):
            g_val = float(gains.get(str(uname), 1.0))
            if g_val > 1.0:
                units.w[idx_u] /= g_val
    u_idx = {str(n): i for i, n in enumerate(units.names)}
    target_list = parse_targets(args.targets)

    tiers = []
    for subdir, target_gb in target_list:
        plan = solve_generic_plan(units, target_gb * 1e9, fixed_bytes, args.bisect_iters)
        tdir = os.path.join(args.out_root, subdir)
        os.makedirs(tdir, exist_ok=True)
        tiers.append({
            "subdir": subdir,
            "target_gb": target_gb,
            "dir": tdir,
            "mu": float(plan["mu"]),
            "pred_bytes": float(plan["pred_bytes"]),
            "choice": plan["choice"].astype(np.uint8),
            "w": plan["w_eff"],
        })
        bpw = float(plan["bits"].sum() / max(units.numel.sum(), 1.0))
        print(
            f"[plan] {subdir:14s} | target={target_gb:5.2f} GB | pred={plan['pred_bytes']/1e9:5.2f} GB "
            f"| avg={bpw:.3f} bpw | mu={plan['mu']:.3e}",
            flush=True,
        )

    # Pre-compile NVRTC kernels on main thread
    ectcq_lib = _get_ectcq_lib()
    rans_lib = _get_rans_lib()
    state_tensors = _state_tensors(dev)
    streams = StreamPool(dev)

    wmap = discover_safetensors(args.model_dir)
    reader = SafeTensorReader(args.model_dir, wmap)

    # Group tensors by source shard for sequential disk I/O and 1-to-1 resumability
    shards_map: Dict[str, List[str]] = {}
    for k, sh in wmap.items():
        shards_map.setdefault(sh, []).append(k)
    shard_names = sorted(shards_map.keys())
    out_shard_names = [f"shard_{i+1:05d}.safetensors" for i in range(len(shard_names))]

    io_pool = ThreadPoolExecutor(max_workers=args.io_workers)
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    pending_io = []

    def drain_io():
        nonlocal pending_io
        if pending_io:
            wait(pending_io)
            for f in pending_io:
                f.result()
            pending_io = []

    def load_shard(sh: str) -> Dict[str, torch.Tensor]:
        return {k: reader.get_tensor(k) for k in sorted(shards_map[sh])}

    # Track per-shard metadata in sidecar JSONs so resumes reconstruct full water_manifest.json
    next_fut = None
    for idx, (src_sh, out_sh) in enumerate(zip(shard_names, out_shard_names)):
        active = [
            t for t in tiers
            if not (
                os.path.exists(os.path.join(t["dir"], out_sh))
                and os.path.exists(os.path.join(t["dir"], out_sh + ".meta.json"))
            )
        ]
        if not active:
            if next_fut is not None:
                next_fut.result()
                next_fut = None
            print(f"[shard {idx+1:02d}/{len(shard_names)}] {out_sh}: all tiers already saved", flush=True)
            continue

        shard_tensors = next_fut.result() if next_fut is not None else load_shard(src_sh)
        next_fut = None
        if idx + 1 < len(shard_names):
            nxt_out = out_shard_names[idx + 1]
            if any(not os.path.exists(os.path.join(t["dir"], nxt_out)) for t in tiers):
                next_fut = prefetch_pool.submit(load_shard, shard_names[idx + 1])

        tSh = time.time()
        outs = {t["subdir"]: {} for t in active}
        metas = {t["subdir"]: {} for t in active}
        vflags = {t["subdir"]: False for t in active}

        for k, W in shard_tensors.items():
            if k not in u_idx:
                raw_bytes = W.numel() * W.element_size()
                for t in active:
                    sd = t["subdir"]
                    outs[sd][k] = W
                    metas[sd][k] = {
                        "mode": "raw",
                        "shape": list(W.shape),
                        "dtype": str(W.dtype).replace("torch.", ""),
                        "packed_bytes": raw_bytes,
                        "bpw": float(8 * W.element_size()),
                    }
                continue

            ui = u_idx[k]
            need_rht = any(int(t["choice"][ui]) == 2 for t in active)
            prep = prepare_rht(W, dev, col_rms=act_rms.get(k), row_rms=grad_rms.get(k)) if need_rht else None
            torch.cuda.synchronize(dev)

            # Bound concurrent streams based on tensor size to fit safely in 24 GB VRAM
            n_el = W.numel()
            if n_el >= 200_000_000:
                n_streams = 1
            elif n_el >= 50_000_000:
                n_streams = min(2, args.gpu_workers)
            else:
                n_streams = args.gpu_workers

            def _do_tier(t):
                sd = t["subdir"]
                ch = int(t["choice"][ui])
                if ch in (0, 1):
                    packed = make_zero_or_lossless(W, ch)
                    mname = "zero" if ch == 0 else "lossless"
                    return sd, packed, mname, False
                lam_abs = t["mu"] / max(float(t["w"][ui]), 1e-30)
                do_ver = not vflags[sd]
                s = streams.get()
                with torch.cuda.stream(s):
                    packed = pack_from_rht(
                        prep, W, lam_abs, args.em_passes, dev,
                        state_tensors, ectcq_lib, rans_lib, verify=do_ver,
                    )
                mode_id = int(packed["mode"].item())
                mname = ("zero", "lossless", "rht_ectcq_rans", "rht2_ectcq_rans")[mode_id]
                return sd, packed, mname, do_ver

            with ThreadPoolExecutor(max_workers=min(n_streams, len(active))) as ex:
                for sd, packed, mname, did_ver in ex.map(_do_tier, active):
                    add_packed_tensor(outs[sd], k, packed)
                    pbytes = packed_byte_size(packed)
                    metas[sd][k] = {
                        "mode": mname,
                        "shape": list(W.shape),
                        "dtype": str(W.dtype).replace("torch.", ""),
                        "packed_bytes": pbytes,
                        "bpw": round(8.0 * pbytes / max(n_el, 1), 4),
                    }
                    if did_ver:
                        vflags[sd] = True

            if prep is not None:
                del prep
            if n_el >= 100_000_000:
                torch.cuda.empty_cache()

        del shard_tensors
        drain_io()
        for t in active:
            sd = t["subdir"]
            sh_path = os.path.join(t["dir"], out_sh)
            meta_path = sh_path + ".meta.json"
            pending_io.append(io_pool.submit(atomic_save_safetensors, outs[sd], sh_path))
            with open(meta_path + ".tmp", "w") as f:
                json.dump(metas[sd], f)
            os.replace(meta_path + ".tmp", meta_path)

        del outs, metas
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[shard {idx+1:02d}/{len(shard_names)}] {out_sh} packed {len(active)} tiers "
            f"in {time.time()-tSh:.1f}s (total {(time.time()-t0)/60:.1f}m)",
            flush=True,
        )

    drain_io()
    io_pool.shutdown(wait=True)
    prefetch_pool.shutdown(wait=True)

    # Assemble clean water-v1 manifest per tier and clean up temporary .meta.json files
    total_sec = time.time() - t0
    for t in tiers:
        tdir = t["dir"]
        weight_map = {}
        tensors_meta = {}
        shards_sizes = {}
        for out_sh in out_shard_names:
            sh_path = os.path.join(tdir, out_sh)
            meta_path = sh_path + ".meta.json"
            shards_sizes[out_sh] = os.path.getsize(sh_path)
            m = json.load(open(meta_path))
            for k, info in m.items():
                weight_map[k] = out_sh
                tensors_meta[k] = info

        total_bytes = sum(shards_sizes.values())
        manifest = {
            "format": MANIFEST_FORMAT,
            "codec": MANIFEST_CODEC,
            "source": args.source or os.path.basename(os.path.abspath(args.model_dir)),
            "target_bytes": int(round(t["target_gb"] * 1e9)),
            "predicted_bytes": int(round(t["pred_bytes"])),
            "total_bytes": total_bytes,
            "fixed_bytes": fixed_bytes,
            "mu": t["mu"],
            "shards": shards_sizes,
            "weight_map": weight_map,
            "tensors": tensors_meta,
            "seconds": round(total_sec, 1),
        }
        mpath = os.path.join(tdir, "water_manifest.json")
        with open(mpath + ".tmp", "w") as f:
            json.dump(manifest, f, indent=2)
        os.replace(mpath + ".tmp", mpath)
        for out_sh in out_shard_names:
            mp = os.path.join(tdir, out_sh + ".meta.json")
            if os.path.exists(mp):
                os.remove(mp)
        print(
            f"[manifest] {t['subdir']:14s}: {len(shards_sizes)} shards, "
            f"{total_bytes/1e9:.2f} GB ({len(tensors_meta)} tensors)",
            flush=True,
        )

    if args.repo_id:
        api = HfApi()
        api.create_repo(args.repo_id, repo_type="model", exist_ok=True)
        for t in tiers:
            sd = t["subdir"]
            tU = time.time()
            print(f"[upload] pushing {sd} -> {args.repo_id}/{sd} ...", flush=True)
            upload_folder_with_retry(
                api, t["dir"], sd, args.repo_id,
                f"Add {sd} (water-v1, {len(out_shard_names)} shards + water_manifest.json)",
            )
            print(f"[upload] {sd} done in {time.time()-tU:.1f}s", flush=True)

    print(f"[ALL DONE] {len(tiers)} tiers completed in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
