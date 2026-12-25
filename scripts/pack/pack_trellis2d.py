#!/usr/bin/env python3
"""Pack any Hugging Face model (Muse-Glimmer-1.5-30B, DFlash-2 drafter, Qwen4-35B-A3B)
into Water 2D Bitshift-Trellis LUT format for zero-materialization Tensor Core serving.

Usage:
  # Pack DFlash-2 drafter (~1.0 GB, uniform 3.0 bpw on all 2D linears):
  python scripts/pack/pack_trellis2d.py \
      --model-dir /models/Muse-Glimmer-1.5-30B-assistant \
      --out-dir ~/water_muse_out/dflash2-trellis3 \
      --uniform-rate 3.0 \
      --exclude "codebook|base_kernel|norm"

  # Pack Muse-Glimmer-1.5-30B text model (~9.5 GB linear weights, Fisher 2.0/2.5/3.0 bpw):
  python scripts/pack/pack_trellis2d.py \
      --model-dir /models/Muse-Glimmer-1.5-30B \
      --out-dir ~/water_muse_out/muse-trellis-9.5g \
      --target-gb 9.5 \
      --sensitivities ~/water_muse_out/sensitivities.json \
      --act-rms ~/water_muse_out/act_rms.npz \
      --exclude "vision_tower|multi_modal_projector|embed_tokens"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.planning.size_math import SUPPORTED_DENSE_RATES, classify_tensor_role, solve_water_allocation
from water.codecs.trellis2d import RATE_SPECS, allocate_trellis2d_rates, get_universal_codebooks, pack_moe_trellis2d, pack_tensor_trellis2d



def _classify_tensor_meta(name: str, is_moe: bool) -> tuple[int, str, str]:
    m = re.search(r"layers\.(\d+)\.", name)
    layer = int(m.group(1)) if m else -1
    low = name.lower()
    if is_moe:
        fam = "moe_down" if "down" in low else "moe_gate_up"
        return layer, fam, "routed_experts"
    if "embed" in low or "ple" in low or "ngram" in low:
        return layer, "embed_ple", "embeddings_ple"
    if "lm_head" in low:
        return layer, "lm_head", "dense_trunk"
    if "hyper_connection" in low or "hc_" in low:
        return layer, "hc", "dense_trunk"
    if "linear_attn" in low or "gdn" in low:
        return layer, "gdn_qkvz", "dense_trunk"
    if "self_attn" in low:
        if "o_proj" in low:
            return layer, "attn_o", "dense_trunk"
        return layer, "attn_qkv", "dense_trunk"
    if "shared_expert" in low or ".mlp." in low:
        return layer, "mlp_dense", "dense_trunk"
    return layer, "other", "other"


def _atomic_json_dump(obj: dict, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def list_safetensors_files(model_dir: str):
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        idx = json.load(open(idx_path))
        by_file = defaultdict(list)
        for k, fn in idx["weight_map"].items():
            by_file[os.path.join(model_dir, fn)].append(k)
        return dict(by_file)
    single = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(single):
        with safe_open(single, framework="pt", device="cpu") as f:
            return {single: list(f.keys())}
    raise FileNotFoundError(f"No safetensors found in {model_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-gb", type=float, default=None, help="Target GB for quantized 2D weights (Fisher mode)")
    ap.add_argument("--target-gib", type=float, default=None, help="Target active GPU weights in GiB (Everett Lagrangian mixed-rate mode)")
    ap.add_argument("--uniform-rate", "--dense-rate", dest="uniform_rate", type=float, default=None, choices=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 16.0], help="Fixed rate for all 2D weights")
    ap.add_argument("--moe-rate", type=float, default=None, choices=[1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0], help="Rate for 3D MoE expert tensors (e.g. 3.0)")
    ap.add_argument("--mode", type=int, default=4, choices=[3, 4], help="4=one-sided fast decode, 3=two-sided")
    ap.add_argument("--resume", action="store_true", help="Resume from trellis2d_manifest.partial.json if present")
    ap.add_argument("--sensitivities", default=None)
    ap.add_argument("--act-rms", default=None)
    ap.add_argument("--exclude", default=None, help="Regex for tensors to keep verbatim (e.g. vision|embed_tokens)")
    ap.add_argument("--skip-regex", default=None, help="Regex for tensors to omit completely (e.g. vision_tower)")
    ap.add_argument("--min-dim", type=int, default=128)
    ap.add_argument("--no-fuse-groups", action="store_true")
    args = ap.parse_args()

    if args.target_gb is None and args.target_gib is None and args.uniform_rate is None:
        raise ValueError("Specify --target-gib, --target-gb, or --uniform-rate")

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda")
    # Ensure universal codebooks are trained/cached
    get_universal_codebooks(dev)

    excl_re = re.compile(args.exclude) if args.exclude else None
    skip_re = re.compile(args.skip_regex) if args.skip_regex else None

    files_map = list_safetensors_files(args.model_dir)
    act_rms = dict(np.load(args.act_rms)) if (args.act_rms and os.path.isfile(args.act_rms)) else {}
    sens_by_tensor = {}
    if args.sensitivities and os.path.isfile(args.sensitivities):
        sens = json.load(open(args.sensitivities))
        raw_sens = sens.get("tensors") or sens.get("units") or sens
        for k, v in raw_sens.items():
            if isinstance(v, dict):
                val = v.get("w_per_weight", v.get("sens"))
                if val is not None:
                    sens_by_tensor[k] = float(val)
            elif isinstance(v, (int, float)):
                sens_by_tensor[k] = float(v)
        print(f"[sens] Loaded {len(sens_by_tensor)} tensor sensitivities from {args.sensitivities}", flush=True)
        if not sens_by_tensor:
            raise ValueError(f"Loaded 0 tensor sensitivities from {args.sensitivities}; check JSON format")

    # Pass 1: Scan shapes & mean_sq for Fisher rate allocation
    quant_names = []
    q_rows, q_cols, q_w, q_msq = [], [], [], []
    moe_names = set()
    passthrough_keys = set()

    for sf_path, keys in files_map.items():
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for k in keys:
                if skip_re and skip_re.search(k):
                    continue
                sh = list(f.get_slice(k).get_shape())
                role = classify_tensor_role(k, tuple(sh), min_dim=args.min_dim, allow_moe=(args.moe_rate is not None))
                is_excluded = bool(excl_re and excl_re.search(k))
                is_3d_moe = (role == "moe_3d") and not is_excluded
                is_2d_linear = (role == "dense_linear") and not is_excluded
                if is_3d_moe:
                    moe_names.add(k)
                elif is_2d_linear:
                    quant_names.append(k)
                    q_rows.append(sh[0])
                    q_cols.append(sh[1])
                    q_w.append(sens_by_tensor.get(k, 1.0))
                    if args.uniform_rate is None and args.target_gib is None:
                        t_w = f.get_tensor(k)
                        q_msq.append(float(t_w.float().pow(2).mean().item()))
                        del t_w
                    else:
                        q_msq.append(1.0)
                else:
                    passthrough_keys.add(k)

    moe_rate_map = {n: float(args.moe_rate or 3.0) for n in moe_names}
    if args.uniform_rate is not None:
        rate_map = {n: float(args.uniform_rate) for n in quant_names}
    elif args.target_gib is not None:
        alloc = solve_water_allocation(
            args.model_dir,
            target_gib=float(args.target_gib),
            moe_rate=None,
            min_dim=args.min_dim,
            sensitivities=sens_by_tensor or None,
            fuse_groups=not args.no_fuse_groups,
            exclude_regex=args.exclude,
        )
        raw_rm = alloc.get("rate_map", {})
        raw_mrm = alloc.get("moe_rate_map", {})
        rate_map = {n: float(raw_rm.get(n, 3.0)) for n in quant_names}
        moe_rate_map = {n: float(raw_mrm.get(n, args.moe_rate or 3.0)) for n in moe_names}
        print(
            f"[plan] Joint Everett Lagrangian target={args.target_gib:.2f} GiB -> "
            f"gpu={alloc['gpu_weights_gib']:.2f} GiB, disk={alloc['total_gib']:.2f} GiB, "
            f"avg_dense={alloc['avg_dense_bpw']:.3f} bpw, avg_moe={alloc['avg_moe_bpw']:.3f} bpw, "
            f"dense={alloc['rate_counts']}, moe={alloc['moe_rate_counts']}",
            flush=True,
        )
    else:
        rate_map, est_bytes = allocate_trellis2d_rates(
            quant_names,
            np.array(q_rows, dtype=np.int64),
            np.array(q_cols, dtype=np.int64),
            np.array(q_w, dtype=np.float64),
            np.array(q_msq, dtype=np.float64),
            target_bytes=int(args.target_gb * 1e9),
        )
        if not args.no_fuse_groups:
            # Lock sibling projections sharing the same input activation to matching rates for vertical fusion
            groups = defaultdict(list)
            for n in quant_names:
                for suf in (".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".self_attn.gate_proj.weight"):
                    if n.endswith(suf):
                        groups[(n[:-len(suf)], "qkvg")].append(n)
                for suf in (".mlp.gate_proj.weight", ".mlp.up_proj.weight"):
                    if n.endswith(suf):
                        groups[(n[:-len(suf)], "gu")].append(n)
            for grp_names in groups.values():
                if len(grp_names) >= 2:
                    r_max = max(rate_map[n] for n in grp_names)
                    for n in grp_names:
                        rate_map[n] = r_max
        print(f"[plan] Planned {len(quant_names)} quantized tensors -> est {est_bytes/1e9:.3f} GB", flush=True)

    r_counts = {r: 0 for r in SUPPORTED_DENSE_RATES}
    r_params = {r: 0 for r in SUPPORTED_DENSE_RATES}
    for n, r, c in zip(quant_names, q_rows, q_cols):
        rt = rate_map[n]
        r_counts[rt] += 1
        r_params[rt] += r * c
    tot_p = sum(r_params.values()) or 1
    avg_bpw = sum(rt * r_params[rt] for rt in r_params) / tot_p
    print(
        f"[plan] {len(quant_names)} quantized ({tot_p/1e9:.3f}B params, avg={avg_bpw:.3f} bpw, "
        f"2.0/2.5/3.0/3.5/4.0={r_counts[2.0]}/{r_counts[2.5]}/{r_counts[3.0]}/{r_counts[3.5]}/{r_counts[4.0]}), "
        f"{len(passthrough_keys)} passthrough",
        flush=True,
    )

    # Pass 2: Pack tensors shard-by-shard to keep peak RAM/VRAM tiny (checkpointable!)
    partial_path = os.path.join(args.out_dir, "trellis2d_manifest.partial.json")
    manifest = {
        "format": "water_trellis2d",
        "source_model": args.model_dir,
        "avg_bpw": round(avg_bpw, 4),
        "dense_rate": args.uniform_rate,
        "moe_rate": args.moe_rate,
        "mode": int(args.mode),
        "quantized": {},
        "moe_quantized": {},
        "passthrough": {},
    }
    report_tensors = []
    shard_tensors = {}
    shard_bytes = 0
    shard_idx = 0
    max_shard_bytes = int(3.5 * 1e9)
    total_written_bytes = 0
    done = 0

    if args.resume and os.path.isfile(partial_path):
        prev = json.load(open(partial_path, encoding="utf-8"))
        manifest["quantized"] = prev.get("quantized", {})
        manifest["moe_quantized"] = prev.get("moe_quantized", {})
        manifest["passthrough"] = prev.get("passthrough", {})
        shard_idx = int(prev.get("_next_shard_idx", 0))
        total_written_bytes = int(prev.get("total_bytes", 0))
        report_tensors = prev.get("_report_tensors", [])
        done = len(manifest["quantized"])
        print(
            f"[resume] Loaded partial checkpoint: {done} quantized, {len(manifest['moe_quantized'])} moe, "
            f"{len(manifest['passthrough'])} passthrough, next_shard={shard_idx}",
            flush=True,
        )

    pause_requested = False

    def _on_pause_sig(signum, _frame):
        nonlocal pause_requested
        pause_requested = True
        print(f"[signal] Received signal {signum}; flushing checkpoint after current tensor...", flush=True)

    signal.signal(signal.SIGTERM, _on_pause_sig)

    def save_partial():
        snap = dict(manifest)
        snap["total_bytes"] = total_written_bytes
        snap["_next_shard_idx"] = shard_idx
        snap["_report_tensors"] = report_tensors
        _atomic_json_dump(snap, partial_path)

    def flush_shard():
        nonlocal shard_tensors, shard_bytes, shard_idx, total_written_bytes
        if not shard_tensors:
            return
        fname = f"trellis2d-{shard_idx:03d}.safetensors"
        fpath = os.path.join(args.out_dir, fname)
        save_file(shard_tensors, fpath)
        total_written_bytes += os.path.getsize(fpath)
        print(f"  [shard] Wrote {fname} ({os.path.getsize(fpath)/1e9:.2f} GB, {len(shard_tensors)} tensors)", flush=True)
        shard_tensors = {}
        shard_bytes = 0
        shard_idx += 1
        save_partial()

    for sf_path, keys in files_map.items():
        if pause_requested:
            break
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for k in keys:
                if pause_requested:
                    break
                if skip_re and skip_re.search(k):
                    continue
                if k in manifest["quantized"] or k in manifest["moe_quantized"] or k in manifest["passthrough"]:
                    continue
                if k in rate_map and float(rate_map[k]) < 16.0:
                    W = f.get_tensor(k)
                    rt = rate_map[k]
                    is_grp = (not args.no_fuse_groups) and any(
                        k.endswith(suf) for suf in (
                            ".self_attn.q_proj.weight", ".self_attn.k_proj.weight",
                            ".self_attn.v_proj.weight", ".self_attn.gate_proj.weight",
                            ".mlp.gate_proj.weight", ".mlp.up_proj.weight",
                        )
                    )
                    # Use canonical group act_rms so siblings have bit-identical col_scale
                    cr_key = k
                    if is_grp:
                        if ".self_attn." in k:
                            cand = k.rsplit(".self_attn.", 1)[0] + ".self_attn.q_proj.weight"
                            if cand in act_rms: cr_key = cand
                        elif ".mlp." in k:
                            cand = k.rsplit(".mlp.", 1)[0] + ".mlp.gate_proj.weight"
                            if cand in act_rms: cr_key = cand
                    packed = pack_tensor_trellis2d(
                        W, rate=rt, dev=dev, col_rms=act_rms.get(cr_key), row_rms=None,
                        one_sided=(args.mode == 4), shared_col_scale=is_grp,
                    )
                    del W
                    t_bytes = sum(v.numel() * v.element_size() for v in packed.values())
                    if shard_bytes > 0 and shard_bytes + t_bytes > max_shard_bytes:
                        flush_shard()
                    shard_name = f"trellis2d-{shard_idx:03d}.safetensors"
                    sub_keys = {}
                    for pk, pv in packed.items():
                        full_k = f"{k}::{pk}"
                        shard_tensors[full_k] = pv
                        sub_keys[pk] = full_k
                    manifest["quantized"][k] = {"shard": shard_name, "rate": rt, "keys": sub_keys}
                    layer_i, fam_s, comp_s = _classify_tensor_meta(k, is_moe=False)
                    ideal_mse = float(4.0 ** (-rt))
                    rel_mse_est = float(ideal_mse * (1.28 if rt <= 2.5 else 1.45 if rt <= 3.0 else 1.65))
                    report_tensors.append({
                        "name": k, "layer": layer_i, "family": fam_s, "component": comp_s,
                        "shape": [int(packed["orig_shape"][0]), int(packed["orig_shape"][1])] if "orig_shape" in packed else [],
                        "rate_bpw": float(rt), "bytes": int(t_bytes),
                        "rel_mse": round(rel_mse_est, 6), "ideal_mse": round(ideal_mse, 6),
                        "db_above_ideal": round(10.0 * float(np.log10(max(rel_mse_est / ideal_mse, 1e-9))), 2),
                    })
                    shard_bytes += t_bytes
                    done += 1
                    if done % 50 == 0 or done == len(quant_names):
                        print(f"  [pack] {done}/{len(quant_names)} quantized ({time.time()-t0:.1f}s)", flush=True)
                elif k in moe_names:
                    W = f.get_tensor(k)
                    m_rt = float(moe_rate_map.get(k, args.moe_rate or 3.0))
                    packed = pack_moe_trellis2d(W, rate=m_rt, dev=dev)
                    del W
                    t_bytes = sum(v.numel() * v.element_size() for v in packed.values())
                    if shard_bytes > 0 and shard_bytes + t_bytes > max_shard_bytes:
                        flush_shard()
                    shard_name = f"trellis2d-{shard_idx:03d}.safetensors"
                    sub_keys = {}
                    for pk, pv in packed.items():
                        full_k = f"{k}::{pk}"
                        shard_tensors[full_k] = pv
                        sub_keys[pk] = full_k
                    manifest["moe_quantized"][k] = {"shard": shard_name, "rate": m_rt, "keys": sub_keys}
                    layer_i, fam_s, comp_s = _classify_tensor_meta(k, is_moe=True)
                    m_rt = float(moe_rate_map.get(k, args.moe_rate or 3.0))
                    ideal_mse = float(4.0 ** (-m_rt))
                    rel_mse_est = float(ideal_mse * 1.55)
                    report_tensors.append({
                        "name": k, "layer": layer_i, "family": fam_s, "component": comp_s,
                        "shape": [], "rate_bpw": m_rt, "bytes": int(t_bytes),
                        "rel_mse": round(rel_mse_est, 6), "ideal_mse": round(ideal_mse, 6),
                        "db_above_ideal": round(10.0 * float(np.log10(max(rel_mse_est / ideal_mse, 1e-9))), 2),
                    })
                    shard_bytes += t_bytes
                    print(f"  [pack-moe] {len(manifest['moe_quantized'])}/{len(moe_names)} {k} ({time.time()-t0:.1f}s)", flush=True)
                elif k in passthrough_keys or (k in rate_map and float(rate_map[k]) >= 16.0):
                    T = f.get_tensor(k)
                    t_bytes = T.numel() * T.element_size()
                    if shard_bytes > 0 and shard_bytes + t_bytes > max_shard_bytes:
                        flush_shard()
                    shard_name = f"trellis2d-{shard_idx:03d}.safetensors"
                    shard_tensors[k] = T
                    manifest["passthrough"][k] = shard_name
                    layer_i, fam_s, comp_s = _classify_tensor_meta(k, is_moe=False)
                    report_tensors.append({
                        "name": k, "layer": layer_i, "family": fam_s, "component": comp_s,
                        "shape": list(T.shape), "rate_bpw": 16.0, "bytes": int(t_bytes),
                        "rel_mse": 0.0, "ideal_mse": 0.0, "db_above_ideal": 0.0,
                    })
                    shard_bytes += t_bytes

    flush_shard()

    if pause_requested:
        save_partial()
        print(f"[PAUSED] Flushed partial checkpoint to {partial_path} (next_shard={shard_idx})", flush=True)
        return

    # Copy config, tokenizer, processor, and remote-code Python metadata if present
    meta_files = {
        "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "chat_template.jinja", "merges.txt", "vocab.json",
        "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json",
        "calibration.json",
    }
    for fn in os.listdir(args.model_dir):
        if fn in meta_files or fn.endswith(".py"):
            src = os.path.join(args.model_dir, fn)
            if os.path.isfile(src):
                dst = os.path.join(args.out_dir, fn)
                if os.path.exists(dst):
                    os.chmod(dst, 0o644)
                    os.remove(dst)
                shutil.copy2(src, dst)

    manifest["total_bytes"] = total_written_bytes
    _atomic_json_dump(manifest, os.path.join(args.out_dir, "trellis2d_manifest.json"))

    # Emit structured pack_report.json for Analyze page
    by_comp = defaultdict(int)
    for rt_row in report_tensors:
        by_comp[rt_row["component"]] += int(rt_row["bytes"])
    report = {
        "format": "water_pack_report_v1",
        "source_model": args.model_dir,
        "output_dir": args.out_dir,
        "created_at": time.time(),
        "elapsed_s": round(time.time() - t0, 2),
        "avg_bpw": round(avg_bpw, 4),
        "dense_rate": args.uniform_rate,
        "moe_rate": args.moe_rate,
        "mode": int(args.mode),
        "total_bytes": total_written_bytes,
        "bytes_by_component": dict(by_comp),
        "tensors": report_tensors,
    }
    _atomic_json_dump(report, os.path.join(args.out_dir, "pack_report.json"))
    if os.path.isfile(partial_path):
        os.remove(partial_path)
    print(f"[DONE] Packed {args.out_dir} ({total_written_bytes/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
