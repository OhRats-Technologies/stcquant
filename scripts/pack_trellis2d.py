#!/usr/bin/env python3
"""Pack any Hugging Face model (Muse-Glimmer-1.5-30B, DFlash-2 drafter, Qwen4-35B-A3B)
into Water 2D Bitshift-Trellis LUT format for zero-materialization Tensor Core serving.

Usage:
  # Pack DFlash-2 drafter (~1.0 GB, uniform 3.0 bpw on all 2D linears):
  python scripts/pack_trellis2d.py \
      --model-dir /models/Muse-Glimmer-1.5-30B-assistant \
      --out-dir /home/fer/water_muse_out/dflash2-trellis3 \
      --uniform-rate 3.0 \
      --exclude "codebook|base_kernel|norm"

  # Pack Muse-Glimmer-1.5-30B text model (~9.5 GB linear weights, Fisher 2.0/2.5/3.0 bpw):
  python scripts/pack_trellis2d.py \
      --model-dir /models/Muse-Glimmer-1.5-30B \
      --out-dir /home/fer/water_muse_out/muse-trellis-9.5g \
      --target-gb 9.5 \
      --sensitivities /home/fer/water_muse_out/sensitivities.json \
      --act-rms /home/fer/water_muse_out/act_rms.npz \
      --exclude "vision_tower|multi_modal_projector|embed_tokens"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.trellis2d import RATE_SPECS, allocate_trellis2d_rates, get_universal_codebooks, pack_moe_trellis2d, pack_tensor_trellis2d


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
    ap.add_argument("--uniform-rate", type=float, default=None, choices=[2.0, 2.5, 3.0, 4.0], help="Fixed rate for all 2D weights")
    ap.add_argument("--moe-rate", type=float, default=None, choices=[3.0], help="Rate for 3D MoE expert tensors (e.g. 3.0)")
    ap.add_argument("--sensitivities", default=None)
    ap.add_argument("--act-rms", default=None)
    ap.add_argument("--exclude", default=None, help="Regex for tensors to keep verbatim (e.g. vision|embed_tokens)")
    ap.add_argument("--skip-regex", default=None, help="Regex for tensors to omit completely (e.g. vision_tower)")
    ap.add_argument("--min-dim", type=int, default=128)
    ap.add_argument("--no-fuse-groups", action="store_true")
    args = ap.parse_args()

    if args.target_gb is None and args.uniform_rate is None:
        raise ValueError("Specify either --target-gb or --uniform-rate")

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
        for k, v in sens.get("tensors", sens.get("units", {})).items():
            sens_by_tensor[k] = float(v["w_per_weight"] if isinstance(v, dict) else v)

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
                is_3d_moe = (
                    args.moe_rate is not None
                    and len(sh) == 3
                    and "experts" in k
                    and (sh[1] % 32 == 0)
                    and (sh[2] % 128 == 0)
                    and not (excl_re and excl_re.search(k))
                )
                is_2d_linear = (
                    len(sh) == 2
                    and k.endswith(".weight")
                    and min(sh[0], sh[1]) >= args.min_dim
                    and not (excl_re and excl_re.search(k))
                )
                if is_3d_moe:
                    moe_names.add(k)
                elif is_2d_linear:
                    quant_names.append(k)
                    q_rows.append(sh[0])
                    q_cols.append(sh[1])
                    q_w.append(sens_by_tensor.get(k, 1.0))
                    if args.uniform_rate is None:
                        t_w = f.get_tensor(k)
                        q_msq.append(float(t_w.float().pow(2).mean().item()))
                        del t_w
                    else:
                        q_msq.append(1.0)
                else:
                    passthrough_keys.add(k)

    if args.uniform_rate is not None:
        rate_map = {n: float(args.uniform_rate) for n in quant_names}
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

    r_counts = {2.0: 0, 2.5: 0, 3.0: 0, 4.0: 0}
    r_params = {2.0: 0, 2.5: 0, 3.0: 0, 4.0: 0}
    for n, r, c in zip(quant_names, q_rows, q_cols):
        rt = rate_map[n]
        r_counts[rt] += 1
        r_params[rt] += r * c
    tot_p = sum(r_params.values()) or 1
    avg_bpw = sum(rt * r_params[rt] for rt in r_params) / tot_p
    print(
        f"[plan] {len(quant_names)} quantized ({tot_p/1e9:.3f}B params, avg={avg_bpw:.3f} bpw, "
        f"2.0/2.5/3.0={r_counts[2.0]}/{r_counts[2.5]}/{r_counts[3.0]}), "
        f"{len(passthrough_keys)} passthrough",
        flush=True,
    )

    # Pass 2: Pack tensors shard-by-shard to keep peak RAM/VRAM tiny
    manifest = {
        "format": "water_trellis2d",
        "source_model": args.model_dir,
        "avg_bpw": round(avg_bpw, 4),
        "quantized": {},
        "moe_quantized": {},
        "passthrough": {},
    }
    shard_tensors = {}
    shard_bytes = 0
    shard_idx = 0
    max_shard_bytes = int(3.5 * 1e9)
    total_written_bytes = 0
    done = 0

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

    for sf_path, keys in files_map.items():
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for k in keys:
                if skip_re and skip_re.search(k):
                    continue
                if k in rate_map:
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
                        one_sided=True, shared_col_scale=is_grp,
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
                    shard_bytes += t_bytes
                    done += 1
                    if done % 50 == 0 or done == len(quant_names):
                        print(f"  [pack] {done}/{len(quant_names)} quantized ({time.time()-t0:.1f}s)", flush=True)
                elif k in moe_names:
                    W = f.get_tensor(k)
                    packed = pack_moe_trellis2d(W, rate=float(args.moe_rate), dev=dev)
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
                    manifest["moe_quantized"][k] = {"shard": shard_name, "rate": float(args.moe_rate), "keys": sub_keys}
                    shard_bytes += t_bytes
                    print(f"  [pack-moe] {len(manifest['moe_quantized'])}/{len(moe_names)} {k} ({time.time()-t0:.1f}s)", flush=True)
                elif k in passthrough_keys:
                    T = f.get_tensor(k)
                    t_bytes = T.numel() * T.element_size()
                    if shard_bytes > 0 and shard_bytes + t_bytes > max_shard_bytes:
                        flush_shard()
                    shard_name = f"trellis2d-{shard_idx:03d}.safetensors"
                    shard_tensors[k] = T
                    manifest["passthrough"][k] = shard_name
                    shard_bytes += t_bytes

    flush_shard()

    # Copy config & tokenizer metadata if present
    for meta in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "encoding_qwen4.py", "processing_qwen4.py", "processor_config.json", "preprocessor_config.json"):
        src = os.path.join(args.model_dir, meta)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(args.out_dir, meta))

    manifest["total_bytes"] = total_written_bytes
    with open(os.path.join(args.out_dir, "trellis2d_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[DONE] Packed {args.out_dir} ({total_written_bytes/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
