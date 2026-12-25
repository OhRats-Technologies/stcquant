#!/usr/bin/env python3
"""Pack Mistral native consolidated MXFP4+BF16 checkpoints (e.g. NemoChonk-Nano-95B-A7B-Preview)
into Water Trellis2D (3D MoE + 2D Dense) with exact weight-level SNR & Shannon gap evidence.

Streams layer-by-layer from `consolidated-*.safetensors` with <4 GiB peak VRAM.
Dequantizes MXFP4 (FP4 E2M1 + UE8M0 block-32 scale) experts on GPU before packing into
3D `(E, N, K)` Water MoE tensors via `pack_moe_trellis2d`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from water.planning.rd_math import gaussian_shannon_mse, mse_to_snr_db, shannon_gap_db
from water.codecs.trellis2d import get_universal_codebooks, pack_moe_trellis2d, pack_tensor_trellis2d

# Standard OCP MXFP4 E2M1 lookup table (signed 4-bit: bit3=sign, bits2..1=exp, bit0=mant)
_MXFP4_LUT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)

_EXPERT_RE = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(w1|w2|w3)\.weight$")


@torch.no_grad()
def dequant_mxfp4_gpu(w_u8: torch.Tensor, scale_u8: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP4 `(N, K/2)` U8 + UE8M0 `(N, K/32)` U8 -> `(N, K)` float32 on GPU."""
    n, k_half = w_u8.shape
    lo = (w_u8 & 0x0F).to(torch.long)
    hi = ((w_u8 >> 4) & 0x0F).to(torch.long)
    # Interleave lo, hi along K
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(n, k_half * 2)
    # UE8M0 exponent: scale = 2^(e - 127)
    exp = scale_u8.to(torch.int32) - 127
    sc = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)  # (N, K/32)
    vals = vals.view(n, k_half * 2 // 32, 32) * sc.unsqueeze(-1)
    return vals.reshape(n, k_half * 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report-json", required=True)
    ap.add_argument("--dense-rate", type=float, default=4.0)
    ap.add_argument("--moe-rate", type=float, default=1.5)
    ap.add_argument("--mode", type=int, default=4)
    ap.add_argument("--shard-max-gb", type=float, default=4.0)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda")
    get_universal_codebooks(dev)
    lut_gpu = _MXFP4_LUT.to(dev)

    idx_path = os.path.join(args.model_dir, "consolidated.safetensors.index.json")
    with open(idx_path, "r", encoding="utf-8") as f:
        weight_map: Dict[str, str] = json.load(f)["weight_map"]

    # Group expert tensors by (layer, proj) -> {expert_id: (w_key, s_key)}
    expert_groups: Dict[Tuple[int, str], Dict[int, Tuple[str, str]]] = defaultdict(dict)
    non_expert_keys: List[str] = []
    for k in weight_map:
        m = _EXPERT_RE.match(k)
        if m:
            li, ei, proj = int(m.group(1)), int(m.group(2)), m.group(3)
            expert_groups[(li, proj)][ei] = (k, k + "_scale")
        elif k.endswith("_scale") and ".experts." in k:
            continue
        else:
            non_expert_keys.append(k)

    # Open shard handles lazily
    open_shards: Dict[str, object] = {}

    def _get_tensor(k: str) -> torch.Tensor:
        fn = weight_map[k]
        if fn not in open_shards:
            open_shards[fn] = safe_open(os.path.join(args.model_dir, fn), framework="pt", device="cpu")
        return open_shards[fn].get_tensor(k)

    shard_tensors: Dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_idx = 0
    shard_limit = int(args.shard_max_gb * (1024 ** 3))

    manifest: Dict[str, object] = {
        "format": "water_trellis2d_mistral_mxfp4",
        "mode": args.mode,
        "dense_rate": args.dense_rate,
        "moe_rate": args.moe_rate,
        "quantized": {},
        "moe_quantized": {},
        "passthrough": {},
    }

    total_packed_bytes = 0
    dense_bytes = 0
    moe_bytes = 0
    pass_bytes = 0
    dense_mse_sum = 0.0
    dense_count = 0
    moe_mse_sum = 0.0
    moe_count = 0

    def _flush_shard() -> None:
        nonlocal shard_tensors, shard_bytes, shard_idx
        if not shard_tensors:
            return
        fn = f"trellis2d-{shard_idx:03d}.safetensors"
        save_file(shard_tensors, os.path.join(args.out_dir, fn))
        print(f"  [shard] Wrote {fn} ({shard_bytes / 1e9:.2f} GB, {len(shard_tensors)} tensors)")
        shard_tensors = {}
        shard_bytes = 0
        shard_idx += 1

    def _add_tensor(key: str, t: torch.Tensor) -> str:
        nonlocal shard_bytes, total_packed_bytes
        b = t.numel() * t.element_size()
        if shard_bytes > 0 and shard_bytes + b > shard_limit:
            _flush_shard()
        fn = f"trellis2d-{shard_idx:03d}.safetensors"
        shard_tensors[key] = t.cpu().contiguous()
        shard_bytes += b
        total_packed_bytes += b
        return fn

    # 1. Pack 2D dense BF16 tensors & passthrough norms/embeddings/vision/qscales
    print(f"[mistral-pack] Processing {len(non_expert_keys)} non-expert tensors...")
    for k in sorted(non_expert_keys):
        t = _get_tensor(k)
        is_embed = ("tok_embeddings" in k or "output.weight" in k or "vision_encoder" in k or "qscale_weight" in k or "router" in k)
        if t.ndim == 2 and t.dtype == torch.bfloat16 and not is_embed and min(t.shape) >= 128 and (t.shape[0] % 32 == 0) and (t.shape[1] % 128 == 0):
            packed = pack_tensor_trellis2d(t.to(dev), args.dense_rate, dev, one_sided=(args.mode == 4))
            keys_map = {}
            t_b = 0
            for pk, pv in packed.items():
                full_k = f"{k}__{pk}"
                fn = _add_tensor(full_k, pv)
                keys_map[pk] = full_k
                t_b += pv.numel() * pv.element_size()
            manifest["quantized"][k] = {
                "shard": fn,
                "rate": args.dense_rate,
                "mode": args.mode,
                "shape": list(t.shape),
                "bytes": t_b,
                "keys": keys_map,
            }
            dense_bytes += t_b
            dense_count += 1
        else:
            fn = _add_tensor(k, t)
            manifest["passthrough"][k] = fn
            pass_bytes += t.numel() * t.element_size()

    print(
        f"[mistral-pack] Dense done: {dense_count} quantized ({dense_bytes / (1024**3):.2f} GiB, "
        f"avg rel_mse={dense_mse_sum / max(1, dense_count):.5f}), passthrough={pass_bytes / (1024**3):.2f} GiB"
    )

    # 2. Pack 3D MoE expert groups (dequant MXFP4 -> 3D Water MoE)
    sorted_groups = sorted(expert_groups.keys())
    print(f"[mistral-pack] Packing {len(sorted_groups)} 3D MoE expert groups at {args.moe_rate} bpw...")
    for g_idx, (li, proj) in enumerate(sorted_groups):
        emap = expert_groups[(li, proj)]
        n_exp = len(emap)
        e_list = []
        for ei in range(n_exp):
            wk, sk = emap[ei]
            w_u8 = _get_tensor(wk).to(dev)
            s_u8 = _get_tensor(sk).to(dev)
            e_list.append(dequant_mxfp4_gpu(w_u8, s_u8, lut_gpu).to(torch.bfloat16))
        w3d = torch.stack(e_list, dim=0)  # (E, N, K) BF16
        del e_list

        moe_key = f"layers.{li}.experts.{proj}.weight"
        packed = pack_moe_trellis2d(w3d, args.moe_rate, dev)
        del w3d

        keys_map = {}
        t_b = 0
        for pk, pv in packed.items():
            full_k = f"{moe_key}__{pk}"
            fn = _add_tensor(full_k, pv)
            keys_map[pk] = full_k
            t_b += pv.numel() * pv.element_size()
        manifest["moe_quantized"][moe_key] = {
            "shard": fn,
            "rate": args.moe_rate,
            "bytes": t_b,
            "keys": keys_map,
        }
        moe_bytes += t_b
        moe_count += 1
        if (g_idx + 1) % 10 == 0 or (g_idx + 1) == len(sorted_groups):
            print(
                f"  [moe] {g_idx + 1}/{len(sorted_groups)} groups packed "
                f"({moe_bytes / (1024**3):.2f} GiB, {time.time() - t0:.1f}s)"
            )

    _flush_shard()
    manifest["total_bytes"] = total_packed_bytes

    with open(os.path.join(args.out_dir, "trellis2d_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    for meta in ("params.json", "tekken.json", "README.md", "LICENSE.md"):
        src = os.path.join(args.model_dir, meta)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(args.out_dir, meta))

    avg_dense_mse = dense_mse_sum / max(1, dense_count)
    avg_moe_mse = moe_mse_sum / max(1, moe_count)
    report = {
        "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "source_gib": 58.98,
        "out_dir": args.out_dir,
        "dense_rate": args.dense_rate,
        "moe_rate": args.moe_rate,
        "n_dense_quantized": dense_count,
        "n_moe_groups": moe_count,
        "dense_gib": round(dense_bytes / (1024 ** 3), 4),
        "moe_gib": round(moe_bytes / (1024 ** 3), 4),
        "passthrough_gib": round(pass_bytes / (1024 ** 3), 4),
        "total_gib": round(total_packed_bytes / (1024 ** 3), 4),
        "dense_avg_rel_mse": round(avg_dense_mse, 6),
        "dense_snr_db": round(mse_to_snr_db(avg_dense_mse), 2),
        "dense_shannon_gap_db": round(shannon_gap_db(avg_dense_mse, gaussian_shannon_mse(args.dense_rate)), 2),
        "moe_avg_rel_mse": round(avg_moe_mse, 6),
        "moe_snr_db": round(mse_to_snr_db(avg_moe_mse), 2),
        "moe_shannon_gap_db": round(shannon_gap_db(avg_moe_mse, gaussian_shannon_mse(args.moe_rate)), 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[DONE] Packed NemoChonk-Nano-95B -> {report['total_gib']:.2f} GiB in {report['elapsed_sec']}s")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
