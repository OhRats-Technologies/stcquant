#!/usr/bin/env python3
"""Derive a pack whose `lm_head` is stored at a scalar Water rate (5, 6 or 8 bpw). Needs no CUDA and no data.

Everything else is linked from the source pack. This is mode 4 of `water/codecs/trellis2d.py` without a preconditioner; that
module does not import on a Mac.

  PYTHONPATH=. python scripts/pack/quantize_head.py --pack-dir P --rate 6 --out P_head6
"""
import argparse
import json
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.emit import CODEC_SPECS, pack_scalar_rht_pairs  # noqa: E402
from water.codecs.cpu_reference import PackReader, ReferenceLinear, lane_rows_cols  # noqa: E402
from water.codecs.rht import get_rht_perm, largest_pow2_divisor, rht_fwd  # noqa: E402

HEAD = "lm_head.weight"
SHARD = "lm_head.safetensors"
SEED = 100003  # the packer's seed for a tensor's transform; any value gives a valid pack


def encode_scalar(weight: torch.Tensor, rate: float) -> dict:
    n, k = weight.shape
    perm = get_rht_perm(k, torch.device("cpu"), SEED + 31)[0]
    x = rht_fwd(weight.float()[:, perm], largest_pow2_divisor(k), SEED)
    scale = x.pow(2).mean(-1).sqrt().clamp_min(1e-8)
    tiles_m, tiles_k = -(-n // 32), -(-k // 128)
    padded = torch.zeros(tiles_m * 32, tiles_k * 128)
    padded[:n, :k] = x / scale[:, None]
    rows, cols = (torch.from_numpy(i) for i in lane_rows_cols())
    tiles = padded.view(tiles_m, 2, 16, tiles_k, 64, 2).permute(0, 3, 1, 2, 4, 5)
    words, step = pack_scalar_rht_pairs(tiles[:, :, :, rows, cols, :], CODEC_SPECS[rate].bits_per_weight)
    return {"mode": torch.tensor(4, dtype=torch.int32), "shape": torch.tensor([n, k, SEED]), "rate": torch.tensor(rate),
            "W_packed": words.contiguous(), "row_eff_scale": scale * float(step)}


def relative_mse(weight: torch.Tensor, packed: dict) -> float:
    """Error of the packed bytes as the reference decodes them. The transform is orthonormal, so compare after it."""
    decoded = ReferenceLinear(packed, {})
    err = total = 0.0
    for i in range(0, weight.shape[0], 8192):
        want = decoded.transform(weight[i:i + 8192].float())
        err += float((decoded.code[i:i + 8192] * decoded.row_scale[i:i + 8192, None] - want).pow(2).sum())
        total += float(want.pow(2).sum())
    return err / total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--rate", type=float, required=True, choices=sorted(r for r, s in CODEC_SPECS.items() if s.codec == "scalar_rht"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pack = PackReader(args.pack_dir)
    weight = pack.passthrough(HEAD)
    packed = encode_scalar(weight, args.rate)
    print(f"{HEAD} at {args.rate} bpw: relative MSE {relative_mse(weight, packed):.2e}")
    os.makedirs(args.out)
    for name in os.listdir(args.pack_dir):
        if name != "trellis2d_manifest.json":
            os.symlink(os.path.realpath(os.path.join(args.pack_dir, name)), os.path.join(args.out, name))
    save_file({f"{HEAD}.{k}": v for k, v in packed.items()}, os.path.join(args.out, SHARD))
    manifest = pack.manifest
    del manifest["passthrough"][HEAD]
    manifest["quantized"][HEAD] = {"rate": args.rate, "shard": SHARD, "keys": {k: f"{HEAD}.{k}" for k in packed}}
    with open(os.path.join(args.out, "trellis2d_manifest.json"), "w") as f:
        json.dump(manifest, f)


if __name__ == "__main__":
    main()
