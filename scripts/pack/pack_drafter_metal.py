#!/usr/bin/env python3
"""Pack a DFlash-2 drafter with a Water trellis rate on a Mac. Needs no CUDA and no data.

  PYTHONPATH=. python scripts/pack/pack_drafter_metal.py --model-dir DRAFT_BF16 --rate 3 --out DRAFT_3b
"""
import argparse
import json
import os
import re
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.cpu_reference import ReferenceLinear, load_codebooks  # noqa: E402
from water.targets.metal import MetalBackend  # noqa: E402
from water.targets.metal_encode import MetalEncoder  # noqa: E402

KEEP = re.compile("codebook|base_kernel|norm")  # as `scripts/pack/pack_trellis2d.py` packs this drafter
DROP = re.compile("candidate_selector")  # unused: dead end 78 found the plain argmax better
SEED = 100003  # the packer's seed for a tensor's transform; equal seeds let projections share one RHT


def relative_mse(weight: torch.Tensor, packed: dict, rows: int) -> float:
    n, k, seed = packed["shape"].tolist()
    n = min(n, rows)
    part = {**packed, "shape": torch.tensor([n, k, seed]), "W_packed": packed["W_packed"][: -(-n // 32)], "row_eff_scale": packed["row_eff_scale"][:n]}
    decoded = ReferenceLinear(part, load_codebooks())
    want = decoded.transform(weight[:n].float())
    return float((decoded.code * decoded.row_scale[:, None] - want).pow(2).sum() / want.pow(2).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out)
    encoder, shard = MetalEncoder(MetalBackend(), args.rate), "drafter.safetensors"
    tensors, manifest = {}, {"format": "water_trellis2d", "mode": 4, "avg_bpw": args.rate, "quantized": {}, "passthrough": {}}
    with safe_open(os.path.join(args.model_dir, "model.safetensors"), "pt") as source:
        for name in source.keys():
            if DROP.search(name):
                continue
            weight, start = source.get_tensor(name), time.time()
            if KEEP.search(name) or weight.dim() != 2:
                tensors[name] = weight
                manifest["passthrough"][name] = shard
                continue
            packed = encoder.pack(weight, SEED)
            print(f"{name} {tuple(weight.shape)}: relative MSE {relative_mse(weight, packed, 256):.4f}, {time.time() - start:.1f} s", flush=True)
            keys = {part: f"{name}::{part}" for part in packed}
            tensors.update({keys[part]: value.contiguous() for part, value in packed.items()})
            manifest["quantized"][name] = {"shard": shard, "rate": args.rate, "keys": keys}
    save_file(tensors, os.path.join(args.out, shard))
    shutil.copy(os.path.join(args.model_dir, "config.json"), args.out)
    with open(os.path.join(args.out, "trellis2d_manifest.json"), "w") as f:
        json.dump(manifest, f)
    print(f"wrote {os.path.getsize(os.path.join(args.out, shard)) / 2**30:.2f} GiB to {args.out}")


if __name__ == "__main__":
    main()
