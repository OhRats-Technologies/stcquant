#!/usr/bin/env python3
"""Derive a pack whose token embeddings are stored at a Water rate. Everything else is linked from the source pack.

  PYTHONPATH=. python scripts/pack/pack_embedding.py --pack-dir P --rate 4 --out P_embed4
"""

import argparse
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.trellis2d.encode import pack_tensor_trellis2d  # noqa: E402

MANIFEST = "trellis2d_manifest.json"
SHARD = "embedding.safetensors"


def without(path: str, name: str, out: str) -> None:
    """Copy a shard except one tensor, or write nothing if that was all it held."""
    with safe_open(path, "pt") as f:
        rest = {k: f.get_tensor(k) for k in f.keys() if k != name}
    if rest:
        save_file(rest, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    with open(os.path.join(args.pack_dir, MANIFEST), encoding="utf-8") as f:
        manifest = json.load(f)
    found = [k for k in manifest["passthrough"] if k.endswith("embed_tokens.weight")]
    if len(found) != 1:
        raise SystemExit(f"{args.pack_dir} has {len(found)} plain token embeddings, not one")
    name, old = found[0], manifest["passthrough"].pop(found[0])
    with safe_open(os.path.join(args.pack_dir, old), "pt") as f:
        weight = f.get_tensor(name)
    packed = {k: v.contiguous() for k, v in pack_tensor_trellis2d(weight, args.rate, torch.device(args.device)).items()}
    os.makedirs(args.out)
    for file in os.listdir(args.pack_dir):
        path = os.path.join(args.pack_dir, file)
        if file == old:
            without(path, name, os.path.join(args.out, file))
        elif file != MANIFEST and os.path.isfile(path):
            os.symlink(os.path.realpath(path), os.path.join(args.out, file))
    keys = {k: f"{name}::{k}" for k in packed}
    save_file({keys[k]: v for k, v in packed.items()}, os.path.join(args.out, SHARD))
    manifest["quantized"][name] = {"shard": SHARD, "rate": args.rate, "keys": keys}
    with open(os.path.join(args.out, MANIFEST), "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    saved = weight.numel() * weight.element_size() - sum(v.numel() * v.element_size() for v in packed.values())
    print(f"{name} at {args.rate} bits: {saved / 1e9:.2f} GB smaller")


if __name__ == "__main__":
    main()
