#!/usr/bin/env python3
"""Fetch the Metal test pack and the MLX 4-bit baseline (3.5 GB) into a directory, with SHA-256 checks.

  python scripts/setup_metal_dev.py --dir ~/.cache/ohrats-water/metal-dev
"""
import argparse
import hashlib
import os

from huggingface_hub import hf_hub_download

SMALL = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
MODELS = (
    ("OhRats/MiniCPM5-2B-Water", "4.0b/", "dl_pack", SMALL + ("trellis2d_manifest.json",), "trellis2d-000.safetensors",
     "9ef5bef817fc913e06d6ce96cb45f74ecf2d93665c7395fe73f4d268692a56f9"),
    ("openbmb/MiniCPM5-2B-MLX", "", "mlx4", SMALL + ("model.safetensors.index.json",), "model.safetensors",
     "c207798696a4a454e7ac211b25227625466c693335941cee8904fb922f295cc1"),
)


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    root = os.path.expanduser(ap.parse_args().dir)
    os.makedirs(os.path.join(root, "work"), exist_ok=True)
    for repo, sub, dest, small, weights, want in MODELS:
        for name in (*small, weights):
            path = hf_hub_download(repo, sub + name, local_dir=os.path.join(root, dest), token=False)
        if sha256(path) != want:
            raise SystemExit(f"hash mismatch: {path}")
        print(f"[ok] {path}")


if __name__ == "__main__":
    main()
