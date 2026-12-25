#!/usr/bin/env python3
"""Measure the lossless BF16 rate of each tensor class by building and verifying a real pack.

Classes: 0 = Engram table, 1 = routed experts of layers 0..17, 2 = dense trunk, embed and
lm_head. An order-0 arithmetic coder over BF16 symbols (`kernels/lossless_bf16_pack.cpp`)
packs every tensor and decodes it back; the JSON records bits per weight per class and the
mismatch count. The allocator uses these rates as the cost of the lossless operating point.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from benchmarks.qwen4.harness import (
    ENGRAM_NUMEL, Qwen4StreamingHarness,
)

MODEL_DIR = "/models/Qwen4-35B-A3B"
TMP = "/tmp/opencode" if os.path.isdir("/tmp/opencode") else "/tmp"
PACK_PATH = "/home/fer/.cache/qwen4_lossless_bf16.pack"


def main():
    os.makedirs(os.path.dirname(PACK_PATH), exist_ok=True)
    h = Qwen4StreamingHarness()
    idx = h.weight_map
    # Build checkpoint tensor manifest matching harness size accounting.
    routed = []
    for L in range(18):
        for suffix in ("gate_up_proj", "down_proj"):
            ck = f"model.language_model.layers.{L}.mlp.experts.{suffix}"
            routed.append(ck)
    dense_keys = []
    for mk in h.dense_linear_names:
        if mk.startswith("model.language_model."):
            ck = mk
        elif mk.startswith("model."):
            ck = "model.language_model." + mk[len("model."):]
        else:
            ck = mk
        if ck not in idx:
            raise SystemExit(f"missing dense key {mk} -> {ck}")
        dense_keys.append(ck)
    embed_keys = []
    for mk in h.embed_lmhead_names:
        if mk == "model.embed_tokens.weight":
            ck = "model.language_model.embed_tokens.weight"
        elif mk.startswith("model.language_model."):
            ck = mk
        else:
            ck = mk
        if ck not in idx:
            raise SystemExit(f"missing embed key {mk} -> {ck}")
        embed_keys.append(ck)
    engram_keys = sorted(k for k in idx if "ngram_embedding" in k)
    entries = []
    for ck in engram_keys:
        entries.append((0, ck))
    for ck in routed:
        entries.append((1, ck))
    for ck in dense_keys + embed_keys:
        entries.append((2, ck))
    # Deduplicate while preserving category.
    seen = set()
    entries = [(c, k) for c, k in entries if not (k in seen or seen.add(k))]
    manifest = os.path.join(TMP, "qwen4_lossless_bf16_manifest.tsv")
    tensors_meta = {}
    with open(manifest, "w") as mf:
        for cat, ck in entries:
            path = os.path.join(MODEL_DIR, idx[ck])
            with open(path, "rb") as f:
                hlen = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(hlen))
            info = header[ck]
            off = 8 + hlen + info["data_offsets"][0]
            numel = 1
            for s in info["shape"]:
                numel *= s
            if info["dtype"] != "BF16":
                raise SystemExit(f"non-BF16 exact tensor {ck}: {info['dtype']}")
            tensors_meta[ck] = numel
            mf.write(f"{cat}\t{path}\t{off}\t{numel}\t{ck}\n")
    print(f"[manifest] tensors={len(entries)} dense={len(dense_keys)} embed={len(embed_keys)} routed={len(routed)} engram={len(engram_keys)}", flush=True)

    src = os.path.join(ROOT, "kernels", "lossless_bf16_pack.cpp")
    exe = os.path.join(TMP, "lossless_bf16_pack")
    subprocess.run(["g++", "-O3", "-std=c++17", "-fopenmp", src, "-o", exe], check=True)
    pack_json = os.path.join(TMP, "qwen4_lossless_pack_summary.json")
    verify_json = os.path.join(TMP, "qwen4_lossless_verify_summary.json")
    if not os.path.exists(PACK_PATH) or os.environ.get("REBUILD_PACK", "1") == "1":
        subprocess.run([exe, "pack", manifest, PACK_PATH, pack_json], check=True)
    subprocess.run([exe, "verify", manifest, PACK_PATH, verify_json], check=True)
    pack = json.load(open(pack_json))
    verify = json.load(open(verify_json))
    pack_bytes = os.path.getsize(PACK_PATH)
    exact_weights = sum(pack["weights"])
    other_bytes = h.other_unquant_bytes
    out = {
        "pack": {
            "path": PACK_PATH,
            "bytes": pack_bytes,
            "tensors": pack["tensors"],
            "chunks": pack["chunks"],
            "weights": exact_weights,
            "bits_per_weight": pack_bytes * 8.0 / exact_weights,
            "category_weights": pack["weights"],
            "category_encoded_chunk_bytes": pack["encoded_chunk_bytes"],
            "category_bits_per_weight": pack["bits_per_weight"],
            "scan_seconds": pack["scan_seconds"],
            "pack_seconds": pack["pack_seconds"],
            "verify": verify,
        },
        "other_unquant_bytes": other_bytes,
    }
    outp = os.path.join(ROOT, "benchmarks", "results", "qwen4_lossless_bf16.json")
    json.dump(out, open(outp, "w"), indent=1)
    print(f"Saved {outp}", flush=True)


if __name__ == "__main__":
    main()
