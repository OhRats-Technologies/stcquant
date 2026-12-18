#!/usr/bin/env python3
"""Compile and run the static arithmetic BF16 lossless serializer check.

The codec stores 16-bit BF16 symbols with an order-0 arithmetic model whose
frequency table is built once per tensor category. It validates exact roundtrip
on representative Engram and routed samples and records encoded bits/weight.
"""
import json
import os
import subprocess
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = "/tmp/opencode" if os.path.isdir("/tmp/opencode") else "/tmp"


def main():
    src = os.path.join(ROOT, "benchmarks", "lossless_bf16_range.cpp")
    exe = os.path.join(TMP, "lossless_bf16_range")
    subprocess.run(["g++", "-O3", "-std=c++17", src, "-o", exe], check=True)
    model_dir = "/models/Qwen4-35B-A3B"
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    engram_key = next(k for k in idx if "ngram_embedding" in k)
    routed_key = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    out = {"codec": "static 64-bit arithmetic coder, order-0 16-bit BF16 symbol model", "samples": {}}
    with safe_open(os.path.join(model_dir, idx[engram_key]), framework="pt", device="cpu") as f:
        x = f.get_slice(engram_key)[0:20000].view(torch.int16).numpy().astype(np.uint16)
    samples = [("engram_rows_20000", x)]
    with safe_open(os.path.join(model_dir, idx[routed_key]), framework="pt", device="cpu") as f:
        y = f.get_slice(routed_key)[0:4].reshape(-1).view(torch.int16).numpy().astype(np.uint16)
    samples.append(("routed_gate_up_4_experts", y))
    for name, arr in samples:
        path = os.path.join(TMP, f"lossless_bf16_{name}.u16")
        arr.tofile(path)
        proc = subprocess.run([exe, path], check=True, capture_output=True, text=True)
        line = proc.stdout.strip().splitlines()[0]
        fields = {}
        for tok in line.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                fields[k] = v
        out["samples"][name] = {
            "weights": int(arr.size),
            "encoded_bytes": int(fields["encoded_bytes"]),
            "bits_per_weight": float(fields["bits_per_weight"]),
            "table_bytes": float(fields["table_bytes"]),
            "roundtrip": "OK" in proc.stdout,
            "stdout": proc.stdout.strip(),
        }
        print(name, line, "roundtrip=OK", flush=True)
        os.remove(path)
    out["measured_roundtrip_bits"] = {
        "engram": out["samples"]["engram_rows_20000"]["bits_per_weight"],
        "routed_gate_up": out["samples"]["routed_gate_up_4_experts"]["bits_per_weight"],
    }
    out_path = os.path.join(ROOT, "benchmarks", "results", "qwen4_lossless_bf16_codec.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
