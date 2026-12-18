#!/usr/bin/env python3
"""Row-energy statistics of every coded unit of Qwen4-35B-A3B (CPU only).

Per unit: rows, row length K, mean squared weight, and `--quantiles` midpoint
quantiles of normalized row energy v_r = mean_k W_rk^2 / mean W^2. The planner uses
them only to predict rate and distortion at a slope; encoders report measured values.
Unit set matches the wall runner: dense linears (harness rule), embed_tokens,
lm_head, per-expert gate_up and down, and the whole Engram table.
"""
import argparse
import json
import os
import re

import numpy as np
import torch
from safetensors import safe_open


def row_stats(W: torch.Tensor, q: np.ndarray):
    Wf = W.float()
    s2 = Wf.pow(2).mean(dim=-1).double()
    ms = float(s2.mean().item())
    v = (s2 / max(ms, 1e-300)).numpy()
    return ms, np.quantile(v, q).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/models/Qwen4-35B-A3B")
    ap.add_argument("--quantiles", type=int, required=True)
    ap.add_argument("--out", default="artifacts/lagrangian_wall/unit_stats.npz")
    a = ap.parse_args()
    q = (np.arange(a.quantiles) + 0.5) / a.quantiles
    wm = json.load(open(os.path.join(a.model_dir, "model.safetensors.index.json")))["weight_map"]
    handles = {}

    def get(k):
        sh = wm[k]
        if sh not in handles:
            handles[sh] = safe_open(os.path.join(a.model_dir, sh), framework="pt", device="cpu")
        return handles[sh].get_tensor(k)

    names, kinds, rows, cols, msq, quant = [], [], [], [], [], []

    def add(name, kind, W):
        ms, qv = row_stats(W, q)
        names.append(name); kinds.append(kind); rows.append(W.shape[-2]); cols.append(W.shape[-1])
        msq.append(ms); quant.append(qv)

    for k in sorted(wm):
        if not k.startswith("model.language_model.") and k != "lm_head.weight":
            continue
        if ".mlp.experts." in k or "ngram_embedding" in k:
            continue
        mk = "model." + k[len("model.language_model."):] if k.startswith("model.language_model.") else k
        if mk in ("model.embed_tokens.weight", "lm_head.weight"):
            add(mk, "head", get(k)); continue
        if "norm" in mk or mk.endswith("A_log") or mk.endswith("dt_bias") or "mlp.gate.weight" in mk:
            continue
        sl = handles.setdefault(wm[k], safe_open(os.path.join(a.model_dir, wm[k]), framework="pt", device="cpu")).get_slice(k)
        shp = sl.get_shape()
        if len(shp) == 2 and shp[0] >= 128 and shp[1] >= 128:
            m = re.match(r"model\.layers\.(\d+)\.", mk)
            add(mk, f"trunk.{m.group(1)}" if m else "head_dense", get(k))
    L = 0
    while f"model.language_model.layers.{L}.mlp.experts.gate_up_proj" in wm:
        for part in ("gate_up_proj", "down_proj"):
            W = get(f"model.language_model.layers.{L}.mlp.experts.{part}")
            for e in range(W.shape[0]):
                add(f"layers.{L}.experts.{e}.{part}", f"expert.{L}.{e}", W[e])
            del W
        print("experts layer", L, flush=True)
        L += 1
    eng = [k for k in wm if "ngram_embedding.shard_" in k]
    s2_all = []
    for k in sorted(eng, key=lambda s: int(s.rsplit("_", 1)[1].split(".")[0])):
        s2_all.append(get(k).float().pow(2).mean(dim=-1).double())
    s2 = torch.cat(s2_all)
    ms = float(s2.mean().item())
    names.append("engram"); kinds.append("engram"); rows.append(s2.numel()); cols.append(128)
    msq.append(ms); quant.append(np.quantile((s2 / ms).numpy(), q).astype(np.float32))
    np.savez(a.out, names=np.array(names), kinds=np.array(kinds), rows=np.array(rows, dtype=np.int64),
             cols=np.array(cols, dtype=np.int64), mean_sq=np.array(msq), quantiles=np.stack(quant))
    print("wrote", a.out, len(names), "units")


if __name__ == "__main__":
    main()
