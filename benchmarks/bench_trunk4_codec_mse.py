#!/usr/bin/env python3
"""Offline weight-MSE gap to the Gaussian ideal codec for 4-bit Qwen4 trunk codecs.

Trunk = every tensor the matched harness treats as dense or embedding/head (same
selection as benchmarks/bench_f2bp_dynamic_qwen4.py). For each codec and tensor:
relative MSE ||W_hat - W||^2 / ||W||^2, exact stored bytes, effective rate
R = 8 bytes / numel, and the gap 10 log10(relMSE / 4^-R) to the ideal codec at the
same bytes (STCQuant/F2BP/IdealCodecCeiling.lean). Aggregates are energy weighted per
dense class. No forward pass, no data.
Writes benchmarks/results/qwen4_trunk4_codec_mse.json.
"""
import json
import math
import os
import sys
import time
from collections import defaultdict

import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from benchmarks.run_qwen4_frontier_batched import CRITICAL_DENSE, classify_dense  # noqa: E402
from stcquant.f2bp_codec import (  # noqa: E402
    encode_reconstruct_f2bp, f2bp_tensor_bytes, int_rot_tensor_bytes, largest_pow2_divisor, quant_int_rot,
)

MODEL = "/models/Qwen4-35B-A3B"
BLOCK = 16384


def trunk_keys(weight_map):
    out = []
    for ck in weight_map:
        if ck.startswith(("model.visual.", "mtp.")) or "ngram_embedding" in ck:
            continue
        if ".mlp.experts." in ck and "shared_expert" not in ck:
            continue
        mk = "model." + ck[len("model.language_model."):] if ck.startswith("model.language_model.") else ck
        out.append((ck, mk))
    return out


def codecs(K):
    b = largest_pow2_divisor(K)
    return {
        "rtn4_rot_g128": (lambda W: quant_int_rot(W, 4, group_size=128, rotate=True),
                          lambda n, r: int_rot_tensor_bytes(n, r, 4, 128)),
        "f2bp4": (lambda W: encode_reconstruct_f2bp(W, 4, b_rht=b, D_c=min(512, b), rot_mode="fresh",
                                                    joint_ls=True, balanced=True, alt_row_sign=True),
                  lambda n, r: f2bp_tensor_bytes(n, r, 4)),
    }


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
    handles = {}
    agg = defaultdict(lambda: defaultdict(float))
    per_tensor = []
    t0 = time.time()
    for ck, mk in trunk_keys(idx):
        sh = idx[ck]
        if sh not in handles:
            handles[sh] = safe_open(os.path.join(MODEL, sh), framework="pt", device="cpu")
        sl = handles[sh].get_slice(ck)
        shape = sl.get_shape()
        is_eh = mk in ("model.embed_tokens.weight", "lm_head.weight")
        if not is_eh and not (len(shape) == 2 and shape[0] >= 128 and shape[1] >= 128 and "mlp.gate.weight" not in mk):
            continue
        W = handles[sh].get_tensor(ck)
        if W.ndim != 2 or W.dtype not in (torch.bfloat16, torch.float16):
            continue
        cls = "embed" if mk == "model.embed_tokens.weight" else "lm_head" if is_eh else classify_dense(mk)
        if cls != "embed" and cls != "lm_head" and cls in CRITICAL_DENSE:
            cls = "critical:" + cls
        N, K = W.shape
        rec = {"name": mk, "class": cls, "shape": [N, K]}
        energy = 0.0
        err = defaultdict(float)
        for r0 in range(0, N, BLOCK):
            blk = W[r0:r0 + BLOCK].to(dev)
            bf = blk.float()
            energy += float(bf.pow(2).sum())
            for name, (enc, _) in codecs(K).items():
                err[name] += float((enc(blk).float() - bf).pow(2).sum())
            del blk, bf
        for name, (_, nbytes) in codecs(K).items():
            nb = nbytes(N * K, N)
            rel = err[name] / max(energy, 1e-30)
            R = 8.0 * nb / (N * K)
            rec[name] = {"rel_mse": rel, "bytes": nb, "R_eff": R, "gap_db": 10 * math.log10(rel / 4.0 ** (-R))}
            for c in (cls, "ALL"):
                a = agg[c]
                a[f"{name}|err"] += err[name]
                a[f"{name}|ideal_err"] += energy * 4.0 ** (-R)
                a[f"{name}|bytes"] += nb
            # Ideal reference shared per class
        for c in (cls, "ALL"):
            agg[c]["energy"] += energy
            agg[c]["numel"] += N * K
        per_tensor.append(rec)
    summary = {}
    for c, a in sorted(agg.items()):
        s = {"numel": int(a["numel"])}
        for name in ("rtn4_rot_g128", "f2bp4"):
            rel = a[f"{name}|err"] / a["energy"]
            s[name] = {"rel_mse": rel, "GB": a[f"{name}|bytes"] / 1e9, "R_eff": 8 * a[f"{name}|bytes"] / a["numel"],
                       "gap_db": 10 * math.log10(a[f"{name}|err"] / a[f"{name}|ideal_err"])}
        summary[c] = s
        print(f"{c:22s} {s['numel']/1e6:8.1f}M  " + "  ".join(
            f"{n}: R={s[n]['R_eff']:.3f} rel={s[n]['rel_mse']:.3e} gap={s[n]['gap_db']:+.2f}dB {s[n]['GB']:.3f}GB"
            for n in ("rtn4_rot_g128", "f2bp4")), flush=True)
    out = os.path.join(ROOT, "benchmarks", "results", "qwen4_trunk4_codec_mse.json")
    json.dump({"summary": summary, "per_tensor": per_tensor, "seconds": time.time() - t0}, open(out, "w"), indent=1)
    print(f"Wrote {out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
