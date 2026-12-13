#!/usr/bin/env python3
"""
Test separability of token-Haar (token axis) and FWHT-dim + q4_0 patch
quantization (dimension axis), on a stored KV dump. CPU numpy only
(torch is used solely to load .pt dumps; no model, no GPU).

Question: does the token-Haar gain multiply with the dimension-FWHT gain?
Factorial design per (layer, head, token window), K_post and V:

  dim transform in {identity, FWHT-128}  x  token transform in {none, Haar-4, Haar-16}

Direct quantization (real codes, MSE measured on held-out tokens):
  * K, uniform: generalized ggml q4_0 (block 32, fp16 signed-max scale,
    levels -8..7) at 4 bits payload / 4.5 bpe packed, every slot same bits.
  * K, discrete reallocation: same block quantizer generalized to b bits
    (b in 2..8, levels -2^(b-1) .. 2^(b-1)-1, fp16 scale), per-slot-type bits
    chosen by water-filling on *calibration* slot energies, integer-rounded
    with budget fixed exactly at mean payload 4.0 bits (4.5 bpe packed:
    one fp16 scale per 32 elements either way).
  * V, direct: strata V2-Voronoi exactly as in patches/strata_opquant.diff
    (per-vector RMS, tau=0.98159882*rms, codebook {-10,-3,3,10}*d,
    d=0.15104176*rms stored fp16), 2 bits payload, uniform over slots.

Model-based (labelled as such; bit-depth dependence D ~ c_slot * e_slot * 4^-b
is assumed, c_slot and slot energies are measured on calibration tokens):
  * continuous-rate water-filling b_s = bbar + 0.5*log2(e_s/geomean(e))
    (budget-exact clipped version, bounds [0.5, 8]), two calibrations:
      - "1c": single c per dim-condition from the no-Haar direct baseline;
      - "pc": per-slot c_s from the direct uniform Haar run on calibration
        tokens. Single-c *cannot* detect interaction (slot energies are
        exactly invariant under the per-vector FWHT, so its gain is
        K_within in both dim conditions by construction); pc and the direct
        discrete runs are the nontrivial interaction tests.

Calibration/evaluation split (no allocation is fit on evaluated tokens):
tokens inside even 16-blocks are calibration, tokens inside odd 16-blocks
are evaluation. All variants are scored on the identical evaluation tokens.
Quantizer-internal scales (q4_0 block scale, V2 vector RMS) are computed
from the vector/block being quantized, as in the real formats.

Rates (actual packed bits/elem, scales included):
  K q4_0:        4.0 payload + 16/32 scale = 4.500 bpe (all K variants equal)
  K discrete:    mean payload 4.0 + 0.5 scale = 4.500 bpe (header excluded,
                 <0.001 bpe amortized over the window)
  V2 (D=128):    2.0 payload + 16/128 scale + pad = 2.125 bpe

Usage:
  python3 benchmarks/sim_tokenhaar.py --dump /tmp/opencode/kv_dump_qwen3.pt \
      -o benchmarks/results/sim_tokenhaar_qwen3.json
  python3 benchmarks/sim_tokenhaar.py --self-test
Subsets: --layers 0,5,17,35 --heads 0,3,7 --windows 0:2048,4096:6144
"""

import argparse
import json
import math
import sys

import numpy as np

SEED = 20261212


# --------------------------------------------------------------------------
# Orthonormal transforms
# --------------------------------------------------------------------------

def fwht(x):
    """Orthonormal FWHT along the last axis (power-of-two length). Self-inverse."""
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[-1]
    assert n > 0 and (n & (n - 1)) == 0
    y = x.copy()
    h = 1
    while h < n:
        y = y.reshape(*y.shape[:-1], -1, 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :].copy()
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(*x.shape)
        h *= 2
    return y / np.float32(math.sqrt(n))


_HAAR_CACHE = {}


def haar_matrix(k):
    if k not in _HAAR_CACHE:
        if k == 1:
            m = np.ones((1, 1))
        else:
            h = haar_matrix(k // 2)
            top = np.kron(h, np.array([[1.0, 1.0]]) / math.sqrt(2.0))
            bot = np.kron(np.eye(k // 2), np.array([[1.0, -1.0]]) / math.sqrt(2.0))
            m = np.vstack([top, bot])
        _HAAR_CACHE[k] = m
    return _HAAR_CACHE[k]


def token_haar(x, k):
    """x [T,D] -> coeff [nblocks, k, D], blocks contiguous along tokens."""
    t, d = x.shape
    assert t % k == 0
    xb = x.reshape(t // k, k, d).astype(np.float32)
    return np.einsum("st,ntd->nsd", haar_matrix(k), xb).astype(np.float32)


# --------------------------------------------------------------------------
# Direct quantizers
# --------------------------------------------------------------------------

def q_block_general(x, bits, block=32):
    """ggml q4_0 rule generalized to `bits` payload bits (bits>=2; bits=4 is
    exactly strata's q4_group): signed scale = (element of largest |x|)/(-2^(b-1)),
    stored fp16; code = clamp(trunc(x/scale + 2^(b-1) + 0.5), 0, 2^b-1);
    dequant = (code - 2^(b-1)) * scale. x: [..., D], blocks along last axis."""
    if bits == 0:
        return np.zeros_like(x)
    assert bits >= 2
    shape = x.shape
    d = shape[-1]
    assert d % block == 0
    xb = x.reshape(*shape[:-1], d // block, block)
    idx = np.argmax(np.abs(xb), axis=-1, keepdims=True)
    mval = np.take_along_axis(xb, idx, axis=-1)
    half = 2 ** (bits - 1)
    scale = np.where(mval != 0, mval / np.float32(-half), np.float32(0.0))
    scale = scale.astype(np.float16).astype(np.float32)  # stored fp16 scale
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.trunc(np.where(scale != 0, xb / np.where(scale == 0, 1.0, scale), 0.0)
                     + half + 0.5)
    q = np.clip(q, 0, 2 * half - 1)
    deq = (q - half) * scale
    return deq.reshape(shape).astype(np.float32)


def v2_quant(x):
    """Strata V2-Voronoi per vector (last axis): rms over the vector,
    d = 0.15104176*rms (fp16-stored), threshold tau = 0.98159882*rms,
    codebook {-10,-3,+3,+10}*d by Voronoi (midpoint) assignment."""
    xf = x.astype(np.float32)
    rms = np.sqrt(np.mean(xf.astype(np.float64) ** 2, axis=-1, keepdims=True)).astype(np.float32)
    tau = np.float32(0.98159882) * rms
    d = (np.float32(0.15104176) * rms).astype(np.float16).astype(np.float32)
    mag = np.where(np.abs(xf) < tau, np.float32(3.0), np.float32(10.0)) * d
    return np.where(xf < 0, -mag, mag).astype(np.float32)


def sse(a, b):
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sum(diff * diff))


# --------------------------------------------------------------------------
# Slot energies and rate allocations (fit on calibration tokens only)
# --------------------------------------------------------------------------

def slot_energies(coeff):
    """coeff [nblocks, slot, D] -> per-coefficient mean energy per slot."""
    return np.mean(coeff.astype(np.float64) ** 2, axis=(0, 2))


def continuous_bits(e, bbar, lo=0.5, hi=8.0):
    """Budget-exact water-filling: b_s = clip(bbar + 0.5log2(e_s/G) + shift)."""
    e = np.maximum(np.asarray(e, dtype=np.float64), 1e-300)
    g = math.exp(float(np.mean(np.log(e))))
    base = bbar + 0.5 * np.log2(e / g)
    # bisection on shift so mean(b) == bbar under clipping
    lo_s, hi_s = -20.0, 20.0
    for _ in range(100):
        mid = 0.5 * (lo_s + hi_s)
        if np.mean(np.clip(base + mid, lo, hi)) < bbar:
            lo_s = mid
        else:
            hi_s = mid
    return np.clip(base + 0.5 * (lo_s + hi_s), lo, hi)


def discrete_bits(e, bbar=4.0, bmin=2, bmax=8):
    """Integer bits (bmin..bmax, no 1-bit ggml-style format), sum exactly
    bbar*len(e), starting from rounded water-filling and greedily fixing the
    budget by model-distortion delta on calibration energies e."""
    e = np.maximum(np.asarray(e, dtype=np.float64), 1e-300)
    g = math.exp(float(np.mean(np.log(e))))
    cont = bbar + 0.5 * np.log2(e / g)
    b = np.clip(np.round(cont), bmin, bmax).astype(int)
    target = int(round(bbar * len(e)))
    while b.sum() > target:
        cand = [s for s in range(len(e)) if b[s] > bmin]
        if not cand:
            break
        delta = [e[s] * (4.0 ** (-(b[s] - 1)) - 4.0 ** (-b[s])) for s in cand]
        b[cand[int(np.argmin(delta))]] -= 1
    while b.sum() < target:
        cand = [s for s in range(len(e)) if b[s] < bmax]
        if not cand:
            break
        gain = [e[s] * (4.0 ** (-b[s]) - 4.0 ** (-(b[s] + 1))) for s in cand]
        b[cand[int(np.argmax(gain))]] += 1
    return b, cont


# --------------------------------------------------------------------------
# Per-series evaluation
# --------------------------------------------------------------------------

def quantize_slots(coeff, bits_list, quantizer):
    """coeff [nb, slot, D]; bits_list per slot (ignored for v2). Returns dequant."""
    out = np.empty_like(coeff)
    for s, bb in enumerate(bits_list):
        out[:, s, :] = quantizer(coeff[:, s, :], int(bb)) if quantizer is q_block_general \
            else quantizer(coeff[:, s, :])
    return out


def eval_coeff_variant(coeff, eval_mask, bits_list, quantizer):
    """Quantize all blocks; return (eval SSE, per-slot calibration MSE list)."""
    dq = quantize_slots(coeff, bits_list, quantizer)
    resid = coeff.astype(np.float64) - dq.astype(np.float64)
    sq = np.nansum(resid * resid, axis=2)  # [nb, slot]
    ev = float(sq[eval_mask].sum())
    cal_mse = [float(sq[~eval_mask, s].mean() / coeff.shape[2]) if np.any(~eval_mask) else 0.0
               for s in range(coeff.shape[1])]
    return ev, cal_mse, sq


def analyze_series(x, do_k=True, do_v=True):
    """x [T,D] float32, one (layer,head) window. Returns dict of per-variant
    eval SSE / counts plus calibration slot statistics. do_k/do_v select the
    K (q4-family) and V (V2) variant sets so each series is computed once."""
    T, D = x.shape
    # calibration = even 16-blocks, evaluation = odd 16-blocks
    block16 = (np.arange(T) // 16) % 2 == 1  # True = eval, per token
    res = {"sse": {}, "n": {}, "energy_per_coeff": float(np.mean(x.astype(np.float64) ** 2))}

    def add(name, sse_val, n_val):
        res["sse"][name] = res["sse"].get(name, 0.0) + float(sse_val)
        res["n"][name] = res["n"].get(name, 0) + int(n_val)

    xf = fwht(x)
    n_eval_tok = int(block16.sum())

    # ---- no-Haar direct baselines -------------------------------------
    for cond, y in (("id", x), ("fw", xf)):
        if do_k:
            dq = q_block_general(y, 4)
            add(f"k_{cond}_nohaar_u", sse(y[block16], dq[block16]), n_eval_tok * D)
            res[f"k_{cond}_nohaar_cal_mse"] = float(
                np.mean((y[~block16].astype(np.float64) - dq[~block16].astype(np.float64)) ** 2))
        if do_v:
            dv = v2_quant(y)
            add(f"v_{cond}_nohaar_v2", sse(y[block16], dv[block16]), n_eval_tok * D)
            res[f"v_{cond}_nohaar_cal_mse"] = float(
                np.mean((y[~block16].astype(np.float64) - dv[~block16].astype(np.float64)) ** 2))

    # ---- Haar variants -------------------------------------------------
    slot_stats = {}
    for k in (4, 16) if do_k else ():
        coeff_id = token_haar(x, k)                       # [nb, k, D]
        coeff_fw = fwht(coeff_id)                         # FWHT per slot vector
        nb = coeff_id.shape[0]
        eval_mask = (np.arange(nb) * k // 16) % 2 == 1 if k < 16 else \
            (np.arange(nb) % 2 == 1)
        # nested-block check: for k=4, block b lies in 16-block b//4
        e_cal = slot_energies(coeff_id[~eval_mask])
        g = math.exp(float(np.mean(np.log(np.maximum(e_cal, 1e-300)))))
        kw_pooled = float(e_cal.mean() / g)
        bits_disc, bits_cont_raw = discrete_bits(e_cal, bbar=4.0)
        bits_cont = continuous_bits(e_cal, bbar=4.0, lo=0.5, hi=8.0)
        st = {
            "e_cal": [float(v) for v in e_cal],
            "k_within_pooled_cal": kw_pooled,
            "bits_discrete": [int(v) for v in bits_disc],
            "bits_continuous_raw": [float(v) for v in bits_cont_raw],
            "bits_continuous": [float(v) for v in bits_cont],
            "c_slot_cal": {}, "cal_mse_uniform": {},
        }
        for cond, coeff in (("id", coeff_id), ("fw", coeff_fw)):
            # uniform q4 (direct)
            ev_sse, cal_mse, _ = eval_coeff_variant(
                coeff, eval_mask, [4] * k, q_block_general)
            add(f"k_{cond}_haar{k}_u", ev_sse, int(eval_mask.sum()) * k * D)
            st["cal_mse_uniform"][cond] = cal_mse
            # per-slot quantizer constants from calibration uniform run
            bbar = 4.0
            st["c_slot_cal"][cond] = [
                float(cal_mse[s] / (e_cal[s] * 4.0 ** (-bbar))) if e_cal[s] > 0 else 0.0
                for s in range(k)]
            # discrete reallocation (direct)
            ev_sse_d, _, _ = eval_coeff_variant(coeff, eval_mask, bits_disc, q_block_general)
            add(f"k_{cond}_haar{k}_d", ev_sse_d, int(eval_mask.sum()) * k * D)
            # continuous model on evaluation slot energies, calibration c's
            e_ev = slot_energies(coeff[eval_mask])
            n_ev = int(eval_mask.sum()) * k * D
            for tag, cs in (
                ("1c", [res[f"k_{cond}_nohaar_cal_mse"] /
                        (float(np.mean(e_cal)) * 4.0 ** (-4.0))] * k),
                ("pc", st["c_slot_cal"][cond]),
            ):
                d_model = float(np.mean([cs[s] * e_ev[s] * 4.0 ** (-bits_cont[s])
                                         for s in range(k)]))
                add(f"k_{cond}_haar{k}_cont{tag}", d_model * n_ev, n_ev)
        slot_stats[f"haar{k}"] = st

    # ---- V Haar-4 -------------------------------------------------------
    if do_v:
        k = 4
        coeff_id = token_haar(x, k)
        coeff_fw = fwht(coeff_id)
        nb = coeff_id.shape[0]
        eval_mask = (np.arange(nb) * k // 16) % 2 == 1
        e_cal = slot_energies(coeff_id[~eval_mask])
        bits_cont_v = continuous_bits(e_cal, bbar=2.0, lo=0.5, hi=8.0)
        stv = {"e_cal": [float(v) for v in e_cal],
               "k_within_pooled_cal": float(e_cal.mean() /
                                             math.exp(float(np.mean(np.log(np.maximum(e_cal, 1e-300)))))),
               "bits_continuous": [float(v) for v in bits_cont_v],
               "c_slot_cal": {}}
        for cond, coeff in (("id", coeff_id), ("fw", coeff_fw)):
            ev_sse, cal_mse, _ = eval_coeff_variant(coeff, eval_mask, [2] * k, v2_quant)
            add(f"v_{cond}_haar4_v2u", ev_sse, int(eval_mask.sum()) * k * D)
            stv["c_slot_cal"][cond] = [
                float(cal_mse[s] / (e_cal[s] * 4.0 ** (-2.0))) if e_cal[s] > 0 else 0.0
                for s in range(k)]
            e_ev = slot_energies(coeff[eval_mask])
            n_ev = int(eval_mask.sum()) * k * D
            for tag, cs in (
                ("1c", [res[f"v_{cond}_nohaar_cal_mse"] /
                        (float(np.mean(e_cal)) * 4.0 ** (-2.0))] * k),
                ("pc", stv["c_slot_cal"][cond]),
            ):
                d_model = float(np.mean([cs[s] * e_ev[s] * 4.0 ** (-bits_cont_v[s])
                                         for s in range(k)]))
                add(f"v_{cond}_haar4_cont{tag}", d_model * n_ev, n_ev)
        slot_stats["v_haar4"] = stv
    res["slot_stats"] = slot_stats
    # drop calibration scalars used internally (kept out of per-series output)
    for key in list(res):
        if key.endswith("_cal_mse"):
            del res[key]
    return res


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------

def layer_group(layer, n_layers_hint=36):
    return f"G{layer // 6} (L{6 * (layer // 6)}-{6 * (layer // 6) + 5})"


GAIN_DEFS = [
    # (label, numerator variant, denominator variant)
    ("fwht_alone_k", "k_id_nohaar_u", "k_fw_nohaar_u"),
    ("fwht_alone_v_v2", "v_id_nohaar_v2", "v_fw_nohaar_v2"),
    ("haar4u_k_id", "k_id_nohaar_u", "k_id_haar4_u"),
    ("haar4u_k_fw", "k_fw_nohaar_u", "k_fw_haar4_u"),
    ("haar16u_k_id", "k_id_nohaar_u", "k_id_haar16_u"),
    ("haar16u_k_fw", "k_fw_nohaar_u", "k_fw_haar16_u"),
    ("haar4d_k_id", "k_id_nohaar_u", "k_id_haar4_d"),
    ("haar4d_k_fw", "k_fw_nohaar_u", "k_fw_haar4_d"),
    ("haar16d_k_id", "k_id_nohaar_u", "k_id_haar16_d"),
    ("haar16d_k_fw", "k_fw_nohaar_u", "k_fw_haar16_d"),
    ("haar4cont1c_k_id", "k_id_nohaar_u", "k_id_haar4_cont1c"),
    ("haar4cont1c_k_fw", "k_fw_nohaar_u", "k_fw_haar4_cont1c"),
    ("haar4contpc_k_id", "k_id_nohaar_u", "k_id_haar4_contpc"),
    ("haar4contpc_k_fw", "k_fw_nohaar_u", "k_fw_haar4_contpc"),
    ("haar16contpc_k_id", "k_id_nohaar_u", "k_id_haar16_contpc"),
    ("haar16contpc_k_fw", "k_fw_nohaar_u", "k_fw_haar16_contpc"),
    ("haar4_v2u_v_id", "v_id_nohaar_v2", "v_id_haar4_v2u"),
    ("haar4_v2u_v_fw", "v_fw_nohaar_v2", "v_fw_haar4_v2u"),
    ("haar4cont1c_v_id", "v_id_nohaar_v2", "v_id_haar4_cont1c"),
    ("haar4cont1c_v_fw", "v_fw_nohaar_v2", "v_fw_haar4_cont1c"),
    ("haar4contpc_v_id", "v_id_nohaar_v2", "v_id_haar4_contpc"),
    ("haar4contpc_v_fw", "v_fw_nohaar_v2", "v_fw_haar4_contpc"),
    ("combined_fw_haar4d_k_vs_id0", "k_id_nohaar_u", "k_fw_haar4_d"),
    ("combined_fw_haar16d_k_vs_id0", "k_id_nohaar_u", "k_fw_haar16_d"),
]

INTERACTION_DEFS = [
    ("haar4_u_k", "haar4u_k_fw", "haar4u_k_id"),
    ("haar16_u_k", "haar16u_k_fw", "haar16u_k_id"),
    ("haar4_d_k", "haar4d_k_fw", "haar4d_k_id"),
    ("haar16_d_k", "haar16d_k_fw", "haar16d_k_id"),
    ("haar4_contpc_k", "haar4contpc_k_fw", "haar4contpc_k_id"),
    ("haar16_contpc_k", "haar16contpc_k_fw", "haar16contpc_k_id"),
    ("haar4_cont1c_k_must_be_1", "haar4cont1c_k_fw", "haar4cont1c_k_id"),
    ("haar4_v2u_v", "haar4_v2u_v_fw", "haar4_v2u_v_id"),
    ("haar4_contpc_v", "haar4contpc_v_fw", "haar4contpc_v_id"),
]


def aggregate(series_list, bootstrap=2000, seed=SEED):
    """series_list: per-(layer,head) dicts with sse/n sums. Returns summary."""
    variants = sorted({v for s in series_list for v in s["sse"]})
    groups = {}
    for s in series_list:
        groups.setdefault(layer_group(s["layer"]), []).append(s)
    groups["ALL"] = series_list

    rng = np.random.default_rng(seed)
    out = {}
    for gname, members in sorted(groups.items()):
        if not members:
            continue
        pooled_sse = {v: float(sum(m["sse"].get(v, 0.0) for m in members)) for v in variants}
        pooled_n = {v: float(sum(m["n"].get(v, 0) for m in members)) for v in variants}
        pooled_mse = {v: pooled_sse[v] / pooled_n[v] if pooled_n[v] else None for v in variants}
        gains = {}
        for label, num, den in GAIN_DEFS:
            if pooled_mse.get(num) and pooled_mse.get(den):
                gval = pooled_mse[num] / pooled_mse[den]
                gains[label] = {"gain": gval,
                                "rate_saving_bits_per_elem": 0.5 * math.log2(gval) if gval > 0 else None}
        # per-head median gains for key interactions
        def head_ratio(num, den):
            vals = []
            for m in members:
                if m["sse"].get(num) and m["sse"].get(den):
                    vals.append((m["sse"][num] / m["n"][num]) / (m["sse"][den] / m["n"][den]))
            return vals
        # bootstrap over heads (series units) for interaction CIs
        inter = {}
        labels = {lbl: (n_, d_) for lbl, n_, d_ in GAIN_DEFS}
        boot = {}
        if bootstrap and len(members) > 1:
            idx = rng.integers(0, len(members), size=(bootstrap, len(members)))
            # pooled SSE matrix [heads, variants]
            mat = np.array([[m["sse"].get(v, 0.0) for v in variants] for m in members])
            boot_sums = mat[idx].sum(axis=1)  # [B, variants]
            vpos = {v: i for i, v in enumerate(variants)}
            for ilabel, gl_fw, gl_id in INTERACTION_DEFS:
                if gl_fw not in labels or gl_id not in labels:
                    continue
                nf, df = labels[gl_fw]
                ni, di = labels[gl_id]
                with np.errstate(divide="ignore", invalid="ignore"):
                    gain_fw = (boot_sums[:, vpos[nf]] / boot_sums[:, vpos[df]])
                    gain_id = (boot_sums[:, vpos[ni]] / boot_sums[:, vpos[di]])
                    vals = gain_fw / gain_id
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    boot[ilabel] = [float(np.percentile(vals, 2.5)),
                                    float(np.percentile(vals, 97.5))]
        for ilabel, gl_fw, gl_id in INTERACTION_DEFS:
            if gl_fw in gains and gl_id in gains and gains[gl_id]["gain"] > 0:
                per_head_fw = head_ratio(*labels[gl_fw]) if gl_fw in labels else []
                per_head_id = head_ratio(*labels[gl_id]) if gl_id in labels else []
                med = None
                if per_head_fw and per_head_id and len(per_head_fw) == len(per_head_id):
                    med = float(np.median(np.array(per_head_fw) / np.array(per_head_id)))
                inter[ilabel] = {
                    "interaction_pooled": gains[gl_fw]["gain"] / gains[gl_id]["gain"],
                    "interaction_median_per_head": med,
                    "bootstrap95_ci": boot.get(ilabel),
                }
        n_layers = sorted({m["layer"] for m in members})
        out[gname] = {
            "layers": n_layers,
            "n_series_layer_head": len(members),
            "pooled_mse": pooled_mse,
            "gains": gains,
            "interactions": inter,
        }
    return out


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------

def self_test(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(size=(256, 128)).astype(np.float32) * 3
    checks = {}
    y = fwht(x)
    checks["fwht_self_inverse_max_err"] = float(np.max(np.abs(fwht(y) - x)))
    for k in (4, 16):
        c = token_haar(x, k)
        e0 = float(np.sum(x.astype(np.float64) ** 2))
        e1 = float(np.sum(c.astype(np.float64) ** 2))
        checks[f"haar{k}_parseval_rel_err"] = abs(e1 - e0) / e0
        # slot energies invariant under FWHT-dim
        ef = slot_energies(fwht(c))
        ei = slot_energies(c)
        checks[f"haar{k}_slot_energy_fwht_invariance_rel_err"] = float(
            np.max(np.abs(ef - ei) / np.maximum(ei, 1e-300)))
    dq = q_block_general(y, 4)
    checks["q4_mse_lt_energy"] = bool(np.mean((y - dq).astype(np.float64) ** 2)
                                      < np.mean(y.astype(np.float64) ** 2))
    bits, _ = discrete_bits(np.array([10.0, 1.0, 0.5, 0.5]), bbar=4.0)
    checks["discrete_bits_sum"] = int(bits.sum())
    checks["discrete_bits"] = [int(v) for v in bits]
    cb = continuous_bits(np.array([10.0, 1.0, 0.5, 0.5]), bbar=4.0)
    checks["continuous_bits_mean"] = float(np.mean(cb))
    dv = v2_quant(y)
    checks["v2_finite"] = bool(np.all(np.isfinite(dv)))
    res = analyze_series(x[:256])
    checks["analyze_series_variants"] = sorted(res["sse"].keys())
    ok = (checks["fwht_self_inverse_max_err"] < 1e-4
          and checks["haar4_parseval_rel_err"] < 1e-6
          and checks["haar16_parseval_rel_err"] < 1e-6
          and checks["discrete_bits_sum"] == 16
          and abs(checks["continuous_bits_mean"] - 4.0) < 1e-9
          and checks["q4_mse_lt_energy"] and checks["v2_finite"])
    checks["PASS"] = bool(ok)
    return checks


# --------------------------------------------------------------------------
# Loading and main
# --------------------------------------------------------------------------

def load_series(dump_path, key, layer, head, start, stop):
    """Return float32 [T,D] numpy array for one (layer,head,window)."""
    if not hasattr(load_series, "_cache"):
        if dump_path.endswith((".pt", ".pth")):
            import torch
            load_series._cache = torch.load(dump_path, map_location="cpu",
                                            weights_only=True, mmap=True)
        elif dump_path.endswith(".npy"):
            load_series._cache = {"arr": np.load(dump_path, mmap_mode="r")}
        else:
            raise SystemExit(f"unsupported dump extension: {dump_path}")
    obj = load_series._cache
    if isinstance(obj, dict) and key in obj:
        t = obj[key]
    elif isinstance(obj, dict) and "arr" in obj:
        t = obj["arr"]
    else:
        raise SystemExit(f"key {key!r} not in dump; available: {list(obj)[:10]}")
    arr = t[layer, head, start:stop]
    if hasattr(arr, "float"):
        arr = arr.float().numpy()
    return np.asarray(arr, dtype=np.float32)


def parse_int_list(s, default):
    if s is None:
        return default
    return [int(v) for v in s.split(",") if v.strip()]


def parse_windows(s):
    out = []
    for part in s.split(","):
        a, b = part.split(":")
        out.append((int(a), int(b)))
    return out


def detect_shape(dump_path, key):
    if dump_path.endswith((".pt", ".pth")):
        import torch
        obj = torch.load(dump_path, map_location="cpu", weights_only=True, mmap=True)
        t = obj[key] if isinstance(obj, dict) else obj
        return tuple(t.shape)
    arr = np.load(dump_path, mmap_mode="r")
    return tuple(arr.shape)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--dump", default="/tmp/opencode/kv_dump_qwen3.pt")
    ap.add_argument("--key", default="K_post", help="tensor key for Keys; V is read from --value-key")
    ap.add_argument("--value-key", default="V")
    ap.add_argument("--layers", default=None, help="comma list; default all")
    ap.add_argument("--heads", default=None, help="comma list; default all")
    ap.add_argument("--windows", default="0:2048,4096:6144",
                    help="token windows start:stop (multiples of 16, disjoint)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        out = {"self_test": self_test()}
        text = json.dumps(out, indent=2)
        print(text)
        return 0 if out["self_test"]["PASS"] else 1

    shape = detect_shape(args.dump, args.key)
    assert len(shape) == 4, f"expected [L,H,T,D] dump, got {shape}"
    n_layers, n_heads, n_tok, dim = shape
    layers = parse_int_list(args.layers, list(range(n_layers)))
    heads = parse_int_list(args.heads, list(range(n_heads)))
    windows = parse_windows(args.windows)
    for a, b in windows:
        assert a % 16 == 0 and b % 16 == 0 and 0 <= a < b <= n_tok, (a, b)

    per_series = []
    for layer in layers:
        for head in heads:
            agg = None
            for (a, b) in windows:
                xk = load_series(args.dump, args.key, layer, head, a, b)
                rk = analyze_series(xk, do_k=True, do_v=False)
                xv = load_series(args.dump, args.value_key, layer, head, a, b)
                rv = analyze_series(xv, do_k=False, do_v=True)
                # merge: K variants from rk (incl. its Haar slot stats),
                # V variants from rv (only v_*), V slot stats from rv.
                if agg is None:
                    agg = {"layer": int(layer), "head": int(head), "sse": {}, "n": {},
                           "energy_per_coeff_k": rk["energy_per_coeff"],
                           "energy_per_coeff_v": rv["energy_per_coeff"],
                           "slot_stats": rk["slot_stats"]}
                    agg["slot_stats"]["v_haar4"] = rv["slot_stats"]["v_haar4"]
                for src, filt in ((rk, lambda v: v.startswith("k_")),
                                  (rv, lambda v: v.startswith("v_"))):
                    for vname, val in src["sse"].items():
                        if filt(vname):
                            agg["sse"][vname] = agg["sse"].get(vname, 0.0) + val
                            agg["n"][vname] = agg["n"].get(vname, 0) + src["n"][vname]
            per_series.append(agg)
        print(f"layer {layer} done ({len(per_series)} series)", file=sys.stderr)

    summary = aggregate(per_series, bootstrap=args.bootstrap, seed=args.seed)
    out = {
        "meta": {
            "dump": args.dump, "key": args.key, "value_key": args.value_key,
            "shape": list(shape),
            "layers": layers, "heads": heads, "windows": windows,
            "seed": args.seed, "bootstrap": args.bootstrap,
            "calib_eval_split": "even 16-token blocks = calibration (slot energies, c); "
                                "odd 16-token blocks = evaluation; identical eval tokens for all variants",
            "k_packed_bpe": 4.5, "v_packed_bpe": 2.125,
            "notes": [
                "Direct variants are real quantization measured on evaluation tokens.",
                "cont1c/contpc variants are model-based: D=sum c_s e_s 4^-b_s with "
                "water-filling bits, c and e measured on calibration tokens only.",
                "cont1c interaction is 1 by construction (FWHT permutes/rotates within "
                "each slot vector, slot energies invariant); it is a sanity check, not evidence.",
                "Discrete K bits are a generalized ggml-style quantizer (b in 2..8), "
                "not an existing strata format; realizing them needs new packing.",
                "Allocation headers per (layer,head) excluded from bpe (<0.001 bpe).",
            ],
        },
        "summary": summary,
        "per_series": per_series,
    }
    text = json.dumps(out, indent=2)
    if args.output:
        with open(args.output, "w") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
