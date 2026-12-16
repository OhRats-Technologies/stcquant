#!/usr/bin/env python3
"""Measure the per-sequency variance profile of Qwen4 weight rows.

Theory (STCQuant/Sequency.lean):
  * an orthogonal basis change preserves squared error exactly;
  * under Gaussian reverse water-filling the distortion at mean rate R is
    n * GM(w) * 4^(-R), while the white code gives n * AM(w) * 4^(-R);
  * the gain is AM/GM, i.e. 10 log10(AM/GM) dB or 0.5 log2(AM/GM) bits/weight;
  * with one transmitted scale per 128-block, only the RMS-normalized profile
    is available to a per-coefficient allocation, and its AM is exactly one.

This script estimates that profile on real Qwen4 tensors.  Dense matrices are
read as BF16 from the STC2 checkpoint.  Routed experts are stored as STC2 codes;
they are decoded to the rotated domain and inverse-RHT'd to the original channel
basis.  The decoded expert weights are therefore quantized at 2.19 bpw, not
original BF16; dense matrices are exact.

Sequency ordering is a row permutation of the Hadamard matrix.  It permutes the
profile entries but cannot change AM/GM, so gains are computed on the unordered
profile and the stored profile is also shown in sequency order.

Usage:
  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_sequency.py \
      --rht-signs /tmp/opencode/rht_signs_128_seed42_cuda.npy \
      --out benchmarks/results/sequency_qwen4.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
import zlib

import numpy as np
import torch
from safetensors import safe_open

from stcquant.auto_compress import _decode_stc2_block_vectorized
from stcquant.conformal import apply_inverse_transform, apply_transform
from stcquant.fused_attention import STCQuantTurboCodec

D = 128
BASE_RATES = (2.25, 4.0)
# Decode cost table, docs/INFERENCE_HANDOFF.md: 13.92 ms/token, 3.00 GB/token.
DECODE_MS_PER_TOKEN = 13.92
DECODE_GB_PER_TOKEN = 3.00
PACKED_BPW = 2.1875


def hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


H = hadamard(D)
SIGN_CHANGES = np.sum(H[:, :-1] * H[:, 1:] < 0, axis=1)
SEQUENCY_ORDER = np.argsort(SIGN_CHANGES, kind="stable")


def gain_stats(profile: np.ndarray) -> dict:
    p = np.maximum(np.asarray(profile, dtype=np.float64), 1e-300)
    am = float(p.mean())
    gm = float(np.exp(np.log(p).mean()))
    ratio = am / gm
    bits = 0.5 * math.log2(ratio)
    return {
        "am": am,
        "gm": gm,
        "ratio": ratio,
        "db": 10.0 * math.log10(ratio),
        "bits_per_weight": bits,
        "effective_bpw": {f"{r:g}": r + bits for r in BASE_RATES},
    }


def bootstrap_gain(S: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict:
    n = S.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    prof = S[idx].mean(axis=1)
    prof = np.maximum(prof, 1e-300)
    am = prof.mean(axis=1)
    gm = np.exp(np.log(prof).mean(axis=1))
    ratio = am / gm
    bits = 0.5 * np.log2(ratio)
    return {
        "n_boot": int(n_boot),
        "n_rows": int(n),
        "ratio_ci90": [float(np.percentile(ratio, 5)), float(np.percentile(ratio, 95))],
        "bits_ci90": [float(np.percentile(bits, 5)), float(np.percentile(bits, 95))],
        "db_ci90": [
            float(10.0 * math.log10(np.percentile(ratio, 5))),
            float(10.0 * math.log10(np.percentile(ratio, 95))),
        ],
    }


def row_contributions(
    X3: np.ndarray, perms: np.ndarray | None, normalize: bool
) -> np.ndarray:
    """Return (N, 128) row contributions.

    X3: (N, P, 128), perms: (P, 128) old indices in new order, or None.
    Each block is normalized by its own RMS when `normalize`.
    """
    n, p_count, _ = X3.shape
    out = np.zeros((n, D), dtype=np.float64)
    for p in range(p_count):
        z = X3[:, p, :]
        if perms is not None:
            z = z[:, perms[p]]
        y = z @ H.T
        if normalize:
            rms2 = np.einsum("ij,ij->i", y, y, optimize=True) / D
            y = y / np.sqrt(np.maximum(rms2, 1e-30))[:, None]
        out += y * y
    return out


def profile_from_S(S: np.ndarray, normalize: bool, n_blocks: int) -> np.ndarray:
    prof = S.mean(axis=0)
    if normalize:
        return prof / prof.mean()
    return prof / max(n_blocks, 1)


def eval_variant(
    X3: np.ndarray,
    perms: np.ndarray | None,
    normalize: bool,
    n_boot: int,
    rng: np.random.Generator,
    split: str,
) -> tuple[dict, np.ndarray, np.ndarray]:
    S = row_contributions(X3, perms, normalize)
    prof = profile_from_S(S, normalize, X3.shape[1])
    stats = gain_stats(prof)
    stats["bootstrap"] = bootstrap_gain(S, n_boot, rng)
    return stats, S, prof


def choose_better(
    X3_sel: np.ndarray,
    cand_a: np.ndarray,
    cand_b: np.ndarray,
    normalize: bool = True,
) -> tuple[np.ndarray, str]:
    ga = gain_stats(profile_from_S(
        row_contributions(X3_sel, cand_a, normalize), normalize, X3_sel.shape[1]
    ))["bits_per_weight"]
    gb = gain_stats(profile_from_S(
        row_contributions(X3_sel, cand_b, normalize), normalize, X3_sel.shape[1]
    ))["bits_per_weight"]
    if ga >= gb:
        return cand_a, "ascending"
    return cand_b, "descending"


def global_pc_perm(X_sel: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    t = torch.from_numpy(np.ascontiguousarray(X_sel, dtype=np.float32))
    _, _, v = torch.svd_lowrank(t, q=1, niter=4)
    v = v[:, 0].double().numpy()
    a = np.argsort(v, kind="stable")
    return a, a[::-1]


def global_var_perms(X_sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    var = np.mean(X_sel * X_sel, axis=0)
    a = np.argsort(var, kind="stable")
    return a, a[::-1]


def within_block_pc_perms(
    X3_sel: np.ndarray, H_mat: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    p_count = X3_sel.shape[1]
    perms = np.empty((p_count, D), dtype=np.int64)
    sides = []
    for p in range(p_count):
        z = X3_sel[:, p, :].astype(np.float64)
        mom = (z.T @ z) / max(z.shape[0], 1)
        _, vecs = np.linalg.eigh(mom)
        v = vecs[:, -1]
        a = np.argsort(v, kind="stable")
        b = a[::-1]
        ga = gain_stats(_block_profile(z, a, H_mat))["bits_per_weight"]
        gb = gain_stats(_block_profile(z, b, H_mat))["bits_per_weight"]
        if ga >= gb:
            perms[p] = a
            sides.append("ascending")
        else:
            perms[p] = b
            sides.append("descending")
    return perms, sides


def within_block_var_perms(
    X3_sel: np.ndarray, H_mat: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    p_count = X3_sel.shape[1]
    perms = np.empty((p_count, D), dtype=np.int64)
    sides = []
    for p in range(p_count):
        z = X3_sel[:, p, :].astype(np.float64)
        var = np.mean(z * z, axis=0)
        a = np.argsort(var, kind="stable")
        b = a[::-1]
        ga = gain_stats(_block_profile(z, a, H_mat))["bits_per_weight"]
        gb = gain_stats(_block_profile(z, b, H_mat))["bits_per_weight"]
        if ga >= gb:
            perms[p] = a
            sides.append("ascending")
        else:
            perms[p] = b
            sides.append("descending")
    return perms, sides


def _block_profile(z: np.ndarray, perm: np.ndarray, H_mat: np.ndarray) -> np.ndarray:
    y = z[:, perm] @ H_mat.T
    rms2 = np.mean(y * y, axis=1, keepdims=True)
    y = y / np.sqrt(np.maximum(rms2, 1e-30))
    return np.mean(y * y, axis=0)


def identity_perms(p_count: int) -> np.ndarray:
    return np.tile(np.arange(D, dtype=np.int64), (p_count, 1))


def random_global_perms(n_variants: int, c: int, rng: np.random.Generator) -> list[np.ndarray]:
    return [rng.permutation(c) for _ in range(n_variants)]


def random_within_perms(
    n_variants: int, p_count: int, rng: np.random.Generator
) -> list[np.ndarray]:
    return [np.stack([rng.permutation(D) for _ in range(p_count)]) for _ in range(n_variants)]


def rebuild_X3(X: np.ndarray, perm: np.ndarray | None, p_count: int) -> np.ndarray:
    n = X.shape[0]
    if perm is not None:
        X = X[:, perm]
    return np.ascontiguousarray(X.reshape(n, p_count, D))


def process_matrix(
    name: str,
    kind: str,
    X: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    rht_signs: list[torch.Tensor] | None,
    decoded_rotated: np.ndarray | None = None,
) -> dict:
    """X: (N, C) weights in the original channel basis. C % 128 == 0."""
    n, c = X.shape
    p_count = c // D
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    X = X[order]
    X3_base = X.reshape(n, p_count, D)
    sel = X3_base[0::2]
    ev = X3_base[1::2]
    X_sel_flat = sel.reshape(sel.shape[0], c)
    X_ev_flat = ev.reshape(ev.shape[0], c)
    n_sel = X_sel_flat.shape[0]
    n_ev = X_ev_flat.shape[0]

    variants: dict[str, dict] = {}

    def record(
        tag: str,
        X3_s: np.ndarray,
        X3_e: np.ndarray,
        perms_s: np.ndarray | None,
        perms_e: np.ndarray | None,
        meta: dict | None = None,
    ):
        s_stats, _, s_prof = eval_variant(X3_s, perms_s, True, n_boot, rng, "select")
        e_stats, e_S, e_prof = eval_variant(X3_e, perms_e, True, n_boot, rng, "eval")
        item = {
            "select": s_stats,
            "eval": e_stats,
            "select_profile_sequency": s_prof[SEQUENCY_ORDER].tolist(),
            "eval_profile_sequency": e_prof[SEQUENCY_ORDER].tolist(),
            "meta": meta or {},
        }
        variants[tag] = item

    # 1. identity
    record("identity", sel, ev, identity_perms(p_count), identity_perms(p_count))

    # 2. random global channel permutation: best of several on select
    rnd_globals = random_global_perms(16, c, rng)
    best_rg = None
    best_rg_bits = -1.0
    for perm in rnd_globals:
        X3s = rebuild_X3(sel.reshape(n_sel, c), perm, p_count)
        bits = gain_stats(profile_from_S(
            row_contributions(X3s, identity_perms(p_count), True), True, p_count
        ))["bits_per_weight"]
        if bits > best_rg_bits:
            best_rg_bits = bits
            best_rg = perm
    record(
        "random_global_channels",
        rebuild_X3(sel.reshape(n_sel, c), best_rg, p_count),
        rebuild_X3(ev.reshape(n_ev, c), best_rg, p_count),
        identity_perms(p_count),
        identity_perms(p_count),
        {"n_candidates": 16, "select_bits": best_rg_bits},
    )

    # 3. greedy top-PC global channel permutation
    a_pc, b_pc = global_pc_perm(X_sel_flat, seed + 1)
    X3s_a = rebuild_X3(sel.reshape(n_sel, c), a_pc, p_count)
    X3s_b = rebuild_X3(sel.reshape(n_sel, c), b_pc, p_count)
    ga = gain_stats(profile_from_S(
        row_contributions(X3s_a, identity_perms(p_count), True), True, p_count
    ))["bits_per_weight"]
    gb = gain_stats(profile_from_S(
        row_contributions(X3s_b, identity_perms(p_count), True), True, p_count
    ))["bits_per_weight"]
    pc_perm, pc_side = (a_pc, "ascending") if ga >= gb else (b_pc, "descending")
    record(
        "greedy_pc_global_channels",
        rebuild_X3(sel.reshape(n_sel, c), pc_perm, p_count),
        rebuild_X3(ev.reshape(n_ev, c), pc_perm, p_count),
        identity_perms(p_count),
        identity_perms(p_count),
        {"side": pc_side, "select_bits": max(ga, gb)},
    )

    # 4. greedy variance global channel permutation
    a_var, b_var = global_var_perms(X_sel_flat)
    X3s_a = rebuild_X3(sel.reshape(n_sel, c), a_var, p_count)
    X3s_b = rebuild_X3(sel.reshape(n_sel, c), b_var, p_count)
    ga = gain_stats(profile_from_S(
        row_contributions(X3s_a, identity_perms(p_count), True), True, p_count
    ))["bits_per_weight"]
    gb = gain_stats(profile_from_S(
        row_contributions(X3s_b, identity_perms(p_count), True), True, p_count
    ))["bits_per_weight"]
    var_perm, var_side = (a_var, "ascending") if ga >= gb else (b_var, "descending")
    record(
        "greedy_var_global_channels",
        rebuild_X3(sel.reshape(n_sel, c), var_perm, p_count),
        rebuild_X3(ev.reshape(n_ev, c), var_perm, p_count),
        identity_perms(p_count),
        identity_perms(p_count),
        {"side": var_side, "select_bits": max(ga, gb)},
    )

    # 5. random within-block permutations: best of several on select
    rnd_within = random_within_perms(16, p_count, rng)
    best_rw = None
    best_rw_bits = -1.0
    for perms in rnd_within:
        bits = gain_stats(profile_from_S(
            row_contributions(sel, perms, True), True, p_count
        ))["bits_per_weight"]
        if bits > best_rw_bits:
            best_rw_bits = bits
            best_rw = perms
    record(
        "random_within_block",
        sel,
        ev,
        best_rw,
        best_rw,
        {"n_candidates": 16, "select_bits": best_rw_bits},
    )

    # 6. greedy per-block top-PC within-block permutation
    pc_within, pc_sides = within_block_pc_perms(sel, H)
    record(
        "greedy_pc_within_block",
        sel,
        ev,
        pc_within,
        pc_within,
        {"sides": pc_sides},
    )

    # 7. greedy per-block variance within-block permutation
    var_within, var_sides = within_block_var_perms(sel, H)
    record(
        "greedy_var_within_block",
        sel,
        ev,
        var_within,
        var_within,
        {"sides": var_sides},
    )

    # 8. deployed RHT profile, if signs are available
    if rht_signs is not None:
        with torch.no_grad():
            Y_all = apply_transform(
                torch.from_numpy(np.ascontiguousarray(X.reshape(-1, D), dtype=np.float32)),
                rht_signs,
            ).numpy()
        Y3 = Y_all.reshape(n, p_count, D)
        Y3_sel = Y3[0::2]
        Y3_ev = Y3[1::2]
        record("deployed_rht", Y3_sel, Y3_ev, identity_perms(p_count), identity_perms(p_count))
        if decoded_rotated is not None:
            # The decoded rotated values are exactly the deployed RHT output.
            pass

    # Raw (unnormalized) profile for identity and the select-best variant.
    raw_identity_S = row_contributions(sel, identity_perms(p_count), False)
    raw_identity_prof = profile_from_S(raw_identity_S, False, p_count)
    raw_identity = gain_stats(raw_identity_prof)
    raw_identity["bootstrap"] = bootstrap_gain(raw_identity_S, n_boot, rng)

    best_tag = max(
        (t for t in variants if t != "deployed_rht"),
        key=lambda t: variants[t]["select"]["bits_per_weight"],
    )
    best_variant = variants[best_tag]
    # Recompute raw for the best variant on select.
    if best_tag == "identity":
        raw_best = raw_identity
    else:
        # Reconstruct the select X3 for the best variant from stored metadata.
        if best_tag.startswith("greedy_pc_global") or best_tag.startswith("greedy_var_global") \
                or best_tag.startswith("random_global"):
            perm = None
            if best_tag == "greedy_pc_global_channels":
                perm = pc_perm
            elif best_tag == "greedy_var_global_channels":
                perm = var_perm
            elif best_tag == "random_global_channels":
                perm = best_rg
            X3_best_sel = rebuild_X3(sel.reshape(n_sel, c), perm, p_count)
            raw_S = row_contributions(X3_best_sel, identity_perms(p_count), False)
        elif best_tag == "greedy_pc_within_block":
            raw_S = row_contributions(sel, pc_within, False)
        elif best_tag == "greedy_var_within_block":
            raw_S = row_contributions(sel, var_within, False)
        elif best_tag == "random_within_block":
            raw_S = row_contributions(sel, best_rw, False)
        else:
            raw_S = raw_identity_S
        raw_best = gain_stats(profile_from_S(raw_S, False, p_count))
        raw_best["bootstrap"] = bootstrap_gain(raw_S, n_boot, rng)

    # Oracle upper bound: best eval gain among all variants.
    oracle_tag = max(variants, key=lambda t: variants[t]["eval"]["bits_per_weight"])

    return {
        "name": name,
        "kind": kind,
        "shape": [int(n), int(c)],
        "blocks_per_row": int(p_count),
        "rows_select": int(n_sel),
        "rows_eval": int(n_ev),
        "variants": variants,
        "best_select": best_tag,
        "best_select_eval_gain": best_variant["eval"],
        "oracle_best_eval": {
            "variant": oracle_tag,
            "stats": variants[oracle_tag]["eval"],
        },
        "raw_identity": raw_identity,
        "raw_best_select": raw_best,
        "sequency_sign_changes": SIGN_CHANGES.tolist(),
    }


def build_index(model_dir: str) -> dict[str, str]:
    idx: dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                idx[k] = path
    return idx


def load_dense_rows(
    index: dict[str, str], key: str, n_rows: int, n_chunks: int
) -> tuple[np.ndarray, list[int], list[int]]:
    with safe_open(index[key], framework="pt", device="cpu") as f:
        full_shape = [int(v) for v in f.get_slice(key).get_shape()]
        total = full_shape[0]
        if total <= n_rows:
            t = f.get_tensor(key)
            rows = list(range(total))
        else:
            chunk = max(1, n_rows // n_chunks)
            starts = np.linspace(0, total - chunk, n_chunks).astype(int)
            parts = []
            rows = []
            for s in starts:
                parts.append(f.get_slice(key)[int(s):int(s) + chunk])
                rows.extend(range(int(s), int(s) + chunk))
            t = torch.cat(parts, dim=0)
        return t.float().numpy(), rows, full_shape


def decode_experts(
    index: dict[str, str],
    base: str,
    *,
    n_experts: int,
    rows_per_expert: int,
    codec: STCQuantTurboCodec,
    signs: list[torch.Tensor],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (X_hat original basis, Y decoded rotated, meta)."""
    with safe_open(index[base + ".shape"], framework="pt", device="cpu") as f:
        e_count, r_count, c = [int(v) for v in f.get_tensor(base + ".shape").tolist()]
    kb = c // D
    experts = np.linspace(0, e_count - 1, n_experts).astype(int)
    y_parts = []
    scales = []
    for e in experts:
        e = int(e)
        r0 = (e * 131) % max(1, r_count - rows_per_expert)
        start = (e * r_count + r0) * kb
        end = start + rows_per_expert * kb
        with safe_open(index[base + ".stc2_m"], framework="pt", device="cpu") as f:
            m = f.get_slice(base + ".stc2_m")[:, start:end]
        with safe_open(index[base + ".stc2_scale"], framework="pt", device="cpu") as f:
            sc = f.get_slice(base + ".stc2_scale")[start:end]
        with safe_open(index[base + ".stc2_s0"], framework="pt", device="cpu") as f:
            s0 = f.get_slice(base + ".stc2_s0")[start:end]
        with torch.no_grad():
            y = _decode_stc2_block_vectorized(
                codec, m, sc.float(), s0.to(torch.int64)
            )
        y_parts.append(y.numpy().reshape(rows_per_expert, kb, D))
        scales.append(np.abs(sc.float().numpy()))
    y3 = np.concatenate(y_parts, axis=0)
    sc_all = np.concatenate(scales, axis=0)
    with torch.no_grad():
        x = apply_inverse_transform(
            torch.from_numpy(np.ascontiguousarray(y3.reshape(-1, D), dtype=np.float32)),
            signs,
        ).numpy()
    x3 = x.reshape(y3.shape)
    meta = {
        "full_shape": [int(e_count), int(r_count), int(c)],
        "experts": experts.tolist(),
        "rows_per_expert": int(rows_per_expert),
        "blocks_per_row": int(kb),
        "decoded_rms": float(np.sqrt(np.mean(y3 * y3))),
        "scale_abs_mean": float(sc_all.mean()),
        "scale_abs_min": float(sc_all.min()),
        "scale_abs_max": float(sc_all.max()),
    }
    return x3.reshape(x3.shape[0], c), y3, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/fer/models/Qwen4-35B-A3B-STCQuant/stc2-2.19")
    ap.add_argument("--out", default="benchmarks/results/sequency_qwen4.json")
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--expert-rows", type=int, default=64)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--rht-signs", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-experts", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.rows = 128
        args.experts = 2
        args.expert_rows = 8
        args.bootstrap = 20

    t0 = time.time()
    index = build_index(args.model)
    manifest = {}
    man_path = os.path.join(args.model, "manifest.json")
    if os.path.exists(man_path):
        with open(man_path) as f:
            manifest = json.load(f)

    signs = None
    signs_source = "none"
    if args.rht_signs:
        arr = np.load(args.rht_signs)
        signs = [torch.from_numpy(arr[0]).float(), torch.from_numpy(arr[1]).float()]
        signs_source = args.rht_signs
    elif torch.cuda.is_available():
        from stcquant.conformal import make_rht_signs
        with torch.no_grad():
            sg = make_rht_signs(D, seed=42, device="cuda")
        signs = [s.cpu() for s in sg]
        signs_source = "cuda seed 42 generated in-process"
    else:
        from stcquant.conformal import make_rht_signs
        signs = make_rht_signs(D, seed=42, device="cpu")
        signs_source = "cpu seed 42 (not the deployed CUDA signs)"

    codec = None
    if not args.skip_experts:
        codec = STCQuantTurboCodec(D=D, nu=4, device="cpu")

    dense_keys = [
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.language_model.layers.11.self_attn.q_proj.weight",
        "model.language_model.layers.11.self_attn.k_proj.weight",
        "model.language_model.layers.11.self_attn.v_proj.weight",
        "model.language_model.layers.11.self_attn.o_proj.weight",
        "model.language_model.layers.11.self_attn.indexer.index_qk_proj.weight",
        "model.language_model.layers.11.attn_hyper_connection.input_mix_weight_down.weight",
        "model.language_model.layers.11.attn_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.layers.30.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.30.linear_attn.in_proj_z.weight",
        "model.language_model.layers.30.linear_attn.out_proj.weight",
        "model.language_model.layers.30.mlp.gate.weight",
        "model.language_model.layers.30.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.30.mlp.shared_expert.down_proj.weight",
        "model.language_model.layers.39.self_attn.q_proj.weight",
        "model.language_model.layers.1.ple.key_proj.weight",
        "model.language_model.layers.1.ple.value_proj.weight",
    ]
    if args.quick:
        dense_keys = dense_keys[:6]

    results: list[dict] = []
    for i, key in enumerate(dense_keys):
        if key not in index:
            print(f"[skip] {key} not in checkpoint", flush=True)
            continue
        X, rows, full_shape = load_dense_rows(index, key, args.rows, args.chunks)
        if X.shape[1] % D != 0:
            print(f"[skip] {key} last dim {X.shape[1]} not divisible by {D}", flush=True)
            continue
        print(f"[dense {i+1}/{len(dense_keys)}] {key} {X.shape}", flush=True)
        r = process_matrix(
            key,
            "dense_bf16",
            X,
            n_boot=args.bootstrap,
            seed=args.seed + zlib.crc32(key.encode()) % 100000,
            rht_signs=signs,
        )
        r["full_shape"] = full_shape
        r["row_indices"] = rows[:8] + (["..."] if len(rows) > 8 else [])
        results.append(r)
        _print_row(r)

    expert_layers = [0, 19, 39]
    if args.quick:
        expert_layers = [0]
    if not args.skip_experts:
        for layer in expert_layers:
            for proj in ("gate_up_proj", "down_proj"):
                base = f"model.language_model.layers.{layer}.mlp.experts.{proj}"
                if base + ".shape" not in index:
                    print(f"[skip] {base} not in checkpoint", flush=True)
                    continue
                print(f"[expert] {base}", flush=True)
                X, Y, meta = decode_experts(
                    index, base,
                    n_experts=args.experts,
                    rows_per_expert=args.expert_rows,
                    codec=codec,
                    signs=signs,
                )
                r = process_matrix(
                    base,
                    "expert_stc2_decoded",
                    X,
                    n_boot=args.bootstrap,
                    seed=args.seed + zlib.crc32(base.encode()) % 100000,
                    rht_signs=signs,
                    decoded_rotated=Y,
                )
                r["decode"] = meta
                r["full_shape"] = meta["full_shape"]
                results.append(r)
                _print_row(r)

    # Synthetic controls validate that the estimator detects concentration.
    controls = {}
    rng = np.random.default_rng(args.seed)
    ctrl_defs = {
        "iid_gaussian": rng.standard_normal((256, 2048)),
        "diag_unequal": rng.standard_normal((256, D)) * np.logspace(0, 1, D)[None, :],
        "rank_one_ramp": np.outer(rng.standard_normal(256), np.linspace(-1, 1, 2048))
        + 0.05 * rng.standard_normal((256, 2048)),
    }
    for name, X in ctrl_defs.items():
        print(f"[control] {name} {X.shape}", flush=True)
        r = process_matrix(
            f"control:{name}",
            "synthetic_control",
            X,
            n_boot=args.bootstrap,
            seed=args.seed + zlib.crc32(name.encode()) % 100000,
            rht_signs=signs,
        )
        controls[name] = r
        _print_row(r)

    all_gains = []
    for r in results:
        for tag, v in r["variants"].items():
            if tag == "deployed_rht":
                continue
            all_gains.append((v["eval"]["bits_per_weight"], v["eval"]["db"], r["name"], tag))
    all_gains.sort(reverse=True)
    best_bits, best_db, best_name, best_tag = all_gains[0]
    best_select_eval_bits = max(
        r["best_select_eval_gain"]["bits_per_weight"] for r in results
    )
    best_select_eval_db = max(r["best_select_eval_gain"]["db"] for r in results)
    best_ci_high = max(
        r["variants"][tag]["eval"]["bootstrap"]["bits_ci90"][1]
        for r in results for tag in r["variants"]
    )

    FREE_GLOBAL = (
        "identity",
        "random_global_channels",
        "greedy_pc_global_channels",
        "greedy_var_global_channels",
    )

    def _weight(r: dict) -> int:
        shape = r.get("full_shape") or r["shape"]
        n = 1
        for v in shape:
            n *= int(v)
        return n

    def _free_global_stat(r: dict) -> dict:
        tag = max(FREE_GLOBAL, key=lambda t: r["variants"][t]["select"]["bits_per_weight"])
        return r["variants"][tag]["eval"]

    def _weighted(rows: list[dict], pick) -> tuple[float, float, int]:
        total = 0.0
        bits = 0.0
        db = 0.0
        for r in rows:
            w = _weight(r)
            stat = pick(r)
            total += w
            bits += w * stat["bits_per_weight"]
            db += w * stat["db"]
        return bits / total, db / total, int(total)

    expert_rows = [r for r in results if "experts" in r["name"]]
    all_free_bits, all_free_db, all_weight = _weighted(results, _free_global_stat)
    all_best_bits, all_best_db, _ = _weighted(results, lambda r: r["best_select_eval_gain"])
    exp_free_bits, exp_free_db, exp_weight = _weighted(expert_rows, _free_global_stat)
    exp_best_bits, exp_best_db, _ = _weighted(expert_rows, lambda r: r["best_select_eval_gain"])
    exp_id_bits, exp_id_db, _ = _weighted(
        expert_rows, lambda r: r["variants"]["identity"]["eval"]
    )

    stop_model_level = bool(all_free_bits < 0.1 or all_free_db < 0.3)
    stop_best_per_tensor = bool(best_bits < 0.1 or best_db < 0.3)
    est_ms_model = DECODE_MS_PER_TOKEN * all_free_bits / PACKED_BPW
    est_ms_best = DECODE_MS_PER_TOKEN * best_bits / PACKED_BPW
    gain_class_model = (
        "large" if est_ms_model >= 0.5 else ("medium" if est_ms_model >= 0.2 else "small")
    )
    gain_class_best = (
        "large" if est_ms_best >= 0.5 else ("medium" if est_ms_best >= 0.2 else "small")
    )

    summary = {
        "best_per_tensor_eval_gain_bits_per_weight": best_bits,
        "best_per_tensor_eval_gain_db": best_db,
        "best_per_tensor_eval_tensor": best_name,
        "best_per_tensor_eval_variant": best_tag,
        "best_per_tensor_gain_class": gain_class_best,
        "best_per_tensor_ms_per_token_saved": est_ms_best,
        "best_select_eval_gain_bits_per_weight": best_select_eval_bits,
        "best_select_eval_gain_db": best_select_eval_db,
        "best_eval_bootstrap_bits_ci90_high": best_ci_high,
        "expert_weighted_identity_bits_per_weight": exp_id_bits,
        "expert_weighted_identity_db": exp_id_db,
        "expert_weighted_free_global_bits_per_weight": exp_free_bits,
        "expert_weighted_free_global_db": exp_free_db,
        "expert_weighted_best_select_bits_per_weight": exp_best_bits,
        "expert_weighted_best_select_db": exp_best_db,
        "expert_weights_sampled": exp_weight,
        "all_tensor_weighted_free_global_bits_per_weight": all_free_bits,
        "all_tensor_weighted_free_global_db": all_free_db,
        "all_tensor_weighted_best_select_bits_per_weight": all_best_bits,
        "all_tensor_weighted_best_select_db": all_best_db,
        "all_tensor_weighted_gain_class": gain_class_model,
        "all_tensor_weighted_ms_per_token_saved": est_ms_model,
        "weights_sampled": all_weight,
        "thresholds": {"bits_per_weight": 0.1, "db": 0.3},
        "stop": stop_model_level,
        "stop_model_level": stop_model_level,
        "stop_best_per_tensor": stop_best_per_tensor,
        "estimate_basis": (
            f"{DECODE_MS_PER_TOKEN} ms/token and {DECODE_GB_PER_TOKEN} GB/token "
            f"weight traffic at {PACKED_BPW} bpw; order-of-magnitude only, no kernel measured"
        ),
    }

    out = {
        "task": "sequency_qwen4",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": time.time() - t0,
        "model": {
            "path": args.model,
            "manifest": manifest,
        },
        "method": {
            "transform": "128-point normalized Hadamard, sequency-ordered rows",
            "sequency": "sign changes of the natural-order Hadamard rows",
            "profile": (
                "per-coefficient E[y_k^2 / block RMS^2], averaged over sampled rows "
                "and 128-blocks; each block normalized by its own RMS"
            ),
            "raw_profile": (
                "same but unnormalized; includes block-energy variation, which a "
                "single transmitted scale per block cannot exploit"
            ),
            "variants": [
                "identity",
                "random_global_channels (best of 16 on select)",
                "greedy_pc_global_channels (top singular vector sort)",
                "greedy_var_global_channels (channel variance sort)",
                "random_within_block (best of 16 on select)",
                "greedy_pc_within_block (per-block top PC sort)",
                "greedy_var_within_block (per-block variance sort)",
                "deployed_rht (seed 42 signs)",
            ],
            "select_eval": "rows interleaved 0::2 / 1::2; permutations fitted on select only",
            "bootstrap": "row resampling, 90% interval",
            "rht_signs_source": signs_source,
            "cpu_vs_cuda_signs": (
                "CPU and CUDA torch.rand generators differ for seed 42 (67/128 signs "
                "mismatch); the deployed checkpoint was packed on CUDA"
            ),
            "scope": (
                "global-channel permutations are a per-tensor oracle and also change the "
                "block grouping; a deployed permutation must be shared across the model. "
                "Within-block permutations preserve the original 128-block partition."
            ),
        },
        "theory": {
            "lean_module": "STCQuant/Sequency.lean",
            "theorems": {
                "orthogonal_sq_error_invariant": (
                    "G^T G = 1 -> ||Gx - Gy||^2 = ||x - y||^2"
                ),
                "orthogonal_am_diag_invariant": (
                    "G^T G = 1 -> sum_i (G S G^T)_ii = sum_i S_ii"
                ),
                "whiteDistortion_eq_card_mul_AM_mul_rpow": (
                    "white distortion = n * AM(w) * 4^(-R)"
                ),
                "waterfill_le_white": (
                    "n * GM(w) * 4^(-R) <= white distortion"
                ),
                "white_over_waterfill_eq_AM_div_GM": (
                    "white / waterfill distortion = AM(w) / GM(w)"
                ),
                "rpow_gain_bits_eq_GM_div_AM": (
                    "4^(-log_4(AM/GM)) = GM/AM"
                ),
                "gain_bits_eq_half_log2": (
                    "log_4(AM/GM) = (1/2) log_2(AM/GM)"
                ),
                "rms_normalized_mean_one": (
                    "RMS-normalized 128-profile has arithmetic mean exactly 1"
                ),
            },
            "gain": "AM/GM; 10 log10(AM/GM) dB; 0.5 log2(AM/GM) bits/weight",
        },
        "controls": controls,
        "tensors": results,
        "summary": summary,
        "limitations": [
            "Dense matrices are exact BF16. Routed experts are decoded 2.19 bpw codes, "
            "not original BF16; white trellis noise flattens the measured profile slightly.",
            "The Gaussian reverse water-filling model is a first-order rate model for the "
            "spherical trellis code; it does not model the code's exact distortion.",
            "Global-channel permutations are per-tensor oracle upper bounds; a real "
            "deployment must share the permutation across layers and compensate norms.",
            "No kernel or token latency was measured; the ms/token class is an "
            "order-of-magnitude estimate from the existing decode table.",
        ],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[write] {args.out}")
    print(json.dumps(summary, indent=1))
    return 0


def _print_row(r: dict) -> None:
    ident = r["variants"]["identity"]["eval"]
    best = r["best_select_eval_gain"]
    dep = r["variants"].get("deployed_rht", {}).get("eval")
    dep_s = f"{dep['bits_per_weight']:+.5f}" if dep else "n/a"
    print(
        f"    identity eval {ident['bits_per_weight']:+.5f} b/w "
        f"({ident['db']:+.4f} dB); best {r['best_select']} eval "
        f"{best['bits_per_weight']:+.5f} b/w ({best['db']:+.4f} dB); "
        f"deployed {dep_s} b/w",
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
