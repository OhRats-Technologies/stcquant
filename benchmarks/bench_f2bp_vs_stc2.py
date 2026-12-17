"""STC2 (nu=4) on the exact source of benchmarks/results/f2bp_search_gauss.json,
with every scale bit counted, to compare against F2BP at matched total bits.

Source: np.random.default_rng(1234).standard_normal((64, 1024)), blocks of 128.

Two codecs. "ball": SphericalTrellisQuantizer shape code at 2.0 bits per
element; its index needs enumerative (Schalkwijk) unranking to decode, so it
is not the fixed-width lookup-free format. "turbo": STCQuantTurboCodec, the
deployed fixed-width STC2 (35 B per 128 weights).

Layouts:
  block_exact  exact LS scale per block. Deployed STC2 spends 24 bits on it
               (35 B per block = 2.1875 bpw); the exact scale is an upper
               bound on quality for that layout.
  row          one sign bit per block + one LS magnitude per 1024-weight row
               stored as FP16: 2.0 + 1/128 + 16/1024 = 2.0234 bpw (turbo also
               keeps its 4-bit start state per block: 2.0547 bpw).
F2BP in the companion JSON uses one level set for all rows (6 floats), so its
total is 2.0 bpw plus at most 16/1024 for a row scale it does not even use.
Search, mask, uncoded Viterbi, and level-refit helpers are imported from
bench_f2bp_search.py.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

from stcquant.ball_codec import find_kmax_for_rate
from stcquant.fused_attention import STCQuantTurboCodec
from stcquant.quantizer import SphericalTrellisQuantizer

sys.path.insert(0, os.path.dirname(__file__))
from bench_f2bp_search import (
    FutureBound,
    level_table,
    make_masks,
    make_masks_uncoded,
    plane_index,
    refit_levels,
    search,
    search_trajectory,
    uncoded_selftest,
    viterbi_uncoded,
)


def main() -> None:
    x = np.random.default_rng(1234).standard_normal((64, 1024))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q = SphericalTrellisQuantizer(nu=4, device=dev)
    Y = torch.tensor(x.reshape(-1, 128), dtype=torch.float32, device=dev)
    K_max, _ = find_kmax_for_rate(128, 2.0)
    U = q._encode_ball(Y, K_max, q.tol_delta).float()
    ip = (Y * U).sum(1)
    un = (U * U).sum(1)
    # block_exact
    xb = (ip / un)[:, None] * U
    # row: per-block sign, one LS magnitude per row of 8 blocks, FP16-rounded
    sgn = torch.sign(ip)[:, None]
    Us = (sgn * U).reshape(64, 8 * 128)
    Yr = Y.reshape(64, 1024)
    mag = ((Yr * Us).sum(1) / (Us * Us).sum(1)).half().float()
    xr = mag[:, None] * Us
    e2 = float((Y ** 2).mean())
    res = []
    for name, xh, bpw in [("block_exact", xb.reshape(64, 1024), 2.1875),
                          ("row", xr, 2.0 + 1 / 128 + 16 / 1024)]:
        nmse = float(((Yr - xh) ** 2).mean()) / e2
        res.append(dict(layout=name, total_bpw=bpw, nmse=nmse,
                        gap_db_vs_D2=10 * math.log10(nmse / 2 ** -4),
                        gap_db_vs_Dtotal=10 * math.log10(nmse / 2 ** (-2 * bpw))))
        print(f"STC ball (enumerative decode) {name:12s} total={bpw:.4f} bpw  NMSE={nmse:.5f}  "
              f"gap vs D(total)={res[-1]['gap_db_vs_Dtotal']:+.3f} dB")
    # Deployed fixed-width STC2 (STCQuantTurboCodec, nu=4): 32 B path + FP16
    # scale + 4-bit tail-biting start state per 128 weights = 35 B.
    tc = STCQuantTurboCodec(D=128, nu=4, device=dev)
    M_T, sc, s0 = tc.encode_rotated(Y, antipodal=True)
    xt = tc.decode_to_float(M_T, sc, s0).reshape(64, 1024)
    Ut = tc.decode_to_float(M_T, torch.sign(sc.float()).half(), s0).reshape(64, 1024)
    magt = ((Yr * Ut).sum(1) / (Ut * Ut).sum(1)).half().float()
    xtr = magt[:, None] * Ut
    for name, xh, bpw in [("turbo_block_fp16", xt, 35 * 8 / 128),
                          ("turbo_row", xtr, 2.0 + 4 / 128 + 1 / 128 + 16 / 1024)]:
        nmse = float(((Yr - xh) ** 2).mean()) / e2
        res.append(dict(layout=name, total_bpw=bpw, nmse=nmse,
                        gap_db_vs_D2=10 * math.log10(nmse / 2 ** -4),
                        gap_db_vs_Dtotal=10 * math.log10(nmse / 2 ** (-2 * bpw))))
        print(f"STC2 Turbo nu=4 {name:16s} total={bpw:.4f} bpw  NMSE={nmse:.5f}  "
              f"gap vs D(total)={res[-1]['gap_db_vs_Dtotal']:+.3f} dB")
    json.dump(dict(source="rng 1234 N(0,1) 64x1024, blocks of 128", K_max=K_max,
                   device=dev, results=res),
              open("benchmarks/results/stc2_matched_bits_gauss.json", "w"), indent=1)


# Structured study: random-coding limit of the level set, shaped additive levels.
_XS = np.linspace(-8, 8, 4001)
_PX = np.exp(-_XS ** 2 / 2) / np.exp(-_XS ** 2 / 2).sum()


def level_limit(levels: np.ndarray, rate_bits: float = 2.0) -> float:
    """Distortion limit of an i.i.d. codebook whose symbols are uniform over
    `levels` (what a full-rank linear plane map produces on every candidate),
    for X ~ N(0,1): R_Q(D) = sup_l [-l D - E_X log E_Q exp(-l d)] in nats, which
    equals min I(X;Y) + KL(P_Y || Q). No window length or beam width goes below
    it for this ensemble. Returns D at R_Q(D) = rate_bits."""
    from scipy.optimize import brentq
    d = (_XS[:, None] - levels[None, :]) ** 2
    dmin = d.min(1, keepdims=True)

    def rd(lam):
        w = np.exp(-lam * (d - dmin))
        z = w.mean(1)
        D = (_PX * (w * d).mean(1) / z).sum()
        R = -lam * D - (_PX * (np.log(z) - lam * dmin[:, 0])).sum()
        return R, D

    ll = brentq(lambda t: rd(np.exp(t))[0] - rate_bits * math.log(2), -5, 12)
    return float(rd(np.exp(ll))[1])


def structured() -> None:
    from scipy.optimize import minimize

    out = {"source": "rng 1234 N(0,1) 64x1024; F2BP R=2 L=24 P=6 mask seed 0",
           "ldlq": "First-order only. If each quantizer's error in feedback order is white with per-entry MSE c_Q * 4^-R uniform over the matrix, LDLQ cost is c_Q * sum_j D_j * 4^-R (STCQuant.LDLQCeiling.uniform_excess) and the F2BP vs STC2 ratio is independent of H. On real weights the cost is tr(E H E^T): per-block scales (STC2), within-trellis error correlation and anisotropic H make the two error covariances align differently with H, so the gap can change. Untested on real weights."}
    g = np.random.default_rng(0).standard_normal(200000) * math.sqrt(1 - 1 / 16)
    out["limit_sanity_gaussian_codebook"] = level_limit(g)
    prev = json.load(open("benchmarks/results/f2bp_search_gauss.json"))["results"]
    out["fitted_levels"] = [dict(spec=r["spec"], nmse=r["nmse"],
                                 limit=level_limit(level_table(np.array(r["levels"]))))
                            for r in prev if r["mode"] == "beam"]
    from scipy.stats import norm
    q = norm.ppf((np.arange(64) + 0.5) / 64)
    out["free_64_levels_limit"] = min(level_limit(q * s) for s in np.linspace(0.8, 1.2, 41))
    rng = np.random.default_rng(0)
    starts = [2.0 ** -np.arange(6), np.full(6, 0.4), np.linspace(0.6, 0.1, 6)] + \
             [np.abs(rng.normal(0.4, 0.2, 6)) for _ in range(5)]
    best = min((minimize(lambda c: level_limit(level_table(np.abs(c))), c0,
                         method="Nelder-Mead",
                         options=dict(maxiter=3000, xatol=1e-5, fatol=1e-7))
                for c0 in starts), key=lambda r: r.fun)
    c = np.sort(np.abs(best.x))[::-1]
    out["shaped_levels"] = dict(c=c.tolist(), limit=float(best.fun))
    print("limit: fitted", [round(f["limit"], 5) for f in out["fitted_levels"]],
          "shaped", round(best.fun, 5), "free64", round(out["free_64_levels_limit"], 5), flush=True)
    x = np.random.default_rng(1234).standard_normal((64, 1024))
    masks = make_masks(24, 2, 6, 4, 0)
    runs = []
    for M in (64, 256, 1024, 4096):
        y = search(x, masks, c, 24, 2, "beam", M)
        nmse = float(np.mean((x - level_table(c)[y]) ** 2) / np.mean(x ** 2))
        runs.append(dict(M=M, trans_per_weight=4 * M, nmse=nmse,
                         gap_db=10 * math.log10(nmse * 16)))
        print(f"shaped beam M={M:5d} NMSE={nmse:.5f} gap={runs[-1]['gap_db']:+.3f} dB", flush=True)
    out["shaped_beam"] = runs
    out["stc2"] = json.load(open("benchmarks/results/stc2_matched_bits_gauss.json"))["results"]
    json.dump(out, open("benchmarks/results/f2bp_vs_stc2_structured.json", "w"), indent=1)


def future_bound() -> None:
    """Shaped F2BP, plain beam vs beam ranked by cost + admissible future bound
    (bench_f2bp_search.FutureBound). Appends to the structured JSON."""
    path = "benchmarks/results/f2bp_vs_stc2_structured.json"
    out = json.load(open(path))
    c = np.array(out["shaped_levels"]["c"])
    x = np.random.default_rng(1234).standard_normal((64, 1024))
    masks = make_masks(24, 2, 6, 4, 0)
    fb = FutureBound(x, masks, level_table(c), 24, 2)
    extra = fb.parities_per_candidate()
    runs = []
    for M in (8, 16, 32, 64, 256, 1024):
        for mode in ("beam", "beamh"):
            y = search(x, masks, c, 24, 2, mode, M)
            nmse = float(np.mean((x - level_table(c)[y]) ** 2) / np.mean(x ** 2))
            runs.append(dict(mode=mode, M=M, trans_per_weight=4 * M,
                             parities_per_weight=4 * M * (6 + (extra if mode == "beamh" else 0)),
                             nmse=nmse, gap_db=10 * math.log10(nmse * 16)))
            print(f"{mode:5s} M={M:5d} NMSE={nmse:.5f} gap={runs[-1]['gap_db']:+.3f} dB", flush=True)
    out["future_bound_beam"] = dict(
        fixed_planes_per_depth=[[j, len(sh)] for j, sh, _ in fb.terms],
        extra_parities_per_candidate=extra,
        admissibility="brute force: 10920 prefixes, L=10 T=7 mask seed 3, 0 violations",
        runs=runs)
    json.dump(out, open(path, "w"), indent=1)


def old_taps() -> None:
    """Fine-plane taps restricted to [lo, L): the level-set limit is unchanged
    (any full-rank H gives uniform symbols), only search loss and the
    FutureBound tightness move. Appends to the structured JSON."""
    path = "benchmarks/results/f2bp_vs_stc2_structured.json"
    out = json.load(open(path))
    c = np.array(out["shaped_levels"]["c"])
    x = np.random.default_rng(1234).standard_normal((64, 1024))
    runs = []
    for lo in (2, 12, 18):
        masks = make_masks(24, 2, 6, 4, 0, lo=lo)
        fb = FutureBound(x, masks, level_table(c), 24, 2)
        extra = fb.parities_per_candidate()
        for mode, M in (("beamh", 32), ("beamh", 256), ("beam", 256)):
            y = search(x, masks, c, 24, 2, mode, M)
            nmse = float(np.mean((x - level_table(c)[y]) ** 2) / np.mean(x ** 2))
            runs.append(dict(lo=lo, masks=[int(v) for v in masks], mode=mode, M=M,
                             fixed_plane_depth_pairs=extra, nmse=nmse,
                             gap_db=10 * math.log10(nmse * 16)))
            print(f"lo={lo:2d} fixed pairs={extra:2d} {mode:5s} M={M:4d} NMSE={nmse:.5f} "
                  f"gap={runs[-1]['gap_db']:+.3f} dB", flush=True)
    out["old_taps"] = runs
    out["stc2_work"] = ("Turbo nu=4 WAVA: 32 ACS + 8 distances per step, 16 warmup steps "
                        "per 128, two signs, pinned rerun on unclosed rows (measured "
                        "0.732 and 0.736 unclosed on this source): about 119 ACS per weight.")
    json.dump(out, open(path, "w"), indent=1)


def trajectory() -> None:
    """Check that the parity-trajectory beam picks the same paths as beamh and
    record exact per-weight operation counts by type (no blended total)."""
    path = "benchmarks/results/f2bp_vs_stc2_structured.json"
    out = json.load(open(path))
    c = np.array(out["shaped_levels"]["c"])
    x = np.random.default_rng(1234).standard_normal((64, 1024))
    masks = make_masks(24, 2, 6, 4, 0)
    fb = FutureBound(x, masks, level_table(c), 24, 2)
    P, R, L = 6, 2, 24
    J = -(-L // R)
    nd = len(fb.terms)                       # depths with fixed planes
    nf = fb.parities_per_candidate()          # fixed (plane, depth) pairs
    rows = []
    for M in (16, 32, 64):
        a = search(x, masks, c, 24, 2, "beamh", M)
        b = search_trajectory(x, masks, c, 24, 2, M)
        nmse = float(np.mean((x - level_table(c)[b]) ** 2) / np.mean(x ** 2))
        K = (1 << R) * M  # candidates per weight
        rows.append(dict(
            M=M, identical_paths=bool(np.array_equal(a, b)), nmse=nmse,
            candidates_per_weight=K,
            beamh_direct=dict(parities=K * (P + nf), table_lookups=K * (1 + nd)),
            prefix_factored=dict(parities=M * (P + nf), xors=K * (1 + nd),
                                 table_lookups=K * (1 + nd)),
            trajectory=dict(parities=0, word_shift_xor=K, word_bits=J * P,
                            key_extracts=K * nd, table_lookups=K * (1 + nd)),
            top_m_select=f"{M} of {K}"))
        print(f"M={M:3d} identical={rows[-1]['identical_paths']} NMSE={nmse:.5f} "
              f"parities direct={K * (P + nf)} factored={M * (P + nf)} trajectory=0", flush=True)
    out["trajectory_beam"] = dict(
        recurrence="tau'[j] = tau[j+1] xor H(A^j b); scratch Lean Trajectory.traj_step, traj_vanish",
        depths=J, fixed_depths=nd, fixed_pairs=nf, runs=rows,
        stc2_per_weight="about 119 ACS (add, compare, select) and 2 x 8 x 1.125 = 18 "
                        "distance evaluations plus pinned reruns, no top-M select")
    json.dump(out, open(path, "w"), indent=1)


def skip() -> None:
    """Exact skip rule plus sibling-shared keys on the trajectory beam: check
    identical paths and count the depth lookups actually executed."""
    path = "benchmarks/results/f2bp_vs_stc2_structured.json"
    out = json.load(open(path))
    c = np.array(out["shaped_levels"]["c"])
    x = np.random.default_rng(1234).standard_normal((64, 1024))
    masks = make_masks(24, 2, 6, 4, 0)
    runs = []
    for M in (16, 32, 64):
        a = search(x, masks, c, 24, 2, "beamh", M)
        b, st = search_trajectory(x, masks, c, 24, 2, M, prune=True)
        nmse = float(np.mean((x - level_table(c)[b]) ** 2) / np.mean(x ** 2))
        runs.append(dict(M=M, identical_to_beamh=bool(np.array_equal(a, b)), nmse=nmse,
                         depth_lookups_full=st["full_lookups"],
                         depth_lookups_skip=st["lookups"],
                         depth_lookups_skip_shared=st["lookups_shared"],
                         kept_fraction_skip=st["lookups"] / st["full_lookups"],
                         kept_fraction_skip_shared=st["lookups_shared"] / st["full_lookups"],
                         dropped_before_select=st["dropped"] / st["candidates"],
                         shared_depths=st["shared_depths"]))
        print(f"M={M:3d} identical={runs[-1]['identical_to_beamh']} NMSE={nmse:.5f} "
              f"kept skip={runs[-1]['kept_fraction_skip']:.3f} "
              f"skip+shared={runs[-1]['kept_fraction_skip_shared']:.3f} "
              f"dropped={runs[-1]['dropped_before_select']:.3f}", flush=True)
    out["exact_skip"] = dict(
        rule=("Inherited bound: child depth-j term >= parent depth-(j+1) term (same time, "
              "nested fibers; scratch Lean SafeSkip.fiber_mono). Score the M smallest "
              "inherited bounds in full, U = their largest rank; drop any other candidate "
              "once g + evaluated + inherited remaining terms > U (SafeSkip.skip_sound). "
              "Keys at depths where no fixed plane reads a branch bit are shared by the "
              "2^R siblings. Ties broken by candidate index (stable sort)."),
        extra_cost="one top-M select over the inherited bounds per step (seed set)",
        runs=runs)
    json.dump(out, open(path, "w"), indent=1)


REAL_KEY = "model.language_model.layers.18.mlp.shared_expert.gate_proj.weight"
REAL_SHARD = "~/models/Qwen4-35B-A3B-STCQuant/stc2-2.19/model-00031-of-00033.safetensors"
H_PATH = "~/.cache/stcquant/H_l18_shared_gate.npz"


def collect_h() -> None:
    """X^T X of the layer-18 shared-expert input on WikiText-103 train text
    (CAL_TOKENS, default 8192), via bench_dense_gptq_oracle.calibrate."""
    import re
    import bench_dense_gptq_oracle as g
    rq = g.rq
    device = torch.device("cuda")
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=device)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", trust_remote_code=True)
    model = rq.load_model(os.path.expanduser("~/models/Qwen4-35B-A3B-STCQuant"), device,
                          vision=False).eval()
    name = REAL_KEY[: -len(".weight")].replace("model.language_model.", "")
    pat = re.compile(re.escape(name) + "$")
    mods = {n: m for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and pat.search(n)}
    assert len(mods) == 1, list(mods)
    H, group_of, cal = g.calibrate(model, mods, tok, device)
    Hm = next(iter(H.values())).double().numpy()
    np.savez(os.path.expanduser(H_PATH), H=Hm, tokens=cal, module=next(iter(mods)))
    print(f"saved H {Hm.shape} from {cal} tokens for {next(iter(mods))}", flush=True)


def _rht(n: int, seed: int) -> np.ndarray:
    from scipy.linalg import hadamard
    sg = np.random.default_rng(seed).choice([-1.0, 1.0], n)
    return hadamard(n) / math.sqrt(n) * sg[None, :]  # orthogonal; y = w @ T.T


def real() -> None:
    """Real BF16 slice: deployed STC2 (RHT-128, 35 B per 128) vs F2BP (RHT-2048,
    one FP16 LS scale per row, shaped levels, bound-ranked beam) at counted bits.
    Terms: weight NMSE, Hessian proxy tr(E H E^T) / tr(W H W^T), and the
    alignment ratio (proxy / NMSE) that decides whether LDLQ can move the gap."""
    from safetensors import safe_open

    with safe_open(os.path.expanduser(REAL_SHARD), "pt") as f:
        W = f.get_tensor(REAL_KEY).double().numpy()
    hz = np.load(os.path.expanduser(H_PATH))
    H = hz["H"] / float(hz["tokens"])
    n_out, n_in = W.shape
    wHw = float(np.einsum("ij,jk,ik->", W, H, W))

    def metrics(name, What, bpw, extra=None):
        E = W - What
        nmse = float((E ** 2).sum() / (W ** 2).sum())
        proxy = float(np.einsum("ij,jk,ik->", E, H, E)) / wHw
        row_nmse = (E ** 2).sum(1) / (W ** 2).sum(1)
        row_proxy = np.einsum("ij,jk,ik->i", E, H, E) / np.einsum("ij,jk,ik->i", W, H, W)
        r = dict(codec=name, total_bpw=bpw, nmse=nmse, proxy=proxy,
                 alignment=proxy / nmse, row_nmse=row_nmse.tolist(), row_proxy=row_proxy.tolist())
        if extra:
            r.update(extra)
        print(f"{name:22s} bpw={bpw:.4f} NMSE={nmse:.5f} proxy={proxy:.5f} "
              f"proxy/NMSE={proxy / nmse:.3f}", flush=True)
        return r

    res = []
    # deployed STC2: RHT-128 per block (random signs; deployed seed is 42 on its own RNG)
    T1 = np.kron(np.eye(n_in // 128), _rht(128, 42))
    Y = (W @ T1.T).reshape(-1, 128)
    blk_logvar = np.log((Y ** 2).mean(1))
    tc = STCQuantTurboCodec(D=128, nu=4, device="cuda")
    Yt = torch.tensor(Y, dtype=torch.float32, device="cuda")
    M_T, sc, s0 = tc.encode_rotated(Yt, antipodal=True)
    Yh = tc.decode_to_float(M_T, sc, s0).double().cpu().numpy().reshape(n_out, n_in)
    res.append(metrics("stc2_turbo_block", Yh @ T1, 35 * 8 / 128))
    # F2BP: RHT-2048 on the full row, row-normalized, LS scale per row in FP16
    T2 = _rht(n_in, 7)
    Wr = W @ T2.T
    rms = np.sqrt((Wr ** 2).mean(1, keepdims=True))
    X = Wr / rms
    c = np.array(json.load(open("benchmarks/results/f2bp_vs_stc2_structured.json"))
                 ["shaped_levels"]["c"])
    masks = make_masks(24, 2, 6, 4, 0)
    lv = level_table(c)
    for M in (32, 64):
        U = lv[search_trajectory(X, masks, c, 24, 2, M)]
        s = ((Wr * U).sum(1, keepdims=True) / (U * U).sum(1, keepdims=True))
        s = s.astype(np.float16).astype(np.float64)
        res.append(metrics(f"f2bp_beamh_M{M}", (s * U) @ T2, 2.0 + 16 / n_in,
                           dict(M=M, trans_per_weight=4 * M)))
    out = json.load(open("benchmarks/results/f2bp_vs_stc2_structured.json"))
    st = res[0]
    for r in res[1:]:
        d = 10 * np.log10(np.array(r["row_nmse"]) / np.array(st["row_nmse"]))
        dp = 10 * np.log10(np.array(r["row_proxy"]) / np.array(st["row_proxy"]))
        r["vs_stc2_db_nmse"] = [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
        r["vs_stc2_db_proxy"] = [float(dp.mean()), float(dp.std(ddof=1) / math.sqrt(len(dp)))]
        print(f"{r['codec']}: vs STC2 NMSE {d.mean():+.3f} +- {r['vs_stc2_db_nmse'][1]:.3f} dB, "
              f"proxy {dp.mean():+.3f} +- {r['vs_stc2_db_proxy'][1]:.3f} dB (paired over rows)",
              flush=True)
    for r in res:
        r.pop("row_nmse")
        r.pop("row_proxy")
    out["real_slice"] = dict(
        tensor=REAL_KEY, shape=[n_out, n_in], hessian_tokens=int(hz["tokens"]),
        rht128_block_logvar_std=float(blk_logvar.std()),
        rht2048_row_logvar_std=float(np.log((Wr ** 2).mean(1)).std()),
        h_eig_am_over_gm=float(np.mean(np.linalg.eigvalsh(H)) /
                               np.exp(np.mean(np.log(np.clip(np.linalg.eigvalsh(H), 1e-30, None))))),
        results=res,
        boundary=("No LDLQ run. If both codecs show the same proxy/NMSE ratio, "
                  "uniform_excess predicts LDLQ scales them equally to first order."))
    json.dump(out, open("benchmarks/results/f2bp_vs_stc2_structured.json", "w"), indent=1)


def uncoded() -> None:
    """Exact-Viterbi F2BP with one coded and one uncoded bit per weight.
    Design (training draw rng 99, 16 x 1024): uncoded-limit-optimized levels,
    best of 400 mask seeds by exact Viterbi NMSE, 4 LS level refits. Test: the
    shared Gaussian draw (rng 1234) and the real layer-18 slice (RHT-2048, FP16
    LS row scale), paired per row against deployed STC2 (Turbo, 35 B per 128)."""
    from safetensors import safe_open
    from scipy.optimize import brentq, minimize
    uncoded_selftest()

    path = "benchmarks/results/f2bp_vs_stc2_structured.json"
    out = json.load(open(path))
    # 1. levels minimizing the random-coding limit of the uncoded ensemble
    xs = np.linspace(-7, 7, 1601)
    px = np.exp(-xs ** 2 / 2)
    px /= px.sum()
    pairs = [y for y in range(64) if not y & 1]

    def lim(cv):
        lv = level_table(np.abs(cv))
        d = (xs[:, None] - lv[None, :]) ** 2
        dm = np.minimum(d[:, pairs], d[:, [y ^ 1 for y in pairs]])
        dmin = dm.min(1, keepdims=True)

        def rd(lam):
            w = np.exp(-lam * (dm - dmin))
            z = w.mean(1)
            D = (px * (w * dm).mean(1) / z).sum()
            return -lam * D - (px * (np.log(z) - lam * dmin[:, 0])).sum(), D
        ll = brentq(lambda t: rd(np.exp(t))[0] - math.log(2), -6, 12)
        return rd(np.exp(ll))[1]
    rng = np.random.default_rng(0)
    starts = [np.array([.461] * 4 + [.327, .239]), np.array([1.0, .45, .45, .45, .3, .2]),
              np.array([1.2, .6, .3, .15, .08, .04]), np.array([.9, .5, .5, .3, .3, .15])] + \
             [np.abs(rng.normal(.5, .3, 6)) for _ in range(4)]
    best = min((minimize(lim, c0, method="Nelder-Mead",
                         options=dict(maxiter=2500, xatol=1e-5, fatol=1e-7)) for c0 in starts),
               key=lambda r: r.fun)
    c0 = np.abs(best.x)
    c0 = np.concatenate([[c0[0]], np.sort(c0[1:])[::-1]])
    print(f"uncoded limit {best.fun:.5f} with c {np.round(c0, 4)}", flush=True)
    # 2. test data and STC2 references
    xtr = np.random.default_rng(99).standard_normal((16, 1024))
    xg = np.random.default_rng(1234).standard_normal((64, 1024))
    tc = STCQuantTurboCodec(D=128, nu=4, device="cuda")

    def stc2(W, T1):
        Y = torch.tensor((W @ T1.T).reshape(-1, 128), dtype=torch.float32, device="cuda")
        return tc.decode_to_float(*tc.encode_rotated(Y, antipodal=True)).double().cpu().numpy() \
            .reshape(W.shape) @ T1
    sg = stc2(xg, np.eye(1024))  # the Gaussian rows are already the rotated domain
    with safe_open(os.path.expanduser(REAL_SHARD), "pt") as f:
        W = f.get_tensor(REAL_KEY).double().numpy()
    hz = np.load(os.path.expanduser(H_PATH))
    H = hz["H"] / float(hz["tokens"])
    T1 = np.kron(np.eye(W.shape[1] // 128), _rht(128, 42))
    sw = stc2(W, T1)
    T2 = _rht(W.shape[1], 7)
    Wr = W @ T2.T
    rms = np.sqrt((Wr ** 2).mean(1, keepdims=True))

    def rows_db(E, Eref, X, Href=None):
        if Href is None:
            a, b = (E ** 2).sum(1), (Eref ** 2).sum(1)
        else:
            a = np.einsum("ij,jk,ik->i", E, Href, E)
            b = np.einsum("ij,jk,ik->i", Eref, Href, Eref)
        d = 10 * np.log10(a / b)
        return [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))]
    res = []
    for L in (10, 12, 14):
        nu = L // 2 - 1
        scores = []
        for seed in range(400):
            m = make_masks_uncoded(L, 6, 4, seed)
            y = viterbi_uncoded(xtr, m, c0, L)
            scores.append(float(np.mean((xtr - level_table(c0)[y]) ** 2)))
        seed = int(np.argmin(scores))
        m = make_masks_uncoded(L, 6, 4, seed)
        c = c0.copy()
        for _ in range(4):
            c = refit_levels(xtr, viterbi_uncoded(xtr, m, c, L), 6)
        lv = level_table(c)
        g = lv[viterbi_uncoded(xg, m, c, L)]
        U = lv[viterbi_uncoded(Wr / rms, m, c, L)]
        s = ((Wr * U).sum(1, keepdims=True) / (U * U).sum(1, keepdims=True))
        Wh = (s.astype(np.float16).astype(np.float64) * U) @ T2
        r = dict(nu=nu, states=1 << nu, acs_per_weight=1 << (nu + 1), mask_seed=seed,
                 masks=[int(v) for v in m], levels=c.tolist(),
                 gauss_nmse=float(np.mean((xg - g) ** 2) / np.mean(xg ** 2)),
                 gauss_vs_stc2_db=rows_db(xg - g, xg - sg, xg),
                 real_bpw=2.0 + 16 / W.shape[1],
                 real_nmse=float(((W - Wh) ** 2).sum() / (W ** 2).sum()),
                 real_vs_stc2_db_nmse=rows_db(W - Wh, W - sw, W),
                 real_vs_stc2_db_proxy=rows_db(W - Wh, W - sw, W, H))
        res.append(r)
        print(f"nu={nu} ACS/wt={r['acs_per_weight']:3d} gauss {r['gauss_nmse']:.5f} "
              f"({r['gauss_vs_stc2_db'][0]:+.3f}+-{r['gauss_vs_stc2_db'][1]:.3f} dB) | real "
              f"{r['real_nmse']:.5f} NMSE {r['real_vs_stc2_db_nmse'][0]:+.3f}+-"
              f"{r['real_vs_stc2_db_nmse'][1]:.3f} dB, proxy {r['real_vs_stc2_db_proxy'][0]:+.3f}+-"
              f"{r['real_vs_stc2_db_proxy'][1]:.3f} dB", flush=True)
    out["uncoded_viterbi"] = dict(
        limit=float(best.fun), limit_levels=c0.tolist(),
        stc2=dict(bpw=2.1875, acs_per_weight_measured=119,
                  gauss_nmse=float(np.mean((xg - sg) ** 2) / np.mean(xg ** 2)),
                  real_nmse=float(((W - sw) ** 2).sum() / (W ** 2).sum())),
        f2bp_bpw_gauss=2.0, results=res)
    json.dump(out, open(path, "w"), indent=1)


def uncoded_confirm() -> None:
    """Tighter real-weight test for the uncoded Viterbi codes: layer-18 shared
    expert gate_proj and up_proj (same input, same Hessian, 1024 rows). Codes:
    the nu = 5, 6 designs from `--uncoded`, plus a nu = 5 design from a wider
    2000-seed mask search on the same Gaussian training draw."""
    from safetensors import safe_open

    path = "benchmarks/results/f2bp_vs_stc2_structured.json"
    out = json.load(open(path))
    prev = {r["nu"]: r for r in out["uncoded_viterbi"]["results"]}
    c0 = np.array(out["uncoded_viterbi"]["limit_levels"])
    xtr = np.random.default_rng(99).standard_normal((16, 1024))
    scores = [float(np.mean((xtr - level_table(c0)[viterbi_uncoded(
        xtr, make_masks_uncoded(12, 6, 4, sd), c0, 12)]) ** 2)) for sd in range(2000)]
    sd = int(np.argmin(scores))
    m = make_masks_uncoded(12, 6, 4, sd)
    c = c0.copy()
    for _ in range(4):
        c = refit_levels(xtr, viterbi_uncoded(xtr, m, c, 12), 6)
    codes = [("nu5_400", 12, np.array(prev[5]["masks"], dtype=np.uint32), np.array(prev[5]["levels"])),
             ("nu5_2000", 12, m, c),
             ("nu6_400", 14, np.array(prev[6]["masks"], dtype=np.uint32), np.array(prev[6]["levels"]))]
    print(f"2000-seed search: best seed {sd}, train {scores[sd]:.5f} "
          f"(400-seed best {min(scores[:400]):.5f})", flush=True)
    with safe_open(os.path.expanduser(REAL_SHARD), "pt") as f:
        W = np.concatenate([f.get_tensor(REAL_KEY).double().numpy(),
                            f.get_tensor(REAL_KEY.replace("gate_proj", "up_proj")).double().numpy()])
    hz = np.load(os.path.expanduser(H_PATH))
    H = hz["H"] / float(hz["tokens"])
    tc = STCQuantTurboCodec(D=128, nu=4, device="cuda")
    T1 = np.kron(np.eye(W.shape[1] // 128), _rht(128, 42))
    Y = torch.tensor((W @ T1.T).reshape(-1, 128), dtype=torch.float32, device="cuda")
    Ws = tc.decode_to_float(*tc.encode_rotated(Y, antipodal=True)).double().cpu().numpy() \
        .reshape(W.shape) @ T1
    T2 = _rht(W.shape[1], 7)
    Wr = W @ T2.T
    rms = np.sqrt((Wr ** 2).mean(1, keepdims=True))
    Es = W - Ws
    ps = np.einsum("ij,jk,ik->i", Es, H, Es)
    res = []
    for name, L, mk, cv in codes:
        U = level_table(cv)[viterbi_uncoded(Wr / rms, mk, cv, L)]
        sc = ((Wr * U).sum(1, keepdims=True) / (U * U).sum(1, keepdims=True))
        E = W - (sc.astype(np.float16).astype(np.float64) * U) @ T2
        dn = 10 * np.log10((E ** 2).sum(1) / (Es ** 2).sum(1))
        dp = 10 * np.log10(np.einsum("ij,jk,ik->i", E, H, E) / ps)
        tot_p = 10 * np.log10(np.einsum("ij,jk,ik->", E, H, E) / ps.sum())
        r = dict(code=name, nu=L // 2 - 1, acs_per_weight=1 << (L // 2), rows=int(W.shape[0]),
                 masks=[int(v) for v in mk], levels=cv.tolist(),
                 nmse_vs_stc2_db=[float(dn.mean()), float(dn.std(ddof=1) / math.sqrt(len(dn)))],
                 proxy_vs_stc2_db=[float(dp.mean()), float(dp.std(ddof=1) / math.sqrt(len(dp)))],
                 proxy_total_vs_stc2_db=float(tot_p),
                 rows_proxy_better=int((dp < 0).sum()))
        res.append(r)
        print(f"{name:9s} ACS/wt={r['acs_per_weight']:3d} NMSE {dn.mean():+.3f}+-{r['nmse_vs_stc2_db'][1]:.3f} dB, "
              f"proxy per-row {dp.mean():+.3f}+-{r['proxy_vs_stc2_db'][1]:.3f} dB, proxy total {tot_p:+.3f} dB, "
              f"rows better {r['rows_proxy_better']}/{len(dp)}", flush=True)
    out["uncoded_viterbi_confirm"] = dict(tensors=["layers.18 shared_expert gate_proj", "up_proj"],
                                          seeds_2000_best=sd, results=res)
    json.dump(out, open(path, "w"), indent=1)


def rotation_seeds() -> None:
    """Proxy and NMSE of STC2 and the nu = 5, 6 uncoded codes averaged over
    rotation seeds. Prediction: for a random-sign Hadamard T, E[T^T C T] =
    (tr C / n) I for any error covariance C, so the seed-averaged proxy gap
    equals the white-error (NMSE) gap; single-seed proxy offsets are noise."""
    from safetensors import safe_open

    path = "benchmarks/results/f2bp_vs_stc2_structured.json"
    out = json.load(open(path))
    codes = {r["code"]: r for r in out["uncoded_viterbi_confirm"]["results"]}
    with safe_open(os.path.expanduser(REAL_SHARD), "pt") as f:
        W = np.concatenate([f.get_tensor(REAL_KEY).double().numpy(),
                            f.get_tensor(REAL_KEY.replace("gate_proj", "up_proj")).double().numpy()])
    hz = np.load(os.path.expanduser(H_PATH))
    H = hz["H"] / float(hz["tokens"])
    tc = STCQuantTurboCodec(D=128, nu=4, device="cuda")
    n = W.shape[1]
    wn = (W ** 2).sum()
    wp = float(np.einsum("ij,jk,ik->", W, H, W))
    acc = {k: dict(nmse=[], proxy=[]) for k in ["stc2", "nu5_2000", "nu6_400"]}
    for seed in range(6):
        T1 = np.kron(np.eye(n // 128), _rht(128, 1000 + seed))
        Y = torch.tensor((W @ T1.T).reshape(-1, 128), dtype=torch.float32, device="cuda")
        E = W - tc.decode_to_float(*tc.encode_rotated(Y, antipodal=True)).double().cpu() \
            .numpy().reshape(W.shape) @ T1
        acc["stc2"]["nmse"].append(float((E ** 2).sum() / wn))
        acc["stc2"]["proxy"].append(float(np.einsum("ij,jk,ik->", E, H, E)) / wp)
        T2 = _rht(n, 2000 + seed)
        Wr = W @ T2.T
        rms = np.sqrt((Wr ** 2).mean(1, keepdims=True))
        for k in ["nu5_2000", "nu6_400"]:
            r = codes[k]
            L = 2 * (r["nu"] + 1)
            cv = np.array(r["levels"])
            U = level_table(cv)[viterbi_uncoded(Wr / rms, np.array(r["masks"], dtype=np.uint32), cv, L)]
            sc = ((Wr * U).sum(1, keepdims=True) / (U * U).sum(1, keepdims=True))
            E = W - (sc.astype(np.float16).astype(np.float64) * U) @ T2
            acc[k]["nmse"].append(float((E ** 2).sum() / wn))
            acc[k]["proxy"].append(float(np.einsum("ij,jk,ik->", E, H, E)) / wp)
        print(f"seed {seed}: " + "  ".join(f"{k} nmse {acc[k]['nmse'][-1]:.5f} proxy {acc[k]['proxy'][-1]:.5f}"
                                         for k in acc), flush=True)
    summ = {}
    for k in ["nu5_2000", "nu6_400"]:
        dn = 10 * np.log10(np.array(acc[k]["nmse"]) / np.array(acc["stc2"]["nmse"]))
        dp = 10 * np.log10(np.array(acc[k]["proxy"]) / np.array(acc["stc2"]["proxy"]))
        summ[k] = dict(nmse_db=[float(dn.mean()), float(dn.std(ddof=1) / math.sqrt(len(dn)))],
                       proxy_db=[float(dp.mean()), float(dp.std(ddof=1) / math.sqrt(len(dp)))])
        print(f"{k}: vs STC2 over 6 rotation seeds: NMSE {dn.mean():+.3f}+-{summ[k]['nmse_db'][1]:.3f} dB, "
              f"proxy {dp.mean():+.3f}+-{summ[k]['proxy_db'][1]:.3f} dB", flush=True)
    out["uncoded_rotation_seeds"] = dict(raw=acc, summary=summ, seeds=6)
    json.dump(out, open(path, "w"), indent=1)


def uncoded_triton_kernel(masks: np.ndarray, c: np.ndarray, L: int):
    """Generate a register-resident Triton encoder for one uncoded-bit code.
    One thread per row, 2^nu path costs in registers. Per step: 32 coset costs
    e_k = (|z - r_k| - |c0|)^2 (exact minimum over the uncoded bit, since that
    bit toggles plane 0 only), then 2^nu two-way add-compare-selects with the
    same predecessor and tie order as viterbi_uncoded. Traceback is arithmetic
    on the state plus one 2^(nu+1)-entry table load. Writes the 2-bit code per
    weight (bit 0 coded, bit 1 uncoded), plane indices, and the per-row sums
    sum(z u), sum(u u) for the least-squares scale. Input layout ZT[t, row]."""
    from stcquant.triton_kernels import _load_generated_triton_module

    nu = L // 2 - 1
    S = 1 << nu
    lv = level_table(c)
    c0 = abs(float(c[0]))
    r = [(float(lv[2 * k]) + float(lv[2 * k + 1])) / 2 for k in range(32)]

    def spread(ci):
        return sum(((ci >> i) & 1) << (2 * i) for i in range(nu + 1))
    y0 = plane_index(np.array([spread(v) for v in range(2 * S)], dtype=np.uint32), masks).astype(np.int64)
    assert np.all(plane_index(np.array([spread(v) | 2 for v in range(2 * S)], dtype=np.uint32), masks)
                  == (y0 ^ 1)), "uncoded bit must toggle plane 0 only"
    nw = (S + 31) // 32
    ln = ["import triton", "import triton.language as tl", "", "@triton.jit",
          "def unc_kernel(ZT, Y0T, LVT, CODE, YOUT, BP, ZU, UU, N, NS, T, BLOCK_N: tl.constexpr):",
          "    row = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)",
          "    rm = row < N"]
    for sg in range(S):
        ln.append(f"    c{sg} = tl.full([BLOCK_N], {0.0 if sg == 0 else 1e20}, tl.float32)")
    ln.append("    for t in range(0, T):")
    ln.append("        z = tl.load(ZT + t * NS + row, mask=rm, other=0.0)")
    used = sorted({int(y0[ci] >> 1) for ci in range(2 * S)})
    for k in used:
        ln.append(f"        a{k} = tl.abs(z - ({r[k]!r})) - ({c0!r}); e{k} = a{k} * a{k}")
    for w in range(nw):
        ln.append(f"        bw{w} = tl.zeros([BLOCK_N], dtype=tl.uint32)")
    for sg in range(S):
        p0 = sg >> 1
        p1 = (sg >> 1) | (1 << (nu - 1))
        k0 = int(y0[(p0 << 1) | (sg & 1)] >> 1)
        k1 = int(y0[(p1 << 1) | (sg & 1)] >> 1)
        ln.append(f"        v0 = c{p0} + e{k0}; v1 = c{p1} + e{k1}; tk = v1 < v0; n{sg} = tl.where(tk, v1, v0)")
        ln.append(f"        bw{sg // 32} = bw{sg // 32} | (tk.to(tl.uint32) << {sg % 32})")
    for sg in range(S):
        ln.append(f"        c{sg} = n{sg}")
    for w in range(nw):
        ln.append(f"        tl.store(BP + (t * {nw} + {w}) * NS + row, bw{w}, mask=rm)")
    ln.append("    best = c0; cur = tl.zeros([BLOCK_N], dtype=tl.int32)")
    for sg in range(1, S):
        ln.append(f"    tk = c{sg} < best; best = tl.where(tk, c{sg}, best); cur = tl.where(tk, {sg}, cur)")
    ln += ["    zu = tl.zeros([BLOCK_N], dtype=tl.float32); uu = tl.zeros([BLOCK_N], dtype=tl.float32)",
           "    for step in range(0, T):",
           "        t = T - 1 - step",
           "        z = tl.load(ZT + t * NS + row, mask=rm, other=0.0)"]
    if nw == 1:
        ln.append("        a = (tl.load(BP + t * NS + row, mask=rm, other=0) >> cur.to(tl.uint32)) & 1")
    else:
        ln += ["        wsel = cur >> 5",
               f"        bwv = tl.load(BP + (t * {nw} + wsel) * NS + row, mask=rm, other=0)",
               "        a = (bwv >> (cur & 31).to(tl.uint32)) & 1"]
    ln += [f"        prev = (cur >> 1) | (a.to(tl.int32) << {nu - 1})",
           "        ti = (prev << 1) | (cur & 1)",
           "        y0 = tl.load(Y0T + ti)",
           "        l0 = tl.load(LVT + y0); l1 = tl.load(LVT + (y0 ^ 1))",
           "        pick = (z - l1) * (z - l1) < (z - l0) * (z - l0)",
           "        u = tl.where(pick, l1, l0)",
           "        tl.store(YOUT + t * NS + row, tl.where(pick, y0 ^ 1, y0).to(tl.uint8), mask=rm)",
           "        tl.store(CODE + t * NS + row, ((cur & 1) | (pick.to(tl.int32) << 1)).to(tl.uint8), mask=rm)",
           "        zu += z * u; uu += u * u",
           "        cur = prev",
           "    tl.store(ZU + row, zu, mask=rm); tl.store(UU + row, uu, mask=rm)"]
    mod = _load_generated_triton_module(f"f2bp_unc_s{S}_{abs(hash(tuple(int(v) for v in masks))) % 10**8}",
                                        f"f2bp_unc_s{S}.py", "\n".join(ln) + "\n")
    return mod.unc_kernel, nw, torch.tensor(y0, dtype=torch.int32, device="cuda"), \
        torch.tensor(lv, dtype=torch.float32, device="cuda")


def uncoded_encode_gpu(Wr: torch.Tensor, kern) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full F2BP uncoded encode of rotated rows Wr (N, T) on the GPU: row RMS
    normalization, Viterbi plus traceback, FP16 least-squares row scale, and
    16 two-bit codes packed per int32 word. Returns (packed (T/16, N) int32,
    scale (N,) fp16, plane indices (T, N) uint8)."""
    import triton
    k, nw, y0t, lvt = kern
    N, T = Wr.shape
    rms = Wr.pow(2).mean(1).sqrt().clamp(min=1e-12)
    NS = N + 32 if N % 512 == 0 else N  # avoid power-of-two stride conflicts
    ZT = torch.empty((T, NS), dtype=torch.float32, device=Wr.device)
    ZT[:, :N] = (Wr / rms[:, None]).t()
    code = torch.empty((T, NS), dtype=torch.uint8, device=Wr.device)
    yo = torch.empty((T, NS), dtype=torch.uint8, device=Wr.device)
    bp = torch.empty((T * nw, NS), dtype=torch.int32, device=Wr.device)
    zu = torch.empty(N, dtype=torch.float32, device=Wr.device)
    uu = torch.empty(N, dtype=torch.float32, device=Wr.device)
    bn = 64
    k[(triton.cdiv(N, bn),)](ZT, y0t, lvt, code, yo, bp, zu, uu, N, NS, T, BLOCK_N=bn, num_warps=2)
    scale = (rms * zu / uu).half()
    sh = (2 * torch.arange(16, device=Wr.device, dtype=torch.int32))[None, :, None]
    packed = (code[:, :N].reshape(T // 16, 16, N).to(torch.int32) << sh).sum(1, dtype=torch.int32)
    return packed, scale, yo[:, :N]


_STC2T = None


def stc2_transposed_kernels():
    """Deployed STC2 Turbo WAVA and pinned-rerun kernels, regenerated from the
    library generator with one change: Z, BP and M_OUT are indexed [t, row]
    (coalesced across the threads of a warp) instead of [row, t]. Trellis,
    warm-up, tie order and closure logic are untouched."""
    global _STC2T
    if _STC2T is None:
        import inspect
        import stcquant.fused_attention as fa
        src = inspect.getsource(fa._generate_turbo_wava_s16_kernel)
        for a, b in [("row * D + ({t_expr})", "({t_expr}) * NS + row"), ("row * D + t", "t * NS + row"),
                     ('"    N, D: tl.constexpr,"', '"    N, NS, D: tl.constexpr,"'),
                     ('"    Nu, D: tl.constexpr,"', '"    Nu, NS, D: tl.constexpr,"'),
                     ("from .triton_kernels", "from stcquant.triton_kernels"),
                     ('"stcquant_turbo_s16_gen", "stcquant_turbo_s16_gen.py"',
                      '"stcquant_turbo_s16T_gen", "stcquant_turbo_s16T_gen.py"'),
                     ("def _generate_turbo_wava_s16_kernel", "def _gen_T")]:
            assert a in src, a
            src = src.replace(a, b)
        ns = dict(vars(fa))
        exec(src, ns)
        _STC2T = ns["_gen_T"]()
    return _STC2T


def stc2_encode_transposed(tc, y: torch.Tensor):
    """encode_rotated(antipodal=True) with the transposed-layout kernels; the
    deployed pack-and-scale kernel is reused (it reads m as [row, t])."""
    import triton
    k_wava, k_pin = stc2_transposed_kernels()
    Y = y.float().reshape(-1, tc.D).contiguous()
    N, D = Y.shape
    NS = N + 32 if N % 512 == 0 else N
    ynorm = torch.linalg.norm(Y, dim=-1, keepdim=True).clamp(min=1e-12)
    A0, A1, A2, A3 = tc.mags

    def run(sign):
        ZT = torch.empty((D, NS), dtype=torch.float32, device=Y.device)
        ZT[:, :N] = (Y * (sign * math.sqrt(D) / ynorm)).t()
        m_out = torch.empty((D, NS), dtype=torch.uint8, device=Y.device)
        closed = torch.empty((N,), dtype=torch.int8, device=Y.device)
        bp = torch.empty((D, NS), dtype=torch.uint16, device=Y.device)
        bn = 128
        k_wava[(triton.cdiv(N, bn),)](ZT, m_out, closed, bp, N, NS, D=D, A0=A0, A1=A1, A2=A2, A3=A3,
                                      WARMUP=16, BLOCK_N=bn, num_warps=4)
        un = (closed == 0).nonzero(as_tuple=True)[0].to(torch.int32)
        if un.numel() > 0:
            k_pin[(triton.cdiv(un.numel(), bn),)](ZT, un, torch.zeros_like(un), m_out, bp, un.numel(), NS,
                                                  D=D, A0=A0, A1=A1, A2=A2, A3=A3, BLOCK_N=bn, num_warps=4)
        return m_out[:, :N].t().contiguous()
    M_p, sc_p, s0_p, e_p = tc._pack_and_scale(Y, run(1.0), sign_mul=1.0)
    M_n, sc_n, s0_n, e_n = tc._pack_and_scale(Y, run(-1.0), sign_mul=-1.0)
    tn = e_n < e_p
    return (torch.where(tn[None, :], M_n, M_p), torch.where(tn, sc_n, sc_p), torch.where(tn, s0_n, s0_p))


def _bench_cuda(fn, reps=7, warmup_s=1.0):
    """Median CUDA-event time in ms after a sustained warm-up of warmup_s seconds."""
    import time
    t0 = time.time()
    while time.time() - t0 < warmup_s:
        fn()
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


def encode_timing_fair() -> None:
    """Layout-matched encoder timing: deployed STC2, STC2 with transposed
    (coalesced) kernels, and the uncoded F2BP encoders nu = 5, 6, over row
    counts of 2048-column Gaussian matrices. 1 s warm-up per timed call."""
    path = "benchmarks/results/f2bp_vs_stc2_structured.json"
    out = json.load(open(path))
    codes = {r["code"]: r for r in out["uncoded_viterbi_confirm"]["results"]}
    tc = STCQuantTurboCodec(D=128, nu=4, device="cuda")
    kern = {c: uncoded_triton_kernel(np.array(codes[c]["masks"], dtype=np.uint32),
                                     np.array(codes[c]["levels"]), 2 * (codes[c]["nu"] + 1))
            for c in ["nu5_2000", "nu6_400"]}
    Y0 = torch.randn(1024, 128, device="cuda")
    assert all(torch.equal(a, b) for a, b in zip(tc.encode_rotated(Y0, antipodal=True),
                                                  stc2_encode_transposed(tc, Y0)))
    big = torch.randn(65536, 2048, device="cuda", generator=torch.Generator("cuda").manual_seed(5))
    res = {}
    for N in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
        X = big[:N]
        Y = X.reshape(-1, 128)
        r = dict(stc2_transposed_ms=_bench_cuda(lambda: stc2_encode_transposed(tc, Y)),
                 nu5_ms=_bench_cuda(lambda: uncoded_encode_gpu(X, kern["nu5_2000"])),
                 nu6_ms=_bench_cuda(lambda: uncoded_encode_gpu(X, kern["nu6_400"])))
        if N <= 16384:
            r["stc2_deployed_ms"] = _bench_cuda(lambda: tc.encode_rotated(Y, antipodal=True))
        res[str(N)] = r
        deployed = f"STC2 {r['stc2_deployed_ms']:7.2f}  " if "stc2_deployed_ms" in r else ""
        print(f"rows {N:5d}: {deployed}STC2-T {r['stc2_transposed_ms']:7.2f}  "
              f"nu5 {r['nu5_ms']:6.2f} ({r['stc2_transposed_ms'] / r['nu5_ms']:.2f}x vs STC2-T)  "
              f"nu6 {r['nu6_ms']:6.2f} ({r['stc2_transposed_ms'] / r['nu6_ms']:.2f}x vs STC2-T) ms", flush=True)
    out["encode_timing_fair"] = dict(gpu=torch.cuda.get_device_name(), cols=2048, note=(
        "STC2-T: deployed STC2 trellis, WAVA warm-up, pinned rerun, antipodal pass and pack, with Z, BP, M_OUT "
        "indexed [t, row]; bit-identical to deployed encode_rotated. Median of 7 after a 1 s warm-up."),
        results=res)
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    if "--timing-fair" in sys.argv:
        encode_timing_fair()
    elif "--rotation-seeds" in sys.argv:
        rotation_seeds()
    elif "--uncoded-confirm" in sys.argv:
        uncoded_confirm()
    elif "--uncoded" in sys.argv:
        uncoded()
    elif "--collect-h" in sys.argv:
        collect_h()
    elif "--real" in sys.argv:
        real()
    elif "--skip" in sys.argv:
        skip()
    elif "--trajectory" in sys.argv:
        trajectory()
    elif "--old-taps" in sys.argv:
        old_taps()
    elif "--structured" in sys.argv:
        structured()
    elif "--future-bound" in sys.argv:
        future_bound()
    else:
        main()
