#!/usr/bin/env python3
"""
Measure the token-axis spectrum of a KV-cache dump (no model, no GPU).

Given stored Keys (or Values) with shape [layers, tokens, dim] (optionally
[layers, heads, tokens, dim], or [layers, tokens, dim] with `--head-dim` to split the
last axis into heads), this script computes, per layer/head:

  * per-token norm/energy spectrum (percentiles, coefficient of variation),
  * adjacent-token correlation: mean/median cosine between consecutive token vectors,
    mean/median per-coordinate lag-1 Pearson correlation, lag-1 token-energy correlation,
  * Haar detail/coarse energy ratio along the token axis (block size 2) and the full
    Haar slot-energy spectrum for block sizes 2/4/8/16,
  * implied gain factors from OPQ/TokenWavelet.lean:
      - K_within_pooled: AM/GM of the pooled Haar slot energies (stationary estimate);
        for block 2 this is (Cbar + Dbar) / (2 sqrt(Cbar Dbar)), and under a stationary
        AR(1) pair spectrum C = s(1+rho), D = s(1-rho) it equals 1/sqrt(1-rho^2).
      - K_within_geometric / K_between_geometric: the exact band-factorization objects
        (geometric means over blocks of the per-block within-block AM/GM factors and of
        the per-block mean energies). Flat/slot-wise distortion ratio = K_between *
        K_within_geometric (theorem `token_wavelet_gain_factorization`).
      - implied rate saving in bits/coefficient at equal distortion: (1/2) log2(K).

Usage:
  python3 benchmarks/measure_token_spectrum.py dump.npy [--head-dim 128] [-o out.json]
  python3 benchmarks/measure_token_spectrum.py keys.pt --value-input values.pt -o out.json
  python3 benchmarks/measure_token_spectrum.py --synthetic-test

Inputs: .npy / .npz (numpy), or .pt/.pth (requires torch; not needed for .npy).
A leading incomplete block of tokens is reported and dropped for block spectra.
Zero-energy blocks/slots are excluded from geometric means (reported as counts);
pooled slot gains are reported as null if any pooled slot energy is zero.

Note: the spectrum is measured in the STORED coordinates. For Keys that is normally
post-RoPE; a pre-RoPE dump can be measured by passing that file instead. The two
spectra can differ substantially (position-dependent rotations change per-coordinate
adjacent-token correlation), so record which space was dumped.

Synthetic self-test (--synthetic-test) uses numpy only: AR(1) token series with
known rho, checks Haar orthonormality, Parseval, and that the measured block-2 gain
matches 1/sqrt(1-rho^2). It does not load any model.
"""

import argparse
import json
import math
import sys

import numpy as np

DEFAULT_BLOCK_SIZES = (2, 4, 8, 16)


# --------------------------------------------------------------------------
# Haar transform along the token axis
# --------------------------------------------------------------------------

def haar_matrix(k):
    """Orthonormal Haar matrix of size k (power of two), built recursively:
    top block = kron(H_{k/2}, [1, 1]/sqrt(2)) (coarser scales),
    bottom block = kron(I_{k/2}, [1, -1]/sqrt(2)) (finest details)."""
    if k == 1:
        return np.ones((1, 1))
    if k % 2 != 0:
        raise ValueError(f"Haar block size must be a power of two, got {k}")
    h = haar_matrix(k // 2)
    m = k // 2
    top = np.kron(h, np.array([[1.0, 1.0]]) / math.sqrt(2.0))
    bottom = np.kron(np.eye(m), np.array([[1.0, -1.0]]) / math.sqrt(2.0))
    return np.vstack([top, bottom])


def fnum(x):
    """JSON-safe float (None for non-finite)."""
    x = float(x)
    return x if math.isfinite(x) else None


def rate_saving_bits(k_gain):
    """Bits/coefficient saved at equal distortion when distortion drops by factor K:
    D ~ 4^{-R}, so K = 4^{dR} gives dR = (1/2) log2 K."""
    if k_gain is None or k_gain <= 0:
        return None
    return 0.5 * math.log2(k_gain)


# --------------------------------------------------------------------------
# Per-series analysis: X has shape [tokens, dim] for one layer/head
# --------------------------------------------------------------------------

def block_spectrum(x, ksize):
    """Haar block spectrum of one [T, D] series at block size `ksize` (power of two)."""
    tokens, dim = x.shape
    nblocks = tokens // ksize
    dropped = tokens - nblocks * ksize
    out = {"block_size": int(ksize), "n_blocks": int(nblocks), "tokens_dropped": int(dropped)}
    if nblocks == 0:
        out["error"] = "fewer tokens than block size"
        return out
    h = haar_matrix(ksize)
    xb = np.asarray(x[: nblocks * ksize], dtype=np.float64).reshape(nblocks, ksize, dim)
    coeff = np.einsum("st,ntd->nsd", h, xb)  # [block, slot, dim]
    slot_energy = np.einsum("nsd,nsd->ns", coeff, coeff, dtype=np.float64)  # [block, slot]
    token_energy_total = float(np.sum(xb.astype(np.float64) ** 2, dtype=np.float64))
    coeff_energy_total = float(np.sum(slot_energy, dtype=np.float64))
    out["parseval_rel_err"] = fnum(
        abs(coeff_energy_total - token_energy_total) / max(token_energy_total, 1e-300)
    )

    pooled = slot_energy.mean(axis=0)  # [slot]: stationary slot spectrum
    mu_all_pooled = float(pooled.mean())
    out["slot_energy_pooled"] = [fnum(v) for v in pooled]
    out["slot_energy_fraction"] = [fnum(v / pooled.sum()) if pooled.sum() > 0 else None for v in pooled]
    out["mu_all_pooled"] = fnum(mu_all_pooled)  # = mean token energy (Parseval)

    if np.all(pooled > 0):
        g_pooled = float(np.exp(np.log(pooled).mean()))
        k_within_pooled = mu_all_pooled / g_pooled
        out["g_all_pooled"] = fnum(g_pooled)
        out["k_within_pooled"] = fnum(k_within_pooled)
        out["rate_saving_bits_within_pooled"] = fnum(rate_saving_bits(k_within_pooled))
    else:
        out["g_all_pooled"] = None
        out["k_within_pooled"] = None
        out["rate_saving_bits_within_pooled"] = None
        out["n_zero_pooled_slots"] = int(np.sum(pooled <= 0))

    if ksize == 2:
        c_bar, d_bar = float(pooled[0]), float(pooled[1])  # row 0 = coarse, row 1 = detail
        out["haar_coarse_energy_mean"] = fnum(c_bar)
        out["haar_detail_energy_mean"] = fnum(d_bar)
        out["haar_detail_over_coarse"] = fnum(d_bar / c_bar) if c_bar > 0 else None
        out["haar_detail_fraction"] = fnum(d_bar / (c_bar + d_bar)) if (c_bar + d_bar) > 0 else None
        out["implied_rho_from_energies"] = (
            fnum((c_bar - d_bar) / (c_bar + d_bar)) if (c_bar + d_bar) > 0 else None
        )

    # Exact band-factorization objects over blocks (geometric means in log domain).
    mu_b = slot_energy.mean(axis=1)  # per-block mean token energy
    valid = np.all(slot_energy > 0, axis=1) & (mu_b > 0)
    out["n_blocks_valid_geometric"] = int(np.sum(valid))
    out["n_blocks_excluded_zero_energy"] = int(nblocks - np.sum(valid))
    if np.any(valid):
        log_g_b = np.log(slot_energy[valid]).mean(axis=1)  # log G_b per block
        g_band = float(np.exp(np.log(mu_b[valid]).mean()))
        g_all_geo = float(np.exp(log_g_b.mean()))
        mu_all_geo = float(mu_b[valid].mean())
        k_between = mu_all_geo / g_band
        k_within_geo = g_band / g_all_geo
        out["mu_all_geometric_blocks"] = fnum(mu_all_geo)
        out["g_band_geometric"] = fnum(g_band)
        out["g_all_geometric"] = fnum(g_all_geo)
        out["k_between_geometric"] = fnum(k_between)
        out["k_within_geometric"] = fnum(k_within_geo)
        out["k_total_geometric"] = fnum(k_between * k_within_geo)
        out["rate_saving_bits_within_geometric"] = fnum(rate_saving_bits(k_within_geo))
        out["rate_saving_bits_total_geometric"] = fnum(rate_saving_bits(k_between * k_within_geo))
    else:
        for key in (
            "mu_all_geometric_blocks", "g_band_geometric", "g_all_geometric",
            "k_between_geometric", "k_within_geometric", "k_total_geometric",
            "rate_saving_bits_within_geometric", "rate_saving_bits_total_geometric",
        ):
            out[key] = None
    return out


def analyze_series(x, block_sizes=DEFAULT_BLOCK_SIZES):
    """Full per-(layer, head) analysis of one [tokens, dim] series."""
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"expected [tokens, dim] series, got shape {x.shape}")
    tokens, dim = x.shape
    # Work in float64 unless the series is very large (then keep the stored dtype and
    # accumulate energies in float64 via dtype= in the reductions below).
    work = x.astype(np.float64) if x.dtype != np.float64 and x.size <= 2**26 else x

    energy = np.einsum("td,td->t", work, work, dtype=np.float64) if work.dtype != np.float64 \
        else np.einsum("td,td->t", work, work)
    norms = np.sqrt(np.maximum(energy, 0.0))
    pct = np.percentile(norms, [0, 1, 5, 25, 50, 75, 95, 99, 100]) if tokens else np.zeros(9)
    norm_stats = {
        "mean": fnum(norms.mean()) if tokens else None,
        "std": fnum(norms.std()) if tokens else None,
        "cv": fnum(norms.std() / norms.mean()) if tokens and norms.mean() > 0 else None,
        "min": fnum(pct[0]), "p01": fnum(pct[1]), "p05": fnum(pct[2]),
        "p25": fnum(pct[3]), "median": fnum(pct[4]), "p75": fnum(pct[5]),
        "p95": fnum(pct[6]), "p99": fnum(pct[7]), "max": fnum(pct[8]),
        "token_energy_mean": fnum(energy.mean()) if tokens else None,
    }

    adjacent = {}
    if tokens >= 2:
        dots = np.einsum("td,td->t", work[:-1], work[1:], dtype=np.float64) \
            if work.dtype != np.float64 else np.einsum("td,td->t", work[:-1], work[1:])
        denom = norms[:-1] * norms[1:]
        ok = denom > 0
        cos = dots[ok] / denom[ok] if np.any(ok) else np.array([])
        adjacent["cosine_mean"] = fnum(cos.mean()) if cos.size else None
        adjacent["cosine_median"] = fnum(np.median(cos)) if cos.size else None
        adjacent["cosine_std"] = fnum(cos.std()) if cos.size else None

        xc = work - work.mean(axis=0, keepdims=True)
        a, b = xc[:-1], xc[1:]
        num = np.einsum("td,td->d", a, b, dtype=np.float64) if work.dtype != np.float64 \
            else np.einsum("td,td->d", a, b)
        den = np.sqrt(
            np.einsum("td,td->d", a, a, dtype=np.float64) * np.einsum("td,td->d", b, b, dtype=np.float64)
        ) if work.dtype != np.float64 else np.sqrt(
            np.einsum("td,td->d", a, a) * np.einsum("td,td->d", b, b)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            cord = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        cord = cord[np.isfinite(cord)]
        adjacent["lag1_coord_corr_mean"] = fnum(cord.mean()) if cord.size else None
        adjacent["lag1_coord_corr_median"] = fnum(np.median(cord)) if cord.size else None
        adjacent["lag1_coord_corr_p25"] = fnum(np.percentile(cord, 25)) if cord.size else None
        adjacent["lag1_coord_corr_p75"] = fnum(np.percentile(cord, 75)) if cord.size else None

        e0, e1 = energy[:-1] - energy.mean(), energy[1:] - energy.mean()
        d_e = float(np.sqrt(np.sum(e0 ** 2) * np.sum(e1 ** 2)))
        adjacent["lag1_energy_corr"] = fnum(float(np.sum(e0 * e1)) / d_e) if d_e > 0 else None
    else:
        adjacent = {"cosine_mean": None, "cosine_median": None, "cosine_std": None,
                    "lag1_coord_corr_mean": None, "lag1_coord_corr_median": None,
                    "lag1_coord_corr_p25": None, "lag1_coord_corr_p75": None,
                    "lag1_energy_corr": None}

    blocks = {str(k): block_spectrum(work, k) for k in block_sizes}
    return {
        "tokens": int(tokens),
        "dim": int(dim),
        "token_norm": norm_stats,
        "adjacent": adjacent,
        "haar_blocks": blocks,
    }


# --------------------------------------------------------------------------
# Array normalization and top-level analysis
# --------------------------------------------------------------------------

def normalize_to_layers_heads(arr, head_dim=None):
    """Return list of layers; each layer is a list of [tokens, dim] head series.

    Accepted shapes:
      [layers, heads, tokens, dim]  (4D, head axis explicit)
      [layers, tokens, dim]         (3D; with head_dim, dim is split into heads)
      [tokens, dim]                 (2D; single layer/head)
    """
    arr = np.asarray(arr)
    if arr.ndim == 4:
        layers, heads, tokens, dim = arr.shape
        return [[arr[l, h] for h in range(heads)] for l in range(layers)], "LxHxTxD"
    if arr.ndim == 3:
        layers, tokens, dim = arr.shape
        if head_dim:
            if dim % head_dim != 0:
                raise ValueError(f"dim {dim} not divisible by --head-dim {head_dim}")
            nh = dim // head_dim
            a = arr.reshape(layers, tokens, nh, head_dim).transpose(0, 2, 1, 3)
            return [[a[l, h] for h in range(nh)] for l in range(layers)], "LxTx(HxD)"
        return [[arr[l]] for l in range(layers)], "LxTxD"
    if arr.ndim == 2:
        return [[arr]], "TxD"
    raise ValueError(f"unsupported dump shape {arr.shape}; expected 2D [T,D], 3D [L,T,D] or 4D [L,H,T,D]")


def summarize(layers_out, block_sizes):
    """Median/min/max of gain factors across all layer/head series."""
    summary = {}
    for k in block_sizes:
        within_pooled, within_geo, between_geo = [], [], []
        for layer in layers_out:
            for head in layer["heads"]:
                blk = head["haar_blocks"].get(str(k), {})
                for acc, key in ((within_pooled, "k_within_pooled"),
                                 (within_geo, "k_within_geometric"),
                                 (between_geo, "k_between_geometric")):
                    v = blk.get(key)
                    if v is not None and math.isfinite(v):
                        acc.append(v)
        def stats(vals):
            if not vals:
                return {"n": 0, "median": None, "min": None, "max": None}
            a = np.array(vals)
            return {"n": int(a.size), "median": fnum(np.median(a)),
                    "min": fnum(a.min()), "max": fnum(a.max())}
        summary[str(k)] = {
            "k_within_pooled": stats(within_pooled),
            "k_within_geometric": stats(within_geo),
            "k_between_geometric": stats(between_geo),
            "rate_saving_bits_within_pooled_median": fnum(
                rate_saving_bits(float(np.median(within_pooled)))) if within_pooled else None,
        }
    return summary


def analyze_array(arr, kind="keys", head_dim=None, block_sizes=DEFAULT_BLOCK_SIZES):
    layers, shape_kind = normalize_to_layers_heads(arr, head_dim=head_dim)
    layers_out = []
    for li, heads in enumerate(layers):
        heads_out = []
        for hi, series in enumerate(heads):
            res = analyze_series(series, block_sizes=block_sizes)
            res_head = {"head": int(hi)}
            res_head.update(res)
            heads_out.append(res_head)
        layers_out.append({"layer": int(li), "heads": heads_out})
    return {
        "kind": kind,
        "input_shape": [int(s) for s in np.asarray(arr).shape],
        "input_dtype": str(np.asarray(arr).dtype),
        "shape_interpretation": shape_kind,
        "head_dim": head_dim,
        "block_sizes": [int(k) for k in block_sizes],
        "layers": layers_out,
        "summary": summarize(layers_out, block_sizes),
        "notes": [
            "Gains use the high-rate model D = sum lam_i 4^{-b_i} (OPQ/TokenWavelet.lean).",
            "k_within_pooled: stationary pooled slot AM/GM; k_within_geometric/k_between_geometric: "
            "exact band-factorization geometric means over blocks.",
            "Rate saving = (1/2) log2(K) bits/coefficient at equal distortion.",
            "Measured in stored coordinates; for Keys record whether the dump is pre- or post-RoPE.",
        ],
    }


# --------------------------------------------------------------------------
# Loading .npy/.npz/.pt dumps
# --------------------------------------------------------------------------

def _tensor_to_numpy(obj):
    import torch  # local import: only needed for .pt inputs

    t = obj.detach().cpu()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.float()
    return t.numpy()


def _find_array(obj, prefer_substring=None, path=""):
    """Find the first plausible [.., tokens, dim] array inside nested dicts/lists."""
    if isinstance(obj, np.ndarray):
        return obj
    if prefer_substring is not None and hasattr(obj, "detach"):  # torch tensor
        return _tensor_to_numpy(obj)
    if isinstance(obj, dict):
        keys = list(obj.keys())
        if prefer_substring:
            keys.sort(key=lambda kk: prefer_substring not in str(kk).lower())
        for kk in keys:
            try:
                return _find_array(obj[kk], prefer_substring, path + "/" + str(kk))
            except (TypeError, ValueError):
                continue
        raise ValueError(f"no array found under {path or '<root>'}")
    if isinstance(obj, (list, tuple)):
        if obj and all(hasattr(o, "detach") or isinstance(o, np.ndarray) for o in obj):
            arrs = [_tensor_to_numpy(o) if hasattr(o, "detach") else np.asarray(o) for o in obj]
            if len({a.shape for a in arrs}) == 1 and arrs[0].ndim >= 2:
                return np.stack(arrs, axis=0)  # per-layer list -> [L, ...]
            return arrs[0]
        for i, o in enumerate(obj):
            try:
                return _find_array(o, prefer_substring, f"{path}[{i}]")
            except (TypeError, ValueError):
                continue
        raise ValueError(f"no array found under {path or '<root>'}")
    if hasattr(obj, "detach"):  # torch tensor without preference
        return _tensor_to_numpy(obj)
    raise TypeError(f"unsupported object type {type(obj)} at {path or '<root>'}")


def load_dump(path, prefer_substring=None):
    p = str(path)
    if p.endswith(".npy"):
        return np.load(p, mmap_mode="r")
    if p.endswith(".npz"):
        with np.load(p) as z:
            return _find_array({k: z[k] for k in z.files}, prefer_substring)
    if p.endswith((".pt", ".pth", ".bin")):
        try:
            import torch
        except ImportError as e:
            raise SystemExit(
                "Loading .pt dumps requires torch. Use the venv python with torch "
                "(see AGENTS.md), or convert the dump to .npy first."
            ) from e
        try:
            obj = torch.load(p, map_location="cpu", weights_only=True)
        except TypeError:  # older torch without weights_only
            obj = torch.load(p, map_location="cpu")
        return _find_array(obj, prefer_substring)
    raise SystemExit(f"unsupported dump extension for {p}; expected .npy, .npz, .pt or .pth")


# --------------------------------------------------------------------------
# Synthetic self-test (no model): AR(1) tokens with known correlation rho
# --------------------------------------------------------------------------

def make_ar1(rng, tokens, dim, rho):
    eps = rng.standard_normal(size=(tokens, dim))
    x = np.empty_like(eps)
    x[0] = eps[0]
    scale = math.sqrt(max(0.0, 1.0 - rho * rho))
    for t in range(1, tokens):
        x[t] = rho * x[t - 1] + scale * eps[t]
    return x


def synthetic_test(seed=0, rho=0.8, tokens=16384, dim=32):
    rng = np.random.default_rng(seed)
    checks = {}

    for k in (2, 4, 8, 16):
        h = haar_matrix(k)
        err = float(np.max(np.abs(h @ h.T - np.eye(k))))
        checks[f"haar_orthonormal_k{k}"] = {"max_err": err, "pass": bool(err < 1e-10)}

    results = {}
    for r in (rho, 0.0):
        x = make_ar1(rng, tokens, dim, r)
        res = analyze_series(x, block_sizes=(2, 4))
        results[f"rho{r}"] = {
            "adjacent": res["adjacent"],
            "block2": res["haar_blocks"]["2"],
            "block4": res["haar_blocks"]["4"],
        }
        checks[f"parseval_rho{r}"] = {
            "block2_rel_err": res["haar_blocks"]["2"]["parseval_rel_err"],
            "block4_rel_err": res["haar_blocks"]["4"]["parseval_rel_err"],
            "pass": bool(res["haar_blocks"]["2"]["parseval_rel_err"] < 1e-9
                         and res["haar_blocks"]["4"]["parseval_rel_err"] < 1e-9),
        }

    b2 = results[f"rho{rho}"]["block2"]
    theory_k2 = 1.0 / math.sqrt(1.0 - rho * rho)
    theory_ratio = (1.0 - rho) / (1.0 + rho)
    checks["correlated_block2_gain"] = {
        "measured_k_within_pooled": b2["k_within_pooled"],
        "theory_1_over_sqrt_1_minus_rho2": theory_k2,
        "measured_detail_over_coarse": b2["haar_detail_over_coarse"],
        "theory_(1-rho)/(1+rho)": theory_ratio,
        "pass": bool(abs(b2["k_within_pooled"] - theory_k2) < 0.25
                     and abs(b2["haar_detail_over_coarse"] - theory_ratio) < 0.06),
    }
    b2_ind = results["rho0.0"]["block2"]
    checks["independent_block2_gain"] = {
        "measured_k_within_pooled": b2_ind["k_within_pooled"],
        "theory": 1.0,
        "pass": bool(b2_ind["k_within_pooled"] < 1.08),
    }
    b4 = results[f"rho{rho}"]["block4"]
    checks["correlated_block4_gain"] = {
        "measured_k_within_pooled": b4["k_within_pooled"],
        "theory_approx": 2.0,
        "pass": bool(1.6 < b4["k_within_pooled"] < 2.5),
    }
    all_pass = all(c["pass"] for c in checks.values())
    return {"synthetic": {"seed": seed, "tokens": tokens, "dim": dim, "rho": rho},
            "checks": checks, "results": results, "PASS": all_pass}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_block_sizes(s):
    vals = tuple(int(v) for v in s.split(",") if v.strip())
    for k in vals:
        if k < 1 or (k & (k - 1)) != 0:
            raise SystemExit(f"block size {k} is not a power of two")
    return vals


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("input", nargs="?", help="KV dump (.npy/.npz/.pt) with shape [L,T,D] or [L,H,T,D]")
    ap.add_argument("--value-input", help="optional second dump analyzed as Values (first input is Keys)")
    ap.add_argument("--head-dim", type=int, default=None,
                    help="split last axis [L,T,D] into heads of this size")
    ap.add_argument("--block-sizes", default="2,4,8,16", help="comma-separated powers of two")
    ap.add_argument("-o", "--output", help="write JSON here (default: stdout)")
    ap.add_argument("--synthetic-test", action="store_true", help="run numpy AR(1) self-test and exit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    block_sizes = parse_block_sizes(args.block_sizes)

    if args.synthetic_test:
        out = synthetic_test(seed=args.seed)
        text = json.dumps(out, indent=2)
        if args.output:
            with open(args.output, "w") as f:
                f.write(text + "\n")
        else:
            print(text)
        return 0 if out["PASS"] else 1

    if not args.input:
        ap.error("input dump required unless --synthetic-test is given")

    keys = analyze_array(load_dump(args.input, prefer_substring="key"), kind="keys",
                         head_dim=args.head_dim, block_sizes=block_sizes)
    if args.value_input:
        values = analyze_array(load_dump(args.value_input, prefer_substring="value"),
                               kind="values", head_dim=args.head_dim, block_sizes=block_sizes)
        out = {"keys": keys, "values": values}
    else:
        out = keys

    text = json.dumps(out, indent=2)
    if args.output:
        with open(args.output, "w") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
