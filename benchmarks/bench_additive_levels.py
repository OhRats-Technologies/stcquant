#!/usr/bin/env python3
"""Offline distortion of additive four-level STC2 magnitude tables.

Claim tested. By STCQuant/AdditiveLevels.lean, a four-level magnitude table
L00, L10, L01, L11 has zero cross coefficient L00 - L10 - L01 + L11 = 0 exactly when
L00 + L11 = L10 + L01, equivalently equal outer gaps l1 - l0 = l3 - l2 for sorted levels.
The kernel then needs five weight planes instead of seven, or four when the top and bottom
levels sum to zero and the constant term vanishes (the best table found has L00 = 0). This
script measures whether the constraint costs distortion:

1. Scalar Lloyd vs additive-constrained Lloyd on unit-Gaussian and real rotated expert
   blocks (magnitudes after per-block RMS normalisation, sign free as in the bit-plane code).
2. Full STCQuantTurboCodec re-encoding of expert weights from the BF16 source with the
   deployed signs (seed 42) and each candidate magnitude table, reporting rotated-domain NMSE
   and per-block paired log-ratios against the deployed table.

The exact algebra (zero-cross criterion and the five-plane dot identity) is proved in Lean;
all numbers below are measurements.
"""
import argparse
import json
import os
import struct
import time

import numpy as np
import torch

from stcquant.auto_compress import _decode_stc2_block_vectorized
from stcquant.conformal import apply_transform, make_rht_signs
from stcquant.fused_attention import STCQuantTurboCodec, TURBO_UNIVERSAL_MAGS_2B

SRC = '/home/fer/Projects/jepa-loop-world-model/artifacts/qwen4_heretic_bf16'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results',
                   'additive_levels_qwen4.json')
DEPLOYED_FLOAT = TURBO_UNIVERSAL_MAGS_2B[4]
DEPLOYED_INT = (12.0, 41.0, 72.0, 127.0)
INT_FACTOR = DEPLOYED_FLOAT[3] / 127.0


def load_expert(layer: int, mat: str, e: int):
    name = f'model.language_model.layers.{layer}.mlp.experts.{mat}'
    for f in sorted(os.listdir(SRC)):
        if not f.endswith('.safetensors'):
            continue
        p = os.path.join(SRC, f)
        with open(p, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]
            h = json.loads(fh.read(n))
        if name in h:
            from safetensors import safe_open
            with safe_open(p, 'pt') as sf:
                return sf.get_slice(name)[e]
    raise KeyError(name)


def bucket_stats(x: torch.Tensor, levels: torch.Tensor, k: int = 4):
    mid = 0.5 * (levels[:-1] + levels[1:])
    idx = torch.bucketize(x, mid)
    cnt = torch.bincount(idx, minlength=k).float()
    sm = torch.bincount(idx, weights=x, minlength=k)
    return idx, cnt, sm


def distortion(x: torch.Tensor, levels: torch.Tensor) -> float:
    idx, _, _ = bucket_stats(x, levels)
    q = levels[idx]
    return float(((x - q) ** 2).sum() / (x ** 2).sum())


def free_scale_nmse(x: torch.Tensor, levels: torch.Tensor, iters: int = 12) -> float:
    """NMSE after absorbing any global positive scale of the table into one scale."""
    base = levels / levels.pow(2).mean().sqrt()
    scale = 1.0
    for _ in range(iters):
        idx, _, _ = bucket_stats(x, base * scale)
        q = base[idx]
        new_scale = float((x * q).sum() / (q * q).sum().clamp_min(1e-30))
        if abs(new_scale - scale) <= 1e-6 * max(scale, 1.0):
            scale = new_scale
            break
        scale = new_scale
    idx, _, _ = bucket_stats(x, base * scale)
    q = base[idx] * scale
    return float(((x - q) ** 2).sum() / (x ** 2).sum())


def starts_for(x: torch.Tensor):
    sub = x[::max(1, x.numel() // 500_000)]
    qs = torch.quantile(sub.float(), torch.tensor([0.15, 0.40, 0.65, 0.88], device=x.device))
    return [
        qs.tolist(),
        [0.20, 0.70, 1.20, 1.80],
        [0.35, 0.85, 1.35, 1.95],
    ]


def lloyd(x: torch.Tensor, additive: bool, steps: int = 120):
    k = 4
    a = torch.tensor([1.0, -1.0, -1.0, 1.0], device=x.device)
    best = None
    for start in starts_for(x):
        lv = torch.tensor(start, dtype=torch.float32, device=x.device)
        for _ in range(steps):
            _, cnt, sm = bucket_stats(x, lv, k)
            c = sm / cnt.clamp_min(1.0)
            if additive:
                num = (a * c).sum()
                den = (1.0 / cnt.clamp_min(1.0)).sum()
                new = c - a * (num / den) / cnt.clamp_min(1.0)
            else:
                new = c
            if not bool(torch.isfinite(new).all()) or not bool((new[1:] > new[:-1]).all()):
                new = torch.where(cnt > 0, c, lv)
            if float((new - lv).abs().max()) < 1e-5:
                lv = new
                break
            lv = new
        err = distortion(x, lv)
        if best is None or err < best[0]:
            best = (err, lv)
    err, lv = best
    if additive:
        resid = float(abs(lv[0] + lv[3] - lv[1] - lv[2]))
        assert resid < 1e-4 * float(lv.abs().max()), resid
    return {
        'levels': [float(v) for v in lv],
        'nmse': err,
        'nmse_free_scale': free_scale_nmse(x, lv),
        'rms': float(lv.pow(2).mean().sqrt()),
    }


def best_additive_int(x: torch.Tensor, cont_levels, maxv: int = 127):
    """Round a continuous additive table to integers with max maxv and equal outer gaps."""
    s = maxv / cont_levels[3]
    base = [int(round(v * s)) for v in cont_levels]
    sub = x[::max(1, x.numel() // 500_000)]
    best = None
    for d0 in range(-4, 5):
        for d1 in range(-4, 5):
            for d2 in range(-4, 5):
                l0 = base[0] + d0
                l1 = base[1] + d1
                l2 = base[2] + d2
                l3 = l1 + l2 - l0
                if not (0 < l0 < l1 < l2 < l3 <= maxv):
                    continue
                lv = torch.tensor([l0, l1, l2, l3], dtype=torch.float32, device=x.device)
                err = free_scale_nmse(sub, lv, iters=5)
                if best is None or err < best[0]:
                    best = (err, [l0, l1, l2, l3])
    assert best is not None
    lv = torch.tensor(best[1], dtype=torch.float32, device=x.device)
    return {
        'levels': best[1],
        'nmse_free_scale': free_scale_nmse(x, lv),
        'nmse_kernel_scale': distortion(x, lv * INT_FACTOR),
    }


def collect_blocks(dev, layers, experts):
    signs = make_rht_signs(128, seed=42, device=dev)
    blocks = []
    for layer in layers:
        for mat in ('gate_up_proj', 'down_proj'):
            for e in experts:
                W = load_expert(layer, mat, e).to(dev).float()
                Z = apply_transform(W.reshape(W.shape[0], -1, 128), signs).reshape(-1, 128)
                blocks.append(Z)
                print(f'loaded layer {layer} {mat} expert {e}: {Z.shape[0]} blocks', flush=True)
    return torch.cat(blocks, dim=0)


def normalised_mags(Z: torch.Tensor) -> torch.Tensor:
    rms = Z.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    return (Z / rms).abs().reshape(-1)


@torch.no_grad()
def codec_eval(Z: torch.Tensor, mags, chunk: int = 16384):
    dev = Z.device
    codec = STCQuantTurboCodec(D=128, device=str(dev), mags=mags)
    tot_err = 0.0
    tot_en = 0.0
    per_block = []
    for st in range(0, Z.shape[0], chunk):
        Y = Z[st:st + chunk]
        M, sc, s0 = codec.encode_rotated(Y, antipodal=True)
        rec = _decode_stc2_block_vectorized(codec, M, sc, s0)
        err = ((Y - rec) ** 2).sum(dim=1)
        en = (Y ** 2).sum(dim=1)
        tot_err += float(err.sum())
        tot_en += float(en.sum())
        per_block.append(err.cpu())
    return tot_err / tot_en, torch.cat(per_block)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', type=int, nargs='+', default=[10, 30])
    ap.add_argument('--experts', type=int, nargs='+', default=[0, 37])
    ap.add_argument('--gauss-blocks', type=int, default=100_000)
    ap.add_argument('--skip-codec', action='store_true')
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()

    dev = torch.device('cuda')
    assert torch.cuda.is_available()
    torch.manual_seed(0)

    # ---- Part 1: scalar Lloyd vs additive-constrained Lloyd ----
    G = torch.randn((args.gauss_blocks, 128), device=dev, dtype=torch.float32)
    xg = normalised_mags(G)
    print(f'gaussian: {args.gauss_blocks} blocks, {xg.numel()} weights', flush=True)
    t0 = time.time()
    g_lloyd = lloyd(xg, additive=False)
    g_add = lloyd(xg, additive=True)
    g_add_int = best_additive_int(xg, g_add['levels'])
    print(f'gaussian fits done in {time.time() - t0:.1f}s', flush=True)
    g_deployed = {
        'levels': list(DEPLOYED_FLOAT),
        'nmse': distortion(xg, torch.tensor(DEPLOYED_FLOAT, device=dev)),
        'nmse_free_scale': free_scale_nmse(xg, torch.tensor(DEPLOYED_FLOAT, device=dev)),
    }
    print('gaussian lloyd', g_lloyd, flush=True)
    print('gaussian additive', g_add, flush=True)
    print('gaussian additive_int', g_add_int, flush=True)

    Z = collect_blocks(dev, args.layers, args.experts)
    n_blocks = int(Z.shape[0])
    xr = normalised_mags(Z)
    print(f'real: {n_blocks} blocks, {xr.numel()} weights', flush=True)
    t0 = time.time()
    r_lloyd = lloyd(xr, additive=False)
    r_add = lloyd(xr, additive=True)
    r_add_int = best_additive_int(xr, r_add['levels'])
    print(f'real fits done in {time.time() - t0:.1f}s', flush=True)
    r_deployed = {
        'levels': list(DEPLOYED_FLOAT),
        'nmse': distortion(xr, torch.tensor(DEPLOYED_FLOAT, device=dev)),
        'nmse_free_scale': free_scale_nmse(xr, torch.tensor(DEPLOYED_FLOAT, device=dev)),
    }
    r_deployed_int = {
        'levels': list(DEPLOYED_INT),
        'nmse': distortion(xr, torch.tensor(DEPLOYED_INT, device=dev)),
        'nmse_free_scale': free_scale_nmse(xr, torch.tensor(DEPLOYED_INT, device=dev)),
    }
    print('real lloyd', r_lloyd, flush=True)
    print('real additive', r_add, flush=True)
    print('real additive_int', r_add_int, flush=True)
    print('real deployed', r_deployed, flush=True)

    out = {
        'source': SRC,
        'layers': args.layers,
        'experts': args.experts,
        'blocks': n_blocks,
        'weights': int(xr.numel()),
        'gaussian_blocks': args.gauss_blocks,
        'deployed_mags_float': list(DEPLOYED_FLOAT),
        'deployed_mags_int127': list(DEPLOYED_INT),
        'scalar_gaussian': {
            'lloyd': g_lloyd, 'additive': g_add, 'additive_int127': g_add_int,
            'deployed': g_deployed,
            'additive_over_lloyd': g_add['nmse'] / g_lloyd['nmse'],
        },
        'scalar_real': {
            'lloyd': r_lloyd, 'additive': r_add, 'additive_int127': r_add_int,
            'deployed': r_deployed, 'deployed_int127': r_deployed_int,
            'additive_over_lloyd': r_add['nmse'] / r_lloyd['nmse'],
        },
    }

    # ---- Part 2: full codec re-encoding ----
    if not args.skip_codec:
        # Search additive table shape directly against the codec on a disjoint slice.
        mx = DEPLOYED_FLOAT[3]
        train = Z[Z.shape[0] // 6::7][:8192]
        search = []
        for l0 in (0.0, 0.005, 0.015, 0.03, 0.05):
            for l1 in (0.37, 0.385, 0.40):
                l2 = l0 + 1.0 - l1
                for scf in (0.94, 0.96, 0.98):
                    mags = tuple(v * mx * scf for v in (l0, l1, l2, 1.0))
                    nm, _ = codec_eval(train, mags)
                    search.append((nm, l0, l1, scf, mags))
        search.sort()
        best_add_cont = search[0]
        print(f'additive codec search best train nmse={best_add_cont[0]:.6f} '
              f'l0={best_add_cont[1]} l1={best_add_cont[2]} scale={best_add_cont[3]}', flush=True)
        _, bl0, bl1, bscf, best_cont_mags = best_add_cont
        # Nearest integer additive LUT (max 127, l0 + 127 = l1 + l2), same scale factor.
        int_search = []
        for l0 in range(0, 4):
            for l1 in range(int(round(bl1 * 127)) - 3, int(round(bl1 * 127)) + 4):
                l2 = l0 + 127 - l1
                if not (l0 < l1 < l2 < 127):
                    continue
                mags = tuple(v * mx * bscf / 127.0 for v in (l0, l1, l2, 127))
                nm, _ = codec_eval(train, mags)
                int_search.append((nm, (l0, l1, l2, 127), mags))
        int_search.sort()
        best_int = int_search[0]
        print(f'additive integer LUT {best_int[1]} train nmse={best_int[0]:.6f}', flush=True)

        lloyd_int = [int(round(u * 127.0 / r_lloyd['levels'][3])) for u in r_lloyd['levels']]
        candidates = {
            'deployed_float': DEPLOYED_FLOAT,
            'deployed_int127_scaled': tuple(v * INT_FACTOR for v in DEPLOYED_INT),
            'lloyd_real': tuple(r_lloyd['levels']),
            'lloyd_real_int127_scaled': tuple(v * INT_FACTOR for v in lloyd_int),
            'additive_real': tuple(r_add['levels']),
            'additive_real_int127_scaled': tuple(v * INT_FACTOR for v in r_add_int['levels']),
            'additive_codec_cont': best_cont_mags,
            'additive_codec_int': best_int[2],
            'additive_pos_c0_1_49_79_127': tuple(
                v * mx * bscf / 127.0 for v in (1, 49, 79, 127)),
        }
        # sanity: decode_to_float matches the vectorized decoder
        codec0 = STCQuantTurboCodec(D=128, device=str(dev), mags=DEPLOYED_FLOAT)
        Y0 = Z[:64].contiguous()
        M0, sc0, s00 = codec0.encode_rotated(Y0, antipodal=True)
        rec_a = codec0.decode_to_float(M0, sc0, s00)
        rec_b = _decode_stc2_block_vectorized(codec0, M0, sc0, s00)
        max_diff = float((rec_a - rec_b).abs().max())
        assert max_diff < 1e-5, max_diff

        nmse_by = {}
        err_by = {}
        for name, mags in candidates.items():
            print(f'codec {name} mags={mags}', flush=True)
            t0 = time.time()
            err_tot, pb = codec_eval(Z, mags)
            nmse_by[name] = err_tot
            err_by[name] = pb
            print(f'  nmse={err_tot:.6f} ({time.time() - t0:.1f}s)', flush=True)
        ref = err_by['deployed_float']
        ref_int = err_by['deployed_int127_scaled']
        paired = {}
        paired_int = {}
        for name, pb in err_by.items():
            lr = torch.log(pb.clamp_min(1e-30) / ref.clamp_min(1e-30))
            paired[name] = {
                'mean': float(lr.mean()),
                'stderr': float(lr.std() / np.sqrt(lr.numel())),
            }
            lri = torch.log(pb.clamp_min(1e-30) / ref_int.clamp_min(1e-30))
            paired_int[name] = {
                'mean': float(lri.mean()),
                'stderr': float(lri.std() / np.sqrt(lri.numel())),
            }
        out['codec'] = {
            'antipodal': True,
            'decode_check_max_abs_diff': max_diff,
            'train_blocks_search': int(train.shape[0]),
            'additive_search_best_cont': {
                'l0': bl0, 'l1': bl1, 'scale_fraction_of_1p8525': bscf,
                'train_nmse': best_add_cont[0], 'mags': list(best_cont_mags)},
            'additive_search_best_int_lut': {
                'levels_max127': list(best_int[1]),
                'train_nmse': best_int[0],
                'mags': list(best_int[2]),
                'cross_coefficient': int(best_int[1][0] + best_int[1][3]
                                         - best_int[1][1] - best_int[1][2])},
            'nmse': nmse_by,
            'paired_log_ratio_vs_deployed_float': paired,
            'paired_log_ratio_vs_deployed_int': paired_int,
            'candidate_mags': {k: list(v) for k, v in candidates.items()},
        }
        out['codec']['additive_cont_over_deployed'] = (
            nmse_by['additive_codec_cont'] / nmse_by['deployed_float'])
        out['codec']['additive_int_over_deployed'] = (
            nmse_by['additive_codec_int'] / nmse_by['deployed_float'])
        out['codec']['additive_int_over_deployed_int'] = (
            nmse_by['additive_codec_int'] / nmse_by['deployed_int127_scaled'])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: out[k] for k in out if k != 'scalar_real'}, indent=1))
    print('scalar_real:', json.dumps(out['scalar_real'], indent=1))


if __name__ == '__main__':
    main()
