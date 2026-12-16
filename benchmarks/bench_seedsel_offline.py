#!/usr/bin/env python3
"""Offline seed-selection measurement on the dense Qwen4 linears.

For each contiguous 128-weight block of the dense decode linears, try S sign seeds
(seed = 42 + i, i < S) for the 2-stage RHT, quantize in the rotated domain with
symmetric int4 and an fp16 absmax scale, and select the seed minimizing the block
int4 MSE.  Saves per-block energy-weighted and mean NMSE, selected seed indices,
and matched-bit comparisons (finer per-64 scale and 5-bit worst blocks).

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_seedsel_offline.py --max-seeds 256
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402

SELECT = re.compile(r'(^|\.)(lm_head|in_proj_\w+|q_proj|k_proj|v_proj|o_proj|out_proj)$'
                    r'|shared_expert\.(gate_proj|up_proj|down_proj)$')
KINDS = ('lm_head', 'in_proj', r'[qkvo]_proj', 'out_proj', 'shared_expert')


def hadamard_matrix(dim, device):
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(dim)).to(device)


def kind_of(name):
    for k in KINDS:
        if re.search(k, name):
            return k
    return 'other'


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-seeds', type=int, default=4096)
    ap.add_argument('--checkpoints', type=int, nargs='+', default=None,
                    help='prefix seed counts to report (default: 1 16 256 4096 <= max-seeds)')
    ap.add_argument('--probe-blocks', type=int, default=0,
                    help='if >0, process only this many blocks total (probe run)')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  'results', 'seedsel_offline_qwen4.json'))
    ap.add_argument('--indices-out', default=None)
    ap.add_argument('--no-indices', action='store_true')
    args = ap.parse_args()
    ckpts = args.checkpoints or [s for s in (1, 16, 256, 4096) if s <= args.max_seeds]
    ckpts = sorted(ckpts)
    assert max(ckpts) <= args.max_seeds
    Smax = max(ckpts)
    device = torch.device('cuda')

    t0 = time.time()
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=device)
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    model = rq.load_model(md, device, vision=False).eval()
    weights = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and SELECT.search(name) and 'visual' not in name:
            weights.append((name, mod.weight.detach().to('cpu', copy=True).contiguous()))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    n_w = sum(w.numel() for _, w in weights)
    n_blocks = n_w // 128
    print(f'[seedsel] loaded {len(weights)} dense linears, {n_w / 1e9:.4f} G weights, '
          f'{n_blocks} blocks in {time.time() - t0:.1f}s', flush=True)

    # Signs generated on the same device as the oracle, seed 42 + i.
    ts = time.time()
    signs_list = []
    for i in range(Smax):
        s1, s2 = rq.make_rht_signs(128, seed=42 + i, device=device)
        signs_list.append(torch.stack([s1, s2]))
    signs = torch.stack(signs_list).float()
    del signs_list
    print(f'[seedsel] generated {Smax} sign pairs in {time.time() - ts:.1f}s',
          flush=True)

    H = hadamard_matrix(128, device)
    # Sanity: the matrix matches the reference FWHT on a small CPU example.
    if args.probe_blocks == 0:
        import stcquant.conformal as conf
        xr = torch.randn(3, 128)
        hcpu = hadamard_matrix(128, torch.device('cpu'))
        assert torch.allclose(conf.fwht_power_of_two(xr), xr @ hcpu, atol=1e-5)

    # Per-checkpoint accumulators.
    sum_err = {s: 0.0 for s in ckpts}
    sum_nmse_mean = {s: 0.0 for s in ckpts}
    kind_sum_err = {s: {k: 0.0 for k in KINDS + ('other',)} for s in ckpts}
    kind_sum_energy = {k: 0.0 for k in KINDS + ('other',)}
    sum_energy = 0.0
    sum_e4 = sum_e5 = sum_e64 = 0.0
    n_blocks_seen = 0
    e4_store = []
    e5_store = []
    norm_store = []
    best_nmse_store = {s: [] for s in ckpts}
    indices = {s: {} for s in ckpts if s > 1 and not args.no_indices}
    per_tensor = []
    chosen_idx_gt0 = {s: 0 for s in ckpts if s > 1}

    # Target tensor size for the (S, B, 128) working array, about 1 GiB in fp32.
    target_elems = 1 << 28
    ts = time.time()
    block_remaining = args.probe_blocks if args.probe_blocks > 0 else None
    for name, w_cpu in weights:
        if block_remaining is not None and block_remaining <= 0:
            break
        w_flat = w_cpu.reshape(-1, 128)
        nb = w_flat.shape[0]
        if block_remaining is not None:
            nb = min(nb, block_remaining)
        if nb == 0:
            continue
        kname = kind_of(name)
        if not args.no_indices:
            for s in indices:
                indices[s][name] = torch.empty(nb, dtype=torch.uint16)
        chunk_blocks = max(1, min(nb, target_elems // (Smax * 128)))
        t_tensor = time.time()
        best_err_tensor = {s: 0.0 for s in ckpts}
        best_nmse_tensor = {s: 0.0 for s in ckpts}
        e4_t = e5_t = e64_t = norm_t = 0.0
        for st in range(0, nb, chunk_blocks):
            en = min(nb, st + chunk_blocks)
            x = w_flat[st:en].to(device=device, dtype=torch.float32)
            bc = x.shape[0]
            # Reference block squared norms (orthogonal transform invariant).
            norm2 = x.pow(2).sum(dim=1)  # (B,)
            # Rotated coordinates for every candidate seed: (S, B, 128).
            t = x.unsqueeze(0) * signs[:, 0].unsqueeze(1)
            t = (t.reshape(-1, 128) @ H).view(Smax, bc, 128)
            t = t * signs[:, 1].unsqueeze(1)
            t = (t.reshape(-1, 128) @ H).view(Smax, bc, 128)
            amax = t.abs().amax(dim=2, keepdim=True)
            scale = (amax / 7.0).clamp_min(1e-12).half().float()
            q = torch.round(t / scale).clamp(-7, 7) * scale
            mse = (t - q).pow(2).mean(dim=2)  # (S, B)
            # Baseline seed 0 also feeds the matched-bit comparisons.
            t0v = t[0]
            e4 = (t0v - q[0]).pow(2).sum(dim=1)
            scale5 = (t0v.abs().amax(dim=1, keepdim=True) / 15.0).clamp_min(1e-12).half().float()
            q5 = torch.round(t0v / scale5).clamp(-15, 15) * scale5
            e5 = (t0v - q5).pow(2).sum(dim=1)
            t64 = t0v.view(bc, 2, 64)
            scale64 = (t64.abs().amax(dim=2, keepdim=True) / 7.0).clamp_min(1e-12).half().float()
            q64 = torch.round(t64 / scale64).clamp(-7, 7) * scale64
            e64 = (t64 - q64).pow(2).sum(dim=(1, 2))
            for s in ckpts:
                sub = mse[:s]
                best_m, best_i = sub.min(dim=0)
                err_tot = best_m * 128.0
                nmse_block = err_tot / norm2.clamp_min(1e-30)
                best_err_tensor[s] += float(err_tot.sum())
                best_nmse_tensor[s] += float(nmse_block.sum())
                kind_sum_err[s][kname] += float(err_tot.sum())
                if s > 1:
                    chosen_idx_gt0[s] += int((best_i > 0).sum())
                    if not args.no_indices:
                        indices[s][name][st:en] = best_i.to('cpu', dtype=torch.uint16)
                best_nmse_store[s].append(nmse_block.cpu())
            e4_t += float(e4.sum())
            e5_t += float(e5.sum())
            e64_t += float(e64.sum())
            norm_t += float(norm2.sum())
            e4_store.append(e4.cpu())
            e5_store.append(e5.cpu())
            norm_store.append(norm2.cpu())
        n_blocks_seen += nb
        if block_remaining is not None:
            block_remaining -= nb
        sum_energy += norm_t
        kind_sum_energy[kname] += norm_t
        sum_e4 += e4_t
        sum_e5 += e5_t
        sum_e64 += e64_t
        for s in ckpts:
            sum_err[s] += best_err_tensor[s]
            sum_nmse_mean[s] += best_nmse_tensor[s]
        per_tensor.append({
            'name': name, 'kind': kname, 'blocks': nb,
            'energy_weighted_nmse': {str(s): best_err_tensor[s] / max(norm_t, 1e-30)
                                     for s in ckpts},
        })
        print(f'[seedsel] {name}: {nb} blocks {time.time() - t_tensor:.2f}s '
              f'baseline_nmse={best_err_tensor[1] / max(norm_t, 1e-30):.5f} '
              f'S{ckpts[-1]}_nmse={best_err_tensor[ckpts[-1]] / max(norm_t, 1e-30):.5f}',
              flush=True)
        del w_cpu
        if block_remaining is not None and block_remaining <= 0:
            break
    print(f'[seedsel] processed {n_blocks_seen} blocks in {time.time() - ts:.1f}s', flush=True)

    # Summary at each checkpoint.
    summary = {}
    for s in ckpts:
        extra = math.log2(s) / 128.0
        d = {
            'S': s,
            'total_bits_per_weight': 4.0 + 16.0 / 128.0 + extra,
            'extra_bits_per_weight_over_int4r': extra,
            'energy_weighted_nmse': sum_err[s] / max(sum_energy, 1e-30),
            'mean_block_nmse': sum_nmse_mean[s] / max(n_blocks_seen, 1),
            'by_kind_energy_weighted_nmse': {
                k: kind_sum_err[s][k] / max(kind_sum_energy[k], 1e-30)
                for k in KINDS + ('other',) if kind_sum_energy[k] > 0
            },
        }
        if s > 1:
            d['fraction_blocks_seed_gt0'] = chosen_idx_gt0[s] / max(n_blocks_seen, 1)
        if best_nmse_store[s]:
            allv = torch.cat(best_nmse_store[s])
            d['median_block_nmse'] = float(allv.median())
            d['p99_block_nmse'] = float(allv.quantile(0.99))
        summary[str(s)] = d

    # Matched-bit comparisons.
    base = summary[str(ckpts[0])]['energy_weighted_nmse'] if 1 in ckpts else None
    rel = {}
    if base:
        for s in ckpts:
            rel[str(s)] = 1.0 - summary[str(s)]['energy_weighted_nmse'] / base
    comp = {
        'int4r_baseline_total_bpw': 4.125,
        'int4r_baseline_energy_weighted_nmse': sum_e4 / max(sum_energy, 1e-30),
        'int4r_baseline_mean_block_nmse': (
            float((torch.cat(e4_store) / torch.cat(norm_store).clamp_min(1e-30)).mean())
            if e4_store else None),
        'int4_per64_fp16_scale_total_bpw': 4.25,
        'int4_per64_fp16_scale_energy_weighted_nmse': sum_e64 / max(sum_energy, 1e-30),
        'int5_worst_blocks': [],
    }
    # 5-bit mixed allocation at the same extra bit budgets as seed selection.
    if e4_store:
        e4_all = torch.cat(e4_store).double()
        e5_all = torch.cat(e5_store).double()
        benefit = e4_all - e5_all
        order = torch.argsort(benefit, descending=True)
        cum = torch.cumsum(benefit[order], dim=0)
        total_e4 = float(e4_all.sum())
        for s in ckpts:
            if s <= 1:
                continue
            p = math.log2(s) / 128.0
            k = max(1, min(len(benefit), int(round(p * len(benefit)))))
            improved = total_e4 - float(cum[k - 1])
            comp['int5_worst_blocks'].append({
                'matched_seed_S': s,
                'extra_bits_per_weight': p,
                'fraction_blocks_int5': k / len(benefit),
                'energy_weighted_nmse': improved / max(sum_energy, 1e-30),
            })
    res = {
        'model': 'Qwen4-35B-A3B-STCQuant',
        'gpu': torch.cuda.get_device_name(0),
        'select': SELECT.pattern,
        'linears': len(weights),
        'weights_g': round(n_w / 1e9, 6),
        'blocks': n_blocks,
        'blocks_measured': n_blocks_seen,
        'probe_blocks': args.probe_blocks,
        'max_seeds': args.max_seeds,
        'seed_indices': 'seed = 42 + i for i in 0..S-1, nested prefix sets',
        'sign_generation': 'stcquant.conformal.make_rht_signs(128, seed=42+i, device=cuda), two sign vectors per seed',
        'transform': '2-stage RHT H Sigma_2 H Sigma_1 per 128 weights, fp32',
        'checkpoints': summary,
        'relative_reduction_vs_S1': rel,
        'stop_rule': {
            'threshold': 0.10,
            'S256_relative_reduction': rel.get('256'),
            'skip_step3': (rel.get('256') is not None and rel['256'] < 0.10),
        },
        'matched_bit_comparisons': comp,
        'per_tensor': per_tensor,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)
    if not args.no_indices and args.indices_out:
        torch.save(indices, args.indices_out)
    print(json.dumps({k: v for k, v in res.items() if k not in ('per_tensor',)}, indent=1))


if __name__ == '__main__':
    main()
