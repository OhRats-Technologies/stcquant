#!/usr/bin/env python3
"""Distortion of trellis variants on real Qwen4 expert weights, exact Viterbi encoding.

2 x 2 design at the same 2 stored bits per weight plus a 4-bit start state and one scale
per 128-weight block:
  trellis: feedback (deployed STC2, s' = (s >> 1) ^ 12 y ^ 7 tau, y = s & 1)
           feedforward nu=4 (reg = (s << 1) | tau, y = parity(reg & 0x13), s' = reg & 15)
  levels:  tuned {12, 41, 72, 127} or uniform {1, 3, 5, 7}
Each weight stores (a, b); tau = a ^ b drives the trellis, sign = y ^ a, magnitude = L[a + 2 b]
(the v6 decoder convention). Blocks are RHT-rotated with the pipeline's seed-42 signs.
The encoder is exact Viterbi with a free start state, minimized over a shared 32-point
scale grid. Metric: energy-weighted NMSE = sum err^2 / sum w^2, plus per-block paired
log-ratios against the deployed code with standard errors.

Source: BF16 Qwen4-35B-A3B (abliterated "heretic" variant; experts are not the edited path).

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_trellis_variants.py
"""
import json
import os
import struct

import numpy as np
import torch

from stcquant.conformal import apply_transform, make_rht_signs

SRC = '/home/fer/Projects/jepa-loop-world-model/artifacts/qwen4_heretic_bf16'
LAYERS = (10, 30)
EXPERTS = (0, 37, 101, 200)
GRID = torch.exp(torch.linspace(np.log(0.35), np.log(2.0), 32))


def load(name):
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
                return sf.get_slice(name)
    raise KeyError(name)


def tables(kind, dev):
    """next[s, k], sign[s, k] for branch k = a + 2 b."""
    nxt = torch.zeros(16, 4, dtype=torch.long)
    sgn = torch.zeros(16, 4, dtype=torch.long)
    for s in range(16):
        for k in range(4):
            a, b = k & 1, k >> 1
            tau = a ^ b
            if kind == 'feedback':
                y = s & 1
                ns = (s >> 1) ^ (12 if y else 0) ^ (7 if tau else 0)
            else:
                reg = (s << 1) | tau
                y = bin(reg & 0x13).count('1') & 1
                ns = reg & 15
            nxt[s, k] = ns
            sgn[s, k] = y ^ a
    return nxt.to(dev), sgn.to(dev)


@torch.no_grad()
def viterbi_min(z, levels, nxt, sgn):
    """z: (N, 128) block values already divided by scale. Returns min squared error (N,)."""
    N = z.shape[0]
    val = (1 - 2 * sgn).float() * levels[torch.arange(4, device=z.device)].view(1, 4)  # (16, 4)
    cost = torch.zeros(N, 16, device=z.device)
    flat_next = nxt.reshape(-1)
    for i in range(z.shape[1]):
        branch = cost.unsqueeze(-1) + (z[:, i].view(N, 1, 1) - val.view(1, 16, 4)) ** 2
        new = torch.full((N, 16), float('inf'), device=z.device)
        new.scatter_reduce_(1, flat_next.expand(N, -1), branch.reshape(N, -1), 'amin')
        cost = new
    return cost.min(1).values


def main():
    dev = torch.device('cuda')
    signs = make_rht_signs(128, seed=42, device=dev)
    variants = {}
    for trellis in ('feedback', 'feedforward'):
        nxt, sgn = tables(trellis, dev)
        for lname, lv in (('tuned', [12., 41., 72., 127.]), ('uniform', [1., 3., 5., 7.])):
            variants[f'{trellis}+{lname}'] = (nxt, sgn, torch.tensor(lv, device=dev))
    per = {k: [] for k in variants}
    energy = []
    tags = []
    for layer in LAYERS:
        for mat in ('gate_up_proj', 'down_proj'):
            sl = load(f'model.language_model.layers.{layer}.mlp.experts.{mat}')
            for e in EXPERTS:
                W = sl[e].to(dev).float()                      # (out, in)
                Z = apply_transform(W.reshape(W.shape[0], -1, 128), signs).reshape(-1, 128)
                energy.append((Z ** 2).sum(1))
                tags.append((layer, mat, Z.shape[0]))
                for k, (nxt, sgn, lv) in variants.items():
                    rms_l = lv.pow(2).mean().sqrt()
                    base = Z.pow(2).mean(1).sqrt().clamp_min(1e-12) / rms_l
                    best = torch.full((Z.shape[0],), float('inf'), device=dev)
                    for chunk in range(0, Z.shape[0], 32768):
                        zc, bc = Z[chunk:chunk + 32768], base[chunk:chunk + 32768]
                        bb = best[chunk:chunk + 32768]
                        for g in GRID.tolist():
                            c = bc * g
                            err = viterbi_min(zc / c.unsqueeze(1), lv, nxt, sgn) * c ** 2
                            bb.copy_(torch.minimum(bb, err))
                    per[k].append(best)
                print(f'layer {layer} {mat} expert {e} done', flush=True)
    E = torch.cat(energy)
    out = {'source': SRC, 'layers': LAYERS, 'experts': EXPERTS, 'blocks': int(E.numel()),
           'grid_points': len(GRID), 'nmse': {}, 'paired_log_ratio_vs_deployed': {}}
    ref = torch.cat(per['feedback+tuned'])
    for k in variants:
        err = torch.cat(per[k])
        out['nmse'][k] = float(err.sum() / E.sum())
        lr = torch.log(err.clamp_min(1e-30) / ref.clamp_min(1e-30))
        out['paired_log_ratio_vs_deployed'][k] = {
            'mean': float(lr.mean()), 'stderr': float(lr.std() / np.sqrt(lr.numel()))}
    # Per (layer, matrix) energy-weighted NMSE, to see consistency across sources.
    out['by_group'] = {}
    off = 0
    for (layer, mat, nb) in tags:
        key = f'L{layer}.{mat}'
        g = out['by_group'].setdefault(key, {k: [0.0, 0.0] for k in variants})
        for k in variants:
            err = torch.cat(per[k])[off:off + nb]
            g[k][0] += float(err.sum()); g[k][1] += float(E[off:off + nb].sum())
        off += nb
    out['by_group'] = {g: {k: v[0] / v[1] for k, v in d.items()} for g, d in out['by_group'].items()}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results',
                        'trellis_variants_qwen4.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ('blocks', 'nmse', 'paired_log_ratio_vs_deployed')}, indent=1))
    print(json.dumps(out['by_group'], indent=1))


if __name__ == '__main__':
    main()
