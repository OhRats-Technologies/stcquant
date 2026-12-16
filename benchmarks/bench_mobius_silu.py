#!/usr/bin/env python3
"""Möbius (AND-expansion) spectrum of SiLU on int8 bit planes, on real Qwen4 gate values.

Gate pre-activations are captured from the routed-expert down projection (silu(gate) * up)
during prefill and decode of chat prompts. Each 128-value block is quantized to int8 with
s = max|g| / 127, so a value is q = sum_k w_k b_k over two's complement planes
(STCQuant.PlaneMoment). Per block, the table g_s(U) = silu(s q(U)) over the 256 bit patterns
has exact Möbius coefficients (`anf_exact`). Two degree-d approximations keep only ANDs of
at most d planes:
  trunc: drop Möbius coefficients with |S| > d (exact for any degree-d function);
  lsq:   least squares over degree <= d AND-terms, weighted by the pooled int8 histogram.
Errors are relative L2 against silu(s q) on the observed values of a fixed random
subsample of 60,000 blocks. Baselines: ReLU (exact
degree 2, 14 terms) and the int8 quantization of silu(g) the pipeline already applies.

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_mobius_silu.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = ["Explain how a hash table handles collisions, with a short Python example.",
           "What is the derivative of x^3 + 2x?",
           "Write a short story about a lighthouse keeper who finds a message in a bottle.",
           "Summarize the causes of the French Revolution in three sentences."]


def capture(n_decode=48):
    from transformers import AutoTokenizer
    dev = torch.device('cuda')
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=dev)
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
    sys.path.insert(0, md)
    from encoding_qwen4 import Qwen4ChatEncoder
    enc = Qwen4ChatEncoder(tok)
    m = rq.load_model(md, dev, vision=False).eval()
    rq.patch_dense_int8(m)
    gates = []
    orig = rq.expert_linear_silu

    def hook(gate, up, *a, **k):
        gates.append(gate.detach().float().reshape(-1, 128).cpu())
        return orig(gate, up, *a, **k)
    rq.expert_linear_silu = hook
    for p in PROMPTS:
        ids = enc.to_tokens(enc.encode([{'role': 'user', 'content': p}],
                                       add_generation_prompt=True, enable_thinking=False))
        x = torch.tensor([ids], device=dev)
        L = x.shape[1]
        cache, first = rq._prefill_static(m, {'input_ids': x}, L, dev, L + n_decode + 8)
        rq._decode_loop(m, first, L, cache, n_decode, dev, -1, False)
    rq.expert_linear_silu = orig
    del m
    torch.cuda.empty_cache()
    return torch.cat(gates)


def mobius(t):
    """Möbius transform over the last axis (256 = 2^8 patterns), in place on a copy."""
    lead = t.shape[:-1]
    t = t.clone()
    for i in range(8):
        v = t.view(*lead, 256 >> (i + 1), 2, 1 << i)
        v[..., 1, :] -= v[..., 0, :]
    return t


def zeta(t):
    lead = t.shape[:-1]
    t = t.clone()
    for i in range(8):
        v = t.view(*lead, 256 >> (i + 1), 2, 1 << i)
        v[..., 1, :] += v[..., 0, :]
    return t


@torch.no_grad()
def main():
    G = capture()
    n_all = int(G.shape[0])
    gen = torch.Generator().manual_seed(0)
    G = G[torch.randperm(n_all, generator=gen)[:60000]]     # fixed subsample, CPU float64
    dev = torch.device('cpu')
    G = G.to(dev, torch.float64)
    s = (G.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12)
    q = torch.round(G / s).clamp(-127, 127)
    U = (q.long() & 0xFF)                                    # bit pattern of each value
    pat = torch.arange(256, device=dev)
    qval = torch.where(pat >= 128, pat - 256, pat).double()  # two's complement decode
    tab = torch.nn.functional.silu(s * qval)                 # (N, 256) per-block tables
    target = torch.nn.functional.silu(s * q)
    exact_fp = torch.nn.functional.silu(G)
    rel = lambda a, b: float((a - b).norm() / b.norm())
    pc = torch.tensor([bin(i).count('1') for i in range(256)], device=dev)
    mob = mobius(tab)
    hist = torch.bincount(U.reshape(-1), minlength=256).double()
    p = hist / hist.sum()
    sub = ((pat.view(-1, 1) & pat.view(1, -1)) == pat.view(1, -1)).double()  # A[U, S]: S ⊆ U
    out = {'blocks_captured': n_all, 'blocks': int(G.shape[0]), 'values': int(G.numel()),
           'frac_abs_gate_lt_2': float((G.abs() < 2).double().mean()),
           'median_block_scale': float(s.median()),
           'baseline_rel_err': {
               'int8_gate_input_vs_fp': rel(target, exact_fp),
               'relu_deg2_14_terms_vs_silu_int8': rel(torch.relu(s * q), target),
               'pipeline_int8_quant_of_silu_vs_fp': None},
           'trunc_rel_err': {}, 'lsq_rel_err': {}, 'terms': {},
           'mobius_energy_by_order': {}}
    h = exact_fp
    hs = (h.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12)
    out['baseline_rel_err']['pipeline_int8_quant_of_silu_vs_fp'] = rel(
        torch.round(h / hs).clamp(-127, 127) * hs, h)
    w = p.view(-1, 1)
    for j in range(9):
        out['mobius_energy_by_order'][j] = float((mob[:, pc == j] ** 2).sum() / (mob ** 2).sum())
    for d in range(1, 9):
        keep = pc <= d
        out['terms'][d] = int(keep.sum())
        approx = zeta(mob * keep)                            # degree-d Möbius truncation
        out['trunc_rel_err'][d] = rel(approx.gather(1, U), target)
        A = sub[:, keep]                                     # (256, P)
        M = torch.linalg.pinv(A.T @ (w * A), rcond=1e-10) @ (A.T * p)   # (P, 256)
        fit = (tab @ M.T) @ A.T                              # (N, 256) weighted LS tables
        out['lsq_rel_err'][d] = rel(fit.gather(1, U), target)
    path = os.path.join(ROOT, 'benchmarks', 'results', 'mobius_silu_qwen4.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
