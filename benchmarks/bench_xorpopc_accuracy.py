#!/usr/bin/env python3
"""Accuracy of the odd 8-digit signed-digit activation quantizer vs the current
symmetric int8 quantizer on real Qwen4 layer-20 routed-expert activations.

For each stage (gate_up pre-silu and down silu(gate)*up) we capture real work items from
the layer selected by LAYER (default 20), pick up to 8 active experts, decode their exact
STC2 weights in float64, and compare against the unquantized rotated fp32 activations:

  current: s = max|z|/127, q = clamp(floor(z/s + 0.5), -127, 127), zhat = s*q
  new:     s = max|z|/255, q = clamp(2*floor((z/s)/2)+1, -255, 255), zhat = s*q

Both use the same 2-stage RHT-128 (verified against rq.rotate128_quantize_int8 on the
captured rows). The stop condition compares linear-output relative L2 errors.

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_xorpopc_accuracy.py
"""
import gc
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAG = torch.tensor([12, 41, 72, 127], dtype=torch.float64)
PROMPTS = ["Explain how a hash table handles collisions, with a short Python example.",
           "What is the derivative of x^3 + 2x?",
           "Write a short story about a lighthouse keeper who finds a message in a bottle.",
           "Summarize the causes of the French Revolution in three sentences."]


def rht_torch(x, signs):
    """Forward 2-stage RHT-128 matching the Triton quantizer order and fp32 scaling."""
    N, K = x.shape
    KB = K // 128
    z = x.float().reshape(N * KB, 128)
    inv = 1.0 / math.sqrt(128.0)
    for s in signs:
        z = z * s[None, :].float()
        for _ in range(7):
            z2 = z.reshape(-1, 2, 64)
            a, b = z2[:, 0, :], z2[:, 1, :]
            z = torch.stack([a + b, a - b], dim=-1).reshape(-1, 128)
        z = z * inv
    return z.reshape(N, KB, 128)


def quantize_pair(z):
    s_int = (z.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-12)
    q_int = torch.floor(z / s_int + 0.5).clamp(-127.0, 127.0)
    z_int = q_int * s_int
    s_odd = (z.abs().amax(-1, keepdim=True) / 255.0).clamp_min(1e-12)
    q_odd = (2.0 * torch.floor((z / s_odd) / 2.0) + 1.0).clamp(-255.0, 255.0)
    z_odd = q_odd * s_odd
    return q_int, z_int, q_odd, z_odd


def capture(layer, n_decode):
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
    lm = m.model.language_model if hasattr(m.model, 'language_model') else m.model
    ex = lm.layers[layer].mlp.experts
    gu_id, dn_id = id(ex.gate_up_stack), id(ex.down_stack)
    gu_x, gu_e, dn_g, dn_u, dn_e = [], [], [], [], []
    orig_el, orig_els = rq.expert_linear, rq.expert_linear_silu

    def hook_el(x, stack, eid, shape, expand=1):
        if id(stack) == gu_id:
            gu_x.append(x.detach().float().repeat_interleave(expand, dim=0).cpu())
            gu_e.append(eid.detach().reshape(-1).long().cpu())
        return orig_el(x, stack, eid, shape, expand)

    def hook_els(gate, up, stack, eid, shape):
        if id(stack) == dn_id:
            dn_g.append(gate.detach().float().cpu())
            dn_u.append(up.detach().float().cpu())
            dn_e.append(eid.detach().reshape(-1).long().cpu())
        return orig_els(gate, up, stack, eid, shape)

    rq.expert_linear = hook_el
    rq.expert_linear_silu = hook_els
    with torch.no_grad():
        for p in PROMPTS:
            ids = enc.to_tokens(enc.encode([{'role': 'user', 'content': p}],
                                           add_generation_prompt=True, enable_thinking=False))
            x = torch.tensor([ids], device=dev)
            L = x.shape[1]
            cache, first = rq._prefill_static(m, {'input_ids': x}, L, dev, L + n_decode + 8)
            rq._decode_loop(m, first, L, cache, n_decode, dev, -1, False)
    rq.expert_linear, rq.expert_linear_silu = orig_el, orig_els
    gu_stack, dn_stack = ex.gate_up_stack, ex.down_stack
    del m, lm, ex
    gc.collect()
    torch.cuda.empty_cache()
    return (torch.cat(gu_x), torch.cat(gu_e), gu_stack,
            torch.cat(dn_g), torch.cat(dn_u), torch.cat(dn_e), dn_stack)


def bits(w):
    sh = torch.arange(32, device=w.device)
    b = (w.unsqueeze(-1) >> sh) & 1
    return b.movedim(-3, -2).reshape(*w.shape[:-2], w.shape[-1], 128)


@torch.no_grad()
def decode_expert_float(stack, e, M, KB):
    """Exact decoded float64 weights (M, K) of expert e in the rotated block domain."""
    A, U, H = stack
    m32 = 0xFFFFFFFF
    a = A[e].reshape(KB, 4, M).to(torch.int64) & m32
    u = U[e].reshape(KB, 4, M).to(torch.int64) & m32
    h = H[e].reshape(KB, M).to(torch.int64) & m32
    prev = torch.empty_like(u)
    prev[:, 0] = ((h >> 16) & 15) << 28
    prev[:, 1:] = u[:, :-1]
    fl = lambda k: ((u << k) | (prev >> (32 - k))) & m32
    b = a ^ u ^ fl(3) ^ fl(4)
    s = a ^ fl(1) ^ fl(2) ^ fl(3)
    ab, bb, sb = bits(a), bits(b), bits(s)
    w = (1 - 2 * sb).double() * MAG.to(A.device)[ab + 2 * bb]
    sc = (h & 0xFFFF).to(torch.int16).view(torch.float16).double() * (1.8525 / 127.0)
    return (w.permute(1, 0, 2) * sc.t().unsqueeze(-1)).reshape(M, KB * 128)


def select_items(eids, max_experts=8, max_items=160):
    uniq, counts = torch.unique(eids, return_counts=True)
    order = torch.argsort(counts, descending=True)
    chosen = uniq[order[:max_experts]]
    per = max(1, max_items // len(chosen))
    parts = []
    for e in chosen:
        idx_e = (eids == e).nonzero(as_tuple=False).flatten()[:per]
        if idx_e.numel():
            parts.append(idx_e)
    idx = torch.cat(parts)
    return idx, [int(e) for e in chosen]


def evaluate_stage(name, stack, x_all, eids_all, shape, layer, gate_all=None, up_all=None):
    M, K = shape
    KB = K // 128
    idx, chosen = select_items(eids_all)
    X = x_all[idx].cuda()
    E = eids_all[idx].cuda()
    if gate_all is not None:
        G = gate_all[idx].cuda()
        U = up_all[idx].cuda()
        X = (G / (1.0 + torch.exp(-G))) * U
    z = rht_torch(X, rq.SIGNS)
    q_int, z_int, q_odd, z_odd = quantize_pair(z)

    # Verify the torch RHT + int8 quantizer matches the production Triton quantizer.
    Q_tri, sc_tri = rq.rotate128_quantize_int8(X, rq.SIGNS, planes=False)
    q_tri = Q_tri.view(torch.int8).reshape(q_int.shape)
    tri_q_match = float((q_int.to(torch.int8) == q_tri).float().mean())
    tri_sc_rel = float(((sc_tri.reshape(z.shape[:-1]) - z.abs().amax(-1) / 127.0)
                        .abs() / sc_tri.reshape(z.shape[:-1]).abs().clamp_min(1e-12)).max())

    N = X.shape[0]
    Y_ref = torch.empty((N, M), dtype=torch.float64, device='cuda')
    Y_int = torch.empty_like(Y_ref)
    Y_odd = torch.empty_like(Y_ref)
    for e in chosen:
        sub = (E == e)
        if not bool(sub.any()):
            continue
        Wf = decode_expert_float(stack, e, M, KB)
        Y_ref[sub] = z[sub].double().reshape(-1, K) @ Wf.T
        Y_int[sub] = z_int[sub].double().reshape(-1, K) @ Wf.T
        Y_odd[sub] = z_odd[sub].double().reshape(-1, K) @ Wf.T
        del Wf
        torch.cuda.empty_cache()

    def glob_rel(a, b):
        return float((a - b).norm() / b.norm())

    def row_rel(a, b):
        num = (a - b).pow(2).sum(-1).sqrt()
        den = b.pow(2).sum(-1).sqrt().clamp_min(1e-30)
        return num / den

    ri = row_rel(Y_int, Y_ref)
    ro = row_rel(Y_odd, Y_ref)
    ai = glob_rel(z_int, z)
    ao = glob_rel(z_odd, z)
    res = {
        'shape': [M, K],
        'layer': layer,
        'items': int(N),
        'experts': len(chosen),
        'triton_int8_q_match_frac': tri_q_match,
        'triton_scale_max_rel_diff': tri_sc_rel,
        'activation_rel_l2_rotated': {
            'symmetric_int8': ai, 'odd_signed_digit': ao,
            'ratio': ao / max(ai, 1e-30)},
        'output_rel_l2': {
            'symmetric_int8': glob_rel(Y_int, Y_ref),
            'odd_signed_digit': glob_rel(Y_odd, Y_ref),
            'ratio': glob_rel(Y_odd, Y_ref) / max(glob_rel(Y_int, Y_ref), 1e-30),
            'rows': N,
            'mean_row_rel_int8': float(ri.mean()),
            'mean_row_rel_odd': float(ro.mean()),
            'median_row_rel_int8': float(ri.median()),
            'median_row_rel_odd': float(ro.median()),
        },
    }
    print(name, json.dumps(res), flush=True)
    return res


@torch.no_grad()
def main():
    layer = int(os.environ.get('LAYER', '20'))
    n_decode = int(os.environ.get('N_DECODE', '12'))
    print(f'[capture] layer={layer} n_decode={n_decode}', flush=True)
    gu_x, gu_e, gu_stack, dn_g, dn_u, dn_e, dn_stack = capture(layer, n_decode)
    print(f'[capture] gate_up items={gu_x.shape[0]} down items={dn_g.shape[0]}', flush=True)
    out = {
        'layer': layer,
        'prompts': len(PROMPTS),
        'n_decode': n_decode,
        'gate_up': evaluate_stage('gate_up', gu_stack, gu_x, gu_e, (1024, 2048), layer),
        'down': evaluate_stage('down', dn_stack, dn_g, dn_e, (2048, 512), layer,
                               gate_all=dn_g, up_all=dn_u),
    }
    ratios = [out[s]['output_rel_l2']['ratio'] for s in ('gate_up', 'down')]
    could_also = [out[s]['activation_rel_l2_rotated']['ratio'] for s in ('gate_up', 'down')]
    out['stop_check'] = {
        'max_output_error_ratio': max(ratios),
        'max_activation_error_ratio': max(could_also),
        'threshold': 1.2,
        'passed_output': max(ratios) <= 1.2,
        'passed_activation': max(could_also) <= 1.2,
    }
    path = os.path.join(ROOT, 'benchmarks', 'results', 'xorpopc_qwen4.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out['stop_check'], indent=1), flush=True)


if __name__ == '__main__':
    main()
