#!/usr/bin/env python3
"""Certified two-stage lm_head on Qwen4: how many rows must be rescored exactly?

Stage 1 scores every vocabulary row with the 2.25-bit STC2 copy of lm_head (checkpoint
encoder, exact decode). Stage 2 rescores, with the per-row int8 rows the runner already
uses, only rows that the error bound cannot exclude (STCQuant.DecisionMargin
`selection_preserved`, `row_error_le`): with E_i = W_stc2_i - W_int8_i,
  |s1_i - s8_i| <= eps_i,
  row bound:   eps_i = ||E_i|| ||x||
  block bound: eps_i = sum_b ||E_ib|| ||x_b||   (128-weight blocks; never larger, by
               Cauchy-Schwarz on the block norms).
Argmax candidates: rows with s1_i + eps_i >= max_j (s1_j - eps_j). Top-k candidates: rows
with s1_i + eps_i >= k-th largest (s1_j - eps_j). The certified argmax and top-k are
checked against the full int8 scores. fp32 accumulation rounding is not in the bound;
a relative slack of 1e-5 of sum |W||x| is added to eps.

Hidden states are the lm_head inputs during prefill and eager greedy decode of chat prompts.

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_lmhead_cascade.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402
from stcquant.conformal import apply_inverse_transform, apply_transform  # noqa: E402
from stcquant.triton_kernels import stc2_decode_blocks  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = ["Explain how a hash table handles collisions, with a short Python example.",
           "What is the capital of Australia? Explain briefly.",
           "Write a short story about a lighthouse keeper who finds a message in a bottle.",
           "Solve step by step: a train travels 210 km at 84 km/h. How long does it take?",
           "List three differences between TCP and UDP."]
TOPK = (1, 5, 20, 50)


@torch.no_grad()
def capture(m, dev, n_decode=64):
    from transformers import AutoTokenizer
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
    sys.path.insert(0, md)
    from encoding_qwen4 import Qwen4ChatEncoder
    enc = Qwen4ChatEncoder(tok)
    xs = []
    h = m.lm_head.register_forward_pre_hook(
        lambda mod, inp: xs.append(inp[0].detach().reshape(-1, inp[0].shape[-1])[-1:].float()))
    for p in PROMPTS:
        ids = enc.to_tokens(enc.encode([{'role': 'user', 'content': p}],
                                       add_generation_prompt=True, enable_thinking=False))
        x = torch.tensor([ids], device=dev)
        L = x.shape[1]
        cache, first = rq._prefill_static(m, {'input_ids': x}, L, dev, L + n_decode + 8)
        rq._decode_loop(m, first, L, cache, n_decode, dev, -1, False)
    h.remove()
    return torch.cat(xs)


@torch.no_grad()
def main():
    dev = torch.device('cuda')
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=dev)
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    m = rq.load_model(md, dev, vision=False).eval()
    X = capture(m, dev)                                       # (T, K) fp32
    W = m.lm_head.weight.data                                 # (V, K) bf16
    V, K = W.shape
    KB = K // 128
    codec = rq.STCQuantTurboCodec(D=128, device='cuda')
    Q8 = torch.empty((V, K), dtype=torch.int8, device=dev)
    S8 = torch.empty((V,), dtype=torch.float32, device=dev)
    W1 = torch.empty((V, K), dtype=torch.float16, device=dev)  # stage-1 weights as scored
    En = torch.empty((V,), dtype=torch.float32, device=dev)
    Eb = torch.empty((V, KB), dtype=torch.float32, device=dev)
    Wabs = torch.empty((V, K), dtype=torch.float16, device=dev)
    ch = 16384
    for r0 in range(0, V, ch):
        w = W[r0:r0 + ch].float()
        s = w.abs().amax(1).clamp_min(1e-12) / 127.0
        q = torch.round(w / s[:, None]).clamp(-127, 127)
        Q8[r0:r0 + ch] = q.to(torch.int8)
        S8[r0:r0 + ch] = s
        w8 = q * s[:, None]
        y = apply_transform(w.reshape(-1, 128), rq.SIGNS)
        M, sc, s0 = codec.encode_rotated(y, antipodal=True)
        w1 = apply_inverse_transform(stc2_decode_blocks(M.t().contiguous(), sc, s0),
                                     rq.SIGNS).reshape(-1, K).half()
        e = w1.float() - w8
        En[r0:r0 + ch] = e.norm(dim=1)
        Eb[r0:r0 + ch] = e.reshape(-1, KB, 128).norm(dim=2)
        W1[r0:r0 + ch] = w1
        Wabs[r0:r0 + ch] = w8.abs().half()
    del m
    torch.cuda.empty_cache()
    T = X.shape[0]
    stats = {k: {'row': [], 'block': [], 'oracle': []} for k in TOPK}
    ok = {k: True for k in TOPK}
    for t in range(T):
        x = X[t]
        s8 = torch.empty((V,), dtype=torch.float32, device=dev)
        for r0 in range(0, V, ch):
            s8[r0:r0 + ch] = (Q8[r0:r0 + ch].float() @ x) * S8[r0:r0 + ch]
        s1 = torch.cat(
            [W1[r0:r0 + ch].float() @ x for r0 in range(0, V, ch)])
        slack = 1e-5 * torch.cat([Wabs[r0:r0 + ch].float() @ x.abs() for r0 in range(0, V, ch)])
        bounds = {'row': En * x.norm() + slack,
                  'block': Eb @ x.reshape(KB, 128).norm(dim=1) + slack,
                  'oracle': (s1 - s8).abs()}
        for k in TOPK:
            true_top = set(s8.topk(k).indices.tolist())
            for name, eps in bounds.items():
                lo, hi = s1 - eps, s1 + eps
                thr = lo.topk(k).values[-1]
                cand = (hi >= thr).nonzero().squeeze(1)
                stats[k][name].append(int(cand.numel()))
                got = set(cand[s8[cand].topk(min(k, cand.numel())).indices].tolist())
                if name != 'oracle' and got != true_top:
                    ok[k] = False
    q = lambda v: {'median': float(torch.tensor(v).float().median()),
                   'p90': float(torch.tensor(v).float().quantile(0.9)),
                   'max': int(max(v))}
    row_bytes = K + 4                                         # int8 row + fp32 scale
    stage1 = V * K * 36 / 128
    out = {'positions': T, 'vocab': V, 'hidden': K,
           'stage1_stc2_mb': round(stage1 / 1e6, 1),
           'row_bound_table_mb': round(V * 4 / 1e6, 2),
           'block_bound_table_mb': round(V * KB * 2 / 1e6, 2),
           'int8_full_mb': round(V * row_bytes / 1e6, 1),
           'certified_equals_int8': ok,
           'candidates': {k: {n: q(v) for n, v in d.items()} for k, d in stats.items()}}
    for k in TOPK:
        for n in ('row', 'block'):
            c = out['candidates'][k][n]
            extra = (V * KB * 2 if n == 'block' else V * 4)
            out['candidates'][k][n]['mb_per_token_p90'] = round(
                (stage1 + extra + c['p90'] * row_bytes) / 1e6, 1)
    path = os.path.join(ROOT, 'benchmarks', 'results', 'lmhead_cascade_qwen4.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
