#!/usr/bin/env python3
"""Scout oracle: int6 after RHT-128 with per-128 fp16 absmax scale (and weight-MSE clip).

Same held-out protocol as benchmarks/bench_Scout_int_oracle.py. One model load.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_qwen4_stc2_local as rq  # noqa: E402
from bench_Scout_int_oracle import HELDOUT, PROMPTS, teacher_forced, greedy  # noqa: E402

LEVELS = 31
GROUP = 128
CLIPS = [0.6, 0.7, 0.8, 0.9, 1.0]


@torch.no_grad()
def quant_rht(w, clip):
    from stcquant.conformal import apply_inverse_transform, apply_transform
    N, K = w.shape
    out = torch.empty((N, K), dtype=torch.float32, device=w.device)
    ch = 4096
    for r0 in range(0, N, ch):
        n = min(ch, N - r0)
        wb = apply_transform(w[r0:r0 + n].float().reshape(-1, GROUP), rq.SIGNS).view(n, K // GROUP, GROUP)
        amax = wb.abs().amax(-1, keepdim=True).clamp_min(1e-12)
        s = (clip * amax / LEVELS).half().float()
        q = torch.round(wb / s).clamp(-LEVELS, LEVELS) * s
        q = apply_inverse_transform(q.reshape(-1, GROUP), rq.SIGNS).view(n, K)
        out[r0:r0 + n] = q
    return out


@torch.no_grad()
def main():
    device = torch.device('cuda')
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=device)
    from transformers import AutoTokenizer
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    tok = AutoTokenizer.from_pretrained(md)
    model = rq.load_model(md, device, vision=False).eval()
    origins = [(m, m.weight.data.cpu()) for n, m in model.named_modules()
               if isinstance(m, torch.nn.Linear) and rq.DENSE_INT8.search(n) and 'visual' not in n]
    ref_tf = teacher_forced(model, tok, device)
    ref_g = greedy(model, tok, device)
    results = {}
    for clip in CLIPS:
        with torch.no_grad():
            for mod, orig in origins:
                mod.weight.data.copy_(quant_rht(orig.to(device), clip).to(mod.weight.dtype))
        q_tf = teacher_forced(model, tok, device)
        q_g = greedy(model, tok, device)
        kls, agree, ntok, ref_nll, q_nll = [], 0, 0, 0.0, 0.0
        for text, a, b in zip(HELDOUT, ref_tf, q_tf):
            tgt = tok(text, return_tensors='pt').input_ids[0, 1:]
            la, lb = a.log_softmax(-1), b.log_softmax(-1)
            kls.append((la.exp() * (la - lb)).sum(-1))
            agree += int((a.argmax(-1) == b.argmax(-1)).sum())
            ntok += a.shape[0]
            ref_nll += float(-la.gather(1, tgt[:, None]).sum())
            q_nll += float(-lb.gather(1, tgt[:, None]).sum())
        kl = torch.cat(kls)
        results[f'clip{clip}'] = {
            'kl_mean': float(kl.mean()), 'kl_p99': float(kl.quantile(0.99)),
            'top1_agreement': agree / ntok, 'nll_ref': ref_nll / ntok, 'nll_q': q_nll / ntok}
        print(clip, json.dumps(results[f'clip{clip}']), flush=True)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results',
                        'dense_Scout_int6r_oracle_qwen4.json')
    with open(path, 'w') as f:
        json.dump({'protocol': 'same-run bf16 reference; 271 tokens; int6 RHT-128 per-128 fp16 scale',
                   'bits_per_weight': 6.125, 'results': results}, f, indent=1)
    print(path)


if __name__ == '__main__':
    main()
