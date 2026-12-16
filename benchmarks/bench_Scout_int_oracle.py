#!/usr/bin/env python3
"""Scout oracle: per-row symmetric int5 and int6 on the dense decode linears.

Same protocol as benchmarks/bench_dense_int8_oracle.py: same-run bf16 reference,
271 teacher-forced tokens, 4 greedy prompts at 96 tokens. Weights are fake-quantized
in place with per-row absmax scale absmax / L, L = 2^(bits-1) - 1 (15 and 31), then
rounded to bf16. One model load; each variant restores the original dense weights.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402

HELDOUT = [
    "The Treaty of Westphalia, signed in 1648, ended the Thirty Years' War and established a "
    "framework of sovereign states that shaped European diplomacy for centuries. Historians "
    "debate how much of the modern state system it actually created, since many of its "
    "principles were already practiced before the negotiations at Osnabrueck and Muenster.",
    "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n"
    "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n"
    "            out.append(b[j]); j += 1\n    out.extend(a[i:]); out.extend(b[j:])\n    return out\n",
    "Photosynthesis converts light energy into chemical energy. In the light-dependent "
    "reactions, water is split and oxygen is released, while ATP and NADPH are produced. "
    "The Calvin cycle then uses these carriers to fix carbon dioxide into sugars.",
    "If a train leaves at 3:15 pm and travels 210 km at an average speed of 84 km/h, it "
    "arrives 2.5 hours later, at 5:45 pm. A second train leaving 30 minutes later must "
    "average 105 km/h to arrive at the same time.",
]
PROMPTS = [
    "What is the capital of France? Give the full answer and your reasoning.",
    "Solve step by step: what is 17 * 23 + 144 / 12?",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Explain in three sentences why the sky is blue.",
]


@torch.no_grad()
def teacher_forced(model, tok, device):
    out = []
    for text in HELDOUT:
        ids = tok(text, return_tensors='pt').input_ids.to(device)
        n = ids.shape[1]
        cache = rq._make_static_cache(model, device, n + 16)
        logits = model(ids, cache=cache, cache_position=torch.arange(n, device=device),
                       use_cache=True).logits[0, :-1].float()
        out.append(logits.cpu())
    return out


@torch.no_grad()
def greedy(model, tok, device, n_new=96):
    res = []
    for p in PROMPTS:
        ids = tok(p, return_tensors='pt').input_ids.to(device)
        L = ids.shape[1]
        cache, first = rq._prefill_static(model, {'input_ids': ids}, L, device, L + n_new + 16)
        gen = [first] + rq._decode_loop(model, first, L, cache, n_new - 1, device,
                                        tok.eos_token_id, True)
        res.append(gen)
    return res


@torch.no_grad()
def fake_quant(model, levels):
    n_w = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and rq.DENSE_INT8.search(name) and 'visual' not in name:
            w = mod.weight.data.float()
            s = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / float(levels)
            q = torch.round(w / s).clamp(-levels, levels) * s
            mod.weight.data.copy_(q.view_as(w).to(mod.weight.dtype))
            n_w += w.numel()
    return n_w


@torch.no_grad()
def main():
    device = torch.device('cuda')
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=device)
    from transformers import AutoTokenizer
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    tok = AutoTokenizer.from_pretrained(md)
    model = rq.load_model(md, device, vision=False).eval()

    origins = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and rq.DENSE_INT8.search(name) and 'visual' not in name:
            origins.append((mod, mod.weight.data.cpu()))

    ref_tf = teacher_forced(model, tok, device)
    ref_g = greedy(model, tok, device)
    results = {}
    for bits, levels in ((6, 31), (5, 15)):
        for mod, orig in origins:
            mod.weight.data.copy_(orig.to(device))
        torch.cuda.empty_cache()
        n_w = fake_quant(model, levels)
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
        gen = []
        for p, a, b in zip(PROMPTS, ref_g, q_g):
            div = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            gen.append({'prompt': p, 'first_divergence': div, 'len_ref': len(a), 'len_q': len(b),
                        'ref': tok.decode(a, skip_special_tokens=True),
                        'q': tok.decode(b, skip_special_tokens=True)})
        results[f'int{bits}'] = {
            'bits': bits, 'levels': levels, 'weights_g': round(n_w / 1e9, 4),
            'code_bytes_gb_per_row_scale': round((n_w * bits / 8 + 4 * (n_w // 2048)) / 1e9, 4),
            'teacher_forced_tokens': ntok,
            'kl_mean': float(kl.mean()), 'kl_p99': float(kl.quantile(0.99)),
            'kl_max': float(kl.max()), 'top1_agreement': agree / ntok,
            'nll_ref': ref_nll / ntok, 'nll_q': q_nll / ntok,
            'greedy': gen,
        }
        print(bits, json.dumps({k: v for k, v in results[f'int{bits}'].items()
                                if k != 'greedy'}), flush=True)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results',
                        'dense_Scout_int_oracle_qwen4.json')
    with open(path, 'w') as f:
        json.dump({'model': 'Qwen4-35B-A3B-STCQuant',
                   'protocol': 'same-run bf16 reference; 271 teacher-forced tokens; 4 greedy prompts',
                   'variants': results}, f, indent=1)
    print(path)


if __name__ == '__main__':
    main()
