#!/usr/bin/env python3
"""Single-process oracle for per-block Hadamard seed selection on dense Qwen4 linears.

Runs bf16 reference, plain RHT-128 int4 control, seed-selected int4 (S=256) on all
dense linears, and seed-selected int4 except lm_head.  Selection indices come from
bench_seedsel_offline.py (seed bank made with make_rht_signs(128, seed=42+i, cuda)).

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_seedsel_oracle.py
"""
import copy
import gc
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402
from stcquant.conformal import apply_inverse_transform, apply_transform  # noqa: E402

SELECT = re.compile(r'(^|\.)(lm_head|in_proj_\w+|q_proj|k_proj|v_proj|o_proj|out_proj)$'
                    r'|shared_expert\.(gate_proj|up_proj|down_proj)$')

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
CHECK_KEYS = [['paris'], ['403'], ['fibonacci'], ['rayleigh', 'scatter']]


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
def quantize_chunk(x, idx, sign_bank):
    """Apply 2-stage RHT, symmetric int4 with fp16 scale, and exact inverse.

    Groups blocks by selected seed so the fused Triton transform is used per seed.
    """
    if idx is None:
        s = [sign_bank[0, 0], sign_bank[0, 1]]
        y = apply_transform(x, s)
        s4 = (y.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7.0).half().float()
        q = torch.round(y / s4).clamp(-7, 7) * s4
        return apply_inverse_transform(q, s)
    out = torch.empty_like(x)
    order = torch.argsort(idx)
    counts = torch.bincount(idx, minlength=256).tolist()
    lo = 0
    for i, cnt in enumerate(counts):
        if cnt == 0:
            continue
        hi = lo + cnt
        ids = order[lo:hi]
        s = [sign_bank[i, 0], sign_bank[i, 1]]
        xg = x[ids]
        y = apply_transform(xg, s)
        s4 = (y.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7.0).half().float()
        q = torch.round(y / s4).clamp(-7, 7) * s4
        out[ids] = apply_inverse_transform(q, s)
        lo = hi
    return out


@torch.no_grad()
def fake_quant_seedsel(model, orig, indices, sign_bank, select, chunk_blocks=65536):
    """Fake-quantize selected dense linears in place from saved bf16 originals.

    indices=None uses seed 42 (bank index 0) for every block.  Otherwise indices maps
    tensor name -> uint16 per-128-block seed index (seed = 42 + i).
    """
    device = torch.device('cuda')
    n_w = 0
    n_blocks = 0
    err_sq = 0.0
    norm_sq = 0.0
    names = []
    for name, mod in model.named_modules():
        if not (isinstance(mod, torch.nn.Linear) and SELECT.search(name) and 'visual' not in name):
            continue
        if not select(name):
            mod.weight.data.copy_(orig[name])
            continue
        w_cpu = orig[name]
        flat = w_cpu.reshape(-1, 128)
        nb = flat.shape[0]
        idx_all = None if indices is None else indices[name]
        if idx_all is not None and idx_all.numel() != nb:
            raise ValueError(f'{name}: indices {idx_all.numel()} != blocks {nb}')
        w_flat_dst = mod.weight.data.reshape(-1, 128)
        for st in range(0, nb, chunk_blocks):
            en = min(nb, st + chunk_blocks)
            x = flat[st:en].to(device=device, dtype=torch.float32)
            if idx_all is None:
                idx = None
            else:
                idx = idx_all[st:en].to(device=device, dtype=torch.long)
            back = quantize_chunk(x, idx, sign_bank)
            err_sq += float((back - x).pow(2).sum())
            norm_sq += float(x.pow(2).sum())
            w_flat_dst[st:en].copy_(back.to(mod.weight.dtype))
        n_w += w_cpu.numel()
        n_blocks += nb
        names.append(name)
    return names, n_w, n_blocks, err_sq / max(norm_sq, 1e-30)


@torch.no_grad()
def fake_quant_int8(model, orig, chunk_rows=4096):
    """Symmetric per-row int8 with fp32 scale, matching bench_dense_int8_oracle.py."""
    device = torch.device('cuda')
    n_w = 0
    n_rows_total = 0
    names = []
    for name, mod in model.named_modules():
        if not (isinstance(mod, torch.nn.Linear) and SELECT.search(name) and 'visual' not in name):
            continue
        w_cpu = orig[name]
        w_flat_dst = mod.weight.data
        N, K = w_cpu.shape
        for r0 in range(0, N, chunk_rows):
            rn = min(chunk_rows, N - r0)
            wf = w_cpu[r0:r0 + rn].to(device=device, dtype=torch.float32)
            s = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            q = torch.round(wf / s).clamp(-127, 127) * s
            w_flat_dst[r0:r0 + rn].copy_(q.to(mod.weight.dtype))
        n_w += w_cpu.numel()
        n_rows_total += N
        names.append(name)
    return names, n_w, n_rows_total


def keyword_hits(text, keys):
    t = text.lower()
    return any(k.lower() in t for k in keys)


def metrics_vs_ref(tok, ref_tf, ref_g, q_tf, q_g):
    kls, agree, ntok, ref_nll, q_nll = [], 0, 0, 0.0, 0.0
    per_text = []
    for text, a, b in zip(HELDOUT, ref_tf, q_tf):
        tgt = tok(text, return_tensors='pt').input_ids[0, 1:]
        la, lb = a.log_softmax(-1), b.log_softmax(-1)
        tok_kl = (la.exp() * (la - lb)).sum(-1)
        kls.append(tok_kl)
        agree += int((a.argmax(-1) == b.argmax(-1)).sum())
        ntok += a.shape[0]
        tn_ref = float(-la.gather(1, tgt[:, None]).sum())
        tn_q = float(-lb.gather(1, tgt[:, None]).sum())
        ref_nll += tn_ref
        q_nll += tn_q
        per_text.append({'tokens': a.shape[0], 'kl_mean': float(tok_kl.mean()),
                         'nll_ref': tn_ref / a.shape[0], 'nll_quant': tn_q / a.shape[0]})
    kl = torch.cat(kls)
    gen = []
    checked = 0
    for i, (p, a, b) in enumerate(zip(PROMPTS, ref_g, q_g)):
        div = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        ra = tok.decode(a, skip_special_tokens=True)
        qa = tok.decode(b, skip_special_tokens=True)
        ref_hit = keyword_hits(ra, CHECK_KEYS[i])
        checked += int(ref_hit)
        gen.append({'prompt': p, 'first_divergence': div,
                    'len_ref': len(a), 'len_quant': len(b),
                    'ref_hit': ref_hit, 'q_hit': keyword_hits(qa, CHECK_KEYS[i]),
                    'ref': ra, 'quant': qa})
    return {
        'teacher_forced_tokens': ntok,
        'kl_mean': float(kl.mean()),
        'kl_p99': float(kl.quantile(0.99)),
        'kl_max': float(kl.max()),
        'top1_agreement': agree / ntok,
        'nll_ref': ref_nll / ntok,
        'nll_quant': q_nll / ntok,
        'nll_q': q_nll / ntok,
        'nll_delta_vs_ref': (q_nll - ref_nll) / ntok,
        'per_text': per_text,
        'greedy': gen,
        'greedy_checked': checked,
    }


@torch.no_grad()
def main():
    device = torch.device('cuda')
    ts = time.time()
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=device)
    from transformers import AutoTokenizer
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    tok = AutoTokenizer.from_pretrained(md)
    model = rq.load_model(md, device, vision=False).eval()
    print(f'[seedsel-oracle] loaded in {time.time() - ts:.1f}s', flush=True)

    # Keep one bf16 CPU copy of the dense weights for repeated configurations.
    orig = {}
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and SELECT.search(name) and 'visual' not in name:
            orig[name] = mod.weight.detach().to('cpu', copy=True).contiguous()
    print(f'[seedsel-oracle] saved {len(orig)} dense tensors, '
          f'{sum(w.numel() for w in orig.values()) / 1e9:.4f} G weights', flush=True)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    idx_path = os.path.join(root, 'benchmarks', 'results', 'seedsel_indices_qwen4.pt')
    saved = torch.load(idx_path, map_location='cpu')
    indices = saved[256]

    bank_list = []
    for i in range(256):
        s1, s2 = rq.make_rht_signs(128, seed=42 + i, device=device)
        bank_list.append(torch.stack([s1, s2]))
    sign_bank = torch.stack(bank_list).float()
    del bank_list

    ts = time.time()
    ref_tf = teacher_forced(model, tok, device)
    ref_g = greedy(model, tok, device)
    print(f'[seedsel-oracle] bf16 reference in {time.time() - ts:.1f}s', flush=True)

    configs = [
        ('int4r_all', None, lambda n: bool(SELECT.search(n) and 'visual' not in n)),
        ('int4r_nolmhead', None,
         lambda n: bool(SELECT.search(n) and 'visual' not in n and n != 'lm_head')),
        ('seedsel_s256_all', indices,
         lambda n: bool(SELECT.search(n) and 'visual' not in n)),
        ('seedsel_s256_nolmhead', indices,
         lambda n: bool(SELECT.search(n) and 'visual' not in n and n != 'lm_head')),
    ]
    results = {}

    # Same-run dense int8 baseline for the quality gate and byte gain class.
    ts = time.time()
    names, n_w, n_rows_i8 = fake_quant_int8(model, orig)
    q_tf = teacher_forced(model, tok, device)
    q_g = greedy(model, tok, device)
    m = metrics_vs_ref(tok, ref_tf, ref_g, q_tf, q_g)
    m.update({
        'linears': len(names), 'weights_g': round(n_w / 1e9, 4),
        'rows': n_rows_i8,
        'bits_per_weight': 8.0 + 32.0 * n_rows_i8 / n_w,
        'code_bytes_gb': (n_w + 4 * n_rows_i8) / 1e9,
        'lossy': True,
    })
    results['dense_int8'] = m
    print(f'[seedsel-oracle] dense_int8: {time.time() - ts:.1f}s '
          f'KL={m["kl_mean"]:.5f} top1={m["top1_agreement"]:.4f} '
          f'NLL+={m["nll_delta_vs_ref"]:.5f} bytes={m["code_bytes_gb"]:.4f}GB', flush=True)
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and SELECT.search(name) and 'visual' not in name:
            mod.weight.data.copy_(orig[name])
    gc.collect()
    torch.cuda.empty_cache()

    for label, idxs, select in configs:
        ts = time.time()
        names, n_w, n_blocks, weight_nmse = fake_quant_seedsel(model, orig, idxs, sign_bank, select)
        q_tf = teacher_forced(model, tok, device)
        q_g = greedy(model, tok, device)
        m = metrics_vs_ref(tok, ref_tf, ref_g, q_tf, q_g)
        bpw = 4.1875 if idxs is not None else 4.125
        code_bytes = n_w * bpw / 8.0
        m.update({
            'linears': len(names), 'weights_g': round(n_w / 1e9, 4),
            'blocks': n_blocks,
            'bits_per_weight': bpw,
            'code_bytes_gb': code_bytes / 1e9,
            'weight_energy_weighted_nmse': weight_nmse,
            'lossy': True,
        })
        results[label] = m
        print(f'[seedsel-oracle] {label}: {time.time() - ts:.1f}s '
              f'KL={m["kl_mean"]:.5f} top1={m["top1_agreement"]:.4f} '
              f'NLL+={m["nll_delta_vs_ref"]:.5f} bytes={m["code_bytes_gb"]:.4f}GB '
              f'wNMSE={weight_nmse:.5f}', flush=True)
        # Restore untouched modules before the next configuration.
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and SELECT.search(name) and 'visual' not in name:
                mod.weight.data.copy_(orig[name])
        gc.collect()
        torch.cuda.empty_cache()

    dense_bytes = results['dense_int8']['code_bytes_gb']
    dense_kl = results['dense_int8']['kl_mean']
    nll_ref = results['dense_int8']['nll_ref']
    for label, m in results.items():
        gain_gb = dense_bytes - m['code_bytes_gb']
        gain_ms = gain_gb / 859.0 * 1000.0
        m['gain_gb_vs_dense_int8'] = gain_gb
        m['gain_ms_vs_dense_int8'] = gain_ms
        m['bytes_saved_per_token'] = gain_gb * 1e9
        m['gain_class'] = ('large' if gain_ms >= 0.5 else
                           'medium' if gain_ms >= 0.2 else
                           'small' if gain_ms > 0 else 'none')
        m['kl_ok'] = m['kl_mean'] <= 1.5 * dense_kl
        m['nll_ok'] = (m['nll_q'] - nll_ref) <= 0.01
        m['greedy_ok'] = all(g['q_hit'] for g in m['greedy'] if g['ref_hit'])
        m['pass'] = bool(m['kl_ok'] and m['nll_ok'] and m['greedy_ok'])
        m['lossy'] = ('weights fake-quantized to bf16; activations and KV unchanged; '
                      'implied ms is bytes at 859 GB/s, not a kernel measurement')

    out = {
        'model': 'Qwen4-35B-A3B-STCQuant',
        'gpu': torch.cuda.get_device_name(0),
        'protocol': 'same-run bf16 reference; 271 teacher-forced tokens; 4 greedy prompts, 96 tokens',
        'select': SELECT.pattern,
        'seed_indices': 'seed = 42 + i, i in 0..255 from make_rht_signs(128, seed=42+i, device=cuda)',
        'reference': {
            'teacher_forced_tokens': sum(a.shape[0] for a in ref_tf),
            'nll_ref': nll_ref,
            'greedy': [tok.decode(g, skip_special_tokens=True) for g in ref_g],
        },
        'dense_int8_kl': dense_kl,
        'dense_int8_bytes_gb': dense_bytes,
        'configs': results,
    }
    path = os.path.join(root, 'benchmarks', 'results', 'seedsel_oracle_qwen4.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items()
                         if kk not in ('greedy', 'per_text')}
                      for k, v in results.items()}, indent=1), flush=True)


if __name__ == '__main__':
    main()
