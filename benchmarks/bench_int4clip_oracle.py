#!/usr/bin/env python3
"""Int4 clipping and calibration-scale variants for the Qwen4 dense decode linears.

Theory (STCQuant/Int4Clip.lean):
  int4_error_split       inside the clip |w-q| <= s/2; outside |w-q| = |w|-7s
  counterMSE_strict      the strict "optimal clip below absmax" claim is false in general
  rotated_weight_mse_eq  an orthonormal basis change preserves squared weight error

This script measures what the theory leaves open: for real Qwen4 per-128 groups, does the
MSE-optimal clip ratio, and a calibration-output-error scale refinement, beat absmax; and
does any variant meet the same-run dense-int8 quality gate. Variants, all with an fp16
scale and 128-weight groups:
  absmax    symmetric [-7,7], c = 1
  clip      symmetric [-7,7], c in a 0.50..1.00 grid minimizing group weight MSE
  clipout   symmetric [-7,7], same grid minimizing ||(W-Wq) X_g|| on calibration states
  zp4       asymmetric [0,15], fp16 scale plus a 4-bit zero point
  zp16      asymmetric [0,15], fp16 scale plus an fp16 zero point
Each is run plain and after the RHT-128 rotation used by DEAD_ENDS 35.

Protocol: same process, same-run bf16 reference, 271 teacher-forced tokens, four greedy
prompts at 96 tokens, dense int8 baseline, rotated absmax int4 control. Calibration uses
eight chat prompts (prefill plus eight greedy decode steps each); the four oracle texts and
the four greedy prompts are held out.

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_int4clip_oracle.py
"""
import json
import os
import re
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402

SELECT = re.compile(r'(^|\.)(lm_head|in_proj_\w+|q_proj|k_proj|v_proj|o_proj|out_proj)$'
                    r'|shared_expert\.(gate_proj|up_proj|down_proj)$')
GROUP = 128
LEVELS = 7
CLIP_GRID = [round(0.50 + 0.02 * i, 2) for i in range(26)]   # 0.50 .. 1.00
CH = 4096                                                     # row chunk for weight passes
CAL_DECODE = 8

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

CAL_PROMPTS = [
    "Summarize the main causes of the French Revolution in two sentences.",
    "Explain how a vaccine trains the immune system.",
    "What is the difference between TCP and UDP? Give one example of each.",
    "Describe the stages of the water cycle.",
    "Write a short paragraph about the life cycle of a star.",
    "Explain why the derivative of x^2 is 2x, step by step.",
    "Summarize a story about a lighthouse keeper who finds a damaged boat.",
    "Describe how a refrigerator moves heat from inside to outside.",
]

VARIANTS = [
    {'name': 'absmax_plain',  'family': 'sym', 'mode': 'absmax',  'rotate': False},
    {'name': 'absmax_rot',    'family': 'sym', 'mode': 'absmax',  'rotate': True},
    {'name': 'clip_plain',    'family': 'sym', 'mode': 'clip',    'rotate': False},
    {'name': 'clip_rot',      'family': 'sym', 'mode': 'clip',    'rotate': True},
    {'name': 'clipout_plain', 'family': 'sym', 'mode': 'clipout', 'rotate': False},
    {'name': 'clipout_rot',   'family': 'sym', 'mode': 'clipout', 'rotate': True},
    {'name': 'zp4_plain',     'family': 'asym', 'mode': 'zp4',    'rotate': False},
    {'name': 'zp4_rot',       'family': 'asym', 'mode': 'zp4',    'rotate': True},
    {'name': 'zp16_plain',    'family': 'asym', 'mode': 'zp16',   'rotate': False},
    {'name': 'zp16_rot',      'family': 'asym', 'mode': 'zp16',   'rotate': True},
]
VAR_BY_NAME = {v['name']: v for v in VARIANTS}
CLIP_T = torch.tensor(CLIP_GRID, dtype=torch.float32, device='cuda')


def kind_of(name):
    if 'lm_head' in name:
        return 'lm_head'
    if 'shared_expert' in name:
        return 'shared_expert'
    if 'in_proj_' in name:
        return 'in_proj'
    if re.search(r'\.(q_proj|k_proj|v_proj|o_proj)$', name):
        return 'qkvo'
    if re.search(r'\.out_proj$', name):
        return 'out_proj'
    return 'other'


def bits_per_weight(variant, K):
    if variant == 'bf16':
        return 16.0
    if variant == 'int8':
        return 8.0 + 32.0 / K
    v = VAR_BY_NAME[variant]
    if v['family'] == 'sym':
        return 4.0 + 16.0 / GROUP
    zp_bits = 4 if v['mode'] == 'zp4' else 16
    return 4.0 + (16.0 + zp_bits) / GROUP


def selected_modules(model):
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and SELECT.search(n) and 'visual' not in n]


def rht(x, inverse=False):
    from stcquant.conformal import apply_inverse_transform, apply_transform
    return (apply_inverse_transform if inverse else apply_transform)(x, rq.SIGNS)


@torch.no_grad()
def block_cov(X):
    T, K = X.shape
    G = K // GROUP
    Xg = X.reshape(T, G, GROUP)
    return torch.einsum('tgi,tgj->gij', Xg, Xg)


@torch.no_grad()
def build_plan(w, S, variant):
    """Per-row, per-group scale plan. sym: int8 clip-index; asym: (scale fp16, zero point)."""
    N, K = w.shape
    G = K // GROUP
    rot = variant['rotate']
    mode = variant['mode']
    if variant['family'] == 'sym':
        plan = torch.zeros((N, G), dtype=torch.int8, device=w.device)
        if mode == 'absmax':
            return plan
        for r0 in range(0, N, CH):
            wb = w[r0:r0 + CH].float().reshape(-1, G, GROUP)
            if rot:
                wb = rht(wb.reshape(-1, GROUP)).reshape(-1, G, GROUP)
            amax = wb.abs().amax(-1, keepdim=True).clamp_min(1e-12)
            errs = []
            for c in CLIP_GRID:
                s = (c * amax / LEVELS).half().float()
                d = wb - torch.round(wb / s).clamp(-LEVELS, LEVELS) * s
                if mode == 'clip':
                    err = (d * d).sum(-1)
                else:
                    dw = rht(d.reshape(-1, GROUP), inverse=True).reshape(-1, G, GROUP) if rot else d
                    dt = dw.transpose(0, 1)
                    err = (dt * torch.bmm(dt, S)).sum(-1).transpose(0, 1)
                errs.append(err)
            plan[r0:r0 + wb.shape[0]] = torch.stack(errs, -1).argmin(-1).to(torch.int8)
        return plan
    sp = torch.empty((N, G), dtype=torch.float16, device=w.device)
    zp_dtype = torch.int8 if mode == 'zp4' else torch.float16
    zp = torch.empty((N, G), dtype=zp_dtype, device=w.device)
    for r0 in range(0, N, CH):
        wb = w[r0:r0 + CH].float().reshape(-1, G, GROUP)
        if rot:
            wb = rht(wb.reshape(-1, GROUP)).reshape(-1, G, GROUP)
        lo = wb.amin(-1, keepdim=True)
        hi = wb.amax(-1, keepdim=True)
        s = ((hi - lo) / 15).half().float().clamp_min(1e-12)
        z = -lo / s
        sp[r0:r0 + wb.shape[0]] = s.squeeze(-1).half()
        if mode == 'zp4':
            zp[r0:r0 + wb.shape[0]] = torch.round(z).clamp(0, 15).squeeze(-1).to(torch.int8)
        else:
            zp[r0:r0 + wb.shape[0]] = z.half().squeeze(-1)
    return {'s': sp, 'zp': zp}


@torch.no_grad()
def quant_chunks(w, plan, variant):
    """Yield (row offset, weights-space quantized chunk in float32)."""
    N, K = w.shape
    G = K // GROUP
    rot = variant['rotate']
    mode = variant['mode']
    for r0 in range(0, N, CH):
        n = min(CH, N - r0)
        wb = w[r0:r0 + n].float().reshape(-1, G, GROUP)
        if rot:
            wb = rht(wb.reshape(-1, GROUP)).reshape(-1, G, GROUP)
        if variant['family'] == 'sym':
            amax = wb.abs().amax(-1, keepdim=True).clamp_min(1e-12)
            if mode == 'absmax':
                c = torch.ones((n, G, 1), device=w.device)
            else:
                c = CLIP_T[plan[r0:r0 + n].long()].unsqueeze(-1)
            s = (c * amax / LEVELS).half().float()
            q = torch.round(wb / s).clamp(-LEVELS, LEVELS) * s
        else:
            s = plan['s'][r0:r0 + n].float().unsqueeze(-1)
            zp = plan['zp'][r0:r0 + n].float().unsqueeze(-1)
            q = (torch.round(wb / s + zp).clamp(0, 15) - zp) * s
        if rot:
            q = rht(q.reshape(-1, GROUP), inverse=True)
        yield r0, q.reshape(n, K)


@torch.no_grad()
def quant_int8_chunks(w):
    N, K = w.shape
    for r0 in range(0, N, CH):
        n = min(CH, N - r0)
        wf = w[r0:r0 + n].float()
        s = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
        yield r0, torch.round(wf / s).clamp(-127, 127) * s


@torch.no_grad()
def capture_calibration(model, tok, device):
    from encoding_qwen4 import Qwen4ChatEncoder
    enc = Qwen4ChatEncoder(tok)
    mods = selected_modules(model)
    store = {n: [] for n, _ in mods}
    handles = []

    def make_hook(name):
        def hook(_mod, inp):
            x = inp[0]
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])
            store[name].append(x.detach().to(torch.bfloat16).cpu())
        return hook

    for n, m in mods:
        handles.append(m.register_forward_pre_hook(make_hook(n)))
    n_tok = 0
    try:
        for p in CAL_PROMPTS:
            ids = enc.to_tokens(enc.encode([{'role': 'user', 'content': p}],
                                           add_generation_prompt=True, enable_thinking=False))
            x = torch.tensor([ids], device=device)
            L = x.shape[1]
            cache, cur = rq._prefill_static(model, {'input_ids': x}, L, device, L + CAL_DECODE + 8)
            n_tok += L
            pos = L
            for _ in range(CAL_DECODE):
                out = model(torch.tensor([[cur]], device=device), cache=cache,
                            cache_position=torch.tensor([pos], device=device), use_cache=True)
                cur = int(out.logits[0, -1].argmax())
                pos += 1
                n_tok += 1
    finally:
        for h in handles:
            h.remove()
    cal = {n: torch.cat(parts, 0) for n, parts in store.items()}
    return cal, n_tok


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


def keyword_hits(text, keys):
    """Proxy for a correct greedy answer: any listed term is present."""
    t = text.lower()
    return any(k.lower() in t for k in keys)


def evaluate(ref_tf, ref_g, q_tf, q_g, tok):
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
    checked = 0
    for i, (p, a, b) in enumerate(zip(PROMPTS, ref_g, q_g)):
        div = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        ra = tok.decode(a, skip_special_tokens=True)
        qa = tok.decode(b, skip_special_tokens=True)
        ref_hit = keyword_hits(ra, CHECK_KEYS[i])
        checked += int(ref_hit)
        gen.append({'prompt': p, 'first_divergence': div,
                    'ref_hit': ref_hit, 'q_hit': keyword_hits(qa, CHECK_KEYS[i]),
                    'ref': ra, 'q': qa})
    return {
        'teacher_forced_tokens': ntok,
        'kl_mean': float(kl.mean()), 'kl_p99': float(kl.quantile(0.99)),
        'kl_max': float(kl.max()), 'top1_agreement': agree / ntok,
        'nll_ref': ref_nll / ntok, 'nll_q': q_nll / ntok,
        'greedy': gen, 'greedy_checked': checked,
    }


@torch.no_grad()
def offline_nmse(model, cal, variants):
    """Weight NMSE and exact calibration output NMSE per variant and module kind."""
    mods = selected_modules(model)
    stats = {v['name']: {} for v in variants}
    ref_by_kind = {}
    plans = {}
    for idx, (name, mod) in enumerate(mods):
        w = mod.weight.data
        k = kind_of(name)
        if k not in ref_by_kind:
            ref_by_kind[k] = {'w': 0.0, 'out': 0.0}
        wf = w.float()
        ref_w = float((wf * wf).sum())
        X = cal[name].to('cuda').float()
        ref_out = 0.0
        for r0 in range(0, w.shape[0], CH):
            y = wf[r0:r0 + CH] @ X.T
            ref_out += float((y * y).sum())
        ref_by_kind[k]['w'] += ref_w
        ref_by_kind[k]['out'] += ref_out
        S = block_cov(X)
        for v in variants:
            plan = build_plan(w, S, v)
            plans[(v['name'], name)] = plan
            err_w = err_out = 0.0
            for r0, q in quant_chunks(w, plan, v):
                d = q - wf[r0:r0 + q.shape[0]]
                err_w += float((d * d).sum())
                y = d @ X.T
                err_out += float((y * y).sum())
            st = stats[v['name']].setdefault(k, {'ew': 0.0, 'eo': 0.0})
            st['ew'] += err_w
            st['eo'] += err_out
        del X, S, wf
        if idx % 40 == 39:
            print(f"[nmse] module {idx + 1}/{len(mods)}", flush=True)
    out = {}
    for v in variants:
        by = {}
        ew = eo = rw = ro = 0.0
        for k, st in stats[v['name']].items():
            r = ref_by_kind[k]
            by[k] = {'nmse_weight': st['ew'] / r['w'], 'nmse_output': st['eo'] / r['out'],
                     'weights_g': sum(m.weight.numel() for n, m in mods if kind_of(n) == k) / 1e9}
            ew += st['ew']; eo += st['eo']; rw += r['w']; ro += r['out']
        out[v['name']] = {'bits_per_weight': bits_per_weight(v['name'], 2048),
                          'nmse_weight': ew / rw, 'nmse_output': eo / ro, 'by_kind': by}
    return out, plans, ref_by_kind


@torch.no_grad()
def apply_assignment(model, assign, plans, mods):
    dirty = []
    for name, mod in mods:
        a = assign[name]
        w = mod.weight.data
        if a == 'bf16':
            continue
        if a == 'int8':
            for r0, q in quant_int8_chunks(w):
                w[r0:r0 + q.shape[0]].copy_(q.to(torch.bfloat16))
        else:
            v = VAR_BY_NAME[a]
            plan = plans[(a, name)]
            for r0, q in quant_chunks(w, plan, v):
                w[r0:r0 + q.shape[0]].copy_(q.to(torch.bfloat16))
        dirty.append(name)
    return dirty


@torch.no_grad()
def restore(model, orig, dirty):
    mods = dict(selected_modules(model))
    for name in dirty:
        mods[name].weight.data.copy_(orig[name])
    return []


def run_bytes(assign, mods):
    nbits = 0.0
    for name, mod in mods:
        a = assign[name]
        K = mod.weight.shape[1]
        nbits += mod.weight.numel() * bits_per_weight(a, K)
        if a == 'int8':
            nbits += 32 * mod.weight.shape[0] - mod.weight.numel() * 32.0 / K
    return nbits / 8


def make_assign(scope, variant, mods, pass_kinds=None):
    d = {}
    for name, _ in mods:
        k = kind_of(name)
        if scope == 'all':
            d[name] = variant
        elif scope == 'nolmhead':
            d[name] = 'bf16' if k == 'lm_head' else variant
        elif scope == 'mixed':
            d[name] = variant if k in (pass_kinds or set()) else 'int8'
        elif scope == 'int8':
            d[name] = 'int8'
        elif scope == 'kind':
            d[name] = variant if k == pass_kinds else 'bf16'
        else:
            raise ValueError(scope)
    return d


def main():
    t_start = time.time()
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = True
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=device)
    from transformers import AutoTokenizer
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
    sys.path.insert(0, md)
    model = rq.load_model(md, device, vision=False).eval()
    mods = selected_modules(model)
    print(f"[load] {len(mods)} linears, {sum(m.weight.numel() for _, m in mods) / 1e9:.4f} G weights, "
          f"{torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
    orig = {n: m.weight.data.cpu().clone() for n, m in mods}

    ref_tf = teacher_forced(model, tok, device)
    ref_g = greedy(model, tok, device)
    print(f"[ref] teacher-forced and greedy done ({time.time() - t_start:.0f}s)", flush=True)

    cal, cal_tok = capture_calibration(model, tok, device)
    print(f"[cal] {cal_tok} tokens over {len(cal)} linears ({time.time() - t_start:.0f}s)", flush=True)

    nmse, plans, ref_by_kind = offline_nmse(model, cal, VARIANTS)
    print(f"[nmse] done ({time.time() - t_start:.0f}s)", flush=True)
    for v in VARIANTS:
        r = nmse[v['name']]
        print(f"  {v['name']:14s} w {r['nmse_weight']:.5f} out {r['nmse_output']:.5f}", flush=True)

    rank = sorted([v for v in VARIANTS if not v['name'].startswith('absmax')],
                  key=lambda v: nmse[v['name']]['nmse_output'])
    best = [v['name'] for v in rank[:2]]
    print(f"[pick] best two by calibration output NMSE: {best}", flush=True)
    for name in best:
        print(f"[nmse] {name} by kind:", flush=True)
        for k, st in nmse[name]['by_kind'].items():
            print(f"  {k:14s} w {st['nmse_weight']:.5f} out {st['nmse_output']:.5f} "
                  f"{st['weights_g']:.3f} G", flush=True)

    dense_kl = None
    results = {}
    plans_by_name = {v['name']: plans for v in VARIANTS}
    path = os.path.join(ROOT, 'benchmarks', 'results', 'int4clip_qwen4.json')
    total_g = sum(m.weight.numel() for _, m in mods) / 1e9
    record = {
        'model': 'Qwen4-35B-A3B-STCQuant',
        'gpu': torch.cuda.get_device_name(0),
        'protocol': 'same-run bf16 reference; 271 teacher-forced tokens; 4 greedy prompts, 96 tokens',
        'calibration': {'prompts': CAL_PROMPTS, 'tokens': cal_tok, 'decode_steps': CAL_DECODE,
                        'in_sample_nmse': True},
        'clip_grid': CLIP_GRID,
        'total_selected_weights_g': total_g,
        'bits_per_weight': {v['name']: bits_per_weight(v['name'], 2048) for v in VARIANTS},
        'nmse': nmse,
        'reference_weights_g': {k: sum(m.weight.numel() for n, m in mods if kind_of(n) == k) / 1e9
                                for k in ['lm_head', 'in_proj', 'qkvo', 'out_proj', 'shared_expert']},
        'best_two': best,
        'oracle': results,
        'dense_int8_kl': None,
        'dense_int8_nll': None,
        'dense_int8_bytes_gb': None,
        'best_pass': None,
        'gain_class_of_best_pass': None,
        'bytes_saved_per_token_of_best_pass': None,
        'implied_ms_of_best_pass': None,
        'needed_kernel': None,
        'measured': [
            'weight-space and exact calibration-output NMSE for every variant and module kind',
            'same-run dense int8 KL, top-1 and NLL on 271 teacher-forced tokens',
            'all-dense, no-lmhead and mixed-allocation oracle runs for the best two variants',
            'rotated absmax int4 control and dense int8 baseline in the same process',
            'greedy first divergence and keyword hits on four held-out raw prompts',
        ],
        'open': [
            'per-kind KL at most 0.025 is a heuristic gate; the mixed result is measured, not certified',
            'the clipout scale uses the per-group calibration quadratic, not a sequential Hessian update',
            'calibration output NMSE is in-sample; the oracle texts and greedy prompts are held out',
            'no int4 GEMV kernel was written or timed; ms is bytes at the measured 859 GB/s',
            'greedy keyword hits are a proxy; one reference prompt degenerates to dashes',
            'clip selection is not stored: the fp16 scale encodes c*absmax/7, so sym bytes stay 4.125',
        ],
        'theory': {
            'module': 'STCQuant/Int4Clip.lean',
            'int4_error_split': 'inside |w-q| <= s/2; outside |w-q| = |w|-7s',
            'counterMSE_strict': 'strict optimal-clip-below-absmax is false for a finite group',
            'rotated_weight_mse_eq': 'orthonormal rotation preserves squared weight error',
        },
    }

    def save():
        with open(path, 'w') as f:
            json.dump(record, f, indent=1)

    save()
    if os.environ.get('INT4CLIP_NMSE_ONLY'):
        print(f"[stop] NMSE only ({time.time() - t_start:.0f}s)", flush=True)
        return

    def run(tag, scope, variant, pass_kinds=None):
        nonlocal dense_kl
        assign = make_assign(scope, variant, mods, pass_kinds)
        t0 = time.time()
        dirty = apply_assignment(model, assign, plans_by_name.get(variant, plans), mods)
        q_tf = teacher_forced(model, tok, device)
        q_g = greedy(model, tok, device)
        restore(model, orig, dirty)
        m = evaluate(ref_tf, ref_g, q_tf, q_g, tok)
        m['bytes_gb'] = run_bytes(assign, mods) / 1e9
        m['scope'] = scope
        m['variant'] = variant
        m['pass_kinds'] = (sorted(pass_kinds) if isinstance(pass_kinds, (set, list, tuple))
                           else pass_kinds)
        if tag == 'dense_int8':
            dense_kl = m['kl_mean']
        results[tag] = m
        save()
        print(f"[oracle] {tag:28s} KL {m['kl_mean']:.4f} top1 {m['top1_agreement']:.3f} "
              f"NLL {m['nll_q']:.4f} bytes {m['bytes_gb']:.3f} GB "
              f"({time.time() - t0:.0f}s)", flush=True)
        return m

    # Same-run baselines.
    run('dense_int8', 'int8', 'int8')
    run('int4r_absmax', 'all', 'absmax_rot')

    # Best two variants: all-dense and without lm_head.
    for v in best:
        run(f'{v}_all', 'all', v)
        run(f'{v}_nolmhead', 'nolmhead', v)

    # Per-kind KL, used only to decide the mixed allocation.
    kinds = ['lm_head', 'in_proj', 'qkvo', 'out_proj', 'shared_expert']
    pass_by_variant = {}
    for v in best:
        per_kind = {}
        for k in kinds:
            m = run(f'{v}_kind_{k}', 'kind', v, pass_kinds=k)
            per_kind[k] = m['kl_mean']
        pass_by_variant[v] = {k for k, kl in per_kind.items() if kl <= 0.025}
        print(f"[mixed] {v} passing kinds: {sorted(pass_by_variant[v])}", flush=True)
        run(f'{v}_mixed', 'mixed', v, pass_kinds=pass_by_variant[v])

    # Bytes and gain for every run, and pass/fail against same-run dense int8.
    dense_bytes = results['dense_int8']['bytes_gb']
    nll_ref = results['dense_int8']['nll_ref']
    for tag, m in results.items():
        m['gain_gb'] = dense_bytes - m['bytes_gb']
        m['gain_ms'] = m['gain_gb'] / 859.0 * 1000
        m['bytes_saved_per_token'] = m['gain_gb'] * 1e9
        m['implied_ms'] = m['gain_ms']
        m['gain_class'] = ('large' if m['gain_ms'] >= 0.5 else
                           'medium' if m['gain_ms'] >= 0.2 else
                           'small' if m['gain_ms'] > 0 else 'none')
        m['kl_ok'] = m['kl_mean'] <= 1.5 * dense_kl if dense_kl else None
        m['nll_ok'] = (m['nll_q'] - nll_ref) <= 0.01
        m['greedy_ok'] = all(g['q_hit'] for g in m['greedy'] if g['ref_hit'])
        m['pass'] = bool(m['kl_ok'] and m['nll_ok'] and m['greedy_ok'])
        m['lossy'] = ('weights fake-quantized to bf16; activations and KV unchanged; '
                      'implied ms is bytes at 859 GB/s, not a kernel measurement')

    candidates = [t for t in results if t != 'dense_int8' and results[t]['pass']
                  and results[t]['scope'] in ('all', 'nolmhead', 'mixed')
                  and results[t]['gain_ms'] > 0]
    candidates.sort(key=lambda t: results[t]['gain_ms'], reverse=True)
    best_pass = candidates[0] if candidates else None

    def kernel_for(vname):
        v = VAR_BY_NAME[vname]
        family = ('symmetric int4' if v['family'] == 'sym' else
                  'asymmetric int4, 4-bit zero point' if v['mode'] == 'zp4' else
                  'asymmetric int4, fp16 zero point')
        rot = 'activation RHT-128' if v['rotate'] else 'no activation rotation'
        return f'dense GEMV, {family}, per-128 fp16 scale, {rot}'

    if best_pass:
        print(f"[pass] {best_pass}, gain {results[best_pass]['gain_ms']:.3f} ms", flush=True)
    else:
        print("[pass] none", flush=True)
    record['dense_int8_kl'] = dense_kl
    record['dense_int8_nll'] = results['dense_int8']['nll_q']
    record['dense_int8_bytes_gb'] = dense_bytes
    record['best_pass'] = best_pass
    if best_pass:
        bm = results[best_pass]
        record['gain_class_of_best_pass'] = bm['gain_class']
        record['bytes_saved_per_token_of_best_pass'] = bm['bytes_saved_per_token']
        record['implied_ms_of_best_pass'] = bm['gain_ms']
        record['needed_kernel'] = kernel_for(bm['variant'])
    save()

    print(f"[done] {path} ({time.time() - t_start:.0f}s)", flush=True)
    for tag in ['dense_int8', 'int4r_absmax', f'{best[0]}_all', f'{best[1]}_all',
                f'{best[0]}_mixed', f'{best[1]}_mixed']:
        if tag in results:
            m = results[tag]
            print(f"  {tag:28s} KL {m['kl_mean']:.4f} p99 {m['kl_p99']:.4f} "
                  f"top1 {m['top1_agreement']:.3f} dNLL {m['nll_q'] - m['nll_ref']:+.4f} "
                  f"pass {m['pass']} gain {m['gain_ms']:.3f} ms {m['gain_class']}", flush=True)


if __name__ == '__main__':
    main()
