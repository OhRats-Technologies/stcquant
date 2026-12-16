#!/usr/bin/env python3
"""Mixed int4/int8 row allocation oracle on the Qwen4 dense decode linears.

Theory: STCQuant/MixAlloc.lean.  Rows of every dense decode linear are ranked by a
calibration marginal-loss estimate and assigned to int4 (clipout, RHT-128, fp16
per-128 scale, 4.125 bw) or int8 (per-row fp32 scale, 8 + 32/K bw).  Two estimators:
  energy : E_t[(e_u^T x_t)^2] difference int4 - int8 (output-error energy), with
           token-frequency weighting for lm_head rows;
  fisher : the same output error energy weighted by the diagonal Fisher of the
           next-token loss, E_t[(dL/dy_u)^2], captured by bench_mixalloc_grads.py.
Calibration sequences are disjoint from the four oracle texts and four greedy prompts.
Budgets put 25%, 50% or 75% of all dense rows on int4.  Same-run bf16 reference and
dense int8 control are evaluated in the same process.

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_mixalloc_oracle.py
"""
import gc
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402

SELECT = re.compile(r'(^|\.)(lm_head|in_proj_\w+|q_proj|k_proj|v_proj|o_proj|out_proj)$'
                    r'|shared_expert\.(gate_proj|up_proj|down_proj)$')
GROUP = 128
LEVELS = 7
LEVELS6 = 31
INT4_BPW = 4.125
INT6_BPW = 6.125
CLIP_GRID = [round(0.50 + 0.02 * i, 2) for i in range(26)]
CH = 4096
BUDGETS = [0.25, 0.50, 0.75]
BUDGETS_3L_GB = [1.44, 1.40, 1.36, 1.32, 1.28, 1.24, 1.20]
ESTIMATORS = ['energy', 'fisher']
GBPS = 859.0

CAL_IDS_PATH = os.path.join(ROOT, 'benchmarks', 'results', 'mixalloc_cal_ids_qwen4.pt')
GRADS_PATH = os.path.join(ROOT, 'benchmarks', 'results', 'mixalloc_grads_qwen4.pt')
OUT_PATH = os.path.join(ROOT, 'benchmarks', 'results', 'mixalloc_qwen4.json')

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

VARIANT = {'name': 'clipout_rot', 'family': 'sym', 'mode': 'clipout', 'rotate': True}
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
    """Per-row, per-group clip-index plan for symmetric int4 clipout."""
    N, K = w.shape
    G = K // GROUP
    rot = variant['rotate']
    mode = variant['mode']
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


@torch.no_grad()
def quant_chunks(w, plan, variant):
    N, K = w.shape
    G = K // GROUP
    rot = variant['rotate']
    mode = variant['mode']
    for r0 in range(0, N, CH):
        n = min(CH, N - r0)
        wb = w[r0:r0 + n].float().reshape(-1, G, GROUP)
        if rot:
            wb = rht(wb.reshape(-1, GROUP)).reshape(-1, G, GROUP)
        amax = wb.abs().amax(-1, keepdim=True).clamp_min(1e-12)
        if mode == 'absmax':
            c = torch.ones((n, G, 1), device=w.device)
        else:
            c = CLIP_T[plan[r0:r0 + n].long()].unsqueeze(-1)
        s = (c * amax / LEVELS).half().float()
        q = torch.round(wb / s).clamp(-LEVELS, LEVELS) * s
        if rot:
            q = rht(q.reshape(-1, GROUP), inverse=True)
        yield r0, q.reshape(n, K)


@torch.no_grad()
def capture_calibration(model, ids_list, device):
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
        for ids in ids_list:
            x = ids.to(device).unsqueeze(0)
            n = x.shape[1]
            cache = rq._make_static_cache(model, device, n + 8)
            model(x, cache=cache, cache_position=torch.arange(n, device=device),
                  use_cache=True)
            n_tok += n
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
def build_quantized_sets(model, cal, mods, device):
    """Build int4 clipout, int6 RHT-128 absmax and energies/scores for both estimators."""
    grads = torch.load(GRADS_PATH, map_location='cpu', weights_only=False)
    fisher_src = grads['fisher']
    # lm_head rows are weighted by target-token frequency relative to a uniform row:
    # V * count_u / N_tokens has mean 1 over the vocabulary, matching the unit weight of
    # a hidden-linear output row.  A 1e-6 count tie-break orders unseen rows by distortion.
    lm_counts = grads['lm_head_token_counts'].double()
    lm_ncal = float(grads['calibration_tokens'])
    lm_freq = ((lm_counts + 1e-6) / lm_ncal).float()

    def grad_key(name):
        if name.startswith('model.'):
            return 'model.language_model.' + name[len('model.'):]
        return name

    orig = {n: m.weight.data.cpu().clone() for n, m in mods}
    q4 = {}
    q6 = {}
    scores = {est: {} for est in ESTIMATORS}
    loss6 = {est: {} for est in ESTIMATORS}
    diagon = {}
    counts = {}
    negative_delta = {'int4': 0, 'int6': 0}
    for idx, (name, mod) in enumerate(mods):
        t0 = time.time()
        w = mod.weight.data
        N, K = w.shape
        G = K // GROUP
        X = cal[name].to(device).float()
        T = X.shape[0]
        XT = X.T.contiguous()
        S = block_cov(X)
        plan = build_plan(w, S, VARIANT)
        q4_cpu = torch.empty((N, K), dtype=torch.bfloat16, device='cpu')
        q6_cpu = torch.empty((N, K), dtype=torch.bfloat16, device='cpu')
        d4 = torch.empty(N, dtype=torch.float32, device='cpu')
        d6 = torch.empty(N, dtype=torch.float32, device='cpu')
        d8 = torch.empty(N, dtype=torch.float32, device='cpu')
        for r0 in range(0, N, CH):
            rn = min(CH, N - r0)
            wf = w[r0:r0 + rn].float()
            wb = wf.reshape(-1, GROUP)
            wb = rht(wb).reshape(rn, G, GROUP)
            amax = wb.abs().amax(-1, keepdim=True).clamp_min(1e-12)
            # int4 clipout plan
            c = CLIP_T[plan[r0:r0 + rn].long()].unsqueeze(-1)
            s4 = (c * amax / LEVELS).half().float()
            q4b = torch.round(wb / s4).clamp(-LEVELS, LEVELS) * s4
            q4f = rht(q4b.reshape(-1, GROUP), inverse=True).reshape(rn, K)
            q4_cpu[r0:r0 + rn].copy_(q4f.to(torch.bfloat16).cpu())
            # int6 RHT-128 absmax, fp16 scale per 128
            s6 = (amax / float(LEVELS6)).half().float()
            q6b = torch.round(wb / s6).clamp(-LEVELS6, LEVELS6) * s6
            q6f = rht(q6b.reshape(-1, GROUP), inverse=True).reshape(rn, K)
            q6_cpu[r0:r0 + rn].copy_(q6f.to(torch.bfloat16).cpu())
            # int8 per-row fp32 scale
            s8 = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            q8f = torch.round(wf / s8).clamp(-127, 127) * s8
            y4 = (q4f - wf) @ XT
            y6 = (q6f - wf) @ XT
            y8 = (q8f - wf) @ XT
            d4[r0:r0 + rn] = (y4 * y4).sum(1).cpu() / T
            d6[r0:r0 + rn] = (y6 * y6).sum(1).cpu() / T
            d8[r0:r0 + rn] = (y8 * y8).sum(1).cpu() / T
        q4[name] = q4_cpu
        q6[name] = q6_cpu
        delta4 = (d4 - d8).double()
        delta6 = (d6 - d8).double()
        negative_delta['int4'] += int((delta4 < 0).sum())
        negative_delta['int6'] += int((delta6 < 0).sum())
        l4 = delta4.clamp_min(0.0)
        l6v = delta6.clamp_min(0.0)
        if name == 'lm_head':
            if lm_freq.numel() != N:
                raise RuntimeError(f'lm_head frequency shape {lm_freq.shape} != {N}')
            fac = lm_freq.double() * float(N)
            counts['lm_head_zero_freq_rows'] = int((lm_freq == 0).sum())
            counts['lm_head_freq_channels'] = int((lm_freq > 0).sum())
        else:
            fac = None
        gname = grad_key(name)
        if gname not in fisher_src:
            raise RuntimeError(f'missing Fisher row stats for {gname} (have {len(fisher_src)} keys)')
        frows = fisher_src[gname].double()
        if frows.numel() != N:
            raise RuntimeError(f'fisher shape for {gname}: {frows.shape} != {N}')
        diagon[name] = frows.float()
        if fac is not None:
            l4e = l4 * fac
            l6e = l6v * fac
        else:
            l4e = l4
            l6e = l6v
        scores['energy'][name] = l4e.float()
        loss6['energy'][name] = l6e.float()
        scores['fisher'][name] = (l4 * frows).float()
        loss6['fisher'][name] = (l6v * frows).float()
        if idx % 20 == 0 or idx == len(mods) - 1:
            print(f"[plan] {idx+1}/{len(mods)} {name} N={N} K={K} "
                  f"{time.time()-t0:.1f}s", flush=True)
        del X, XT, S, plan, d4, d6, d8, delta4, delta6, l4, l6v
        torch.cuda.empty_cache()
    return orig, q4, q6, scores, loss6, diagon, negative_delta, grads

def concentration(scores_by_mod, mods):
    all_scores = torch.cat([scores_by_mod[n].double().clamp_min(0) for n, _ in mods])
    k = max(1, int(math.ceil(0.10 * all_scores.numel())))
    top = torch.topk(all_scores, k).values.sum()
    total = all_scores.sum()
    by_kind = {}
    for kind in sorted({kind_of(n) for n, _ in mods}):
        vals = torch.cat([scores_by_mod[n].double().clamp_min(0)
                          for n, _ in mods if kind_of(n) == kind])
        kk = max(1, int(math.ceil(0.10 * vals.numel())))
        tt = torch.topk(vals, kk).values.sum()
        tot = vals.sum()
        by_kind[kind] = {
            'rows': int(vals.numel()),
            'top10_share': float(tt / tot) if float(tot) > 0 else 0.0,
            'sum': float(tot),
        }
    return {
        'rows': int(all_scores.numel()),
        'top10_share': float(top / total) if float(total) > 0 else 0.0,
        'sum': float(total),
        'by_kind': by_kind,
    }


def row_offsets(mods):
    off = {}
    cur = 0
    for name, mod in mods:
        N = mod.weight.shape[0]
        off[name] = (cur, cur + N, N)
        cur += N
    return off, cur


def assignment_masks(scores_by_mod, mods, frac):
    off, total = row_offsets(mods)
    scores = torch.cat([scores_by_mod[n].float() for n, _ in mods])
    k = int(round(frac * total))
    if k <= 0:
        order = torch.empty(0, dtype=torch.long)
    elif k >= total:
        order = torch.arange(total, dtype=torch.long)
    else:
        order = torch.argsort(scores, stable=True)[:k]
    sel = torch.zeros(total, dtype=torch.bool)
    if order.numel():
        sel[order] = True
    masks = {}
    for name, _ in mods:
        lo, hi, _ = off[name]
        masks[name] = sel[lo:hi].clone()
    pred_loss = float(scores[sel].double().sum()) if sel.any() else 0.0
    return masks, k, total, pred_loss


def levels_from_masks(masks, mods):
    """Map two-level boolean int4 mask to levels: 0 int8, 2 int4."""
    return {name: (masks[name].to(torch.uint8) * 2) for name, _ in mods}


def build_hull_segments(loss6_by_mod, loss4_by_mod, mods):
    """Lower convex hull of per-row (savings, estimated loss) points.

    Baseline is int8 at (0, 0); int6 saves w6 = b8-b6 bytes, int4 saves w4 = b8-b4.
    The middle point is on the lower hull iff l6/w6 < (l4-l6)/(w4-w6), i.e.
    l6*w4 < l4*w6.  Otherwise int6 is dominated and the row has one segment int8->int4.
    The returned segments are sorted by marginal loss per saved byte.
    """
    off, total = row_offsets(mods)
    w6_list, w4_list, l6_list, l4_list = [], [], [], []
    for name, mod in mods:
        N, K = mod.weight.shape
        b8 = K + 4.0
        b6 = K * INT6_BPW / 8.0
        b4 = K * INT4_BPW / 8.0
        w6_list.append(torch.full((N,), b8 - b6, dtype=torch.float64))
        w4_list.append(torch.full((N,), b8 - b4, dtype=torch.float64))
        l6_list.append(loss6_by_mod[name].double().clamp_min(0.0))
        l4_list.append(loss4_by_mod[name].double().clamp_min(0.0))
    w6 = torch.cat(w6_list)
    w4 = torch.cat(w4_list)
    l6 = torch.cat(l6_list)
    l4 = torch.cat(l4_list)
    keep6 = l6 * w4 < l4 * w6
    gid_all = torch.arange(total, dtype=torch.int64)
    seg0_saving = torch.where(keep6, w6, w4)
    seg0_loss = torch.where(keep6, l6, l4)
    seg0_to = torch.where(keep6, torch.ones(total, dtype=torch.uint8),
                          torch.full((total,), 2, dtype=torch.uint8))
    seg0_order = torch.zeros(total, dtype=torch.int64)
    idx_keep = torch.nonzero(keep6, as_tuple=False).squeeze(1)
    seg1_saving = (w4 - w6)[idx_keep]
    seg1_loss = (l4 - l6)[idx_keep]
    seg1_gid = idx_keep
    seg1_to = torch.full((idx_keep.numel(),), 2, dtype=torch.uint8)
    seg1_order = torch.ones(idx_keep.numel(), dtype=torch.int64)
    saving = torch.cat([seg0_saving, seg1_saving])
    loss = torch.cat([seg0_loss, seg1_loss])
    gid = torch.cat([gid_all, seg1_gid])
    to = torch.cat([seg0_to, seg1_to])
    order = torch.cat([seg0_order, seg1_order])
    mask = saving > 0
    saving = saving[mask]
    loss = loss[mask]
    gid = gid[mask]
    to = to[mask]
    order = order[mask]
    ratio = loss / saving.clamp_min(1e-30)
    idx = np.lexsort((order.numpy(), gid.numpy(), ratio.numpy()))
    return {
        'saving': saving.numpy()[idx],
        'loss': loss.numpy()[idx],
        'gid': gid.numpy()[idx],
        'to': to.numpy()[idx],
        'total_rows': total,
        'off': off,
        'n_segments': int(saving.numel()),
        'n_keep_int6_rows': int(keep6.sum()),
    }


def assignment_three_level(seg_data, mods, target_savings_bytes):
    """Integer greedy prefix of sorted hull segments to meet a byte-saving target."""
    saving = seg_data['saving']
    loss = seg_data['loss']
    gid = seg_data['gid']
    to = seg_data['to']
    total = seg_data['total_rows']
    cum = np.cumsum(saving)
    k = int(np.searchsorted(cum, target_savings_bytes, side='left'))
    if k >= saving.shape[0]:
        k = saving.shape[0] - 1
    k = max(-1, k)
    taken = k + 1
    if taken <= 0:
        levels_global = torch.zeros(total, dtype=torch.uint8)
        pred_loss = 0.0
        actual_saving = 0.0
    else:
        gid_t = torch.from_numpy(gid[:taken]).long()
        to_t = torch.from_numpy(to[:taken]).long()
        lv = torch.zeros(total, dtype=torch.int64)
        lv.scatter_reduce_(0, gid_t, to_t, reduce='amax', include_self=True)
        levels_global = lv.to(torch.uint8)
        pred_loss = float(loss[:taken].astype(np.float64).sum())
        actual_saving = float(saving[:taken].astype(np.float64).sum())
    off = seg_data['off']
    levels = {}
    for name, _ in mods:
        lo, hi, _ = off[name]
        levels[name] = levels_global[lo:hi].clone()
    return levels, taken, pred_loss, actual_saving


@torch.no_grad()
def apply_assignment(model, orig, q4, q6, levels, mods, device):
    for name, mod in mods:
        w_dst = mod.weight.data
        N, K = w_dst.shape
        o = orig[name]
        lv_levels = None if levels is None else levels[name]
        Q4 = q4[name]
        Q6 = q6[name]
        for r0 in range(0, N, CH):
            rn = min(CH, N - r0)
            wf = o[r0:r0 + rn].to(device).float()
            s = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            q = torch.round(wf / s).clamp(-127, 127) * s
            if lv_levels is not None:
                lv = lv_levels[r0:r0 + rn].to(device)
                if bool((lv == 1).any()):
                    q6b = Q6[r0:r0 + rn].to(device).float()
                    q = torch.where((lv == 1)[:, None], q6b, q)
                if bool((lv == 2).any()):
                    q4b = Q4[r0:r0 + rn].to(device).float()
                    q = torch.where((lv == 2)[:, None], q4b, q)
            w_dst[r0:r0 + rn].copy_(q.to(torch.bfloat16))
    torch.cuda.empty_cache()


@torch.no_grad()
def restore(model, orig, mods, device):
    for name, mod in mods:
        mod.weight.data.copy_(orig[name].to(device))
    torch.cuda.empty_cache()


def account_bytes(mods, levels):
    int4_payload = int4_scale = int6_payload = int6_scale = 0.0
    int8_payload = int8_scale = 0.0
    bitmask_bytes = explicit_map_bytes = 0.0
    n4_total = n6_total = n8_total = n_total = 0
    by_kind = {}
    for name, mod in mods:
        N, K = mod.weight.shape
        if levels is None:
            n4 = n6 = 0
            n8 = N
            present = 1
        else:
            lv = levels[name]
            n4 = int((lv == 2).sum())
            n6 = int((lv == 1).sum())
            n8 = N - n4 - n6
            present = (1 if n4 else 0) + (1 if n6 else 0) + (1 if n8 else 0)
        p4 = n4 * K * 4.0 / 8.0
        s4 = n4 * (K // GROUP) * 2.0
        p6 = n6 * K * 6.0 / 8.0
        s6 = n6 * (K // GROUP) * 2.0
        p8 = n8 * K * 1.0
        s8 = n8 * 4.0
        int4_payload += p4
        int4_scale += s4
        int6_payload += p6
        int6_scale += s6
        int8_payload += p8
        int8_scale += s8
        if present > 1:
            bits = 1 if present == 2 else 2
            bitmask_bytes += math.ceil(N * bits / 8.0)
            explicit_map_bytes += 4.0 * N
        n4_total += n4
        n6_total += n6
        n8_total += n8
        n_total += N
        k = kind_of(name)
        st = by_kind.setdefault(k, {'rows': 0, 'rows_int4': 0, 'rows_int6': 0,
                                    'rows_int8': 0, 'bytes': 0.0})
        st['rows'] += N
        st['rows_int4'] += n4
        st['rows_int6'] += n6
        st['rows_int8'] += n8
        st['bytes'] += p4 + s4 + p6 + s6 + p8 + s8
    weights = (int4_payload + int4_scale + int6_payload + int6_scale +
               int8_payload + int8_scale)
    total_compact = weights + bitmask_bytes
    total_explicit = weights + explicit_map_bytes
    return {
        'rows_total': n_total,
        'rows_int4': n4_total,
        'rows_int6': n6_total,
        'rows_int8': n8_total,
        'row_fraction_int4': (n4_total / n_total) if n_total else 0.0,
        'row_fraction_int6': (n6_total / n_total) if n_total else 0.0,
        'int4_payload_bytes': int4_payload,
        'int4_scale_bytes': int4_scale,
        'int6_payload_bytes': int6_payload,
        'int6_scale_bytes': int6_scale,
        'int8_payload_bytes': int8_payload,
        'int8_scale_bytes': int8_scale,
        'weights_gb': weights / 1e9,
        'index_map_bitmask_bytes': bitmask_bytes,
        'index_map_compact_bytes': bitmask_bytes,
        'index_map_uint32_bytes': explicit_map_bytes,
        'bytes_gb': total_compact / 1e9,
        'bytes_gb_explicit_index': total_explicit / 1e9,
        'by_kind': by_kind,
    }


def rank_order(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0] * len(vals)
    for pos, i in enumerate(order):
        ranks[i] = pos + 1
    return ranks


def spearman(a, b):
    ra, rb = rank_order(a), rank_order(b)
    n = len(a)
    if n < 2:
        return 1.0
    d2 = sum((x - y) ** 2 for x, y in zip(ra, rb))
    return 1.0 - 6.0 * d2 / (n * (n * n - 1))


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
    total_weights = sum(m.weight.numel() for _, m in mods) / 1e9
    print(f"[load] {len(mods)} linears, {total_weights:.4f} G weights, "
          f"{torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    cal_obj = torch.load(CAL_IDS_PATH, map_location='cpu', weights_only=False)
    ids_list = cal_obj['ids']
    print(f"[cal] {len(ids_list)} sequences, {sum(x.numel() for x in ids_list)} tokens", flush=True)

    ref_tf = teacher_forced(model, tok, device)
    ref_g = greedy(model, tok, device)
    print(f"[ref] teacher-forced and greedy done ({time.time() - t_start:.0f}s)", flush=True)

    cal, cal_tok = capture_calibration(model, ids_list, device)
    print(f"[cal] activations captured: {cal_tok} tokens ({time.time() - t_start:.0f}s)", flush=True)

    orig, q4, q6, scores, loss6, diagon, negative_delta, grads = build_quantized_sets(
        model, cal, mods, device)
    print(f"[plan] plans and scores done ({time.time() - t_start:.0f}s)", flush=True)
    del cal
    gc.collect()

    conc = {est: concentration(scores[est], mods) for est in ESTIMATORS}
    for est in ESTIMATORS:
        print(f"[conc] {est}: top10 {conc[est]['top10_share']:.4f} "
              f"by_kind { {k: round(v['top10_share'], 3) for k, v in conc[est]['by_kind'].items()} }",
              flush=True)
    print(f"[delta] negative delta rows: {negative_delta}, lm_head target tokens: "
          f"{int(grads['lm_head_token_counts'].gt(0).sum())} rows", flush=True)

    dense_stats = account_bytes(mods, None)
    dense_bytes = dense_stats['bytes_gb']
    results = {}
    budget_selection = {est: {} for est in ESTIMATORS}
    path = OUT_PATH

    record = {
        'model': 'Qwen4-35B-A3B-STCQuant',
        'gpu': torch.cuda.get_device_name(0),
        'protocol': ('same-run bf16 reference; 271 teacher-forced tokens; 4 greedy prompts, '
                     '96 tokens; calibration texts disjoint from oracle texts'),
        'calibration': {
            'texts': cal_obj['texts'],
            'sequences': len(ids_list),
            'tokens': cal_tok,
            'source': 'benchmarks/results/mixalloc_cal_ids_qwen4.pt',
            'gradient_reference': grads.get('gradient_reference'),
            'fisher_tokens': grads.get('calibration_tokens'),
        },
        'clip_grid': CLIP_GRID,
        'variant': VARIANT,
        'levels': {'int4': 'clipout_rot, RHT-128, fp16 scale per 128, 4.125 bw',
                   'int6': 'absmax_rot, RHT-128, fp16 scale per 128, 6.125 bw',
                   'int8': 'per-row fp32 scale, 8 + 32/K bw'},
        'total_selected_weights_g': total_weights,
        'budgets_row_fraction': BUDGETS,
        'budgets_3level_target_gb': BUDGETS_3L_GB,
        'estimators': {
            'energy': ('E_t[(e_u^4^T x_t)^2 - (e_u^8^T x_t)^2], with lm_head rows weighted by '
                       'V * target-token frequency (mean 1 over the vocabulary)'),
            'fisher': ('diagonal Fisher E_t[(dL/dy_u)^2] from the next-token loss times the '
                       'same output-error energy difference; lm_head gradient already includes '
                       'target-token frequency'),
            'unit': 'row (output channel)',
        },
        'concentration': conc,
        'negative_delta_rows': negative_delta,
        'dense_int8_accounting': dense_stats,
        'oracle': results,
        'dense_int8_kl': None,
        'dense_int8_nll': None,
        'dense_int8_bytes_gb': dense_bytes,
        'dense_int6': None,
        'best_pass': None,
        'largest_budget_pass': None,
        'largest_saving_pass': None,
        'gain_class_of_best_pass': None,
        'bytes_saved_per_token_of_best_pass': None,
        'implied_ms_of_best_pass': None,
        'surrogate_validity': None,
        'consumer_sketch': {
            'layout': ('each matrix is split into contiguous int4, int6 and int8 row blocks, '
                       'preserving original relative row order inside each block; scales are '
                       'per-128 fp16 for int4/int6 and per-row fp32 for int8'),
            'permutation': ('the output permutation can be folded into the next linear columns '
                            'offline; where not folded, the inverse map scatters the blocks back '
                            'to the original row order'),
            'index_map': ('a compact block-label map per mixed matrix suffices (1 bit per row '
                          'for two modes, 2 bits per row for three modes) because relative order '
                          'is preserved inside each block: destination positions are prefix '
                          'counts of labels; explicit uint32 map is N*4 bytes'),
            'lm_head_argmax': ('the winning concatenated row is mapped to its token id by '
                               'selecting the corresponding k-th label; no full permutation '
                               'needs to be read'),
            'lean_theorem': 'STCQuant.MixAlloc.row_split_gemv (reuses DecodeFusion.stacked_gemv)',
            'byte_formulas': {
                'int4_row_bytes': 'K*4.125/8 = K/2 + K/64 for K divisible by 128 (fp16 scale per 128)',
                'int6_row_bytes': 'K*6.125/8 = 3K/4 + K/64 for K divisible by 128 (fp16 scale per 128)',
                'int8_row_bytes': 'K + 4 (per-row fp32 scale)',
                'compact_index_map_bytes': 'ceil(N*bits/8), bits=1 for two modes, 2 for three',
                'explicit_index_map_bytes': '4*N per mixed matrix',
            },
        },
        'theory': {
            'module': 'STCQuant/MixAlloc.lean',
            'hypothesis': ('second-order KL is 1/2 e^T F e and becomes additive over row units '
                           'only if cross-unit Fisher terms vanish; all allocation theorems are '
                           'conditional on the sum_u s_u D_u(b_u) surrogate'),
            'equal_savings': 'prefix_min_sum / equal_savings_optimal / exchange_step',
            'unequal_costs': ('fractional_greedy_optimal; integer_opt_le_lp_add_max: '
                              'OPT_int <= OPT_LP + (1-f) d_j <= OPT_LP + max_i d_i'),
            'robustness': ('robust_equal_savings: incremental loss <= r^2 times optimal when '
                           '1/r <= shat/s <= r; waterfill_regret_le_r_sq reuses '
                           'WeightMisspecification'),
            'multiple_choice': ('supporting_line_optimal and supporting_line_support_on_hull: '
                                'LP uses the exposed lower convex hull of each unit\'s '
                                '(bytes,loss) points; multichoice_rounding_gap: integer '
                                'optimum within one hull-edge loss; multichoice_robust_loss: '
                                'total loss <= r^2 times optimal for any finite mode set; '
                                'fractional_greedy_optimal applies to sorted hull segments'),
        },
        'measured': [
            'two per-row sensitivity estimators on disjoint calibration sequences',
            'top-10% sensitivity concentration overall and by module kind',
            'same-run dense int8 and dense int6 controls, bf16 reference, mixed int4/int8 '
            'oracle runs at 25%, 50% and 75% dense rows on int4, and three-level '
            '{int4,int6,int8} lower-hull-segment runs below int6 bytes for both estimators',
            'KL, p99/max KL, top-1, NLL, greedy first divergence and keyword hits at each point',
            'surrogate predicted incremental loss versus measured KL budget ordering',
            'exact byte accounting including scales and compact/explicit index maps',
        ],
        'open': [
            'fake-quantized weights; activations and KV unchanged',
            'no mixed int4/int8 GEMV kernel was written or timed; ms is bytes at 859 GB/s',
            'greedy keyword hits are the gate proxy used in bench_int4clip_oracle.py',
            'Fisher output gradients come from streamed matching BF16 reference layers with '
            'selected dense linears overwritten by the exact STCQuant tensors',
            'the surrogate is conditional and does not certify out-of-calibration KL',
        ],
    }

    def save():
        with open(path, 'w') as f:
            json.dump(record, f, indent=1)

    save()

    def run(tag, levels, estimator, frac, pred_loss, ntotal, extra=None):
        assign_stats = account_bytes(mods, levels)
        t0 = time.time()
        apply_assignment(model, orig, q4, q6, levels, mods, device)
        q_tf = teacher_forced(model, tok, device)
        q_g = greedy(model, tok, device)
        restore(model, orig, mods, device)
        m = evaluate(ref_tf, ref_g, q_tf, q_g, tok)
        m['bytes_gb'] = assign_stats['bytes_gb']
        m['bytes_gb_explicit_index'] = assign_stats['bytes_gb_explicit_index']
        m['weights_gb'] = assign_stats['weights_gb']
        m['index_map_bitmask_bytes'] = assign_stats['index_map_bitmask_bytes']
        m['index_map_compact_bytes'] = assign_stats['index_map_compact_bytes']
        m['index_map_uint32_bytes'] = assign_stats['index_map_uint32_bytes']
        m['accounting'] = assign_stats
        m['estimator'] = estimator
        m['budget_row_fraction'] = frac
        m['rows_int4'] = assign_stats['rows_int4']
        m['rows_int6'] = assign_stats['rows_int6']
        m['rows_int8'] = assign_stats['rows_int8']
        m['rows_total'] = ntotal
        m['actual_row_fraction'] = assign_stats['row_fraction_int4']
        m['predicted_incremental_loss'] = pred_loss
        if extra:
            m.update(extra)
        results[tag] = m
        save()
        print(f"[oracle] {tag:22s} KL {m['kl_mean']:.4f} top1 {m['top1_agreement']:.3f} "
              f"dNLL {m['nll_q'] - m['nll_ref']:+.4f} bytes {m['bytes_gb']:.3f} GB "
              f"rows 4/6/8 {m['rows_int4'] // 1000}k/{m['rows_int6'] // 1000}k/"
              f"{m['rows_int8'] // 1000}k ({time.time() - t0:.0f}s)", flush=True)
        return m

    dense = run('dense_int8', None, 'control', 0.0, 0.0, dense_stats['rows_total'])
    dense_kl = dense['kl_mean']
    dense_nll_ref = dense['nll_ref']
    dense_nll_q = dense['nll_q']

    levels_int6 = {name: torch.ones(mod.weight.shape[0], dtype=torch.uint8)
                   for name, mod in mods}
    dense6 = run('dense_int6', levels_int6, 'control_int6', 0.0, 0.0,
                 dense_stats['rows_total'], {'budget_kind': 'dense_control'})
    del levels_int6
    selection_3l = {est: [] for est in ESTIMATORS}

    for est in ESTIMATORS:
        for frac in BUDGETS:
            masks, n4, ntotal, pred_loss = assignment_masks(scores[est], mods, frac)
            levels = levels_from_masks(masks, mods)
            tag = f'{est}_{int(round(frac * 100))}'
            m = run(tag, levels, est, frac, pred_loss, ntotal,
                    {'budget_kind': 'two_level_row_fraction'})
            budget_selection[est][frac] = {
                'tag': tag, 'predicted_incremental_loss': pred_loss,
                'measured_kl': m['kl_mean'], 'kl_delta_vs_dense_int8': m['kl_mean'] - dense_kl,
            }
            del masks, levels

    # Three-level lower-hull segments, targeting total bytes below dense int6 (1.468 GB).
    for est in ESTIMATORS:
        seg_data = build_hull_segments(loss6[est], scores[est], mods)
        print(f"[hull] {est}: {seg_data['n_segments']} segments, "
              f"{seg_data['n_keep_int6_rows']} rows keep int6", flush=True)
        for B in BUDGETS_3L_GB:
            # Add a small compact-index-map allowance so reported total bytes stay <= target.
            pad_bytes = 0.5 * seg_data['total_rows']
            target_savings = dense_bytes * 1e9 - B * 1e9 + pad_bytes
            levels, taken, pred_loss, actual_saving = assignment_three_level(
                seg_data, mods, target_savings)
            tag = f'{est}_3lvl_{int(round(B * 1000)):04d}'
            m = run(tag, levels, est, 0.0, pred_loss, seg_data['total_rows'], {
                'budget_kind': 'three_level_hull_bytes',
                'target_bytes_gb': B,
                'hull_segments_taken': taken,
                'hull_segments_total': seg_data['n_segments'],
                'hull_target_saving_bytes': target_savings,
                'hull_actual_saving_bytes': actual_saving,
            })
            selection_3l[est].append({
                'tag': tag, 'target_bytes_gb': B, 'actual_bytes_gb': m['bytes_gb'],
                'predicted_incremental_loss': pred_loss, 'measured_kl': m['kl_mean'],
                'hull_segments_taken': taken,
            })
            del levels
        del seg_data

    # Gate evaluation and gains.
    for tag, m in results.items():
        m['gain_gb'] = dense_bytes - m['bytes_gb']
        m['gain_ms'] = m['gain_gb'] / GBPS * 1000.0
        m['bytes_saved_per_token'] = m['gain_gb'] * 1e9
        m['implied_ms'] = m['gain_ms']
        m['gain_class'] = ('large' if m['gain_ms'] >= 0.5 else
                           'medium' if m['gain_ms'] >= 0.2 else
                           'small' if m['gain_ms'] > 0 else 'none')
        m['kl_ok'] = m['kl_mean'] <= 1.5 * dense_kl
        m['nll_ok'] = (m['nll_q'] - m['nll_ref']) <= 0.01
        m['nll_change_vs_dense_int8'] = m['nll_q'] - dense_nll_q
        m['greedy_ok'] = all(g['q_hit'] for g in m['greedy'] if g['ref_hit'])
        m['pass'] = bool(m['kl_ok'] and m['nll_ok'] and m['greedy_ok'])\
            if tag != 'dense_int8' else True

    candidates = [t for t in results if t != 'dense_int8' and results[t]['pass']
                  and results[t]['gain_ms'] > 0]
    best = max(candidates, key=lambda t: results[t]['gain_ms']) if candidates else None
    two_cands = [t for t in candidates
                 if results[t].get('budget_kind') == 'two_level_row_fraction']
    best_two = (max(two_cands, key=lambda t: (results[t]['budget_row_fraction'],
                                              results[t]['gain_ms']))
                if two_cands else None)

    def kernel_for(m):
        return ('mixed dense GEMV: contiguous int4 clipout rows (RHT-128, fp16 scale per 128) '
                'and/or int6 RHT-128 absmax rows (6.125 bw) and int8 rows (fp32 scale per row), '
                'plus a compact block-label map or folded output permutation')

    def pass_summary(tag):
        if tag is None:
            return None
        m = results[tag]
        return {
            'tag': tag,
            'estimator': m['estimator'],
            'budget_kind': m.get('budget_kind'),
            'budget_row_fraction': m['budget_row_fraction'],
            'target_bytes_gb': m.get('target_bytes_gb'),
            'actual_row_fraction': m['actual_row_fraction'],
            'rows_int4': m['rows_int4'],
            'rows_int6': m['rows_int6'],
            'rows_int8': m['rows_int8'],
            'bytes_gb': m['bytes_gb'],
            'bytes_saved_gb': m['gain_gb'],
            'bytes_saved_per_token': m['bytes_saved_per_token'],
            'implied_ms_at_859_gbps': m['gain_ms'],
            'gain_class': m['gain_class'],
            'kl_mean': m['kl_mean'],
            'kl_limit': 1.5 * dense_kl,
            'nll_change_vs_ref': m['nll_q'] - m['nll_ref'],
            'greedy_ok': m['greedy_ok'],
        }

    record['dense_int8_kl'] = dense_kl
    record['dense_int8_nll'] = dense_nll_q
    record['dense_int8_bytes_gb'] = dense_bytes
    record['dense_int6'] = {
        'kl_mean': results['dense_int6']['kl_mean'],
        'top1_agreement': results['dense_int6']['top1_agreement'],
        'nll_ref': results['dense_int6']['nll_ref'],
        'nll_q': results['dense_int6']['nll_q'],
        'nll_change_vs_ref': results['dense_int6']['nll_q'] - dense_nll_ref,
        'kl_ok': results['dense_int6']['kl_ok'],
        'nll_ok': results['dense_int6']['nll_ok'],
        'greedy_ok': results['dense_int6']['greedy_ok'],
        'pass': results['dense_int6']['pass'],
        'bytes_gb': results['dense_int6']['bytes_gb'],
        'bytes_saved_gb': results['dense_int6']['gain_gb'],
        'implied_ms_at_859_gbps': results['dense_int6']['gain_ms'],
        'gain_class': results['dense_int6']['gain_class'],
    }
    record['best_pass'] = best
    record['largest_saving_pass'] = pass_summary(best)
    record['largest_budget_pass'] = pass_summary(best)
    record['largest_two_level_budget_pass'] = pass_summary(best_two)
    record['gain_class_of_best_pass'] = None if best is None else results[best]['gain_class']
    record['bytes_saved_per_token_of_best_pass'] = (None if best is None
                                                    else results[best]['bytes_saved_per_token'])
    record['implied_ms_of_best_pass'] = None if best is None else results[best]['gain_ms']
    record['largest_saving_gb_of_best_pass'] = None if best is None else results[best]['gain_gb']
    record['three_level_budget_policy'] = (
        'all targets ' + str(BUDGETS_3L_GB) + ' GB tested for both estimators; each target is '
        'the byte saving required from the int8 baseline, allocated by the lower-hull segment '
        'ratio-greedy prefix')

    # Surrogate validity: predicted cumulative marginal loss vs measured KL at budgets.
    validity = {}
    for est in ESTIMATORS:
        vals = [budget_selection[est][f] for f in BUDGETS]
        preds = [v['predicted_incremental_loss'] for v in vals]
        kls = [v['measured_kl'] for v in vals]
        pred_rank = rank_order(preds)
        meas_rank = rank_order(kls)
        pred_order = [BUDGETS[i] for i in sorted(range(len(BUDGETS)), key=lambda i: preds[i])]
        meas_order = [BUDGETS[i] for i in sorted(range(len(BUDGETS)), key=lambda i: kls[i])]
        k75 = kls[-1]
        p75 = preds[-1]
        dkl = [k - dense_kl for k in kls]
        d75 = dkl[-1]
        validity[est] = {
            'budgets': BUDGETS,
            'predicted_incremental_loss': preds,
            'measured_kl': kls,
            'predicted_order': pred_order,
            'measured_order': meas_order,
            'ranks_budgets_correctly': bool(pred_order == meas_order),
            'spearman': spearman(preds, kls),
            'predicted_ratio_to_75': [p / p75 if p75 else None for p in preds],
            'measured_kl_ratio_to_75': [k / k75 if k75 else None for k in kls],
            'measured_delta_kl_ratio_to_75': [d / d75 if d75 else None for d in dkl],
        }
    record['surrogate_validity'] = validity
    validity3 = {}
    for est in ESTIMATORS:
        vals = selection_3l[est]
        if len(vals) >= 2:
            preds = [v['predicted_incremental_loss'] for v in vals]
            kls = [v['measured_kl'] for v in vals]
            budgets = [v['target_bytes_gb'] for v in vals]
            pred_order = [budgets[i] for i in sorted(range(len(vals)), key=lambda i: preds[i])]
            meas_order = [budgets[i] for i in sorted(range(len(vals)), key=lambda i: kls[i])]
            validity3[est] = {
                'budgets_gb': budgets,
                'actual_bytes_gb': [v['actual_bytes_gb'] for v in vals],
                'predicted_incremental_loss': preds,
                'measured_kl': kls,
                'predicted_order': pred_order,
                'measured_order': meas_order,
                'ranks_budgets_correctly': bool(pred_order == meas_order),
                'spearman': spearman(preds, kls),
            }
        else:
            validity3[est] = {'points': vals}
    record['surrogate_validity_3level'] = validity3
    record['budget_selection'] = {
        est: {str(f): budget_selection[est][f] for f in BUDGETS} for est in ESTIMATORS
    }
    record['budget_selection_3level'] = selection_3l
    record['needed_kernel'] = None if best is None else kernel_for(results[best])
    save()

    print(f"[pass] best={best} ", flush=True)
    if best:
        bm = results[best]
        print(f"[pass] KL {bm['kl_mean']:.4f} <= {1.5*dense_kl:.4f}; "
              f"dNLL {bm['nll_q'] - bm['nll_ref']:+.4f}; "
              f"gain {bm['gain_ms']:.3f} ms ({bm['gain_class']}); "
              f"bytes {bm['bytes_gb']:.3f} GB", flush=True)
    print(f"[done] {path} ({time.time() - t_start:.0f}s)", flush=True)
    for tag, m in results.items():
        print(f"  {tag:22s} KL {m['kl_mean']:.4f} top1 {m['top1_agreement']:.3f} "
              f"dNLL {m['nll_q'] - m['nll_ref']:+.4f} bytes {m['bytes_gb']:.3f} "
              f"gain {m['gain_ms']:+.3f} ms pass {m['pass']}", flush=True)


if __name__ == '__main__':
    main()
