#!/usr/bin/env python3
"""Dense weight oracle (post layer-0 fix): 5.125-bit RHT+GPTQ int5, RHT int5/int6 RTN,
and matched-rate 3-level row mixalloc (int4/int6/int8) vs same-run int8 control.

Tests STCQuant.DenseGate.int_code_one_more_bit against the 1.5x int8 KL gate on all 310
dense decode projections (GDN/attn in/out + shared expert, 1.409 G weights; lm_head bf16).
Reports both HELDOUT (271 tokens, matching dense_int8_oracle_qwen4_g0_layer0fix.json) and
combined HELDOUT + 4 WikiText-103 test passages (2,315 tokens).

Writes benchmarks/results/dense_int5_gptq_oracle_qwen4.json.
"""
import json
import os
import re
import sys
import time

import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks'))
import run_qwen4_stc2_local as rq  # noqa: E402
from bench_dense_int8_oracle import HELDOUT  # noqa: E402

SELECT = re.compile(r'(^|\.)(in_proj_\w+|q_proj|k_proj|v_proj|o_proj|out_proj)$'
                    r'|shared_expert\.(gate_proj|up_proj|down_proj)$')
WT = os.path.expanduser('~/.cache/huggingface/datasets/Salesforce___wikitext/wikitext-103-raw-v1/0.0.0/'
                        'b08601e04326c79dfdd32d625aee71d232d685c3')
CAL_TOKENS = int(os.environ.get('CAL_TOKENS', 8192))
OUT = os.path.join(ROOT, 'benchmarks', 'results', 'dense_int5_gptq_oracle_qwen4.json')


def wikitext(split, min_chars):
    import pyarrow as pa
    import pyarrow.ipc as ipc
    files = sorted(f for f in os.listdir(WT) if f.startswith(f'wikitext-{split}'))
    out = []
    for f in files:
        with pa.memory_map(os.path.join(WT, f), 'r') as src:
            for b in ipc.open_stream(src):
                out += [t for t in b.column('text').to_pylist() if len(t) >= min_chars]
        if len(out) > 4000:
            break
    return out


def block_rotation(K, device):
    from stcquant.conformal import apply_transform
    Tt = apply_transform(torch.eye(128, device=device), rq.SIGNS).float()
    T = Tt.t().contiguous()
    return torch.block_diag(*([T] * (K // 128)))


@torch.no_grad()
def int8_row(W):
    w = W.float()
    s = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
    return torch.round(w / s).clamp(-127, 127) * s


@torch.no_grad()
def rtn_sym(W, qmax, group=128):
    wb = W.float().reshape(W.shape[0], -1, group)
    s = (wb.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / float(qmax)).half().float()
    return (torch.round(wb / s).clamp(-qmax, qmax) * s).view_as(W)


@torch.no_grad()
def gptq_sym(W, H, qmax, group=128, damp=0.01):
    W = W.float().clone()
    n, K = W.shape
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.diag(H).mean() * torch.eye(K, device=H.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    for i1 in range(0, K, group):
        i2 = i1 + group
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        s = (W1.abs().amax(dim=1).clamp_min(1e-12) / float(qmax)).half().float()
        for i in range(group):
            w = W1[:, i]
            q = torch.round(w / s).clamp(-qmax, qmax) * s
            Q[:, i1 + i] = q
            e = (w - q) / Hi[i, i]
            W1[:, i:] -= e[:, None] * Hi[i, i:][None]
            E1[:, i] = e
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q


@torch.no_grad()
def calibrate(model, mods, tok, device):
    H, group_of, state = {}, {}, {'prev': None}

    def hook(name):
        def f(mod, inp):
            x = inp[0]
            prev = state['prev']
            if name not in group_of:
                same = prev is not None and prev[1] == x.data_ptr() and prev[2] == tuple(x.shape)
                group_of[name] = group_of[prev[0]] if same else name
            state['prev'] = (name, x.data_ptr(), tuple(x.shape))
            g = group_of[name]
            if g != name:
                return
            xf = x.reshape(-1, x.shape[-1]).float()
            xtx = (xf.t() @ xf).cpu()
            H[g] = H[g] + xtx if g in H else xtx
        return f

    hs = [m.register_forward_pre_hook(hook(n)) for n, m in mods.items()]
    text = '\n'.join(wikitext('train', 1500)[:2000])
    ids = tok(text, return_tensors='pt').input_ids[0, :CAL_TOKENS]
    for st in range(0, ids.numel(), 512):
        chunk = ids[st:st + 512][None].to(device)
        n = chunk.shape[1]
        state['prev'] = None
        cache = rq._make_static_cache(model, device, n + 16)
        model(chunk, cache=cache, cache_position=torch.arange(n, device=device), use_cache=True)
    for h in hs:
        h.remove()
    return H, group_of, int(ids.numel())


@torch.no_grad()
def logits_all(model, evals, device):
    out = []
    for ids in evals:
        n = ids.shape[1]
        cache = rq._make_static_cache(model, device, n + 16)
        out.append(model(ids.to(device), cache=cache, cache_position=torch.arange(n, device=device),
                         use_cache=True).logits[0, :-1].float().cpu())
    return out


def compare(ref, q, evals):
    kls, agree, ntok, rn, qn = [], 0, 0, 0.0, 0.0
    for a, b, ids in zip(ref, q, evals):
        tgt = ids[0, 1:]
        la, lb = a.log_softmax(-1), b.log_softmax(-1)
        kls.append((la.exp() * (la - lb)).sum(-1))
        agree += int((a.argmax(-1) == b.argmax(-1)).sum())
        ntok += a.shape[0]
        rn += float(-la.gather(1, tgt[:, None]).sum())
        qn += float(-lb.gather(1, tgt[:, None]).sum())
    kl = torch.cat(kls)
    per_text = torch.stack([k.mean() for k in kls])
    return {
        'tokens': ntok,
        'kl_mean': float(kl.mean()),
        'kl_se_texts': float(per_text.std() / len(kls) ** 0.5),
        'kl_p99': float(kl.quantile(0.99)),
        'top1_agreement': agree / ntok,
        'nll_ref': rn / ntok,
        'nll_q': qn / ntok,
    }


@torch.no_grad()
def solve_mixalloc_3level(orig, mods, H, group_of, rot_cache, device, target_bpw=5.125):
    """Exact greedy Lagrangian 3-level per-row allocation (int4rot=4.125, int6rot=6.125, int8=8.008)
    by calibration output-error energy e_u^T H e_u per extra bit (MixAlloc.lean supporting-line)."""
    # Compute per-row Hessian-weighted MSE under int4rot, int6rot, int8
    # Since int4 -> int6 adds 2.0 bpw and int6 -> int8 adds ~1.883 bpw, form convex hull slopes
    # (row_idx, layer_name, step_bits, delta_energy, target_level)
    events = []  # (slope = -dE / dB, name, row, from_lvl, to_lvl, dB)
    row_Q = {}   # store nothing huge; recompute after assignment
    total_w = 0
    base_bits = 0.0
    for n, m in mods.items():
        W = orig[n].to(device).float()
        rows, K = W.shape
        total_w += rows * K
        base_bits += rows * K * 4.125
        if K not in rot_cache:
            rot_cache[K] = block_rotation(K, device)
        Tb = rot_cache[K]
        Hg = H[group_of[n]].to(device)
        Wr = W @ Tb.t()
        Q4 = rtn_sym(Wr, 7) @ Tb
        Q6 = rtn_sym(Wr, 31) @ Tb
        Q8 = int8_row(W)
        # Per-row output error energy: diag((Q - W) H (Q - W)^T) = sum((E @ H) * E, dim=1)
        E4 = Q4 - W
        E6 = Q6 - W
        E8 = Q8 - W
        L4 = ((E4 @ Hg) * E4).sum(dim=1).cpu()
        L6 = ((E6 @ Hg) * E6).sum(dim=1).cpu()
        L8 = ((E8 @ Hg) * E8).sum(dim=1).cpu()
        b4 = K * 4.125
        b6 = K * 6.125
        b8 = K * 8.0 + 32.0
        dB46 = b6 - b4
        dB68 = b8 - b6
        dB48 = b8 - b4
        s46 = (L4 - L6).clamp_min(0.0) / dB46
        s68 = (L6 - L8).clamp_min(0.0) / dB68
        s48 = (L4 - L8).clamp_min(0.0) / dB48
        # Lower convex hull of {(b4, L4), (b6, L6), (b8, L8)} per row
        for r in range(rows):
            if s46[r] >= s68[r]:
                events.append((float(s46[r]), n, r, 4, 6, dB46))
                events.append((float(s68[r]), n, r, 6, 8, dB68))
            else:
                events.append((float(s48[r]), n, r, 4, 8, dB48))

    events.sort(key=lambda x: x[0], reverse=True)
    budget_bits = target_bpw * total_w
    cur_bits = base_bits
    lvl = {n: torch.full((orig[n].shape[0],), 4, dtype=torch.int8) for n in mods}
    for slope, n, r, fl, tl, dB in events:
        if cur_bits + dB > budget_bits:
            continue
        if int(lvl[n][r]) == fl:
            lvl[n][r] = tl
            cur_bits += dB
    counts = {4: 0, 6: 0, 8: 0}
    for n, t in lvl.items():
        K = orig[n].shape[1]
        for b in (4, 6, 8):
            counts[b] += int((t == b).sum()) * K
    actual_bpw = cur_bits / total_w
    fracs = {str(b): round(counts[b] / total_w, 4) for b in (4, 6, 8)}
    return lvl, actual_bpw, fracs


def main():
    t0 = time.time()
    device = torch.device('cuda')
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=device)
    from transformers import AutoTokenizer
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
    model = rq.load_model(md, device, vision=False).eval()
    mods = {n: m for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and SELECT.search(n) and 'visual' not in n}
    orig = {n: m.weight.data.cpu().clone() for n, m in mods.items()}
    n_w = sum(w.numel() for w in orig.values())

    eval_heldout = [tok(t, return_tensors='pt').input_ids for t in HELDOUT]
    eval_wt = [tok(t, return_tensors='pt').input_ids[:, :512] for t in wikitext('test', 2500)[:4]]
    eval_all = eval_heldout + eval_wt
    n_ho = len(eval_heldout)

    ref_all = logits_all(model, eval_all, device)
    H, group_of, cal = calibrate(model, mods, tok, device)
    print(f"[int5-oracle] {len(mods)} linears, {n_w / 1e9:.3f} G weights, {len(H)} input groups, "
          f"cal={cal} toks, eval={sum(e.shape[1]-1 for e in eval_heldout)} heldout + "
          f"{sum(e.shape[1]-1 for e in eval_wt)} wt103", flush=True)

    res = {
        'select': SELECT.pattern,
        'linears': len(mods),
        'weights_g': round(n_w / 1e9, 4),
        'calibration_tokens': cal,
        'variants': {},
    }
    rot_cache = {}
    variants = ['int8', 'int5rot_rtn', 'gptq5rot', 'int6rot_rtn', 'mixalloc_4_6_8_5p125']
    int8_kl_ho = None
    int8_kl_all = None

    for var in variants:
        tv = time.time()
        extra_meta = {}
        if var == 'mixalloc_4_6_8_5p125':
            lvl, bpw, fracs = solve_mixalloc_3level(orig, mods, H, group_of, rot_cache, device, target_bpw=5.125)
            extra_meta = {'actual_bpw': round(bpw, 4), 'weight_fracs': fracs}
            for n, m in mods.items():
                W = orig[n].to(device).float()
                K = W.shape[1]
                Tb = rot_cache[K]
                Wr = W @ Tb.t()
                Q4 = rtn_sym(Wr, 7) @ Tb
                Q6 = rtn_sym(Wr, 31) @ Tb
                Q8 = int8_row(W)
                lv = lvl[n].to(device)
                Q = torch.where(lv[:, None] == 8, Q8, torch.where(lv[:, None] == 6, Q6, Q4))
                m.weight.data.copy_(Q.to(m.weight.dtype))
        else:
            for n, m in mods.items():
                W = orig[n].to(device).float()
                K = W.shape[1]
                if var == 'int8':
                    Q = int8_row(W)
                else:
                    if K not in rot_cache:
                        rot_cache[K] = block_rotation(K, device)
                    Tb = rot_cache[K]
                    Wr = W @ Tb.t()
                    if var == 'int5rot_rtn':
                        Qr = rtn_sym(Wr, 15)
                    elif var == 'gptq5rot':
                        Hg = H[group_of[n]].to(device)
                        Qr = gptq_sym(Wr, Tb @ Hg @ Tb.t(), 15)
                    elif var == 'int6rot_rtn':
                        Qr = rtn_sym(Wr, 31)
                    else:
                        raise ValueError(var)
                    Q = Qr @ Tb
                m.weight.data.copy_(Q.to(m.weight.dtype))
            bpw = {'int8': 8.0078, 'int5rot_rtn': 5.125, 'gptq5rot': 5.125, 'int6rot_rtn': 6.125}[var]

        q_all = logits_all(model, eval_all, device)
        r_ho = compare(ref_all[:n_ho], q_all[:n_ho], eval_heldout)
        r_all = compare(ref_all, q_all, eval_all)
        if var == 'int8':
            int8_kl_ho = r_ho['kl_mean']
            int8_kl_all = r_all['kl_mean']
        rec = {
            'bits_per_weight': round(bpw, 4),
            'bytes_vs_int8': round(bpw / 8.0078, 4),
            'heldout': r_ho,
            'combined': r_all,
            'kl_ratio_vs_int8_heldout': round(r_ho['kl_mean'] / int8_kl_ho, 3),
            'kl_ratio_vs_int8_combined': round(r_all['kl_mean'] / int8_kl_all, 3),
            'passes_1p5x_gate_combined': bool(r_all['kl_mean'] <= 1.5 * int8_kl_all),
            'seconds': round(time.time() - tv, 1),
            **extra_meta,
        }
        res['variants'][var] = rec
        print(f"  {var:22s} ({bpw:5.3f} bpw): "
              f"HO KL={r_ho['kl_mean']:.5f} ({rec['kl_ratio_vs_int8_heldout']:.2f}x, top1={r_ho['top1_agreement']:.4f}) | "
              f"ALL KL={r_all['kl_mean']:.5f} ({rec['kl_ratio_vs_int8_combined']:.2f}x, top1={r_all['top1_agreement']:.4f}, "
              f"dNLL={r_all['nll_q']-r_all['nll_ref']:+.4f}) gate={rec['passes_1p5x_gate_combined']} "
              f"({rec['seconds']}s) {extra_meta}", flush=True)
        for n, m in mods.items():
            m.weight.data.copy_(orig[n].to(device))

    res['elapsed_s'] = round(time.time() - t0, 1)
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    print("Wrote", OUT, flush=True)


if __name__ == '__main__':
    main()
