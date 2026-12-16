"""Token-boundary experiments: is a structured decision head, a cheaper draft head, or a
zero-byte draft better than the flat lm_head and fixed-depth MTP chain?

Captures, on the deployed target (dense int8 decode) plus the inferred MTP block
(benchmarks/bench_mtp_scout_qwen4.py):
  * the trunk lm_head input at every greedy decision, with the greedy token;
  * the MTP draft lm_head input at depths 1..4 (chain driven by the full-head draft), the
    draft max-probability and whether the draft token matches the target.
Then, offline on GPU:
  A. draft heads cheaper than the 0.51 GB int8 lm_head: frequent-vocabulary subsets
     and a low-rank screen plus exact rescore of M candidate rows, scored by depth-d
     agreement with the full-head draft and with the target;
  B. exact argmax of the main head under certified bounds: k-means ball bounds
     (c.h + r ||h||) and a PCA-prefix bound (prefix scores + ||e_v|| ||h_perp||), as the
     fraction of lm_head bytes that must be read (oracle: given the true maximum);
  C. a zero-byte prompt-lookup draft (n-gram match in the context) and its acceptance;
  D. adaptive depth: stop drafting when the draft max-probability falls below tau
     (STCQuant.DraftPolicy threshold_stop_optimal), against fixed depth, with the cycle
     cost from the MTP scout's token-scaled verify proxy.
Writes benchmarks/results/decision_head_qwen4.json.
"""
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import bench_mtp_scout_qwen4 as sb  # noqa: E402

OUT = os.path.join(ROOT, 'benchmarks', 'results', 'decision_head_qwen4.json')
WT_DIR = os.path.dirname(sb.WIKITEXT_TEST)
KMAX = 4


def capture(model, lm, runner, prompts, eos_ids, device):
    """Per prompt: tokens, prompt length, trunk lm_head inputs, MTP chain records."""
    trunk_h = []
    head = model.lm_head

    def pre(mod, inp):
        x = inp[0]
        trunk_h.append(x[0, -1].detach().float().clone())
    seqs = []
    for cat, ids, max_new in prompts:
        trunk_h.clear()
        hk = head.register_forward_pre_hook(pre)
        ids_t = torch.tensor(ids, dtype=torch.long)
        tokens, S_all, P, G = sb.capture_target_greedy(model, lm, ids_t, max_new, eos_ids, device)
        hk.remove()
        H = torch.stack(trunk_h[:G])          # decision for generated token j uses H[j]
        rec = {'cat': cat, 'tokens': tokens.cpu(), 'P': P, 'G': G, 'H_trunk': H.cpu(),
               'tgt_trunk': tokens[P:P + G].cpu()}
        rec.update(mtp_chain(runner, tokens, S_all, P, G, device))
        seqs.append(rec)
        print(f'[cap] {cat} P={P} G={G}', flush=True)
    return seqs


def mtp_chain(runner, tokens, S_all, P, G, device):
    """MTP chain as in the scout, also returning the draft head inputs per depth."""
    if G < KMAX + 1:
        return {'mtp': None}
    store = []
    orig = runner.lm_head

    def lm_head(collapsed):
        store.append(collapsed.detach())
        return orig(collapsed)
    runner.lm_head = lm_head
    seq_len = tokens.shape[0]
    T_mtp = seq_len - 2
    with torch.no_grad():
        logits_ctx, out_ctx, Kctx, Vctx = runner.teacher_pass(
            S_all[:T_mtp].unsqueeze(0).to(torch.bfloat16), tokens[1:1 + T_mtp].unsqueeze(0))
        base = torch.arange(P - 1, seq_len - (KMAX + 1), device=device)
        hid = {1: store[-1][0, base].float()}
        lp = logits_ctx[0, base].float()
        D = lp.argmax(-1)
        pmax = {1: lp.softmax(-1).max(-1).values}
        drafts = {1: D}
        del logits_ctx
        O, Dp, eK, eV = out_ctx[0, base], D, [], []
        for d in range(2, KMAX + 1):
            lg, O, Kd, Vd = runner.ragged_step(O, Dp, base + (d - 1), base, Kctx, Vctx, eK, eV)
            hid[d] = store[-1].float()
            lgf = lg.float()
            Dp = lgf.argmax(-1)
            drafts[d] = Dp
            pmax[d] = lgf.softmax(-1).max(-1).values
            eK.append(Kd)
            eV.append(Vd)
    runner.lm_head = orig
    tg = {d: tokens[base + 1 + d] for d in range(1, KMAX + 1)}
    return {'mtp': {'base': base.cpu(),
                    'hid': {d: hid[d].cpu() for d in hid},
                    'draft': {d: drafts[d].cpu() for d in drafts},
                    'pmax': {d: pmax[d].cpu() for d in pmax},
                    'target': {d: tg[d].cpu() for d in tg}}}


def token_frequency(tok, V, n_chars=20_000_000):
    """Unigram counts from WikiText-103 train (disjoint from the test prompts)."""
    import pyarrow as pa
    import pyarrow.ipc as ipc
    texts, n = [], 0
    with pa.memory_map(os.path.join(WT_DIR, 'wikitext-train-00000-of-00002.arrow'), 'r') as src:
        for b in ipc.open_stream(src):
            for t in b.column('text').to_pylist():
                if t.strip():
                    texts.append(t)
                    n += len(t)
            if n >= n_chars:
                break
    counts = np.zeros(V, dtype=np.int64)
    for i in range(0, len(texts), 2000):
        for ids in tok(texts[i:i + 2000], add_special_tokens=False).input_ids:
            np.add.at(counts, ids, 1)
    return torch.from_numpy(counts)


def agreement(pred, ref):
    return float((pred == ref).float().mean())


def head_variants(W, seqs, freq, device):
    """A: cheaper draft heads, depth-d agreement with the full-head draft and the target."""
    V, K = W.shape
    Hs = {d: torch.cat([s['mtp']['hid'][d] for s in seqs if s['mtp']]).to(device) for d in range(1, KMAX + 1)}
    full = {d: torch.cat([s['mtp']['draft'][d] for s in seqs if s['mtp']]).to(device) for d in Hs}
    tgt = {d: torch.cat([s['mtp']['target'][d] for s in seqs if s['mtp']]).to(device) for d in Hs}
    Wb = W.to(torch.bfloat16)

    def scores(H, rows=None):
        Wr = Wb if rows is None else Wb[rows]
        return (H.to(torch.bfloat16) @ Wr.T).float()
    res = {'n_positions_per_depth': int(Hs[1].shape[0]), 'int8_full_bytes': V * K + 4 * V}
    base = {}
    for d in Hs:
        p = scores(Hs[d]).argmax(-1)
        base[d] = {'vs_full_draft': agreement(p, full[d]), 'vs_target': agreement(p, tgt[d])}
    res['full_head_recomputed'] = base
    order = torch.argsort(freq, descending=True).to(device)
    subs = {}
    for N in (8192, 16384, 32768, 65536, 131072):
        rows = order[:N]
        r = {'bytes': N * (K + 4)}
        for d in Hs:
            p = rows[scores(Hs[d], rows).argmax(-1)]
            r[f'd{d}'] = {'vs_full_draft': agreement(p, full[d]), 'vs_target': agreement(p, tgt[d])}
        r['target_in_subset'] = float(torch.isin(tgt[1], rows).float().mean())
        subs[str(N)] = r
    res['frequent_vocab_subset'] = subs
    # Low-rank screen W ~ A B (A: V x q, B: q x K), then exact rescore of M candidates.
    U, S, Vt = torch.svd_lowrank(W.float(), q=512, niter=4)
    energy = float((S ** 2).sum() / (W.float() ** 2).sum())
    lr = {'energy_rank512': energy}
    for q in (64, 128, 256, 512):
        A = (U[:, :q] * S[:q]).to(torch.bfloat16)
        B = Vt[:, :q].T.to(torch.bfloat16)  # (q, K)
        for M in (1, 16, 64, 256):
            r = {'bytes_screen_int8': V * q + q * K, 'bytes_rescore_rows': M * (K + 4)}
            for d in Hs:
                sc = ((Hs[d].to(torch.bfloat16) @ B.T) @ A.T).float()
                cand = sc.topk(M, dim=-1).indices
                if M == 1:
                    p = cand[:, 0]
                else:
                    ex = torch.einsum('nk,nmk->nm', Hs[d].to(torch.bfloat16).float(),
                                      Wb[cand].float())
                    p = cand.gather(1, ex.argmax(-1, keepdim=True))[:, 0]
                r[f'd{d}'] = {'vs_full_draft': agreement(p, full[d]), 'vs_target': agreement(p, tgt[d])}
            lr[f'q{q}_M{M}'] = r
    res['lowrank_screen_rescore'] = lr
    return res


def exact_bounds(W, seqs, device, chunk=128):
    """B: fraction of lm_head bytes an exact argmax must read under certified bounds."""
    V, K = W.shape
    Hall = torch.cat([s['H_trunk'] for s in seqs]).to(device)
    Wf = W.float()
    out = {'n_positions': int(Hall.shape[0])}
    tops, gaps = [], []
    for H in Hall.split(chunk):
        t2 = (H @ Wf.T).topk(2, dim=-1).values
        tops.append(t2[:, 0])
        gaps.append(t2[:, 0] - t2[:, 1])
    top_all = torch.cat(tops)
    out['logit_gap_median'] = float(torch.cat(gaps).median())
    g = torch.Generator(device=device).manual_seed(0)
    for C in (1024, 8192):
        cen = Wf[torch.randperm(V, generator=g, device=device)[:C]].clone()
        for _ in range(6):
            asg = torch.cat([(-2 * Wf[i:i + 32768] @ cen.T + (cen ** 2).sum(-1)).argmin(-1)
                             for i in range(0, V, 32768)])
            cnt = torch.bincount(asg, minlength=C).clamp_min(1).float()
            cen = torch.zeros_like(cen).index_add_(0, asg, Wf) / cnt[:, None]
        rad = torch.zeros(C, device=device).scatter_reduce_(
            0, asg, (Wf - cen[asg]).norm(dim=-1), reduce='amax', include_self=True)
        size = torch.bincount(asg, minlength=C).float()
        fr = []
        for H, top in zip(Hall.split(chunk), top_all.split(chunk)):
            ub = H @ cen.T + rad[None] * H.norm(dim=-1)[:, None]
            fr.append(((ub >= top[:, None]).float() * size[None]).sum(-1) / V)
        fr = torch.cat(fr)
        out[f'ball_C{C}'] = {'read_fraction_mean': float(fr.mean()), 'read_fraction_max': float(fr.max()),
                             'centroid_bytes_fraction': C / V}
        del cen, asg
    evals, evecs = torch.linalg.eigh(Wf.T @ Wf)
    Ub = evecs.flip(-1)
    Wr = Wf @ Ub
    del Wf
    Hr_all = Hall @ Ub
    tot = (Wr ** 2).sum()
    for q in (64, 128, 256, 512):
        en = Wr[:, q:].norm(dim=-1)
        fr, sv = [], []
        for Hr, top in zip(Hr_all.split(chunk), top_all.split(chunk)):
            ub = Hr[:, :q] @ Wr[:, :q].T + en[None] * Hr[:, q:].norm(dim=-1)[:, None]
            surv = (ub >= top[:, None]).float().sum(-1)
            sv.append(surv)
            fr.append(q / K + surv / V * (1 - q / K))
        fr, sv = torch.cat(fr), torch.cat(sv)
        out[f'pca_prefix_q{q}'] = {
            'read_fraction_mean': float(fr.mean()), 'read_fraction_max': float(fr.max()),
            'survivor_rows_mean': float(sv.mean()),
            'row_energy_in_prefix': float((Wr[:, :q] ** 2).sum() / tot),
            'h_energy_in_prefix': float(((Hr_all[:, :q] ** 2).sum(-1) / (Hr_all ** 2).sum(-1)).mean()),
            'residual_bound_median': float(en.median() * Hr_all[:, q:].norm(dim=-1).median())}
    out['bitplane_reference_fraction'] = 319.2 / 509.6
    return out


def prompt_lookup(seqs, nmax=3):
    """C: propose the continuation of the most recent earlier match of the last n tokens
    (n = nmax..1). Conditional acceptance by depth, and coverage (positions with a match)."""
    hits = {d: [0, 0] for d in range(1, KMAX + 1)}
    covered = total = 0
    per_cat = {}
    for s in seqs:
        t = s['tokens'].tolist()
        P, G = s['P'], s['G']
        c = per_cat.setdefault(s['cat'], {'covered': 0, 'total': 0, 'd1': [0, 0]})
        for i in range(P, P + G - KMAX):        # draft tokens t[i+1..i+4] from context t[:i+1]
            prop = None
            for n in range(nmax, 0, -1):
                key = t[i - n + 1:i + 1]
                for j in range(i - n, -1, -1):
                    if t[j:j + n] == key and j + n + KMAX <= i + 1:
                        prop = t[j + n:j + n + KMAX]
                        break
                if prop:
                    break
            total += 1
            c['total'] += 1
            if not prop:
                continue
            covered += 1
            c['covered'] += 1
            ok = True
            for d in range(1, KMAX + 1):
                if not ok:
                    break
                hits[d][1] += 1
                ok = prop[d - 1] == t[i + d]
                hits[d][0] += int(ok)
                if d == 1:
                    c['d1'][1] += 1
                    c['d1'][0] += int(ok)
    return {'coverage': covered / max(total, 1),
            'conditional_acceptance': {d: hits[d][0] / max(hits[d][1], 1) for d in hits},
            'n_conditional': {d: hits[d][1] for d in hits},
            'by_category': {k: {'coverage': v['covered'] / max(v['total'], 1),
                                'd1_acceptance': v['d1'][0] / max(v['d1'][1], 1)}
                            for k, v in per_cat.items()}}


def adaptive_depth(seqs, verify_ms, t_draft):
    """D: fixed depth k against stop-below-tau, cycle cost k*t_draft + t_verify(k+1)."""
    m = {d: torch.cat([(s['mtp']['draft'][d] == s['mtp']['target'][d]) for s in seqs if s['mtp']])
         for d in range(1, KMAX + 1)}
    p = {d: torch.cat([s['mtp']['pmax'][d] for s in seqs if s['mtp']]) for d in range(1, KMAX + 1)}
    n = m[1].numel()
    M = torch.stack([m[d] for d in range(1, KMAX + 1)], 1).float()
    Pm = torch.stack([p[d] for d in range(1, KMAX + 1)], 1)
    acc_prefix = torch.cumprod(M, 1)                        # 1 while all previous matched

    def run(k_vec):
        k = k_vec.long()
        idx = torch.arange(KMAX)[None]
        accepted = (acc_prefix * (idx < k[:, None])).sum(1)
        tokens = accepted + 1
        cost = k.float() * t_draft + torch.tensor([verify_ms[int(x) + 1] for x in k])
        return float(cost.sum() / tokens.sum()), float(tokens.mean()), float(k.float().mean())
    res = {'fixed': {}, 'threshold': {}}
    for k in range(0, KMAX + 1):
        ms, tok, kk = run(torch.full((n,), k))
        res['fixed'][k] = {'ms_per_token': ms, 'tokens_per_cycle': tok}
    for tau in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        cont = (Pm >= tau).float()
        k_vec = torch.cumprod(cont, 1).sum(1)              # draft while confident
        ms, tok, kk = run(k_vec)
        res['threshold'][tau] = {'ms_per_token': ms, 'tokens_per_cycle': tok, 'mean_depth': kk}
    bins = [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]
    cal = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (Pm >= lo) & (Pm < hi)
        cal.append({'pmax': [lo, min(hi, 1.0)], 'n': int(sel.sum()),
                    'match_rate': float(M[sel].mean()) if sel.any() else None})
    res['calibration_all_depths'] = cal
    res['n_bases'] = n
    return res


def combined_policy(W, seqs, freq, verify_ms, t_draft_full, device, gbps=859.0):
    """E: draft head x stopping policy. A subset head of N frequent rows costs N*(K+4) bytes
    instead of the full int8 head; the rest of the draft step is unchanged. Matches use the
    full-head chain states (exact at depth 1; at depth d > 1 exact while the subset and full
    drafts agree, which holds whenever the prefix is accepted and the full draft was right)."""
    V, K = W.shape
    full_head_ms = (V * (K + 4)) / gbps / 1e6
    t_body = t_draft_full - full_head_ms
    Hs = {d: torch.cat([s['mtp']['hid'][d] for s in seqs if s['mtp']]).to(device) for d in range(1, KMAX + 1)}
    tgt = {d: torch.cat([s['mtp']['target'][d] for s in seqs if s['mtp']]).to(device) for d in Hs}
    Wb = W.to(torch.bfloat16)
    order = torch.argsort(freq, descending=True).to(device)
    out = {'t_draft_body_ms': t_body, 'full_head_ms': full_head_ms}
    for N in (V, 65536, 32768, 16384):
        rows = order[:N] if N < V else torch.arange(V, device=device)
        M, Pm = [], []
        for d in range(1, KMAX + 1):
            lg = (Hs[d].to(torch.bfloat16) @ Wb[rows].T).float()
            pr = lg.softmax(-1).max(-1)
            M.append((rows[pr.indices] == tgt[d]).float())
            Pm.append(pr.values)
        M = torch.stack(M, 1).cpu()
        Pm = torch.stack(Pm, 1).cpu()
        acc = torch.cumprod(M, 1)
        td = t_body + N * (K + 4) / gbps / 1e6

        def run(kv):
            k = kv.long()
            tokens = (acc * (torch.arange(KMAX)[None] < k[:, None])).sum(1) + 1
            cost = k.float() * td + torch.tensor([verify_ms[int(x) + 1] for x in k])
            return float(cost.sum() / tokens.sum())
        r = {'t_draft_ms': td, 'fixed': {k: run(torch.full((M.shape[0],), k)) for k in range(1, KMAX + 1)},
             'threshold': {}}
        for tau in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
            r['threshold'][tau] = run(torch.cumprod((Pm >= tau).float(), 1).sum(1))
        out[str(N)] = r
    return out


def main():
    device = torch.device('cuda')
    t0 = time.time()
    model, lm, mtp, cfg_mtp = sb.load_target_and_mtp(device, dense_int8=True, patch_mtp_timing=False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
    sys.path.insert(0, sb.MODEL_DIR)
    from encoding_qwen4 import Qwen4ChatEncoder
    enc = Qwen4ChatEncoder(tok)
    runner = sb.MTPRunner(model, lm, mtp, cfg_mtp, hidden_norm='group')
    prompts, eos_ids = sb.generate_prompt_sets(model, lm, tok, enc, device)
    seqs = capture(model, lm, runner, prompts, eos_ids, device)
    W = model.lm_head.weight.detach().clone()
    del mtp, runner, model, lm
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    scout = json.load(open(os.path.join(ROOT, 'benchmarks', 'results', 'mtp_scout_qwen4.json')))
    vc = scout['verify_cost']['close_proxy']['t_verify_scaled_ms']
    verify_ms = {int(k): v for k, v in vc.items()}
    t_draft = scout['verify_cost']['draft_step']['ms_per_draft_token']
    freq = token_frequency(tok, W.shape[0])
    res = {'model': 'Qwen4-35B-A3B stc2-2.19, dense int8 decode, layer-0 loader fixed',
           'prompts': {c: sum(1 for s in seqs if s['cat'] == c) for c in {s['cat'] for s in seqs}},
           'decisions': int(sum(s['G'] for s in seqs))}
    res['C_prompt_lookup'] = prompt_lookup(seqs)
    res['D_adaptive_depth'] = adaptive_depth(seqs, verify_ms, t_draft)
    res['D_adaptive_depth']['cost_model'] = {'t_verify_ms': verify_ms, 't_draft_ms': t_draft,
                                             'source': 'mtp_scout_qwen4.json token-scaled proxy'}
    res['A_draft_heads'] = head_variants(W, seqs, freq, device)
    res['E_head_x_policy'] = combined_policy(W, seqs, freq, verify_ms, t_draft, device)
    res['B_exact_bounds'] = exact_bounds(W, seqs, device)
    res['elapsed_s'] = round(time.time() - t0, 1)
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ('C_prompt_lookup', 'B_exact_bounds')}, indent=1)[:4000])
    print('wrote', OUT)


if __name__ == '__main__':
    main()
