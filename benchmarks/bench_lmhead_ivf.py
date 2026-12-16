"""Approximate lm_head argmax by Voronoi cell probing (IVF), on captured trunk decisions.

Stage 1 (GPU, model): capture the trunk lm_head inputs at 1,139 greedy decisions with the
prompt sets of bench_decision_head.py, plus the bf16 lm_head, to CAP. Stage 2: k-means the
vocabulary rows into K cells (Euclidean or spherical), route each query to the top-P cells
by centroid score (or centroid plus cell radius), and report top-1 recall against the full
bf16 argmax and the fraction of rows read (probed rows plus K centroid rows). Lossy: no
certificate. Writes benchmarks/results/lmhead_ivf_qwen4.json.
"""
import json
import os
import sys

import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CAP = os.environ.get('LMHEAD_CAP', os.path.expanduser('~/.cache/stcquant/lmhead_cap.pt'))
OUT = os.path.join(ROOT, 'benchmarks', 'results', 'lmhead_ivf_qwen4.json')


def capture_stage():
    sys.path.insert(0, os.path.join(ROOT, 'benchmarks'))
    import bench_decision_head as bd
    sb = bd.sb
    dev = torch.device('cuda')
    model, lm, mtp, cfg_mtp = sb.load_target_and_mtp(dev, dense_int8=True, patch_mtp_timing=False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
    sys.path.insert(0, sb.MODEL_DIR)
    from encoding_qwen4 import Qwen4ChatEncoder
    runner = sb.MTPRunner(model, lm, mtp, cfg_mtp, hidden_norm='group')
    prompts, eos_ids = sb.generate_prompt_sets(model, lm, tok, Qwen4ChatEncoder(tok), dev)
    seqs = bd.capture(model, lm, runner, prompts, eos_ids, dev)
    torch.save({'H': torch.cat([s['H_trunk'] for s in seqs]), 'tgt': torch.cat([s['tgt_trunk'] for s in seqs]),
                'cat': sum([[s['cat']] * s['G'] for s in seqs], []),
                'W': model.lm_head.weight.detach().cpu()}, CAP)
    print('saved', sum(s['G'] for s in seqs))


def analysis():
    d = torch.load(CAP); dev = 'cuda'
    W = d['W'].to(dev, torch.float16); H = d['H'].to(dev, torch.float16); tgt = d['tgt'].to(dev)
    V, D = W.shape; N = H.shape[0]
    full = (H.float() @ W.float().T)
    top = full.topk(2, dim=1); amax = top.indices[:, 0]
    print('W dtype', d['W'].dtype, 'V', V, 'N', N, 'full argmax == runtime greedy', (amax == tgt).float().mean().item())
    def kmeans(X, K, iters, spherical):
        g = torch.Generator(device=dev).manual_seed(0)
        Xn = torch.nn.functional.normalize(X.float(), dim=1) if spherical else X.float()
        C = Xn[torch.randperm(V, generator=g, device=dev)[:K]].clone()
        for _ in range(iters):
            if spherical:
                a = torch.cat([(Xn[i:i+32768] @ C.T).argmax(1) for i in range(0, V, 32768)])
            else:
                cn = (C * C).sum(1)
                a = torch.cat([(2 * Xn[i:i+32768] @ C.T - cn).argmax(1) for i in range(0, V, 32768)])
            S_ = torch.zeros_like(C).index_add_(0, a, Xn); n = torch.bincount(a, minlength=K).float()
            dead = n == 0
            C = torch.where(dead[:, None], C, S_ / n.clamp(min=1)[:, None])
            if spherical: C = torch.nn.functional.normalize(C, dim=1)
        # routing centroids are means of the raw rows in each cell
        S_ = torch.zeros((K, D), device=dev).index_add_(0, a, X.float()); n = torch.bincount(a, minlength=K).float()
        Cm = S_ / n.clamp(min=1)[:, None]
        r = torch.zeros(K, device=dev).scatter_reduce_(0, a, (X.float() - Cm[a]).norm(dim=1), 'amax')
        return a, Cm, n, r
    res = {}
    for K in (1024, 4096):
        for sph in (False, True):
            a, C, n, r = kmeans(W, K, 12, sph)
            cell_of_amax = a[amax]
            sc = {'centroid': H.float() @ C.T, 'ball': H.float() @ C.T + r[None] * H.float().norm(dim=1, keepdim=True)}
            for rule, s in sc.items():
                order = s.argsort(1, descending=True)
                rank = (order == cell_of_amax[:, None]).float().argmax(1)    # rank of the cell holding the argmax
                csz = n[order].cumsum(1)                                      # rows read when probing top-P
                for P in (8, 32, 64, 128, 256):
                    if P >= K: continue
                    rec = (rank < P).float().mean().item()
                    frac = (csz[:, P - 1].mean().item() + K) / V              # probed rows + centroid rows
                    key = f'K{K}_{"sph" if sph else "euc"}_{rule}_P{P}'
                    res[key] = {'top1_recall': rec, 'rows_read_frac': frac}
                    print(key, round(rec, 4), round(frac, 3), flush=True)
                # rows needed for 99% and 100% recall at this K
                for q in (0.99, 1.0):
                    Pq = int(torch.quantile(rank.float(), q).item()) + 1
                    res[f'K{K}_{"sph" if sph else "euc"}_{rule}_P_for_{q}'] = {'P': Pq, 'rows_read_frac': (csz[:, Pq - 1].mean().item() + K) / V}
                    print(' ', K, sph, rule, 'recall', q, 'P', Pq, 'frac', round((csz[:, Pq - 1].mean().item() + K) / V, 3))
    # reference: frequency-free baseline = probe random rows of same fraction -> recall == fraction
    gap = (top.values[:, 0] - top.values[:, 1]); res['median_top2_gap'] = gap.median().item()
    json.dump(res, open(OUT, 'w'), indent=1)


if __name__ == '__main__':
    if not os.path.exists(CAP):
        capture_stage()
    analysis()
