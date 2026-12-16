#!/usr/bin/env python3
"""Oracle: GPTQ (Hessian error feedback) int4 on the Qwen4 dense decode linears versus bf16,
with dense int8 and plain rotated int4 measured in the same run as yardsticks.

Selected linears: attention and linear-attention projections and the shared expert (the
1.3 GB dense int8 GEMV stream of the decode profile); lm_head stays bf16. Weights are
fake-quantized in place and restored between variants. Code: symmetric int4 in [-7, 7],
one fp16 absmax scale per 128 input weights (4.125 bits/weight). `rot` variants quantize
in the RHT-128 basis along the input dimension (W' = W T^T, H' = T H T^T) and rotate back.
GPTQ: columns in order, Cholesky inverse of H + 0.01 mean(diag H) I (the GPTQ paper's
damping), scale of each 128-group taken from the error-updated weights at group start.

Calibration: input second moments X^T X of every selected linear on WikiText-103 train
(CAL_TOKENS, default 8192, in 512-token chunks). Evaluation: teacher-forced KL(bf16 || q),
top-1 agreement and NLL on the four HELDOUT texts of bench_dense_int8_oracle.py plus four
WikiText-103 test passages of 512 tokens. Writes benchmarks/results/dense_gptq_oracle_qwen4.json.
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
VARIANTS = os.environ.get('VARIANTS', 'int8,int4rot_rtn,gptq4,gptq4rot').split(',')
OUT = os.path.join(ROOT, 'benchmarks', 'results', 'dense_gptq_oracle_qwen4.json')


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
    """Block-diagonal RHT-128 matrix Tb with apply_transform(v) = v @ Tb^T per row."""
    from stcquant.conformal import apply_transform
    Tt = apply_transform(torch.eye(128, device=device), rq.SIGNS).float()   # rows T e_i
    T = Tt.t().contiguous()
    return torch.block_diag(*([T] * (K // 128)))


@torch.no_grad()
def gptq_int4(W, H, group=128, damp=0.01):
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
        s = (W1.abs().amax(dim=1).clamp_min(1e-12) / 7.0).half().float()
        for i in range(group):
            w = W1[:, i]
            q = torch.round(w / s).clamp(-7, 7) * s
            Q[:, i1 + i] = q
            e = (w - q) / Hi[i, i]
            W1[:, i:] -= e[:, None] * Hi[i, i:][None]
            E1[:, i] = e
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q


@torch.no_grad()
def rtn_int4(W):
    wb = W.float().reshape(W.shape[0], -1, 128)
    s = (wb.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / 7.0).half().float()
    return (torch.round(wb / s).clamp(-7, 7) * s).view_as(W)


@torch.no_grad()
def int8_row(W):
    w = W.float()
    s = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
    return torch.round(w / s).clamp(-127, 127) * s


@torch.no_grad()
def calibrate(model, mods, tok, device):
    """X^T X per input; sibling linears fed the same tensor share one accumulator."""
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
    # Standard error of the token-mean KL, from the per-text means (texts are the units).
    per_text = torch.stack([k.mean() for k in kls])
    return {'tokens': ntok, 'kl_mean': float(kl.mean()), 'kl_se_texts': float(per_text.std() / len(kls) ** 0.5),
            'kl_p99': float(kl.quantile(0.99)), 'top1_agreement': agree / ntok,
            'nll_ref': rn / ntok, 'nll_q': qn / ntok}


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
    evals = [tok(t, return_tensors='pt').input_ids for t in HELDOUT]
    evals += [tok(t, return_tensors='pt').input_ids[:, :512] for t in wikitext('test', 2500)[:4]]
    ref = logits_all(model, evals, device)
    H, group_of, cal = calibrate(model, mods, tok, device)
    print(f'[gptq] {len(mods)} linears, {n_w / 1e9:.3f} G weights, {len(H)} input groups, '
          f'{cal} calibration tokens, {sum(e.shape[1] - 1 for e in evals)} eval tokens', flush=True)
    res = {'select': SELECT.pattern, 'linears': len(mods), 'weights_g': n_w / 1e9,
           'calibration_tokens': cal, 'variants': {}}
    rot_cache = {}
    for var in VARIANTS:
        tv = time.time()
        for n, m in mods.items():
            W = orig[n].to(device).float()
            K = W.shape[1]
            if var == 'int8':
                Q = int8_row(W)
            elif var in ('int4rot_rtn', 'gptq4rot'):
                if K not in rot_cache:
                    rot_cache[K] = block_rotation(K, device)
                Tb = rot_cache[K]
                Wr = W @ Tb.t()
                if var == 'int4rot_rtn':
                    Qr = rtn_int4(Wr)
                else:
                    Hg = H[group_of[n]].to(device)
                    Qr = gptq_int4(Wr, Tb @ Hg @ Tb.t())
                Q = Qr @ Tb
            elif var == 'gptq4':
                Q = gptq_int4(W, H[group_of[n]].to(device))
            else:
                raise ValueError(var)
            m.weight.data.copy_(Q.to(m.weight.dtype))
        q = logits_all(model, evals, device)
        r = compare(ref, q, evals)
        r['bits_per_weight'] = 8 + 32 / 4096 if var == 'int8' else 4.125
        r['seconds'] = round(time.time() - tv, 1)
        res['variants'][var] = r
        print(var, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        for n, m in mods.items():
            m.weight.data.copy_(orig[n].to(device))
    res['elapsed_s'] = round(time.time() - t0, 1)
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
