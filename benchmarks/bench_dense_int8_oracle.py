#!/usr/bin/env python3
"""Single-variable oracle: per-row symmetric int8 on Qwen4 dense linears versus bf16.

Only the dense decode linears change (lm_head, attention and linear-attention projections,
shared expert). Weights are fake-quantized in place: w <- bf16(round(w / s) * s) with
s = absmax(row) / 127 in fp32. The decode GEMV would instead accumulate int8 * s in fp32,
so this measures the code, not the kernel's rounding.

Metrics: teacher-forced next-token KL(bf16 || int8) and top-1 agreement on held-out text,
then greedy answers on fixed prompts (first divergence index and texts).

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_dense_int8_oracle.py
"""
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402

SELECT = re.compile(os.environ['INT8_SELECT']) if os.environ.get('INT8_SELECT') else re.compile(r'(^|\.)(lm_head|in_proj_\w+|q_proj|k_proj|v_proj|o_proj|out_proj)$'
                    r'|shared_expert\.(gate_proj|up_proj|down_proj)$')

GROUP = int(os.environ.get('INT8_GROUP', '0'))  # 0: per-row scale
# DENSE_CODE=stc2: the checkpoint's STC2 code instead of int8 (same encoder as
# scripts/hf_job_qwen4_pack_stc2.py: RHT-128, `encode_rotated(antipodal=True)`, exact decode).
CODE = os.environ.get('DENSE_CODE', 'int8')
TAG = os.environ.get('ORACLE_TAG', '')


@torch.no_grad()
def stc2_roundtrip(w, codec, chunk=262144):
    """bf16 weight (N, K) -> STC2-decoded weight, and the rotated-domain NMSE."""
    from stcquant.conformal import apply_inverse_transform, apply_transform
    from stcquant.triton_kernels import stc2_decode_blocks
    flat = w.reshape(-1, 128)
    out = torch.empty_like(flat, dtype=torch.float32)
    err = ref = 0.0
    for st in range(0, flat.shape[0], chunk):
        y = apply_transform(flat[st:st + chunk].float(), rq.SIGNS)
        M, sc, s0 = codec.encode_rotated(y, antipodal=True)
        rec = stc2_decode_blocks(M.t().contiguous(), sc, s0)
        err += float((rec - y).pow(2).sum()); ref += float(y.pow(2).sum())
        out[st:st + chunk] = apply_inverse_transform(rec, rq.SIGNS)
    return out.view_as(w), err / max(ref, 1e-30)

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


NMSE = {}


@torch.no_grad()
def fake_quant(model):
    n_w = n_rows = 0
    names = []
    codec = rq.STCQuantTurboCodec(D=128, device='cuda') if CODE == 'stc2' else None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and SELECT.search(name) and 'visual' not in name:
            if CODE == 'stc2':
                q, nmse = stc2_roundtrip(mod.weight.data, codec)
                NMSE[name] = nmse
                mod.weight.data.copy_(q.to(mod.weight.dtype))
                n_w += mod.weight.numel()
                n_rows += mod.weight.numel() // 128          # blocks: 36 bytes each
                names.append(name)
                continue
            if CODE in ('int4', 'int4r'):
                w = mod.weight.data.float()
                if CODE == 'int4r':
                    from stcquant.conformal import apply_inverse_transform, apply_transform
                    wb = apply_transform(w.reshape(-1, 128), rq.SIGNS)
                else:
                    wb = w.reshape(-1, 128)
                s4 = (wb.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7.0).half().float()
                q = torch.round(wb / s4).clamp(-7, 7) * s4
                if CODE == 'int4r':
                    q = apply_inverse_transform(q, rq.SIGNS)
                mod.weight.data.copy_(q.view_as(w).to(mod.weight.dtype))
                n_w += w.numel()
                n_rows += w.numel() // 128                   # groups: fp16 scale each
                names.append(name)
                continue
            w = mod.weight.data.float()
            g = GROUP if GROUP and w.shape[1] % GROUP == 0 else w.shape[1]
            wg = w.view(w.shape[0], -1, g)
            s = wg.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / 127.0
            q = (torch.round(wg / s).clamp(-127, 127) * s).view_as(w)
            if os.environ.get('ULP_CONTROL'):  # control: about one bf16 ulp of random sign
                q = w * (1 + (torch.randint(0, 2, w.shape, device=w.device) * 2 - 1) * 2.0 ** -8)
            mod.weight.data.copy_(q.to(mod.weight.dtype))
            n_w += w.numel()
            n_rows += w.shape[0] * (w.shape[1] // g)
            names.append(name)
    return names, n_w, n_rows


def main():
    device = torch.device('cuda')
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=device)
    from transformers import AutoTokenizer
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    tok = AutoTokenizer.from_pretrained(md)
    model = rq.load_model(md, device, vision=False).eval()

    ref_tf = teacher_forced(model, tok, device)
    ref_g = greedy(model, tok, device)
    names, n_w, n_rows = fake_quant(model) if not os.environ.get("INT8_NOOP") else ([], 0, 0)
    print(f"[oracle] {CODE} on {len(names)} linears, {n_w / 1e9:.3f} G weights", flush=True)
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
        gen.append({'prompt': p, 'first_divergence': div, 'len_ref': len(a), 'len_int8': len(b),
                    'ref': tok.decode(a, skip_special_tokens=True),
                    'int8': tok.decode(b, skip_special_tokens=True)})
    res = {
        'model': 'Qwen4-35B-A3B-STCQuant', 'gpu': torch.cuda.get_device_name(0),
        'code': ("STC2 (RHT-128, encode_rotated antipodal, 36 B / 128 weights), fake-quant to bf16"
                 if CODE == 'stc2' else
                 f"symmetric int4 [-7, 7] per 128 weights, fp16 absmax scale{', after RHT-128' if CODE == 'int4r' else ''}, fake-quant to bf16"
                 if CODE in ('int4', 'int4r') else
                 f"symmetric int8, fp32 absmax scale per {'row' if not GROUP else str(GROUP) + ' weights'}, fake-quant to bf16"),
        'select': SELECT.pattern,
        'linears': len(names), 'weights_g': round(n_w / 1e9, 4),
        'code_bytes_gb': round((n_w * 36 / 128 if CODE == 'stc2' else n_w / 2 + 2 * n_rows
                                if CODE in ('int4', 'int4r') else n_w + 4 * n_rows) / 1e9, 4),
        'rotated_nmse_mean': (sum(NMSE.values()) / len(NMSE)) if NMSE else None,
        'rotated_nmse_by_kind': {k: sum(v for n, v in NMSE.items() if re.search(k, n)) /
                                 max(1, sum(1 for n in NMSE if re.search(k, n)))
                                 for k in ('lm_head', 'in_proj', r'[qkvo]_proj', 'out_proj',
                                           'shared_expert')} if NMSE else None,
        'teacher_forced_tokens': ntok,
        'kl_mean': float(kl.mean()), 'kl_p99': float(kl.quantile(0.99)), 'kl_max': float(kl.max()),
        'top1_agreement': agree / ntok,
        'nll_ref': ref_nll / ntok, 'nll_int8': q_nll / ntok,
        'greedy': gen, 'linear_names_sample': names[:12],
    }
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results',
                        f'dense_int8_oracle_qwen4_g{GROUP}{TAG}.json' if CODE == 'int8' else
                        f'dense_{CODE}_oracle_qwen4{TAG}.json' if CODE in ('int4', 'int4r') else
                        f'dense_stc2_oracle_qwen4{TAG}.json')
    with open(path, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ('greedy',)}, indent=1))
    for g in gen:
        print(g['first_divergence'], g['len_ref'], repr(g['int8'][:120]))


if __name__ == '__main__':
    main()
