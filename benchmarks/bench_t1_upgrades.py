#!/usr/bin/env python3
"""A/B parity and speed test for T=1 upgrades:
  - FUSE_HYPER_TC (patches/hyper_tc_multi.cu SK=16 in patch_hyper_int8)
  - FUSE_ATTN_MASKLESS (patches/attn_verify_multi.cu maskless T=1 in patch_attn_decode)

Writes benchmarks/results/t1_upgrades_qwen4.json.
"""
import json
import os
import sys
import time

import torch
from transformers import AutoTokenizer

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402

MODEL_DIR = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
OUT = os.path.join(ROOT, 'benchmarks', 'results', 't1_upgrades_qwen4.json')


@torch.no_grad()
def run_cfg(model, ids, n_decode, device, reps=3):
    L = int(ids.shape[1])
    ms_list = []
    gen_out = None
    for r in range(reps):
        cache, first = rq._prefill_static(model, {'input_ids': ids}, L, device, L + n_decode + 16)
        sess = rq.GraphDecodeSession(model, device, cache)
        sess.capture(first, L)
        gen = [first]
        cur = first
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for s in range(n_decode - 1):
            cur = sess.step(cur, L + s)
            gen.append(cur)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / (n_decode - 1)
        ms_list.append(round(dt, 4))
        if r == 0:
            gen_out = gen
    ms_sorted = sorted(ms_list)
    med = ms_sorted[len(ms_sorted) // 2]
    return gen_out, {
        'ms_per_tok': med,
        'tok_s': round(1000.0 / med, 2),
        'ms_all': ms_list,
    }


def main():
    device = torch.device('cuda')
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=device)
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
    model = rq.load_model(MODEL_DIR, device, vision=False).eval()
    rq.patch_dense_int8(model)

    ids = tok(rq.BENCH_TEXT * 40, return_tensors='pt').input_ids[:, :512].to(device)
    configs = [
        ('base', False, False),
        ('attn_maskless', False, True),
        ('hyper_tc', True, False),
        ('both', True, True),
    ]
    res = {'gpu': torch.cuda.get_device_name(0), 'configs': {}}
    ref_gen = None
    for name, htc, am in configs:
        rq.FUSE['hyper_tc'] = htc
        rq.FUSE['attn_maskless'] = am
        gen, st = run_cfg(model, ids, 128, device, reps=3)
        if ref_gen is None:
            ref_gen = gen
            st['exact_vs_base'] = True
            st['first_div'] = len(gen)
        else:
            div = next((i for i in range(len(gen)) if gen[i] != ref_gen[i]), len(gen))
            st['exact_vs_base'] = (gen == ref_gen)
            st['first_div'] = div
        res['configs'][name] = st
        print(f"{name:14s}: {st['ms_per_tok']:.4f} ms/tok ({st['tok_s']:.2f} tok/s) "
              f"all={st['ms_all']} | exact={st['exact_vs_base']} (div@{st['first_div']}/128)", flush=True)

    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    print("Wrote", OUT)


if __name__ == '__main__':
    main()
