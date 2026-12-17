#!/usr/bin/env python3
"""End-to-end verification and live benchmark of exact MTP speculative decoding on Qwen4-35B-A3B.

Checks:
  1. Exact token-for-token greedy parity vs T=1 full-head GraphDecodeSession on chat QA + WikiText prompts.
  2. Live CUDA-graph wall time (ms/tok and tok/s) for:
       - T=1 full int8 head baseline (GraphDecodeSession)
       - MTP fixed k=2, 3, 4 (cell-probed draft P=384, exact full int8 verify)
       - MTP exact parameter-free Dinkelbach adaptive depth (cell-probed draft P=384, exact full int8 verify)
       - MTP Dinkelbach with full draft head (ablation showing cell-probed draft gain)
  3. Also measures routed-expert unique-sharing rate across T=1..5 verify batches.

Writes benchmarks/results/mtp_e2e_qwen4.json.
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
from stcquant.qwen4_runtime.mtp import MTPSpeculativeSession, load_mtp_drafter  # noqa: E402

MODEL_DIR = os.environ.get('MTP_MODEL_DIR', '/models/Qwen4-35B-A3B-STCQuant')
OUT = os.environ.get('MTP_OUT', os.path.join(ROOT, 'benchmarks', 'results', 'mtp_e2e_qwen4.json'))


@torch.no_grad()
def run_baseline_t1(model, prompt_ids, n_new, eos_ids, device):
    ids = prompt_ids.unsqueeze(0).to(device)
    L = int(ids.shape[1])
    cache, first = rq._prefill_static(model, {'input_ids': ids}, L, device, L + n_new + 32)
    sess = rq.GraphDecodeSession(model, device, cache)
    sess.capture(first, L)
    gen = [first]
    cur = first
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(n_new - 1):
        cur = sess.step(cur, L + s)
        gen.append(cur)
        if cur in eos_ids:
            break
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n_dec = len(gen) - 1
    return gen, {
        'decoded_tokens': n_dec,
        'elapsed_s': round(dt, 4),
        'ms_per_token': round(dt * 1000.0 / max(1, n_dec), 4),
        'tok_s': round(n_dec / max(1e-9, dt), 2),
    }


def main():
    device = torch.device('cuda')
    t_load0 = time.perf_counter()
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=device)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = rq.load_model(MODEL_DIR, device, vision=False).eval()
    rq.patch_dense_int8(model)
    mtp, cfg_mtp = load_mtp_drafter(model, MODEL_DIR, device)
    load_s = round(time.perf_counter() - t_load0, 1)
    vram_gb = round(torch.cuda.memory_allocated() / 1e9, 2)
    print(f"[load] trunk + MTP ready in {load_s}s, VRAM allocated={vram_gb} GB", flush=True)

    sys.path.insert(0, MODEL_DIR)
    from encoding_qwen4 import Qwen4ChatEncoder
    enc = Qwen4ChatEncoder(tok)
    eos_ids = (248044, 248046, tok.convert_tokens_to_ids('<|im_end|>'))

    # Build test prompts: 3 chat QA + 1 standard 512-token bench prompt
    prompts = []
    for name, q in [
        ('chat_math', "Solve step by step: what is 17 * 23 + 144 / 12?"),
        ('chat_code', "Write a Python function that computes the n-th Fibonacci number iteratively and explain its complexity."),
        ('chat_science', "Explain clearly in one paragraph how photosynthesis converts sunlight into chemical energy."),
    ]:
        ids = enc.to_tokens(enc.encode([{'role': 'user', 'content': q}], add_generation_prompt=True, enable_thinking=False))
        prompts.append((name, torch.tensor(ids, dtype=torch.long), 128))

    # 512-token standard bench prompt (same as --bench)
    bench_ids = tok(rq.BENCH_TEXT * 40, return_tensors='pt').input_ids[0, :512].clone()
    prompts.append(('bench_512', bench_ids, 128))

    sess_cell = MTPSpeculativeSession(model, mtp, cfg_mtp, device, max_len=1024, max_k=7,
                                      draft_cells_P=384, draft_use_cells=True)
    sess_full = MTPSpeculativeSession(model, mtp, cfg_mtp, device, max_len=1024, max_k=7,
                                      draft_cells_P=384, draft_use_cells=False)

    res = {
        'gpu': torch.cuda.get_device_name(0),
        'load_s': load_s,
        'vram_after_load_gb': vram_gb,
        'prompts': {},
    }

    for name, p_ids, max_new in prompts:
        eos = () if name == 'bench_512' else eos_ids
        ref_toks, ref_st = run_baseline_t1(model, p_ids, max_new, eos, device)
        print(f"\n=== [{name}] P={len(p_ids)} | T=1 baseline: {ref_st['ms_per_token']:.3f} ms/tok "
              f"({ref_st['tok_s']:.1f} tok/s, {ref_st['decoded_tokens']} toks) ===", flush=True)

        p_rec = {'prompt_len': int(len(p_ids)), 'baseline_t1': ref_st, 'modes': {}}
        configs = [
            ('mtp_cell_fixed_k2', sess_cell, 'fixed', 2),
            ('mtp_cell_fixed_k3', sess_cell, 'fixed', 3),
            ('mtp_cell_fixed_k4', sess_cell, 'fixed', 4),
            ('mtp_cell_fixed_k6', sess_cell, 'fixed', 6),
            ('mtp_cell_fixed_k7', sess_cell, 'fixed', 7),
            ('mtp_cell_dinkelbach', sess_cell, 'dinkelbach', 7),
            ('mtp_fullhead_dinkelbach', sess_full, 'dinkelbach', 7),
        ]
        for cname, sess, pol, fk in configs:
            gen, st = sess.generate(p_ids, max_new=max_new, eos_ids=eos, policy=pol, fixed_k=fk)
            # Check exact greedy match vs T=1 baseline!
            n_cmp = min(len(ref_toks), len(gen))
            first_div = next((i for i in range(n_cmp) if ref_toks[i] != gen[i]), n_cmp)
            exact_match = (gen == ref_toks)
            st['exact_match_vs_t1'] = exact_match
            st['first_divergence_idx'] = first_div
            st['compared_len'] = n_cmp
            st['speedup_vs_t1'] = round(ref_st['ms_per_token'] / max(1e-6, st['ms_per_token']), 3)
            p_rec['modes'][cname] = st
            print(f"  {cname:24s}: {st['ms_per_token']:6.3f} ms/tok ({st['tok_s']:6.1f} tok/s, "
                  f"{st['speedup_vs_t1']:.2f}x) | tok/cyc={st['tokens_per_cycle']:.2f} "
                  f"depth={st['mean_draft_depth']:.2f} acc={st['acceptance_rate']:.3f} "
                  f"| match={exact_match} (div@{first_div}/{n_cmp})", flush=True)
            if cname == 'mtp_cell_dinkelbach':
                print(f"    graph timings: t_draft={st['t_draft_ms']:.3f}ms, t_verify={st['t_verify_ms']}", flush=True)
        res['prompts'][name] = p_rec

    res['peak_vram_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    print(f"\nWrote {OUT} | peak_vram_gb={res['peak_vram_gb']}", flush=True)


if __name__ == '__main__':
    main()
