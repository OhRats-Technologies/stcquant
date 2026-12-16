#!/usr/bin/env python3
"""Bit-exact test and CUDA-graph microbenchmark for the fuse2 prototypes.

The script loads the real Qwen4 runner and existing patches once, captures real
decode inputs through forward hooks, verifies each prototype bitwise on 400+
calls, then captures CUDA graphs for the current launch sequence and the fused
prototype over one token's full layer chain. It writes measured timings to
benchmarks/results/fuse2_qwen4.json (or --out).
"""
import argparse
import json
import os
import statistics
import sys

import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import test_fuse2 as ft  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as mq  # noqa: E402


_CLOCK_BUF = None


def _warm_gpu():
    global _CLOCK_BUF
    if _CLOCK_BUF is None:
        _CLOCK_BUF = torch.randn((4096, 4096), dtype=torch.bfloat16, device='cuda')
    for _ in range(50):
        _CLOCK_BUF @ _CLOCK_BUF
    torch.cuda.synchronize()


def _graph_ms(fn, reset_fn=None, reps=100, trials=3, warmup=3):
    _warm_gpu()
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(trials):
        if reset_fn is not None:
            reset_fn()
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        if reset_fn is not None:
            reset_fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            g.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / reps)
    return float(min(times)), float(statistics.median(times)), times


def bench_attention(caps, rmod, lib, device, reps=100, trials=3):
    max_len = 2048
    layers = []
    for li in sorted(caps['att'].keys()):
        rec = caps['att'][li][0]
        meta = caps['att_meta'][li]
        layers.append({
            'li': li,
            'y': rec['y'].contiguous().clone(),
            'cos': rec['cos'].contiguous().clone(),
            'sin': rec['sin'].contiguous().clone(),
            'qw': meta['qw'].clone(), 'kw': meta['kw'].clone(),
            'q_w_f32': meta['q_w_f32'], 'k_w_f32': meta['k_w_f32'],
            'eps_q': meta['eps_q'], 'eps_k': meta['eps_k'],
            'keys': torch.randn((1, 2, max_len, 256), dtype=torch.bfloat16, device=device).contiguous(),
            'values': torch.randn((1, 2, max_len, 256), dtype=torch.bfloat16, device=device).contiguous(),
            'cum': torch.zeros((1,), dtype=torch.int64, device=device),
            'qout': torch.empty((16 * 256,), dtype=torch.bfloat16, device=device),
        })
    def current_fn():
        stream = torch.cuda.current_stream().cuda_stream
        for d in layers:
            y = d['y']
            qg = y[:16 * 512].view(1, 1, 16, 512)
            q_in = qg[..., :256]
            xc = q_in.contiguous()
            qnorm = torch.empty_like(xc)
            rmod.LIBR.launch_qwen_rmsnorm(
                xc.data_ptr(), d['qw'].data_ptr(), qnorm.data_ptr(),
                16, 256, 1, d['q_w_f32'], d['eps_q'], stream)
            kc = y[16 * 2 * 256:(16 * 2 + 2) * 256].view(1, 1, 2, 256)
            knorm = torch.empty_like(kc)
            rmod.LIBR.launch_qwen_rmsnorm(
                kc.data_ptr(), d['kw'].data_ptr(), knorm.data_ptr(),
                2, 256, 1, d['k_w_f32'], d['eps_k'], stream)
            q = qnorm.transpose(1, 2)
            k = knorm.transpose(1, 2)
            v = y[(16 * 2 + 2) * 256:].view(1, 1, 2, 256).transpose(1, 2)
            q_rot, k_rot = mq.apply_rotary_pos_emb(
                q, k, d['cos'].view(1, 1, 64), d['sin'].view(1, 1, 64))
            kv_length = k_rot.shape[-2]
            cache_position = torch.arange(kv_length, device=device) + d['cum']
            d['cum'].add_(kv_length)
            d['keys'].index_copy_(2, cache_position, k_rot)
            d['values'].index_copy_(2, cache_position, v)

    def fused_fn():
        stream = torch.cuda.current_stream().cuda_stream
        for d in layers:
            lib.launch_fuse2_attn_pre(
                d['y'].data_ptr(), d['qw'].data_ptr(), d['kw'].data_ptr(),
                d['q_w_f32'], d['k_w_f32'], d['eps_q'], d['eps_k'],
                d['cos'].data_ptr(), d['sin'].data_ptr(),
                d['keys'].data_ptr(), d['values'].data_ptr(), d['cum'].data_ptr(),
                d['qout'].data_ptr(), 16, 2, max_len, 256, 64, stream)

    def reset():
        for d in layers:
            d['cum'].fill_(0)

    cur = _graph_ms(current_fn, reset, reps, trials)
    fus = _graph_ms(fused_fn, reset, reps, trials)
    return {
        'layers': len(layers),
        'current_launches_per_token': 200,
        'fused_launches_per_token': 10,
        'reps_per_trial': reps,
        'trials': trials,
        'current_ms_per_token': cur[0],
        'current_ms_trials': cur[2],
        'fused_ms_per_token': fus[0],
        'fused_ms_trials': fus[2],
        'saved_ms_per_token': cur[0] - fus[0],
    }


def bench_gdn(caps, rmod, lib, device, reps=100, trials=3):
    layers = []
    for li in sorted(caps['gdn'].keys()):
        rec = caps['gdn'][li][0]
        meta = caps['gdn_meta'][li]
        K = meta['q'].shape[1]
        N = meta['q'].shape[0]
        layers.append({
            'li': li,
            'q': meta['q'], 's': meta['s'],
            'x': rec['x'].reshape(-1).contiguous().clone(),
            'gate': rec['gate'].reshape(-1).contiguous().clone(),
            'w': meta['w'].clone(),
            'w_f32': meta['w_f32'], 'silu': meta['silu'], 'eps': meta['eps'],
            'norm_buf': torch.empty((K,), dtype=torch.bfloat16, device=device),
            'out': torch.empty((N,), dtype=torch.bfloat16, device=device),
            'K': K, 'N': N,
        })
    def current_fn():
        stream = torch.cuda.current_stream().cuda_stream
        for d in layers:
            rmod.LIBR.launch_qwen_rmsnorm_gated(
                d['x'].data_ptr(), d['gate'].data_ptr(), d['w'].data_ptr(),
                d['norm_buf'].data_ptr(), 32, 128, d['silu'], d['w_f32'], d['eps'], stream)
            rmod.LIBD.launch_dense_int8_gemv(
                d['q'].data_ptr(), d['s'].data_ptr(), d['norm_buf'].data_ptr(),
                d['out'].data_ptr(), d['K'], d['N'], stream)

    def fused_fn():
        stream = torch.cuda.current_stream().cuda_stream
        for d in layers:
            lib.launch_fuse2_gated_norm_gemv(
                d['q'].data_ptr(), d['s'].data_ptr(), d['x'].data_ptr(),
                d['gate'].data_ptr(), d['w'].data_ptr(), d['out'].data_ptr(),
                d['K'], d['N'], d['w_f32'], d['silu'], d['eps'], stream)

    cur = _graph_ms(current_fn, None, reps, trials)
    fus = _graph_ms(fused_fn, None, reps, trials)
    return {
        'layers': len(layers),
        'current_launches_per_token': 2 * len(layers),
        'fused_launches_per_token': len(layers),
        'reps_per_trial': reps,
        'trials': trials,
        'current_ms_per_token': cur[0],
        'current_ms_trials': cur[2],
        'fused_ms_per_token': fus[0],
        'fused_ms_trials': fus[2],
        'saved_ms_per_token': cur[0] - fus[0],
    }


def bench_moe(caps, rmod, lib, device, reps=200, trials=3):
    layers = []
    for li in sorted(caps['moe'].keys()):
        rec = caps['moe'][li][0]
        layers.append({
            'li': li,
            'Y': rec['Y'].reshape(-1).contiguous().clone(),
            'w': rec['w_scores'].reshape(-1).contiguous().clone(),
            'gate': rec['gate'].reshape(-1).contiguous().clone(),
            'sh': rec['shared'].reshape(-1).contiguous().clone(),
            'res': rec['res'].reshape(-1).contiguous().clone(),
            'inj': rec['inj'].reshape(-1).contiguous().clone(),
            'tmp': torch.empty((2048,), dtype=torch.bfloat16, device=device),
            'out_cur': torch.empty((4 * 2048,), dtype=torch.bfloat16, device=device),
            'out_fus': torch.empty((4 * 2048,), dtype=torch.bfloat16, device=device),
        })
    def current_fn():
        stream = torch.cuda.current_stream().cuda_stream
        for d in layers:
            rmod.LIBMA.launch_moe_accum_shared(
                d['Y'].data_ptr(), d['w'].data_ptr(), d['gate'].data_ptr(),
                d['sh'].data_ptr(), d['tmp'].data_ptr(), 1, 8, 2048, stream)
            rmod.LIBH.launch_hc_inject(
                d['res'].data_ptr(), d['tmp'].data_ptr(), d['inj'].data_ptr(),
                d['out_cur'].data_ptr(), 2048, 4, stream)

    def fused_fn():
        stream = torch.cuda.current_stream().cuda_stream
        for d in layers:
            lib.launch_fuse2_moe_epilogue(
                d['Y'].data_ptr(), d['w'].data_ptr(), d['gate'].data_ptr(),
                d['sh'].data_ptr(), d['res'].data_ptr(), d['inj'].data_ptr(),
                d['out_fus'].data_ptr(), 1, 8, 2048, 4, stream)

    cur = _graph_ms(current_fn, None, reps, trials)
    fus = _graph_ms(fused_fn, None, reps, trials)
    return {
        'layers': len(layers),
        'current_launches_per_token': 2 * len(layers),
        'fused_launches_per_token': len(layers),
        'reps_per_trial': reps,
        'trials': trials,
        'current_ms_per_token': cur[0],
        'current_ms_trials': cur[2],
        'fused_ms_per_token': fus[0],
        'fused_ms_trials': fus[2],
        'saved_ms_per_token': cur[0] - fus[0],
    }


def bench_expert(caps, rmod, lib, device, reps=100, trials=3):
    # Captured calls are token-major, 40 layers per token; first 40 = one token.
    gu_recs = caps['expert_gu'][:40]
    silu_recs = caps['expert_silu'][:40]
    S0 = rmod.SIGNS[0].detach().to(torch.float32).contiguous()
    S1 = rmod.SIGNS[1].detach().to(torch.float32).contiguous()
    gu_layers = [{
        'x': rec['x'].contiguous().clone(),
        'xp': torch.empty_like(rec['xp']),
        'xs': torch.empty_like(rec['xs']),
        'xsc': torch.empty_like(rec['xsc']),
    } for rec in gu_recs]
    silu_layers = [{
        'gate': rec['gate'], 'up': rec['up'],
        'xp': torch.empty_like(rec['xp']),
        'xs': torch.empty_like(rec['xs']),
        'xsc': torch.empty_like(rec['xsc']),
    } for rec in silu_recs]

    def cur_gu():
        outs = []
        for d in gu_layers:
            outs.append(rmod.rotate128_quantize_int8(
                d['x'].float(), rmod.SIGNS, planes=True))

    def fus_gu():
        stream = torch.cuda.current_stream().cuda_stream
        for d in gu_layers:
            lib.launch_fuse2_expert_gateup_quant(
                d['x'].data_ptr(), S0.data_ptr(), S1.data_ptr(),
                d['xp'].data_ptr(), d['xs'].data_ptr(), d['xsc'].data_ptr(),
                1, 2048, stream)

    def cur_silu():
        outs = []
        for d in silu_layers:
            outs.append(rmod.silu_mul_rotate128_quantize_int8(
                d['gate'], d['up'], rmod.SIGNS, planes=True))

    def fus_silu():
        stream = torch.cuda.current_stream().cuda_stream
        for d in silu_layers:
            lib.launch_fuse2_expert_silu_quant(
                d['gate'].data_ptr(), d['up'].data_ptr(), d['gate'].stride(0),
                S0.data_ptr(), S1.data_ptr(), d['xp'].data_ptr(), d['xs'].data_ptr(),
                d['xsc'].data_ptr(), 8, 512, stream)

    cg = _graph_ms(cur_gu, None, reps, trials)
    fg = _graph_ms(fus_gu, None, reps, trials)
    cs = _graph_ms(cur_silu, None, reps, trials)
    fs = _graph_ms(fus_silu, None, reps, trials)
    return {
        'layers_each': len(gu_layers),
        'reps_per_trial': reps,
        'trials': trials,
        'gateup_quant': {
            'current_launches_per_token': 80,
            'fused_launches_per_token': 40,
            'current_ms_per_token': cg[0],
            'current_ms_trials': cg[2],
            'fused_ms_per_token': fg[0],
            'fused_ms_trials': fg[2],
            'saved_ms_per_token': cg[0] - fg[0],
        },
        'silu_quant': {
            'current_launches_per_token': 120,
            'fused_launches_per_token': 40,
            'current_ms_per_token': cs[0],
            'current_ms_trials': cs[2],
            'fused_ms_per_token': fs[0],
            'fused_ms_trials': fs[2],
            'saved_ms_per_token': cs[0] - fs[0],
        },
        'current_launches_per_token': 200,
        'fused_launches_per_token': 80,
        'current_ms_per_token': cg[0] + cs[0],
        'fused_ms_per_token': fg[0] + fs[0],
        'saved_ms_per_token': (cg[0] + cs[0]) - (fg[0] + fs[0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'benchmarks', 'results', 'fuse2_qwen4.json'))
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--trials', type=int, default=3)
    ap.add_argument('--merge-json', default=None,
                    help='optional JSON object to merge with measurements before writing')
    args = ap.parse_args()
    device = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats()
    model, tok = ft.build_capture_session(device)
    caps = ft.capture_real_inputs(model, tok, device)
    print('[capture]', caps['counts'], flush=True)
    libs, counts = ft.verify_all(caps, ft.r, device)
    print('[bit-exact]', counts, flush=True)
    att = bench_attention(caps, ft.r, libs['attn'], device, reps=args.reps, trials=args.trials)
    print('[bench] attention', att, flush=True)
    gdn = bench_gdn(caps, ft.r, libs['gdn'], device, reps=args.reps, trials=args.trials)
    print('[bench] gdn', gdn, flush=True)
    moe = bench_moe(caps, ft.r, libs['moe'], device, reps=max(args.reps, 200), trials=args.trials)
    print('[bench] moe', moe, flush=True)
    expert = bench_expert(caps, ft.r, libs['expert'], device, reps=args.reps, trials=args.trials)
    print('[bench] expert', expert, flush=True)
    out = {}
    if args.merge_json and os.path.exists(args.merge_json):
        with open(args.merge_json) as f:
            out.update(json.load(f))
    out.setdefault('device', torch.cuda.get_device_name(0))
    out['prototype_bit_exact'] = {
        'calls_per_prototype': counts,
        'captured_inputs': caps['counts'],
        'attn_pre_checked': 'q_rot, k cache, v cache, cumulative counter; bit-identical',
        'gated_norm_gemv_checked': 'out_proj output bit-identical; reference two-launch checked',
        'moe_epilogue_checked': 'final G-stream output bit-identical; reference two-launch checked',
        'expert_quant_checked': 'activation bitplanes, block sums and fp32 scales bit-identical to cast/copy + Triton output',
    }
    out['microbench_cuda_graph_ms_per_token'] = {
        'attention_pre': att,
        'gated_norm_gemv': gdn,
        'moe_epilogue': moe,
        'expert_quant': expert,
    }
    out['timing_note'] = ('Each replay covers all layers of its chain in one token: '
                          '10 attention-pre chains, 30 GDN norm+out_proj chains, '
                          '40 MoE epilogue chains, and 40 expert gate-up quant + 40 silu-down quant chains. Times are minimum of trials of '
                          'CUDA-event graph replay wall time, in ms per token.')
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print('[wrote]', args.out, flush=True)


if __name__ == '__main__':
    main()
