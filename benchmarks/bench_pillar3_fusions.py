#!/usr/bin/env python3
"""Pillar 3 exact intra-layer fusions: bit-exact verification and 40-layer CUDA-graph A/B timing.

Tests on RTX 3090 with distinct per-layer HBM buffers:
  1. Producer-side hc_norm fused into hc_inject (40 calls) and fuse2_moe_epilogue (38 calls)
     vs current separate launches (78 Scout_hc_norm calls).
  2. 82-block hc_prep_rows + transposed WU (Hd, G, R) hc_up_mixed (80 modules)
     vs current Scout_hc_prep_rows (130 blocks) + Scout_hc_up_mixed.
  3. Low-contention router: 64-block and 32-block fused router (40 layers)
     vs current 256-block qwen_router_fused.
  4. 2-stream CUDA-graph MoE fork/join: overlapping shared_expert (gu+down) and gateup_quant
     with router (and routed experts proxy) across 40 layers.

Writes benchmarks/results/pillar3_fusions_qwen4.json.
"""
import ctypes
import json
import os
import subprocess

import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CACHE = os.path.expanduser('~/.cache/stcquant')
OUT = os.path.join(ROOT, 'benchmarks', 'results', 'pillar3_fusions_qwen4.json')


def ensure_so(name):
    src = os.path.join(ROOT, 'patches', name + '.cu')
    so = os.path.join(CACHE, f'lib{name}.so')
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        nvcc = '/opt/cuda/bin/nvcc' if os.path.exists('/opt/cuda/bin/nvcc') else 'nvcc'
        subprocess.run([nvcc, '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', src, '-o', so], check=True)
    return ctypes.CDLL(so)


def load_libs():
    f3 = ensure_so('fuse3_kernels')
    f3.launch_fuse3_hc_inject_norm.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_float] + [ctypes.c_void_p] * 3
        + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    )
    f3.launch_fuse3_moe_epilogue_norm_4b.argtypes = (
        [ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_float] + [ctypes.c_void_p] * 3
        + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    f3.launch_fuse3_hc_prep_rows_82.argtypes = (
        [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    )
    f3.launch_fuse3_hc_up_mixed_T.argtypes = (
        [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    )
    f3.launch_fuse3_router_64b.argtypes = (
        [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    f3.launch_fuse3_router_32b.argtypes = (
        [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )

    sh = ensure_so('Scout_hyper_proto')
    sh.launch_Scout_hc_norm.argtypes = (
        [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float] + [ctypes.c_void_p] * 2
        + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    )
    sh.launch_Scout_hc_prep_rows.argtypes = (
        [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    )
    sh.launch_Scout_hc_up_mixed.argtypes = (
        [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    )

    qh = ensure_so('qwen_hyper')
    qh.launch_hc_inject.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]

    me = ensure_so('fuse2_moe_epilogue')
    me.launch_fuse2_moe_epilogue.argtypes = (
        [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    )

    rt = ensure_so('qwen_router')
    rt.launch_qwen_router_fused.argtypes = (
        [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )

    se = ensure_so('qwen_shared_expert')
    se.launch_shared_expert.argtypes = (
        [ctypes.c_void_p] * 9 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )

    eq = ensure_so('fuse2_expert_quant')
    eq.launch_fuse2_expert_gateup_quant.argtypes = (
        [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    )
    return f3, sh, qh, me, rt, se, eq


def bench_graph(fn, reps=40, trials=7):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(stream)
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        fn(stream)
    stream.synchronize()
    ms = []
    for _ in range(trials):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        ms.append(s.elapsed_time(e) / reps)
    ms.sort()
    return round(ms[len(ms) // 2], 4), [round(x, 4) for x in ms]


@torch.no_grad()
def main():
    torch.manual_seed(0)
    dev = torch.device('cuda')
    f3, sh, qh, me, rt, se, eq = load_libs()

    # Warm GPU clocks
    a = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev)
    for _ in range(100):
        b = a @ a
    torch.cuda.synchronize()
    del a, b

    G, Hd, R, H, S, E = 4, 2048, 256, 8192, 8, 256
    EPS = 1e-6
    st0 = torch.cuda.current_stream().cuda_stream
    res = {'gpu': torch.cuda.get_device_name(0), 'exactness': {}, 'timings_ms_per_token': {}}

    # ---- 1. Producer-side hc_norm: inject_norm (40 calls) & moe_epilogue_norm (38 calls) ----
    # Exactness sweep (50 random calls, both bf16 and fp32 NW)
    inj_exact = moe_exact = True
    for t in range(50):
        wf32 = t % 2
        X = (torch.randn(H, device=dev) * 0.5).to(torch.bfloat16)
        HS = (torch.randn(Hd, device=dev) * 0.5).to(torch.bfloat16)
        W = (torch.randn(G, device=dev) * 0.5).to(torch.bfloat16)
        NW = (torch.randn(H, device=dev) * 0.1).to(torch.float32 if wf32 else torch.bfloat16)
        OUT1, OUT2 = torch.empty_like(X), torch.empty_like(X)
        HN1, HN2 = torch.empty_like(X), torch.empty_like(X)
        RS1, RS2 = torch.empty(G, dtype=torch.float32, device=dev), torch.empty(G, dtype=torch.float32, device=dev)
        qh.launch_hc_inject(X.data_ptr(), HS.data_ptr(), W.data_ptr(), OUT1.data_ptr(), Hd, G, st0)
        sh.launch_Scout_hc_norm(OUT1.data_ptr(), NW.data_ptr(), wf32, EPS, HN1.data_ptr(), RS1.data_ptr(), Hd, G, st0)
        f3.launch_fuse3_hc_inject_norm(X.data_ptr(), HS.data_ptr(), W.data_ptr(), NW.data_ptr(), wf32, EPS,
                                       OUT2.data_ptr(), HN2.data_ptr(), RS2.data_ptr(), Hd, G, st0)
        torch.cuda.synchronize()
        inj_exact &= bool(torch.equal(OUT1, OUT2) and torch.equal(HN1, HN2) and torch.equal(RS1, RS2))

        Y = torch.randn(S, Hd, dtype=torch.float32, device=dev) * 0.5
        Wm = (torch.rand(S, device=dev)).to(torch.bfloat16)
        Gg = (torch.randn(1, device=dev)).to(torch.bfloat16)
        SH = (torch.randn(Hd, device=dev) * 0.5).to(torch.bfloat16)
        me.launch_fuse2_moe_epilogue(Y.data_ptr(), Wm.data_ptr(), Gg.data_ptr(), SH.data_ptr(),
                                     X.data_ptr(), W.data_ptr(), OUT1.data_ptr(), 1, S, Hd, G, st0)
        sh.launch_Scout_hc_norm(OUT1.data_ptr(), NW.data_ptr(), wf32, EPS, HN1.data_ptr(), RS1.data_ptr(), Hd, G, st0)
        f3.launch_fuse3_moe_epilogue_norm_4b(Y.data_ptr(), Wm.data_ptr(), Gg.data_ptr(), SH.data_ptr(),
                                             X.data_ptr(), W.data_ptr(), NW.data_ptr(), wf32, EPS,
                                             OUT2.data_ptr(), HN2.data_ptr(), RS2.data_ptr(), S, Hd, G, st0)
        torch.cuda.synchronize()
        moe_exact &= bool(torch.equal(OUT1, OUT2) and torch.equal(HN1, HN2) and torch.equal(RS1, RS2))

    assert inj_exact and moe_exact, f"Bit-exactness failed: inj={inj_exact} moe={moe_exact}"
    res['exactness']['producer_hc_norm'] = {'inject_norm_50_bit_identical': inj_exact,
                                            'moe_epilogue_norm_50_bit_identical': moe_exact}

    # Timing 40 inject+norm + 38 moe_epilogue+norm with distinct NW/buffers
    N_INJ, N_MOE = 40, 38
    inj_bufs = [{
        'X': torch.randn(H, dtype=torch.bfloat16, device=dev),
        'HS': torch.randn(Hd, dtype=torch.bfloat16, device=dev),
        'W': torch.randn(G, dtype=torch.bfloat16, device=dev),
        'NW': torch.randn(H, dtype=torch.bfloat16, device=dev),
        'OUT': torch.empty(H, dtype=torch.bfloat16, device=dev),
        'HN': torch.empty(H, dtype=torch.bfloat16, device=dev),
        'RS': torch.empty(G, dtype=torch.float32, device=dev),
    } for _ in range(N_INJ)]
    moe_bufs = [{
        'Y': torch.randn(S, Hd, dtype=torch.float32, device=dev),
        'Wm': torch.rand(S, dtype=torch.bfloat16, device=dev),
        'Gg': torch.randn(1, dtype=torch.bfloat16, device=dev),
        'SH': torch.randn(Hd, dtype=torch.bfloat16, device=dev),
        'X': torch.randn(H, dtype=torch.bfloat16, device=dev),
        'W': torch.randn(G, dtype=torch.bfloat16, device=dev),
        'NW': torch.randn(H, dtype=torch.bfloat16, device=dev),
        'OUT': torch.empty(H, dtype=torch.bfloat16, device=dev),
        'HN': torch.empty(H, dtype=torch.bfloat16, device=dev),
        'RS': torch.empty(G, dtype=torch.float32, device=dev),
    } for _ in range(N_MOE)]

    def run_inj_sep(s):
        st = s.cuda_stream
        for b in inj_bufs:
            qh.launch_hc_inject(b['X'].data_ptr(), b['HS'].data_ptr(), b['W'].data_ptr(), b['OUT'].data_ptr(), Hd, G, st)
            sh.launch_Scout_hc_norm(b['OUT'].data_ptr(), b['NW'].data_ptr(), 0, EPS, b['HN'].data_ptr(), b['RS'].data_ptr(), Hd, G, st)

    def run_inj_fused(s):
        st = s.cuda_stream
        for b in inj_bufs:
            f3.launch_fuse3_hc_inject_norm(b['X'].data_ptr(), b['HS'].data_ptr(), b['W'].data_ptr(),
                                           b['NW'].data_ptr(), 0, EPS, b['OUT'].data_ptr(),
                                           b['HN'].data_ptr(), b['RS'].data_ptr(), Hd, G, st)

    def run_moe_sep(s):
        st = s.cuda_stream
        for b in moe_bufs:
            me.launch_fuse2_moe_epilogue(b['Y'].data_ptr(), b['Wm'].data_ptr(), b['Gg'].data_ptr(), b['SH'].data_ptr(),
                                         b['X'].data_ptr(), b['W'].data_ptr(), b['OUT'].data_ptr(), 1, S, Hd, G, st)
            sh.launch_Scout_hc_norm(b['OUT'].data_ptr(), b['NW'].data_ptr(), 0, EPS, b['HN'].data_ptr(), b['RS'].data_ptr(), Hd, G, st)

    def run_moe_fused(s):
        st = s.cuda_stream
        for b in moe_bufs:
            f3.launch_fuse3_moe_epilogue_norm_4b(b['Y'].data_ptr(), b['Wm'].data_ptr(), b['Gg'].data_ptr(),
                                                 b['SH'].data_ptr(), b['X'].data_ptr(), b['W'].data_ptr(),
                                                 b['NW'].data_ptr(), 0, EPS, b['OUT'].data_ptr(),
                                                 b['HN'].data_ptr(), b['RS'].data_ptr(), S, Hd, G, st)

    t_inj_sep, _ = bench_graph(run_inj_sep)
    t_inj_fus, _ = bench_graph(run_inj_fused)
    t_moe_sep, _ = bench_graph(run_moe_sep)
    t_moe_fus, _ = bench_graph(run_moe_fused)
    res['timings_ms_per_token']['producer_hc_norm'] = {
        'inject_40_sep_ms': t_inj_sep, 'inject_40_fused_ms': t_inj_fus,
        'inject_saved_ms': round(t_inj_sep - t_inj_fus, 4),
        'moe_38_sep_ms': t_moe_sep, 'moe_38_fused_ms': t_moe_fus,
        'moe_saved_ms': round(t_moe_sep - t_moe_fus, 4),
        'total_saved_ms': round((t_inj_sep - t_inj_fus) + (t_moe_sep - t_moe_fus), 4),
    }
    print(f"[1] Producer hc_norm: inject 40 {t_inj_sep:.3f}->{t_inj_fus:.3f}ms "
          f"(save {t_inj_sep - t_inj_fus:.3f}), moe 38 {t_moe_sep:.3f}->{t_moe_fus:.3f}ms "
          f"(save {t_moe_sep - t_moe_fus:.3f}), total save {(t_inj_sep-t_inj_fus)+(t_moe_sep-t_moe_fus):.3f}ms",
          flush=True)
    del inj_bufs, moe_bufs
    torch.cuda.empty_cache()

    # ---- 2. 82-block hc_prep_rows + transposed WU hc_up_mixed (80 distinct modules, 345 MB) ----
    mods = []
    for _ in range(80):
        WU = torch.randint(-127, 128, (H, R), dtype=torch.int8, device=dev)
        SU = (0.01 * torch.rand(H, device=dev) + 1e-4).float()
        WU_T = WU.view(G, Hd, R).permute(1, 0, 2).contiguous().view(H, R)
        SU_T = SU.view(G, Hd).permute(1, 0).contiguous().view(H)
        mods.append({
            'HN': (torch.randn(H, device=dev) * 0.5).to(torch.bfloat16),
            'WD': torch.randint(-127, 128, (R, H), dtype=torch.int8, device=dev),
            'SD': (0.01 * torch.rand(R, device=dev) + 1e-4).float(),
            'WI': torch.randint(-127, 128, (G, H), dtype=torch.int8, device=dev),
            'SI': (0.01 * torch.rand(G, device=dev) + 1e-4).float(),
            'WU': WU, 'SU': SU, 'WU_T': WU_T, 'SU_T': SU_T,
            'M1': torch.empty(R, dtype=torch.bfloat16, device=dev),
            'M2': torch.empty(R, dtype=torch.bfloat16, device=dev),
            'I1': torch.empty(G, dtype=torch.bfloat16, device=dev),
            'I2': torch.empty(G, dtype=torch.bfloat16, device=dev),
            'O1': torch.empty(Hd, dtype=torch.bfloat16, device=dev),
            'O2': torch.empty(Hd, dtype=torch.bfloat16, device=dev),
        })
    # Exactness check on all 80 modules
    prep_exact = up_exact = True
    for m in mods:
        sh.launch_Scout_hc_prep_rows(m['HN'].data_ptr(), m['WD'].data_ptr(), m['SD'].data_ptr(),
                                     m['WI'].data_ptr(), m['SI'].data_ptr(), m['M1'].data_ptr(),
                                     m['I1'].data_ptr(), H, R, G, 1.0 / G, st0)
        f3.launch_fuse3_hc_prep_rows_82(m['HN'].data_ptr(), m['WD'].data_ptr(), m['SD'].data_ptr(),
                                        m['WI'].data_ptr(), m['SI'].data_ptr(), m['M2'].data_ptr(),
                                        m['I2'].data_ptr(), H, R, G, 1.0 / G, st0)
        sh.launch_Scout_hc_up_mixed(m['M1'].data_ptr(), m['WU'].data_ptr(), m['SU'].data_ptr(),
                                    m['HN'].data_ptr(), m['O1'].data_ptr(), R, Hd, G, 1.0 / G, st0)
        f3.launch_fuse3_hc_up_mixed_T(m['M2'].data_ptr(), m['WU_T'].data_ptr(), m['SU_T'].data_ptr(),
                                      m['HN'].data_ptr(), m['O2'].data_ptr(), R, Hd, G, 1.0 / G, st0)
    torch.cuda.synchronize()
    for m in mods:
        prep_exact &= bool(torch.equal(m['M1'], m['M2']) and torch.equal(m['I1'], m['I2']))
        up_exact &= bool(torch.equal(m['O1'], m['O2']))
    assert prep_exact and up_exact
    res['exactness']['hyper_prep82_upT'] = {'prep82_80_bit_identical': prep_exact,
                                            'up_mixed_T_80_bit_identical': up_exact}

    t_prep_old, _ = bench_graph(lambda s: [sh.launch_Scout_hc_prep_rows(
        m['HN'].data_ptr(), m['WD'].data_ptr(), m['SD'].data_ptr(), m['WI'].data_ptr(),
        m['SI'].data_ptr(), m['M1'].data_ptr(), m['I1'].data_ptr(), H, R, G, 1.0 / G, s.cuda_stream) for m in mods])
    t_prep_82, _ = bench_graph(lambda s: [f3.launch_fuse3_hc_prep_rows_82(
        m['HN'].data_ptr(), m['WD'].data_ptr(), m['SD'].data_ptr(), m['WI'].data_ptr(),
        m['SI'].data_ptr(), m['M2'].data_ptr(), m['I2'].data_ptr(), H, R, G, 1.0 / G, s.cuda_stream) for m in mods])
    t_up_old, _ = bench_graph(lambda s: [sh.launch_Scout_hc_up_mixed(
        m['M1'].data_ptr(), m['WU'].data_ptr(), m['SU'].data_ptr(), m['HN'].data_ptr(),
        m['O1'].data_ptr(), R, Hd, G, 1.0 / G, s.cuda_stream) for m in mods])
    t_up_T, _ = bench_graph(lambda s: [f3.launch_fuse3_hc_up_mixed_T(
        m['M2'].data_ptr(), m['WU_T'].data_ptr(), m['SU_T'].data_ptr(), m['HN'].data_ptr(),
        m['O2'].data_ptr(), R, Hd, G, 1.0 / G, s.cuda_stream) for m in mods])

    res['timings_ms_per_token']['hyper_80'] = {
        'prep_old_130b_ms': t_prep_old, 'prep_new_82b_ms': t_prep_82,
        'prep_saved_ms': round(t_prep_old - t_prep_82, 4),
        'up_old_strided_ms': t_up_old, 'up_new_transposed_ms': t_up_T,
        'up_saved_ms': round(t_up_old - t_up_T, 4),
        'total_saved_ms': round((t_prep_old - t_prep_82) + (t_up_old - t_up_T), 4),
    }
    print(f"[2] Hyper 80: prep {t_prep_old:.3f}->{t_prep_82:.3f}ms, "
          f"up_mixed {t_up_old:.3f}->{t_up_T:.3f}ms, total save {(t_prep_old-t_prep_82)+(t_up_old-t_up_T):.3f}ms",
          flush=True)
    del mods
    torch.cuda.empty_cache()

    # ---- 3. Router 256b vs 64b vs 32b (40 distinct layers, 42 MB) ----
    r_mods = [{
        'H': (torch.randn(Hd, device=dev) * 0.5).to(torch.bfloat16),
        'W': (torch.randn(E, Hd, device=dev) * 0.05).to(torch.bfloat16),
        'L0': torch.empty(E, dtype=torch.bfloat16, device=dev),
        'L64': torch.empty(E, dtype=torch.bfloat16, device=dev),
        'L32': torch.empty(E, dtype=torch.bfloat16, device=dev),
        'S0': torch.empty(8, dtype=torch.bfloat16, device=dev),
        'S64': torch.empty(8, dtype=torch.bfloat16, device=dev),
        'S32': torch.empty(8, dtype=torch.bfloat16, device=dev),
        'I0': torch.empty(8, dtype=torch.int64, device=dev),
        'I64': torch.empty(8, dtype=torch.int64, device=dev),
        'I32': torch.empty(8, dtype=torch.int64, device=dev),
        'cnt': torch.zeros(1, dtype=torch.int32, device=dev),
    } for _ in range(40)]
    eq_idx64 = eq_idx32 = eq_sc64 = eq_sc32 = 0
    for m in r_mods:
        rt.launch_qwen_router_fused(m['H'].data_ptr(), m['W'].data_ptr(), m['L0'].data_ptr(),
                                    m['S0'].data_ptr(), m['I0'].data_ptr(), m['cnt'].data_ptr(), Hd, E, 1, st0)
        f3.launch_fuse3_router_64b(m['H'].data_ptr(), m['W'].data_ptr(), m['L64'].data_ptr(),
                                   m['S64'].data_ptr(), m['I64'].data_ptr(), m['cnt'].data_ptr(), Hd, E, 1, st0)
        f3.launch_fuse3_router_32b(m['H'].data_ptr(), m['W'].data_ptr(), m['L32'].data_ptr(),
                                   m['S32'].data_ptr(), m['I32'].data_ptr(), m['cnt'].data_ptr(), Hd, E, 1, st0)
    torch.cuda.synchronize()
    for m in r_mods:
        eq_idx64 += int(torch.equal(m['I0'], m['I64']))
        eq_idx32 += int(torch.equal(m['I0'], m['I32']))
        eq_sc64 += int(torch.equal(m['S0'], m['S64']))
        eq_sc32 += int(torch.equal(m['S0'], m['S32']))
    res['exactness']['router_40'] = {
        '64b_idx_exact_of_40': eq_idx64, '64b_scores_exact_of_40': eq_sc64,
        '32b_idx_exact_of_40': eq_idx32, '32b_scores_exact_of_40': eq_sc32,
    }
    t_r256, _ = bench_graph(lambda s: [rt.launch_qwen_router_fused(
        m['H'].data_ptr(), m['W'].data_ptr(), m['L0'].data_ptr(), m['S0'].data_ptr(),
        m['I0'].data_ptr(), m['cnt'].data_ptr(), Hd, E, 1, s.cuda_stream) for m in r_mods])
    t_r64, _ = bench_graph(lambda s: [f3.launch_fuse3_router_64b(
        m['H'].data_ptr(), m['W'].data_ptr(), m['L64'].data_ptr(), m['S64'].data_ptr(),
        m['I64'].data_ptr(), m['cnt'].data_ptr(), Hd, E, 1, s.cuda_stream) for m in r_mods])
    t_r32, _ = bench_graph(lambda s: [f3.launch_fuse3_router_32b(
        m['H'].data_ptr(), m['W'].data_ptr(), m['L32'].data_ptr(), m['S32'].data_ptr(),
        m['I32'].data_ptr(), m['cnt'].data_ptr(), Hd, E, 1, s.cuda_stream) for m in r_mods])
    res['timings_ms_per_token']['router_40'] = {
        '256b_ms': t_r256, '64b_ms': t_r64, '32b_ms': t_r32,
        'best_saved_ms': round(t_r256 - min(t_r64, t_r32), 4),
    }
    print(f"[3] Router 40: 256b={t_r256:.3f}ms, 64b={t_r64:.3f}ms, 32b={t_r32:.3f}ms "
          f"(idx match 64b={eq_idx64}/40 32b={eq_idx32}/40)", flush=True)

    # ---- 4. 2-stream CUDA-graph MoE fork/join (40 layers: router + gateup_quant + shared_expert) ----
    NI = 512
    S1 = torch.ones(128, dtype=torch.float32, device=dev)
    S2 = torch.ones(128, dtype=torch.float32, device=dev)
    s_mods = [{
        'QGU': torch.randint(-127, 128, (2 * NI, Hd), dtype=torch.int8, device=dev),
        'SGU': torch.ones(2 * NI, dtype=torch.float32, device=dev) * 0.01,
        'WG': torch.randn(Hd, dtype=torch.bfloat16, device=dev),
        'QD': torch.randint(-127, 128, (Hd, NI), dtype=torch.int8, device=dev),
        'SD': torch.ones(Hd, dtype=torch.float32, device=dev) * 0.01,
        'GU': torch.empty(2 * NI, dtype=torch.bfloat16, device=dev),
        'GATE': torch.empty(1, dtype=torch.bfloat16, device=dev),
        'Y': torch.empty(Hd, dtype=torch.bfloat16, device=dev),
        'XP': torch.empty(16 * 32, dtype=torch.int32, device=dev),
        'XS': torch.empty(16, dtype=torch.int32, device=dev),
        'XSC': torch.empty(16, dtype=torch.float32, device=dev),
    } for _ in range(40)]

    stream_b = torch.cuda.Stream()
    ev_fork = [torch.cuda.Event() for _ in range(40)]
    ev_join = [torch.cuda.Event() for _ in range(40)]

    def run_moe_seq_256(s):
        st = s.cuda_stream
        for rm, sm in zip(r_mods, s_mods):
            se.launch_shared_expert(sm['QGU'].data_ptr(), sm['SGU'].data_ptr(), sm['WG'].data_ptr(),
                                    sm['QD'].data_ptr(), sm['SD'].data_ptr(), rm['H'].data_ptr(),
                                    sm['GU'].data_ptr(), sm['GATE'].data_ptr(), sm['Y'].data_ptr(),
                                    Hd, NI, Hd, st)
            rt.launch_qwen_router_fused(rm['H'].data_ptr(), rm['W'].data_ptr(), rm['L0'].data_ptr(),
                                        rm['S0'].data_ptr(), rm['I0'].data_ptr(), rm['cnt'].data_ptr(),
                                        Hd, E, 1, st)
            eq.launch_fuse2_expert_gateup_quant(rm['H'].data_ptr(), S1.data_ptr(), S2.data_ptr(),
                                                sm['XP'].data_ptr(), sm['XS'].data_ptr(),
                                                sm['XSC'].data_ptr(), 1, Hd, st)

    def run_moe_seq_64(s):
        st = s.cuda_stream
        for rm, sm in zip(r_mods, s_mods):
            se.launch_shared_expert(sm['QGU'].data_ptr(), sm['SGU'].data_ptr(), sm['WG'].data_ptr(),
                                    sm['QD'].data_ptr(), sm['SD'].data_ptr(), rm['H'].data_ptr(),
                                    sm['GU'].data_ptr(), sm['GATE'].data_ptr(), sm['Y'].data_ptr(),
                                    Hd, NI, Hd, st)
            f3.launch_fuse3_router_64b(rm['H'].data_ptr(), rm['W'].data_ptr(), rm['L64'].data_ptr(),
                                       rm['S64'].data_ptr(), rm['I64'].data_ptr(), rm['cnt'].data_ptr(),
                                       Hd, E, 1, st)
            eq.launch_fuse2_expert_gateup_quant(rm['H'].data_ptr(), S1.data_ptr(), S2.data_ptr(),
                                                sm['XP'].data_ptr(), sm['XS'].data_ptr(),
                                                sm['XSC'].data_ptr(), 1, Hd, st)

    def run_moe_fork_64(s):
        st1 = s.cuda_stream
        st2 = stream_b.cuda_stream
        for idx, (rm, sm) in enumerate(zip(r_mods, s_mods)):
            ev_fork[idx].record(s)
            stream_b.wait_event(ev_fork[idx])
            # Stream 1: router + gateup_quant
            f3.launch_fuse3_router_64b(rm['H'].data_ptr(), rm['W'].data_ptr(), rm['L64'].data_ptr(),
                                       rm['S64'].data_ptr(), rm['I64'].data_ptr(), rm['cnt'].data_ptr(),
                                       Hd, E, 1, st1)
            eq.launch_fuse2_expert_gateup_quant(rm['H'].data_ptr(), S1.data_ptr(), S2.data_ptr(),
                                                sm['XP'].data_ptr(), sm['XS'].data_ptr(),
                                                sm['XSC'].data_ptr(), 1, Hd, st1)
            # Stream 2: shared_expert (gu + down) in parallel!
            se.launch_shared_expert(sm['QGU'].data_ptr(), sm['SGU'].data_ptr(), sm['WG'].data_ptr(),
                                    sm['QD'].data_ptr(), sm['SD'].data_ptr(), rm['H'].data_ptr(),
                                    sm['GU'].data_ptr(), sm['GATE'].data_ptr(), sm['Y'].data_ptr(),
                                    Hd, NI, Hd, st2)
            ev_join[idx].record(stream_b)
            s.wait_event(ev_join[idx])

    t_m_seq256, _ = bench_graph(run_moe_seq_256)
    t_m_seq64, _ = bench_graph(run_moe_seq_64)
    t_m_fork64, _ = bench_graph(run_moe_fork_64)
    res['timings_ms_per_token']['moe_front_40'] = {
        'seq_256b_ms': t_m_seq256,
        'seq_64b_ms': t_m_seq64,
        'fork_2stream_64b_ms': t_m_fork64,
        'saved_fork_vs_seq256_ms': round(t_m_seq256 - t_m_fork64, 4),
        'saved_fork_vs_seq64_ms': round(t_m_seq64 - t_m_fork64, 4),
    }
    print(f"[4] MoE front 40 (shared+router+quant): seq256={t_m_seq256:.3f}ms, "
          f"seq64={t_m_seq64:.3f}ms, 2stream_fork64={t_m_fork64:.3f}ms "
          f"(save vs seq256: {t_m_seq256 - t_m_fork64:.3f}ms)", flush=True)

    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    print(f"Wrote {OUT}", flush=True)


if __name__ == '__main__':
    main()
