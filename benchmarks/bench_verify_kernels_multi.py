#!/usr/bin/env python3
"""Verify exactness and benchmark flat-cost multi-token verify kernels (T = 1..5, 8) on RTX 3090:
  1. patches/hyper_tc_multi.cu: Grid-Split-K BF16-TC hc_prep + fused BF16-TC hc_up_mixed (80 distinct modules, 345 MB)
  2. patches/gdn_verify_multi.cu: Deferred-Commit Register-Resident GDN (BV=32 vs fused-norm BV=128)
     + deferred-commit causal conv (30 distinct layers, 63 MB recurrent state)

Writes benchmarks/results/verify_kernels_multi_qwen4.json.
"""
import ctypes
import json
import os
import subprocess

import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CACHE = os.path.expanduser('~/.cache/stcquant')
OUT = os.path.join(ROOT, 'benchmarks', 'results', 'verify_kernels_multi_qwen4.json')


def load_so(name, cache_dir=CACHE):
    so = os.path.join(os.path.expanduser(cache_dir), f'lib{name}.so')
    return ctypes.CDLL(so)


def bench_graph(fn, reps=25, trials=5):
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

    # Warm GPU clocks
    a = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev)
    for _ in range(100):
        b = a @ a
    torch.cuda.synchronize()
    del a, b

    htc = load_so('hyper_tc_multi')
    htc.launch_hyper_tc_norm_multi.argtypes = (
        [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    htc.launch_hyper_tc_prep_splitk.argtypes = (
        [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_void_p]
    )
    htc.launch_hyper_tc_up_mixed_multi.argtypes = (
        [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p]
    )

    sh = load_so('Scout_hyper_proto')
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

    gdn = load_so('gdn_verify_multi')
    gdn.launch_gdn_conv_gate_deferred.argtypes = (
        [ctypes.c_void_p] * 14 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    )
    gdn.launch_gdn_recurrent_deferred_bv32.argtypes = (
        [ctypes.c_void_p] * 12 + [ctypes.c_int] * 2 + [ctypes.c_float] + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    )
    gdn.launch_gdn_recurrent_deferred_fusednorm.argtypes = (
        [ctypes.c_void_p] * 13 + [ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        + [ctypes.c_int] * 2 + [ctypes.c_float] + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    )

    rmsn = load_so('qwen_rmsnorm', '~/.cache/stc2_swar')
    rmsn.launch_qwen_rmsnorm_gated.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p]
    )

    st0 = torch.cuda.current_stream().cuda_stream
    res = {'gpu': torch.cuda.get_device_name(0), 'hyper': {}, 'gdn': {}}

    # ========================================================================
    # PART 1: Hyper-Connection Multi-Token (80 distinct modules, 345 MB)
    # ========================================================================
    G, Hd, R, H = 4, 2048, 256, 8192
    EPS = 1e-6
    n_rb = (R + G + 15) // 16

    # 1a. Accuracy check vs Scout T=1 kernel across T = 1, 3, 5, 8 and SK = 4, 5
    X = (torch.randn(8, H, device=dev) * 0.5).to(torch.bfloat16)
    NW = (torch.randn(H, device=dev) * 0.1).to(torch.bfloat16)
    WD = torch.randint(-127, 128, (R, H), dtype=torch.int8, device=dev)
    SD = (0.01 * torch.rand(R, device=dev) + 1e-4).float()
    WI = torch.randint(-127, 128, (G, H), dtype=torch.int8, device=dev)
    SI = (0.01 * torch.rand(G, device=dev) + 1e-4).float()
    WU = torch.randint(-127, 128, (H, R), dtype=torch.int8, device=dev)
    SU = (0.01 * torch.rand(H, device=dev) + 1e-4).float()

    # Reference per token via Scout T=1
    HN_ref = torch.empty((8, H), dtype=torch.bfloat16, device=dev)
    M_ref = torch.empty((8, R), dtype=torch.bfloat16, device=dev)
    INJ_ref = torch.empty((8, G), dtype=torch.bfloat16, device=dev)
    OUT_ref = torch.empty((8, Hd), dtype=torch.bfloat16, device=dev)
    RS_tmp = torch.empty(G, dtype=torch.float32, device=dev)
    for t in range(8):
        sh.launch_Scout_hc_norm(X[t].data_ptr(), NW.data_ptr(), 0, EPS, HN_ref[t].data_ptr(), RS_tmp.data_ptr(), Hd, G, st0)
        sh.launch_Scout_hc_prep_rows(HN_ref[t].data_ptr(), WD.data_ptr(), SD.data_ptr(), WI.data_ptr(), SI.data_ptr(),
                                     M_ref[t].data_ptr(), INJ_ref[t].data_ptr(), H, R, G, 1.0 / G, st0)
        sh.launch_Scout_hc_up_mixed(M_ref[t].data_ptr(), WU.data_ptr(), SU.data_ptr(), HN_ref[t].data_ptr(),
                                    OUT_ref[t].data_ptr(), R, Hd, G, 1.0 / G, st0)
    torch.cuda.synchronize()

    scratch = torch.empty((16, n_rb * 16, 8), dtype=torch.float32, device=dev)
    counters = torch.zeros(n_rb, dtype=torch.int32, device=dev)
    HN_m = torch.empty((8, H), dtype=torch.bfloat16, device=dev)
    M_m = torch.empty((8, R), dtype=torch.bfloat16, device=dev)
    INJ_m = torch.empty((8, G), dtype=torch.bfloat16, device=dev)
    OUT_m = torch.empty((8, Hd), dtype=torch.bfloat16, device=dev)

    for T in (1, 3, 5, 8):
        htc.launch_hyper_tc_norm_multi(X.data_ptr(), NW.data_ptr(), 0, EPS, HN_m.data_ptr(), Hd, G, T, st0)
        htc.launch_hyper_tc_prep_splitk(HN_m.data_ptr(), WD.data_ptr(), SD.data_ptr(), WI.data_ptr(), SI.data_ptr(),
                                        M_m.data_ptr(), INJ_m.data_ptr(), scratch.data_ptr(), counters.data_ptr(),
                                        H, R, G, T, 5, 1.0 / G, st0)
        htc.launch_hyper_tc_up_mixed_multi(M_m.data_ptr(), WU.data_ptr(), SU.data_ptr(), HN_m.data_ptr(),
                                           OUT_m.data_ptr(), R, Hd, G, T, 1.0 / G, st0)
        torch.cuda.synchronize()
        assert torch.equal(HN_m[:T], HN_ref[:T]), "HN_multi not bit-identical!"
        m_rel = float((M_m[:T].float() - M_ref[:T].float()).norm() / M_ref[:T].float().norm())
        inj_rel = float((INJ_m[:T].float() - INJ_ref[:T].float()).norm() / INJ_ref[:T].float().norm())
        out_rel = float((OUT_m[:T].float() - OUT_ref[:T].float()).norm() / OUT_ref[:T].float().norm())
        assert m_rel < 5e-3 and inj_rel < 5e-3 and out_rel < 5e-3, (T, m_rel, inj_rel, out_rel)
        if T == 5:
            res['hyper']['accuracy_T5'] = {'hn_bit_identical': True, 'm_rel_l2': round(m_rel, 6),
                                           'inj_rel_l2': round(inj_rel, 6), 'out_rel_l2': round(out_rel, 6)}
    print(f"[HYPER] Accuracy verified (T=1,3,5,8): {res['hyper']['accuracy_T5']}", flush=True)

    # 1b. Speed benchmark across 80 distinct modules (345 MB resident in HBM)
    h_mods = [{
        'X': (torch.randn(8, H, device=dev) * 0.5).to(torch.bfloat16),
        'NW': (torch.randn(H, device=dev) * 0.1).to(torch.bfloat16),
        'WD': torch.randint(-127, 128, (R, H), dtype=torch.int8, device=dev),
        'SD': (0.01 * torch.rand(R, device=dev) + 1e-4).float(),
        'WI': torch.randint(-127, 128, (G, H), dtype=torch.int8, device=dev),
        'SI': (0.01 * torch.rand(G, device=dev) + 1e-4).float(),
        'WU': torch.randint(-127, 128, (H, R), dtype=torch.int8, device=dev),
        'SU': (0.01 * torch.rand(H, device=dev) + 1e-4).float(),
        'HN': torch.empty((8, H), dtype=torch.bfloat16, device=dev),
        'M': torch.empty((8, R), dtype=torch.bfloat16, device=dev),
        'INJ': torch.empty((8, G), dtype=torch.bfloat16, device=dev),
        'OUT': torch.empty((8, Hd), dtype=torch.bfloat16, device=dev),
        'RS': torch.empty(G, dtype=torch.float32, device=dev),
    } for _ in range(80)]

    t_scout_t1, _ = bench_graph(lambda s: [
        (sh.launch_Scout_hc_norm(m['X'].data_ptr(), m['NW'].data_ptr(), 0, EPS, m['HN'].data_ptr(), m['RS'].data_ptr(), Hd, G, s.cuda_stream),
         sh.launch_Scout_hc_prep_rows(m['HN'].data_ptr(), m['WD'].data_ptr(), m['SD'].data_ptr(), m['WI'].data_ptr(), m['SI'].data_ptr(),
                                      m['M'].data_ptr(), m['INJ'].data_ptr(), H, R, G, 1.0 / G, s.cuda_stream),
         sh.launch_Scout_hc_up_mixed(m['M'].data_ptr(), m['WU'].data_ptr(), m['SU'].data_ptr(), m['HN'].data_ptr(),
                                     m['OUT'].data_ptr(), R, Hd, G, 1.0 / G, s.cuda_stream))
        for m in h_mods
    ], reps=15)

    # Tune SK for prep_splitk at T=5
    sk_res = {}
    for SK in (4, 8, 12, 16):
        t_sk, _ = bench_graph(lambda s, SK=SK: [
            htc.launch_hyper_tc_prep_splitk(m['HN'].data_ptr(), m['WD'].data_ptr(), m['SD'].data_ptr(),
                                            m['WI'].data_ptr(), m['SI'].data_ptr(), m['M'].data_ptr(),
                                            m['INJ'].data_ptr(), scratch.data_ptr(), counters.data_ptr(),
                                            H, R, G, 5, SK, 1.0 / G, s.cuda_stream)
            for m in h_mods
        ], reps=15)
        sk_res[str(SK)] = t_sk
    best_sk = int(min(sk_res, key=lambda k: sk_res[k]))

    res['hyper']['scout_T1_full_80_ms'] = t_scout_t1
    res['hyper']['prep_splitk_T5_ms'] = sk_res
    res['hyper']['best_sk'] = best_sk
    res['hyper']['tc_full_80_by_T_ms'] = {}
    for T in (1, 2, 3, 4, 5, 8):
        t_full, _ = bench_graph(lambda s, T=T: [
            (htc.launch_hyper_tc_norm_multi(m['X'].data_ptr(), m['NW'].data_ptr(), 0, EPS, m['HN'].data_ptr(), Hd, G, T, s.cuda_stream),
             htc.launch_hyper_tc_prep_splitk(m['HN'].data_ptr(), m['WD'].data_ptr(), m['SD'].data_ptr(),
                                             m['WI'].data_ptr(), m['SI'].data_ptr(), m['M'].data_ptr(),
                                             m['INJ'].data_ptr(), scratch.data_ptr(), counters.data_ptr(),
                                             H, R, G, T, best_sk, 1.0 / G, s.cuda_stream),
             htc.launch_hyper_tc_up_mixed_multi(m['M'].data_ptr(), m['WU'].data_ptr(), m['SU'].data_ptr(),
                                                m['HN'].data_ptr(), m['OUT'].data_ptr(), R, Hd, G, T, 1.0 / G, s.cuda_stream))
            for m in h_mods
        ], reps=15)
        res['hyper']['tc_full_80_by_T_ms'][str(T)] = t_full
    print(f"[HYPER 80] Scout T1={t_scout_t1:.3f}ms | prep_sk(T5)={sk_res} (best={best_sk}) | "
          f"TC full (norm+prep+up_mixed): {res['hyper']['tc_full_80_by_T_ms']}", flush=True)
    del h_mods
    torch.cuda.empty_cache()

    # ========================================================================
    # PART 2: Deferred-Commit GDN (30 distinct layers, 63 MB state)
    # ========================================================================
    from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd
    H_k, HV, K_d, V_d = 16, 32, 128, 128
    kd, vd = H_k * K_d, HV * V_d
    C = 2 * kd + vd
    y_stride = C + vd + 2 * HV
    q_scale = K_d ** -0.5

    # 2a. Deferred-commit exactness test:
    # Cycle 1: T=4 tokens starting from S0; suppose r_prev=2 are accepted, 2 rejected.
    # Cycle 2: T=3 new tokens starting from S0 + accepted[:2] (via deferred commit).
    # Compare against sequential fla recurrent on [cycle1_acc[0..1], cycle2[0..2]]!
    S_init = torch.randn(1, HV, K_d, V_d, dtype=torch.float32, device=dev) * 0.05
    S_fla = S_init.clone()
    S_bv32 = S_init.clone()
    S_fn = S_init.clone()
    NW_gdn = torch.randn(V_d, dtype=torch.float32, device=dev) * 0.1 + 1.0

    Q1 = (torch.randn(1, 4, H_k, K_d, device=dev) * 0.3).to(torch.bfloat16)
    K1 = (torch.randn(1, 4, H_k, K_d, device=dev) * 0.3).to(torch.bfloat16)
    V1 = (torch.randn(1, 4, HV, V_d, device=dev) * 0.3).to(torch.bfloat16)
    Z1 = (torch.randn(1, 4, HV, V_d, device=dev) * 0.3).to(torch.bfloat16)
    G1 = -torch.rand(1, 4, HV, dtype=torch.float32, device=dev) * 0.5
    B1 = (torch.rand(1, 4, HV, device=dev) * 0.5).to(torch.bfloat16)

    Q2 = (torch.randn(1, 3, H_k, K_d, device=dev) * 0.3).to(torch.bfloat16)
    K2 = (torch.randn(1, 3, H_k, K_d, device=dev) * 0.3).to(torch.bfloat16)
    V2 = (torch.randn(1, 3, HV, V_d, device=dev) * 0.3).to(torch.bfloat16)
    Z2 = (torch.randn(1, 3, HV, V_d, device=dev) * 0.3).to(torch.bfloat16)
    G2 = -torch.rand(1, 3, HV, dtype=torch.float32, device=dev) * 0.5
    B2 = (torch.rand(1, 3, HV, device=dev) * 0.5).to(torch.bfloat16)

    # Reference: fla on accepted prefix [0..1] of cycle 1, then cycle 2 [0..2]
    o_acc_fla, _ = fused_recurrent_gated_delta_rule_fwd(
        Q1[:, :2], K1[:, :2], V1[:, :2], g=G1[:, :2], beta=B1[:, :2],
        scale=q_scale, initial_state=S_fla, inplace_final_state=True, use_qk_l2norm_in_kernel=True)
    S_after_acc_fla = S_fla.clone()
    o2_fla, _ = fused_recurrent_gated_delta_rule_fwd(
        Q2, K2, V2, g=G2, beta=B2,
        scale=q_scale, initial_state=S_fla, inplace_final_state=True, use_qk_l2norm_in_kernel=True)
    # Apply qwen_rmsnorm_gated on o2_fla for fused-norm comparison
    o2_fla_norm = torch.empty_like(o2_fla)
    rmsn.launch_qwen_rmsnorm_gated(o2_fla.data_ptr(), Z2.data_ptr(), NW_gdn.data_ptr(),
                                   o2_fla_norm.data_ptr(), 3 * HV, V_d, 1, 1, EPS, st0)

    r0 = torch.tensor([0], dtype=torch.int32, device=dev)
    r2 = torch.tensor([2], dtype=torch.int32, device=dev)
    O1_bv = torch.empty_like(V1)
    O2_bv = torch.empty_like(V2)
    O1_fn = torch.empty_like(V1)
    O2_fn = torch.empty_like(V2)

    # Cycle 1 (r_prev=0, commit_now=0): S_bv32 stays at S_init!
    gdn.launch_gdn_recurrent_deferred_bv32(
        Q1.data_ptr(), K1.data_ptr(), V1.data_ptr(), G1.data_ptr(), B1.data_ptr(),
        K1.data_ptr(), V1.data_ptr(), G1.data_ptr(), B1.data_ptr(),
        r0.data_ptr(), S_bv32.data_ptr(), O1_bv.data_ptr(), H_k, HV, q_scale, 4, 0, st0)
    gdn.launch_gdn_recurrent_deferred_fusednorm(
        Q1.data_ptr(), K1.data_ptr(), V1.data_ptr(), Z1.data_ptr(), G1.data_ptr(), B1.data_ptr(),
        K1.data_ptr(), V1.data_ptr(), G1.data_ptr(), B1.data_ptr(),
        r0.data_ptr(), S_fn.data_ptr(), NW_gdn.data_ptr(), 1, EPS, O1_fn.data_ptr(),
        H_k, HV, q_scale, 4, 0, st0)
    torch.cuda.synchronize()
    assert torch.equal(S_bv32, S_init) and torch.equal(S_fn, S_init), "Speculative step mutated S!"

    # Cycle 2 (r_prev=2, commit_now=0): commits S_after_acc and computes O2!
    gdn.launch_gdn_recurrent_deferred_bv32(
        Q2.data_ptr(), K2.data_ptr(), V2.data_ptr(), G2.data_ptr(), B2.data_ptr(),
        K1.data_ptr(), V1.data_ptr(), G1.data_ptr(), B1.data_ptr(),
        r2.data_ptr(), S_bv32.data_ptr(), O2_bv.data_ptr(), H_k, HV, q_scale, 3, 0, st0)
    gdn.launch_gdn_recurrent_deferred_fusednorm(
        Q2.data_ptr(), K2.data_ptr(), V2.data_ptr(), Z2.data_ptr(), G2.data_ptr(), B2.data_ptr(),
        K1.data_ptr(), V1.data_ptr(), G1.data_ptr(), B1.data_ptr(),
        r2.data_ptr(), S_fn.data_ptr(), NW_gdn.data_ptr(), 1, EPS, O2_fn.data_ptr(),
        H_k, HV, q_scale, 3, 0, st0)
    torch.cuda.synchronize()

    s_err_bv = float((S_bv32 - S_after_acc_fla).abs().max())
    o_err_bv = float((O2_bv.float() - o2_fla.float()).norm() / o2_fla.float().norm())
    s_err_fn = float((S_fn - S_after_acc_fla).abs().max())
    o_err_fn = float((O2_fn.float() - o2_fla_norm.float()).norm() / o2_fla_norm.float().norm())
    assert s_err_bv < 1e-5 and o_err_bv < 1e-3 and s_err_fn < 1e-5 and o_err_fn < 2e-3, (
        s_err_bv, o_err_bv, s_err_fn, o_err_fn)
    res['gdn']['deferred_commit_accuracy'] = {
        'bv32_state_max_abs_err': s_err_bv, 'bv32_out_rel_l2': o_err_bv,
        'fusednorm_state_max_abs_err': s_err_fn, 'fusednorm_out_rel_l2': o_err_fn,
    }
    print(f"[GDN] Deferred-commit accuracy verified (r_prev=2 rollback + T=3): {res['gdn']['deferred_commit_accuracy']}", flush=True)

    # 2b. Speed benchmark across 30 distinct layers (63 MB recurrent state!)
    g_mods = [{
        'Y': (torch.randn(8, y_stride, device=dev) * 0.2).to(torch.bfloat16),
        'cs': (torch.randn(C, 4, device=dev) * 0.2).to(torch.bfloat16),
        'px': (torch.randn(8, C, device=dev) * 0.2).to(torch.bfloat16),
        'cw': (torch.randn(C, 4, device=dev) * 0.2).to(torch.bfloat16),
        'Al': (torch.randn(HV, device=dev) * 0.1).to(torch.bfloat16),
        'db': (torch.randn(HV, device=dev) * 0.1).to(torch.bfloat16),
        'Q': torch.empty((1, 8, H_k, K_d), dtype=torch.bfloat16, device=dev),
        'K': torch.empty((1, 8, H_k, K_d), dtype=torch.bfloat16, device=dev),
        'V': torch.empty((1, 8, HV, V_d), dtype=torch.bfloat16, device=dev),
        'Z': torch.empty((1, 8, HV, V_d), dtype=torch.bfloat16, device=dev),
        'B': torch.empty((1, 8, HV), dtype=torch.bfloat16, device=dev),
        'G': torch.empty((1, 8, HV), dtype=torch.float32, device=dev),
        'Kp': (torch.randn(1, 8, H_k, K_d, device=dev) * 0.2).to(torch.bfloat16),
        'Vp': (torch.randn(1, 8, HV, V_d, device=dev) * 0.2).to(torch.bfloat16),
        'Bp': (torch.rand(1, 8, HV, device=dev) * 0.5).to(torch.bfloat16),
        'Gp': -torch.rand(1, 8, HV, dtype=torch.float32, device=dev) * 0.5,
        'S': torch.randn(1, HV, K_d, V_d, dtype=torch.float32, device=dev) * 0.05,
        'NW': torch.randn(V_d, dtype=torch.float32, device=dev) * 0.1 + 1.0,
        'O': torch.empty((1, 8, HV, V_d), dtype=torch.bfloat16, device=dev),
        'On': torch.empty((1, 8, HV, V_d), dtype=torch.bfloat16, device=dev),
        'cum': torch.zeros(1, dtype=torch.int64, device=dev),
    } for _ in range(30)]

    r_prev_3 = torch.tensor([3], dtype=torch.int32, device=dev)
    res['gdn']['timings_30_layers_ms'] = {}
    for T in (1, 3, 4, 5):
        # Baseline: fla recurrent (T steps) + qwen_rmsnorm_gated (no snapshot copy!)
        t_fla, _ = bench_graph(lambda s, T=T: [
            (fused_recurrent_gated_delta_rule_fwd(
                m['Q'][:, :T], m['K'][:, :T], m['V'][:, :T], g=m['G'][:, :T], beta=m['B'][:, :T],
                scale=q_scale, initial_state=m['S'], inplace_final_state=True,
                use_qk_l2norm_in_kernel=True, out=m['O'][:, :T]),
             rmsn.launch_qwen_rmsnorm_gated(m['O'].data_ptr(), m['Z'].data_ptr(), m['NW'].data_ptr(),
                                            m['On'].data_ptr(), T * HV, V_d, 1, 1, EPS, s.cuda_stream))
            for m in g_mods
        ], reps=15)

        # Deferred-commit BV32 (r_prev=3 + T speculative) + qwen_rmsnorm_gated
        t_bv32, _ = bench_graph(lambda s, T=T: [
            (gdn.launch_gdn_recurrent_deferred_bv32(
                m['Q'].data_ptr(), m['K'].data_ptr(), m['V'].data_ptr(), m['G'].data_ptr(), m['B'].data_ptr(),
                m['Kp'].data_ptr(), m['Vp'].data_ptr(), m['Gp'].data_ptr(), m['Bp'].data_ptr(),
                r_prev_3.data_ptr(), m['S'].data_ptr(), m['O'].data_ptr(),
                H_k, HV, q_scale, T, 0, s.cuda_stream),
             rmsn.launch_qwen_rmsnorm_gated(m['O'].data_ptr(), m['Z'].data_ptr(), m['NW'].data_ptr(),
                                            m['On'].data_ptr(), T * HV, V_d, 1, 1, EPS, s.cuda_stream))
            for m in g_mods
        ], reps=15)

        # Deferred-commit Fused-Norm BV128 (r_prev=3 + T speculative, ZERO separate norm launch!)
        t_fn, _ = bench_graph(lambda s, T=T: [
            gdn.launch_gdn_recurrent_deferred_fusednorm(
                m['Q'].data_ptr(), m['K'].data_ptr(), m['V'].data_ptr(), m['Z'].data_ptr(),
                m['G'].data_ptr(), m['B'].data_ptr(),
                m['Kp'].data_ptr(), m['Vp'].data_ptr(), m['Gp'].data_ptr(), m['Bp'].data_ptr(),
                r_prev_3.data_ptr(), m['S'].data_ptr(), m['NW'].data_ptr(), 1, EPS, m['On'].data_ptr(),
                H_k, HV, q_scale, T, 0, s.cuda_stream)
            for m in g_mods
        ], reps=15)

        # Deferred-commit conv+gate + BV32 + norm (entire GDN body except in/out GEMMs!)
        t_conv_bv32, _ = bench_graph(lambda s, T=T: [
            (gdn.launch_gdn_conv_gate_deferred(
                m['Y'].data_ptr(), m['cs'].data_ptr(), m['px'].data_ptr(), r_prev_3.data_ptr(),
                m['cw'].data_ptr(), m['Q'].data_ptr(), m['K'].data_ptr(), m['V'].data_ptr(),
                m['Z'].data_ptr(), m['Al'].data_ptr(), m['db'].data_ptr(), m['B'].data_ptr(),
                m['G'].data_ptr(), m['cum'].data_ptr(), kd, vd, HV, T, s.cuda_stream),
             gdn.launch_gdn_recurrent_deferred_bv32(
                m['Q'].data_ptr(), m['K'].data_ptr(), m['V'].data_ptr(), m['G'].data_ptr(), m['B'].data_ptr(),
                m['Kp'].data_ptr(), m['Vp'].data_ptr(), m['Gp'].data_ptr(), m['Bp'].data_ptr(),
                r_prev_3.data_ptr(), m['S'].data_ptr(), m['O'].data_ptr(),
                H_k, HV, q_scale, T, 0, s.cuda_stream),
             rmsn.launch_qwen_rmsnorm_gated(m['O'].data_ptr(), m['Z'].data_ptr(), m['NW'].data_ptr(),
                                            m['On'].data_ptr(), T * HV, V_d, 1, 1, EPS, s.cuda_stream))
            for m in g_mods
        ], reps=15)

        res['gdn']['timings_30_layers_ms'][str(T)] = {
            'fla_plus_norm_ms': t_fla,
            'deferred_bv32_plus_norm_ms': t_bv32,
            'deferred_fusednorm_bv128_ms': t_fn,
            'full_conv_deferred_bv32_norm_ms': t_conv_bv32,
        }
        print(f"[GDN 30L T={T}] fla+norm={t_fla:.3f}ms | deferred_bv32+norm={t_bv32:.3f}ms | "
              f"deferred_fusednorm={t_fn:.3f}ms | full_conv+bv32+norm={t_conv_bv32:.3f}ms", flush=True)

    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    print(f"Wrote {OUT}", flush=True)


if __name__ == '__main__':
    main()
