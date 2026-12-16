#!/usr/bin/env python3
"""Verify exactness and benchmark multi-token attention verify, shared expert TC, and MoE epilogue (T = 1..8).

Tests on RTX 3090 with distinct per-layer HBM buffers:
  1. patches/attn_verify_multi.cu (10 full-attention layers, ctx 512, Lmax=1024, T=1..8)
     vs deployed fuse2_attn_pre + qwen_attn_decode (T=1).
  2. patches/shared_tc_multi.cu (40 layers, T=1..8) vs deployed qwen_shared_expert (T=1).
  3. patches/fuse2_moe_epilogue.cu (40 layers, T=1..5) bit-exactness across T tokens.

Writes benchmarks/results/verify_attn_shared_qwen4.json.
"""
import ctypes
import json
import os

import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CACHE = os.path.expanduser('~/.cache/stcquant')
OUT = os.path.join(ROOT, 'benchmarks', 'results', 'verify_attn_shared_qwen4.json')


def load_so(name):
    return ctypes.CDLL(os.path.join(CACHE, f'lib{name}.so'))


def bench_graph(fn, reps=30, trials=5):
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

    # Warm clocks
    a = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev)
    for _ in range(100):
        b = a @ a
    torch.cuda.synchronize()
    del a, b

    av = load_so('attn_verify_multi')
    av.launch_attn_pre_multi.argtypes = (
        [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_float] * 2
        + [ctypes.c_void_p] * 2 + [ctypes.c_int] + [ctypes.c_void_p] * 4
        + [ctypes.c_int] * 7 + [ctypes.c_void_p]
    )
    av.launch_attn_verify_multi.argtypes = (
        [ctypes.c_void_p] * 8 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    )
    chunk = av.attn_verify_chunk()

    ap1 = load_so('fuse2_attn_pre')
    ap1.launch_fuse2_attn_pre.argtypes = (
        [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_float] * 2
        + [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    )
    ad1 = load_so('qwen_attn_decode')
    ad1.launch_attn_decode.argtypes = (
        [ctypes.c_void_p] * 8 + [ctypes.c_int, ctypes.c_void_p]
        + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]
    )

    stc = load_so('shared_tc_multi')
    stc.launch_shared_expert_tc_multi.argtypes = (
        [ctypes.c_void_p] * 9 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    )
    sh1 = load_so('qwen_shared_expert')
    sh1.launch_shared_expert.argtypes = (
        [ctypes.c_void_p] * 9 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )

    me = load_so('fuse2_moe_epilogue')
    me.launch_fuse2_moe_epilogue.argtypes = (
        [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    )

    st0 = torch.cuda.current_stream().cuda_stream
    res = {'gpu': torch.cuda.get_device_name(0), 'attn': {}, 'shared': {}, 'moe_epilogue': {}}

    # ========================================================================
    # 1. Attention Verify Multi-Token (10 layers, ctx=512, Lmax=1024)
    # ========================================================================
    HQ, HKV, D, rot_dim, Lmax, pos0 = 16, 2, 256, 64, 1024, 512
    qkv_stride = (HQ * 2 + 2 * HKV) * D
    scale = D ** -0.5
    eps = 1e-6
    NC = (Lmax + chunk - 1) // chunk

    # Exactness vs sequential T=1 fuse2_attn_pre + qwen_attn_decode for T = 5
    QKV = (torch.randn(5, qkv_stride, device=dev) * 0.3).to(torch.bfloat16)
    QW = (torch.randn(D, device=dev) * 0.1).to(torch.bfloat16)
    KW = (torch.randn(D, device=dev) * 0.1).to(torch.bfloat16)
    COS = (torch.randn(5, rot_dim, device=dev) * 0.5).to(torch.bfloat16)
    SIN = (torch.randn(5, rot_dim, device=dev) * 0.5).to(torch.bfloat16)
    K_init = (torch.randn(HKV, Lmax, D, device=dev) * 0.2).to(torch.bfloat16)
    V_init = (torch.randn(HKV, Lmax, D, device=dev) * 0.2).to(torch.bfloat16)

    K_ref, V_ref = K_init.clone(), V_init.clone()
    cum_ref = torch.tensor([pos0], dtype=torch.int64, device=dev)
    Q_ref = torch.empty((5, HQ, D), dtype=torch.bfloat16, device=dev)
    O_ref = torch.empty((5, HQ * D), dtype=torch.bfloat16, device=dev)
    Om1 = torch.empty((NC, HQ, D), dtype=torch.float32, device=dev)
    Mx1 = torch.empty((NC, HQ), dtype=torch.float32, device=dev)
    Lx1 = torch.empty((NC, HQ), dtype=torch.float32, device=dev)
    for t in range(5):
        ap1.launch_fuse2_attn_pre(
            QKV[t].data_ptr(), QW.data_ptr(), KW.data_ptr(), 0, 0, eps, eps,
            COS[t].data_ptr(), SIN[t].data_ptr(), K_ref.data_ptr(), V_ref.data_ptr(),
            cum_ref.data_ptr(), Q_ref[t].data_ptr(), HQ, HKV, Lmax, D, rot_dim, st0)
        mask = torch.arange(Lmax, device=dev) <= (pos0 + t)
        gate_t = QKV[t, D:].contiguous()
        # Note: in qwen_attn_decode gate_ptr is qg[..., D:] which is QKV[t] + D with stride 2*D!
        ad1.launch_attn_decode(
            Q_ref[t].data_ptr(), K_ref.data_ptr(), V_ref.data_ptr(), mask.data_ptr(),
            Om1.data_ptr(), Mx1.data_ptr(), Lx1.data_ptr(),
            QKV[t].data_ptr() + D * 2, 2 * D, O_ref[t].data_ptr(), HKV, Lmax, scale, st0)
    torch.cuda.synchronize()

    K_m, V_m = K_init.clone(), V_init.clone()
    pos_m = torch.tensor([pos0], dtype=torch.int64, device=dev)
    Q_m = torch.empty((5, HQ, D), dtype=torch.bfloat16, device=dev)
    O_m = torch.empty((5, HQ * D), dtype=torch.bfloat16, device=dev)
    Om = torch.empty((8, NC, HQ, D), dtype=torch.float32, device=dev)
    Mx = torch.empty((8, NC, HQ), dtype=torch.float32, device=dev)
    Lx = torch.empty((8, NC, HQ), dtype=torch.float32, device=dev)
    av.launch_attn_pre_multi(
        QKV.data_ptr(), QW.data_ptr(), KW.data_ptr(), 0, 0, eps, eps,
        COS.data_ptr(), SIN.data_ptr(), rot_dim, K_m.data_ptr(), V_m.data_ptr(),
        pos_m.data_ptr(), Q_m.data_ptr(), HQ, HKV, Lmax, D, rot_dim, 5, 0, st0)
    av.launch_attn_verify_multi(
        Q_m.data_ptr(), K_m.data_ptr(), V_m.data_ptr(), pos_m.data_ptr(),
        Om.data_ptr(), Mx.data_ptr(), Lx.data_ptr(), QKV.data_ptr() + D * 2,
        2 * D, qkv_stride, O_m.data_ptr(), HKV, Lmax, 5, scale, st0)
    torch.cuda.synchronize()

    assert torch.equal(Q_m, Q_ref), "Q_m not bit-identical!"
    assert torch.equal(K_m, K_ref), "K_m not bit-identical!"
    assert torch.equal(V_m, V_ref), "V_m not bit-identical!"
    assert torch.equal(O_m, O_ref), f"O_m diff max={(O_m.float()-O_ref.float()).abs().max()}"
    assert int(pos_m.item()) == pos0, "pos_m mutated when advance_cum=0!"
    res['attn']['T5_bit_identical_to_seq_T1'] = True
    print("[ATTN] T=5 causal multi-query verify BIT-IDENTICAL to 5 sequential T=1 steps (Q, K, V, O)!", flush=True)

    # Speed benchmark across 10 distinct full-attention layers (ctx=512, Lmax=1024)
    a_mods = [{
        'QKV': (torch.randn(8, qkv_stride, device=dev) * 0.2).to(torch.bfloat16),
        'QW': (torch.randn(D, device=dev) * 0.1).to(torch.bfloat16),
        'KW': (torch.randn(D, device=dev) * 0.1).to(torch.bfloat16),
        'COS': (torch.randn(8, rot_dim, device=dev) * 0.5).to(torch.bfloat16),
        'SIN': (torch.randn(8, rot_dim, device=dev) * 0.5).to(torch.bfloat16),
        'K': (torch.randn(HKV, Lmax, D, device=dev) * 0.2).to(torch.bfloat16),
        'V': (torch.randn(HKV, Lmax, D, device=dev) * 0.2).to(torch.bfloat16),
        'Q': torch.empty((8, HQ, D), dtype=torch.bfloat16, device=dev),
        'O': torch.empty((8, HQ * D), dtype=torch.bfloat16, device=dev),
        'pos': torch.tensor([pos0], dtype=torch.int64, device=dev),
    } for _ in range(10)]
    mask_t1 = torch.arange(Lmax, device=dev) <= pos0

    t_a1, _ = bench_graph(lambda s: [
        (ap1.launch_fuse2_attn_pre(m['QKV'].data_ptr(), m['QW'].data_ptr(), m['KW'].data_ptr(), 0, 0, eps, eps,
                                   m['COS'].data_ptr(), m['SIN'].data_ptr(), m['K'].data_ptr(), m['V'].data_ptr(),
                                   m['pos'].data_ptr(), m['Q'].data_ptr(), HQ, HKV, Lmax, D, rot_dim, s.cuda_stream),
         ad1.launch_attn_decode(m['Q'].data_ptr(), m['K'].data_ptr(), m['V'].data_ptr(), mask_t1.data_ptr(),
                                Om1.data_ptr(), Mx1.data_ptr(), Lx1.data_ptr(),
                                m['QKV'].data_ptr() + D * 2, 2 * D, m['O'].data_ptr(), HKV, Lmax, scale, s.cuda_stream))
        for m in a_mods
    ])
    # Reset pos after T=1 bench
    for m in a_mods:
        m['pos'].fill_(pos0)

    res['attn']['deployed_T1_10L_ms'] = t_a1
    res['attn']['verify_multi_10L_by_T_ms'] = {}
    for T in (1, 2, 3, 4, 5, 8):
        t_am, _ = bench_graph(lambda s, T=T: [
            (av.launch_attn_pre_multi(m['QKV'].data_ptr(), m['QW'].data_ptr(), m['KW'].data_ptr(), 0, 0, eps, eps,
                                      m['COS'].data_ptr(), m['SIN'].data_ptr(), rot_dim, m['K'].data_ptr(), m['V'].data_ptr(),
                                      m['pos'].data_ptr(), m['Q'].data_ptr(), HQ, HKV, Lmax, D, rot_dim, T, 0, s.cuda_stream),
             av.launch_attn_verify_multi(m['Q'].data_ptr(), m['K'].data_ptr(), m['V'].data_ptr(), m['pos'].data_ptr(),
                                         Om.data_ptr(), Mx.data_ptr(), Lx.data_ptr(), m['QKV'].data_ptr() + D * 2,
                                         2 * D, qkv_stride, m['O'].data_ptr(), HKV, Lmax, T, scale, s.cuda_stream))
            for m in a_mods
        ])
        res['attn']['verify_multi_10L_by_T_ms'][str(T)] = t_am
    print(f"[ATTN 10L ctx=512] deployed T1={t_a1:.3f}ms | multi-verify (pre+partial+merge, 0 mask): "
          f"{res['attn']['verify_multi_10L_by_T_ms']}", flush=True)
    del a_mods
    torch.cuda.empty_cache()

    # ========================================================================
    # 2. Shared Expert TC Multi-Token (40 distinct layers, 126 MB)
    # ========================================================================
    K_se, NI, H_se = 2048, 512, 2048
    QGU = torch.randint(-127, 128, (2 * NI, K_se), dtype=torch.int8, device=dev)
    SGU = (0.01 * torch.rand(2 * NI, device=dev) + 1e-4).float()
    WG = (torch.randn(K_se, device=dev) * 0.05).to(torch.bfloat16)
    QD = torch.randint(-127, 128, (H_se, NI), dtype=torch.int8, device=dev)
    SD = (0.01 * torch.rand(H_se, device=dev) + 1e-4).float()
    Xs = (torch.randn(8, K_se, device=dev) * 0.5).to(torch.bfloat16)
    GU_ref = torch.empty((8, 2 * NI), dtype=torch.bfloat16, device=dev)
    GT_ref = torch.empty((8,), dtype=torch.bfloat16, device=dev)
    Y_ref = torch.empty((8, H_se), dtype=torch.bfloat16, device=dev)
    for t in range(8):
        sh1.launch_shared_expert(QGU.data_ptr(), SGU.data_ptr(), WG.data_ptr(), QD.data_ptr(), SD.data_ptr(),
                                 Xs[t].data_ptr(), GU_ref[t].data_ptr(), GT_ref[t:].data_ptr(), Y_ref[t].data_ptr(),
                                 K_se, NI, H_se, st0)
    GU_tc = torch.empty_like(GU_ref)
    GT_tc = torch.empty_like(GT_ref)
    Y_tc = torch.empty_like(Y_ref)
    stc.launch_shared_expert_tc_multi(QGU.data_ptr(), SGU.data_ptr(), WG.data_ptr(), QD.data_ptr(), SD.data_ptr(),
                                      Xs.data_ptr(), GU_tc.data_ptr(), GT_tc.data_ptr(), Y_tc.data_ptr(),
                                      K_se, NI, H_se, 8, st0)
    torch.cuda.synchronize()
    assert torch.equal(GT_tc, GT_ref), "Shared gate not bit-identical!"
    y_rel = float((Y_tc.float() - Y_ref.float()).norm() / Y_ref.float().norm())
    assert y_rel < 2e-3, y_rel
    res['shared']['T8_gate_bit_identical'] = True
    res['shared']['T8_y_rel_l2'] = round(y_rel, 6)
    print(f"[SHARED] T=8 accuracy verified: gate_bit_identical=True y_rel_l2={y_rel:.6f}", flush=True)

    s_mods = [{
        'QGU': torch.randint(-127, 128, (2 * NI, K_se), dtype=torch.int8, device=dev),
        'SGU': torch.ones(2 * NI, dtype=torch.float32, device=dev) * 0.01,
        'WG': torch.randn(K_se, dtype=torch.bfloat16, device=dev),
        'QD': torch.randint(-127, 128, (H_se, NI), dtype=torch.int8, device=dev),
        'SD': torch.ones(H_se, dtype=torch.float32, device=dev) * 0.01,
        'X': torch.randn(8, K_se, dtype=torch.bfloat16, device=dev),
        'GU': torch.empty((8, 2 * NI), dtype=torch.bfloat16, device=dev),
        'GT': torch.empty((8,), dtype=torch.bfloat16, device=dev),
        'Y': torch.empty((8, H_se), dtype=torch.bfloat16, device=dev),
    } for _ in range(40)]
    t_sh1, _ = bench_graph(lambda s: [
        sh1.launch_shared_expert(m['QGU'].data_ptr(), m['SGU'].data_ptr(), m['WG'].data_ptr(),
                                 m['QD'].data_ptr(), m['SD'].data_ptr(), m['X'].data_ptr(),
                                 m['GU'].data_ptr(), m['GT'].data_ptr(), m['Y'].data_ptr(),
                                 K_se, NI, H_se, s.cuda_stream)
        for m in s_mods
    ])
    res['shared']['deployed_T1_40L_ms'] = t_sh1
    res['shared']['tc_multi_40L_by_T_ms'] = {}
    for T in (1, 2, 3, 4, 5, 8):
        t_shm, _ = bench_graph(lambda s, T=T: [
            stc.launch_shared_expert_tc_multi(m['QGU'].data_ptr(), m['SGU'].data_ptr(), m['WG'].data_ptr(),
                                              m['QD'].data_ptr(), m['SD'].data_ptr(), m['X'].data_ptr(),
                                              m['GU'].data_ptr(), m['GT'].data_ptr(), m['Y'].data_ptr(),
                                              K_se, NI, H_se, T, s.cuda_stream)
            for m in s_mods
        ])
        res['shared']['tc_multi_40L_by_T_ms'][str(T)] = t_shm
    print(f"[SHARED 40L] deployed T1={t_sh1:.3f}ms | TC multi: {res['shared']['tc_multi_40L_by_T_ms']}", flush=True)

    # ========================================================================
    # 3. Fixed fuse2_moe_epilogue.cu multi-token exactness check (T = 5)
    # ========================================================================
    T_me, S_me, H_me, G_me = 5, 8, 2048, 4
    Ym = torch.randn(T_me, S_me, H_me, dtype=torch.float32, device=dev) * 0.5
    Wm = torch.rand(T_me, S_me, dtype=torch.bfloat16, device=dev)
    Gm = torch.randn(T_me, dtype=torch.bfloat16, device=dev)
    SHm = torch.randn(T_me, H_me, dtype=torch.bfloat16, device=dev) * 0.5
    RESm = torch.randn(T_me, G_me, H_me, dtype=torch.bfloat16, device=dev) * 0.5
    INJm = torch.randn(T_me, G_me, dtype=torch.bfloat16, device=dev) * 0.5
    OUT_m = torch.empty_like(RESm)
    OUT_ref = torch.empty_like(RESm)
    me.launch_fuse2_moe_epilogue(Ym.data_ptr(), Wm.data_ptr(), Gm.data_ptr(), SHm.data_ptr(),
                                 RESm.data_ptr(), INJm.data_ptr(), OUT_m.data_ptr(),
                                 T_me, S_me, H_me, G_me, st0)
    for t in range(T_me):
        me.launch_fuse2_moe_epilogue(Ym[t].data_ptr(), Wm[t].data_ptr(), Gm[t:].data_ptr(), SHm[t].data_ptr(),
                                     RESm[t].data_ptr(), INJm[t].data_ptr(), OUT_ref[t].data_ptr(),
                                     1, S_me, H_me, G_me, st0)
    torch.cuda.synchronize()
    assert torch.equal(OUT_m, OUT_ref), "fuse2_moe_epilogue T=5 mismatch!"
    res['moe_epilogue']['T5_bit_identical_to_seq_T1'] = True
    print("[MOE_EPILOGUE] T=5 BIT-IDENTICAL to 5 sequential T=1 calls!", flush=True)

    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    print(f"Wrote {OUT}", flush=True)


if __name__ == '__main__':
    main()
