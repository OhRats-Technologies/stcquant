#!/usr/bin/env python3
"""Verify and benchmark exact BF16 tensor-core multi-token dense int8 GEMM (T=1..8).

Compares patches/dense_int8_tc_gemm.cu (mma.m16n8k16, exact int8->bf16 register conversion,
zero activation quantization) against:
  - FP64 reference oracle
  - patches/dense_int8_gemv.cu (deployed T=1 kernel)
  - benchmarks/dense_int8_proxy.cu (scalar fmaf multi-token proxy from mtp_scout)

Times all Qwen4-35B-A3B dense shapes (distinct HBM weight buffers, CUDA-graph captured,
warm clocks) for T in {1, 2, 3, 4, 5, 6, 8}. Writes benchmarks/results/dense_tc_verify_qwen4.json.
"""
import ctypes
import json
import os
import subprocess
import sys

import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CACHE = os.path.expanduser('~/.cache/stcquant')
OUT = os.path.join(ROOT, 'benchmarks', 'results', 'dense_tc_verify_qwen4.json')


def ensure_so(src, so):
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        nvcc = '/opt/cuda/bin/nvcc' if os.path.exists('/opt/cuda/bin/nvcc') else 'nvcc'
        subprocess.run([nvcc, '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', src, '-o', so], check=True)
    return ctypes.CDLL(so)


def load_libs():
    lib_tc = ensure_so(os.path.join(ROOT, 'patches', 'dense_int8_tc_gemm.cu'),
                       os.path.join(CACHE, 'libdense_int8_tc_gemm.so'))
    lib_tc.launch_dense_int8_bf16mma.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    )
    lib_gemv = ensure_so(os.path.join(ROOT, 'patches', 'dense_int8_gemv.cu'),
                         os.path.join(CACHE, 'libdense_int8_gemv.so'))
    lib_gemv.launch_dense_int8_gemv.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    )
    lib_proxy = ensure_so(os.path.join(ROOT, 'benchmarks', 'dense_int8_proxy.cu'),
                          os.path.join(CACHE, 'libdense_int8_proxy.so'))
    lib_proxy.launch_dense_proxy2.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    return lib_tc, lib_gemv, lib_proxy


def verify_accuracy(lib_tc, lib_gemv, device):
    torch.manual_seed(0)
    checks = []
    shapes = [(12352, 2048), (2048, 4096), (9216, 2048), (1024, 2048), (2048, 512), (260, 8192)]
    for N, K in shapes:
        Q = torch.randint(-127, 128, (N, K), dtype=torch.int8, device=device)
        S = (0.01 * torch.rand(N, device=device) + 1e-4).float()
        for T in (1, 3, 5, 8):
            X = (torch.randn(T, K, device=device) * 0.5).to(torch.bfloat16)
            ref64 = (X.double() @ Q.double().T) * S.double()[None, :]
            ref_bf16 = ref64.to(torch.bfloat16)
            stream = torch.cuda.current_stream().cuda_stream
            for sk in (1, 2, 4):
                Y = torch.empty((T, N), dtype=torch.bfloat16, device=device)
                lib_tc.launch_dense_int8_bf16mma(
                    Q.data_ptr(), S.data_ptr(), X.data_ptr(), Y.data_ptr(),
                    K, N, T, sk, stream)
                torch.cuda.synchronize()
                err_vs_fp64 = (Y.double() - ref64).abs()
                ref_err_fp64 = (ref_bf16.double() - ref64).abs()
                rel_l2 = float((Y.double() - ref64).norm() / ref64.norm().clamp_min(1e-12))
                ref_rel_l2 = float((ref_bf16.double() - ref64).norm() / ref64.norm().clamp_min(1e-12))
                exact_bf16 = float((Y == ref_bf16).float().mean())
                assert rel_l2 < 5e-3, f"fail N={N} K={K} T={T} sk={sk} rel={rel_l2}"
                if T == 1 and sk == 1:
                    Yg = torch.empty((N,), dtype=torch.bfloat16, device=device)
                    lib_gemv.launch_dense_int8_gemv(
                        Q.data_ptr(), S.data_ptr(), X[0].data_ptr(), Yg.data_ptr(), K, N, stream)
                    torch.cuda.synchronize()
                    gemv_rel_l2 = float((Yg.double() - ref64[0]).norm() / ref64[0].norm().clamp_min(1e-12))
                    checks.append({
                        'N': N, 'K': K, 'T': T, 'splitk': sk,
                        'tc_rel_l2_vs_fp64': rel_l2,
                        'gemv_rel_l2_vs_fp64': gemv_rel_l2,
                        'bf16_floor_rel_l2': ref_rel_l2,
                        'tc_exact_bf16_frac': exact_bf16,
                    })
    return checks


def bench_graph(fn, reps=25, trials=5):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(stream.cuda_stream)
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        fn(stream.cuda_stream)
    stream.synchronize()
    ms_list = []
    for _ in range(trials):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        ms_list.append(s.elapsed_time(e) / reps)
    ms_list.sort()
    return ms_list[len(ms_list) // 2], ms_list


@torch.no_grad()
def main():
    device = torch.device('cuda')
    lib_tc, lib_gemv, lib_proxy = load_libs()

    # Warm GPU clocks
    a = torch.randn(4096, 4096, dtype=torch.bfloat16, device=device)
    for _ in range(100):
        b = a @ a
    torch.cuda.synchronize()
    del a, b

    print('[1/3] Verifying accuracy against FP64 oracle and dense_int8_gemv...', flush=True)
    checks = verify_accuracy(lib_tc, lib_gemv, device)
    for c in checks:
        print(f"  N={c['N']:5d} K={c['K']:4d} tc_rel={c['tc_rel_l2_vs_fp64']:.2e} "
              f"gemv_rel={c['gemv_rel_l2_vs_fp64']:.2e} bf16_floor={c['bf16_floor_rel_l2']:.2e} "
              f"exact_bf16={c['tc_exact_bf16_frac']:.4f}", flush=True)

    # First, tune best splitk per distinct Qwen4 shape at T=1 and T=4 (using a large pool > L2 to avoid caching)
    print('[2/3] Tuning split-K per distinct Qwen4 shape (streaming from HBM)...', flush=True)
    shape_defs = [
        ('gdn_in_proj', 12352, 2048, 30),
        ('gdn_out_proj', 2048, 4096, 30),
        ('attn_qkv', 9216, 2048, 10),
        ('attn_o_proj', 2048, 4096, 10),
        ('shared_gu', 1024, 2048, 40),
        ('shared_down', 2048, 512, 40),
        ('lm_head', 248320, 2048, 1),
        ('hc_down_inj', 260, 8192, 80),
        ('hc_up', 8192, 256, 80),
    ]

    per_shape = {}
    best_sk = {}
    for name, N, K, count in shape_defs:
        # Allocate enough distinct copies so total weight bytes >= 64 MB (exceeds 6 MB L2 by >10x)
        bytes_one = N * K
        n_buf = min(count, max(1, (64 * 1024 * 1024 + bytes_one - 1) // bytes_one))
        Qs = [torch.randint(-127, 128, (N, K), dtype=torch.int8, device=device) for _ in range(n_buf)]
        Ss = [torch.ones(N, dtype=torch.float32, device=device) * 0.01 for _ in range(n_buf)]
        X = torch.randn(8, K, dtype=torch.bfloat16, device=device)
        Y = torch.empty((8, N), dtype=torch.bfloat16, device=device)

        rec = {'N': N, 'K': K, 'count': count, 'bytes_total_mb': round(count * N * K / 1e6, 2)}
        # Baseline T=1 gemv
        def run_gemv(st):
            for i in range(count):
                j = i % n_buf
                lib_gemv.launch_dense_int8_gemv(Qs[j].data_ptr(), Ss[j].data_ptr(),
                                                X.data_ptr(), Y.data_ptr(), K, N, st)
        t_g1, _ = bench_graph(run_gemv, reps=15, trials=5)
        rec['gemv_T1_ms'] = round(t_g1, 4)

        # Tune splitk at T=4
        sk_times = {}
        for sk in (1, 2, 4):
            def run_tc_sk(st, sk=sk):
                for i in range(count):
                    j = i % n_buf
                    lib_tc.launch_dense_int8_bf16mma(Qs[j].data_ptr(), Ss[j].data_ptr(),
                                                     X.data_ptr(), Y.data_ptr(), K, N, 4, sk, st)
            t_sk, _ = bench_graph(run_tc_sk, reps=15, trials=5)
            sk_times[str(sk)] = round(t_sk, 4)
        chosen = int(min(sk_times, key=lambda k: sk_times[k]))
        best_sk[name] = chosen
        rec['best_splitk'] = chosen
        rec['splitk_T4_ms'] = sk_times

        # Sweep T=1..8 with chosen splitk, and proxy T=1..5
        rec['tc_by_T_ms'] = {}
        for T in (1, 2, 3, 4, 5, 6, 8):
            def run_tc(st, T=T, sk=chosen):
                for i in range(count):
                    j = i % n_buf
                    lib_tc.launch_dense_int8_bf16mma(Qs[j].data_ptr(), Ss[j].data_ptr(),
                                                     X.data_ptr(), Y.data_ptr(), K, N, T, sk, st)
            t_tc, _ = bench_graph(run_tc, reps=15, trials=5)
            rec['tc_by_T_ms'][str(T)] = round(t_tc, 4)

        rec['proxy_by_T_ms'] = {}
        for T in (1, 2, 3, 4, 5):
            def run_pr(st, T=T):
                for i in range(count):
                    j = i % n_buf
                    lib_proxy.launch_dense_proxy2(Qs[j].data_ptr(), Ss[j].data_ptr(),
                                                    X.data_ptr(), Y.data_ptr(), K, N, T, st)
            t_pr, _ = bench_graph(run_pr, reps=15, trials=5)
            rec['proxy_by_T_ms'][str(T)] = round(t_pr, 4)

        per_shape[name] = rec
        bw_T1 = (count * N * K / 1e9) / (rec['tc_by_T_ms']['1'] / 1e3)
        bw_T5 = (count * N * K / 1e9) / (rec['tc_by_T_ms']['5'] / 1e3)
        print(f"  {name:13s} ({count:2d}x {N:6d}x{K:4d}, sk={chosen}): "
              f"gemv1={rec['gemv_T1_ms']:.3f}ms | "
              f"TC T1={rec['tc_by_T_ms']['1']:.3f} T4={rec['tc_by_T_ms']['4']:.3f} "
              f"T5={rec['tc_by_T_ms']['5']:.3f} T8={rec['tc_by_T_ms']['8']:.3f}ms "
              f"({bw_T5:.0f} GB/s @T5) | proxy T5={rec['proxy_by_T_ms']['5']:.3f}ms", flush=True)
        del Qs, Ss, X, Y
        torch.cuda.empty_cache()

    # Full-model distinct-weight graph for the 80 dense projections + lm_head + shared (all 1.92 GB resident!)
    print('[3/3] Full distinct-buffer benchmark (1.92 GB all dense linears resident)...', flush=True)
    groups = [
        ('dense_proj_80', [('gdn_in_proj', 12352, 2048, 30), ('gdn_out_proj', 2048, 4096, 30),
                           ('attn_qkv', 9216, 2048, 10), ('attn_o_proj', 2048, 4096, 10)]),
        ('all_dense_with_lmhead_shared', [
            ('gdn_in_proj', 12352, 2048, 30), ('gdn_out_proj', 2048, 4096, 30),
            ('attn_qkv', 9216, 2048, 10), ('attn_o_proj', 2048, 4096, 10),
            ('shared_gu', 1024, 2048, 40), ('shared_down', 2048, 512, 40),
            ('lm_head', 248320, 2048, 1)]),
    ]
    # Allocate full distinct weights once for the superset
    mats = []
    for name, N, K, count in groups[1][1]:
        for _ in range(count):
            mats.append((name, N, K,
                         torch.randint(-127, 128, (N, K), dtype=torch.int8, device=device),
                         torch.ones(N, dtype=torch.float32, device=device) * 0.01,
                         best_sk[name]))
    X_max = torch.randn(8, 8192, dtype=torch.bfloat16, device=device)
    Y_max = torch.empty((8, 248320), dtype=torch.bfloat16, device=device)

    full_res = {}
    for gname, spec in groups:
        allowed = {s[0] for s in spec}
        sub = [m for m in mats if m[0] in allowed]
        total_bytes = sum(m[1] * m[2] for m in sub)
        gr = {'total_bytes_gb': round(total_bytes / 1e9, 4), 'launches': len(sub)}

        def run_g1(st, sub=sub):
            for _, N, K, Q, S, _ in sub:
                lib_gemv.launch_dense_int8_gemv(Q.data_ptr(), S.data_ptr(),
                                                X_max.data_ptr(), Y_max.data_ptr(), K, N, st)
        t_g1, _ = bench_graph(run_g1, reps=10, trials=5)
        gr['gemv_T1_ms'] = round(t_g1, 4)

        gr['tc_by_T_ms'] = {}
        gr['tc_by_T_gbs'] = {}
        for T in (1, 2, 3, 4, 5, 6, 8):
            def run_tc(st, sub=sub, T=T):
                for _, N, K, Q, S, sk in sub:
                    lib_tc.launch_dense_int8_bf16mma(Q.data_ptr(), S.data_ptr(),
                                                     X_max.data_ptr(), Y_max.data_ptr(),
                                                     K, N, T, sk, st)
            t_tc, _ = bench_graph(run_tc, reps=10, trials=5)
            gr['tc_by_T_ms'][str(T)] = round(t_tc, 4)
            gr['tc_by_T_gbs'][str(T)] = round((total_bytes / 1e9) / (t_tc / 1e3), 1)

        gr['proxy_by_T_ms'] = {}
        for T in (1, 2, 3, 4, 5):
            def run_pr(st, sub=sub, T=T):
                for _, N, K, Q, S, _ in sub:
                    lib_proxy.launch_dense_proxy2(Q.data_ptr(), S.data_ptr(),
                                                    X_max.data_ptr(), Y_max.data_ptr(),
                                                    K, N, T, st)
            t_pr, _ = bench_graph(run_pr, reps=10, trials=5)
            gr['proxy_by_T_ms'][str(T)] = round(t_pr, 4)

        full_res[gname] = gr
        print(f"  [{gname}] {gr['total_bytes_gb']:.3f} GB ({gr['launches']} launches): "
              f"gemv1={gr['gemv_T1_ms']:.3f}ms | "
              f"TC T1={gr['tc_by_T_ms']['1']:.3f} T4={gr['tc_by_T_ms']['4']:.3f} "
              f"T5={gr['tc_by_T_ms']['5']:.3f} T8={gr['tc_by_T_ms']['8']:.3f}ms "
              f"({gr['tc_by_T_gbs']['5']} GB/s @T5) | "
              f"proxy T1={gr['proxy_by_T_ms']['1']:.3f} T5={gr['proxy_by_T_ms']['5']:.3f}ms",
              flush=True)

    out = {
        'gpu': torch.cuda.get_device_name(0),
        'kernel': 'patches/dense_int8_tc_gemm.cu (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)',
        'exactness_note': 'Every int8 in [-128, 127] converts bit-exact to bf16; zero activation quantization.',
        'accuracy_checks': checks,
        'per_shape': per_shape,
        'full_distinct_buffers': full_res,
    }
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    print(f'Wrote {OUT}', flush=True)


if __name__ == '__main__':
    main()
