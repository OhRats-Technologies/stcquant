#!/usr/bin/env python3
"""Exactness oracle and RTX 3090 CUDA-graph decode benchmark for F2BP mma.b1 kernels:
  1. Routed MoE: f2bp_bitplane_routed (2.008 bpw, 6 planes, D_c=512) vs deployed stc2_bitplane_u (2.1875 bpw, 7 planes)
  2. Dense linears: f2bp_bitplane_dense2 (4.015 bpw, 12 planes, D_c=512) vs deployed dense_int8_gemv (8.0 bpw)
"""
import ctypes
import json
import os
import subprocess
import sys

import numpy as np
import torch

from stcquant import bitplane
from stcquant.triton_kernels import rotate128_quantize_int8
from stcquant.conformal import make_rht_signs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_COEF = np.array([0.69832325, 0.40421388, 0.37509182, 0.36818635, 0.36289221, 0.22031263], dtype=np.float64)


def load_f2bp_lib():
    so = "/tmp/libf2bp_bitplane.so"
    L = ctypes.CDLL(so)
    L.launch_f2bp_bitplane_routed.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    L.launch_f2bp_bitplane_dense2.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    return L


def load_dense_int8_lib():
    src = os.path.join(ROOT, "patches", "dense_int8_gemv.cu")
    so = "/tmp/libdense_int8_gemv.so"
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(["/opt/cuda/bin/nvcc", "-O3", "-shared", "-Xcompiler", "-fPIC",
                        "-gencode", "arch=compute_86,code=sm_86", src, "-o", so], check=True)
    L = ctypes.CDLL(so)
    L.launch_dense_int8_gemv.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    return L


def bits32(w: torch.Tensor) -> torch.Tensor:
    """(..., 4, M) uint32 as int64 -> (..., M, 128) bits."""
    sh = torch.arange(32, device=w.device)
    b = (w.unsqueeze(-1) >> sh) & 1
    return b.movedim(-3, -2).reshape(*w.shape[:-2], w.shape[-1], 128)


@torch.no_grad()
def oracle_f2bp_weights(A: torch.Tensor, C: torch.Tensor, S: torch.Tensor, M: int, KB: int, chunk_blocks: int = 4):
    """Independent float64 PyTorch decoder for nu6_400 F2BP weights (KB, 4, M) uint32 + (M,) fp16."""
    m32 = 0xFFFFFFFF
    a = A.reshape(KB, 4, M).to(torch.int64) & m32
    c = C.reshape(KB, 4, M).to(torch.int64) & m32
    prev = torch.zeros_like(c)
    prev[:, 1:] = c[:, :-1]
    for kb in range(KB):
        if (kb % chunk_blocks) != 0:
            prev[kb, 0] = c[kb - 1, 3]
    fl = lambda k: ((c << k) | (prev >> (32 - k))) & m32
    c1, c2, c3, c4, c5, c6 = fl(1), fl(2), fl(3), fl(4), fl(5), fl(6)
    t56 = c5 ^ c6
    t456 = c4 ^ t56
    t3456 = c3 ^ t456
    planes = [a ^ t3456, c ^ t3456, c1 ^ t456, c1 ^ c2 ^ c5, c3 ^ t56, c1 ^ t3456 ^ c6]
    W = torch.zeros((KB, M, 128), dtype=torch.float64, device=A.device)
    for m, pw in enumerate(planes):
        pb = bits32(pw).double()
        W += C_COEF[m] * (1.0 - 2.0 * pb)
    W = W.permute(1, 0, 2).reshape(M, KB * 128)
    return W * S.double()[:, None]


@torch.no_grad()
def decode_int8_from_xp(XP: torch.Tensor, Xsc: torch.Tensor, KB: int) -> torch.Tensor:
    """Reconstruct exact float64 int8-quantized activation vector (N, KB*128) from XP, Xsc."""
    N = XP.shape[0]
    xp = XP.reshape(N, KB, 8, 4).to(torch.int64) & 0xFFFFFFFF
    sh = torch.arange(32, device=XP.device)
    # bit (N, KB, 8, 4, 32) -> (N, KB, 8, 128)
    b = ((xp.unsqueeze(-1) >> sh) & 1).reshape(N, KB, 8, 128).double()
    w = torch.tensor([1, 2, 4, 8, 16, 32, 64, -128], dtype=torch.float64, device=XP.device)
    q = (b * w[None, None, :, None]).sum(dim=2)  # (N, KB, 128)
    return (q * Xsc.double()[:, :, None]).reshape(N, KB * 128)


_L2_FLUSH = None

def bench_graph(fn, inner=40, reps=15, flush_l2=False):
    global _L2_FLUSH
    if flush_l2 and _L2_FLUSH is None:
        _L2_FLUSH = torch.empty(32 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    if flush_l2:
        times = []
        for _ in range(reps):
            _L2_FLUSH.zero_()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) * 1000.0)
        times.sort()
        return float(times[len(times) // 2])
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    torch.cuda.synchronize()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / inner)  # microseconds per launch
    times.sort()
    return float(times[len(times) // 2])


def main():
    dev = torch.device("cuda")
    Lf = load_f2bp_lib()
    Ld = load_dense_int8_lib()
    Ls = bitplane.lib()
    signs = make_rht_signs(128, seed=42, device=dev)
    stream = torch.cuda.current_stream().cuda_stream

    # ------------------------------------------------------------------
    # 1. Exactness verification (Routed 1-stage & Dense 2-stage)
    # ------------------------------------------------------------------
    torch.manual_seed(0)
    M_t, K_t, KB_t = 256, 1024, 8
    A0 = torch.randint(-2**31, 2**31, (KB_t, 4, M_t), dtype=torch.int32, device=dev)
    C0 = torch.randint(-2**31, 2**31, (KB_t, 4, M_t), dtype=torch.int32, device=dev)
    S0 = (torch.randn(M_t, device=dev) * 0.1).half()
    A1 = torch.randint(-2**31, 2**31, (KB_t, 4, M_t), dtype=torch.int32, device=dev)
    C1 = torch.randint(-2**31, 2**31, (KB_t, 4, M_t), dtype=torch.int32, device=dev)
    S1 = (torch.randn(M_t, device=dev) * 0.03).half()

    x = torch.randn((1, K_t), device=dev, dtype=torch.float32)
    XP, XS, Xsc = rotate128_quantize_int8(x, signs, planes=True)
    x_ref = decode_int8_from_xp(XP, Xsc, KB_t)[0]

    # Check routed 1-stage
    off = torch.zeros(1, dtype=torch.int32, device=dev)
    eid = torch.zeros(1, dtype=torch.int32, device=dev)
    Y_r = torch.empty((1, M_t), dtype=torch.float32, device=dev)
    Lf.launch_f2bp_bitplane_routed(
        A0.data_ptr(), C0.data_ptr(), S0.data_ptr(), off.data_ptr(), eid.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y_r.data_ptr(),
        M_t, KB_t, 1, 1, 4, stream)
    torch.cuda.synchronize()
    W0_ref = oracle_f2bp_weights(A0, C0, S0, M_t, KB_t, 4)
    y0_ref = (W0_ref @ x_ref).float()
    rel_routed = float((Y_r[0] - y0_ref).norm() / y0_ref.norm().clamp_min(1e-12))

    # Check dense 2-stage
    Y_d = torch.empty(M_t, dtype=torch.bfloat16, device=dev)
    Lf.launch_f2bp_bitplane_dense2(
        A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
        A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y_d.data_ptr(),
        M_t, KB_t, 4, stream)
    torch.cuda.synchronize()
    W1_ref = oracle_f2bp_weights(A1, C1, S1, M_t, KB_t, 4)
    yd_ref = ((W0_ref + W1_ref) @ x_ref).to(torch.bfloat16).float()
    rel_dense2 = float((Y_d.float() - yd_ref).norm() / yd_ref.norm().clamp_min(1e-12))
    print(f"Exactness check vs float64 oracle: routed_1stage rel_l2 = {rel_routed:.3e} | dense_2stage (bf16 out) rel_l2 = {rel_dense2:.3e}")
    assert rel_routed < 1e-4, f"Routed mismatch: {rel_routed}"
    assert rel_dense2 < 5e-3, f"Dense2 mismatch: {rel_dense2}"

    # ------------------------------------------------------------------
    # 2. RTX 3090 Routed MoE Benchmark (8 active experts, exact Qwen4 shapes)
    # ------------------------------------------------------------------
    print("\n=== RTX 3090 Routed MoE GEMV (8 active experts, CUDA graph median us) ===")
    routed_res = {}
    E = 8
    for tag, M, K in [("moe_gate_up_1024x2048", 1024, 2048), ("moe_down_2048x512", 2048, 512)]:
        KB = K // 128
        A = torch.randint(-2**31, 2**31, (E, KB, 4, M), dtype=torch.int32, device=dev)
        C = torch.randint(-2**31, 2**31, (E, KB, 4, M), dtype=torch.int32, device=dev)
        H = torch.randint(-2**31, 2**31, (E, KB, M), dtype=torch.int32, device=dev)
        S = torch.ones((E, M), dtype=torch.float16, device=dev)
        OFF = (torch.arange(E, dtype=torch.int32, device=dev) * (KB * 4 * M))
        EID = torch.arange(E, dtype=torch.int32, device=dev)
        x_in = torch.randn((1 if "gate_up" in tag else E, K), device=dev, dtype=torch.float32)
        expand = E if "gate_up" in tag else 1
        XP, XS, Xsc = rotate128_quantize_int8(x_in, signs, planes=True)
        Y = torch.empty((E, M), dtype=torch.float32, device=dev)

        us_stc2 = bench_graph(lambda: Ls.launch_stc2_bitplane_u(
            A.data_ptr(), C.data_ptr(), H.data_ptr(), OFF.data_ptr(), EID.data_ptr(),
            XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(), M, KB, E, expand, torch.cuda.current_stream().cuda_stream), flush_l2=True)
        us_f2bp = bench_graph(lambda: Lf.launch_f2bp_bitplane_routed(
            A.data_ptr(), C.data_ptr(), S.data_ptr(), OFF.data_ptr(), EID.data_ptr(),
            XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(), M, KB, E, expand, 4, torch.cuda.current_stream().cuda_stream), flush_l2=True)
        bytes_stc2 = E * M * K * 2.1875 / 8.0
        bytes_f2bp = E * M * K * (2.0 + 16.0 / K) / 8.0
        bw_stc2 = bytes_stc2 / (us_stc2 * 1e-6) / 1e9
        bw_f2bp = bytes_f2bp / (us_f2bp * 1e-6) / 1e9
        routed_res[tag] = dict(
            M=M, K=K, E=E, stc2_us=us_stc2, f2bp_us=us_f2bp,
            speedup=us_stc2 / us_f2bp, stc2_gbs=bw_stc2, f2bp_gbs=bw_f2bp,
        )
        print(f"  {tag:24s}: STC2={us_stc2:6.2f} us ({bw_stc2:5.1f} GB/s) | "
              f"F2BP={us_f2bp:6.2f} us ({bw_f2bp:5.1f} GB/s) | speedup={us_stc2/us_f2bp:.2f}x")

    # ------------------------------------------------------------------
    # 3. RTX 3090 Dense Linear Benchmark (T=1 decode, exact Qwen4 shapes)
    # ------------------------------------------------------------------
    print("\n=== RTX 3090 Dense Linear GEMV (T=1 decode, CUDA graph median us) ===")
    dense_res = {}
    for tag, M, K in [
        ("dense_shared_gu_1024x2048", 1024, 2048),
        ("dense_out_2048x2048", 2048, 2048),
        ("dense_qkv_4096x2048", 4096, 2048),
        ("dense_qkv_6144x2048", 6144, 2048),
        ("dense_down_2048x4096", 2048, 4096),
    ]:
        KB = K // 128
        Q8 = torch.randint(-127, 127, (M, K), dtype=torch.int8, device=dev)
        S8 = torch.ones(M, dtype=torch.float32, device=dev)
        X_bf16 = torch.randn(K, dtype=torch.bfloat16, device=dev)
        Y_bf16 = torch.empty(M, dtype=torch.bfloat16, device=dev)

        A0 = torch.randint(-2**31, 2**31, (KB, 4, M), dtype=torch.int32, device=dev)
        C0 = torch.randint(-2**31, 2**31, (KB, 4, M), dtype=torch.int32, device=dev)
        S0 = torch.ones(M, dtype=torch.float16, device=dev)
        A1 = torch.randint(-2**31, 2**31, (KB, 4, M), dtype=torch.int32, device=dev)
        C1 = torch.randint(-2**31, 2**31, (KB, 4, M), dtype=torch.int32, device=dev)
        S1 = torch.ones(M, dtype=torch.float16, device=dev)
        XP, XS, Xsc = rotate128_quantize_int8(X_bf16.float()[None, :], signs, planes=True)

        us_int8 = bench_graph(lambda: Ld.launch_dense_int8_gemv(
            Q8.data_ptr(), S8.data_ptr(), X_bf16.data_ptr(), Y_bf16.data_ptr(), K, M, torch.cuda.current_stream().cuda_stream), flush_l2=True)
        us_f2bp2 = bench_graph(lambda: Lf.launch_f2bp_bitplane_dense2(
            A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
            A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
            XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y_bf16.data_ptr(), M, KB, 4, torch.cuda.current_stream().cuda_stream), flush_l2=True)
        bytes_int8 = M * K * 1.0
        bytes_f2bp2 = M * K * (4.0 + 32.0 / K) / 8.0
        bw_int8 = bytes_int8 / (us_int8 * 1e-6) / 1e9
        bw_f2bp2 = bytes_f2bp2 / (us_f2bp2 * 1e-6) / 1e9
        dense_res[tag] = dict(
            M=M, K=K, int8_us=us_int8, f2bp2_us=us_f2bp2,
            speedup=us_int8 / us_f2bp2, int8_gbs=bw_int8, f2bp2_gbs=bw_f2bp2,
        )
        print(f"  {tag:28s}: int8={us_int8:6.2f} us ({bw_int8:5.1f} GB/s) | "
              f"F2BP-2st={us_f2bp2:6.2f} us ({bw_f2bp2:5.1f} GB/s) | speedup={us_int8/us_f2bp2:.2f}x")

    out_path = os.path.join(ROOT, "benchmarks", "results", "f2bp_decode_3090.json")
    json.dump({
        "gpu": torch.cuda.get_device_name(0),
        "exactness": {"routed_1stage_rel_l2": rel_routed, "dense_2stage_bf16_rel_l2": rel_dense2},
        "routed": routed_res,
        "dense": dense_res,
    }, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
