#!/usr/bin/env python3
"""
Reproducible RTX 3090 Benchmark:
  1. Online 128-token encode latency (`2,048` vecs = 1 layer x 128 tokens)
  2. End-to-end GQA-4 FlashDecode (`H_kv=8, H_q=32, D=128, FP16`) across 4K-32K
     comparing FP16 SDPA, f1a5dc1 1-Sym SoA, Exact C* 2-Sym Warp-Tiled (`STCQuant2SymCodec`),
     and Zero-rANS `STCQuantTurboCodec` (`35 B/vec = 2.1875 bpe`).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from stcquant import (
    GibbsRANSCodec,
    SSTCQQuantizer,
    STCQuant2SymCodec,
    STCQuantTurboCodec,
    find_kmax_for_rate,
)

dev = torch.device("cuda:0")


def bench_us(fn, warmup: int = 10, reps: int = 35) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    return float(np.median(ts))


def main() -> None:
    aw = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
    for _ in range(25):
        aw = aw @ aw
    torch.cuda.synchronize()
    del aw

    D = 128
    K_max, _ = find_kmax_for_rate(D, 2.0)
    g = torch.Generator(device=dev).manual_seed(2026)

    # 1. Encode latency (2,048 vecs = 1 layer x 128 tokens)
    Y = torch.randn((2048, D), generator=g, device=dev)
    turbo4 = STCQuantTurboCodec(D=D, nu=4, device="cuda")
    t_tu_1s = bench_us(lambda: turbo4.encode_rotated(Y, antipodal=False), 5, 20) / 1000.0
    t_tu_ap = bench_us(lambda: turbo4.encode_rotated(Y, antipodal=True), 5, 20) / 1000.0
    print("=== 1. Online 128-Token Encode Latency (2,048 vecs = 1 layer x 128 tokens) ===")
    print(f"  STCQuantTurboCodec S=16 (1-sign, 35B/vec):    {t_tu_1s:.3f} ms/layer ({t_tu_1s * 36:.1f} ms / 36 layers)")
    print(f"  STCQuantTurboCodec S=16 (antipodal, 35B/vec): {t_tu_ap:.3f} ms/layer ({t_tu_ap * 36:.1f} ms / 36 layers)")

    # 2. End-to-End GQA-4 FlashDecode (H_kv=8, H_q=32, D=128, FP16)
    codec1 = GibbsRANSCodec.fast_kv(D=D, K_max=K_max, nu=6, device="cuda")
    codec2 = STCQuant2SymCodec(D=D, rate_bpe=2.0, nu=6, q_bits=11, device="cuda")
    turbo6 = STCQuantTurboCodec(D=D, nu=6, device="cuda")
    q_enc = SSTCQQuantizer(nu=6, device=dev, tol_delta=0.02)

    H_s, T_s = 8, 256
    N_s = H_s * T_s
    Xk = torch.randn((N_s, D), generator=g, device=dev)
    Xv = torch.randn((N_s, D), generator=g, device=dev)
    uk, sk = q_enc._encode_ball_with_sign_certified(Xk, K_max, tol_delta=0.02, gap_tol=0.01)
    uv, sv = q_enc._encode_ball_with_sign_certified(Xv, K_max, tol_delta=0.02, gap_tol=0.01)
    mk = ((uk.abs() * 2.0 - 1.0) * 0.5).round().to(torch.int16)
    mv = ((uv.abs() * 2.0 - 1.0) * 0.5).round().to(torch.int16)
    sck = (torch.randn((N_s,), generator=g, device=dev).abs().clamp(min=0.1) * sk.float()).half()
    scv = (torch.randn((N_s,), generator=g, device=dev).abs().clamp(min=0.1) * sv.float()).half()

    k_sl1 = codec1.encode_gpu_soa(mk)
    v_sl1 = codec1.encode_gpu_soa(mv)
    k_t2 = codec2.pack_magnitudes(mk)
    v_t2 = codec2.pack_magnitudes(mv)
    km_t, ksc_t, ks0_t = turbo6.encode_rotated(Xk, antipodal=False)
    vm_t, vsc_t, vs0_t = turbo6.encode_rotated(Xv, antipodal=False)

    print(f"\n=== 2. End-to-End GQA-4 FlashDecode ({torch.cuda.get_device_name(0)}, H_kv=8, H_q=32, D=128, FP16) ===")
    for ctx_k in [4, 8, 16, 32]:
        H, T = 8, ctx_k * 1024
        N = H * T
        rep = N // N_s
        ksl1 = k_sl1.repeat(1, rep).contiguous()
        vsl1 = v_sl1.repeat(1, rep).contiguous()
        kt2 = k_t2.repeat(rep, 1, 1).contiguous()
        vt2 = v_t2.repeat(rep, 1, 1).contiguous()
        ksc = sck.repeat(rep).contiguous()
        vsc = scv.repeat(rep).contiguous()
        kmt = km_t.repeat(1, rep).contiguous()
        vmt = vm_t.repeat(1, rep).contiguous()
        ks0 = ks0_t.repeat(rep).contiguous()
        vs0 = vs0_t.repeat(rep).contiguous()

        q_fp16 = torch.randn((H, 4, D), device=dev, dtype=torch.float16)
        k_fp16 = torch.randn((H, T, D), device=dev, dtype=torch.float16)
        v_fp16 = torch.randn((H, T, D), device=dev, dtype=torch.float16)
        q_sdpa = q_fp16.unsqueeze(2)

        t_fp16 = bench_us(
            lambda: F.scaled_dot_product_attention(
                q_sdpa, k_fp16.unsqueeze(1).expand(-1, 4, -1, -1), v_fp16.unsqueeze(1).expand(-1, 4, -1, -1)
            )
        )
        t_1s = min(
            bench_us(lambda bn=bn, nw=nw: codec1.fused_gqa_decode_soa(q_fp16, ksl1, ksc, vsl1, vsc, T, block_n=bn, num_warps=nw))
            for bn in (128, 256)
            for nw in (2, 4)
        )
        t_2s = min(
            bench_us(lambda bn=bn, nw=nw: codec2.fused_gqa_decode_warptiled(q_fp16, kt2, ksc, vt2, vsc, T, block_n=bn, num_warps=nw))
            for bn in (128, 256)
            for nw in (2, 4)
        )
        t_tb = min(
            bench_us(lambda bn=bn, nw=nw: turbo6.fused_gqa_decode_turbo(q_fp16, kmt, ksc, ks0, vmt, vsc, vs0, T, block_n=bn, num_warps=nw))
            for bn in (128, 256)
            for nw in (2, 4)
        )
        print(
            f"  ctx={ctx_k:2d}k | FP16 SDPA={t_fp16:5.1f} us | 1-Sym SoA={t_1s:5.1f} us | "
            f"Exact-2SymWT({codec2.slot_bytes}B)={t_2s:5.1f} us ({t_fp16/t_2s:.2f}x FP16) | "
            f"Turbo(35B)={t_tb:5.1f} us ({t_fp16/t_tb:.2f}x FP16)"
        )


if __name__ == "__main__":
    main()
