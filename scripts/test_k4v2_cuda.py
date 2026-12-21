#!/usr/bin/env python3
"""Parity and timing for the native CUDA K4V2 packed FlashDecode path.

Compares water.serving.flash_decode.flash_decode_k4v2 with the CUDA path on and
off against a materialized SDPA reference, then times both.

Usage: PYTHONPATH=. .venv-qwen4/bin/python scripts/test_k4v2_cuda.py [pos0]
"""

import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from water.serving import flash_decode as fd
from water.serving.quant_kv import QuantFullLayer


def main() -> int:
    dev = torch.device("cuda")
    torch.manual_seed(0)
    H_q, H_kv, L, D = 32, 2, 16, 128
    pos0 = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
    scale = D ** -0.5

    ql = QuantFullLayer(H_kv, D, pos0 + 2048, 4, 2, dev, torch.bfloat16)
    k_hist = torch.randn((1, H_kv, pos0, D), device=dev, dtype=torch.bfloat16) * 0.2
    v_hist = torch.randn((1, H_kv, pos0, D), device=dev, dtype=torch.bfloat16) * 0.2
    ql.prefill_store(k_hist, v_hist, pos0)

    q = torch.randn((1, H_q, L, D), device=dev, dtype=torch.bfloat16) * 0.2
    k_cur = torch.randn((1, H_kv, L, D), device=dev, dtype=torch.bfloat16) * 0.2
    v_cur = torch.randn((1, H_kv, L, D), device=dev, dtype=torch.bfloat16) * 0.2
    pos0_t = torch.tensor([pos0], device=dev, dtype=torch.int32)
    nblk_t = torch.tensor([ql.n_blocks], device=dev, dtype=torch.int32)
    sealed_t = torch.tensor([ql.sealed_end], device=dev, dtype=torch.int32)
    tmask = torch.ones((L, L), device=dev, dtype=torch.uint8)

    def run():
        return fd.flash_decode_k4v2(
            q, ql, k_cur, v_cur, pos0_t, nblk_t, sealed_t, tmask,
            scale=scale, total_splits=32, q_per_cta=8,
        )

    fd._K4V2_CUDA_ENABLED = True
    out_cuda = run().clone()
    torch.cuda.synchronize()
    fd._K4V2_CUDA_ENABLED = False
    out_tri = run().clone()
    torch.cuda.synchronize()
    fd._K4V2_CUDA_ENABLED = True

    km_all, vm_all = ql.materialize(pos0)
    ref = F.scaled_dot_product_attention(
        q,
        torch.cat([km_all[:, :, :pos0], k_cur], dim=2),
        torch.cat([vm_all[:, :, :pos0], v_cur], dim=2),
        scale=scale, enable_gqa=True,
    )

    ok = True
    for name, o in (("cuda", out_cuda), ("triton", out_tri)):
        d = (o - ref).abs().max().item()
        rel = ((o - ref).abs() / ref.abs().clamp_min(1e-3)).max().item()
        print(f"[{name}] max abs diff vs SDPA: {d:.6f}  max rel: {rel:.4f}")
        ok = ok and d < 0.05
    d_ct = (out_cuda - out_tri).abs().max().item()
    print(f"[cuda vs triton] max abs diff: {d_ct:.6f}")

    # Warm GPU clocks before timing
    _w = torch.randn((2048, 2048), device=dev, dtype=torch.float16)
    for _ in range(40): _w = _w @ _w
    torch.cuda.synchronize()

    def bench(iters: int = 30) -> float:
        for _ in range(5):
            run()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            run()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000 / iters

    fd._K4V2_CUDA_ENABLED = True
    ms_cuda = bench()
    fd._K4V2_CUDA_ENABLED = False
    ms_tri = bench()
    fd._K4V2_CUDA_ENABLED = True
    print(f"[cuda]   {ms_cuda:.3f} ms/layer at pos0={pos0}")
    print(f"[triton] {ms_tri:.3f} ms/layer at pos0={pos0}")
    print(f"speedup: {ms_tri / ms_cuda:.2f}x   (13 layers: {ms_tri * 13:.2f} -> {ms_cuda * 13:.2f} ms)")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
