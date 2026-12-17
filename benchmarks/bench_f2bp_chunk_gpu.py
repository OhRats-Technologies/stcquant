"""Zero-carry chunk-parallel F2BP (nu=5, 6) vs STC2-T on RTX 3090.

Tests splitting each 2048-weight row into C independent zero-carry chunks of
length D_c in {2048, 512, 256, 128} (pinned s_0 = 0 at every chunk boundary,
0 extra stored bits, single FP16 row scale). Measures:
  1. Distortion vs full-row F2BP and deployed STC2 on i.i.d. N(0,1) and real
     Qwen4 L18 BF16 shared_expert gate_proj + up_proj (RHT-2048).
  2. RTX 3090 wall-clock encode ms vs STC2-T across batch sizes 512..65536.
"""
import json
import math
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_f2bp_vs_stc2 as bv


def encode_chunked_gpu(Wr: torch.Tensor, kern, D_c: int):
    """Wr: (N, K) float32 on CUDA. Reshape to (N * (K // D_c), D_c), run Triton
    uncoded Viterbi with pinned s_0=0, decode via lvt[yo.t()], then compute single FP16 LS row scale."""
    N, K = Wr.shape
    assert K % D_c == 0
    _, _, _, lvt = kern
    rms = Wr.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    Xn = (Wr / rms).reshape(N * (K // D_c), D_c).contiguous()
    packed, _sc_chunk, yo = bv.uncoded_encode_gpu(Xn, kern)
    # yo is (D_c, N * C) uint8 plane indices -> transpose to (N * C, D_c), lookup levels
    U = lvt[yo.t().long()].reshape(N, K)
    # Exact per-row LS FP16 scale (16 bits per K=2048 weights = 0.0078 bpw)
    sc = ((Wr * U).sum(dim=1, keepdim=True) / U.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12))
    sc16 = sc.to(torch.float16).to(torch.float32)
    return sc16 * U, sc16


def main():
    dev = "cuda"
    d = json.load(open("benchmarks/results/f2bp_vs_stc2_structured.json"))
    codes = {r["code"]: r for r in d["uncoded_viterbi_confirm"]["results"]}
    c5 = codes["nu5_2000"]
    c6 = codes["nu6_400"]

    m5 = np.array(c5["masks"], dtype=np.uint32)
    lv5 = np.array(c5["levels"], dtype=np.float64)
    m6 = np.array(c6["masks"], dtype=np.uint32)
    lv6 = np.array(c6["levels"], dtype=np.float64)

    kern5 = bv.uncoded_triton_kernel(m5, lv5, 12)
    kern6 = bv.uncoded_triton_kernel(m6, lv6, 14)

    # 1. Quality test on real Qwen4 L18 BF16 (1024 x 2048, RHT-2048)
    with safe_open(os.path.expanduser(bv.REAL_SHARD), "pt") as f:
        W_np = np.concatenate([
            f.get_tensor(bv.REAL_KEY).float().numpy(),
            f.get_tensor(bv.REAL_KEY.replace("gate_proj", "up_proj")).float().numpy(),
        ])
    T2 = bv._rht(2048, 7).astype(np.float32)
    Wr = torch.tensor(W_np @ T2.T, dtype=torch.float32, device=dev)
    w_energy = float(Wr.pow(2).sum())

    # STC2 reference on same real matrix (RHT-128)
    tc = bv.STCQuantTurboCodec(D=128, nu=4, device=dev)
    T1 = np.kron(np.eye(2048 // 128, dtype=np.float32), bv._rht(128, 42).astype(np.float32))
    Y128 = torch.tensor((W_np @ T1.T).reshape(-1, 128), dtype=torch.float32, device=dev)
    rec_stc2 = tc.decode_to_float(*tc.encode_rotated(Y128, antipodal=True)).reshape(W_np.shape)
    stc2_nmse = float((rec_stc2 - Y128.reshape(W_np.shape)).pow(2).sum() / Y128.pow(2).sum())
    print(f"Real Qwen4 L18 (1024x2048) STC2 deployed (2.1875 bpw): NMSE = {stc2_nmse:.5f}")

    qual_res = {"stc2_real_nmse": stc2_nmse, "chunks": []}
    for name, kern, nu in [("nu5", kern5, 5), ("nu6", kern6, 6)]:
        for D_c in (2048, 512, 256, 128):
            W_rec, _ = encode_chunked_gpu(Wr, kern, D_c)
            nmse = float((Wr - W_rec).pow(2).sum() / w_energy)
            vs_stc2_db = 10.0 * math.log10(nmse / stc2_nmse)
            qual_res["chunks"].append(dict(code=name, nu=nu, D_c=D_c, C=2048 // D_c,
                                           real_nmse=nmse, vs_stc2_db=vs_stc2_db))
            print(f"  {name} D_c={D_c:4d} (C={2048//D_c:2d}x par, 2.0078 bpw): "
                  f"real NMSE={nmse:.5f} (vs STC2: {vs_stc2_db:+.3f} dB)", flush=True)

    # 2. Fair RTX 3090 timing across batch sizes 512..65536 (cols=2048)
    print("\n=== RTX 3090 Wall-Clock Timing (cols=2048, median ms) ===")
    print(f"{'Rows':>6s} | {'STC2-T':>8s} | {'nu6 full':>8s} | {'nu6 c512':>8s} | {'nu6 c256':>8s} | {'nu5 c256':>8s} | {'nu6 c256 vs STC2-T':>18s}")
    timing_res = {}
    for nrows in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
        X = torch.randn((nrows, 2048), dtype=torch.float32, device=dev)
        X128 = X.reshape(-1, 128).contiguous()

        t_stc2t = bv._bench_cuda(lambda: bv.stc2_encode_transposed(tc, X128), reps=7, warmup_s=0.5)
        t_nu6_full = bv._bench_cuda(lambda: bv.uncoded_encode_gpu(X, kern6), reps=7, warmup_s=0.5)
        X512 = X.reshape(nrows * 4, 512).contiguous()
        t_nu6_512 = bv._bench_cuda(lambda: bv.uncoded_encode_gpu(X512, kern6), reps=7, warmup_s=0.5)
        X256 = X.reshape(nrows * 8, 256).contiguous()
        t_nu6_256 = bv._bench_cuda(lambda: bv.uncoded_encode_gpu(X256, kern6), reps=7, warmup_s=0.5)
        t_nu5_256 = bv._bench_cuda(lambda: bv.uncoded_encode_gpu(X256, kern5), reps=7, warmup_s=0.5)

        speedup = t_stc2t / t_nu6_256
        timing_res[str(nrows)] = dict(
            stc2_t_ms=t_stc2t,
            nu6_full_ms=t_nu6_full,
            nu6_c512_ms=t_nu6_512,
            nu6_c256_ms=t_nu6_256,
            nu5_c256_ms=t_nu5_256,
            nu6_c256_speedup_vs_stc2t=speedup,
        )
        print(f"{nrows:6d} | {t_stc2t:8.3f} | {t_nu6_full:8.3f} | {t_nu6_512:8.3f} | "
              f"{t_nu6_256:8.3f} | {t_nu5_256:8.3f} | {speedup:17.2f}x", flush=True)

    out_path = "benchmarks/results/f2bp_chunk_gpu_3090.json"
    json.dump({"quality": qual_res, "timing": timing_res}, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
