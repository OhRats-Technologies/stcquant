"""Lossless rANS -> fixed-width transcode: exactness and GEMV speed against BF16 on the local GPU."""
import json
import sys
import time

import torch

sys.path.insert(0, "scripts")
from hf_job_dsv41_pack_rans import pack_matrix_rans  # noqa: E402
from stcquant import SphericalTrellisQuantizer, make_rht_signs  # noqa: E402
from stcquant.ball_codec import GibbsRANSCodec, find_kmax_for_rate  # noqa: E402
from stcquant.conformal import apply_inverse_transform  # noqa: E402
from stcquant.fixed_codes import FixedCodes  # noqa: E402

dev, D = "cuda", 256


def tm(f, it=50):
    f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(it):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1e3


q = SphericalTrellisQuantizer(nu=4, device=dev, tol_delta=0.10)
signs = make_rht_signs(D, seed=42, device=dev)
res = []
for rate, (m, n), tb in [(2.5, (4096, 4096), 4), (2.5, (16384, 7168), 4), (0.8, (2048, 4096), 2)]:
    K, _ = find_kmax_for_rate(D, rate)
    codec = GibbsRANSCodec(D, K, nu=4, q_bits=8, l_bits=16, device=dev)
    w = torch.randn(m, n, device=dev) / n ** 0.5
    sl, sc, _ = pack_matrix_rans(w, q, codec, rate, signs, D=D)
    sl, sc = sl.to(dev), sc.to(dev)
    U = codec.decode_reconstruct_gpu(sl, torch.ones(sl.shape[0], dtype=torch.int8, device=dev), sc.float())
    W = apply_inverse_transform(U, signs).reshape(m, n)
    del U
    fc = FixedCodes.from_rans(codec, sl, sc, (m, n), signs, total_bits=tb)
    x = torch.randn(1, n, device=dev)
    X = torch.randn(64, n, device=dev)
    r = dict(rate=rate, total_bits=tb, shape=[m, n],
             rel_err_gemv=((fc.matmul(x) - x @ W.T).norm() / (x @ W.T).norm()).item(),
             rel_err_batch=((fc.matmul(X) - X @ W.T).norm() / (X @ W.T).norm()).item(),
             escapes_frac=fc.esc_row.numel() / (m * n), bits_per_weight=fc.nbytes * 8 / (m * n),
             rans_bits_per_weight=(sl.numel() + sc.numel() * 2) * 8 / (m * n))
    if tb == 4:
        ids = torch.tensor([0, 17, m - 1], device=dev)
        r["rel_err_rows"] = ((fc.decode_rows(ids) - W[ids].bfloat16()).norm() / W[ids].norm()).item()
    wb, xb = W.bfloat16(), x.bfloat16()
    r["ms_bf16_gemv"] = tm(lambda: xb @ wb.T)
    r["ms_fixed_gemv"] = tm(lambda: fc.matmul(x))
    r["GBps_fixed"] = fc.nbytes / r["ms_fixed_gemv"] / 1e6
    r["speedup_vs_bf16"] = r["ms_bf16_gemv"] / r["ms_fixed_gemv"]
    print(json.dumps(r), flush=True)
    res.append(r)
    del W, wb, fc, sl
    torch.cuda.empty_cache()
json.dump(res, open("benchmarks/results/fixed_codes_3090.json", "w"), indent=1)
