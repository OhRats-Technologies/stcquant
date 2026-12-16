"""Exactness and speed of the packed GEMV against decode-then-matmul and BF16 GEMV."""
import json
import sys
import time

import torch

sys.path.insert(0, "scripts")
from hf_job_dsv41_pack_rans import pack_matrix_rans  # noqa: E402
from stcquant import SphericalTrellisQuantizer, make_rht_signs  # noqa: E402
from stcquant.ball_codec import GibbsRANSCodec, find_kmax_for_rate  # noqa: E402
from stcquant.conformal import apply_inverse_transform  # noqa: E402
from stcquant.packed_gemv import packed_gemv, start_states  # noqa: E402

D = 256
dev = "cuda"


def timeit(fn, it=50):
    fn(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1e3


res = []
q = SphericalTrellisQuantizer(nu=4, device=dev, tol_delta=0.10)
signs = make_rht_signs(D, seed=42, device=dev)
for rate, (m, n) in [(2.50, (4096, 4096)), (0.80, (2048, 4096))]:
    K, _ = find_kmax_for_rate(D, rate)
    codec = GibbsRANSCodec(D, K, nu=4, q_bits=8, l_bits=16, device=dev)
    torch.manual_seed(0)
    w = torch.randn(m, n, device=dev) / n ** 0.5
    sl, sc, _ = pack_matrix_rans(w, q, codec, rate, signs, D=D)
    sl, sc = sl.to(dev), sc.to(dev)
    x = torch.randn(n, device=dev)

    def dequant():
        u = codec.decode_reconstruct_gpu(sl, torch.ones(sl.shape[0], dtype=torch.int8, device=dev), sc)
        return apply_inverse_transform(u, signs).reshape(m, n)

    w_hat = dequant()
    y_ref = w_hat @ x
    sc = sc.float()
    st = start_states(codec, sl)
    y = packed_gemv(codec, sl, sc, signs, x, (m, n), start=st)
    rel = ((y - y_ref).norm() / y_ref.norm()).item()
    wb = w_hat.to(torch.bfloat16)
    xb = x.to(torch.bfloat16)
    packed_bytes = sl.numel() + sc.numel() * 2 + st.numel()
    r = dict(rate=rate, shape=[m, n], rel_err_vs_dequant=rel,
             packed_MB=packed_bytes / 1e6, bf16_MB=m * n * 2 / 1e6,
             ms_packed_2pass=timeit(lambda: packed_gemv(codec, sl, sc, signs, x, (m, n))),
             ms_packed=timeit(lambda: packed_gemv(codec, sl, sc, signs, x, (m, n), start=st)),
             ms_dequant_then_gemv=timeit(lambda: dequant() @ x, it=10),
             ms_bf16_gemv=timeit(lambda: wb @ xb))
    r["packed_GBps"] = packed_bytes / r["ms_packed"] / 1e6
    print(json.dumps(r), flush=True)
    res.append(r)
json.dump(res, open("benchmarks/results/packed_gemv_3090.json", "w"), indent=1)
