#!/usr/bin/env python3
"""Stage 6: cross-rate/dimension generalisation of searched nu=8 taps +
warm throughput (nu6 Triton vs nu8/nu10 fallback). Output: printed only."""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stcquant import SSTCQQuantizer, find_kmax_for_rate  # noqa: E402
from stcquant.sstcq import UNGERBOECK_POLYS  # noqa: E402
from search_trellis_packing import gap_db, tables_lfsr  # noqa: E402
from search_trellis_stage2 import gauss  # noqa: E402
from search_trellis_stage4 import make_q_any  # noqa: E402

dev = torch.device("cuda:0")

# nu8 baseline taps vs searched taps, all rates D128, seeds 999+3000 paired
h0, h1 = UNGERBOECK_POLYS[8]
base8 = tables_lfsr(8, h0 >> 1, h1 >> 1)
best8 = tables_lfsr(8, 161, 26)
qb = make_q_any(8, base8)
qbest = make_q_any(8, best8)
print("nu8 baseline taps:", h0 >> 1, h1 >> 1, " searched: 161 26")
for R in (1.0, 2.0, 3.0, 4.0, 5.0):
    Km, exR = find_kmax_for_rate(128, R)
    for seed in (999, 3000):
        X = gauss(seed, 4096, 128)
        gb, pv_b = gap_db(qb, X, Km, exR)
        gbest, pv_s = gap_db(qbest, X, Km, exR)
        d = 10 * torch.log10(pv_s.clamp(min=1e-30) / pv_b.clamp(min=1e-30))
        print(f"R{R} seed{seed}: base {gb:.4f} searched {gbest:.4f} diff {gbest-gb:+.4f} "
              f"(paired {float(d.mean()):+.4f} +/- {float(d.std()/d.numel()**0.5):.4f})", flush=True)
# D256 R3
Km, exR = find_kmax_for_rate(256, 3.0)
X = gauss(999, 2048, 256)
gb, _ = gap_db(qb, X, Km, exR)
gbest, _ = gap_db(qbest, X, Km, exR)
print(f"D256 R3 seed999: base {gb:.4f} searched {gbest:.4f} diff {gbest-gb:+.4f}", flush=True)

# warm throughput, D128 R3, N=8192, 3 reps take min (after 1 warmup call)
K3, _ = find_kmax_for_rate(128, 3.0)
Xb = gauss(4242, 8192, 128)
def timed(q, label):
    q.quantize_rotated(Xb[:256], K_max=K3, scale_lam=0.0, chunk=8192)  # warmup/JIT
    best = 1e9
    for _ in range(3):
        torch.cuda.synchronize(); t = time.time()
        q.quantize_rotated(Xb, K_max=K3, scale_lam=0.0, chunk=8192)
        torch.cuda.synchronize()
        best = min(best, time.time() - t)
    print(f"{label}: {8192/best:,.0f} vec/s", flush=True)

timed(SSTCQQuantizer(nu=6, device=dev), "nu6_triton_warm")
timed(make_q_any(8, best8), "nu8_fallback_warm")
timed(make_q_any(10, tables_lfsr(10, 692, 107)), "nu10_fallback_warm")
