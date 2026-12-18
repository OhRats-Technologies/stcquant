"""Shared Qwen4 routed-expert encoders for the matched-protocol runners.

`encode_routed_bank_any` moved verbatim from the retired run_qwen4_rb_sweep_2g_to_34g.py
(recoverable at commit e60f773); it is the encoder behind the ideal-codec ceiling numbers.
"""
import torch

from benchmarks.run_qwen4_pareto_fix import encode_progressive_routed_1to8
from stcquant.f2bp_codec import encode_reconstruct_f2bp_frac, largest_pow2_divisor


@torch.no_grad()
def encode_routed_bank_any(W_cpu: torch.Tensor, rates_needed, device: torch.device):
    E, M, K = W_cpu.shape
    b_rht = largest_pow2_divisor(K, cap=2048)
    D_use = min(512, b_rht)
    out = {}
    if 0 in rates_needed:
        out[0] = torch.zeros((E, M, K), dtype=torch.bfloat16, device="cpu")
    for m, rc in [(8, -8), (4, -4), (2, -2)]:
        if rc in rates_needed:
            buf = torch.empty((E, M, K), dtype=torch.bfloat16, device="cpu")
            for e0 in range(0, E, 32):
                e1 = min(E, e0 + 32)
                ne = e1 - e0
                wf = W_cpu[e0:e1].to(device, dtype=torch.bfloat16).reshape(ne * M, K)
                buf[e0:e1] = encode_reconstruct_f2bp_frac(wf, m=m, b_rht=b_rht, D_c=D_use, const_scale=True).reshape(ne, M, K).cpu()
            out[rc] = buf
    int_rates = [r for r in rates_needed if r in (1, 2, 3, 4, 5, 6, 7, 8, 16)]
    if int_rates:
        prog = encode_progressive_routed_1to8(W_cpu, device, int_rates)
        out.update(prog)
    return out


