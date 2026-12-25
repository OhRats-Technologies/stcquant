#!/usr/bin/env python3
"""Core checks for the Water codec on a CUDA GPU.

1. RHT round trip is exact to float32 rounding.
2. `encode_at_slope` returns the minimum of `sq_err + lam * bits` over its candidates.
3. Total bits of `encode_at_slope` do not increase with the slope.
4. `pack_rht_ectcq` followed by `unpack_rht_ectcq` reproduces the reconstruction bit for bit,
   including a heavy-outlier tensor at high rate whose index alphabet exceeds 4096 symbols.
5. CPU rANS packs and unpacks a symbol stream exactly.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.codecs.ectcq import encode_at_slope, verify_rans_roundtrip  # noqa: E402
from water.codecs.rans import pack_rht_ectcq, unpack_rht_ectcq  # noqa: E402
from water.codecs.rht import rht_fwd, rht_inv  # noqa: E402


def main():
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(0)
    W = (torch.randn(256, 1024, generator=g) * torch.linspace(0.2, 2.0, 1024)).to(torch.bfloat16)

    x = W.float().to(dev)
    err = (rht_inv(rht_fwd(x, 1024, 7), 1024, 7) - x).abs().max().item()
    assert err < 1e-4, err
    print(f"[ok] RHT round trip, max abs error {err:.2e}")

    energy = float(W.double().pow(2).sum())
    bits_prev = None
    for lam_bit in (1e-4, 1e-3, 1e-2):
        lam = lam_bit * energy / W.numel()
        _, st = encode_at_slope(W, lam, lossless_bpw=10.5, device=dev, n_em=2)
        costs = {c: e + lam * b for c, (e, b) in st.candidates.items()}
        assert abs(min(costs.values()) - st.J) <= 1e-9 * max(1.0, abs(st.J)), (costs, st.J)
        if bits_prev is not None:
            assert st.bits <= bits_prev + 1e-6, (st.bits, bits_prev)
        bits_prev = st.bits
        print(f"[ok] slope {lam_bit:g}: choice={st.choice} bpw={st.per_weight(W.numel()):.3f} "
              f"rel_mse={st.sq_err / energy:.3e}")

    lam_u = 1e-3
    packed, rec, stats = pack_rht_ectcq(W, lam_u, n_em=2, device=dev)
    dec = unpack_rht_ectcq(packed, device=dev).cpu()
    assert torch.equal(dec.view(torch.int16), rec.to(torch.bfloat16).view(torch.int16))
    print(f"[ok] rANS pack bit-exact, {stats['packed_bpw']:.3f} bpw, rel_mse {stats['rel_mse']:.3e}")

    Wo = (torch.randn(1024, 2048, generator=g) * 0.02)
    Wo[3, 5], Wo[100, 7] = 9.6, -9.6
    Wo = Wo.to(torch.bfloat16)
    packed, rec, stats = pack_rht_ectcq(Wo, 1.52e-6, n_em=2, device=dev)
    stride = int(packed["freq_k"].shape[1])
    assert stride > 4096, stride
    dec = unpack_rht_ectcq(packed, device=dev).cpu()
    assert torch.equal(dec.view(torch.int16), rec.to(torch.bfloat16).view(torch.int16))
    print(f"[ok] outlier rANS pack bit-exact, alphabet {stride}, {stats['packed_bpw']:.3f} bpw")

    sym = np.random.default_rng(0).geometric(0.3, size=100_000).clip(max=60).astype(np.int64)
    assert verify_rans_roundtrip(sym)
    print("[ok] CPU rANS round trip")


if __name__ == "__main__":
    main()
