#!/usr/bin/env python3
"""Decoded packs against the reference decoder and the matrices that were packed: PYTHONPATH=. python tests/test_decoded.py"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.codecs.cpu_reference import ReferenceLinear, load_codebooks  # noqa: E402
from water.codecs.emit import SCALAR_CLIP_SIGMA  # noqa: E402
from water.codecs.trellis2d.encode import pack_moe_trellis2d, pack_tensor_trellis2d  # noqa: E402
from water.runtime.decoded import dense_matrix, expert_matrices  # noqa: E402

CPU = torch.device("cpu")
torch.manual_seed(0)
matrix, experts, last = torch.randn(64, 384), torch.randn(2, 64, 256), 1.0
for rate in (1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0):
    packed = pack_tensor_trellis2d(matrix, rate=rate, dev=CPU)
    got, want = dense_matrix(packed, CPU), ReferenceLinear(packed, load_codebooks()).dense()
    apart = float((got - want).norm() / want.norm())
    moe = expert_matrices(pack_moe_trellis2d(experts, rate=rate, dev=CPU), CPU).float()
    lost = float((moe - experts).pow(2).mean() / experts.pow(2).mean())
    print(f"{rate} bits: dense differs from the reference by {apart:.1e}, experts lose {lost:.4f}")
    assert apart < 1e-5 and lost < last
    if rate > 4:  # a uniform quantizer loses step^2 / 12, and a little more where it clips
        step = SCALAR_CLIP_SIGMA[int(rate)] / (2 ** (int(rate) - 1) - 1)
        assert abs(lost / (step**2 / 12) - 1) < 0.1
    else:  # a trellis code is near the rate-distortion bound
        assert 4.0**-rate < lost < 2.2 * 4.0**-rate
    last = lost
print("PASSED")
