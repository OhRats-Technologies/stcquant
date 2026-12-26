#!/usr/bin/env python3
"""Packed embeddings and error feedback against the reference decoder, on the CPU: PYTHONPATH=. python tests/test_packed_embedding.py"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.codecs.cpu_reference import ReferenceLinear, load_codebooks  # noqa: E402
from water.codecs.trellis2d.embedding import PackedEmbedding  # noqa: E402
from water.codecs.trellis2d.encode import pack_tensor_trellis2d  # noqa: E402

CPU = torch.device("cpu")


def loss(error: torch.Tensor, moment: torch.Tensor) -> float:
    return float(((error @ moment) * error).sum())


def main() -> None:
    torch.manual_seed(0)
    books, ids, failed = load_codebooks(), torch.randint(0, 200, (3, 17)), []
    for width in (640, 1024, 1100):  # the last one is not a multiple of the 128 columns of a tile
        weight = torch.randn(200, width) * torch.rand(200, 1)
        before = weight.clone()
        basis = torch.linalg.qr(torch.randn(width, width))[0]
        moment = basis.T @ torch.diag(torch.linspace(1, 0.05, width) ** 4) @ basis
        for rate in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0):
            plain = pack_tensor_trellis2d(weight, rate, CPU, col_rms=moment.diagonal().sqrt().numpy())
            dense = ReferenceLinear(plain, books).dense()
            rows = PackedEmbedding(plain, torch.float32, CPU)(ids)
            same = float((rows - dense[ids]).abs().max() / dense.abs().max())
            fed = pack_tensor_trellis2d(weight, rate, CPU, col_rms=moment.diagonal().sqrt().numpy(), second_moment=moment, ridge=0.01)
            ratio = loss(ReferenceLinear(fed, books).dense() - weight, moment) / loss(dense - weight, moment)
            untouched = torch.equal(weight, before)
            shapes = all(fed[k].shape == plain[k].shape and fed[k].dtype == plain[k].dtype for k in plain)
            ok = same < 1e-5 and ratio < 1 and shapes and untouched
            print(f"[{'ok' if ok else 'FAIL'}] width {width}, {rate} bits: rows differ by {same:.1e}, feedback leaves {ratio:.2f} of the loss")
            failed += [] if ok else [(width, rate)]
    print(f"FAILED: {failed}" if failed else "all checks passed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
