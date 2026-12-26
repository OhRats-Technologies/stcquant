"""A lookup table on disk with every row packed on its own, so that one read fetches a row.

A record is the row's scale in FP16 and then its trellis symbols, a byte per pair of columns: the 4-bit code of the weight
packs, along one row. The row is mixed by a Hadamard transform first, which makes the errors of its columns alike.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from water.codecs.cpu_reference import load_codebooks
from water.codecs.emit import CODEC_SPECS
from water.codecs.rht import rht_fwd, rht_inv

RATE = 4.0
SEED = 100003
SPEC = CODEC_SPECS[RATE]


def record_bytes(width: int) -> int:
    return 2 + width // 2


@torch.no_grad()
def pack_rows(rows: torch.Tensor) -> torch.Tensor:
    """`(n, width)` floats to `(n, record_bytes)` bytes. The width is a power of two."""
    from water.codecs.trellis2d.encode import get_universal_codebooks, viterbi_encode_2d

    n, width = rows.shape
    if width & (width - 1):
        raise ValueError(f"rows of {width} columns: the transform needs a power of two")
    x = rht_fwd(rows.float(), width, SEED)
    scale = x.pow(2).mean(1).sqrt().to(torch.float16)
    unit = x / scale.float().clamp_min(torch.finfo(torch.float16).tiny)[:, None]
    table = get_universal_codebooks(rows.device)[RATE].float()
    symbols, chosen = viterbi_encode_2d(unit.reshape(n, width // 2, 2), table, SPEC.n_states, SPEC.n_branches)
    # The scale that is best for the codes chosen.
    code = table[chosen.long()].reshape(n, width)
    scale = ((x * code).sum(1) / code.pow(2).sum(1)).to(torch.float16)
    return torch.cat([scale[:, None].view(torch.uint8), symbols.to(torch.uint8)], dim=1)


class RowDecoder:
    """Records back to rows, on the CPU."""

    def __init__(self, width: int) -> None:
        self.width = width
        self.table = load_codebooks()[RATE].astype(np.float32)
        self.basis = rht_inv(torch.eye(width), width, SEED).numpy()  # row i: what coefficient i adds

    def __call__(self, records: np.ndarray) -> np.ndarray:
        """`(n, record_bytes)` uint8 to `(n, width)` float32."""
        scale = records[:, :2].copy().view(np.float16).astype(np.float32)
        symbols = records[:, 2:].astype(np.int64)
        before = np.concatenate([np.zeros_like(symbols[:, :1]), symbols[:, :-1]], axis=1)
        code = self.table[(before & (SPEC.n_states - 1)) * SPEC.n_branches + symbols].reshape(-1, self.width)
        return (code * scale) @ self.basis


__all__: Sequence[str] = ("RowDecoder", "pack_rows", "record_bytes")
