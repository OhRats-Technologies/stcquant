"""Error feedback between the 128-column blocks of a weight matrix.

A layer turns the weight error `e` of one output into the loss `e H e'`, where `H` is the second moment of its inputs.
Inputs are correlated, so `H` is far from diagonal. Written as `H = M D M'` with `M` unit upper block triangular,

    e H e' = sum over blocks k of  r_k D_k r_k',   r_k = e_k + sum over j < k of e_j M_jk.

Coding block k with the target `x_k + sum_j e_j M_jk` instead of `x_k` makes its coding error equal to `r_k`: what the
earlier blocks got wrong no longer adds to the loss, it moves the next targets. The stored format does not change.
"""

from __future__ import annotations

from typing import Callable, Tuple

import torch

BLOCK = 128  # columns of a tile, whose lanes the encoder codes together


@torch.no_grad()
def block_factor(second_moment: torch.Tensor, ridge: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """`(M, D)` of `H + ridge * mean(diag H) * I`, with `D` as its diagonal blocks `(n / 128, 128, 128)`."""
    n = second_moment.shape[0]
    h = second_moment.double()
    h = h + torch.eye(n, dtype=h.dtype, device=h.device) * (ridge * h.diagonal().mean())
    # The Cholesky factor of the matrix in reverse order is, reversed back, an upper factor: H = U U'.
    upper = torch.linalg.cholesky(h.flip(0, 1)).flip(0, 1)
    blocks = n // BLOCK
    pivots = torch.stack([upper[k * BLOCK : (k + 1) * BLOCK, k * BLOCK : (k + 1) * BLOCK] for k in range(blocks)])
    mix = torch.empty_like(upper)
    for k in range(blocks):
        cols = slice(k * BLOCK, (k + 1) * BLOCK)
        mix[:, cols] = torch.linalg.solve_triangular(pivots[k], upper[:, cols], upper=True, left=False)
    return mix.float(), (pivots @ pivots.transpose(1, 2)).float()


@torch.no_grad()
def encode_blocks(x: torch.Tensor, mix: torch.Tensor, encode: Callable[[torch.Tensor, int], torch.Tensor]) -> torch.Tensor:
    """Code `x` (rows, n) block by block. `encode(target, k)` stores block k and returns what it decodes to."""
    decoded, error = torch.empty_like(x), torch.zeros_like(x)
    for k in range(x.shape[1] // BLOCK):
        cols, before = slice(k * BLOCK, (k + 1) * BLOCK), k * BLOCK
        target = x[:, cols] + error[:, :before] @ mix[:before, cols]
        decoded[:, cols] = encode(target, k)
        error[:, cols] = x[:, cols] - decoded[:, cols]
    return decoded


@torch.no_grad()
def best_row_scale(x: torch.Tensor, decoded: torch.Tensor, second_moment: torch.Tensor) -> torch.Tensor:
    """Factor of each decoded row that makes its loss smallest."""
    seen = decoded @ second_moment
    return (seen * x).sum(1) / (seen * decoded).sum(1).clamp_min(torch.finfo(torch.float32).tiny)
