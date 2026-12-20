"""Randomized Hadamard transform (RHT): 1-sided and 2-sided permuted orthogonal mixing.

`rht_fwd` / `rht_inv` (1-sided, row-wise) and `rht2_fwd` / `rht2_inv` (2-sided permuted,
`H_N P_N W P_K H_K`) are exact inverses for any power-of-two block sizes dividing the
corresponding dimensions. Signs and permutations are deterministic functions of
(dim, seed_offset).
"""
from typing import Dict, Optional, Tuple

import torch

_RHT_SIGNS: Dict[Tuple[int, str, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_RHT_PERMS: Dict[Tuple[int, str, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def largest_pow2_divisor(n: int, cap: Optional[int] = None) -> int:
    b = n & -n
    if cap is not None:
        while b > cap:
            b //= 2
    return b


@torch.no_grad()
def fwht_gpu(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    out = x
    h = 1
    while h < n:
        out = out.view(*x.shape[:-1], -1, 2, h)
        a = out[..., 0, :]
        b = out[..., 1, :]
        out = torch.stack((a + b, a - b), dim=-2).reshape_as(x)
        h *= 2
    return out * (n ** -0.5)


def get_rht_signs(n: int, device: torch.device, seed_offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (n, str(device), seed_offset)
    if key not in _RHT_SIGNS:
        gen = torch.Generator(device="cpu").manual_seed(7 + n + seed_offset)
        s1 = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        s2 = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        _RHT_SIGNS[key] = (s1, s2)
    return _RHT_SIGNS[key]


def get_rht_perm(n: int, device: torch.device, seed_offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (n, str(device), seed_offset)
    if key not in _RHT_PERMS:
        gen = torch.Generator(device="cpu").manual_seed(131 + n + seed_offset)
        perm = torch.randperm(n, generator=gen, dtype=torch.long)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(n, dtype=torch.long)
        _RHT_PERMS[key] = (perm.to(device), inv.to(device))
    return _RHT_PERMS[key]


@torch.no_grad()
def rht_fwd(w: torch.Tensor, b: int, seed_offset: int = 0) -> torch.Tensor:
    s1, s2 = get_rht_signs(b, w.device, seed_offset)
    y = w.reshape(-1, b)
    y = fwht_gpu(y * s1)
    y = fwht_gpu(y * s2)
    return y.reshape_as(w)


@torch.no_grad()
def rht_inv(y: torch.Tensor, b: int, seed_offset: int = 0) -> torch.Tensor:
    s1, s2 = get_rht_signs(b, y.device, seed_offset)
    w = y.reshape(-1, b)
    w = fwht_gpu(w) * s2
    w = fwht_gpu(w) * s1
    return w.reshape_as(y)


@torch.no_grad()
def rht2_fwd(w: torch.Tensor, b_n: int, b_k: int, seed_offset: int = 0) -> torch.Tensor:
    """Two-sided permuted RHT: H_N P_N W P_K H_K (exact orthogonal isometry)."""
    perm_n, _ = get_rht_perm(w.shape[0], w.device, seed_offset + 17)
    perm_k, _ = get_rht_perm(w.shape[1], w.device, seed_offset + 31)
    y = w.index_select(0, perm_n).index_select(1, perm_k)
    y = rht_fwd(y, b_k, seed_offset)
    y = rht_fwd(y.transpose(0, 1).contiguous(), b_n, seed_offset + 1).transpose(0, 1).contiguous()
    return y


@torch.no_grad()
def rht2_inv(y: torch.Tensor, b_n: int, b_k: int, seed_offset: int = 0) -> torch.Tensor:
    """Exact inverse of `rht2_fwd`: P_N^T H_N^T Y H_K^T P_K^T."""
    _, inv_n = get_rht_perm(y.shape[0], y.device, seed_offset + 17)
    _, inv_k = get_rht_perm(y.shape[1], y.device, seed_offset + 31)
    w = rht_inv(y.transpose(0, 1).contiguous(), b_n, seed_offset + 1).transpose(0, 1).contiguous()
    w = rht_inv(w, b_k, seed_offset)
    w = w.index_select(1, inv_k).index_select(0, inv_n)
    return w
