"""Operations between two projections that one kernel computes in one pass. Everything is BF16 on the GPU."""
from __future__ import annotations

from typing import Optional

import torch

from water.codecs.trellis2d.kernels import Launch, cuda_fns, run


def fused_rmsnorm_bf16(
    x: torch.Tensor, weight: Optional[torch.Tensor], eps: float = 1e-6, residual: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """`residual + norm(x)` with the RMS norm of the last dimension."""
    x, width = x.contiguous(), x.shape[-1]
    out, rows = torch.empty_like(x), x.numel() // width
    weight, residual = (None if t is None else t.contiguous() for t in (weight, residual))
    run(Launch(cuda_fns()["rmsnorm_bf16"], rows, 256, [x, weight, residual, out, rows, width, float(eps)]), x.device)
    return out


def fused_silu_mul_bf16(gate_up: torch.Tensor) -> torch.Tensor:
    """`silu(first half) * second half` of the last dimension, from BF16 or FP16."""
    gate_up, width = gate_up.contiguous(), gate_up.shape[-1] // 2
    out = torch.empty((*gate_up.shape[:-1], width), device=gate_up.device, dtype=torch.bfloat16)
    name = "silu_mul_fp16_to_bf16" if gate_up.dtype == torch.float16 else "silu_mul_bf16"
    args = [gate_up, out, gate_up.numel() // (2 * width), width]
    run(Launch(cuda_fns()[name], (out.numel() // 2 + 255) // 256, 256, args), out.device)
    return out


def fused_sigmoid_mul_bf16(a: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """`a * sigmoid(gate)`."""
    a, gate, width = a.contiguous(), gate.contiguous(), a.shape[-1]
    out = torch.empty_like(a)
    args = [a, gate, out, a.numel() // width, width]
    run(Launch(cuda_fns()["sigmoid_mul_bf16"], (a.numel() // 2 + 255) // 256, 256, args), a.device)
    return out


def fused_top3_bf16(logits: torch.Tensor) -> torch.Tensor:
    """The three largest indices of each row, int64."""
    logits = logits.contiguous()
    rows, width = logits.shape
    out = torch.empty((rows, 3), device=logits.device, dtype=torch.long)
    run(Launch(cuda_fns()["top3_bf16"], rows, 256, [logits, out, rows, width]), logits.device)
    return out


def fused_qkv_norm2_rope_kv_bf16(
    qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor, heads: int, kv_heads: int, pos0: int, eps: float = 1e-6,
) -> torch.Tensor:
    """Normalized and rotated queries `(1, heads, n, 128)` of `qkv` `(1, n, C)`; keys and values go to rows `pos0` on of the caches."""
    qkv = qkv.contiguous()
    n, stride = qkv.shape[1:]
    q = torch.empty((1, heads, n, 128), device=qkv.device, dtype=torch.bfloat16)
    cos, sin = (t.reshape(n, 128).contiguous() for t in (cos, sin))
    args = [qkv, q_weight, k_weight, cos, sin, q, k_cache, v_cache, n, heads, kv_heads, stride, k_cache.shape[2], pos0, float(eps)]
    run(Launch(cuda_fns()["qkv_norm2_rope_kv_bf16"], n * (heads + kv_heads), 128, args), qkv.device)
    return q


def fused_grouped_dynamic_conv_bf16(x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, group_size: int) -> torch.Tensor:
    """Causal convolution of `x` `(1, n, D)` whose kernel is `base` `(taps, groups, group_size)` plus `delta` `(1, n, taps, groups)`."""
    x, base = x.contiguous(), base.contiguous()
    n, width = x.shape[1:]
    taps, groups = base.shape[0], width // group_size
    if delta.stride(-1) != 1 or delta.stride(-2) != groups:  # rows may lie apart, in a slice of a wider projection
        delta = delta.contiguous()
    out = torch.empty_like(x)
    args = [x, delta, base, out, n, width, taps, groups, group_size, delta.stride(1)]
    run(Launch(cuda_fns()["grouped_dynamic_conv_bf16"], (n * width + 255) // 256, 256, args), x.device)
    return out
