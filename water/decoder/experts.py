"""Routed experts beside a shared one."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from water.decoder.layout import UnsupportedArchitecture
from water.decoder.parts import GatedMLP
from water.decoder.stream_kernels import EXPERTS, ROUTED, WIDTH, run_stream_kernel


class ExpertMLP:
    """`sum of the routed experts + sigmoid(gate(x)) * shared(x)`."""

    def __init__(self, module: nn.Module, shared: GatedMLP) -> None:
        router = module.gate
        if (router.top_k, *router.weight.shape) != (ROUTED, EXPERTS, WIDTH):
            raise UnsupportedArchitecture(
                f"{router.top_k} experts of {tuple(router.weight.shape)}; the kernels choose {ROUTED} of {EXPERTS} for width {WIDTH}"
            )
        if not hasattr(module.experts, "forward_raw"):
            raise UnsupportedArchitecture(f"the kernels read packed experts, not {type(module.experts).__name__}")
        self.experts, self.shared, self.gate_up = module.experts, shared, shared.gate_up
        self.router, self.normalize = router.weight, bool(router.norm_topk_prob)
        self.shared_gate = module.shared_expert_gate.weight

    def __call__(self, h, normed, norm, eps: float, residual) -> torch.Tensor:
        if normed is None or residual is not None:
            raise UnsupportedArchitecture("routed experts take a normalized input and leave the sum to the residual streams")
        x, n = normed[0], normed.shape[1]
        chosen = torch.empty((n, ROUTED), device=x.device, dtype=torch.int32)
        weights = torch.empty((n, ROUTED), device=x.device, dtype=x.dtype)
        run_stream_kernel("router_top8", n, F.linear(x, self.router), chosen, weights, int(self.normalize), n)
        shared = self.shared(normed, normed, None, eps, None)
        out = torch.empty_like(normed)
        run_stream_kernel("moe_accum_shared", n, self.experts.forward_raw(x, chosen), weights, F.linear(x, self.shared_gate), shared.contiguous(), out, n)
        return out
