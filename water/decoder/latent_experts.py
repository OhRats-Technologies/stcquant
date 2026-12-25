"""Routed experts that work in a narrower space than the residual, chosen with a sigmoid."""
from __future__ import annotations

from typing import Any

import torch

from water.codecs.trellis2d.experts import ExpertMatrix
from water.decoder.layout import UnsupportedArchitecture
from water.decoder.parts import Projections, Span, apply_linear
from water.targets.cuda_load import file_kernels, group_by_expert, launch

CHOSEN, EXPERTS = 10, 512  # fixed in kernels/latent_experts.cu
_SUM_RATE = 1.5  # bits per weight for which a kernel sums the experts of a step while it decodes them
_STEP_BLOCKS_PER_UNIT = 6  # of that kernel, for each streaming multiprocessor


class LatentExperts:
    """`up(norm(sum over the chosen experts of weight * w2(relu(w1(down(x)))^2)))`."""

    def __init__(self, dec, module: Any) -> None:
        self.dec, self.connection, self.norm = dec, module.connection, module.norm
        self.w1, self.w2, self.up = module.w1, module.w2, module.up
        self.bias, self.latent_norm, self.scale = module.bias, module.latent_norm, float(module.scale)
        self.gate_down = Projections(module, ("gate", "down"))
        w1, w2 = self.w1, self.w2
        if (module.chosen, w1.experts) != (CHOSEN, EXPERTS):
            raise UnsupportedArchitecture(f"{module.chosen} of {w1.experts} experts; the kernels choose {CHOSEN} of {EXPERTS}")
        if w2.K != w2.b_k or w1.per_expert is None or w2.per_expert is None:
            raise UnsupportedArchitecture(f"experts of {w2.K} inputs at {w1.rate} and {w2.rate} bits have no kernel that groups them")
        self._fns = file_kernels("latent_experts", dec.device)
        self._sum_splits = self._splits(w2) if w2.rate == _SUM_RATE else 0
        self._sums = torch.zeros(w2.N, device=dec.device, dtype=torch.float32)  # the kernels of a step leave zeros behind
        self._token = torch.zeros(CHOSEN, device=dec.device, dtype=torch.int32)

    def _splits(self, w2: ExpertMatrix) -> int:
        """Parts of the inputs that separate blocks read, enough of them to fill the GPU."""
        blocks = CHOSEN * -(-w2.N // 128)
        units = torch.cuda.get_device_properties(self.dec.device).multi_processor_count
        wanted = max(blocks, _STEP_BLOCKS_PER_UNIT * units)
        return max(1, min(-(-wanted // blocks), w2.K // 512, 8))

    def _launch(self, name: str, blocks: int, args, smem: int = 0, threads: int = 256) -> None:
        launch(self._fns[name], blocks, threads, args, self.dec.device, smem=smem)

    def __call__(self, x: torch.Tensor, span: Span) -> torch.Tensor:
        n, dtype = span.n, self.dec.dtype
        logits, narrow = (t[0].contiguous() for t in self.gate_down.split(x, x, None, self.dec.layout.eps))
        chosen = span.ws("experts", n, CHOSEN, dtype=torch.int32)
        weights = span.ws("expert_weights", n, CHOSEN, dtype=torch.float32)
        self._launch("choose_experts", n, [logits, self.bias, chosen, weights, n, self.scale], threads=EXPERTS)
        total = span.ws("expert_sum", 1, n, self.w2.N, dtype=dtype)
        (self._step if n == 1 else self._prompt)(narrow, chosen, weights, total, span)
        return apply_linear(self.up, total, None)

    def _weighted_sum(self, products, weights, total, n: int) -> None:
        self._launch("weighted_sum_norm", n, [products, weights, self.latent_norm, total, n, CHOSEN, self.w2.N])

    def _step(self, x, chosen, weights, total, span: Span) -> None:
        """Every chosen expert decoded for itself."""
        ws, w1, w2, dtype = span.ws, self.w1, self.w2, self.dec.dtype
        hidden = ws("expert_hidden", CHOSEN, w1.N, dtype=dtype)
        w1.pairs(x, ws("expert_x1", 1, w1.K, dtype=torch.float16), chosen, self._token, hidden)
        x2 = ws("expert_x2", CHOSEN, w2.K, dtype=torch.float16)
        self._launch("expert_input", CHOSEN, [hidden, w2.s1, w2.s2, x2, CHOSEN, w2.K, w2.b_k], smem=4 * w2.b_k)
        if not self._sum_splits:
            products = ws("expert_out", CHOSEN, w2.N, dtype=dtype)
            w2.multiply_pairs(x2, chosen, None, products)
            self._weighted_sum(products, weights, total, 1)
            return
        blocks = CHOSEN * -(-w2.N // 128) * self._sum_splits
        args = [w2.weight, w2.codebook, w2.row_scale, x2, chosen, weights, self._sums, CHOSEN, w2.N, w2.K, self._sum_splits]
        self._launch("expert_sum_r15", blocks, args, threads=128)
        self._launch("summed_norm", 1, [self._sums, self.latent_norm, total, w2.N])

    def _prompt(self, x, chosen, weights, total, span: Span) -> None:
        """Every expert decoded once for all of its tokens."""
        ws, w1, w2, pairs = span.ws, self.w1, self.w2, chosen.numel()
        token_of, pair_of, starts = group_by_expert(chosen, EXPERTS)
        hidden = w1.grouped(x, span.n, starts, token_of, None)
        values, scales = ws("expert_x2_i8", pairs, w2.K, dtype=torch.int8), ws("expert_x2_scale", pairs, dtype=torch.float32)
        self._launch("expert_input_i8", pairs, [hidden, w2.s1, w2.s2, values, scales, pairs, w2.K, w2.b_k], smem=4 * w2.b_k)
        self._weighted_sum(w2.multiply_grouped(values, scales, starts, None, pair_of), weights, total, span.n)
