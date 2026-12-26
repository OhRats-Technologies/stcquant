"""Packed experts: one decode per pair of token and expert, or one per expert for all of its tokens."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from water.codecs.emit import CODEC_SPECS
from water.codecs.trellis2d.encode import RATE_SPECS, get_universal_codebooks
from water.codecs.trellis2d.kernels import STEP_TOKENS, Launch, cuda_fns, run
from water.targets.cuda_load import get_moe_grouped_prefill_i8_fn, get_synthesized_fn, group_by_expert, launch, quantize_codebook_i8

_WHOLE_INPUT = 2048  # inputs that `trellis2d_moe_r3_bf16` has shared memory for


class ExpertMatrix(nn.Module):
    """One packed matrix per expert, all of one shape: `N` outputs and `K` inputs."""

    def __init__(self, packed: Dict[str, torch.Tensor], device: torch.device) -> None:
        super().__init__()
        meta = packed["meta"].tolist()
        self.experts, self.N, self.K, self.b_k = (int(x) for x in meta[:4])
        self.rate = round(float(meta[4]) / 10.0, 1) if len(meta) > 4 else 3.0
        self.register_buffer("weight", packed["W_packed"].to(device).contiguous())
        for name, key in (("row_scale", "row_inv"), ("s1", "s1_k"), ("s2", "s2_k")):
            self.register_buffer(name, packed[key].to(device, dtype=torch.float32).contiguous())
        table = self.rate in RATE_SPECS
        codebook = get_universal_codebooks(device)[self.rate].to(torch.float16).contiguous().view(torch.uint32).reshape(-1) if table else None
        self.register_buffer("codebook", codebook if table else torch.zeros(1, device=device, dtype=torch.uint32), persistent=False)
        # At 3 bits a kernel that holds the whole input in shared memory is faster, and gives the same bits.
        whole_input = self.rate == 3.0 and self.K <= _WHOLE_INPUT
        self.per_pair = (
            cuda_fns()["trellis2d_moe_r3_bf16"] if whole_input
            else get_synthesized_fn(self.rate, f"water_moe_{CODEC_SPECS[self.rate].tag}_bf16", device=device)
        )
        self.per_expert = get_moe_grouped_prefill_i8_fn(self.rate, device=device) if table else None
        if table:
            self.codebook_i8, self.codebook_step = quantize_codebook_i8(self.codebook)

    def _transform(self, x: torch.Tensor, out: torch.Tensor, silu_mul: bool) -> Launch:
        """The input transform; with `silu_mul`, of `silu(first half) * second half` of `x`."""
        rows = out.shape[0]
        if silu_mul:
            fn, args = cuda_fns()["silu_mul_rht_bf16"], [x, self.s1, self.s2, out, rows, self.K, self.b_k]
        else:
            fn, args = cuda_fns()["rht_pre_gemm_bf16"], [x, None, None, self.s1, self.s2, out, rows, self.K, self.K, self.b_k]
        return Launch(fn, rows * (self.K // self.b_k), max(32, min(256, self.b_k // 2)), args, smem=self.b_k * 4)

    def pairs(self, x, x_fp16, experts, tokens: Optional[torch.Tensor], out, silu_mul: bool = False) -> None:
        """`out[i]` = matrix `experts[i]` times row `tokens[i]` (or `i`) of `x`. `x_fp16` receives the transformed input."""
        run(self._transform(x, x_fp16, silu_mul), out.device)
        self.multiply_pairs(x_fp16, experts, tokens, out)

    def multiply_pairs(self, x_fp16, experts, tokens: Optional[torch.Tensor], out) -> None:
        """`pairs` for an input that is already transformed."""
        dev, blocks = out.device, (self.N + 127) // 128
        args = [self.weight, self.codebook, self.row_scale, x_fp16, experts, tokens, out, out.shape[0], self.N, self.K]
        run(Launch(self.per_pair, out.shape[0] * blocks, 128, args), dev)

    def grouped(self, x, rows: int, starts, read: Optional[torch.Tensor], write: Optional[torch.Tensor], silu_mul: bool = False) -> torch.Tensor:
        """The product of every pair, int8, with each matrix decoded once. Pair `i` reads row `read[i]` and is written to `write[i]`."""
        dev = x.device
        half = torch.empty((rows, self.K), device=dev, dtype=torch.float16)
        run(self._transform(x, half, silu_mul), dev)
        values, scales = torch.empty_like(half, dtype=torch.int8), torch.empty((rows,), device=dev, dtype=torch.float32)
        run(Launch(cuda_fns()["fp16_to_i8_row_quant"], rows, 256, [half, values, scales, rows, self.K]), dev)
        return self.multiply_grouped(values, scales, starts, read, write)

    def multiply_grouped(self, values, scales, starts, read: Optional[torch.Tensor], write: Optional[torch.Tensor]) -> torch.Tensor:
        """`grouped` for an input that is already transformed and rounded to int8 `values` with one scale per row."""
        dev, pairs = values.device, (write if read is None else read).shape[0]
        out = torch.empty((pairs, self.N), device=dev, dtype=torch.bfloat16)
        args = [
            self.weight, self.codebook_i8, self.row_scale, values, scales, self.codebook_step, read, write, starts, out,
            self.N, self.K, self.experts,
        ]
        launch(self.per_expert, (self.N + 127) // 128, 128, args, dev, rows=self.experts)
        return out


class Trellis2DMoEExperts(nn.Module):
    """Experts `down(silu(gate(x)) * up(x))`, with gate and up stored as one matrix."""

    _scratch: Dict[tuple, Tuple[torch.Tensor, ...]] = {}

    def __init__(self, gate_up: Dict[str, torch.Tensor], down: Dict[str, torch.Tensor], device: torch.device) -> None:
        super().__init__()
        self.gate_up, self.down = ExpertMatrix(gate_up, device), ExpertMatrix(down, device)
        self.num_experts = self.gate_up.experts
        self.can_group = self.gate_up.per_expert is not None and self.down.per_expert is not None

    def _step_buffers(self, tokens: int, top_k: int, dev: torch.device) -> Tuple[torch.Tensor, ...]:
        """Buffers that all layers share. Those of up to `STEP_TOKENS` tokens are never replaced: CUDA graphs keep their addresses."""
        gu, dn = self.gate_up, self.down

        def buffers(n: int) -> Tuple[torch.Tensor, ...]:
            shapes = (((n, gu.K), torch.float16), ((n * top_k, gu.N), torch.bfloat16), ((n * top_k, dn.K), torch.float16), ((n * top_k, dn.N), torch.bfloat16))
            token_of = torch.arange(n, device=dev, dtype=torch.int32).repeat_interleave(top_k)
            return (*(torch.empty(shape, device=dev, dtype=dtype) for shape, dtype in shapes), token_of)

        if tokens > STEP_TOKENS:
            return buffers(tokens)
        key = (str(dev), gu.K, gu.N, dn.K, dn.N, top_k)
        if key not in self._scratch:
            self._scratch[key] = buffers(STEP_TOKENS)
        return self._scratch[key]

    def forward_raw(self, x: torch.Tensor, experts: torch.Tensor, grouped: Optional[bool] = None) -> torch.Tensor:
        """`(tokens * k, N)` BF16, one row per token of `x` and expert of `experts` `(tokens, k)`.

        Few tokens use fixed buffers, which a CUDA graph can capture. With more pairs than experts some pairs
        share an expert, and `grouped` defaults to decoding it once for all of them.
        """
        x, experts = x.contiguous(), experts.to(torch.int32).contiguous()
        (tokens, top_k), pairs = experts.shape, experts.numel()
        if self.can_group and pairs > self.num_experts if grouped is None else grouped:
            token_of, pair_of, starts = group_by_expert(experts, self.num_experts)
            hidden = self.gate_up.grouped(x, tokens, starts, token_of, None)
            return self.down.grouped(hidden, pairs, starts, None, pair_of, silu_mul=True)
        x_gu, hidden, x_dn, out, token_of = self._step_buffers(tokens, top_k, x.device)
        self.gate_up.pairs(x, x_gu[:tokens], experts, token_of, hidden[:pairs])
        self.down.pairs(hidden, x_dn[:pairs], experts, None, out[:pairs], silu_mul=True)
        return out[:pairs]
