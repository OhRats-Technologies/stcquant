"""A packed matrix as a linear layer. The weights stay packed; kernels decode them while they multiply."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from water.codecs.emit import CODEC_SPECS
from water.codecs.rht import get_rht_perm, get_rht_signs, largest_pow2_divisor
from water.codecs.trellis2d.encode import RATE_SPECS, get_universal_codebooks
from water.codecs.trellis2d.kernels import (
    RATE_TAGS, STEP_TOKENS, Launch, Matrix, cuda_fns, project, prompt_scratch, run, step_scratch,
)
from water.codecs.trellis2d.ops import fused_rmsnorm_bf16, fused_sigmoid_mul_bf16, fused_silu_mul_bf16
from water.targets.cuda_load import get_synthesized_fn, quantize_codebook_i8

_ZERO, _ONE_SIDED = 0, 4  # the `mode` of a pack: a matrix of zeros, or a transform of the inputs only
_MAX_TRANSFORM = 8192  # FP32 values that fit the shared memory of one block


def _split_count(outputs: int, width: int, sm_count: int, accumulate: bool) -> int:
    """Into how many pieces of the input the product is split, so that its blocks fill the GPU."""
    row_blocks, tiles = (outputs + 127) // 128, width // 128
    wanted = int(round(sm_count * 3.415)) if tiles >= 128 else sm_count * 2
    need = max(-(-wanted // row_blocks), 2 if accumulate else 1)
    divisors = [d for d in range(1, tiles + 1) if tiles % d == 0]
    return next((d for d in divisors if d >= need), divisors[-1])


class Trellis2DLinear(nn.Module):
    """`y = W x + bias` in BF16 for a packed `W` of `N` outputs and `K` inputs.

    The pack stores `W` after a permutation and a Hadamard transform of its columns, so each product starts by
    transforming its input. The `forward_from_*` methods compute what comes before the product in that same kernel.
    """

    def __init__(self, packed: Dict[str, torch.Tensor], bias: Optional[torch.Tensor], dtype: torch.dtype, device: torch.device):
        super().__init__()
        self.dtype, self.dev = dtype, device
        self.mode = int(packed["mode"].item())
        self.N, self.K, self.seed_offset = (int(x) for x in packed["shape"].tolist())
        self.in_features, self.out_features = self.K, self.N
        self.rate = float(packed["rate"].item())
        self.b_k = largest_pow2_divisor(self.K)
        self.K_pad = ((self.K + 127) // 128) * 128
        self.register_buffer("bias", None if bias is None else bias.to(device=device, dtype=torch.bfloat16).contiguous(), persistent=False)
        if self.mode == _ZERO:
            return
        if self.mode != _ONE_SIDED:
            raise ValueError(f"This pack uses the two-sided transform (mode {self.mode}), which has no kernels. Pack the model again.")
        if self.b_k > _MAX_TRANSFORM:
            raise ValueError(f"No kernel transforms blocks of {self.b_k} inputs; the largest is {_MAX_TRANSFORM}.")
        self._load_weight(packed)
        self._load_transform(packed)
        self._bind_kernels()

    # -- loading --------------------------------------------------------------------------------
    def _buffer(self, name: str, value: Optional[torch.Tensor]) -> None:
        self.register_buffer(name, None if value is None else value.contiguous(), persistent=False)

    def _load_weight(self, packed: Dict[str, torch.Tensor]) -> None:
        self._buffer("W_packed", packed["W_packed"].to(self.dev))
        if self.rate in RATE_SPECS:
            codebook = get_universal_codebooks(self.dev)[self.rate].view(torch.uint32).squeeze(-1)
        else:
            codebook = torch.zeros(1, device=self.dev, dtype=torch.uint32)
        self._buffer("codebook", codebook)
        if "row_eff_scale" in packed:
            row_scale = packed["row_eff_scale"].to(self.dev, dtype=torch.float32)
        else:
            row_scale = 1.0 / packed["row_scale"].to(self.dev, dtype=torch.float32)
        self._buffer("row_scale", row_scale)

    def _load_transform(self, packed: Dict[str, torch.Tensor]) -> None:
        """The permutation, column scale and signs that the kernels apply to the input."""
        perm, _ = get_rht_perm(self.K, self.dev, self.seed_offset + 31)
        s1, s2 = get_rht_signs(self.b_k, self.dev, self.seed_offset)
        self._buffer("col_inv", 1.0 / packed["col_scale"].to(self.dev, dtype=torch.float32) if "col_scale" in packed else None)
        # Kernels whose transform runs in registers; they take the scale, the signs and the norm in one table each.
        self._in_registers = self.K == self.K_pad and self.b_k in (512, 1024, 2048, 4096)
        if self._in_registers:
            scale = s1.repeat(self.K // self.b_k)
            self._buffer("before", scale if self.col_inv is None else self.col_inv[perm] * scale)
            self._buffer("between", s2 * self.b_k ** -0.5)
            self._buffer("perm", perm.to(torch.int32))
            self._tables = [self.before, self.perm, self.between]
        else:
            self._buffer("s1", s1)
            self._buffer("s2", s2)
            self._buffer("perm", perm)
            self._tables = [self.col_inv, self.perm, self.s1, self.s2]

    def _bind_kernels(self) -> None:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
        fns, tiles = cuda_fns(), self.K_pad // 128
        if self.rate in RATE_TAGS:
            tag = RATE_TAGS[self.rate]
            rows = [fns[f"trellis2d_{tag}_bf16_{end}"] for end in ("n8", "n16", "n8_res", "n16_res")]
            self._decode_fp16, self._decode_i8 = fns[f"trellis2d_dequant_{tag}_fp16"], fns[f"trellis2d_dequant_{tag}_i8"]
        else:
            tag = CODEC_SPECS[self.rate].tag
            rows = [get_synthesized_fn(self.rate, f"water_dense_{tag}_bf16_{end}", device=self.dev) for end in ("n8", "n16", "n8_res", "n16_res")]
            self._decode_fp16, self._decode_i8 = get_synthesized_fn(self.rate, f"water_dequant_{tag}_fp16", device=self.dev), None
        self._decode_blocks = ((self.N + 31) // 32 * tiles + 3) // 4
        sm_count = int(torch.cuda.get_device_properties(self.dev).multi_processor_count)
        splits = _split_count(self.N, self.K_pad, sm_count, accumulate=self.bias is not None)
        if self.bias is not None and splits == 1:
            raise ValueError(f"No kernel adds a bias to a product with only {self.K} inputs.")
        self._matrix = Matrix(
            *(int(fn) for fn in (*rows, fns["row_scale_to_bf16"], fns["row_scale_add_bf16"])),
            self.W_packed.data_ptr(), self.codebook.data_ptr(), self.row_scale.data_ptr(),
            0 if self.bias is None else self.bias.data_ptr(),
            self.N, self.K_pad, (self.N + 127) // 128 * splits, splits,
        )
        # The kernels that read an int8 product take the outputs four at a time.
        self.int8_prompts = self._decode_i8 is not None and self.N % 8 == 0
        if self.int8_prompts:
            codebook, step = quantize_codebook_i8(self.codebook)
            self._buffer("codebook_i8", codebook)
            self._buffer("row_scale_i8", self.row_scale * step)

    def decodes_whole(self, rows: int) -> bool:
        """Whether a product with `rows` rows decodes the whole matrix once, not again for every `STEP_TOKENS` rows.

        Both read the packed weights each time they decode. The whole matrix is also written and read unpacked. The
        limit is the number of rows at which the two move the same bytes (`lean/Water/Codec/PromptSwitch.lean`). That
        is not a proof about time: no matrix measured on an L4 at 2 to 8 bits crossed below it
        (`benchmarks/results/batch_and_short_prompts_l4.json`).
        """
        if self.mode == _ZERO:
            return False
        packed, unpacked = self.rate / 8, 1 if self.int8_prompts else 2  # bytes per weight
        return rows * packed > STEP_TOKENS * (packed + 2 * unpacked)

    # -- the kernels that transform the input ----------------------------------------------------
    def _blocks(self, rows: int) -> tuple:
        """Blocks and threads of a register transform of `rows` inputs."""
        if self.b_k == 4096:
            return rows * (self.K // 4096), 256
        if self.b_k == 2048:
            return rows * (self.K // 2048), 128
        return (rows * (self.K // self.b_k) + 3) // 4, 128

    def _transform(self, x: torch.Tensor, out: torch.Tensor) -> Launch:
        rows, fns = x.shape[0], cuda_fns()
        if self._in_registers:
            return Launch(fns[f"rht_pre_fast_{self.b_k}"], *self._blocks(rows), [x, *self._tables, out, rows, self.K])
        threads = max(32, min(256, self.b_k // 2))
        args = [x, *self._tables, out, rows, self.K, self.K_pad, self.b_k]
        return Launch(fns["rht_pre_gemm_bf16"], rows * (self.K // self.b_k), threads, args, smem=self.b_k * 4)

    def _norm_transform(self, x: torch.Tensor, out: torch.Tensor, norm: Optional[torch.Tensor], eps: float, centered: bool) -> Optional[Launch]:
        if not self._in_registers or self.K > 8192 or self.b_k == 1024 or (self.b_k == 4096 and self.K != 4096):
            return None
        if self.b_k == 512 and self.K > 4096 or self.b_k == 2048 and self.K != 2048:
            name = "rmsnorm_rht_pre_fast_bf16"
        else:
            name = f"rmsnorm_rht_pre_fast_{self.b_k}"
        args = [x, norm, *self._tables, out, x.shape[0], self.K, self.b_k, float(eps), int(centered)]
        return Launch(cuda_fns()[name], x.shape[0], 128 if self.b_k == 2048 else 256, args)

    def _silu_mul_transform(self, gate_up: torch.Tensor, out: torch.Tensor) -> Optional[Launch]:
        if not self._in_registers or self.b_k not in (512, 2048):
            return None
        rows = gate_up.shape[0]
        return Launch(cuda_fns()[f"silu_mul_rht_fast_{self.b_k}"], *self._blocks(rows), [gate_up, *self._tables, out, rows, self.K])

    @property
    def takes_gated_heads(self) -> bool:
        """Whether a kernel gates 32 attention heads of 128 while it transforms them."""
        return self.mode != _ZERO and self._in_registers and self.K == self.b_k == 4096

    def _gated_heads_transform(self, attn: torch.Tensor, gate: torch.Tensor, stride: int, out: torch.Tensor) -> Optional[Launch]:
        if not self.takes_gated_heads or not attn.is_contiguous():
            return None
        rows = attn.shape[2]
        return Launch(cuda_fns()["sigmoid_mul_trans_rht_fast_4096"], rows, 256, [attn, gate, *self._tables, out, rows, stride])

    # -- products --------------------------------------------------------------------------------
    def _product(self, transform, rows: int, lead: Sequence[int], residual: Optional[torch.Tensor], silu_mul: bool = False) -> Optional[torch.Tensor]:
        """The product with the rows that `transform(out)` launches a kernel for; None if there is no such kernel."""
        prompt = self.decodes_whole(rows)
        if prompt:
            x, sums = prompt_scratch("x", self.dev, torch.float16, rows, self.K_pad), None
        else:
            x, sums = step_scratch(self.dev, rows * self.K_pad, rows * self.N * self._matrix.splits)
        launch = transform(x)
        if launch is None:
            return None
        if residual is not None:
            residual = residual.reshape(rows, -1).to(torch.bfloat16).contiguous()
        if prompt:
            run(launch, self.dev)
            y = (self._int8_product if self.int8_prompts else self._fp16_product)(x, residual, silu_mul)
        else:
            y = torch.empty((rows, self.N), device=self.dev, dtype=torch.bfloat16)
            project(launch, self._matrix, x, sums, None if silu_mul else residual, y)
            if silu_mul:
                y = fused_silu_mul_bf16(y)
                y = y if residual is None else y + residual
        return y.view(*lead, y.shape[-1]).to(self.dtype)

    def _int8_product(self, x: torch.Tensor, residual: Optional[torch.Tensor], silu_mul: bool) -> torch.Tensor:
        rows, fns, dev = x.shape[0], cuda_fns(), self.dev
        x8 = prompt_scratch("x_i8", dev, torch.int8, rows, self.K_pad)
        x_scale = prompt_scratch("x_scale", dev, torch.float32, rows)
        w8 = prompt_scratch("weight_i8", dev, torch.int8, self.N, self.K_pad)
        run(Launch(fns["fp16_to_i8_row_quant"], rows, 256, [x, x8, x_scale, rows, self.K_pad]), dev)
        run(Launch(self._decode_i8, self._decode_blocks, 128, [self.W_packed, self.codebook_i8, w8, self.N, self.K_pad]), dev)
        sums = torch._int_mm(x8, w8.t())
        if silu_mul and self.bias is None:
            y = torch.empty((rows, self.N // 2), device=dev, dtype=torch.bfloat16)
            args = [sums, x_scale, self.row_scale_i8, y, rows, self.N // 2]
            run(Launch(fns["i32_dequant_silu_mul_bf16"], (rows * self.N // 4 + 255) // 256, 256, args), dev)
            return y if residual is None else y + residual
        y = torch.empty((rows, self.N), device=dev, dtype=torch.bfloat16)
        args = [sums, x_scale, self.row_scale_i8, self.bias, None if silu_mul else residual, y, rows, self.N]
        run(Launch(fns["i32_dequant_to_bf16"], (rows * self.N // 4 + 255) // 256, 256, args), dev)
        if silu_mul:
            y = fused_silu_mul_bf16(y)
            y = y if residual is None else y + residual
        return y

    def _fp16_product(self, x: torch.Tensor, residual: Optional[torch.Tensor], silu_mul: bool) -> torch.Tensor:
        w = prompt_scratch("weight_fp16", self.dev, torch.float16, self.N, self.K_pad)
        args = [self.W_packed, self.codebook, self.row_scale, w, self.N, self.K_pad]
        run(Launch(self._decode_fp16, self._decode_blocks, 128, args), self.dev)
        y = x @ w.t()
        if self.bias is not None:
            y = y.to(torch.bfloat16) + self.bias
        y = fused_silu_mul_bf16(y) if silu_mul else y.to(torch.bfloat16)
        return y if residual is None else y + residual

    def _zeros(self, lead: Sequence[int], residual: Optional[torch.Tensor], silu_mul: bool = False) -> torch.Tensor:
        y = torch.zeros((*lead, self.N), device=self.dev, dtype=self.dtype)
        y = y if self.bias is None else y + self.bias
        y = fused_silu_mul_bf16(y) if silu_mul else y
        return y if residual is None else y + residual.reshape(y.shape).to(y.dtype)

    # -- the layer -------------------------------------------------------------------------------
    def forward(self, x: torch.Tensor, residual: Optional[torch.Tensor] = None, silu_mul: bool = False) -> torch.Tensor:
        """`W x + bias + residual`. With `silu_mul` the outputs are gates and values: `silu(first half) * second half`."""
        lead = x.shape[:-1]
        if self.mode == _ZERO:
            return self._zeros(lead, residual, silu_mul)
        x = x.reshape(-1, self.K).to(torch.bfloat16).contiguous()
        return self._product(lambda out: self._transform(x, out), x.shape[0], lead, residual, silu_mul)

    @torch.no_grad()
    def forward_from_rmsnorm(
        self, h: torch.Tensor, norm: Optional[torch.Tensor], eps: float = 1e-6, zero_centered: bool = False, silu_mul: bool = False,
    ) -> torch.Tensor:
        """`forward` of the RMS norm of `h` with weight `norm`, or `1 + norm` if it is zero-centered."""
        if self.mode != _ZERO:
            x, w = h.reshape(-1, self.K).to(torch.bfloat16).contiguous(), None if norm is None else norm.to(torch.bfloat16).contiguous()
            y = self._product(lambda out: self._norm_transform(x, out, w, eps, zero_centered), x.shape[0], h.shape[:-1], None, silu_mul)
            if y is not None:
                return y
        if zero_centered and norm is not None:
            norm = (1.0 + norm.float()).to(torch.bfloat16)
        return self.forward(fused_rmsnorm_bf16(h, norm, eps), silu_mul=silu_mul)

    @torch.no_grad()
    def forward_from_silu_mul(self, gate_up: torch.Tensor, residual: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`forward` of `silu(first half) * second half` of `gate_up`, which has `2 * K` columns."""
        if self.mode != _ZERO:
            gu = gate_up.reshape(-1, 2 * self.K).contiguous()
            y = self._product(lambda out: self._silu_mul_transform(gu, out), gu.shape[0], gate_up.shape[:-1], residual)
            if y is not None:
                return y
        return self.forward(fused_silu_mul_bf16(gate_up), residual=residual)

    @torch.no_grad()
    def forward_from_gated_heads(
        self, attn: torch.Tensor, gate: torch.Tensor, gate_stride: int, residual: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """`forward` of `sigmoid(gate) * attn` for `attn` `(1, heads, n, head_dim)` and rows of `gate` `gate_stride` apart."""
        rows = attn.shape[2]
        if self.mode != _ZERO:
            y = self._product(lambda out: self._gated_heads_transform(attn, gate, gate_stride, out), rows, (1, rows), residual)
            if y is not None:
                return y
        return self.forward(fused_sigmoid_mul_bf16(attn.transpose(1, 2).reshape(1, rows, self.K), gate), residual=residual)

    # -- siblings --------------------------------------------------------------------------------
    @classmethod
    def can_fuse_vertical(cls, mods: Sequence[nn.Module]) -> bool:
        """Whether the matrices multiply the same transformed input and can be stacked into one."""
        if not mods or not all(isinstance(m, cls) and m.mode == _ONE_SIDED and m.N % 32 == 0 for m in mods):
            return False
        first = mods[0]
        for m in mods[1:]:
            if (m.K, m.rate, m.seed_offset, m.col_inv is None) != (first.K, first.rate, first.seed_offset, first.col_inv is None):
                return False
            if m.col_inv is not None and not torch.allclose(m.col_inv, first.col_inv, rtol=1e-4, atol=1e-6):
                return False
        return True

    @classmethod
    def fuse_vertical(cls, mods: List["Trellis2DLinear"]) -> "Trellis2DLinear":
        """One layer with the outputs of all `mods`, side by side."""
        if not cls.can_fuse_vertical(mods):
            raise ValueError("These matrices do not share an input transform.")
        first = mods[0]
        packed = {
            "mode": torch.tensor(_ONE_SIDED), "shape": torch.tensor([sum(m.N for m in mods), first.K, first.seed_offset]),
            "rate": torch.tensor(first.rate), "W_packed": torch.cat([m.W_packed for m in mods]),
            "row_eff_scale": torch.cat([m.row_scale for m in mods]),
        }
        if first.col_inv is not None:
            packed["col_scale"] = 1.0 / first.col_inv
        bias = None
        if any(m.bias is not None for m in mods):
            bias = torch.cat([torch.zeros(m.N, device=m.dev, dtype=torch.bfloat16) if m.bias is None else m.bias for m in mods])
        return cls(packed, bias=bias, dtype=first.dtype, device=first.dev)

