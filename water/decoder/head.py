"""An output matrix kept as int8, which halves what a step reads of it."""
from __future__ import annotations

import torch

from water.targets.cuda_load import file_kernels, launch

_COLUMNS = 512  # that share a scale, fixed in kernels/head.cu
_ROWS_AT_ONCE = 8192  # of the matrix, while it is converted


class Int8Head:
    """FP32 logits of BF16 hidden states."""

    def __init__(self, weight: torch.Tensor, device: torch.device) -> None:
        self.vocab, self.hidden = weight.shape
        if self.vocab % 32 or self.hidden % _COLUMNS or self.hidden > 8192:
            raise ValueError(f"the kernel takes no output matrix of {tuple(weight.shape)}")
        self.weight = torch.empty(weight.shape, device=device, dtype=torch.int8)
        self.scale = torch.empty((self.vocab, self.hidden // _COLUMNS), device=device, dtype=torch.float32)
        for a in range(0, self.vocab, _ROWS_AT_ONCE):
            rows = slice(a, a + _ROWS_AT_ONCE)
            w = weight[rows].to(device).float().view(-1, self.hidden // _COLUMNS, _COLUMNS)
            scale = w.abs().amax(-1).clamp_min_(1e-12) / 127.0
            self.weight[rows] = (w / scale[..., None]).round_().to(torch.int8).view(-1, self.hidden)
            self.scale[rows] = scale

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        rows = h.reshape(-1, self.hidden).contiguous()
        out = torch.empty((len(rows), self.vocab), device=h.device, dtype=torch.float32)
        fn = file_kernels("head", h.device)["lm_head_i8"]
        for x, logits in zip(rows, out):
            launch(fn, -(-self.vocab // 128), 256, [x, self.weight, self.scale, logits, self.vocab, self.hidden], h.device)
        return out.view(*h.shape[:-1], self.vocab)
