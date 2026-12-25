"""Memory of n-grams: a table row for the last tokens at each position, gated into every residual stream."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from water.decoder.layout import UnsupportedArchitecture
from water.decoder.parts import Span
from water.decoder.stream_kernels import STREAMS, WIDTH, run_stream_kernel

if TYPE_CHECKING:
    from water.decoder.decoder import Decoder


class NgramMemory:
    """The table stays outside the GPU: `recall` finds the rows of new tokens, and the layer reads them from the span."""

    TAPS, DILATION = 4, 3  # of the convolution, fixed in kernels/streams.cu

    def __init__(self, dec: "Decoder", index: int, module: nn.Module) -> None:
        self.dec, self.index = dec, index
        table, conv = module.ple_embedding, module.conv1d
        channels = STREAMS * WIDTH
        if conv.weight.shape != (channels, 1, self.TAPS) or conv.dilation != (self.DILATION,):
            raise UnsupportedArchitecture(f"n-gram memory with a convolution of {tuple(conv.weight.shape)} and dilation {conv.dilation}")
        self.table, self.width = table.ngram_embedding, module.key_proj.in_features
        self.end = int(table.eos_token_id)
        self.context = torch.full((int(table.context_len),), self.end, dtype=torch.long)  # the tokens before the next one
        self.per_length = int(table.heads_per_ngram)
        self.factors, self.sizes, self.offsets = (
            t.cpu().numpy() for t in (table.layer_multipliers, table.ngram_heads_vocab_sizes, table.ngram_heads_offsets)
        )
        self.key, self.value = module.key_proj, module.value_proj
        self.norm_key, self.norm_query, self.norm_conv = (
            (1.0 + m.weight.data.float()).to(dec.device).contiguous() for m in (module.norm_key, module.norm_query, module.norm_conv)
        )
        self.conv = conv.weight.data.squeeze(1).to(dec.device, dtype=dec.dtype).contiguous()

    # -- the table ------------------------------------------------------------------------------
    def recall(self, tokens: Sequence[int]) -> torch.Tensor:
        """Table rows `(n, width)` of `tokens`, which follow `context`. An end token starts a new text."""
        text = np.concatenate([self.context.numpy(), np.asarray(tokens, dtype=np.int64)])
        at = np.arange(len(text))
        ends = np.maximum.accumulate(np.where(text == self.end, at, -1))
        start = np.concatenate([[0], ends[:-1] + 1])
        mixed, rows = text * self.factors[0], []
        for back in range(1, len(self.factors)):
            earlier = np.where(at - start >= back, text[np.maximum(at - back, 0)], self.end)
            mixed = mixed ^ (earlier * self.factors[back])
            heads = slice((back - 1) * self.per_length, back * self.per_length)
            rows.append(mixed[:, None] % self.sizes[heads] + self.offsets[heads])
        ids = np.concatenate(rows, axis=1)[-len(tokens) :]
        if hasattr(self.table, "lookup_ids_cpu"):
            found = self.table.lookup_ids_cpu(ids.reshape(-1))
        else:
            found = self.table(torch.from_numpy(ids).to(self.table.weight.device))
        return found.reshape(len(tokens), -1).to(self.dec.device, self.dec.dtype)

    def forget(self) -> None:
        self.context.fill_(self.end)

    def advance(self, tokens: Sequence[int]) -> None:
        if len(tokens):
            self.context.copy_(torch.cat([self.context, torch.tensor(tokens, dtype=torch.long)])[-len(self.context) :])

    # -- the layer ------------------------------------------------------------------------------
    def state_shapes(self) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        return {"memory_conv": ((STREAMS * WIDTH, (self.TAPS - 1) * self.DILATION), self.dec.dtype)}

    def bind(self, state: Dict[str, torch.Tensor]) -> None:
        self.state = state["memory_conv"]

    def allow_drafts(self, tokens: int) -> None:
        self._drafted = torch.zeros((tokens, STREAMS * WIDTH), device=self.dec.device, dtype=self.dec.dtype)

    def _norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x, out = x.contiguous(), torch.empty_like(x)
        run_stream_kernel("hc_norm", len(x), x, weight, out, self.dec.layout.eps, len(x))
        return out

    def __call__(self, streams: torch.Tensor, span: Span) -> None:
        """Adds to `streams` `(n, STREAMS * WIDTH)` in place."""
        n, found = span.n, span.memory[self.index]
        key, query = self._norm(self.key(found), self.norm_key), self._norm(streams, self.norm_query)
        gate = (key.view(n, STREAMS, WIDTH) * query.view(n, STREAMS, WIDTH)).sum(dim=-1, keepdim=True) / math.sqrt(WIDTH)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        value = (torch.sigmoid(gate) * self.value(found).unsqueeze(1)).reshape(n, STREAMS * WIDTH)
        draft = span.draft
        run_stream_kernel(
            "ple_conv_deferred", n, self._norm(value, self.norm_conv), value, streams, self.state,
            None if draft is None else self._drafted, None if draft is None else draft.accepted, self.conv, n, int(draft is None),
        )


__all__ = ["NgramMemory"]
