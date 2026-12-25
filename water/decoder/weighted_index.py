"""Sparse attention that scores every earlier key: four query heads per token, whose scores are added with learned weights."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
import torch.nn.functional as F

from water.decoder.layout import UnsupportedArchitecture
from water.decoder.parts import Span, apply_linear, width_of
from water.kv.flash_decode import causal_attention
from water.kv.select_topk import select_topk
from water.targets.cuda_load import file_kernels, launch

if TYPE_CHECKING:
    from water.decoder.decoder import Decoder

_SCORE_BYTES = 128 * 2**20  # scores of one part of a prompt; more tokens are taken in several parts
_STEP_BLOCKS_PER_UNIT = 2  # that score the keys of one query, for each streaming multiprocessor
_STEP_PARTS = 4  # blocks per head that attend for one query, and what each leaves for the merge:
_PART_FLOATS = 258


class WeightedIndex:
    """The index of one attention layer. While every key fits its budget this is full attention."""

    HEADS, SIZE = 4, 128  # of the index, and of the attention, both fixed in kernels/weighted_index.cu:
    ATTENTION = (16, 1, 256)

    def __init__(self, dec: "Decoder", module) -> None:
        lay = dec.layout
        found = (width_of(module.wq), width_of(module.wk), module.head_weights.shape[0], (lay.heads, lay.kv_heads, lay.head_dim))
        if found != (self.HEADS * self.SIZE, self.SIZE, self.HEADS, self.ATTENTION) or module.top_k % 128:
            raise UnsupportedArchitecture(f"sparse attention with sizes {found} that reads {module.top_k} keys")
        self.dec, self.module, self.top_k = dec, module, int(module.top_k)
        self.scale = (self.HEADS * self.SIZE) ** -0.5
        self._fns = file_kernels("weighted_index", dec.device)
        self._step_blocks = _STEP_BLOCKS_PER_UNIT * torch.cuda.get_device_properties(dec.device).multi_processor_count

    def state_shape(self, positions: int) -> Tuple[Tuple[int, ...], torch.dtype]:
        return (1, positions, self.SIZE), self.dec.dtype

    def bind(self, keys: torch.Tensor, rope) -> None:
        self.keys = keys

    def _normed(self, x: torch.Tensor, norm: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return F.layer_norm(x.float(), (x.shape[-1],), *norm, self.module.eps).to(self.dec.dtype)

    def read(self, x: torch.Tensor, span: Span) -> None:
        """Store the index keys of the span, whose normalized input is `x`, and hold its queries and head weights."""
        m, n = self.module, span.n
        with self.dec.side.fork(span):
            keys = self._normed(apply_linear(m.wk, x, None), m.k_norm)
            launch(self._fns["index_store"], n, self.SIZE, [keys.contiguous(), span.rows, self.keys], x.device)
            self.queries = apply_linear(m.wq, self._normed(x, m.q_norm), None)[0]
            self.weights = F.linear(x[0], m.head_weights)

    def fits(self, end: Optional[int]) -> bool:
        return end is not None and end <= self.top_k

    def warm_up_lengths(self, largest: int) -> List[int]:
        """Its kernels are compiled with the model."""
        return []

    def attend(self, q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, span: Span, scale: float, out: torch.Tensor) -> None:
        """Attention of `q` `(1, heads, n, D)` over the chosen rows, into `out`."""
        if scale != self.ATTENTION[2] ** -0.5:
            raise UnsupportedArchitecture(f"sparse attention scaled by {scale}")
        self.dec.side.join(span)
        if span.end is None:
            self._step(q, keys, values, span, out)
            return
        first = span.end - span.n
        whole = min(span.n, max(0, self.top_k - first))  # tokens that still read every key
        if whole:
            causal_attention(q[:, :, :whole], keys, values, span.rows[:whole], scale, out=out[:, :, :whole])
        self._prompt(q[0].transpose(0, 1), keys, values, first, whole, out[0].transpose(0, 1))

    def _step(self, q, keys, values, span: Span, out) -> None:
        if span.n != 1:
            raise UnsupportedArchitecture("a captured block of several tokens over a weighted index")
        fns, dev, ws, heads = self._fns, q.device, span.ws, self.ATTENTION[0]
        scores = ws("index_scores", 1, -(-keys.shape[2] // 4) * 4, dtype=torch.float32)
        chosen = ws("index_chosen", 1, self.top_k, dtype=torch.int32)
        parts = ws("index_parts", heads * _STEP_PARTS * _PART_FLOATS, dtype=torch.float32)
        launch(fns["index_score"], self._step_blocks, 256, [self.queries, self.weights, self.keys, span.rows, scores, self.top_k, self.scale], dev)
        select_topk(scores, span.rows, chosen)
        launch(fns["attend_step"], _STEP_PARTS, 1024, [q, keys, values, chosen, span.rows, parts, self.top_k], dev, rows=heads)
        launch(fns["attend_merge"], heads, self.ATTENTION[2], [parts, out, _STEP_PARTS], dev)

    def _prompt(self, q, keys, values, first: int, start: int, out) -> None:
        """The tokens from `start` on, which stand past the budget. `q` and `out` are `(n, heads, D)`, without gaps."""
        n, dev = len(q), q.device
        if start == n:
            return
        if not (q.is_contiguous() and out.is_contiguous()):
            raise ValueError("sparse attention needs queries and outputs without gaps")
        end = first + n
        width = -(-end // 4) * 4
        index = torch.zeros((self.SIZE, width), device=dev, dtype=torch.float32)
        index[:, :end] = self.keys[0, :end].T
        part = max(1, _SCORE_BYTES // (4 * (width * (self.HEADS + 1) + self.top_k)))
        for a in range(start, n, part):
            tokens = slice(a, min(n, a + part))
            queries, weights = self.queries[tokens].float(), self.weights[tokens].float() * self.scale
            t = len(queries)
            by_head = torch.matmul(queries.reshape(t * self.HEADS, self.SIZE), index).relu_().view(t, self.HEADS, width)
            scores = torch.bmm(weights.view(t, 1, self.HEADS), by_head).view(t, width)
            del by_head
            position = torch.tensor([first + a], device=dev, dtype=torch.int32)
            chosen = select_topk(scores, position, torch.empty((t, self.top_k), device=dev, dtype=torch.int32))
            launch(self._fns["attend_prompt"], t, 256, [q[tokens], keys, values, chosen, out[tokens], self.top_k], dev)
