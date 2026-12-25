"""Sparse attention with an index over groups: each query reads the groups of tokens whose index keys fit it best.

The keys of a few consecutive tokens are averaged into one index key. A query scores the groups that are complete at
its position, reads the best of them up to a budget of tokens, and also the tokens after the last complete group. While
every group fits the budget this is full attention.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, List, Optional, Tuple, Type, Union

import torch
import torch.nn as nn

from water.decoder.caches import RowCache, Target
from water.decoder.layout import UnsupportedArchitecture, norm_weight
from water.decoder.parts import Span, apply_linear, width_of
from water.decoder.weighted_index import WeightedIndex
from water.kv.gather_attention import attend_chosen_rows, chosen_rows_lengths
from water.kv.select_topk import select_topk

if TYPE_CHECKING:
    from water.decoder.decoder import Decoder

_SCORE_BYTES = 256 * 2**20  # scores of one part of a prompt; more tokens are taken in several parts
_STEP_BLOCKS = 128  # blocks over the index keys when there are few queries


class GroupIndex:
    """The index of one attention layer."""

    HEADS, GROUP, SIZE = 4, 4, 128  # queries per token and tokens per key, fixed in kernels/decoder.cu; and their width

    def __init__(self, dec: "Decoder", module: nn.Module) -> None:
        eps = dec.layout.eps
        found = (module.index_n_heads, module.index_kv_heads, module.compress_ratio, module.index_head_dim)
        if found != (self.HEADS, 1, self.GROUP, self.SIZE):
            raise UnsupportedArchitecture(f"sparse attention with {found} query heads, key heads, tokens per group and head size")
        if width_of(module.index_qk_proj) != (self.HEADS + 1) * self.SIZE:
            raise UnsupportedArchitecture("the index projection does not hold four queries and a key")
        self.dec, self.project, self.eps = dec, module.index_qk_proj, eps
        self.q_norm, self.k_norm = (norm_weight(m, eps, "index norm")[0].to(dec.device) for m in (module.q_layernorm, module.k_layernorm))
        self.groups = int(module.token_budget) // self.GROUP
        self.width = -(-(self.groups * self.GROUP + self.GROUP) // 64) * 64  # rows a query reads, in whole tiles of 64

    def state_shape(self, positions: int) -> Tuple[Tuple[int, ...], torch.dtype]:
        return (1, positions, self.SIZE), self.dec.dtype

    def bind(self, keys: torch.Tensor, rope) -> None:
        self.keys, self.rope = keys, rope

    def read(self, x: torch.Tensor, span: Span) -> None:
        """Store the index keys of the span, whose normalized input is `x`, and hold its queries `(n, HEADS, SIZE)`."""
        dec, n = self.dec, span.n
        qk = apply_linear(self.project, x, None)
        queries = span.ws("index_q", n, self.HEADS, self.SIZE, dtype=dec.dtype)
        dec.kernels.index_tokens(qk, self.q_norm, self.k_norm, self.rope.cos, self.rope.sin, span.rows[:1], queries, self.keys, self.eps, self.HEADS, n)
        self.queries = queries

    def fits(self, end: Optional[int]) -> bool:
        """Whether every group before row `end` is within the budget, so that full attention gives the same."""
        return end is not None and end // self.GROUP <= self.groups

    def choose(self, queries: torch.Tensor, first: torch.Tensor, end: int) -> torch.Tensor:
        """Rows `(n, width)`, int32, that the queries of the tokens from `first` on read; -1 for none. No token stands past `end`."""
        n, dev, kernels = len(queries), queries.device, self.dec.kernels
        scores = torch.empty((n, -(-(end // self.GROUP) // 4) * 4 or 4), device=dev, dtype=torch.float32)
        chosen = torch.empty((n, self.groups), device=dev, dtype=torch.int32)
        rows = torch.empty((n, self.width), device=dev, dtype=torch.int32)
        kernels.index_scores(queries, self.keys, first, scores, n, 1 / math.sqrt(self.SIZE), _STEP_BLOCKS if n <= 16 else 1)
        select_topk(scores, first, chosen, self.GROUP)
        kernels.index_rows(chosen, first, rows)
        return rows


    def warm_up_lengths(self, largest: int) -> List[int]:
        """Lengths of prompts far from the start that together use every kernel."""
        return chosen_rows_lengths(largest)

    def attend(self, q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, span: Span, scale: float, out: torch.Tensor) -> None:
        """Attention of `q` `(1, heads, n, D)` over the chosen rows, into `out`."""
        # A captured graph does not know its position, so it sizes the scores for all of them.
        end = keys.shape[2] if span.end is None else span.end
        part = max(16, _SCORE_BYTES // (4 * max(1, end // self.GROUP)) // 16 * 16)
        for a in range(0, span.n, part):
            tokens = slice(a, a + part)
            rows = self.choose(self.queries[tokens], span.rows[tokens][:1], end)
            attend_chosen_rows(q[:, :, tokens], keys, values, rows, scale, out[:, :, tokens])


def index_type(module: Any) -> Type[Union[GroupIndex, WeightedIndex]]:
    """The kind of index that an attention layer's `indexer` describes."""
    return WeightedIndex if hasattr(module, "head_weights") else GroupIndex


class IndexedRows(RowCache):
    """Rows of full attention, of which a query reads those that the index chose."""

    def __init__(self, keys: torch.Tensor, values: torch.Tensor, index: Union[GroupIndex, WeightedIndex]) -> None:
        super().__init__(keys, values)
        self.index = index

    def attend(self, q: torch.Tensor, new: Target, span: Span, scale: float, out: torch.Tensor) -> None:
        if self.index.fits(span.end):
            super().attend(q, new, span, scale, out)
        else:
            self.index.attend(q, self.keys, self.values, span, scale, out)


__all__ = ["GroupIndex", "IndexedRows", "index_type"]
