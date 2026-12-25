"""Drafted tokens: what a drafter proposes and which of it the target accepts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from water.runtime.dflash2 import TREE16_DEPTHS, TREE16_PARENTS, DFlash2DraftModel, build_tree_ancestor_mask
from water.runtime.sampling import SamplingParams, verify_tree_sampled


@dataclass
class Draft:
    """Guesses as a tree whose root, node 0, is the last token of the text."""

    tokens: List[int]
    children: Dict[int, List[int]]
    depths: Optional[torch.Tensor] = None  # int32 on the GPU; None for a chain
    mask: Optional[torch.Tensor] = None

    def accepted(
        self, best: torch.Tensor, logits: torch.Tensor, sampling: SamplingParams, counts: Optional[Dict[int, int]],
        generator: Optional[torch.Generator],
    ) -> Tuple[List[int], int]:
        """The nodes on the accepted path, from the root on, and the token that follows them."""
        if not sampling.is_greedy:
            nodes, _, follows = verify_tree_sampled(logits, self.tokens, self.children, sampling, token_counts=counts, generator=generator)
            return nodes, follows
        chosen, nodes = best.tolist(), [0]
        while True:
            follows = chosen[nodes[-1]]
            match = next((c for c in self.children.get(nodes[-1], ()) if self.tokens[c] == follows), None)
            if match is None:
                return nodes, follows
            nodes.append(match)


class Drafter:
    """A DFlash-2 model beside the runner whose features it reads."""

    def __init__(self, model: DFlash2DraftModel, runner, use_tree: bool, use_selector: bool) -> None:
        self.model, self.device = model, runner.device
        self.layers, self.width = list(model.target_layer_ids), model.block_size
        self._embed, self._head = runner.raw_embeddings, runner.lm_head
        self._selector = use_selector and model.candidate_selector is not None
        self._tree = use_tree and not self._selector and model.block_size == len(TREE16_PARENTS)
        if self._tree:
            self._children: Dict[int, List[int]] = {}
            for node, parent in enumerate(TREE16_PARENTS[1:], 1):
                self._children.setdefault(parent, []).append(node)
            self._depths = torch.tensor(TREE16_DEPTHS, device=self.device, dtype=torch.int32)
            self._mask = build_tree_ancestor_mask(TREE16_PARENTS, device=self.device).to(torch.uint8)
        else:
            self._children = {i: [i + 1] for i in range(self.width - 1)}
        model.capture_draft_graph(self._embed, self._head, device=self.device, dtype=runner.dtype, use_selector=self._selector)

    @property
    def window(self) -> int:
        """How many of the latest tokens the drafter reads."""
        return self.model._buf_cap

    def propose(self, token: int) -> Draft:
        if self._tree:
            tokens = self.model.draft_tree(token, embed_fn=self._embed, lm_head_fn=self._head)
            return Draft(tokens, self._children, self._depths, self._mask)
        tokens = self.model.draft_block(token, embed_fn=self._embed, lm_head_fn=self._head, use_selector=self._selector)
        return Draft([token, *tokens], self._children)

    # -- the features of the text so far ---------------------------------------------------------
    def ingest(self, start: int, features: torch.Tensor) -> None:
        """Read the features `(1, n, layers * H)` of the tokens from `start` on."""
        skip = max(0, features.shape[1] - self.window)
        self.model._ctx_len = start + skip
        self.model.ingest_target_features(features[:, skip:])

    def cut(self, n: int) -> None:
        self.model._ctx_len = min(self.model._ctx_len, n)

    def _rows(self) -> List[torch.Tensor]:
        return [t[:, :, : self.window] for t in (*self.model._k_buf, *self.model._v_buf)]

    def forget(self) -> None:
        self.model._ctx_len = 0
        for t in self._rows():
            t.zero_()  # positions the drafter has not read must not look like an earlier conversation

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self._rows())

    def save(self) -> Tuple[int, List[torch.Tensor]]:
        return self.model._ctx_len, [t.to("cpu") for t in self._rows()]

    def load(self, saved: Tuple[int, List[torch.Tensor]]) -> None:
        self.model._ctx_len = saved[0]
        for dst, src in zip(self._rows(), saved[1]):
            dst.copy_(src)
