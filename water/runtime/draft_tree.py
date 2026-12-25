"""The shape of a draft tree: which guesses to verify when a pass has room for a fixed number of tokens.

A guess is kept when it and all its ancestors are right, so its value is the product of their probabilities. Taking the
most probable guesses, parents first, gives a connected tree that keeps the most tokens on average
(`lean/Water/Speculative/DraftTree.lean`), if the drafter's probabilities are right.
"""

from __future__ import annotations

import heapq
from typing import List, Tuple

import numpy as np


def best_first_tree(token: int, ids: np.ndarray, scores: np.ndarray, size: int) -> Tuple[List[int], List[int]]:
    """(tokens, parents) of a tree of `size` tokens rooted at `token`.

    Row d of `ids` and `scores` holds the best guesses for depth d + 1 and their logits, best first. Probabilities are
    relative to the guesses listed.
    """
    z = scores.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    log_p = (z - np.log(np.exp(z).sum(1, keepdims=True))).tolist()
    guesses, (depths, ranks) = ids.tolist(), ids.shape
    tokens, parents, order = [token], [-1], 0
    # (cost, order, parent, depth, rank, cost of the parent): a node enters after its better sibling and its parent
    heap = [(-log_p[0][0], 0, 0, 0, 0, 0.0)]
    while heap and len(tokens) < size:
        cost, _, parent, depth, rank, above = heapq.heappop(heap)
        node = len(tokens)
        tokens.append(guesses[depth][rank])
        parents.append(parent)
        if rank + 1 < ranks:
            order += 1
            heapq.heappush(heap, (above - log_p[depth][rank + 1], order, parent, depth, rank + 1, above))
        if depth + 1 < depths:
            order += 1
            heapq.heappush(heap, (cost - log_p[depth + 1][0], order, node, depth + 1, 0, cost))
    return tokens, parents
