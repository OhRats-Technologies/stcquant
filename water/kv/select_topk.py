"""Exact choice of the best keys of each query, for models with sparse attention (`kernels/select_topk.cu`)."""
from __future__ import annotations

import functools

import torch

from water.targets.cuda_load import compile_file, launch, module_fns

_THREADS = 1024  # the largest block; the kernel splits a row of scores over it


@functools.lru_cache(maxsize=None)
def _kernel(device: torch.device):
    return module_fns(compile_file("select_topk", device), ["select_topk"])["select_topk"]


def select_topk(scores: torch.Tensor, first: torch.Tensor, out: torch.Tensor, group: int = 1) -> torch.Tensor:
    """Fill row t of `out` `(T, k)`, int32, with the best candidates of row t of `scores` `(T, width)`, in ascending order.

    Token t stands at position `first + t`, and its candidates are the groups of `group` positions complete there.
    With at most k candidates it takes all of them and leaves the rest of its row as it was. Ties go to the earlier one.
    """
    (tokens, width), top_k = scores.shape, out.shape[1]
    if width % 4 or not scores.is_contiguous():
        raise ValueError(f"scores need contiguous rows of a multiple of 4, not {tuple(scores.shape)}")
    launch(_kernel(scores.device), tokens, _THREADS, [scores, first, out, width, top_k, group], scores.device)
    return out
