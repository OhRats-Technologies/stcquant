"""Sparse-indexer kernels against a torch oracle on synthetic tensors. Run with PYTHONPATH=."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from water.decoder.parts import Overlap, Span, Workspace
from water.decoder.weighted_index import WeightedIndex
from water.kv.select_topk import select_topk
from water.targets.cuda_load import file_kernels

DEV = torch.device("cuda:0")
TOP_K = 2048


def oracle_topk(scores: torch.Tensor, n: int) -> torch.Tensor:
    """Exact top-k of scores[:n], ties to the lower position, ascending positions."""
    order = torch.sort(scores[:n], descending=True, stable=True).indices[:TOP_K]
    return order.sort().values.int()


def test_select() -> None:
    g = torch.Generator(DEV).manual_seed(0)
    for total in (2049, 2050, 4097, 9001, 40000):
        t = min(5, total - TOP_K)
        stride = (total + 3) // 4 * 4
        noise = torch.randn((t, stride), device=DEV, generator=g)
        cases = {
            "normal": noise,
            "ties": (noise * 4).round() / 4,
            "constant": torch.zeros_like(noise),
            "signed_zero": torch.where(noise > 0, 0.0, -0.0),
            "outlier": torch.where(torch.arange(stride, device=DEV) == 7, 1e6, noise * 1e-3),
        }
        pos0 = total - t
        for name, s in cases.items():
            pos = torch.tensor([pos0], device=DEV, dtype=torch.int32)
            got = select_topk(s.contiguous(), pos, torch.empty((t, TOP_K), device=DEV, dtype=torch.int32))
            for r in range(t):
                assert torch.equal(got[r], oracle_topk(s[r] + 0.0, pos0 + r + 1)), (name, total, r)


def test_attention() -> None:
    """The step and the prompt against attention in FP32 over the keys that the oracle chooses."""
    g = torch.Generator(DEV).manual_seed(1)
    t, cap = 37, 6400
    rnd = lambda *s: torch.randn(s, device=DEV, generator=g).bfloat16()  # noqa: E731
    index = WeightedIndex.__new__(WeightedIndex)
    index.dec, index.top_k, index.scale = SimpleNamespace(side=Overlap(DEV)), TOP_K, 512 ** -0.5
    index._fns, index._step_blocks = file_kernels("weighted_index", DEV), 16
    for total in (TOP_K + 29, 6003):  # in the first case some tokens still read every key
        keys, values, index.keys = (torch.zeros((1, 1, cap, 256), device=DEV, dtype=torch.bfloat16) for _ in range(3))
        index.keys = index.keys[0, :, :, :128].contiguous()
        keys[:, :, :total], values[:, :, :total], index.keys[:, :total] = rnd(1, 1, total, 256), rnd(1, 1, total, 256), rnd(1, total, 128)
        q, queries, weights = rnd(t, 16, 256), rnd(t, 512), rnd(t, 4)
        pos0 = total - t
        index.queries, index.weights = queries, weights
        prompt = torch.empty_like(q)
        rows = torch.arange(pos0, total, device=DEV, dtype=torch.int32)
        index.attend(q.transpose(0, 1)[None], keys, values, Span(rows, Workspace(DEV, t), end=total), 1 / 16, prompt.transpose(0, 1)[None])
        ws = Workspace(DEV, 1)
        for r in range(t):
            n = pos0 + r + 1
            index.queries, index.weights, step = queries[r:r + 1], weights[r:r + 1], torch.empty_like(q[:1])
            index.attend(q[r:r + 1].transpose(0, 1)[None], keys, values, Span(rows[r:r + 1].clone(), ws), 1 / 16, step.transpose(0, 1)[None])
            by_head = torch.einsum("hd,nd->hn", queries[r].float().view(4, 128), index.keys[0, :n].float()).relu()
            chosen = oracle_topk((by_head * weights[r].float()[:, None]).sum(0) * index.scale, n).long()
            p = torch.softmax(q[r].float() @ keys[0, 0, chosen].float().T / 16, -1)
            want = p @ values[0, 0, chosen].float()
            for name, got in (("step", step[0].float()), ("prompt", prompt[r].float())):
                err = ((got - want).norm() / want.norm()).item()
                assert err < 0.02, (name, total, r, err)


if __name__ == "__main__":
    test_select()
    test_attention()
    print("weighted index: ok")
