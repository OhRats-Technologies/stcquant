"""Sparse-indexer kernels against a torch oracle on synthetic tensors. Run with PYTHONPATH=."""
from __future__ import annotations

import torch

from water.models.nemochonk_dsa import PART_FLOATS, SELECT_THREADS, attend_selected, attend_selected_prefill, select_topk
from water.models.nemochonk_kernels import get_kernels, launch

DEV = torch.device("cuda:0")
TOP_K = 2048


def oracle_topk(scores: torch.Tensor, n: int) -> torch.Tensor:
    """Exact top-k of scores[:n], ties to the lower position, ascending positions."""
    order = torch.sort(scores[:n], descending=True, stable=True).indices[:TOP_K]
    return order.sort().values.int()


def test_select(nk) -> None:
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
            got = select_topk(nk, s.contiguous(), pos, TOP_K, torch.cuda.current_stream().cuda_stream)
            for r in range(t):
                assert torch.equal(got[r], oracle_topk(s[r] + 0.0, pos0 + r + 1)), (name, total, r)


def test_attention(nk) -> None:
    g = torch.Generator(DEV).manual_seed(1)
    total, t, cap = 6003, 37, 6400
    rnd = lambda *s: torch.randn(s, device=DEV, generator=g)
    kv = torch.zeros((cap, 640), device=DEV, dtype=torch.bfloat16)
    kv[:total] = rnd(total, 640).bfloat16()
    q, iq, iw = rnd(t, 4096).bfloat16(), rnd(t, 512).bfloat16(), rnd(t, 4).bfloat16()
    stream = torch.cuda.current_stream().cuda_stream
    pos0 = total - t
    batched = attend_selected_prefill(nk, q, iq, iw, kv, pos0, TOP_K, stream)
    scores = torch.empty(cap, device=DEV, dtype=torch.float32)
    sel = torch.empty(TOP_K, device=DEV, dtype=torch.int32)
    out = torch.empty((16, 256), device=DEV, dtype=torch.bfloat16)
    pos = torch.zeros(1, device=DEV, dtype=torch.int32)
    part = torch.empty(PART_FLOATS, device=DEV)
    for r in range(t):
        n = pos0 + r + 1
        f = kv[:n].float()
        s = (torch.einsum("hd,nd->hn", iq[r].float().view(4, 128), f[:, 512:]).relu() * iw[r].float()[:, None]).sum(0)
        rows = f[oracle_topk(s * 512 ** -0.5, n).long()]
        p = torch.softmax(q[r].float().view(16, 256) @ rows[:, :256].T * 0.0625, -1)
        want = p @ rows[:, 256:512]
        pos.fill_(n - 1)
        launch(nk["dsa_index_score_bf16"], (16, 1, 1), (256, 1, 1), (iq[r], iw[r], kv, pos, scores, 640, TOP_K, 512 ** -0.5), stream=stream)
        launch(nk["dsa_select_topk"], (1, 1, 1), (SELECT_THREADS, 1, 1), (scores, pos, sel, cap, TOP_K), stream=stream)
        attend_selected(nk, q[r], kv, sel, pos, part, out, stream)
        for name, got in (("decode", out.float()), ("prefill", batched[r].float().view(16, 256))):
            err = ((got - want).norm() / want.norm()).item()
            assert err < 0.02, (name, r, err)


if __name__ == "__main__":
    kernels = get_kernels(DEV)
    test_select(kernels)
    test_attention(kernels)
    print("nemochonk dsa: ok")
