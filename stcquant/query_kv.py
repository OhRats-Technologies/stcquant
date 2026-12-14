"""Two-stage STC2 KV cache for Qwen3: protected prefix and causal head allocation."""

import torch
import torch.nn.functional as F

from .auto_compress import _decode_stc2_block_vectorized
from .conformal import apply_transform


def allocate(loss, count):
    """Minimum sum over heads with exactly count refinements per token.

    Last axis: neither, K only, V only, both. A two-bit mask per head is
    sufficient for traceback. No independence assumption between K and V.
    """
    n, heads, choices = loss.shape
    if heads != 8 or choices != 4 or not 0 <= count <= 2 * heads:
        raise ValueError("Expected eight four-choice heads and a feasible budget")
    dp = loss.new_full((n, count + 1), float("inf"))
    dp[:, 0] = 0
    masks = torch.zeros_like(dp, dtype=torch.long)
    costs = torch.tensor([0, 1, 1, 2], device=loss.device)
    indices = torch.arange(count + 1, device=loss.device)[:, None] - costs
    for i in range(heads):
        candidates = dp[:, indices.clamp_min(0)] + loss[:, i, None]
        dp, choice = candidates.masked_fill(indices < 0, float("inf")).min(-1)
        parent = indices[None].expand(n, -1, -1).gather(2, choice[..., None]).squeeze(-1)
        masks = masks.gather(1, parent.clamp_min(0)) | (choice << (2 * i))
    return masks[:, count]


def _rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos[:, None] + torch.cat((-b, a), -1) * sin[:, None]


def attention_losses(q, anchors, positions, target, low, high):
    """Actual output SSE on the restricted context [protected prefix, self].

    All queries and keys arrive before RoPE. This surrogate never uses later
    queries. The full model still attends over every decoded causal position.
    """
    cos, sin = positions
    m, n = len(anchors), len(q)
    q = _rotate(q, cos[-n:], sin[-n:]).float().reshape(n, 8, -1, 128) / 128**0.5
    keys = _rotate(anchors[:, 0], cos[:m], sin[:m]).float()
    scores = torch.einsum("nhgd,mhd->nhgm", q, keys)
    normalizer = scores.logsumexp(-1)
    background = torch.einsum("nhgm,mhd->nhgd", scores.softmax(-1), anchors[:, 1].float())

    def weight(kv):
        k = _rotate(kv[:, 0], cos[-n:], sin[-n:]).float()
        return ((q * k[:, :, None]).sum(-1) - normalizer).sigmoid()[..., None]

    def contribution(w, kv):
        return w * (kv[:, 1, :, None].float() - background)

    ref = contribution(weight(target), target)
    wl, wh = weight(low), weight(high)
    return torch.stack(
        [
            (contribution(w, v) - ref).square().sum((-2, -1))
            for w, v in ((wl, low), (wh, low), (wl, high), (wh, high))
        ],
        -1,
    )


def predict(anchors, previous, n):
    """Fit on decoded protected pairs only, so the entire suffix is parallel."""
    if previous is None:
        return 0
    m = len(anchors)
    x = F.normalize(previous.float(), dim=-1).flatten(1)
    center = x[:m].mean(0)
    z = x[:m] - center
    y = anchors.float().flatten(1)
    weights = (x[-n:] - center) @ z.T @ torch.linalg.pinv(z @ z.T, hermitian=True)
    return (y.mean(0) + weights @ (y - y.mean(0))).view(n, 2, 8, 128)


def _encode(codec, x):
    words, scales, state = codec.encode_rotated(x.reshape(-1, 128), antipodal=True)
    return torch.cat(
        (words.T.contiguous().view(torch.uint8), scales.view(torch.uint8).view(-1, 2), state[:, None]), 1
    ).view(len(x), 16, 35)


def _decode(codec, data):
    flat = data.reshape(-1, 35)
    words = flat[:, :32].contiguous().view(torch.int32).T
    scales = flat[:, 32:34].contiguous().view(torch.float16).flatten()
    return _decode_stc2_block_vectorized(codec, words, scales, flat[:, 34]).view(*data.shape[:-1], 128)


def _indices(mask, count):
    bits = torch.arange(16, device=mask.device).view(8, 2).T.reshape(-1)
    flags = (mask[:, None] >> bits) & 1
    return flags.argsort(dim=1, descending=True, stable=True)[:, :count]


def encode(codec, anchors, previous, kv, q, positions, *, count, query_sensitive):
    """One record per suffix token. The bitmap, scales and trellis states are in-band."""
    n = len(kv)
    prediction = predict(anchors, previous, n)
    x = apply_transform(kv.float() - prediction)
    base = _encode(codec, x)
    first = _decode(codec, base).view_as(x)
    extra = _encode(codec, x - first)
    second = first + _decode(codec, extra).view_as(x)
    low, high = [(prediction + apply_transform(v)).bfloat16() for v in (first, second)]
    if query_sensitive:
        loss = attention_losses(q, anchors, positions, kv, low, high)
    else:
        a, b = [(v.float() - kv.float()).square().sum(-1) for v in (low, high)]
        loss = torch.stack(
            [
                k + v
                for k, v in ((a[:, 0], a[:, 1]), (b[:, 0], a[:, 1]), (a[:, 0], b[:, 1]), (b[:, 0], b[:, 1]))
            ],
            -1,
        )
    mask = allocate(loss, count)
    selected = extra.gather(1, _indices(mask, count)[..., None].expand(-1, -1, 35))
    return torch.cat(
        (mask[:, None].int().contiguous().view(torch.uint8)[:, :2], base.flatten(1), selected.flatten(1)), 1
    )


def decode(codec, anchors, previous, records):
    n = len(records)
    count = (records.shape[1] - 2) // 35 - 16
    mask = records[:, 0].long() | (records[:, 1].long() << 8)
    codes = _decode(codec, records[:, 2:].reshape(n, 16 + count, 35))
    values = codes[:, :16].scatter_add(1, _indices(mask, count)[..., None].expand(-1, -1, 128), codes[:, 16:])
    suffix = predict(anchors, previous, n) + apply_transform(values.view(n, 2, 8, 128))
    return torch.cat((anchors, suffix.bfloat16()))
