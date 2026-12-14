"""Independent oracles for protected-prefix attention and head budgets."""

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from stcquant.query_kv import allocate, attention_losses


def check_loss():
    m, n = 5, 7
    anchors = torch.randn(m, 2, 8, 128)
    q = torch.randn(n, 32, 128)
    target, low, high = torch.randn(3, n, 2, 8, 128)
    angle = torch.randn(m + n, 64).repeat(1, 2)
    cos, sin = angle.cos(), angle.sin()
    loss = attention_losses(q, anchors, (cos, sin), target, low, high)
    errors = []
    for t in range(n):
        indices = list(range(m)) + [m + t]

        def explicit(k, v):
            keys = torch.cat([anchors[:, 0], k[t : t + 1, 0]]).transpose(0, 1)
            values = torch.cat([anchors[:, 1], v[t : t + 1, 1]]).transpose(0, 1)
            query, key = apply_rotary_pos_emb(
                q[t, :, None].expand(-1, m + 1, -1)[None], keys[None], cos[indices][None], sin[indices][None]
            )
            weights = (
                (query[0, :, -1:] @ key[0].repeat_interleave(4, 0).transpose(1, 2)) / 128**0.5
            ).softmax(-1)
            return (weights @ values.repeat_interleave(4, 0)).view(8, 4, 128)

        ref = explicit(target, target)
        for j, (k, v) in enumerate(((low, low), (high, low), (low, high), (high, high))):
            oracle = (ref - explicit(k, v)).square().sum((1, 2))
            torch.testing.assert_close(loss[t, :, j], oracle, atol=1e-4, rtol=1e-5)
            errors.append((loss[t, :, j] - oracle).abs().max().item())
    print("Explicit RoPE + softmax: 224 scores, max absolute error", max(errors))


def check_allocator():
    # Small integral losses make sums exact; include a tied row.
    loss = torch.randint(0, 100, (4, 8, 4)).float()
    loss[0].zero_()
    shifts = 2 * torch.arange(8)
    assignments = (torch.arange(65536)[:, None] >> shifts) & 3
    costs = torch.tensor([0, 1, 1, 2])[assignments].sum(1)
    exhaustive = loss[:, torch.arange(8), assignments].sum(-1)
    for budget in range(17):
        mask = allocate(loss, budget)
        actual = (mask[:, None] >> shifts) & 3
        assert all(x.bit_count() == budget for x in mask.tolist())
        value = loss.gather(-1, actual[..., None]).sum(1).flatten()
        assert torch.equal(value, exhaustive[:, costs == budget].min(1).values)
    print("All 17 budgets x 4 cases match exhaustive mask enumeration")


def check_records():
    from stcquant import STCQuantTurboCodec
    from stcquant.conformal import apply_transform
    from stcquant.query_kv import decode, encode, predict

    codec = STCQuantTurboCodec(D=128, nu=4, device="cuda")
    kv = torch.randn(12, 2, 8, 128, device="cuda", dtype=torch.bfloat16)
    previous = torch.randn_like(kv)
    q = torch.randn(8, 32, 128, device="cuda", dtype=torch.bfloat16)
    angle = torch.randn(12, 64, device="cuda").repeat(1, 2).bfloat16()
    anchors = kv[:4].clone()
    positions = angle.cos(), angle.sin()
    packet = encode(codec, anchors, previous, kv[4:], q, positions, count=4, query_sensitive=True)
    assert packet.nbytes == 8 * (2 + 20 * 35)
    result = decode(codec, anchors, previous, packet)
    assert torch.equal(result[:4], anchors)
    # Decode records using the scalar recurrence and a Python bitmap walk.
    flat = packet[:, 2:].reshape(-1, 35)
    codes = codec.decode_to_float(
        flat[:, :32].contiguous().view(torch.int32).T,
        flat[:, 32:34].contiguous().view(torch.float16).flatten(),
        flat[:, 34],
    ).reshape(8, 20, 128)
    for t, header in enumerate(packet[:, :2].tolist()):
        mask = int.from_bytes(header, "little")
        selected = [h for h in range(16) if mask & (1 << (2 * (h % 8) + h // 8))]
        assert len(selected) == 4
        codes[t, selected] += codes[t, 16:]
    recovered = apply_transform(codes[:, :16].reshape(8, 2, 8, 128))
    assert torch.equal(result[4:], (recovered + predict(anchors, previous, 8)).bfloat16())
    # Changing future queries, source and previous-layer states cannot alter prefix packets.
    previous[8:] = 0
    kv[8:] = 0
    q[4:] = 0
    changed = encode(codec, anchors, previous, kv[4:], q, positions, count=4, query_sensitive=True)
    assert torch.equal(packet[:4], changed[:4])
    print("GPU records: scalar decoder parity, exact protected prefix and no future leakage")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    check_loss()
    check_allocator()
    if torch.cuda.is_available():
        check_records()
