"""Byte-budgeted matrix codec. Exact SSE for finite signed binary16 scales."""

import struct
from bisect import bisect_right
from typing import NamedTuple

import torch

from .ball_codec import EnumerativeBallCodec
from .exact_ball import _incoming, _integer_target, _solve
from .trellis import trellis_reconstruct_from_magnitudes


# Rows, dimension, trellis memory, variable-width flag, maximum triangular energy.
HEADER = struct.Struct("<IIBBI")


class _Choice(NamedTuple):
    bits: int
    shell: int
    scale: float
    gain: int


def _layout(codec):
    # All balls with the same rank width fit in the largest one.
    return {(n - 1).bit_length(): k for k, n in enumerate(codec.table[0])}


def _choices(row, incoming, layout, denominator):
    target = _integer_target(row)
    factor = denominator // max(x.as_integer_ratio()[1] for x in row)
    scores = _solve(target, incoming, max(layout.values()), "scores")
    best = -1
    points = []
    # In units 1/denominator, reconstruction = h * (2u). One binary16
    # subnormal step in the scale is 2^-24, hence h advances by unit.
    unit = denominator >> 25
    widths = iter(layout.items())
    bits, cap = next(widths)
    for k, raw in enumerate(scores):
        if k > cap:
            bits, cap = next(widths)
        if raw < 0:
            continue
        p, norm = int(raw) * factor, len(row) + 8 * k
        # Nearest finite half to the real optimum, using integer binades.
        shift = max(0, (p // (norm * unit)).bit_length() - 11)
        step = unit << shift
        q, r = divmod(p, norm * step)
        h = min((q + (2 * r > norm * step)) * step, 65504 * (denominator // 2))
        gain = h * (2 * p - norm * h)
        if gain > best:
            best = gain
            if points and points[-1].bits == bits:
                points.pop()
            points.append(_Choice(bits, k, 2 * h / denominator, gain))
    return points


def _allocate(frontiers, budget):
    """Sparse max-plus convolution; retain only strictly improving prefixes."""
    if len(frontiers) == 2:
        # Strictly increasing gains make the widest affordable suffix optimal.
        left, right = frontiers
        widths = [p.bits for p in right]
        pairs = ((p, right[bisect_right(widths, budget - p.bits) - 1]) for p in left if p.bits <= budget)
        a, b = max(pairs, key=lambda pair: (pair[0].gain + pair[1].gain, -pair[0].bits - pair[1].bits))
        return a.gain + b.gain, [a, b]
    states = {0: (0, None)}
    for row in frontiers:
        candidates = {}
        for used, (gain, link) in states.items():
            for point in row:
                cost = used + point.bits
                if cost > budget:
                    break
                value = gain + point.gain
                if cost not in candidates or value > candidates[cost][0]:
                    candidates[cost] = value, (point, link)
        states = {}
        best = -1
        for cost in sorted(candidates):
            if candidates[cost][0] > best:
                states[cost] = candidates[cost]
                best = candidates[cost][0]
    gain, link = states[max(states)]
    result = []
    while link is not None:
        point, link = link
        result.append(point)
    return gain, result[::-1]


def pack(y, codec, max_bytes, *, uniform_only=False):
    """Minimize total squared error over uniform and tagged ranks within codec.K_max."""
    if (
        y.ndim != 2
        or not len(y)
        or y.shape[1] != codec.D
        or not y.is_floating_point()
        or not torch.isfinite(y).all()
    ):
        raise ValueError("Expected a nonempty finite floating matrix matching codec.D")
    n = len(y)
    if not isinstance(max_bytes, int) or max_bytes < HEADER.size + 2 * n:
        raise ValueError("Budget cannot hold header and scales")
    budget = 8 * (max_bytes - HEADER.size - 2 * n)
    layout = _layout(codec)
    tags = {bits: i for i, bits in enumerate(layout)}
    tag_bits = (len(tags) - 1).bit_length()
    rows = y.tolist()
    denominator = max(1 << 25, max(x.as_integer_ratio()[1] for row in rows for x in row))
    incoming = _incoming(codec.nu)
    width = max(b for b in layout if n * b <= budget)
    variable_budget = budget - n * tag_bits
    limit = width if uniform_only else max(width, variable_budget)
    affordable = {b: k for b, k in layout.items() if b <= limit}
    frontiers = [_choices(row, incoming, affordable, denominator) for row in rows]
    selected = [max((p for p in f if p.bits <= width), key=lambda p: p.gain) for f in frontiers]
    width = max(p.bits for p in selected)
    variable = False
    if not uniform_only and variable_budget >= 0 and tag_bits:
        gain, alternative = _allocate(frontiers, variable_budget)
        base = sum(p.gain for p in selected)
        if gain > base or (gain == base and sum(p.bits for p in alternative) < n * (width - tag_bits)):
            selected, variable = alternative, True

    data = bytearray(HEADER.pack(n, codec.D, codec.nu, variable, codec.K_max if variable else layout[width]))
    buffer = pending = 0
    for row, point in zip(rows, selected):
        path, sign = _solve(_integer_target(row), incoming, point.shell, "shell")
        bits = point.bits if variable else width
        rank = codec.encode_magnitudes([int(abs(x)) for x in path], energy_cap=layout[bits])
        scale = int.from_bytes(struct.pack("<e", sign * point.scale), "little")
        if variable:
            buffer |= tags[bits] << pending
            pending += tag_bits
        buffer |= (scale | (rank << 16)) << pending
        pending += 16 + bits
        count, pending = divmod(pending, 8)
        data.extend((buffer & ((1 << (8 * count)) - 1)).to_bytes(count, "little"))
        buffer >>= 8 * count
    if pending:
        data.append(buffer)
    return bytes(data)


def unpack(data: bytes, *, table: EnumerativeBallCodec | None = None) -> torch.Tensor:
    """Decode a self-contained stream into CPU float64 without product rounding."""
    if len(data) < HEADER.size:
        raise ValueError("Missing matrix header")
    n, d, nu, variable, k = HEADER.unpack_from(data)
    if not n or not d or variable > 1 or len(data) < HEADER.size + 2 * n:
        raise ValueError("Invalid matrix header")
    codec = table if table is not None else EnumerativeBallCodec(d, k, nu)
    if (d, nu) != (codec.D, codec.nu) or k > codec.K_max:
        raise ValueError("Incompatible enumerative table")
    widths = list({(m - 1).bit_length(): i for i, m in enumerate(codec.table[0][: k + 1])}.items())
    tag_bits = (len(widths) - 1).bit_length()
    offset = HEADER.size * 8

    def read(bits):
        nonlocal offset
        start = offset
        offset += bits
        if offset > len(data) * 8:
            raise ValueError("Truncated rank stream")
        chunk = int.from_bytes(data[start // 8 : (offset + 7) // 8], "little")
        return (chunk >> (start % 8)) & ((1 << bits) - 1)

    rows, scales = [], []
    for _ in range(n):
        tag = read(tag_bits) if variable else len(widths) - 1
        if tag >= len(widths):
            raise ValueError("Invalid width tag")
        bits, cap = widths[tag]
        scale = struct.unpack("<e", read(16).to_bytes(2, "little"))[0]
        rows.append(codec.decode_magnitudes(read(bits), energy_cap=cap))
        scales.append(scale)
    if (offset + 7) // 8 != len(data) or read(-offset % 8):
        raise ValueError("Unexpected trailing data")
    paths = trellis_reconstruct_from_magnitudes(rows, nu)
    return torch.from_numpy(paths).double() * torch.tensor(scales, dtype=torch.float64)[:, None]
