#!/usr/bin/env python3
"""Check the packed KV cache on Metal: the encoder against a NumPy decoder, and packed attention against exact attention
over the decoded rows. Needs no pack.

  PYTHONCASEOK=1 PYTHONPATH=. python scripts/test_metal_kv.py
"""
import ctypes
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.targets.base import Launch  # noqa: E402
from water.targets.metal import MetalBackend  # noqa: E402
from water.targets.metal_kv_synth import (  # noqa: E402
    BLOCK, SEAL, SINK, STAGES, level_table, pack_layout, packed_attention_name, signs, synthesize_packed_attention, synthesize_seal)

HEADS, QUERY_HEADS, RING, ROWS, D = 2, 32, 1024, 4096, 128
u32 = ctypes.c_uint32


def hadamard(x: np.ndarray) -> np.ndarray:
    i = np.arange(D)
    parity = np.array([[bin(a & b).count("1") & 1 for b in i] for a in i])
    return x @ ((1.0 - 2.0 * parity) / np.sqrt(D))


def rotate(x: np.ndarray, pair: np.ndarray) -> np.ndarray:
    return hadamard(hadamard(x * pair[0]) * pair[1])


def unrotate(x: np.ndarray, pair: np.ndarray) -> np.ndarray:
    return hadamard(hadamard(x) * pair[1]) * pair[0]


def decode(raw: np.ndarray, side: str) -> np.ndarray:
    """(heads, rows, D) from the packed bytes, with the trellis state replayed one element at a time."""
    stages, (_, scales_at, means_at, end) = STAGES[side], pack_layout(ROWS, HEADS, side)
    words = raw[:scales_at].view(np.uint32).reshape(HEADS, ROWS, stages, 8)
    scales = raw[scales_at:means_at].view(np.float16).reshape(HEADS, ROWS, stages).astype(np.float64)
    means = raw[means_at:end].reshape(HEADS, ROWS // BLOCK, 68)
    codes = (words[..., np.arange(D) // 16] >> (2 * (np.arange(D) % 16)).astype(np.uint32)) & 3
    window, level, value = np.full(codes.shape[:-1], 0b1100000), level_table(), np.empty(codes.shape)
    for t in range(D):  # the newest state bit enters at bit 6
        window = (window >> 1) | ((codes[..., t] & 1).astype(np.int64) << 6)
        value[..., t] = level[window | ((codes[..., t] >> 1).astype(np.int64) << 7)]
    value *= scales[..., None]
    nibbles = np.stack([means[..., :64] & 15, means[..., :64] >> 4], -1).reshape(HEADS, -1, D).astype(np.float64)
    unit = np.ascontiguousarray(means[..., 64:66]).view(np.float16).astype(np.float64)
    mean = np.repeat(unit * (nibbles - 8), BLOCK, axis=1)
    pairs = signs().astype(np.float64)
    first = value[:, :, 0] + mean
    if stages == 2:
        first = first + unrotate(value[:, :, 1], pairs[1])
    return unrotate(first, pairs[0])


def main() -> None:
    be, rng, failed = MetalBackend(), np.random.default_rng(0), 0

    def put(a: np.ndarray):
        a = np.ascontiguousarray(a)
        buf = be.alloc(a.nbytes)
        be.write(buf, a.reshape(-1).view(np.uint8))
        return buf

    def report(name: str, value: float, limit: float) -> None:
        nonlocal failed
        failed += value > limit
        print(f"[{'ok' if value <= limit else 'FAIL'}] {name}: {value:.3e} (limit {limit:.1e})")

    # Neighbouring keys share a direction, as they do in a real cache.
    drift = np.repeat(rng.standard_normal((2, HEADS, ROWS // 32, D)), 32, axis=2)
    exact = (0.7 * drift + 0.7 * rng.standard_normal((2, HEADS, ROWS, D))).astype(np.float16)
    tables = put(np.concatenate([signs().reshape(-1), level_table()]))
    seal, first = be.compile(synthesize_seal()), be.alloc(4)
    rings = [be.alloc(2 * HEADS * RING * D) for _ in "kv"]
    packed = [be.alloc(pack_layout(ROWS, HEADS, side)[3]) for side in "kv"]
    end = ROWS - 512
    graphs = []
    for side, ring, buf in zip("kv", rings, packed):
        parts = pack_layout(ROWS, HEADS, side)
        views = [buf.view(parts[i], parts[i + 1] - parts[i]) for i in range(3)]
        graphs.append(be.capture([Launch(be.kernel(seal, f"seal_{side}"), (ring, first, *views, tables, tables.view(2048, 1024), u32(HEADS), u32(RING), u32(ROWS)),
                                         (HEADS, SEAL // BLOCK, 1), (BLOCK, 1, 1))]))
    for at in range(0, ROWS, SEAL):
        for side in range(2):
            ring = np.frombuffer(be.host_view(rings[side]), np.float16).reshape(HEADS, RING, D)
            ring[:, at % RING:at % RING + SEAL] = exact[side][:, at:at + SEAL]
        be.write(first, np.array([at], np.uint32).view(np.uint8))
        for graph in graphs:
            graph.replay()
        be.synchronize()
    decoded = [decode(np.frombuffer(be.read(buf), np.uint8), side) for side, buf in zip("kv", packed)]
    for side, (name, limit) in enumerate((("keys, 4 bits", 0.02), ("values, 2 bits", 0.12))):
        error = ((decoded[side] - exact[side]) ** 2).sum() / (exact[side].astype(np.float64) ** 2).sum()
        report(f"relative squared error of {name}", float(error), limit)

    sinks = [put(exact[side][:, :SINK]) for side in range(2)]
    mixed = [np.concatenate([exact[s][:, :SINK], decoded[s][:, SINK:end], exact[s][:, end:]], axis=1) for s in range(2)]
    for tokens, view, products in ((16, "chain", 1), (16, "chain", 2), (16, "tree", 1), (128, "chain", 1), (128, "chain", 2)):
        base = ROWS - 120 - tokens  # the last batch of keys then runs 120 rows past the tokens
        q = (2.0 * rng.standard_normal((QUERY_HEADS, tokens, D))).astype(np.float16)
        q[:, :, :] += exact[0][np.arange(QUERY_HEADS) // 16][:, rng.integers(0, base, tokens)]  # sharp attention somewhere
        bufs = [put(q), be.alloc(q.nbytes), be.alloc(q.nbytes)]
        out, state = be.alloc(4 * q.size), put(np.array([base, end], np.uint32))
        rotated = Launch(be.kernel(seal, "rotate_queries"), (*bufs, tables), (QUERY_HEADS * tokens // 32, 1, 1), (32, 1, 1))
        causal = np.arange(ROWS)[None] <= base + np.arange(tokens)[:, None]
        for ring in rings:  # rows after the batch are left from guesses that were dropped: seeing one must show
            rows = np.frombuffer(be.host_view(ring), np.float16).reshape(HEADS, RING, D)
            rows[:, np.arange(base + tokens, base + tokens + 192) % RING] = 30.0 * np.sign(rng.standard_normal(D))
        extra = ()
        if view == "tree":
            parents = [-1] + [int(rng.integers(0, i)) for i in range(1, tokens)]
            bits, depth = [], []
            for i, parent in enumerate(parents):
                bits.append((1 << i) | (bits[parent] if i else 0))
                depth.append(depth[parent] + 1 if i else 0)
                causal[i, base:base + tokens] = [(bits[i] >> j) & 1 for j in range(tokens)]
            extra = (put(np.array(bits, np.uint32)), put(np.array(depth, np.uint32)))
        kernel = be.kernel(be.compile(synthesize_packed_attention(tokens, view, products)), packed_attention_name(tokens, view))
        be.capture([rotated, Launch(kernel, (*bufs, *rings, *sinks, *packed, state, tables, out, *extra, u32(QUERY_HEADS), u32(QUERY_HEADS // HEADS), u32(RING), u32(ROWS)),
                                    (HEADS, QUERY_HEADS // HEADS * tokens // (32 * products), 1), (32, 1, 1))]).replay()
        be.synchronize()
        got = np.frombuffer(be.read(out), np.float32).reshape(tokens, QUERY_HEADS, D)
        want = np.empty_like(got, np.float64)
        for h in range(QUERY_HEADS):
            z = q[h].astype(np.float64) @ mixed[0][h // 16].T / np.sqrt(D)
            z = np.where(causal, z, -np.inf)
            w = np.exp(z - z.max(-1, keepdims=True))
            want[:, h] = (w / w.sum(-1, keepdims=True)) @ mixed[1][h // 16]
        report(f"packed attention, {tokens} tokens, {view}, {products} query blocks", float(np.linalg.norm(got - want) / np.linalg.norm(want)), 2e-2)
    print("all KV checks passed" if not failed else f"{failed} KV checks FAILED")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
