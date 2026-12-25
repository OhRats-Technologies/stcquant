"""Exact Viterbi encoder for the Water trellis codecs on Apple GPUs. Packs new tensors without CUDA.

One thread encodes one lane of a half tile: 32 weight pairs, a survivor per trellis state and step, then the walk back.
"""

from __future__ import annotations

import ctypes
from typing import Dict

import numpy as np
import torch

from water.codecs.emit import CODEC_SPECS
from water.codecs.cpu_reference import load_codebooks
from water.codecs.rht import get_rht_perm, largest_pow2_divisor, rht_fwd
from water.targets.base import Launch
from water.targets.metal import MetalBackend
from water.targets.metal_synth import PREAMBLE

PAIRS = 32


def synthesize_encoder(rate: float) -> str:
    spec = CODEC_SPECS[rate]
    if spec.codec != "trellis2d" or rate in (2.0, 4.0):
        raise NotImplementedError(f"rate {rate}: this encoder writes the (words, lanes) layout of the other trellis rates")
    states, branches, bits = spec.n_states, spec.n_branches, spec.bits_per_pair
    return PREAMBLE + f"""
kernel void encode(
    device const float2* x [[buffer(0)]], constant half2* cb [[buffer(1)]], device uint* out [[buffer(2)]],
    constant uint& pairs_per_row [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    // group = (128-column tile, half tile, 32-row tile)
    uchar from[{PAIRS}][{states}], pick[{PAIRS}][{states}];
    float cost[{states}], next[{states}];
    for (uint s = 0; s < {states}u; ++s) cost[s] = s == 0u ? 0.0f : 1e30f;
    device const float2* rows = x + (group.z * 32u + group.y * 16u + (lane >> 2)) * pairs_per_row + group.x * 64u;
    for (uint t = 0; t < {PAIRS}u; ++t) {{
        uint at = (t & 1u) * 8u * pairs_per_row + 8u * (t >> 2) + (lane & 3u) + 4u * ((t >> 1) & 1u);
        float2 v = rows[at];
        for (uint s = 0; s < {states}u; ++s) next[s] = INFINITY;
        for (uint p = 0; p < {states}u; ++p) for (uint b = 0; b < {branches}u; ++b) {{
            float2 e = v - float2(cb[p * {branches}u + b]);
            float c = cost[p] + dot(e, e);
            uint s = b & {states - 1}u;
            if (c < next[s]) {{ next[s] = c; from[t][s] = uchar(p); pick[t][s] = uchar(b / {states}u); }}
        }}
        for (uint s = 0; s < {states}u; ++s) cost[s] = next[s];
    }}
    uint s = 0;
    for (uint i = 1; i < {states}u; ++i) if (cost[i] < cost[s]) s = i;
    uint words[{bits}] = {{ 0 }};
    for (int t = {PAIRS - 1}; t >= 0; --t) {{
        uint symbol = uint(pick[t][s]) * {states}u + s, at = uint(t) * {bits}u;
        words[at >> 5] |= symbol << (at & 31u);
        if ((at & 31u) + {bits}u > 32u) words[(at >> 5) + 1u] |= symbol >> (32u - (at & 31u));
        s = from[t][s];
    }}
    device uint* tile = out + ((group.z * (pairs_per_row / 64u) + group.x) * 2u + group.y) * {32 * bits}u;
    for (uint i = 0; i < {bits}u; ++i) tile[i * 32u + lane] = words[i];
}}
"""


class MetalEncoder:
    def __init__(self, be: MetalBackend, rate: float) -> None:
        self.be, self.rate = be, rate
        self._kernel = be.kernel(be.compile(synthesize_encoder(rate)), "encode")
        book = load_codebooks()[rate]
        self._book = be.alloc(book.nbytes)
        be.write(self._book, np.ascontiguousarray(book).reshape(-1).view(np.uint8))

    def pack(self, weight: torch.Tensor, seed: int, strip: int = 64) -> Dict[str, torch.Tensor]:
        """Mode 4: one-sided RHT, a scale per row, then the trellis. `strip` 32-row tiles are encoded at a time."""
        n, k = weight.shape
        perm, bits = get_rht_perm(k, torch.device("cpu"), seed + 31)[0], CODEC_SPECS[self.rate].bits_per_pair
        tiles_m, tiles_k = -(-n // 32), -(-k // 128)
        words = np.empty((tiles_m, tiles_k, 2, bits, 32), np.uint32)
        scale = torch.empty(n)
        source, packed = self.be.alloc(4 * strip * 32 * tiles_k * 128), self.be.alloc(words[:1].nbytes * strip)
        for first in range(0, tiles_m, strip):
            count, rows = min(strip, tiles_m - first), slice(first * 32, min(n, (first + strip) * 32))
            part = rht_fwd(weight[rows].float()[:, perm].contiguous(), largest_pow2_divisor(k), seed)
            scale[rows] = part.pow(2).mean(-1).sqrt().clamp_min(1e-8)
            padded = torch.zeros(count * 32, tiles_k * 128)
            padded[: part.shape[0], :k] = part / scale[rows, None]
            self.be.write(source, padded.numpy().reshape(-1).view(np.uint8))
            self.be.launch(Launch(self._kernel, (source, self._book, packed, ctypes.c_uint32(tiles_k * 64)), (tiles_k, 2, count), (32, 1, 1)))
            self.be.synchronize()
            words[first:first + count] = np.frombuffer(self.be.host_view(packed), np.uint32, words[:count].size).reshape(count, *words.shape[1:])
        return {"mode": torch.tensor(4, dtype=torch.int32), "shape": torch.tensor([n, k, seed]), "rate": torch.tensor(self.rate),
                "W_packed": torch.from_numpy(words), "row_eff_scale": scale}
