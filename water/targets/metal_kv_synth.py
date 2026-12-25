"""K4V2 on Apple GPUs: the packed key/value cache of the full-attention layers.

Same codec as `water/kv/quant_kv.py`: blocks of 16 tokens, a 128-point RHT, a block mean in 4 bits per element, and
64-state trellis stages of 2 bits per element with one scale per row. Keys have two stages, values one. One thing
differs. The first stage codes the residual in the basis of the mean, which is already mixed, so a row needs one inverse
transform per stage.

Attention reads the packed rows in chunks. `decode_rows` writes one chunk as plain rows, once for all queries, and
`attention_part` adds it to running sums while the next chunk is decoded. The last kernel adds the exact rows.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from water.codecs.rht import get_rht_signs
from water.targets.metal_muse_synth import QUERY_ROWS, VISIBLE
from water.targets.metal_prefill_synth import MATRIX_PREAMBLE

BLOCK = 16  # tokens per mean
SEAL = 128  # tokens per run of the encoder
SINK = 128  # first tokens, which stay exact
CHUNK = 32768  # packed rows decoded at a time
KEYS = 64  # per product. With 128 the time doubled for some buffer addresses
SEGMENTS = 8  # parts of a chunk that are summed side by side
STAGES = {"k": 2, "v": 1}
MASKS = (5442, 5441, 5380, 1044, 5184, 1348)  # `water/kv/bitplane.py`: planes and levels of the 2-bit stage
LEVELS = (0.6983228630246261, 0.4042140335893276, 0.3750915985473308, 0.3681861609577376, 0.36289190556234896, 0.22031256308358704)
START_STATE = 3


def level_table() -> np.ndarray:
    """level[window | pick << 7]. Bit i of the window is the state bit of the element 6 - i places back."""
    def index(window: int) -> int:  # newest element in bit 0, as the encoder's trellis counts
        spread = sum(((window >> i) & 1) << (2 * i) for i in range(7))
        return sum((bin(spread & mask).count("1") & 1) << m for m, mask in enumerate(MASKS))

    out = np.empty(256, np.float32)
    for window in range(128):
        newest_first = int(f"{window:07b}"[::-1], 2)
        for pick in range(2):
            y = index(newest_first) ^ pick
            out[window | pick << 7] = sum(-level if (y >> m) & 1 else level for m, level in enumerate(LEVELS))
    return out


def signs() -> np.ndarray:
    """(2 rotations, 2 diagonals, 128). Rotation 0 maps heads to the basis of the mean, rotation 1 to the second stage."""
    cpu = torch.device("cpu")
    pairs = [get_rht_signs(128, cpu, 424242), get_rht_signs(128, cpu, 200006)]
    return np.stack([np.stack([s.numpy() for s in pair]) for pair in pairs]).astype(np.float32)


def side_bytes(rows: int, heads: int, side: str) -> Dict[str, int]:
    """Buffer sizes of one side of one layer: codes, row scales, and the mean of each block."""
    return {"codes": rows * heads * 32 * STAGES[side], "scales": rows * heads * 2 * STAGES[side], "means": rows // BLOCK * heads * 68}


def _butterflies() -> str:
    """One 128-point transform on 32 float4. Written out, because the compiler leaves an array that loops index in memory."""
    lines = [f"v = x[{i}]; v = float4(v.xy + v.zw, v.xy - v.zw); x[{i}] = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);" for i in range(32)]
    for h in (1, 2, 4, 8, 16):
        lines += [f"v = x[{i}]; x[{i}] = v + x[{i | h}]; x[{i | h}] = v - x[{i | h}];" for i in range(32) if not i & h]
    return "\n    ".join(lines)


_FWHT = f"""
static inline void fwht128(thread float4* x) {{
    float4 v;
    {_butterflies()}
}}
""" + """
// H s1 H s0 x, orthonormal. The inverse swaps the two diagonals and applies them last.
static inline void rotate_in(thread float4* x, constant float4* s) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32u; ++i) x[i] *= s[i];
    fwht128(x);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32u; ++i) x[i] *= s[32u + i] / 128.0f;
    fwht128(x);
}
static inline void rotate_out(thread float4* x, constant float4* s) {
    fwht128(x);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32u; ++i) x[i] *= s[32u + i] / 128.0f;
    fwht128(x);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32u; ++i) x[i] *= s[i];
}
"""


def synthesize_codec(chunk: int) -> str:
    """`seal_k` and `seal_v` encode SEAL cached tokens of a layer, one block of one head per group. `decode_rows` decodes `chunk` rows."""
    def kernel(side: str) -> str:
        stages = STAGES[side]
        return f"""
kernel void seal_{side}(
    device const half4* cache [[buffer(0)]], device const uint& first [[buffer(1)]], device uint* codes [[buffer(2)]],
    device half* scales [[buffer(3)]], device uchar* means [[buffer(4)]], constant float4* rotation [[buffer(5)]],
    constant float* level [[buffer(6)]], constant packed_uint3& p [[buffer(7)]],  // (heads, ring rows, packed rows per head)
    uint2 group [[threadgroup_position_in_grid]], uint row [[thread_index_in_threadgroup]]
) {{
    threadgroup float shared[{BLOCK}][128];
    threadgroup float peak[{BLOCK}];
    uint at = first + group.y * {BLOCK}u + row;
    float4 x[32];
    device const half4* src = cache + (group.x * p.y + at % p.y) * 32u;
    for (uint i = 0; i < 32u; ++i) x[i] = float4(src[i]);
    rotate_in(x, rotation);
    for (uint i = 0; i < 32u; ++i) for (uint j = 0; j < 4u; ++j) shared[row][4u * i + j] = x[i][j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean[8], top = 0.0f;
    for (uint i = 0; i < 8u; ++i) {{
        mean[i] = 0.0f;
        for (uint r = 0; r < {BLOCK}u; ++r) mean[i] += shared[r][row * 8u + i] / {float(BLOCK)}f;
        top = max(top, abs(mean[i]));
    }}
    peak[row] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = 0.0f;
    for (uint r = 0; r < {BLOCK}u; ++r) top = max(top, peak[r]);
    half unit = half(top / 7.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uchar* block = means + (group.x * p.z / {BLOCK}u + (first / {BLOCK}u + group.y)) * 68u;
    if (row == 0u) *(device half*)(block + 64) = unit;
    for (uint i = 0; i < 8u; i += 2u) {{
        uint2 u = unit > 0.0h ? uint2(clamp(round(float2(mean[i], mean[i + 1u]) / float(unit) + 8.0f), 0.0f, 15.0f)) : uint2(8u);
        block[row * 4u + i / 2u] = uchar(u.x | (u.y << 4));
        for (uint r = 0; r < {BLOCK}u; ++r) {{ shared[r][row * 8u + i] -= float(unit) * (float(u.x) - 8.0f); shared[r][row * 8u + i + 1u] -= float(unit) * (float(u.y) - 8.0f); }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 32u; ++i) x[i] = float4(shared[row][4u * i], shared[row][4u * i + 1u], shared[row][4u * i + 2u], shared[row][4u * i + 3u]);
    ulong out = ulong(group.x) * p.z + at;
    for (uint stage = 0; stage < {stages}u; ++stage) {{
        if (stage > 0u) rotate_in(x, rotation + 64);
        float sq = 0.0f;
        for (uint i = 0; i < 32u; ++i) sq += dot(x[i], x[i]);
        float inv = rsqrt(sq / 128.0f + 1e-20f);
        float cost[64], next[64];
        uint2 took[128];
        for (uint s = 0; s < 64u; ++s) cost[s] = s == {START_STATE}u ? 0.0f : 1e20f;
        for (uint t = 0; t < 128u; ++t) {{
            float z = x[t >> 2][t & 3u] * inv;
            uint2 bits = 0u;
            for (uint s = 0; s < 64u; ++s) {{
                uint2 from = uint2(s >> 1, (s >> 1) | 32u), window = reverse_bits((from << 1) | (s & 1u)) >> 25;
                float2 a = z - float2(level[window.x], level[window.y]), b = z - float2(level[window.x | 128u], level[window.y | 128u]);
                float2 c = float2(cost[from.x], cost[from.y]) + min(a * a, b * b);
                bool second = c.y < c.x;
                next[s] = second ? c.y : c.x;
                bits[s >> 5] |= uint(second) << (s & 31u);
            }}
            took[t] = bits;
            for (uint s = 0; s < 64u; ++s) cost[s] = next[s];
        }}
        uint s = 0;
        for (uint i = 1; i < 64u; ++i) if (cost[i] < cost[s]) s = i;
        uint words[8] = {{ 0 }};
        float4 y[32];
        float zu = 0.0f, uu = 0.0f;
        for (int t = 127; t >= 0; --t) {{
            uint before = (s >> 1) | (((took[t][s >> 5] >> (s & 31u)) & 1u) << 5), window = reverse_bits((before << 1) | (s & 1u)) >> 25;
            float value = x[t >> 2][t & 3], z = value * inv, a = z - level[window], b = z - level[window | 128u];
            uint pick = uint(b * b < a * a);
            float u = level[window | (pick << 7)];
            y[t >> 2][t & 3] = u;
            words[t >> 4] |= ((s & 1u) | (pick << 1)) << (2 * (t & 15));
            zu += value * u; uu += u * u;
            s = before;
        }}
        half scale = half(zu / uu);
        scales[out * {stages}u + stage] = scale;
        for (uint i = 0; i < 8u; ++i) codes[(out * {stages}u + stage) * 8u + i] = words[i];
        for (uint i = 0; i < 32u; ++i) x[i] -= float(scale) * y[i];
    }}
}}
"""
    constants = {"CHUNK": chunk, "SINK": SINK, "BLOCK": BLOCK, "KEY_STAGES": STAGES["k"], "VALUE_STAGES": STAGES["v"]}
    header = "".join(f"constant uint {name} = {value}u;\n" for name, value in constants.items())
    return MATRIX_PREAMBLE + header + _FWHT + kernel("k") + kernel("v") + """
static inline void add_stage(thread float4* x, device const uint* line, float scale, threadgroup const half* level) {
    uint planes = 0xC000u;  // the start state
    #pragma clang loop unroll(full)
    for (uint b = 0; b < 8u; ++b) {
        uint word = line[b], state = word & 0x55555555u;
        state = (state | (state >> 1)) & 0x33333333u; state = (state | (state >> 2)) & 0x0f0f0f0fu;
        state = (state | (state >> 4)) & 0x00ff00ffu; state = (state | (state >> 8)) & 0xffffu;
        planes |= state << 16;
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 16u; ++t) {
            const uint i = t / 4u, e = t % 4u;
            x[4u * b + i][e] += scale * level[((planes >> (10u + t)) & 127u) | (((word >> (2u * t + 1u)) & 1u) << 7)];
        }
        planes >>= 16;
    }
}
struct DecodeParams { uint heads, rows, chunk; };  // packed rows per head; the chunk to decode
kernel void decode_rows(
    device const uint* packed_keys [[buffer(0)]], device const uint* packed_values [[buffer(1)]],
    device const half4* k_sink [[buffer(2)]], device const half4* v_sink [[buffer(3)]],
    device const uint2& state [[buffer(4)]],  // (position of the first batch token, end of the packed rows)
    constant uchar* tables [[buffer(5)]], device half4* keys [[buffer(6)]], device half4* values [[buffer(7)]],
    constant DecodeParams& p [[buffer(8)]], uint2 at [[thread_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup half level[256];
    constant float4* rotation = (constant float4*)tables;
    for (uint i = lane; i < 256u; i += 32u) level[i] = half(((constant float*)(tables + 2048))[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = p.chunk * CHUNK + at.x;
    if (row >= state.y) return;
    const ulong out = (ulong(at.y) * CHUNK + at.x) * 32u;
    if (row < SINK) {  // these rows are stored exactly
        for (uint i = 0; i < 32u; ++i) { keys[out + i] = k_sink[(at.y * SINK + row) * 32u + i]; values[out + i] = v_sink[(at.y * SINK + row) * 32u + i]; }
        return;
    }
    const ulong total = ulong(p.heads) * p.rows, line = ulong(at.y) * p.rows + row, block = line / BLOCK * 68u;
    for (uint side = 0; side < 2u; ++side) {
        const uint stages = side == 0u ? KEY_STAGES : VALUE_STAGES;
        device const uint* codes = side == 0u ? packed_keys : packed_values;
        device const half* scales = (device const half*)(codes + total * stages * 8u);
        device const uchar* mean = (device const uchar*)(scales + total * stages) + block;
        float4 x[32];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32u; ++i) x[i] = 0.0f;
        for (uint stage = stages - 1u; stage > 0u; --stage) {
            add_stage(x, codes + (line * stages + stage) * 8u, scales[line * stages + stage], level);
            rotate_out(x, rotation + 64);
        }
        add_stage(x, codes + line * stages * 8u, scales[line * stages], level);
        const float unit = *(device const half*)(mean + 64);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32u; ++i) { uint n = *(device const ushort*)(mean + 2u * i); x[i] += unit * (float4(n & 15u, (n >> 4) & 15u, (n >> 8) & 15u, n >> 12) - 8.0f); }
        rotate_out(x, rotation);
        device half4* to = side == 0u ? keys : values;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32u; ++i) to[out + i] = half4(x[i]);
    }
}
"""


def packed_attention_name(tokens: int, view: str) -> str:
    return f"attention_packed_{view}_t{tokens}"


def _attention_source(name: str, tokens: int, arguments: str, params: str, group: str, before: str, loops: str, after: str) -> str:
    """The parts that the kernels below share: the running softmax sum of one block of query rows per SIMD group."""
    r, n_k = QUERY_ROWS, KEYS
    return MATRIX_PREAMBLE + f"""
constant float LOWEST = -1e30f;  // finite, because fast math does not define exp(-INFINITY)
kernel void {name}(
    device half* q [[buffer(0)]], device half* k_cache [[buffer(1)]], device half* v_cache [[buffer(2)]],
    device const uint2& state [[buffer(3)]],  // (position of the first batch token, end of the packed rows)
    {arguments}
    constant packed_uint4& p [[buffer({params})]],  // (query heads, query heads per kv head, rows of the cache, chunk)
    {group} [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint base = state.x, last = base + {tokens - 1}u, first = group.x * p.y * {tokens}u + group.y * {r}u;
{before}
    threadgroup float logits[{r} * {n_k}];
    threadgroup half weights[{r} * {n_k}];
    threadgroup float scale[{r}];
    using Q = tensor<device half, extents<int, 128, {r}>, tensor_inline>;
    using C = tensor<device half, extents<int, 128, {n_k}>, tensor_inline>;
    using W = tensor<threadgroup half, extents<int, {n_k}, {r}>, tensor_inline>;
    constexpr auto score_desc = matmul2d_descriptor({r}, {n_k}, 128, false, true);
    constexpr auto mix_desc = matmul2d_descriptor({r}, 128, {n_k}, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_desc, execution_simdgroup> score;
    matmul2d<mix_desc, execution_simdgroup> mix;
    auto sum = mix.get_destination_cooperative_tensor<W, C, float>();
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < sum.get_capacity(); ++j) sum[j] = 0.0f;
    float top = LOWEST, total = 0.0f;
{loops}
{after}
}}
"""


def _add_keys(tokens: int, begin: str, end: str, visible: str, tree: bool) -> str:
    """Loop over cached rows [begin, end) and fold them into the running softmax."""
    r, n_k = QUERY_ROWS, KEYS
    body = f"""
        {{
            Q queries(q + first * 128u, extents<int, 128, {r}>()); auto scores = score.get_destination_cooperative_tensor<Q, C, float>();
            score.run(queries, keys, scores);
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < scores.get_capacity(); ++j) if (scores.is_valid_element(j)) {{
                auto at = scores.get_multidimensional_index(j);
                logits[at[1] * {n_k} + at[0]] = scores[j] * {128 ** -0.5!r}f;
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            {{
                threadgroup const float* line = logits + lane * {n_k}u;
                threadgroup half4* weight = (threadgroup half4*)(weights + lane * {n_k}u);
                const uint token = (first + lane) % {tokens}u;
                {"const uint depth = depths[token];" if tree else ""}
                float4 w[{n_k // 4}];
                float4 best = top;
                for (uint j = 0; j < {n_k // 4}u; ++j) {{
                    for (uint e = 0; e < 4u; ++e) {{ uint at = key + 4u * j + e; w[j][e] = ({visible}) ? line[4u * j + e] : LOWEST; }}
                    best = max(best, w[j]);
                }}
                float new_top = max(max(best.x, best.y), max(best.z, best.w)), keep = exp(top - new_top);
                float4 add = 0.0f;
                for (uint j = 0; j < {n_k // 4}u; ++j) {{ w[j] = exp(w[j] - new_top); add += w[j]; weight[j] = half4(w[j]); }}
                top = new_top;
                total = total * keep + add.x + add.y + add.z + add.w;
                scale[lane] = keep;
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < sum.get_capacity(); ++j) if (sum.is_valid_element(j)) sum[j] *= scale[sum.get_multidimensional_index(j)[1]];
            W mixed(weights, extents<int, {n_k}, {r}>()); mix.run(mixed, values, sum); simdgroup_barrier(mem_flags::mem_threadgroup);
        }}"""
    return f"""
    for (uint key = {begin}; key < {end}; key += {n_k}u) {{
        ulong slot = (ulong(group.x) * p.z + key % p.z) * 128u;
        C keys(k_cache + slot, extents<int, 128, {n_k}>()), values(v_cache + slot, extents<int, 128, {n_k}>());{body}
    }}"""


def _merge(row: str) -> str:
    """Add the sums stored at `row` to the running ones."""
    return f"""
        {{
            const float2 part = stats[{row} + lane];
            const float new_top = max(top, part.x), keep = exp(top - new_top), add = exp(part.x - new_top);
            top = new_top; total = total * keep + part.y * add;
            scale[lane] = keep; logits[lane] = add;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < sum.get_capacity(); ++j) if (sum.is_valid_element(j)) {{
                auto at = sum.get_multidimensional_index(j);
                sum[j] = sum[j] * scale[at[1]] + parts[({row} + at[1]) * 128u + at[0]] * logits[at[1]];
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}"""


def synthesize_attention_part(tokens: int, segments: int, chunk: int) -> str:
    """Add one segment of a decoded chunk to the sums of its group: weighted values, and for each query row the largest score
    and the total weight relative to it. A SIMD group mostly waits for its own products, so the segments run side by side."""
    write = f"""
    stats[row + lane] = float2(top, total);
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < sum.get_capacity(); ++j) if (sum.is_valid_element(j)) {{
        auto at = sum.get_multidimensional_index(j);
        parts[(row + at[1]) * 128u + at[0]] = sum[j];
    }}"""
    return _attention_source(
        "attention_part", tokens, "device float* parts [[buffer(4)]], device float2* stats [[buffer(5)]],", "6", "uint3 group", f"""
    const uint steps = state.y > p.w * {chunk}u ? (min(state.y - p.w * {chunk}u, {chunk}u) + {KEYS - 1}u) / {KEYS}u : 0u;
    const uint begin = steps * group.z / {segments}u * {KEYS}u, end = steps * (group.z + 1u) / {segments}u * {KEYS}u;
    if (p.w > 0u && begin == end) return;
    const uint row = group.z * p.x * {tokens}u + first;""",
        f"    if (p.w > 0u) {{{_merge('row')}\n    }}" + _add_keys(tokens, "begin", "end", "true", False), write)


def synthesize_packed_attention(tokens: int, view: str, segments: int) -> str:
    """Attention over the packed rows, already summed in `segments` parts, and the exact ring for the rest."""
    r, tree = QUERY_ROWS, view == "tree"
    finish = f"""
    scale[lane] = 1.0f / total;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < sum.get_capacity(); ++j) if (sum.is_valid_element(j)) {{
        auto at = sum.get_multidimensional_index(j);
        uint row = first + at[1], head = row / {tokens}u;
        if (head < p.x) out[((row % {tokens}u) * p.x + head) * 128u + at[0]] = sum[j] * scale[at[1]];
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);"""
    extra = " device const uint* ancestors [[buffer(7)]], device const uint* depths [[buffer(8)]]," if tree else ""
    return _attention_source(
        packed_attention_name(tokens, view), tokens,
        "device const float* parts [[buffer(4)]], device const float2* stats [[buffer(5)]], device float* out [[buffer(6)]]," + extra, "9" if tree else "7", "uint2 group", "", f"""
    for (uint segment = 0; state.y > 0u && segment < {segments}u; ++segment) {{
        const uint row = segment * p.x * {tokens}u + first;{_merge('row')}
    }}""" + _add_keys(tokens, "state.y", "last + 1u", VISIBLE[view].replace("p.w", "p.z"), tree), finish)


def pack_layout(rows: int, heads: int, side: str) -> Tuple[int, int, int, int]:
    """(codes offset, scales offset, means offset, total bytes) of one side in its single buffer."""
    size = side_bytes(rows, heads, side)
    return 0, size["codes"], size["codes"] + size["scales"], sum(size.values())
