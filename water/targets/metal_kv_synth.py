"""K4V2 on Apple GPUs: the packed key/value cache of the full-attention layers.

Same codec as `water/serving/quant_kv.py`: blocks of 16 tokens, a 128-point RHT, a block mean in 4 bits per element, and
64-state trellis stages of 2 bits per element with one scale per row. Keys have two stages, values one. One thing
differs. The first stage codes the residual in the basis of the mean, which is already mixed, so mean and first stage
form one operand and a key costs two products instead of three.

A packed row decodes straight into the registers of the matrix units, like the weights in `metal_narrow_synth.py`.
Queries are rotated once, and values are summed in the rotated basis and rotated back at the end.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from water.rht import get_rht_signs
from water.targets.metal_muse_synth import QUERY_ROWS, VISIBLE
from water.targets.metal_narrow_synth import operand_element
from water.targets.metal_prefill_synth import KEY_BLOCK, MATRIX_PREAMBLE

BLOCK = 16  # tokens per mean
SEAL = 128  # tokens per run of the encoder
SINK = 128  # first tokens, which stay exact
PACKED_KEYS = 32  # packed keys decoded at a time
STAGES = {"k": 2, "v": 1}
MASKS = (5442, 5441, 5380, 1044, 5184, 1348)  # `water/bitplane.py`: planes and levels of the 2-bit stage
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


_FWHT = """
static inline void fwht128(thread float4* x) {
    for (uint i = 0; i < 32u; ++i) { float4 v = float4(x[i].xy + x[i].zw, x[i].xy - x[i].zw); x[i] = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w); }
    for (uint h = 1; h < 32u; h <<= 1) for (uint i = 0; i < 32u; ++i) if (!(i & h)) { float4 a = x[i], b = x[i | h]; x[i] = a + b; x[i | h] = a - b; }
}
// H s1 H s0 x, orthonormal. The inverse swaps the two diagonals and applies them last.
static inline void rotate_in(thread float4* x, constant float4* s) {
    for (uint i = 0; i < 32u; ++i) x[i] *= s[i];
    fwht128(x);
    for (uint i = 0; i < 32u; ++i) x[i] *= s[32u + i] / 128.0f;
    fwht128(x);
}
static inline void rotate_out(thread float4* x, constant float4* s) {
    fwht128(x);
    for (uint i = 0; i < 32u; ++i) x[i] *= s[32u + i] / 128.0f;
    fwht128(x);
    for (uint i = 0; i < 32u; ++i) x[i] *= s[i];
}
"""


def synthesize_seal() -> str:
    """Encode SEAL cached tokens of one side of a layer. A group holds one block of one head, one thread per token."""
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
    return MATRIX_PREAMBLE + _FWHT + kernel("k") + kernel("v") + """
// Query heads in the bases of the mean and of the second stage. One SIMD group per eight heads would save nothing: this is
// a small part of a step, so one thread rotates one head.
kernel void rotate_queries(
    device const half4* q [[buffer(0)]], device half4* first [[buffer(1)]], device half4* second [[buffer(2)]],
    constant float4* rotation [[buffer(3)]], uint row [[thread_position_in_grid]]
) {
    float4 x[32];
    for (uint i = 0; i < 32u; ++i) x[i] = float4(q[row * 32u + i]);
    rotate_in(x, rotation);
    for (uint i = 0; i < 32u; ++i) first[row * 32u + i] = half4(x[i]);
    rotate_in(x, rotation + 64);
    for (uint i = 0; i < 32u; ++i) second[row * 32u + i] = half4(x[i]);
}
"""


def _operand(name: str, stage: int, stages: int, mean: bool) -> str:
    """Fill cooperative tensor `name` with PACKED_KEYS decoded rows of one stage."""
    fill = []
    for g in range(PACKED_KEYS // 8):
        at = operand_element("b", g, PACKED_KEYS, 128, transposed=name[0] == "k")
        fill.append(f"""        {{
            const uint key_row = home_row + {8 * g}u;
            device const uint* line = codes_{name[0]} + ((packed + key_row) * {stages}u + {stage}u) * 8u;
            const half scale = scales_{name[0]}[(packed + key_row) * {stages}u + {stage}u];
            {f'device const uchar* block = means_{name[0]} + (mean_base + (key + key_row) / {BLOCK}u) * 68u; const half unit = *(device const half*)(block + 64);' if mean else ''}
            uint planes = 0xC000u;  // the start state
            #pragma clang loop unroll(full)
            for (ushort b = 0; b < 8; ++b) {{
                uint word = line[b], state = word & 0x55555555u;
                state = (state | (state >> 1)) & 0x33333333u; state = (state | (state >> 2)) & 0x0f0f0f0fu;
                state = (state | (state >> 4)) & 0x00ff00ffu; state = (state | (state >> 8)) & 0xffffu;
                planes |= state << 16;
                {f'uint nibbles = *(device const ushort*)(block + b * 8u + home_col / 2u);' if mean else ''}
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j) {{
                    uint t = home_col + j;
                    half value = level[((planes >> (10u + t)) & 127u) | (((word >> (2u * t + 1u)) & 1u) << 7)] * scale;
                    {name}[{at} + j] = value{' + unit * (half((nibbles >> (4u * j)) & 15u) - 8.0h)' if mean else ''};
                }}
                planes >>= 16;
            }}
        }}""")
    return "\n".join(fill)


def packed_attention_name(tokens: int, view: str) -> str:
    return f"attention_packed_{view}_t{tokens}"


def synthesize_packed_attention(tokens: int, view: str, products: int) -> str:
    """Attention over an exact sink, packed rows [SINK, state.y) and an exact ring for the rest.

    One SIMD group serves `products` blocks of 32 query rows, so they share the decode of each packed key.
    """
    r, n_k, n_p, seen, tree = QUERY_ROWS, KEY_BLOCK, PACKED_KEYS, VISIBLE[view], view == "tree"
    slots = 14 if tree else 12
    each = range(products)

    def softmax(count: int, i: int, visible: str) -> str:
        """Fold `count` new scores of query block i into its running softmax; leaves the weights in `weights`."""
        return f"""
            {{
            threadgroup const float* line = logits + lane * {count}u;
            threadgroup half4* weight = (threadgroup half4*)(weights + lane * {count}u);
            const uint token = (first + {i * r}u + lane) % {tokens}u;
            {"const uint depth = depths[token];" if tree else ""}
            float4 w[{count // 4}];
            float4 best = top[{i}];
            for (uint j = 0; j < {count // 4}u; ++j) {{
                for (uint e = 0; e < 4u; ++e) {{ uint at = key + 4u * j + e; w[j][e] = ({visible}) ? line[4u * j + e] : LOWEST; }}
                best = max(best, w[j]);
            }}
            float new_top = max(max(best.x, best.y), max(best.z, best.w)), keep = exp(top[{i}] - new_top);
            float4 add = 0.0f;
            for (uint j = 0; j < {count // 4}u; ++j) {{ w[j] = exp(w[j] - new_top); add += w[j]; weight[j] = half4(w[j]); }}
            top[{i}] = new_top;
            sum[{i}] = sum[{i}] * keep + add.x + add.y + add.z + add.w;
            scale[lane] = keep;
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < exact{i}.get_capacity(); ++j) if (exact{i}.is_valid_element(j)) {{
                float keep = scale[exact{i}.get_multidimensional_index(j)[1]];
                exact{i}[j] *= keep; rotated{i}[j] *= keep;
            }}"""

    def store_scores(count: int, value: str) -> str:
        return f"""
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < scores.get_capacity(); ++j) if (scores.is_valid_element(j)) {{
                auto at = scores.get_multidimensional_index(j);
                logits[at[1] * {count} + at[0]] = {value} * {128 ** -0.5!r}f;
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);"""

    def exact_keys(begin: str, end: str, rows: str, k: str, v: str) -> str:
        body = "".join(f"""
            {{ Q queries(q + (first + {i * r}u) * 128u, extents<int, 128, {r}>()); auto scores = score.get_destination_cooperative_tensor<Q, C, float>();
            score.run(queries, keys, scores);{store_scores(n_k, "scores[j]")}{softmax(n_k, i, seen)}
            W mixed(weights, extents<int, {n_k}, {r}>()); mix.run(mixed, values, exact{i}); simdgroup_barrier(mem_flags::mem_threadgroup); }}""" for i in each)
        return f"""
    for (uint key = {begin}; key < {end}; key += {n_k}u) {{
            ulong slot = (ulong(group.x) * {rows} + key % {rows}) * 128u;
            C keys({k} + slot, extents<int, 128, {n_k}>()), values({v} + slot, extents<int, 128, {n_k}>());{body}
    }}"""

    score_packed = "".join(f"""
            {{ Q queries(q1 + (first + {i * r}u) * 128u, extents<int, 128, {r}>()); Q more(q2 + (first + {i * r}u) * 128u, extents<int, 128, {r}>());
            packed_score.run(queries, k_first, part{i}); packed_score.run(more, k_second, part{i}); }}""" for i in each)
    mix_packed = "".join(f"""
            {{ auto scores = part{i};{store_scores(n_p, "scores[j]")}{softmax(n_p, i, "true")}
            WP mixed(weights, extents<int, {n_p}, {r}>()); packed_mix.run(mixed, v_first, rotated{i}); simdgroup_barrier(mem_flags::mem_threadgroup); }}""" for i in each)
    finish = "".join(f"""
    {{
        threadgroup float* rows = logits;  // reused: rows of the rotated sums, 16 at a time
        float inverse = 1.0f / sum[{i}];
        for (uint half_block = 0; half_block < 2u; ++half_block) {{
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < rotated{i}.get_capacity(); ++j) if (rotated{i}.is_valid_element(j)) {{
                auto at = rotated{i}.get_multidimensional_index(j);
                if (uint(at[1]) / 16u == half_block) rows[(at[1] % 16) * 128 + at[0]] = rotated{i}[j];
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 16u && state.y > {SINK}u) {{
                float4 x[32];
                for (uint j = 0; j < 32u; ++j) x[j] = ((threadgroup float4*)rows)[lane * 32u + j];
                rotate_out(x, rotation);
                for (uint j = 0; j < 32u; ++j) ((threadgroup float4*)rows)[lane * 32u + j] = x[j];
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < exact{i}.get_capacity(); ++j) if (exact{i}.is_valid_element(j)) {{
                auto at = exact{i}.get_multidimensional_index(j);
                if (uint(at[1]) / 16u == half_block) exact{i}[j] += rows[(at[1] % 16) * 128 + at[0]];
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
        scale[lane] = inverse;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < exact{i}.get_capacity(); ++j) if (exact{i}.is_valid_element(j)) {{
            auto at = exact{i}.get_multidimensional_index(j);
            uint row = first + {i * r}u + at[1], head = row / {tokens}u;
            if (head < p.x) out[((row % {tokens}u) * p.x + head) * 128u + at[0]] = exact{i}[j] * scale[at[1]];
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}""" for i in each)
    declare = "\n".join(f"    auto exact{i} = mix.get_destination_cooperative_tensor<W, C, float>(); auto rotated{i} = mix.get_destination_cooperative_tensor<W, C, float>();"
                        for i in each)
    zero = " ".join(f"exact{i}[j] = 0.0f; rotated{i}[j] = 0.0f;" for i in each)
    parts = " ".join(f"auto part{i} = packed_score.get_destination_cooperative_tensor<Q, decltype(k_first), float>();" for i in each)
    zero_parts = " ".join(f"part{i}[j] = 0.0f;" for i in each)
    return MATRIX_PREAMBLE + _FWHT + f"""
constant float LOWEST = -1e30f;  // finite, because fast math does not define exp(-INFINITY)

kernel void {packed_attention_name(tokens, view)}(
    device half* q [[buffer(0)]], device half* q1 [[buffer(1)]], device half* q2 [[buffer(2)]],
    device half* k_cache [[buffer(3)]], device half* v_cache [[buffer(4)]],
    device half* k_sink [[buffer(5)]], device half* v_sink [[buffer(6)]],
    device const uint* packed_keys [[buffer(7)]], device const uint* packed_values [[buffer(8)]],
    device const uint2& state [[buffer(9)]],  // (position of the first batch token, end of the packed rows)
    constant uchar* tables [[buffer(10)]], device float* out [[buffer(11)]],
    {"device const uint* ancestors [[buffer(12)]], device const uint* depths [[buffer(13)]]," if tree else ""}
    constant packed_uint4& p [[buffer({slots})]],  // (query heads, query heads per kv head, ring rows, packed rows per head)
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float logits[{r} * {n_k}];
    threadgroup half weights[{r} * {n_k}];
    threadgroup float scale[{r}];
    threadgroup half level[256];
    constant float4* rotation = (constant float4*)tables;
    for (uint i = lane; i < 256u; i += 32u) level[i] = half(((constant float*)(tables + 2048))[i]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    using Q = tensor<device half, extents<int, 128, {r}>, tensor_inline>;
    using C = tensor<device half, extents<int, 128, {n_k}>, tensor_inline>;
    using W = tensor<threadgroup half, extents<int, {n_k}, {r}>, tensor_inline>;
    using WP = tensor<threadgroup half, extents<int, {n_p}, {r}>, tensor_inline>;
    constexpr auto score_desc = matmul2d_descriptor({r}, {n_k}, 128, false, true);
    constexpr auto mix_desc = matmul2d_descriptor({r}, 128, {n_k}, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto packed_score_desc = matmul2d_descriptor({r}, {n_p}, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto packed_mix_desc = matmul2d_descriptor({r}, 128, {n_p}, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_desc, execution_simdgroup> score;
    matmul2d<mix_desc, execution_simdgroup> mix;
    matmul2d<packed_score_desc, execution_simdgroup> packed_score;
    matmul2d<packed_mix_desc, execution_simdgroup> packed_mix;
{declare}
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < exact0.get_capacity(); ++j) {{ {zero} }}
    const uint base = state.x, last = base + {tokens - 1}u, first = group.x * p.y * {tokens}u + group.y * {products * r}u;
    float top[{products}], sum[{products}];
    for (uint i = 0; i < {products}u; ++i) {{ top[i] = LOWEST; sum[i] = 0.0f; }}
    if (state.y > 0u) {{{exact_keys("0u", f"{SINK}u", f"{SINK}u", "k_sink", "v_sink")}
    ulong heads = ulong(group.x) * p.w;
    device const uint* codes_k = packed_keys; device const half* scales_k = (device const half*)(codes_k + 2ul * p.w * {STAGES["k"] * 8}u);
    device const uchar* means_k = (device const uchar*)(scales_k + 2ul * p.w * {STAGES["k"]}u);
    device const uint* codes_v = packed_values; device const half* scales_v = (device const half*)(codes_v + 2ul * p.w * {STAGES["v"] * 8}u);
    device const uchar* means_v = (device const uchar*)(scales_v + 2ul * p.w * {STAGES["v"]}u);
    const uint mean_base = group.x * (p.w / {BLOCK}u);
    for (uint key = {SINK}u; key < state.y; key += {n_p}u) {{
        ulong packed = heads + key;
        auto k_first = packed_score.get_right_input_cooperative_tensor<half, half, float>();
        auto k_second = packed_score.get_right_input_cooperative_tensor<half, half, float>();
        auto v_first = packed_mix.get_right_input_cooperative_tensor<half, half, float>();
        auto home = k_first.get_multidimensional_index(ushort(0));
        const uint home_col = home[0], home_row = home[1];
{_operand("k_first", 0, STAGES["k"], True)}
{_operand("k_second", 1, STAGES["k"], False)}
        {parts}
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < part0.get_capacity(); ++j) {{ {zero_parts} }}{score_packed}
{_operand("v_first", 0, STAGES["v"], True)}{mix_packed}
    }}
    }}
    const uint exact_from = state.y;{exact_keys("exact_from", "last + 1u", "p.z", "k_cache", "v_cache").replace("p.w > base", "p.z > base")}
{finish}
}}
"""


def pack_layout(rows: int, heads: int, side: str) -> Tuple[int, int, int, int]:
    """(codes offset, scales offset, means offset, total bytes) of one side in its single buffer."""
    size = side_bytes(rows, heads, side)
    return 0, size["codes"], size["codes"] + size["scales"], sum(size.values())
