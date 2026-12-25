"""Metal kernels that process a batch of prompt tokens at once.

A prompt chunk holds T tokens. The packed GEMM decodes each weight tile once into threadgroup memory and
multiplies it with every token of the chunk, so the decode cost is shared. The products run on Metal 4 cooperative
matrices (`matmul2d`), which use the matrix units of M5 GPUs and fall back to the shader cores elsewhere.
Activations are row-major (token, feature). The residual stream is float32 and everything between is half.
"""

from __future__ import annotations

from dataclasses import dataclass

from water.codecs.emit import CODEC_SPECS, _emit_scalar_sub_lines, _emit_trellis_sub_lines, half_tile_stride, packed_word_offset
from water.targets.metal_synth import PREAMBLE

MATRIX_PREAMBLE = PREAMBLE + """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""
TILE_ROWS = 64  # rows of one decoded tile: four 16-row half tiles
TILE_COLS = 128


@dataclass(frozen=True)
class GemmShape:
    """Launch shape of the prefill GEMM. The caller picks it from measurements on its device."""

    simdgroups: int  # SIMD groups per threadgroup, a multiple of the four that decode one tile
    tokens: int  # tokens per SIMD group, a multiple of 16

    @property
    def group_tokens(self) -> int:
        return self.simdgroups * self.tokens


def gemm_name(rate: float, residual: bool) -> str:
    return f"gemm_{CODEC_SPECS[rate].tag}" + ("_res" if residual else "")


def synthesize_gemm(rate: float, shape: GemmShape) -> str:
    """Half Y[t] = row_scale * (decode(W) @ X[t]) for T tokens; the `_res` kernel adds it to a float Y instead.

    Threadgroup (i, j) owns `group_tokens` tokens and TILE_ROWS rows. Its SIMD groups decode one half tile each,
    `simdgroups / 4` tiles per step, and then multiply their own tokens with all of those tiles.
    """
    if shape.simdgroups % 4 or shape.tokens % 16:
        raise ValueError(f"{shape}: SIMD groups come in fours and tokens in sixteens")
    spec, n_tiles = CODEC_SPECS[rate], shape.simdgroups // 4
    bits, is_lut = spec.bits_per_pair, spec.codec == "trellis2d"
    loads = "\n".join(f"        uint32_t w_{i} = tile[{packed_word_offset(rate, i, 'lane')}];" for i in range(bits))
    steps = []
    for sub in range(8):
        body = (_emit_trellis_sub_lines("w", bits, spec.n_states, sub, "prev", "a") if is_lut
                else _emit_scalar_sub_lines("w", bits, sub, "a"))
        steps.append("\n".join(["        {"] + body + [
            f"            row0[{8 * sub}] = as_type<half2>(a0); row0[{8 * sub + 4}] = as_type<half2>(a2);",
            f"            row1[{8 * sub}] = as_type<half2>(a1); row1[{8 * sub + 4}] = as_type<half2>(a3);",
            "        }",
        ]))
    cb = "    constant uint32_t* s_cb [[buffer(1)]],"
    out = []
    for residual in (False, True):
        y_type = "float" if residual else "half"
        out.append(f"""
kernel void {gemm_name(rate, residual)}(
    device const uint32_t* W [[buffer(0)]],
{cb}
    device half* X [[buffer(2)]], device const float* row_scale [[buffer(3)]], device {y_type}* Y [[buffer(4)]],
    constant packed_uint3& p [[buffer(5)]],  // (rows, 128-column tiles, tokens)
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup half weights[{n_tiles}][{TILE_ROWS * TILE_COLS}];
    constexpr auto desc = matmul2d_descriptor({shape.tokens}, {TILE_ROWS}, {TILE_COLS}, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> product;
    using A = tensor<device half, extents<int, {TILE_COLS}, {shape.tokens}>, tensor_inline>;
    using B = tensor<threadgroup half, extents<int, {TILE_COLS}, {TILE_ROWS}>, tensor_inline>;
    auto acc = product.get_destination_cooperative_tensor<A, B, {y_type}>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;

    uint first_token = group.x * {shape.group_tokens}u + sg * {shape.tokens}u;
    uint half_tile = sg & 3u, ht = group.y * 4u + half_tile, slot = sg >> 2;
    bool has_rows = ht * 16u < p.x, has_tokens = first_token < p.z;
    device const uint32_t* strip = W + (ht >> 1) * p.y * {64 * bits}u + (ht & 1u) * {half_tile_stride(rate)}u;
    threadgroup half2* row0 = (threadgroup half2*)(weights[slot] + (half_tile * 16u + (lane >> 2)) * {TILE_COLS}u) + (lane & 3u);
    threadgroup half2* row1 = row0 + 8 * {TILE_COLS // 2};
    array<int, 2> stride = {{1, int(p.y) * {TILE_COLS}}};
    for (uint k = 0; k < p.y; k += {n_tiles}u) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_rows && k + slot < p.y) {{
        device const uint32_t* tile = strip + (k + slot) * {64 * bits}u;
{loads}
        {"uint32_t prev = 0u;" if is_lut else ""}
{chr(10).join(steps)}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_tokens) for (uint s = 0; s < {n_tiles}u && k + s < p.y; ++s) {{
            A x(X + first_token * p.y * {TILE_COLS}u + (k + s) * {TILE_COLS}u, extents<int, {TILE_COLS}, {shape.tokens}>(), stride);
            B w(weights[s], extents<int, {TILE_COLS}, {TILE_ROWS}>());
            product.run(x, w, acc);
        }}
    }}
    if (!has_tokens) return;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {{
        if (!acc.is_valid_element(i)) continue;
        auto at = acc.get_multidimensional_index(i);
        uint row = group.y * {TILE_ROWS}u + at[0], token = first_token + at[1];
        if (row < p.x && token < p.z) Y[token * p.x + row] {"+=" if residual else "="} {y_type}(float(acc[i]) * row_scale[row]);
    }}
}}
""")
    return MATRIX_PREAMBLE + "".join(out)


ATTENTION_TOKENS = 32  # one lane per query row
KEY_BLOCK = 64  # the cache must be allocated in whole blocks


def synthesize_prefill(head_dim: int) -> str:
    """The kernels around the packed layers, for a chunk of T prompt tokens starting at `state.pos`."""
    if head_dim % 16:
        raise NotImplementedError(f"head_dim {head_dim}: the matrix units need a multiple of 16")
    d, t, n_k = head_dim, ATTENTION_TOKENS, KEY_BLOCK
    return MATRIX_PREAMBLE + f"""
struct State {{ uint pos; uint token; }};
constant float LOWEST = -1e30f;  // finite, because fast math does not define exp(-INFINITY)

kernel void embed_tokens(
    device const bfloat* table [[buffer(0)]], device const State& st [[buffer(1)]],
    device const uint* prompt [[buffer(2)]], device float* h [[buffer(3)]], constant uint& width [[buffer(4)]],
    uint2 i [[thread_position_in_grid]]
) {{ if (i.x < width) h[i.y * width + i.x] = float(table[ulong(prompt[st.pos + i.y]) * width + i.x]); }}

// One group per (head, token), one thread per rotation pair. q is written as (head, token, d).
kernel void rope_kv_batch(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]], device const half* v [[buffer(2)]],
    device const float* cos_t [[buffer(3)]], device const float* sin_t [[buffer(4)]], device const State& st [[buffer(5)]],
    device half* q_out [[buffer(6)]], device bfloat* k_cache [[buffer(7)]], device bfloat* v_cache [[buffer(8)]],
    constant uint4& p [[buffer(9)]],  // (query heads, kv heads, cache capacity, tokens)
    uint2 group [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]
) {{
    const uint half_d = {d // 2}u;
    uint head = group.x, token = group.y, at = st.pos + token;
    float c = cos_t[at * half_d + i], s = sin_t[at * half_d + i];
    device const half* src = q + (token * p.x + head) * {d}u;
    if (head < p.x) {{
        float a = src[i], b = src[i + half_d];
        uint o = (head * p.w + token) * {d}u + i;
        q_out[o] = half(a * c - b * s); q_out[o + half_d] = half(b * c + a * s);
        return;
    }}
    head -= p.x;
    bool is_key = head < p.y;
    if (!is_key) head -= p.y;
    src = (is_key ? k : v) + (token * p.y + head) * {d}u;
    float a = src[i], b = src[i + half_d];
    uint o = (head * p.z + at) * {d}u + i;
    if (is_key) {{ k_cache[o] = bfloat(a * c - b * s); k_cache[o + half_d] = bfloat(b * c + a * s); }}
    else {{ v_cache[o] = bfloat(a); v_cache[o + half_d] = bfloat(b); }}
}}

// Causal softmax attention. One SIMD group owns {t} tokens of one head; lane r keeps the running softmax of row r.
// Queries and softmax weights are half: float32 operands run at less than half the speed on the M5 matrix units.
kernel void attention_batch(
    device half* q [[buffer(0)]], device bfloat* k_cache [[buffer(1)]], device bfloat* v_cache [[buffer(2)]],
    device const State& st [[buffer(3)]], device float* out [[buffer(4)]],
    constant uint4& p [[buffer(5)]],  // (query heads, query heads per kv head, capacity, tokens)
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float logits[{t} * {n_k}];
    threadgroup half weights[{t} * {n_k}];
    threadgroup float scale[{t}];
    using Q = tensor<device half, extents<int, {d}, {t}>, tensor_inline>;
    using C = tensor<device bfloat, extents<int, {d}, {n_k}>, tensor_inline>;
    using W = tensor<threadgroup half, extents<int, {n_k}, {t}>, tensor_inline>;
    constexpr auto score_desc = matmul2d_descriptor({t}, {n_k}, {d}, false, true);
    constexpr auto value_desc = matmul2d_descriptor({t}, {d}, {n_k}, false, false, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_desc, execution_simdgroup> score;
    matmul2d<value_desc, execution_simdgroup> mix;
    auto scores = score.get_destination_cooperative_tensor<Q, C, float>();
    auto acc = mix.get_destination_cooperative_tensor<W, C, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint head = group.x, first = group.y * {t}u, last = st.pos + first + lane;
    size_t cache = size_t(head / p.y) * p.z * {d}u;
    Q queries(q + (head * p.w + first) * {d}u, extents<int, {d}, {t}>());
    W mixed(weights, extents<int, {n_k}, {t}>());
    float top = LOWEST, sum = 0.0f;
    for (uint key = 0; key < st.pos + first + {t}u; key += {n_k}u) {{
        C keys(k_cache + cache + key * {d}u, extents<int, {d}, {n_k}>());
        C values(v_cache + cache + key * {d}u, extents<int, {d}, {n_k}>());
        score.run(queries, keys, scores);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < scores.get_capacity(); ++i) if (scores.is_valid_element(i)) {{
            auto at = scores.get_multidimensional_index(i);
            logits[at[1] * {n_k} + at[0]] = scores[i] * {d ** -0.5!r}f;
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float4* row = (threadgroup const float4*)(logits + lane * {n_k}u);
        threadgroup half4* weight = (threadgroup half4*)(weights + lane * {n_k}u);
        float4 w[{n_k // 4}];
        float4 best = top;
        for (uint i = 0; i < {n_k // 4}u; ++i) {{
            w[i] = select(row[i], float4(LOWEST), key + 4u * i + uint4(0, 1, 2, 3) > last);
            best = max(best, w[i]);
        }}
        float new_top = max(max(best.x, best.y), max(best.z, best.w)), keep = exp(top - new_top);
        float4 add = 0.0f;
        for (uint i = 0; i < {n_k // 4}u; ++i) {{ w[i] = exp(w[i] - new_top); add += w[i]; weight[i] = half4(w[i]); }}
        top = new_top;
        sum = sum * keep + add.x + add.y + add.z + add.w;
        scale[lane] = keep;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] *= scale[acc.get_multidimensional_index(i)[1]];
        mix.run(mixed, values, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
    scale[lane] = 1.0f / sum;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {{
        auto at = acc.get_multidimensional_index(i);
        out[((first + at[1]) * p.x + head) * {d}u + at[0]] = acc[i] * scale[at[1]];
    }}
}}

// The down projection's input for layers kept in BF16.
kernel void silu_mul_batch(
    device const half* g [[buffer(0)]], device const half* u [[buffer(1)]], device float* out [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {{ float gate = g[i]; out[i] = (gate / (1.0f + exp(-gate))) * float(u[i]); }}

// An unquantized BF16 projection of 32 tokens onto 64 rows, added to Y in place.
kernel void dense_add_batch(
    device bfloat* W [[buffer(0)]], device float* X [[buffer(1)]], device float* Y [[buffer(2)]],
    constant packed_uint3& p [[buffer(3)]],  // (rows, columns, tokens)
    uint2 group [[threadgroup_position_in_grid]]
) {{
    constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true);
    matmul2d<desc, execution_simdgroup> product;
    auto w = tensor<device bfloat, dextents<int, 2>, tensor_inline>(W, dextents<int, 2>(p.y, p.x));
    auto x = tensor<device float, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(p.y, p.z));
    auto xs = x.slice(0, group.x * 32u);
    auto ws = w.slice(0, group.y * 64u);
    auto acc = product.get_destination_cooperative_tensor<decltype(xs), decltype(ws), float>();
    product.run(xs, ws, acc);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {{
        auto at = acc.get_multidimensional_index(i);
        uint row = group.y * 64u + at[0], token = group.x * 32u + at[1];
        if (row < p.x && token < p.z) Y[token * p.x + row] += acc[i];
    }}
}}

kernel void advance_state(device State& st [[buffer(0)]], constant uint& tokens [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {{ if (i == 0u) st.pos += tokens; }}
"""
