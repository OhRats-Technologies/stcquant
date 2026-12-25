"""Metal kernels around the packed layers of Muse Glimmer, for a batch of T tokens.

The residual stream is float32 (token, width) and everything between two norms is half. The host writes the position data
of each batch: `Batch` holds the cache position of its first token, and rope tables hold one row per token.
"""

from __future__ import annotations

from water.targets.metal_prefill_synth import KEY_BLOCK, MATRIX_PREAMBLE

QUERY_ROWS = 32  # one lane per query row


def synthesize_blocks(head_dim: int) -> str:
    """Norm factors, normalized residual adds, head preparation, capture and argmax."""
    if head_dim != 128:
        raise NotImplementedError(f"head_dim {head_dim}: one SIMD group holds 128 elements, four per lane")
    return MATRIX_PREAMBLE + """
struct NormParams { uint width; float eps; };

// row_factor[t] = 1 / rms(x[t]). One SIMD group per row.
kernel void row_factor(
    device const float4* x [[buffer(0)]], device float* out [[buffer(1)]], constant NormParams& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    x += row * (p.width / 4u);
    float sq = 0.0f;
    for (uint i = lane; i < p.width / 4u; i += 32u) sq += dot(x[i], x[i]);
    sq = simd_sum(sq);
    if (lane == 0u) out[row] = rsqrt(sq / float(p.width) + p.eps);
}

// h[t] += w * y[t] / rms(y[t]). One SIMD group per row.
kernel void add_normed(
    device const half4* y [[buffer(0)]], device const float4* w [[buffer(1)]], device float4* h [[buffer(2)]],
    constant NormParams& p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = p.width / 4u;
    y += row * n; h += row * n;
    float sq = 0.0f;
    for (uint i = lane; i < n; i += 32u) { float4 v = float4(y[i]); sq += dot(v, v); }
    float f = rsqrt(simd_sum(sq) / float(p.width) + p.eps);
    for (uint i = lane; i < n; i += 32u) h[i] += float4(y[i]) * w[i] * f;
}

struct HeadParams { uint heads; uint cap; uint tokens; uint rope; float scale; float eps; };

// RMSNorm of one head with weights w, then an optional rotation. Lane i holds elements i, i + 32, i + 64 and i + 96.
static inline float4 prepare_head(device const half* src, device const float* w, device const float* cos_t, device const float* sin_t,
                                  uint token, constant HeadParams& p, uint lane) {
    float4 v = float4(src[lane], src[lane + 32u], src[lane + 64u], src[lane + 96u]);
    v *= rsqrt(simd_sum(dot(v, v)) / 128.0f + p.eps) * p.scale;
    v *= float4(w[lane], w[lane + 32u], w[lane + 64u], w[lane + 96u]);
    if (p.rope == 0u) return v;
    float2 c = float2(cos_t[token * 64u + lane], cos_t[token * 64u + lane + 32u]);
    float2 s = float2(sin_t[token * 64u + lane], sin_t[token * 64u + lane + 32u]);
    return float4(v.xy * c - v.zw * s, v.zw * c + v.xy * s);
}

// q as (head, token, d), the row order of the attention kernel.
kernel void prepare_q(
    device const half* q [[buffer(0)]], device const float* cos_t [[buffer(1)]], device const float* sin_t [[buffer(2)]],
    device half* out [[buffer(3)]], device const float* w [[buffer(4)]], constant HeadParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    float4 v = prepare_head(q + (group.y * p.heads + group.x) * 128u, w, cos_t, sin_t, group.y, p, lane);
    out += (group.x * p.tokens + group.y) * 128u + lane;
    for (uint i = 0; i < 4u; ++i) out[32u * i] = half(v[i]);
}

// k and v to the cache at (kv head, slot, d), slot = (base + token) mod cap.
kernel void store_kv(
    device const half* k [[buffer(0)]], device const half* v [[buffer(1)]], device const float* cos_t [[buffer(2)]],
    device const float* sin_t [[buffer(3)]], device const uint& base [[buffer(4)]], device half* k_cache [[buffer(5)]],
    device half* v_cache [[buffer(6)]], device const float* w [[buffer(7)]], constant HeadParams& p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint src = (group.y * p.heads + group.x) * 128u;
    ulong at = ulong(group.x * p.cap + (base + group.y) % p.cap) * 128u + lane;
    float4 key = prepare_head(k + src, w, cos_t, sin_t, group.y, p, lane);
    for (uint i = 0; i < 4u; ++i) { k_cache[at + 32u * i] = half(key[i]); v_cache[at + 32u * i] = v[src + lane + 32u * i]; }
}

// Row `row` of x to every row_stride-th block of `out`: the taps of the drafter.
kernel void capture_rows(
    device const float4* x [[buffer(0)]], device half4* out [[buffer(1)]],
    constant packed_uint3& p [[buffer(2)]],  // (width, taps per token, this tap)
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = p.x / 4u;
    for (uint i = lane; i < n; i += 32u) out[(row * p.y + p.z) * n + i] = half4(x[row * n + i]);
}

// The three best entries of each logit row, best first and ties to the lowest index.
struct Top3 { float3 value; uint3 at; };
static inline void insert(thread Top3& t, float v, uint i) {
    if (v > t.value.x || (v == t.value.x && i < t.at.x)) { t.value = float3(v, t.value.xy); t.at = uint3(i, t.at.xy); }
    else if (v > t.value.y || (v == t.value.y && i < t.at.y)) { t.value.yz = float2(v, t.value.y); t.at.yz = uint2(i, t.at.y); }
    else if (v > t.value.z || (v == t.value.z && i < t.at.z)) { t.value.z = v; t.at.z = i; }
}
kernel void top3_rows(
    device const half* logits [[buffer(0)]], device packed_uint3* out [[buffer(1)]], constant uint& vocab [[buffer(2)]],
    threadgroup Top3* parts [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]]
) {
    logits += ulong(row) * vocab;
    Top3 best = { float3(-INFINITY), uint3(0xffffffffu) };
    for (uint i = tid; i < vocab; i += n) if (float(logits[i]) > best.value.z) insert(best, logits[i], i);
    parts[tid] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    for (uint t = 1; t < n; ++t) for (uint j = 0; j < 3u; ++j) if (parts[t].at[j] != 0xffffffffu) insert(best, parts[t].value[j], parts[t].at[j]);
    out[row] = packed_uint3(best.at);
}

// Move accepted rows of a verified tree to consecutive slots. `moves` holds (from, to) token pairs, ascending.
kernel void compact_kv(
    device half4* cache [[buffer(0)]], device const uint& base [[buffer(1)]], device const uint* moves [[buffer(2)]],
    constant packed_uint3& p [[buffer(3)]],  // (kv heads, cap, pairs)
    uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    for (uint i = 0; i < p.z; ++i) {
        uint from = moves[2u * i], to = moves[2u * i + 1u];
        if (from == to) continue;
        ulong row = ulong(head) * p.y;
        cache[(row + (base + to) % p.y) * 32u + lane] = cache[(row + (base + from) % p.y) * 32u + lane];
        simdgroup_barrier(mem_flags::mem_device);
    }
}
"""


VISIBLE = {
    "chain": "at <= base + token && at + p.w > base + token",
    "tree": "at < base ? at + p.w > base + depth : at <= last && bool((ancestors[token] >> (at - base)) & 1u)",
    "block": "at <= last && at + p.w >= base",
}


def attention_name(tokens: int, view: str) -> str:
    return f"attention_{view}_t{tokens}"


def synthesize_batch_attention(head_dim: int, tokens: int, view: str) -> str:
    """Softmax attention of T tokens over a half cache, 32 query rows of one KV head per SIMD group.

    Query rows are (query head, token) pairs, so a group fills up even when T is smaller than 32 and several query heads
    share one read of their keys. Keys are visited by position in blocks of 64; a ring cache must hold whole blocks.
    `view` says which batch tokens j a token t sees: j <= t in a "chain", the set bits of `ancestors[t]` in a "tree",
    and all of them in the "block" of a diffusion drafter.
    """
    d, r, n_k, seen, tree = head_dim, QUERY_ROWS, KEY_BLOCK, VISIBLE[view], view == "tree"
    binding = "device const uint* ancestors [[buffer(5)]], device const uint* depths [[buffer(6)]]," if tree else ""
    return MATRIX_PREAMBLE + f"""
constant float LOWEST = -1e30f;  // finite, because fast math does not define exp(-INFINITY)

kernel void {attention_name(tokens, view)}(
    device half* q [[buffer(0)]], device half* k_cache [[buffer(1)]], device half* v_cache [[buffer(2)]],
    device const uint& base [[buffer(3)]], device float* out [[buffer(4)]],
    constant uint4& p [[buffer({7 if tree else 5})]],  // (query heads, query heads per kv head, cache rows, window)
    {binding}
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float logits[{r} * {n_k}];
    threadgroup half weights[{r} * {n_k}];
    threadgroup float scale[{r}];
    using Q = tensor<device half, extents<int, {d}, {r}>, tensor_inline>;
    using C = tensor<device half, extents<int, {d}, {n_k}>, tensor_inline>;
    using W = tensor<threadgroup half, extents<int, {n_k}, {r}>, tensor_inline>;
    constexpr auto score_desc = matmul2d_descriptor({r}, {n_k}, {d}, false, true);
    constexpr auto value_desc = matmul2d_descriptor({r}, {d}, {n_k}, false, false, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_desc, execution_simdgroup> score;
    matmul2d<value_desc, execution_simdgroup> mix;
    auto scores = score.get_destination_cooperative_tensor<Q, C, float>();
    auto acc = mix.get_destination_cooperative_tensor<W, C, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint first = group.x * p.y * {tokens}u + group.y * {r}u, row = first + lane, token = row % {tokens}u;
    {"const uint depth = depths[token];" if tree else ""}
    const uint last = base + {tokens - 1}u, oldest = base > p.w ? base - p.w : 0u;
    ulong cache = ulong(group.x) * p.z * {d}u;
    Q queries(q + first * {d}u, extents<int, {d}, {r}>());
    W mixed(weights, extents<int, {n_k}, {r}>());
    float top = LOWEST, sum = 0.0f;
    for (uint key = oldest & ~{n_k - 1}u; key <= last; key += {n_k}u) {{
        ulong slot = cache + (key % p.z) * {d}u;
        C keys(k_cache + slot, extents<int, {d}, {n_k}>());
        C values(v_cache + slot, extents<int, {d}, {n_k}>());
        score.run(queries, keys, scores);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < scores.get_capacity(); ++i) if (scores.is_valid_element(i)) {{
            auto at = scores.get_multidimensional_index(i);
            logits[at[1] * {n_k} + at[0]] = scores[i] * {d ** -0.5!r}f;
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float* line = logits + lane * {n_k}u;
        threadgroup half4* weight = (threadgroup half4*)(weights + lane * {n_k}u);
        float4 w[{n_k // 4}];
        float4 best = top;
        for (uint i = 0; i < {n_k // 4}u; ++i) {{
            for (uint j = 0; j < 4u; ++j) {{
                uint at = key + 4u * i + j;
                w[i][j] = ({seen}) ? line[4u * i + j] : LOWEST;
            }}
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
        uint r = first + at[1], head = r / {tokens}u;
        if (head < p.x) out[((r % {tokens}u) * p.x + head) * {d}u + at[0]] = acc[i] * scale[at[1]];
    }}
}}
"""


def _conv(name: str, params: str, first: int, value: str, store: str) -> str:
    return f"""
kernel void {name}(
{params}
    device const half* delta [[buffer({first})]], device const float* taps [[buffer({first + 1})]], device float4* out [[buffer({first + 2})]],
    constant uint2& p [[buffer({first + 3})]],  // (width, groups)
    uint token [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint n = p.x / 4u;
    delta += token * p.y * 4u;
    for (uint i = lane; i < n; i += 32u) {{
        uint at = token * n + i, g = i >> 2;
        float4 value = {value.format(at="at", t="token")} * (((device const float4*)taps)[i] + float(delta[g]));
        if (token > 0u) value += {value.format(at="(at - n)", t="(token - 1u)")} * (((device const float4*)taps)[n + i] + float(delta[p.y + g]));
        {store}
    }}
}}
"""


def synthesize_drafter(ranks: int) -> str:
    """The grouped dynamic convolutions of DFlash-2, the norm of the projected context, and the `ranks` best guesses per row.

    A convolution mixes a token with the one before it. Its two weights per element are a learned `taps` value plus a
    predicted `delta` per group of 16 elements.
    """
    before = _conv("conv_in", """    device const float4* x [[buffer(0)]], device const float4* w [[buffer(1)]], device const float* row_factor [[buffer(2)]],""", 3,
                   "(x[{at}] * w[i] * row_factor[{t}])", "out[at] = value;")
    after = _conv("conv_out", "    device const half4* x [[buffer(0)]],", 1, "float4(x[{at}])", "out[at] += value;")
    return MATRIX_PREAMBLE + before + after + """
struct NormParams { uint width; float eps; };
kernel void row_factor_half(
    device const half4* x [[buffer(0)]], device float* out [[buffer(1)]], constant NormParams& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    x += row * (p.width / 4u);
    float sq = 0.0f;
    for (uint i = lane; i < p.width / 4u; i += 32u) { float4 v = float4(x[i]); sq += dot(v, v); }
    sq = simd_sum(sq);
    if (lane == 0u) out[row] = rsqrt(sq / float(p.width) + p.eps);
}
""" + f"constant uint RANKS = {ranks}u;" + """
struct Guess { float value; uint at; };
inline bool better(Guess a, Guess b) { return a.value > b.value || (a.value == b.value && a.at < b.at); }
inline void insert(threadgroup Guess* list, Guess g) {
    if (!better(g, list[RANKS - 1u])) return;
    uint j = RANKS - 1u;
    for (; j > 0u && better(g, list[j - 1u]); --j) list[j] = list[j - 1u];
    list[j] = g;
}
kernel void best_rows(
    device const half* logits [[buffer(0)]], device uint* ids [[buffer(1)]], device float* values [[buffer(2)]],
    constant uint& vocab [[buffer(3)]], threadgroup Guess* parts [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]]
) {
    logits += ulong(row) * vocab;
    threadgroup Guess* mine = parts + tid * RANKS;
    for (uint j = 0; j < RANKS; ++j) mine[j] = { -INFINITY, 0xffffffffu };
    for (uint i = tid; i < vocab; i += n) insert(mine, { float(logits[i]), i });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    for (uint i = RANKS; i < n * RANKS; ++i) insert(parts, parts[i]);
    for (uint j = 0; j < RANKS; ++j) { ids[row * RANKS + j] = parts[j].at; values[row * RANKS + j] = parts[j].value; }
}
"""
