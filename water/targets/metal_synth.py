"""Metal Shading Language kernels for Water packs, tuned for 32-wide Apple GPUs.

The codec statements come from `water/codec_emit.py`; every loop around them is written for Metal.
One SIMD group decodes one 16-row half tile strip. A lane multiplies the pairs it decodes at once, so
decode needs no weight store and no matrix unit, and `quad_sum` joins the four lanes that share a row.
The GEMV and RHT sources are joined from three stages: an input stage that loads and prepares values, a
handwritten core, and an output stage that scales and stores. Activations stay float32 and only the RHT output is half, the precision of the codebook.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

from water.codec_emit import (
    CODEC_SPECS,
    _emit_scalar_sub_lines,
    _emit_trellis_sub_lines,
    half_tile_stride,
    packed_word_offset,
)

PREAMBLE = r"""
#include <metal_stdlib>
using namespace metal;

static inline uint32_t funnel_extract(uint32_t lo, uint32_t hi, int bo, uint32_t mask) {
    return ((lo >> bo) | (hi << (32 - bo))) & mask;
}

template <int B>
static inline uint32_t unpack_scalar_pair_h2(uint32_t pair) {
    int2 q = int2(int(pair << (32 - B)), int((pair >> B) << (32 - B))) >> (32 - B);
    return as_type<uint32_t>(half2(q) * half(1.0f / float(1 << (B - 1))));
}
"""


@dataclass(frozen=True)
class Stage:
    """Input or output stage of a kernel: its MSL parameters and the statements that use them.

    The core declares what a stage reads or fills in; the stage text is pasted in place, so a stage
    boundary costs nothing at run time.
    """

    params: Tuple[str, ...]
    code: str
    setup: str = ""


def _bind(params: Sequence[str]) -> str:
    """Number buffer parameters in order."""
    return "\n".join(f"    {p} [[buffer({i})]]," for i, p in enumerate(params))


@dataclass(frozen=True)
class GemvShape:
    """Launch shape of the decode GEMV. The caller picks it from measurements on its device."""

    simdgroups: int  # SIMD groups per threadgroup
    codebook_space: str  # "constant" or "threadgroup"


# Fills half2 x0, x1: the input pairs of this lane at pair columns 8 sub + (lane & 3) and that + 4 of tile k.
GEMV_INPUT = Stage(("device const half2* X",), "half2 x0 = xt[64 * k + 8 * SUB], x1 = xt[64 * k + 8 * SUB + 4];",
                   setup="device const half2* xt = X + (lane & 3u);")
# Consumes `row` and the float row sum `value`.
GEMV_OUTPUTS = {
    False: Stage(("device const float* row_scale", "device float* Y"), "Y[row] = value * row_scale[row];"),
    True: Stage(("device const float* row_scale", "device float* Y", "device const float* residual"),
                "Y[row] = value * row_scale[row] + residual[row];"),
}


def gemv_name(rate: float, residual: bool) -> str:
    return f"gemv_{CODEC_SPECS[rate].tag}" + ("_res" if residual else "")


def synthesize_gemv(rate: float, shape: GemvShape) -> str:
    """y = row_scale * (decode(W) @ x), plus a residual in the `_res` kernel."""
    spec = CODEC_SPECS[rate]
    bits, is_lut = spec.bits_per_pair, spec.codec == "trellis2d"
    local_cb = is_lut and shape.codebook_space == "threadgroup"
    loads = "\n".join(
        f"        uint32_t w_{i} = tile[{packed_word_offset(rate, i, 'lane')}];" for i in range(bits)
    )
    steps = []
    for sub in range(8):
        body = (
            _emit_trellis_sub_lines("w", bits, spec.n_states, sub, "prev", "a")
            if is_lut
            else _emit_scalar_sub_lines("w", bits, sub, "a")
        )
        steps.append("\n".join(
            ["        {"]
            + body
            + [
                "            " + GEMV_INPUT.code.replace("SUB", str(sub)),
                "            h0 = fma(as_type<half2>(a0), x0, h0); h0 = fma(as_type<half2>(a2), x1, h0);",
                "            h1 = fma(as_type<half2>(a1), x0, h1); h1 = fma(as_type<half2>(a3), x1, h1);",
                "        }",
            ]
        ))
    out = []
    for residual in (False, True):
        output = GEMV_OUTPUTS[residual]
        cb_arg = "cb_src" if local_cb else "s_cb"
        cb_decl = "    threadgroup uint32_t* s_cb [[threadgroup(0)]],\n" if local_cb else ""
        cb_load = (
            f"    for (uint i = tid; i < {spec.lut_size}u; i += {32 * shape.simdgroups}u) s_cb[i] = cb_src[i];\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            if local_cb
            else ""
        )
        params = ("device const uint32_t* W", f"constant uint32_t* {cb_arg}", *GEMV_INPUT.params, *output.params,
                  "constant uint2& p")  # p = (rows, 128-column tiles)
        out.append(f"""
kernel void {gemv_name(rate, residual)}(
{_bind(params)}
{cb_decl}    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
{cb_load}    uint ht = group * {shape.simdgroups}u + sg;
    if (ht * 16u >= p.x) return;
    device const uint32_t* tile = W + (ht >> 1) * p.y * {64 * bits}u + (ht & 1u) * {half_tile_stride(rate)}u;
    {GEMV_INPUT.setup}
    float2 y0 = 0.0f, y1 = 0.0f;
    for (uint k = 0; k < p.y; ++k) {{
{loads}
        {"uint32_t prev = 0u;" if is_lut else ""}
        half2 h0 = 0.0h, h1 = 0.0h;
{chr(10).join(steps)}
        y0 += float2(h0);
        y1 += float2(h1);
        tile += {64 * bits}u;
    }}
    float sums[2] = {{ quad_sum(y0.x + y0.y), quad_sum(y1.x + y1.y) }};
    if ((lane & 3u) != 0u) return;
    for (uint i = 0; i < 2u; ++i) {{
        uint row = ht * 16u + (lane >> 2) + 8u * i;
        if (row >= p.x) return;
        float value = sums[i];
        {output.code}
    }}
}}
""")
    return PREAMBLE + "".join(out)


# Fills float `value` with input element `src`. RMSNorm also uses the block-wide `inv_rms` of the core.
RHT_INPUTS = {
    "plain": Stage(("device const float* x",), "float value = x[src];"),
    "rmsnorm": Stage(("device const float* x", "device const bfloat* w", "constant float& eps"),
                     "float value = x[src] * float(w[src]) * inv_rms;"),
    "silu_mul": Stage(("device const float* g", "device const float* u"),
                      "float value = (g[src] / (1.0f + exp(-g[src]))) * u[src];"),
}
# Consumes `value`, transformed element `at` of the whole vector.
RHT_OUTPUT = Stage(("device half* out",), "out[at] = half(value);")


def rht_name(source: str, block: int) -> str:
    return f"rht_{source}_{block}"


def synthesize_rht(source: str, block: int) -> str:
    """H S2 H S1 P x on `block`-point blocks, reading x directly, through an RMSNorm, or as SiLU(g) * u.

    A block is `block / 512` SIMD groups of 32 lanes with 16 registers each: 4 radix-2 levels in
    registers, 5 by SIMD shuffle, and the rest across SIMD groups through threadgroup memory.
    """
    if source not in RHT_INPUTS:
        raise ValueError(source)
    if block < 512 or block & (block - 1):
        raise NotImplementedError(f"RHT block {block}: the Metal kernel needs a power of two of at least 512")
    n_sg = block // 512
    read = RHT_INPUTS[source]
    # s1 has any column preconditioner folded in; s2 is divided by the block size.
    params = ("device const int* perm", "device const float* s1", "device const float* s2", *RHT_OUTPUT.params,
              *read.params)
    norm = "" if source != "rmsnorm" else f"""
    // The normalized vector is one block, so one threadgroup owns the whole reduction.
    float sq = 0.0f;
    for (uint i = 0; i < 4; ++i) {{ float4 v = ((device const float4*)x)[local / 4 + i]; sq += dot(v, v); }}
    t[sg] = simd_sum(sq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < {n_sg}u; ++i) total += t[i];
    float inv_rms = rsqrt(total / {float(block)}f + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    cross = "" if n_sg == 1 else f"""
    for (uint i = 0; i < 16; ++i) t[local + i] = r[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < 512u; c += {32 * n_sg}u) {{
        float v[{n_sg}];
        for (uint s = 0; s < {n_sg}u; ++s) v[s] = t[s * 512u + c];
        for (uint h = 1; h < {n_sg}u; h <<= 1)
            for (uint s = 0; s < {n_sg}u; ++s)
                if (!(s & h)) {{ float a = v[s], b = v[s | h]; v[s] = a + b; v[s | h] = a - b; }}
        for (uint s = 0; s < {n_sg}u; ++s) t[s * 512u + c] = v[s];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 16; ++i) r[i] = t[local + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    transform = f"    fwht512(r, lane);\n{cross}"
    return PREAMBLE + f"""
static inline void fwht512(thread float* r, uint lane) {{
    for (uint h = 1; h < 16; h <<= 1)
        for (uint i = 0; i < 16; ++i)
            if (!(i & h)) {{ float a = r[i], b = r[i | h]; r[i] = a + b; r[i | h] = a - b; }}
    thread float4* v = (thread float4*)r;
    for (ushort h = 1; h < 32; h <<= 1) {{
        float sign = (lane & h) ? -1.0f : 1.0f;
        for (uint i = 0; i < 4; ++i) v[i] = simd_shuffle(v[i], ushort(lane ^ h)) + sign * v[i];
    }}
}}

kernel void {rht_name(source, block)}(
{_bind(params)}
    threadgroup float* t [[threadgroup(0)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    uint local = sg * 512u + lane * 16u;
    uint base = group * {block}u + local;
{norm}
    alignas(16) float r[16];
    for (uint i = 0; i < 16; ++i) {{ int src = perm[base + i]; {read.code} r[i] = value * s1[base + i]; }}
{transform}
    for (uint i = 0; i < 16; ++i) r[i] *= s2[local + i];
{transform}
    for (uint i = 0; i < 16; ++i) {{ uint at = base + i; float value = r[i]; {RHT_OUTPUT.code} }}
}}
"""


def synthesize_decoder(head_dim: int, attention_simdgroups: int) -> str:
    """The kernels around the packed layers: embedding, RoPE + KV write, attention, head, sampling."""
    if head_dim % 128:
        raise NotImplementedError(f"head_dim {head_dim}: the Metal attention kernel needs a multiple of 128")
    n_vec, n_sg = head_dim // 128, attention_simdgroups
    return PREAMBLE + f"""
struct State {{ uint pos; uint token; }};
struct NormParams {{ uint width; float eps; }};

kernel void embed_token(
    device const bfloat* table [[buffer(0)]], device const State& st [[buffer(1)]],
    device float* h [[buffer(2)]], constant uint& width [[buffer(3)]], uint i [[thread_position_in_grid]]
) {{ h[i] = float(table[ulong(st.token) * width + i]); }}

// One group per head, one thread per rotation pair. Heads run q, then k, then v.
kernel void rope_kv(
    device const float* qkv [[buffer(0)]], device const float* cos_t [[buffer(1)]],
    device const float* sin_t [[buffer(2)]], device const State& st [[buffer(3)]],
    device float* q_out [[buffer(4)]], device bfloat* k_cache [[buffer(5)]], device bfloat* v_cache [[buffer(6)]],
    constant uint3& p [[buffer(7)]],  // (query heads, kv heads, cache capacity)
    uint head [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]
) {{
    const uint half_d = {head_dim // 2}u;
    uint at = head * {head_dim}u + i;
    float a = qkv[at], b = qkv[at + half_d];
    if (head >= p.x + p.y) {{
        uint o = ((head - p.x - p.y) * p.z + st.pos) * {head_dim}u + i;
        v_cache[o] = bfloat(a); v_cache[o + half_d] = bfloat(b);
        return;
    }}
    float c = cos_t[st.pos * half_d + i], s = sin_t[st.pos * half_d + i];
    float ra = a * c - b * s, rb = b * c + a * s;
    if (head < p.x) {{
        q_out[at] = ra; q_out[at + half_d] = rb;
    }} else {{
        uint o = ((head - p.x) * p.z + st.pos) * {head_dim}u + i;
        k_cache[o] = bfloat(ra); k_cache[o + half_d] = bfloat(rb);
    }}
}}

// One group per query head. SIMD group g takes keys g, g + {n_sg}, ... with a running softmax maximum.
kernel void attention(
    device const float4* q [[buffer(0)]], device const bfloat4* k_cache [[buffer(1)]],
    device const bfloat4* v_cache [[buffer(2)]], device const State& st [[buffer(3)]],
    device float4* out [[buffer(4)]], constant uint2& p [[buffer(5)]],  // (query heads per kv head, capacity)
    uint head [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float t_max[{n_sg}], t_sum[{n_sg}];
    threadgroup float4 t_out[{n_sg}][{32 * n_vec}];
    uint cache = head / p.x * p.y * {32 * n_vec}u;
    float4 qv[{n_vec}], acc[{n_vec}];
    for (uint j = 0; j < {n_vec}u; ++j) {{
        qv[j] = q[head * {32 * n_vec}u + j * 32u + lane] * {head_dim ** -0.5!r}f; acc[j] = 0.0f;
    }}
    float top = -INFINITY, sum = 0.0f;
    for (uint i = sg; i <= st.pos; i += {n_sg}u) {{
        uint at = cache + i * {32 * n_vec}u + lane;
        float s = 0.0f;
        for (uint j = 0; j < {n_vec}u; ++j) s += dot(qv[j], float4(k_cache[at + j * 32u]));
        s = simd_sum(s);
        float new_top = max(top, s);
        float keep = exp(top - new_top), w = exp(s - new_top);
        top = new_top;
        sum = sum * keep + w;
        for (uint j = 0; j < {n_vec}u; ++j) acc[j] = acc[j] * keep + w * float4(v_cache[at + j * 32u]);
    }}
    if (lane == 0u) {{ t_max[sg] = top; t_sum[sg] = sum; }}
    for (uint j = 0; j < {n_vec}u; ++j) t_out[sg][j * 32u + lane] = acc[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    uint used = min({n_sg}u, st.pos + 1u);
    top = t_max[0];
    for (uint i = 1; i < used; ++i) top = max(top, t_max[i]);
    sum = 0.0f;
    for (uint j = 0; j < {n_vec}u; ++j) acc[j] = 0.0f;
    for (uint i = 0; i < used; ++i) {{
        float w = exp(t_max[i] - top);
        sum += w * t_sum[i];
        for (uint j = 0; j < {n_vec}u; ++j) acc[j] += w * t_out[i][j * 32u + lane];
    }}
    for (uint j = 0; j < {n_vec}u; ++j) out[head * {32 * n_vec}u + j * 32u + lane] = acc[j] / sum;
}}

kernel void rmsnorm(
    device const float* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], device float* out [[buffer(2)]],
    constant NormParams& p [[buffer(3)]], uint lane [[thread_index_in_simdgroup]]
) {{
    float sq = 0.0f;
    for (uint i = lane; i < p.width; i += 32u) sq += x[i] * x[i];
    float inv = rsqrt(simd_sum(sq) / float(p.width) + p.eps);
    for (uint i = lane; i < p.width; i += 32u) out[i] = x[i] * float(w[i]) * inv;
}}

// Unquantized BF16 head: one SIMD group per 4 rows.
kernel void head_bf16(
    device const bfloat4* W [[buffer(0)]], device const float4* x [[buffer(1)]], device float* y [[buffer(2)]],
    constant uint2& p [[buffer(3)]],  // (rows, columns / 4)
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    uint row = (group * n_sg + sg) * 4u;
    if (row >= p.x) return;
    uint4 rows = min(row + uint4(0, 1, 2, 3), p.x - 1u);
    float4 acc = 0.0f;
    for (uint c = lane; c < p.y; c += 32u) {{
        float4 xv = x[c];
        acc += float4(dot(float4(W[rows.x * p.y + c]), xv), dot(float4(W[rows.y * p.y + c]), xv),
                      dot(float4(W[rows.z * p.y + c]), xv), dot(float4(W[rows.w * p.y + c]), xv));
    }}
    acc = simd_sum(acc);
    if (lane < 4u && row + lane < p.x) y[row + lane] = acc[lane];
}}

// Argmax with ties to the lowest index: one candidate per SIMD group, then one overall.
kernel void argmax_part(
    device const float* logits [[buffer(0)]], device uint* part [[buffer(1)]],
    constant uint2& p [[buffer(2)]],  // (vocabulary, candidates)
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    uint chunk = (p.x + p.y - 1u) / p.y, end = min(p.x, (group + 1u) * chunk);
    float best = -INFINITY; uint at = 0xffffffffu;
    for (uint i = group * chunk + lane; i < end; i += 32u) if (logits[i] > best) {{ best = logits[i]; at = i; }}
    float top = simd_max(best);
    uint first = simd_min(best == top ? at : 0xffffffffu);
    if (lane == 0u) part[group] = first;
}}

kernel void argmax_advance(
    device const float* logits [[buffer(0)]], device const uint* part [[buffer(1)]], device State& st [[buffer(2)]],
    device uint* history [[buffer(3)]], constant uint2& p [[buffer(4)]], uint i [[thread_position_in_grid]]
) {{
    uint best = part[0];
    for (uint j = 1; j < p.y; ++j) if (part[j] < p.x && logits[part[j]] > logits[best]) best = part[j];
    history[st.pos] = best;
    st.token = best;
    st.pos += 1u;
}}
"""
