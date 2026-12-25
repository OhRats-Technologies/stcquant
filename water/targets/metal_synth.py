"""Metal Shading Language kernels for Water packs, tuned for 32-wide Apple GPUs.

The codec statements come from `water/codecs/emit.py`; every loop around them is written for Metal.
One SIMD group decodes one 16-row half tile strip. A lane multiplies the pairs it decodes at once, so
decode needs no weight store and no matrix unit, and `quad_sum` joins the four lanes that share a row.
The GEMV and RHT sources are joined from three stages: an input stage that loads and prepares values, a
handwritten core, and an output stage that scales and stores. Activations stay float32 and only the RHT output is half, the precision of the codebook.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

from water.codecs.emit import (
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
    finish: str = ""  # runs on every thread after the whole group has executed `code`
    scalars: str = "constant uint2& p"  # the kernel's scalars; p.x and p.y belong to the core
    advance: str = ""  # moves the stage's pointers to `token` in a batch of `width`-element rows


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


def rope_outputs(head_dim: int) -> Dict[str, Stage]:
    """GEMV output stages that finish the q, k and v heads. One threadgroup must own exactly one head.

    q and k are rotated, k and v go to the BF16 cache at [head * capacity + position]. p.z is the capacity.
    """
    half_d = head_dim // 2
    collect = "heads[row % HEAD_DIM] = value * row_scale[row];".replace("HEAD_DIM", f"{head_dim}u")
    rotate = f"""if (tid >= {half_d}u) return;
    float a = heads[tid], b = heads[tid + {half_d}u];
    float c = cos_t[st.pos * {half_d}u + tid], s = sin_t[st.pos * {half_d}u + tid];
    float ra = a * c - b * s, rb = b * c + a * s;"""
    setup = f"threadgroup float heads[{head_dim}];"
    state, scalars = "device const uint2& state", "constant uint4& p"
    tables = ("device const float* cos_t", "device const float* sin_t")
    rotate = rotate.replace("st.pos", "state.x")
    at = f"uint o = (group * p.z + state.x) * {head_dim}u + tid;"
    return {
        "_rope_q": Stage(("device const float* row_scale", "device float* q_out", *tables, state), collect, setup,
                         f"{rotate}\n    uint o = group * {head_dim}u + tid; q_out[o] = ra; q_out[o + {half_d}u] = rb;", scalars),
        "_rope_k": Stage(("device const float* row_scale", "device bfloat* cache", *tables, state), collect, setup,
                         f"{rotate}\n    {at} cache[o] = bfloat(ra); cache[o + {half_d}u] = bfloat(rb);", scalars),
        "_store_v": Stage(("device const float* row_scale", "device bfloat* cache", state),
                          f"cache[(group * p.z + state.x) * {head_dim}u + row % {head_dim}u] = bfloat(value * row_scale[row]);",
                          scalars=scalars),
    }


def gemv_name(rate: float, residual: bool) -> str:
    return f"gemv_{CODEC_SPECS[rate].tag}" + ("_res" if residual else "")


def synthesize_gemv(rate: float, shape: GemvShape, outputs: Optional[Mapping[str, Stage]] = None) -> str:
    """y = row_scale * (decode(W) @ x), plus a residual in the `_res` kernel. `outputs` replaces both by name suffix."""
    outputs = {"_res" if r else "": stage for r, stage in GEMV_OUTPUTS.items()} if outputs is None else outputs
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
    for suffix, output in outputs.items():
        cb_arg = "cb_src" if local_cb else "s_cb"
        cb_decl = "    threadgroup uint32_t* s_cb [[threadgroup(0)]],\n" if local_cb else ""
        cb_load = (
            f"    for (uint i = tid; i < {spec.lut_size}u; i += {32 * shape.simdgroups}u) s_cb[i] = cb_src[i];\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            if local_cb
            else ""
        )
        params = ("device const uint32_t* W", f"constant uint32_t* {cb_arg}", *GEMV_INPUT.params, *output.params,
                  output.scalars)  # p = (rows, 128-column tiles, ...)
        finish = f"    threadgroup_barrier(mem_flags::mem_threadgroup);\n    {output.finish}\n" if output.finish else ""
        out.append(f"""
kernel void {gemv_name(rate, False)}{suffix}(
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
    {output.setup}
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
    for (uint i = 0; i < 2u && (lane & 3u) == 0u; ++i) {{
        uint row = ht * 16u + (lane >> 2) + 8u * i;
        if (row >= p.x) break;
        float value = sums[i];
        {output.code}
    }}
{finish}}}
""")
    return PREAMBLE + "".join(out)


# Fills float `value` with input element `src`. RMSNorm also uses the block-wide `inv_rms` of the core.
RHT_INPUTS = {
    "plain": Stage(("device const float* x",), "float value = x[src];", advance="x += token * width;"),
    "rmsnorm": Stage(("device const float* x", "device const bfloat* w", "constant float& eps"),
                     "float value = x[src] * float(w[src]) * inv_rms;", advance="x += token * width;"),
    "silu_mul": Stage(("device const float* g", "device const float* u"),
                      "float value = (g[src] / (1.0f + exp(-g[src]))) * u[src];",
                      advance="g += token * width; u += token * width;"),
}
SILU_MUL_HALF = Stage(("device const half* g", "device const half* u"),
                      "float gate = g[src], value = (gate / (1.0f + exp(-gate))) * float(u[src]);",
                      advance=RHT_INPUTS["silu_mul"].advance)
# Inputs that only the batched kernels have: a norm whose per-row factor is already known, and sigmoid(g) * a.
RHT_BATCH_INPUTS = {
    **RHT_INPUTS,
    "silu_mul": SILU_MUL_HALF,
    "scaled": Stage(("device const float* x", "device const float* w", "device const float* row_factor"),
                    "float value = x[src] * w[src] * row_factor[token];", advance=RHT_INPUTS["plain"].advance),
    "plain_half": Stage(("device const half* x",), "float value = x[src];", advance="x += token * width;"),
    "scaled_half": Stage(("device const half* x", "device const float* w", "device const float* row_factor"),
                         "float value = float(x[src]) * w[src] * row_factor[token];", advance="x += token * width;"),
    "sigmoid_mul": Stage(("device const float* a", "device const half* g"),
                         "float value = a[src] / (1.0f + exp(-float(g[src])));",
                         advance="a += token * width; g += token * width;"),
}
# Consumes `value`, transformed element `at` of the whole vector.
RHT_OUTPUT = Stage(("device half* out",), "out[at] = half(value);", advance="out += token * width;")


def rht_name(source: str, block: int) -> str:
    return f"rht_{source}_{block}"


def synthesize_rht(source: str, block: int, blocks_per_token: int = 0, column: str = "at") -> str:
    """H S2 H S1 P x on `block`-point blocks, reading x directly, through an RMSNorm, or as SiLU(g) * u.

    A block is `block / 512` SIMD groups of 32 lanes with 16 registers each. The Hadamard levels commute, so the
    levels inside a SIMD group (4 in registers, 5 by shuffle) run first and last, and the levels across SIMD groups
    run on both sides of S2 in one pass through threadgroup memory.
    Group g transforms block g of one float32 vector. With `blocks_per_token`, the groups run through all blocks of a
    batch of row-major vectors, and SiLU(g) * u reads halves. `column` is the MSL position at which element `at` is written.
    """
    inputs = RHT_BATCH_INPUTS if blocks_per_token else RHT_INPUTS
    if source not in inputs:
        raise ValueError(source)
    if block not in (512, 1024, 2048, 4096, 8192):
        raise NotImplementedError(f"RHT block {block}: the Metal kernel covers powers of two from 512 to 8192")
    n_sg = block // 512
    read = inputs[source]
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
    # Each thread owns 16 / n_sg neighbouring columns of the (SIMD group, 512) matrix, as one or two short vectors.
    wide = min(4, 16 // n_sg)
    vec = f"float{wide}" if wide > 1 else "float"
    levels = "\n".join(
        f"        {{ {vec} a = v[{i}], b = v[{i | h}]; v[{i}] = a + b; v[{i | h}] = a - b; }}"
        for h in (1 << e for e in range(n_sg.bit_length() - 1)) for i in range(n_sg) if not i & h)
    middle = "    for (uint i = 0; i < 4; ++i) r[i] *= ((device const float4*)s2)[lane * 4u + i];" if n_sg == 1 else f"""
    for (uint i = 0; i < 4; ++i) ((threadgroup float4*)t)[local / 4 + i] = r[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < {512 // wide}u; c += {32 * n_sg}u) {{
        {vec} v[{n_sg}];
        for (uint s = 0; s < {n_sg}u; ++s) v[s] = ((threadgroup {vec}*)t)[s * {512 // wide}u + c];
{levels}
        for (uint s = 0; s < {n_sg}u; ++s) v[s] *= ((device const {vec}*)s2)[s * {512 // wide}u + c];
{levels}
        for (uint s = 0; s < {n_sg}u; ++s) ((threadgroup {vec}*)t)[s * {512 // wide}u + c] = v[s];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4; ++i) r[i] = ((threadgroup float4*)t)[local / 4 + i];"""
    select = "" if not blocks_per_token else f"""
    const uint token = group / {blocks_per_token}u, width = {blocks_per_token * block}u;
    group %= {blocks_per_token}u;
    {read.advance} {RHT_OUTPUT.advance}"""
    return PREAMBLE + f"""
// Explicit registers: written as loops over an array, the compiler keeps the array in memory and runs half as fast.
static inline void fwht512(thread float4* r, uint lane) {{
    float4 a = r[0] + r[1], b = r[0] - r[1], c = r[2] + r[3], d = r[2] - r[3];
    float4 q[4] = {{ a + c, b + d, a - c, b - d }};
    for (uint i = 0; i < 4; ++i) {{
        float4 z = float4(q[i].xy + q[i].zw, q[i].xy - q[i].zw);
        q[i] = float4(z.x + z.y, z.x - z.y, z.z + z.w, z.z - z.w);
    }}
    for (ushort h = 1; h < 32; h <<= 1) {{
        float sign = (lane & h) ? -1.0f : 1.0f;
        for (uint i = 0; i < 4; ++i) q[i] = simd_shuffle(q[i], ushort(lane ^ h)) + sign * q[i];
    }}
    for (uint i = 0; i < 4; ++i) r[i] = q[i];
}}

kernel void {rht_name(source, block)}(
{_bind(params)}
    threadgroup float* t [[threadgroup(0)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{{select}
    uint local = sg * 512u + lane * 16u;
    uint base = group * {block}u + local;
{norm}
    float4 r[4];
    for (uint i = 0; i < 16; ++i) {{ int src = perm[base + i]; {read.code} r[i / 4][i % 4] = value * s1[base + i]; }}
    fwht512(r, lane);
{middle}
    fwht512(r, lane);
    for (uint i = 0; i < 16; ++i) {{ uint at = base + i; float value = r[i / 4][i % 4]; {RHT_OUTPUT.code.replace("[at]", f"[{column}]")} }}
}}
"""


@dataclass(frozen=True)
class AttentionShape:
    """Launch shape of decode attention. The caller picks it from measurements on its device."""

    heads: int  # query heads per threadgroup; they share one read of their KV head
    simdgroups: int  # SIMD groups per threadgroup
    keys: int  # keys per block, scored before the running softmax is updated


def attention_scratch_bytes(head_dim: int, shape: AttentionShape) -> int:
    return 4 * shape.simdgroups * shape.heads * (head_dim + 2)


def synthesize_attention(head_dim: int, shape: AttentionShape) -> str:
    """Softmax attention of one query token over the BF16 cache. SIMD group g takes key blocks g, g + simdgroups, ..."""
    if head_dim % 128:
        raise NotImplementedError(f"head_dim {head_dim}: the Metal attention kernel needs a multiple of 128")
    if shape.heads > shape.simdgroups:
        raise ValueError(f"{shape}: each query head needs its own SIMD group to write the result")
    n_vec, n_h, n_sg, n_k = head_dim // 128, shape.heads, shape.simdgroups, shape.keys
    return PREAMBLE + f"""
constant float LOWEST = -1e30f;  // finite, because fast math does not define exp(-INFINITY)

kernel void attention(
    device const float4* q [[buffer(0)]], device const bfloat4* k_cache [[buffer(1)]],
    device const bfloat4* v_cache [[buffer(2)]], device const uint2& state [[buffer(3)]],
    device float4* out [[buffer(4)]], constant uint2& p [[buffer(5)]],  // (query heads per kv head, capacity)
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float t_max[{n_sg}][{n_h}], t_sum[{n_sg}][{n_h}];
    threadgroup float4 t_out[{n_sg}][{n_h}][{32 * n_vec}];
    uint first = group * {n_h}u, cache = first / p.x * p.y * {32 * n_vec}u + lane, last = state.x;
    float4 qv[{n_h}][{n_vec}], acc[{n_h}][{n_vec}];
    float top[{n_h}], sum[{n_h}];
    for (uint h = 0; h < {n_h}u; ++h) {{
        top[h] = LOWEST; sum[h] = 0.0f;
        for (uint j = 0; j < {n_vec}u; ++j) {{
            qv[h][j] = q[(first + h) * {32 * n_vec}u + j * 32u + lane] * {head_dim ** -0.5!r}f; acc[h][j] = 0.0f;
        }}
    }}
    for (uint i = sg * {n_k}u; i <= last; i += {n_sg * n_k}u) {{
        float w[{n_h}][{n_k}];
        for (uint b = 0; b < {n_k}u; ++b) {{
            uint at = cache + min(i + b, last) * {32 * n_vec}u;
            for (uint h = 0; h < {n_h}u; ++h) w[h][b] = 0.0f;
            for (uint j = 0; j < {n_vec}u; ++j) {{
                float4 key = float4(k_cache[at + j * 32u]);
                for (uint h = 0; h < {n_h}u; ++h) w[h][b] += dot(qv[h][j], key);
            }}
        }}
        for (uint h = 0; h < {n_h}u; ++h) {{
            float new_top = top[h];
            for (uint b = 0; b < {n_k}u; ++b) {{
                w[h][b] = simd_sum(w[h][b]);
                if (i + b > last) w[h][b] = LOWEST;
                new_top = max(new_top, w[h][b]);
            }}
            float keep = exp(top[h] - new_top);
            top[h] = new_top;
            sum[h] *= keep;
            for (uint j = 0; j < {n_vec}u; ++j) acc[h][j] *= keep;
            for (uint b = 0; b < {n_k}u; ++b) {{ w[h][b] = exp(w[h][b] - new_top); sum[h] += w[h][b]; }}
        }}
        for (uint b = 0; b < {n_k}u; ++b) {{
            uint at = cache + min(i + b, last) * {32 * n_vec}u;
            for (uint j = 0; j < {n_vec}u; ++j) {{
                float4 value = float4(v_cache[at + j * 32u]);
                for (uint h = 0; h < {n_h}u; ++h) acc[h][j] += w[h][b] * value;
            }}
        }}
    }}
    for (uint h = 0; h < {n_h}u; ++h) {{
        if (lane == 0u) {{ t_max[sg][h] = top[h]; t_sum[sg][h] = sum[h]; }}
        for (uint j = 0; j < {n_vec}u; ++j) t_out[sg][h][j * 32u + lane] = acc[h][j];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= {n_h}u) return;  // SIMD group h now joins the partial results of head h
    float best = LOWEST, total = 0.0f;
    float4 result[{n_vec}];
    for (uint j = 0; j < {n_vec}u; ++j) result[j] = 0.0f;
    for (uint i = 0; i < {n_sg}u; ++i) best = max(best, t_max[i][sg]);
    for (uint i = 0; i < {n_sg}u; ++i) {{
        float w = exp(t_max[i][sg] - best);
        total += w * t_sum[i][sg];
        for (uint j = 0; j < {n_vec}u; ++j) result[j] += w * t_out[i][sg][j * 32u + lane];
    }}
    for (uint j = 0; j < {n_vec}u; ++j) out[(first + sg) * {32 * n_vec}u + j * 32u + lane] = result[j] / total;
}}
"""


def synthesize_decoder(head_dim: int) -> str:
    """The kernels around the packed layers: embedding, RoPE + KV write, norm, head, sampling."""
    return PREAMBLE + f"""
struct State {{ uint pos; uint token; }};
struct NormParams {{ uint width; float eps; }};
struct HeadNormParams {{ uint rows; uint cols4; float eps; }};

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

// An unquantized BF16 projection added to `y` in place.
kernel void dense_add_bf16(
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
    if (lane < 4u && row + lane < p.x) y[row + lane] += acc[lane];
}}

// The down projection's input for a layer kept in BF16.
kernel void silu_mul(
    device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device float* out [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {{ out[i] = (g[i] / (1.0f + exp(-g[i]))) * u[i]; }}

// The same head reading its input through the final RMSNorm: the norm needs only the values the head reads anyway.
kernel void head_bf16_rmsnorm(
    device const bfloat4* W [[buffer(0)]], device const float4* x [[buffer(1)]], device const bfloat4* w [[buffer(2)]],
    device float* y [[buffer(3)]], constant HeadNormParams& p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    uint row = (group * n_sg + sg) * 4u;
    if (row >= p.rows) return;
    uint4 rows = min(row + uint4(0, 1, 2, 3), p.rows - 1u);
    float4 acc = 0.0f;
    float sq = 0.0f;
    for (uint c = lane; c < p.cols4; c += 32u) {{
        float4 xv = x[c];
        sq += dot(xv, xv);
        xv *= float4(w[c]);
        acc += float4(dot(float4(W[rows.x * p.cols4 + c]), xv), dot(float4(W[rows.y * p.cols4 + c]), xv),
                      dot(float4(W[rows.z * p.cols4 + c]), xv), dot(float4(W[rows.w * p.cols4 + c]), xv));
    }}
    acc = simd_sum(acc) * rsqrt(simd_sum(sq) / float(4u * p.cols4) + p.eps);
    if (lane < 4u && row + lane < p.rows) y[row + lane] = acc[lane];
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
