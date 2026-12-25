// A recurrence that applies three Householder-like updates per token to one matrix per head, after a causal convolution of its inputs.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

typedef __nv_bfloat16 B;

static __device__ __forceinline__ float bf16_f(B x) { return __bfloat162float(x); }
static __device__ __forceinline__ B f_bf16(float x) { return __float2bfloat16_rn(x); }
static __device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float softplus_exact(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }
static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
struct ScanInput { uint2 k[3], q; float4 p[4]; B v[3]; };

// Fused single-token causal conv1d (k=4) + SiLU for Q(3072), K(9216), V(4608). Grid: (66,1,1), Block: (256,1,1).
extern "C" __global__ void conv_step(
    B* __restrict__ q, const B* __restrict__ qw, B* __restrict__ qp,
    B* __restrict__ k, const B* __restrict__ kw, B* __restrict__ kp,
    B* __restrict__ v, const B* __restrict__ vw, B* __restrict__ vp
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    B* x; const B* w; B* p; int dim, c;
    if (idx < 3072) { x = q; w = qw; p = qp; dim = 3072; c = idx; }
    else if (idx < 12288) { x = k; w = kw; p = kp; dim = 9216; c = idx - 3072; }
    else if (idx < 16896) { x = v; w = vw; p = vp; dim = 4608; c = idx - 12288; }
    else return;
    float u = bf16_f(p[c]), vv = bf16_f(p[c + dim]), z0 = bf16_f(p[c + 2 * dim]), cur = bf16_f(x[c]);
    float s = bf16_f(w[4 * c]) * u + bf16_f(w[4 * c + 1]) * vv + bf16_f(w[4 * c + 2]) * z0 + bf16_f(w[4 * c + 3]) * cur;
    x[c] = f_bf16(s * sigm(s));
    p[c] = f_bf16(vv); p[c + dim] = f_bf16(z0); p[c + 2 * dim] = f_bf16(cur);
}

// Causal conv (k = 4) and SiLU for Q(3072), K(9216), V(4608), out of place. The filter only looks
// back three inputs, so blocks split time into segments of 16 tokens. Input rows are `stride` apart
// (0: dense), so slices of a fused projection need no copy. Grid (66, ceil(T / 16)).
extern "C" __global__ void conv_prompt(
    const B* __restrict__ q, const B* __restrict__ qw, B* __restrict__ qp, B* __restrict__ qo,
    const B* __restrict__ k, const B* __restrict__ kw, B* __restrict__ kp, B* __restrict__ ko,
    const B* __restrict__ v, const B* __restrict__ vw, B* __restrict__ vp, B* __restrict__ vo, int T, int stride
) {
    int c = blockIdx.x * 256 + threadIdx.x, t0 = blockIdx.y * 16, dim;
    const B* x; const B* w; const B* p; B* o;
    if (c < 3072) { x = q; w = qw; p = qp; o = qo; dim = 3072; }
    else if (c < 12288) { x = k; w = kw; p = kp; o = ko; dim = 9216; c -= 3072; }
    else if (c < 16896) { x = v; w = vw; p = vp; o = vo; dim = 4608; c -= 12288; }
    else return;
    size_t sx = stride ? stride : dim;
    uint2 wb = ((const uint2*)w)[c];
    float wf[4], in[19];
    #pragma unroll
    for (int i = 0; i < 4; ++i) wf[i] = bf16_f(((const B*)&wb)[i]);
    #pragma unroll
    for (int i = 0; i < 19; ++i) {
        int t = t0 + i - 3;
        in[i] = t >= T ? 0.0f : bf16_f(t < 0 ? p[(size_t)(t + 3) * dim + c] : x[(size_t)t * sx + c]);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) if (t0 + i < T) {
        float s = wf[0] * in[i] + wf[1] * in[i + 1] + wf[2] * in[i + 2] + wf[3] * in[i + 3];
        o[(size_t)(t0 + i) * dim + c] = f_bf16(s * sigm(s));
    }
}

extern "C" __global__ void householder_step(
    const B* __restrict__ q, const B* __restrict__ k, const B* __restrict__ v,
    const B* __restrict__ beta_raw, const B* __restrict__ decay_raw,
    const B* __restrict__ a_log, const B* __restrict__ dt_bias,
    float* __restrict__ state, B* __restrict__ out, int T, int H, int V
) {
    constexpr int K = 128, R = 3;
    int h = blockIdx.y, j = 8 * blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (j >= V) return;
    float* sp = state + ((size_t)h * V + j) * K + lane;
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = sp[i * 32];
    float neg_exp_a = -expf(bf16_f(a_log[h])), bias = bf16_f(dt_bias[h]);
    for (int t = 0; t < T; ++t) {
        int th = t * H + h;
        float decay = expf(neg_exp_a * softplus_exact(bf16_f(decay_raw[th]) + bias));
        #pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= decay;
        #pragma unroll
        for (int u = 0; u < R; ++u) {
            int sub = th * R + u;
            float kr[4], sq = 0.0f, dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kr[i] = bf16_f(k[(size_t)sub * K + i * 32 + lane]);
                sq += kr[i] * kr[i]; dot += s[i] * kr[i];
            }
            float inv = rsqrtf(warp_sum(sq) + 1e-6f);
            float err = bf16_f(v[(size_t)sub * V + j]) - warp_sum(dot) * inv;
            float sc = sigm(bf16_f(beta_raw[sub])) * err * inv;
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[i] = fmaf(sc, kr[i], s[i]);
        }
        float q_sq = 0.0f, q_dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float qv = bf16_f(q[(size_t)th * K + i * 32 + lane]);
            q_sq += qv * qv; q_dot += qv * s[i];
        }
        float z = warp_sum(q_dot) * rsqrtf((float)K * (warp_sum(q_sq) + 1e-6f));
        if (lane == 0) out[(size_t)th * V + j] = f_bf16(z);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sp[i * 32] = s[i];
}

// Per token and head, the parts of the recurrence that do not depend on the state:
// [decay, beta0..2 | inv0..2, qinv | g01, g02, g12, 0 | qk0..2, 0] with unit-norm keys. One warp a head.
extern "C" __global__ void householder_prep(
    const B* __restrict__ q, const B* __restrict__ k, const B* __restrict__ beta_raw, const B* __restrict__ decay_raw,
    const B* __restrict__ a_log, const B* __restrict__ dt_bias, float4* __restrict__ out, int T, int H
) {
    int t = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (t >= T || h >= H) return;
    int th = t * H + h;
    float kv[3][4], qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qv[i] = bf16_f(q[(size_t)th * 128 + lane * 4 + i]);
        #pragma unroll
        for (int u = 0; u < 3; ++u) kv[u][i] = bf16_f(k[((size_t)th * 3 + u) * 128 + lane * 4 + i]);
    }
    float s[10];
    #pragma unroll
    for (int j = 0; j < 10; ++j) s[j] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = kv[0][i], b = kv[1][i], c = kv[2][i], d = qv[i];
        s[0] += a * a; s[1] += b * b; s[2] += c * c; s[3] += d * d;
        s[4] += a * b; s[5] += a * c; s[6] += b * c;
        s[7] += d * a; s[8] += d * b; s[9] += d * c;
    }
    #pragma unroll
    for (int j = 0; j < 10; ++j) s[j] = warp_sum(s[j]);
    if (lane) return;
    float n0 = rsqrtf(s[0] + 1e-6f), n1 = rsqrtf(s[1] + 1e-6f), n2 = rsqrtf(s[2] + 1e-6f);
    float decay = expf(-expf(bf16_f(a_log[h])) * softplus_exact(bf16_f(decay_raw[th]) + bf16_f(dt_bias[h])));
    float4* o = out + (size_t)th * 4;
    o[0] = make_float4(decay, sigm(bf16_f(beta_raw[th * 3])), sigm(bf16_f(beta_raw[th * 3 + 1])), sigm(bf16_f(beta_raw[th * 3 + 2])));
    o[1] = make_float4(n0, n1, n2, rsqrtf(128.0f * (s[3] + 1e-6f)));
    o[2] = make_float4(s[4] * n0 * n1, s[5] * n0 * n2, s[6] * n1 * n2, 0.0f);
    o[3] = make_float4(s[7] * n0, s[8] * n1, s[9] * n2, 0.0f);
}

// The recurrence of householder_step with its four reductions batched. Gram terms replace the
// intermediate states.
extern "C" __global__ void householder_scan(
    const B* __restrict__ q, const B* __restrict__ k, const B* __restrict__ v, const float4* __restrict__ prep,
    float* __restrict__ state, B* __restrict__ out, int T, int H, int V
) {
    int h = blockIdx.y, j = (blockDim.x >> 5) * blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (j >= V) return;
    float4* sp = (float4*)(state + ((size_t)h * V + j) * 128) + lane;
    float4 s4 = *sp;
    float s[4] = {s4.x, s4.y, s4.z, s4.w};
    ScanInput cur;
    #define SCAN_LOAD(d, tt) { size_t th_ = (size_t)(tt) * H + h; \
        d.q = ((const uint2*)(q + th_ * 128))[lane]; \
        for (int u = 0; u < 3; ++u) { d.k[u] = ((const uint2*)(k + (th_ * 3 + u) * 128))[lane]; d.v[u] = v[(th_ * 3 + u) * V + j]; } \
        for (int u = 0; u < 4; ++u) d.p[u] = prep[th_ * 4 + u]; }
    for (int t = 0; t < T; ++t) {
        SCAN_LOAD(cur, t)
        float kv[3][4], d[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int u = 0; u < 3; ++u) { kv[u][i] = bf16_f(((const B*)&cur.k[u])[i]); d[u] = fmaf(s[i], kv[u][i], d[u]); }
            d[3] = fmaf(s[i], bf16_f(((const B*)&cur.q)[i]), d[3]);
        }
        // Four sums in ten shuffles: two rounds leave one sum in each lane of a group of four.
        bool b0 = lane & 1, b1 = lane & 2;
        float x0 = (b0 ? d[1] : d[0]) + __shfl_xor_sync(0xffffffffu, b0 ? d[0] : d[1], 1);
        float x1 = (b0 ? d[3] : d[2]) + __shfl_xor_sync(0xffffffffu, b0 ? d[2] : d[3], 1);
        float y = (b1 ? x1 : x0) + __shfl_xor_sync(0xffffffffu, b1 ? x0 : x1, 2);
        y += __shfl_xor_sync(0xffffffffu, y, 4);
        y += __shfl_xor_sync(0xffffffffu, y, 8);
        y += __shfl_xor_sync(0xffffffffu, y, 16);
        #pragma unroll
        for (int u = 0; u < 4; ++u) d[u] = __shfl_sync(0xffffffffu, y, u);
        float decay = cur.p[0].x;
        float c0 = cur.p[0].y * (bf16_f(cur.v[0]) - decay * d[0] * cur.p[1].x);
        float c1 = cur.p[0].z * (bf16_f(cur.v[1]) - decay * d[1] * cur.p[1].y - c0 * cur.p[2].x);
        float c2 = cur.p[0].w * (bf16_f(cur.v[2]) - decay * d[2] * cur.p[1].z - c0 * cur.p[2].y - c1 * cur.p[2].z);
        float z = (decay * d[3] + c0 * cur.p[3].x + c1 * cur.p[3].y + c2 * cur.p[3].z) * cur.p[1].w;
        c0 *= cur.p[1].x; c1 *= cur.p[1].y; c2 *= cur.p[1].z;
        #pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = decay * s[i] + c0 * kv[0][i] + c1 * kv[1][i] + c2 * kv[2][i];
        if (lane == 0) out[((size_t)t * H + h) * V + j] = f_bf16(z);
    }
    #undef SCAN_LOAD
    *sp = make_float4(s[0], s[1], s[2], s[3]);
}

extern "C" __global__ void gate_norm(
    B* __restrict__ out, const B* __restrict__ gate, const B* __restrict__ norm, int T, int H, int V
) {
    int th = blockIdx.x, i = threadIdx.x;
    if (th >= T * H) return;
    int h = th % H;
    size_t idx = (size_t)th * V + i;
    float g = bf16_f(gate[idx]), x = bf16_f(out[idx]) * (g * sigm(g));
    __shared__ float s[2];
    float sq = warp_sum(x * x);
    if ((i & 31) == 0) s[i >> 5] = sq;
    __syncthreads();
    out[idx] = f_bf16(x * rsqrtf((s[0] + s[1]) / (float)V + 1e-5f) * bf16_f(norm[h * V + i]));
}
