"""Faster NemoChonk kernels: int8 LM head, one-pass wide residual step, batched GDP recurrence."""
from __future__ import annotations

from typing import Tuple

import torch

HEAD_GROUP = 512

FAST_CUDA_SRC = r"""
// logits = W x, W int8 [V, H] with one scale for each row and 512-column group. 8 warps, 4 rows a warp.
extern "C" __global__ void lm_head_i8(
    const B* __restrict__ x, const signed char* __restrict__ w, const float* __restrict__ sc,
    float* __restrict__ out, int V, int H
) {
    __shared__ float sx[8192];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ng = H / 512;
    for (int i = tid; i < H; i += 256) sx[i] = bf16_f(x[i]);
    __syncthreads();
    for (int r0 = (blockIdx.x * 8 + warp) * 4; r0 < V; r0 += gridDim.x * 32) {
        float acc[4] = {0, 0, 0, 0};
        for (int g = 0; g < ng; ++g) {
            const float4* xp = (const float4*)(sx + g * 512 + lane * 16);
            float4 xv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) xv[j] = xp[j];
            int4 wv[4]; float s[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                wv[r] = *(const int4*)(w + (size_t)(r0 + r) * H + g * 512 + lane * 16);
                s[r] = sc[(size_t)(r0 + r) * ng + g];
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int* wi = &wv[r].x;
                float d = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    d = fmaf((float)(signed char)(wi[j]), xv[j].x, d);
                    d = fmaf((float)(signed char)(wi[j] >> 8), xv[j].y, d);
                    d = fmaf((float)(signed char)(wi[j] >> 16), xv[j].z, d);
                    d = fmaf((float)(wi[j] >> 24), xv[j].w, d);
                }
                acc[r] = fmaf(d, s[r], acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) { float v = warp_sum(acc[r]); if (lane == 0) out[r0 + r] = v; }
    }
}

// wide_write_read_bf16 for H = 3072 with 768 threads: one pass over memory, values stay in registers.
extern "C" __global__ void wide_step_h3072_bf16(
    float* __restrict__ r, const B* __restrict__ w_logit, const B* __restrict__ ret_logit,
    const B* __restrict__ upd, const B* __restrict__ extra,
    const B* __restrict__ r1_logit, const B* __restrict__ r1_norm, B* __restrict__ r1_out,
    const B* __restrict__ r2_logit, const B* __restrict__ r2_norm, B* __restrict__ r2_out,
    int has_write, int n_reads, int T, int H
) {
    int t = blockIdx.x, tid = threadIdx.x;
    if (t >= T) return;
    float4* base = (float4*)(r + (size_t)t * 3 * 3072);
    size_t row = (size_t)t * 768;
    float a[3], b[3], w1[3], w2[3];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        a[c] = has_write ? 1.0f - 0.1f * sigm(-bf16_f(ret_logit[c])) : 1.0f;
        b[c] = has_write ? 2.0f * sigm(bf16_f(w_logit[c])) : 0.0f;
        w1[c] = sigm(bf16_f(r1_logit[c]));
        w2[c] = n_reads >= 2 ? sigm(bf16_f(r2_logit[c])) : 0.0f;
    }
    float z1[4], z2[4], sq1 = 0.0f, sq2 = 0.0f;
    #pragma unroll
    for (int p = 0; p < 1; ++p) {
        int i = tid + p * 768;
        float4 v[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) v[c] = base[c * 768 + i];
        if (has_write) {
            uint2 u2 = ((const uint2*)upd)[row + i], e2 = extra ? ((const uint2*)extra)[row + i] : make_uint2(0, 0);
            const B* up = (const B*)&u2; const B* ep = (const B*)&e2;
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                float* f = &v[c].x;
                #pragma unroll
                for (int j = 0; j < 4; ++j) f[j] = fmaf(b[c], bf16_f(up[j]) + bf16_f(ep[j]), a[c] * f[j]);
                base[c * 768 + i] = v[c];
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x0 = (&v[0].x)[j], x1 = (&v[1].x)[j], x2 = (&v[2].x)[j];
            float p1 = w1[0] * x0 + w1[1] * x1 + w1[2] * x2, p2 = w2[0] * x0 + w2[1] * x1 + w2[2] * x2;
            z1[p * 4 + j] = p1; sq1 += p1 * p1;
            z2[p * 4 + j] = p2; sq2 += p2 * p2;
        }
    }
    __shared__ float2 ws[24];
    sq1 = warp_sum(sq1); sq2 = warp_sum(sq2);
    if ((tid & 31) == 0) ws[tid >> 5] = make_float2(sq1, sq2);
    __syncthreads();
    sq1 = 0.0f; sq2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 24; ++i) { sq1 += ws[i].x; sq2 += ws[i].y; }
    sq1 = rsqrtf(sq1 / 3072.0f + 1e-5f); sq2 = rsqrtf(sq2 / 3072.0f + 1e-5f);
    #pragma unroll
    for (int p = 0; p < 1; ++p) {
        int i = tid + p * 768;
        uint2 n2 = ((const uint2*)r1_norm)[i], o2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) ((B*)&o2)[j] = f_bf16(z1[p * 4 + j] * sq1 * bf16_f(((const B*)&n2)[j]));
        ((uint2*)r1_out)[row + i] = o2;
        if (n_reads >= 2) {
            n2 = ((const uint2*)r2_norm)[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) ((B*)&o2)[j] = f_bf16(z2[p * 4 + j] * sq2 * bf16_f(((const B*)&n2)[j]));
            ((uint2*)r2_out)[row + i] = o2;
        }
    }
}

// Causal conv (k = 4) and SiLU for Q(3072), K(9216), V(4608), out of place. The filter only looks
// back three inputs, so blocks split time into segments of 16 tokens. Input rows are `stride` apart
// (0: dense), so slices of a fused projection need no copy. Grid (66, ceil(T / 16)).
extern "C" __global__ void conv_qkv_prefill_bf16(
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

// Per token and head, the parts of the recurrence that do not depend on the state:
// [decay, beta0..2 | inv0..2, qinv | g01, g02, g12, 0 | qk0..2, 0] with unit-norm keys. One warp a head.
extern "C" __global__ void gdp_prep_bf16(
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

struct GdpIn { uint2 k[3], q; float4 p[4]; B v[3]; };

// The recurrence of gdp_step_bf16 with its four reductions batched. Gram terms replace the
// intermediate states.
extern "C" __global__ void gdp_scan_bf16(
    const B* __restrict__ q, const B* __restrict__ k, const B* __restrict__ v, const float4* __restrict__ prep,
    float* __restrict__ state, B* __restrict__ out, int T, int H, int V
) {
    int h = blockIdx.y, j = (blockDim.x >> 5) * blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (j >= V) return;
    float4* sp = (float4*)(state + ((size_t)h * V + j) * 128) + lane;
    float4 s4 = *sp;
    float s[4] = {s4.x, s4.y, s4.z, s4.w};
    GdpIn cur;
    #define GDP_LOAD(d, tt) { size_t th_ = (size_t)(tt) * H + h; \
        d.q = ((const uint2*)(q + th_ * 128))[lane]; \
        for (int u = 0; u < 3; ++u) { d.k[u] = ((const uint2*)(k + (th_ * 3 + u) * 128))[lane]; d.v[u] = v[(th_ * 3 + u) * V + j]; } \
        for (int u = 0; u < 4; ++u) d.p[u] = prep[th_ * 4 + u]; }
    for (int t = 0; t < T; ++t) {
        GDP_LOAD(cur, t)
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
    #undef GDP_LOAD
    *sp = make_float4(s[0], s[1], s[2], s[3]);
}
"""

FAST_KERNEL_NAMES = ("conv_qkv_prefill_bf16", "lm_head_i8", "wide_step_h3072_bf16", "gdp_prep_bf16", "gdp_scan_bf16")


def quantize_head(weight: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Int8 rows with one scale per 512 columns. Halves the bytes the head reads for each token."""
    v, h = weight.shape
    w8 = torch.empty((v, h), device=device, dtype=torch.int8)
    scale = torch.empty((v, h // HEAD_GROUP), device=device, dtype=torch.float32)
    for a in range(0, v, 8192):
        w = weight[a:a + 8192].to(device).float().view(-1, h // HEAD_GROUP, HEAD_GROUP)
        s = w.abs().amax(-1).clamp_min_(1e-12) / 127.0
        w8[a:a + 8192] = (w / s[..., None]).round_().to(torch.int8).view(-1, h)
        scale[a:a + 8192] = s
    return w8, scale
