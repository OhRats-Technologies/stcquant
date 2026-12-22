// Fast fused CUDA C++ kernels for Qwen3.5 (hybrid GatedDeltaNet + gated GQA).
// Supports all Qwen3.5 dense geometries (0.8B, 2B, 4B, 9B, ...) sharing head dims
// (GDN D=128, conv W=4, Attn D=256, partial RoPE=64).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

static constexpr int Q35_GDN_D = 128;
static constexpr int Q35_GDN_CONV_W = 4;

static constexpr int Q35_ATTN_D = 256;
static constexpr int Q35_ROPE_D = 64;

__device__ __forceinline__ float q35_bf16_r(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

// ----------------------------------------------------------------------------
// 1. Fused in_proj_[a, b] GEMV: (1, K) x (out_cols, K)^T -> (1, out_cols) BF16
//    Grid: (out_cols + 1) / 2 blocks, 64 threads (2 warps per block, 1 output col per warp).
// ----------------------------------------------------------------------------
__global__ void qwen35_gdn_ab_proj_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ OUT,
    int K,
    int out_cols)
{
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = (blockIdx.x << 1) + wid;
    if (col >= out_cols) return;

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(X);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(W + (size_t)col * K);
    const int K2 = K >> 1;

    float acc = 0.0f;
    for (int i = lane; i < K2; i += 32) {
        float2 xf = __bfloat1622float2(x2[i]);
        float2 wf = __bfloat1622float2(w2[i]);
        acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) OUT[col] = __float2bfloat16(acc);
}

// ----------------------------------------------------------------------------
// 2. Fused 1-step GDN causal conv1d (W=4) + SiLU + beta/g gate computation
//    Grid: (ceil(gdn_c / 256) + 1) blocks, 256 threads.
// ----------------------------------------------------------------------------
__global__ void qwen35_gdn_conv_gate_kernel(
    const __nv_bfloat16* __restrict__ QKV,
    const __nv_bfloat16* __restrict__ AB,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ Q_out,
    __nv_bfloat16* __restrict__ K_out,
    __nv_bfloat16* __restrict__ V_out,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ beta_out,
    float* __restrict__ g_out,
    int gdn_hk,
    int gdn_hv)
{
    const int gdn_kd = gdn_hk * Q35_GDN_D;
    const int gdn_vd = gdn_hv * Q35_GDN_D;
    const int gdn_c = 2 * gdn_kd + gdn_vd;
    const int cblocks = (gdn_c + 255) >> 8;
    if (blockIdx.x == cblocks) {
        const int h = threadIdx.x;
        if (h < gdn_hv) {
            const float av = __bfloat162float(AB[h]);
            const float bv = __bfloat162float(AB[gdn_hv + h]);
            beta_out[h] = __float2bfloat16(1.0f / (1.0f + expf(-bv)));
            const float x = av + dt_bias[h];
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            g_out[h] = -expf(A_log[h]) * sp;
        }
        return;
    }

    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= gdn_c) return;

    __nv_bfloat16* cs = conv_state + (size_t)c * Q35_GDN_CONV_W;
    const __nv_bfloat16 w0 = cs[1];
    const __nv_bfloat16 w1 = cs[2];
    const __nv_bfloat16 w2 = cs[3];
    const __nv_bfloat16 xn = QKV[c];

    cs[0] = w0;
    cs[1] = w1;
    cs[2] = w2;
    cs[3] = xn;

    const __nv_bfloat16* cw = weight + (size_t)c * Q35_GDN_CONV_W;
    float acc = __bfloat162float(cw[0]) * __bfloat162float(w0)
              + __bfloat162float(cw[1]) * __bfloat162float(w1)
              + __bfloat162float(cw[2]) * __bfloat162float(w2)
              + __bfloat162float(cw[3]) * __bfloat162float(xn);
    acc = acc / (1.0f + expf(-acc));
    const __nv_bfloat16 outv = __float2bfloat16(acc);

    if (c < gdn_kd) {
        Q_out[c] = outv;
    } else if (c < 2 * gdn_kd) {
        K_out[c - gdn_kd] = outv;
    } else {
        V_out[c - 2 * gdn_kd] = outv;
    }
}

// ----------------------------------------------------------------------------
// 3. Register-resident 1-step GDN recurrence + fused SiLU-gated RMSNorm
//    Matches Qwen3_5GatedDeltaNet + Qwen3_5RMSNormGated (activation="silu").
//    Grid: gdn_hv blocks (1 per HV head), 256 threads (2 halves of 64 K-rows).
// ----------------------------------------------------------------------------
__global__ void qwen35_gdn_recurrent_silu_norm_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cur,
    const __nv_bfloat16* __restrict__ V_cur,
    const __nv_bfloat16* __restrict__ Z_cur,
    const float* __restrict__ G_cur,
    const __nv_bfloat16* __restrict__ B_cur,
    float* __restrict__ S,
    const float* __restrict__ NW,
    float norm_eps,
    __nv_bfloat16* __restrict__ O_out,
    float q_scale,
    int gdn_hk,
    int gdn_hv)
{
    const int i_hv = blockIdx.x;
    if (i_hv >= gdn_hv) return;
    const int g_ratio = gdn_hv / gdn_hk;
    const int i_h = i_hv / g_ratio;
    const int tid = threadIdx.x;
    const int v_col = tid & 127;
    const int kw = tid >> 7;
    const int k0 = kw * 64;

    float* S_head = S + (size_t)i_hv * (Q35_GDN_D * Q35_GDN_D);
    float h[64];
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        h[j] = S_head[(size_t)(k0 + j) * Q35_GDN_D + v_col];
    }

    __shared__ float s_k[Q35_GDN_D];
    __shared__ float s_q[Q35_GDN_D];
    __shared__ float s_part[Q35_GDN_D];
    __shared__ float s_nred[4];

    const __nv_bfloat16* k_src = K_cur + (size_t)i_h * Q35_GDN_D;
    const __nv_bfloat16* q_src = Q + (size_t)i_h * Q35_GDN_D;

    if (kw == 0) {
        const int lane = v_col & 31, wid = v_col >> 5;
        float kv = __bfloat162float(k_src[v_col]);
        float ss = kv * kv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) s_nred[wid] = ss;
    }
    __syncthreads();
    if (kw == 0) {
        const float tot = s_nred[0] + s_nred[1] + s_nred[2] + s_nred[3];
        s_k[v_col] = __bfloat162float(k_src[v_col]) * rsqrtf(tot + 1e-6f);
    }
    __syncthreads();

    if (kw == 0) {
        const int lane = v_col & 31, wid = v_col >> 5;
        float qv = __bfloat162float(q_src[v_col]);
        float ss = qv * qv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) s_nred[wid] = ss;
    }
    __syncthreads();
    if (kw == 0) {
        const float tot = s_nred[0] + s_nred[1] + s_nred[2] + s_nred[3];
        s_q[v_col] = __bfloat162float(q_src[v_col]) * rsqrtf(tot + 1e-6f) * q_scale;
    }
    __syncthreads();

    const float decay = expf(G_cur[i_hv]);
    const float beta = __bfloat162float(B_cur[i_hv]);
    const float v_val = __bfloat162float(V_cur[(size_t)i_hv * Q35_GDN_D + v_col]);

    float dot_k = 0.0f;
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        h[j] *= decay;
        dot_k = fmaf(h[j], s_k[k0 + j], dot_k);
    }
    if (kw == 1) s_part[v_col] = dot_k;
    __syncthreads();
    if (kw == 0) s_part[v_col] = dot_k + s_part[v_col];
    __syncthreads();
    const float delta = beta * (v_val - s_part[v_col]);

    float dot_q = 0.0f;
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        h[j] = fmaf(s_k[k0 + j], delta, h[j]);
        S_head[(size_t)(k0 + j) * Q35_GDN_D + v_col] = h[j];
        dot_q = fmaf(h[j], s_q[k0 + j], dot_q);
    }
    if (kw == 1) s_part[v_col] = dot_q;
    __syncthreads();

    if (kw == 0) {
        const float ov = q35_bf16_r(dot_q + s_part[v_col]);
        const int lane = v_col & 31, wid = v_col >> 5;
        float ss = ov * ov;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) s_nred[wid] = ss;
        s_part[v_col] = ov;
    }
    __syncthreads();
    if (kw == 0) {
        const float tot = s_nred[0] + s_nred[1] + s_nred[2] + s_nred[3];
        const float rs = rsqrtf(tot / 128.0f + norm_eps);
        const float xh = q35_bf16_r(s_part[v_col] * rs);
        const float hv_val = NW[v_col] * xh;
        const float gv = __bfloat162float(Z_cur[(size_t)i_hv * Q35_GDN_D + v_col]);
        const float silu_g = gv / (1.0f + expf(-gv));
        O_out[(size_t)i_hv * Q35_GDN_D + v_col] = __float2bfloat16(hv_val * silu_g);
    }
}

// ----------------------------------------------------------------------------
// 4. Full-attention QKV prep: zero-centered QK RMSNorm + partial RoPE (64)
//    + gate extract + direct KV cache scatter (H_q=attn_h, H_kv=attn_hkv, D=256).
//    Grid: (attn_h + 2 * attn_hkv) blocks, 256 threads.
// ----------------------------------------------------------------------------
__global__ void qwen35_attn_qkv_prep_kernel(
    const __nv_bfloat16* __restrict__ QG_in,
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int32_t* __restrict__ past_ptr,
    __nv_bfloat16* __restrict__ Q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ K_cache,
    __nv_bfloat16* __restrict__ V_cache,
    float eps,
    int max_seq,
    int attn_h,
    int attn_hkv)
{
    const int bid = blockIdx.x;
    const int d = threadIdx.x;
    const int lane = d & 31, wid = d >> 5;
    const int pos = *past_ptr;

    __shared__ float sm[8];
    __shared__ float s_rope[Q35_ROPE_D];

    if (bid < attn_h) {
        const __nv_bfloat16* q_src = QG_in + (size_t)bid * 512;
        const __nv_bfloat16* g_src = q_src + Q35_ATTN_D;
        gate_out[(size_t)bid * Q35_ATTN_D + d] = g_src[d];

        float v = __bfloat162float(q_src[d]);
        float ss = v * v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = (d < 8) ? sm[d] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_down_sync(0xffu, tot, o);
        if (d == 0) sm[0] = rsqrtf(tot / 256.0f + eps);
        __syncthreads();
        float qn = q35_bf16_r(v * sm[0] * q_norm_w[d]);
        if (d < Q35_ROPE_D) s_rope[d] = qn;
        __syncthreads();
        if (d < Q35_ROPE_D) {
            float c = cos_table[(size_t)pos * Q35_ROPE_D + d];
            float s = sin_table[(size_t)pos * Q35_ROPE_D + d];
            float rot = (d < 32) ? (-s_rope[d + 32]) : s_rope[d - 32];
            qn = qn * c + rot * s;
        }
        Q_out[(size_t)bid * Q35_ATTN_D + d] = __float2bfloat16(qn);
    } else if (bid < attn_h + attn_hkv) {
        const int kvh = bid - attn_h;
        const __nv_bfloat16* k_src = K_in + (size_t)kvh * Q35_ATTN_D;
        float v = __bfloat162float(k_src[d]);
        float ss = v * v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = (d < 8) ? sm[d] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_down_sync(0xffu, tot, o);
        if (d == 0) sm[0] = rsqrtf(tot / 256.0f + eps);
        __syncthreads();
        float kn = q35_bf16_r(v * sm[0] * k_norm_w[d]);
        if (d < Q35_ROPE_D) s_rope[d] = kn;
        __syncthreads();
        if (d < Q35_ROPE_D) {
            float c = cos_table[(size_t)pos * Q35_ROPE_D + d];
            float s = sin_table[(size_t)pos * Q35_ROPE_D + d];
            float rot = (d < 32) ? (-s_rope[d + 32]) : s_rope[d - 32];
            kn = kn * c + rot * s;
        }
        K_cache[((size_t)kvh * max_seq + pos) * Q35_ATTN_D + d] = __float2bfloat16(kn);
    } else {
        const int kvh = bid - (attn_h + attn_hkv);
        V_cache[((size_t)kvh * max_seq + pos) * Q35_ATTN_D + d] = V_in[(size_t)kvh * Q35_ATTN_D + d];
    }
}

extern "C" {

void launch_qwen35_gdn_ab_proj(
    const void* X, const void* W, void* OUT, int K, int out_cols, void* stream)
{
    const int grid = (out_cols + 1) >> 1;
    qwen35_gdn_ab_proj_kernel<<<grid, 64, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)X, (const __nv_bfloat16*)W, (__nv_bfloat16*)OUT, K, out_cols);
}

void launch_qwen35_gdn_conv_gate(
    const void* QKV, const void* AB, void* conv_state, const void* weight,
    void* Q_out, void* K_out, void* V_out,
    const void* A_log, const void* dt_bias, void* beta_out, void* g_out,
    int gdn_hk, int gdn_hv, void* stream)
{
    const int gdn_c = (2 * gdn_hk + gdn_hv) * Q35_GDN_D;
    const int cblocks = (gdn_c + 255) >> 8;
    qwen35_gdn_conv_gate_kernel<<<cblocks + 1, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)QKV, (const __nv_bfloat16*)AB,
        (__nv_bfloat16*)conv_state, (const __nv_bfloat16*)weight,
        (__nv_bfloat16*)Q_out, (__nv_bfloat16*)K_out, (__nv_bfloat16*)V_out,
        (const float*)A_log, (const float*)dt_bias,
        (__nv_bfloat16*)beta_out, (float*)g_out, gdn_hk, gdn_hv);
}

void launch_qwen35_gdn_recurrent_silu_norm(
    const void* Q, const void* K_cur, const void* V_cur, const void* Z_cur,
    const void* G_cur, const void* B_cur, void* S, const void* NW,
    float norm_eps, void* O_out, float q_scale, int gdn_hk, int gdn_hv, void* stream)
{
    qwen35_gdn_recurrent_silu_norm_kernel<<<gdn_hv, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K_cur,
        (const __nv_bfloat16*)V_cur, (const __nv_bfloat16*)Z_cur,
        (const float*)G_cur, (const __nv_bfloat16*)B_cur,
        (float*)S, (const float*)NW, norm_eps, (__nv_bfloat16*)O_out, q_scale,
        gdn_hk, gdn_hv);
}

void launch_qwen35_attn_qkv_prep(
    const void* QG_in, const void* K_in, const void* V_in,
    const void* q_norm_w, const void* k_norm_w,
    const void* cos_table, const void* sin_table,
    const void* past_ptr,
    void* Q_out, void* gate_out, void* K_cache, void* V_cache,
    float eps, int max_seq, int attn_h, int attn_hkv, void* stream)
{
    qwen35_attn_qkv_prep_kernel<<<attn_h + 2 * attn_hkv, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)QG_in, (const __nv_bfloat16*)K_in, (const __nv_bfloat16*)V_in,
        (const float*)q_norm_w, (const float*)k_norm_w,
        (const float*)cos_table, (const float*)sin_table,
        (const int32_t*)past_ptr,
        (__nv_bfloat16*)Q_out, (__nv_bfloat16*)gate_out,
        (__nv_bfloat16*)K_cache, (__nv_bfloat16*)V_cache,
        eps, max_seq, attn_h, attn_hkv);
}

}  // extern "C"
