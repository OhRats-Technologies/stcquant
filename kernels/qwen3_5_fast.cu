// Fast fused CUDA C++ kernels for Qwen3.5 (hybrid GatedDeltaNet + gated GQA).
// Supports all Qwen3.5 dense geometries (0.8B, 2B, 4B, 9B, ...) sharing head dims
// (GDN D=128, conv W=4, Attn D=256, partial RoPE=64).
// Compiled with NVRTC and launched by water/qwen3_5_kernels.py.
// Every kernel takes T consecutive tokens: 1 to decode, a chunk of the prompt to prefill.

#include <cuda_bf16.h>

typedef int int32_t;

static constexpr int Q35_GDN_D = 128;
static constexpr int Q35_GDN_CONV_W = 4;

static constexpr int Q35_ATTN_D = 256;
static constexpr int Q35_ROPE_D = 64;

__device__ __forceinline__ float q35_bf16_r(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

// ----------------------------------------------------------------------------
// 1. Fused in_proj_[a, b] GEMV: (T, K) x (out_cols, K)^T -> (T, out_cols) BF16
//    Grid: T * (out_cols + 1) / 2 blocks, 64 threads (2 warps per block, 1 output col per warp).
// ----------------------------------------------------------------------------
extern "C" __global__ void qwen35_gdn_ab_proj_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ OUT,
    int K,
    int out_cols)
{
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_blocks = (out_cols + 1) >> 1;
    const int t = blockIdx.x / col_blocks;
    const int col = ((blockIdx.x - t * col_blocks) << 1) + wid;
    if (col >= out_cols) return;

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(X + (size_t)t * K);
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
    if (lane == 0) OUT[(size_t)t * out_cols + col] = __float2bfloat16(acc);
}

// ----------------------------------------------------------------------------
// 2. Fused GDN causal conv1d (W=4) + SiLU + beta/g gate computation, window held in registers
//    Grid: (ceil(gdn_c / 256) + 1) blocks, 256 threads.
// ----------------------------------------------------------------------------
extern "C" __global__ void qwen35_gdn_conv_gate_kernel(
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
    int gdn_hv,
    int T,
    int qkv_stride)
{
    const int gdn_kd = gdn_hk * Q35_GDN_D;
    const int gdn_vd = gdn_hv * Q35_GDN_D;
    const int gdn_c = 2 * gdn_kd + gdn_vd;
    const int cblocks = (gdn_c + 255) >> 8;
    if (blockIdx.x == cblocks) {
        const int h = threadIdx.x;
        if (h >= gdn_hv) return;
        const float bias = dt_bias[h];
        const float neg_a = -expf(A_log[h]);
        for (int t = 0; t < T; ++t) {
            const __nv_bfloat16* ab = AB + (size_t)t * (2 * gdn_hv);
            const float av = __bfloat162float(ab[h]);
            const float bv = __bfloat162float(ab[gdn_hv + h]);
            beta_out[(size_t)t * gdn_hv + h] = __float2bfloat16(1.0f / (1.0f + expf(-bv)));
            const float x = av + bias;
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            g_out[(size_t)t * gdn_hv + h] = neg_a * sp;
        }
        return;
    }

    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= gdn_c) return;

    __nv_bfloat16* cs = conv_state + (size_t)c * Q35_GDN_CONV_W;
    const __nv_bfloat16* cw = weight + (size_t)c * Q35_GDN_CONV_W;
    const float cw0 = __bfloat162float(cw[0]), cw1 = __bfloat162float(cw[1]);
    const float cw2 = __bfloat162float(cw[2]), cw3 = __bfloat162float(cw[3]);
    __nv_bfloat16 w0 = cs[0], w1 = cs[1], w2 = cs[2], xn = cs[3];

    __nv_bfloat16* out;
    int out_stride;
    if (c < gdn_kd) {
        out = Q_out + c;
        out_stride = gdn_kd;
    } else if (c < 2 * gdn_kd) {
        out = K_out + (c - gdn_kd);
        out_stride = gdn_kd;
    } else {
        out = V_out + (c - 2 * gdn_kd);
        out_stride = gdn_vd;
    }
    for (int t = 0; t < T; ++t) {
        w0 = w1;
        w1 = w2;
        w2 = xn;
        xn = QKV[(size_t)t * qkv_stride + c];
        float acc = cw0 * __bfloat162float(w0)
                  + cw1 * __bfloat162float(w1)
                  + cw2 * __bfloat162float(w2)
                  + cw3 * __bfloat162float(xn);
        acc = acc / (1.0f + expf(-acc));
        out[(size_t)t * out_stride] = __float2bfloat16(acc);
    }
    cs[0] = w0;
    cs[1] = w1;
    cs[2] = w2;
    cs[3] = xn;
}

// ----------------------------------------------------------------------------
// 3. Register-resident T-step GDN recurrence + fused SiLU-gated RMSNorm
//    Matches Qwen3_5GatedDeltaNet + Qwen3_5RMSNormGated (activation="silu").
//    Grid: gdn_hv blocks (1 per HV head), 256 threads (2 halves of 64 K-rows).
// ----------------------------------------------------------------------------
extern "C" __global__ void qwen35_gdn_recurrent_silu_norm_kernel(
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
    int gdn_hv,
    int T,
    int z_stride)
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

    for (int t = 0; t < T; ++t) {
        const size_t row_h = (size_t)t * gdn_hk + i_h;
        const size_t row_hv = (size_t)t * gdn_hv + i_hv;
        const __nv_bfloat16* k_src = K_cur + row_h * Q35_GDN_D;
        const __nv_bfloat16* q_src = Q + row_h * Q35_GDN_D;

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

        const float decay = expf(G_cur[row_hv]);
        const float beta = __bfloat162float(B_cur[row_hv]);
        const float v_val = __bfloat162float(V_cur[row_hv * Q35_GDN_D + v_col]);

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
            const float gv = __bfloat162float(Z_cur[(size_t)t * z_stride + (size_t)i_hv * Q35_GDN_D + v_col]);
            const float silu_g = gv / (1.0f + expf(-gv));
            O_out[row_hv * Q35_GDN_D + v_col] = __float2bfloat16(hv_val * silu_g);
        }
        __syncthreads();  // the next token overwrites the shared buffers
    }

    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        S_head[(size_t)(k0 + j) * Q35_GDN_D + v_col] = h[j];
    }
}

// ----------------------------------------------------------------------------
// 4. Full-attention QKV prep: zero-centered QK RMSNorm + partial RoPE (64)
//    + gate extract + direct KV cache scatter (H_q=attn_h, H_kv=attn_hkv, D=256).
//    Grid: T * (attn_h + 2 * attn_hkv) blocks, 256 threads. Tokens take consecutive cache rows from *past_ptr.
// ----------------------------------------------------------------------------
extern "C" __global__ void qwen35_attn_qkv_prep_kernel(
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
    int attn_hkv,
    int kv_stride,
    int qg_stride)
{
    const int blocks = attn_h + 2 * attn_hkv;
    const int t = blockIdx.x / blocks;
    const int bid = blockIdx.x - t * blocks;
    const int d = threadIdx.x;
    const int lane = d & 31, wid = d >> 5;
    const int pos = *past_ptr + t;
    QG_in += (size_t)t * qg_stride;
    K_in += (size_t)t * kv_stride;
    V_in += (size_t)t * kv_stride;
    Q_out += (size_t)t * attn_h * Q35_ATTN_D;
    gate_out += (size_t)t * attn_h * Q35_ATTN_D;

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
