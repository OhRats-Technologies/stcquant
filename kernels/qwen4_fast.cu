#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

constexpr int GDN_CONV_W = 4;
constexpr int PLE_CONV_W = 4;
constexpr int PLE_STATE_LEN = 9; // (4 - 1) * 3

__device__ __forceinline__ float bf16_r(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// ============================================================================
// 1. Grouped Centered RMSNorm: (T, 4, 2048) -> (T, 4, 2048)
//    w_folded is pre-folded (1.0f + weight) in float32 (8192,).
//    Grid: (T * 4), Block: 256 threads (each thread owns 8 elements).
// ============================================================================
__global__ void qwen4_hc_norm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ W_folded,
    __nv_bfloat16* __restrict__ OUT,
    float eps, int T)
{
    const int row = blockIdx.x; // 0 .. T*4 - 1
    if (row >= T * 4) return;
    const int s = row & 3;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;

    const __nv_bfloat16* xr = X + (size_t)row * 2048;
    const float* wr = W_folded + (size_t)s * 2048;
    __nv_bfloat16* yr = OUT + (size_t)row * 2048;

    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid + i * 256;
        v[i] = __bfloat162float(xr[idx]);
        ss += v[i] * v[i];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    if (tid < 8) tot = sm[tid];
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_down_sync(0xffu, tot, o);
    if (tid == 0) sm[0] = rsqrtf(tot / 2048.0f + eps);
    __syncthreads();
    const float rs = sm[0];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid + i * 256;
        yr[idx] = __float2bfloat16(v[i] * rs * wr[idx]);
    }
}

// ============================================================================
// 2. Hyper-Connection Mix Reduce:
//    mixed[t, d] = 0.25 * sum_{s=0..3} sigmoid(up[t, s, d]) * normed[t, s, d]
// ============================================================================
__global__ void qwen4_hc_mix_kernel(
    const __nv_bfloat16* __restrict__ UP,
    const __nv_bfloat16* __restrict__ NORMED,
    __nv_bfloat16* __restrict__ MIXED,
    int T)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 2048) return;
    const int t = idx >> 11;
    const int d = idx & 2047;
    const size_t base = (size_t)t * 8192 + d;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float u = __bfloat162float(UP[base + s * 2048]);
        float n = __bfloat162float(NORMED[base + s * 2048]);
        float w = 1.0f / (1.0f + expf(-u));
        acc += w * n;
    }
    MIXED[idx] = __float2bfloat16(acc * 0.25f);
}


// ============================================================================
// 2b. Fast Hyper-Connection Inject Logits: (T, 8192) @ (4, 8192)^T -> (T, 4)
//     Replaces slow cuBLAS 64x64 WMMA (77 us/call) with 1.5 us coalesced dot!
//     Grid: (T * 4) blocks, 256 threads (32 elements/thread = 8192).
// ============================================================================
__global__ void qwen4_hc_inj_proj_kernel(
    const __nv_bfloat16* __restrict__ NORMED,    // (T, 8192)
    const __nv_bfloat16* __restrict__ INJ_W,     // (4, 8192)
    __nv_bfloat16* __restrict__ INJ_OUT,         // (T, 4)
    int T)
{
    const int bid = blockIdx.x;
    if (bid >= T * 4) return;
    const int t = bid >> 2;
    const int s = bid & 3;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(NORMED + (size_t)t * 8192);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(INJ_W + (size_t)s * 8192);

    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = tid + i * 256; // 0..4095 half2s = 8192 bf16s
        float2 xf = __bfloat1622float2(x2[idx]);
        float2 wf = __bfloat1622float2(w2[idx]);
        acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid < 8) {
        float tot = sm[tid];
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_down_sync(0xffu, tot, o);
        if (tid == 0) INJ_OUT[bid] = __float2bfloat16(tot);
    }
}

// ============================================================================
// 3. Hyper-Connection Inject (in-place on streams):
//    streams[t, s, d] += (2 * sigmoid(inj_logits[t, s] * 0.25)) * block_out[t, d]
// ============================================================================
__global__ void qwen4_hc_inject_kernel(
    __nv_bfloat16* __restrict__ STREAMS,
    const __nv_bfloat16* __restrict__ BLOCK_OUT,
    const __nv_bfloat16* __restrict__ INJ_LOGITS, // (T, 4)
    int T)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 8192) return;
    const int t = idx >> 13;
    const int rem = idx & 8191;
    const int s = rem >> 11;
    const int d = rem & 2047;
    float lg = __bfloat162float(INJ_LOGITS[(size_t)t * 4 + s]) * 0.25f;
    float iw = 2.0f / (1.0f + expf(-lg));
    float bo = __bfloat162float(BLOCK_OUT[(size_t)t * 2048 + d]);
    float st = __bfloat162float(STREAMS[idx]);
    STREAMS[idx] = __float2bfloat16(st + iw * bo);
}

// ============================================================================
// 4. Deferred-Commit Multi-Token GDN Causal Conv1d + SiLU + Beta/G Gates
//    Proved in STCQuant.ParetoWall (conv_deferred_commit_exact).
//    Supports both commit_now=0 (speculative verify with r_prev_ptr) and commit_now=1 (prefill/AR).
// ============================================================================
__global__ void qwen4_gdn_conv_gate_deferred_kernel(
    const __nv_bfloat16* __restrict__ QKV,       // (T, 8192)
    const __nv_bfloat16* __restrict__ AB,        // (T, 64) [a(32), b(32)]
    __nv_bfloat16* __restrict__ conv_state,      // (8192, 4)
    __nv_bfloat16* __restrict__ prev_x,          // (MAX_T, 8192)
    const int32_t* __restrict__ r_prev_ptr,      // device scalar in [0, MAX_T]
    const __nv_bfloat16* __restrict__ weight,    // (8192, 4)
    __nv_bfloat16* __restrict__ Q_out,           // (T, 2048)
    __nv_bfloat16* __restrict__ K_out,           // (T, 2048)
    __nv_bfloat16* __restrict__ V_out,           // (T, 4096)
    const float* __restrict__ A_log,             // (32,) float32
    const float* __restrict__ dt_bias,           // (32,) float32
    __nv_bfloat16* __restrict__ beta_out,        // (T, 32)
    float* __restrict__ g_out,                   // (T, 32)
    int T, int commit_now)
{
    constexpr int C = 8192;
    constexpr int kd = 2048;
    constexpr int vd = 4096;
    constexpr int HV = 32;
    const int cblocks = C / 256; // 32

    if (blockIdx.x == cblocks) {
        for (int idx = threadIdx.x; idx < T * HV; idx += blockDim.x) {
            const int t = idx >> 5;
            const int h = idx & 31;
            const __nv_bfloat16* abt = AB + (size_t)t * (2 * HV);
            const float av = __bfloat162float(abt[h]);
            const float bv = __bfloat162float(abt[HV + h]);
            beta_out[idx] = __float2bfloat16(1.0f / (1.0f + expf(-bv)));
            const float x = av + dt_bias[h];
            const float sp = x > 20.0f ? x : log1pf(expf(x));
            g_out[idx] = -expf(A_log[h]) * sp;
        }
        return;
    }

    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;

    const int r_prev = (r_prev_ptr != nullptr) ? *r_prev_ptr : 0;
    __nv_bfloat16* cs = conv_state + (size_t)c * GDN_CONV_W;
    __nv_bfloat16 win[GDN_CONV_W];
    #pragma unroll
    for (int i = 0; i < GDN_CONV_W; ++i) win[i] = cs[i];

    for (int p = 0; p < r_prev; ++p) {
        #pragma unroll
        for (int i = 0; i < GDN_CONV_W - 1; ++i) win[i] = win[i + 1];
        win[GDN_CONV_W - 1] = prev_x[(size_t)p * C + c];
    }
    if (r_prev > 0 && !commit_now) {
        #pragma unroll
        for (int i = 0; i < GDN_CONV_W; ++i) cs[i] = win[i];
    }

    float cw[GDN_CONV_W];
    #pragma unroll
    for (int i = 0; i < GDN_CONV_W; ++i) cw[i] = __bfloat162float(weight[(size_t)c * GDN_CONV_W + i]);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16 xn = QKV[(size_t)t * C + c];
        if (!commit_now && prev_x != nullptr) {
            prev_x[(size_t)t * C + c] = xn;
        }
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < GDN_CONV_W - 1; ++i) acc += cw[i] * __bfloat162float(win[i + 1]);
        acc += cw[GDN_CONV_W - 1] * __bfloat162float(xn);
        acc = acc / (1.0f + expf(-acc));
        const __nv_bfloat16 outv = __float2bfloat16(acc);

        if (c < kd) {
            Q_out[(size_t)t * kd + c] = outv;
        } else if (c < 2 * kd) {
            K_out[(size_t)t * kd + (c - kd)] = outv;
        } else {
            V_out[(size_t)t * vd + (c - 2 * kd)] = outv;
        }

        #pragma unroll
        for (int i = 0; i < GDN_CONV_W - 1; ++i) win[i] = win[i + 1];
        win[GDN_CONV_W - 1] = xn;
    }

    if (commit_now) {
        #pragma unroll
        for (int i = 0; i < GDN_CONV_W; ++i) cs[i] = win[i];
    }
}

// ============================================================================
// 5. Deferred-Commit Register-Resident GDN Recurrence + Fused Sigmoid-Gated RMSNorm
//    Grid: HV (32) blocks, 256 threads (kw in {0,1} owns 64 K-rows, v_col in 0..127).
//    Matches Qwen4 output_gate_type="sigmoid" (1 / (1 + exp(-z)))!
// ============================================================================
__global__ void qwen4_gdn_recurrent_deferred_fusednorm_kernel(
    const __nv_bfloat16* __restrict__ Q,         // (T, 16, 128)
    const __nv_bfloat16* __restrict__ K_cur,     // (T, 16, 128)
    const __nv_bfloat16* __restrict__ V_cur,     // (T, 32, 128)
    const __nv_bfloat16* __restrict__ Z_cur,     // (T, 32, 128)
    const float* __restrict__ G_cur,             // (T, 32)
    const __nv_bfloat16* __restrict__ B_cur,     // (T, 32)
    const __nv_bfloat16* __restrict__ K_prev,    // (MAX_T, 16, 128)
    const __nv_bfloat16* __restrict__ V_prev,    // (MAX_T, 32, 128)
    const float* __restrict__ G_prev,            // (MAX_T, 32)
    const __nv_bfloat16* __restrict__ B_prev,    // (MAX_T, 32)
    const int32_t* __restrict__ r_prev_ptr,
    float* __restrict__ S,                       // (32, 128, 128)
    const float* __restrict__ NW,                // (128,) float32
    float norm_eps,
    __nv_bfloat16* __restrict__ O_out,           // (T, 32, 128)
    float q_scale, int T, int commit_now)
{
    constexpr int H = 16;
    constexpr int HV = 32;
    const int i_hv = blockIdx.x;
    if (i_hv >= HV) return;
    const int i_h = i_hv >> 1; // HV / H = 2
    const int tid = threadIdx.x;
    const int v_col = tid & 127;
    const int kw = tid >> 7;
    const int k0 = kw * 64;

    float* S_head = S + (size_t)i_hv * (128 * 128);
    float h[64];
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        h[j] = S_head[(size_t)(k0 + j) * 128 + v_col];
    }

    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_part[128];
    __shared__ float s_nred[4];

    auto load_norm128 = [&](const __nv_bfloat16* src, float* dst, float sc) {
        if (kw == 0) {
            const int lane = v_col & 31, wid = v_col >> 5;
            float v = __bfloat162float(src[v_col]);
            float ss = v * v;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            if (lane == 0) s_nred[wid] = ss;
        }
        __syncthreads();
        if (kw == 0) {
            const float tot = s_nred[0] + s_nred[1] + s_nred[2] + s_nred[3];
            dst[v_col] = __bfloat162float(src[v_col]) * rsqrtf(tot + 1e-6f) * sc;
        }
        __syncthreads();
    };

    const int r_prev = (r_prev_ptr != nullptr) ? *r_prev_ptr : 0;

    // Phase 1: Replay r_prev accepted steps from previous cycle and commit S
    for (int p = 0; p < r_prev; ++p) {
        load_norm128(K_prev + ((size_t)p * H + i_h) * 128, s_k, 1.0f);
        const float decay = expf(G_prev[(size_t)p * HV + i_hv]);
        const float beta = __bfloat162float(B_prev[(size_t)p * HV + i_hv]);
        const float v_val = __bfloat162float(V_prev[((size_t)p * HV + i_hv) * 128 + v_col]);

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
        #pragma unroll
        for (int j = 0; j < 64; ++j) {
            h[j] = fmaf(s_k[k0 + j], delta, h[j]);
        }
        __syncthreads();
    }

    if (r_prev > 0 && !commit_now) {
        #pragma unroll
        for (int j = 0; j < 64; ++j) {
            S_head[(size_t)(k0 + j) * 128 + v_col] = h[j];
        }
    }

    const float nw_val = (kw == 0) ? NW[v_col] : 0.0f;

    // Phase 2: Roll forward T speculative steps + fused sigmoid-gated RMSNorm
    for (int t = 0; t < T; ++t) {
        load_norm128(K_cur + ((size_t)t * H + i_h) * 128, s_k, 1.0f);
        load_norm128(Q + ((size_t)t * H + i_h) * 128, s_q, q_scale);
        const float decay = expf(G_cur[(size_t)t * HV + i_hv]);
        const float beta = __bfloat162float(B_cur[(size_t)t * HV + i_hv]);
        const float v_val = __bfloat162float(V_cur[((size_t)t * HV + i_hv) * 128 + v_col]);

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
            const float ov = bf16_r(dot_q + s_part[v_col]);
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
            const float ov = s_part[v_col];
            const float xh = bf16_r(ov * rs);
            const float hv_val = nw_val * xh;
            const float gv = __bfloat162float(Z_cur[((size_t)t * HV + i_hv) * 128 + v_col]);
            const float sig_g = 1.0f / (1.0f + expf(-gv));
            O_out[((size_t)t * HV + i_hv) * 128 + v_col] = __float2bfloat16(hv_val * sig_g);
        }
        __syncthreads();
    }

    if (commit_now) {
        #pragma unroll
        for (int j = 0; j < 64; ++j) {
            S_head[(size_t)(k0 + j) * 128 + v_col] = h[j];
        }
    }
}

// ============================================================================
// 6. Attention QKV Prep: centered QK RMSNorm + partial RoPE (rotary_dim=64) +
//    gate extract + direct KV cache scatter at pos = *past_ptr + t!
//    Grid: (T * 18) blocks (h in 0..15 => Q+gate, h in 16..17 => K+V), 256 threads.
// ============================================================================
__global__ void qwen4_attn_qkv_prep_kernel(
    const __nv_bfloat16* __restrict__ QKV_raw,   // (T, 9216) = [Q+Gate(8192), K(512), V(512)]
    const float* __restrict__ q_norm_w,          // (256,) folded 1+w
    const float* __restrict__ k_norm_w,          // (256,) folded 1+w
    const float* __restrict__ cos_table,         // (max_seq, 64)
    const float* __restrict__ sin_table,         // (max_seq, 64)
    const int32_t* __restrict__ past_ptr,        // device scalar past seq_len
    __nv_bfloat16* __restrict__ Q_out,           // (16, T_stride, 256)
    __nv_bfloat16* __restrict__ gate_out,        // (T, 4096)
    __nv_bfloat16* __restrict__ K_cache,         // (2, max_seq, 256)
    __nv_bfloat16* __restrict__ V_cache,         // (2, max_seq, 256)
    float eps, int T, int T_stride, int max_seq)
{
    const int bid = blockIdx.x;
    const int t = bid / 18;
    const int h = bid - t * 18;
    if (t >= T) return;
    const int d = threadIdx.x; // 0..255
    const int lane = d & 31, wid = d >> 5;
    const int pos = *past_ptr + t;

    __shared__ float sm[8];
    __shared__ float s_rope[64];

    const __nv_bfloat16* row = QKV_raw + (size_t)t * 9216;

    if (h < 16) {
        // Q head h: q is at [h*512 .. h*512+255], gate is at [h*512+256 .. h*512+511]
        const __nv_bfloat16* q_in = row + h * 512;
        const __nv_bfloat16* g_in = q_in + 256;
        gate_out[(size_t)t * 4096 + h * 256 + d] = g_in[d];

        float v = __bfloat162float(q_in[d]);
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
        float qn = bf16_r(v * sm[0] * q_norm_w[d]);
        if (d < 64) s_rope[d] = qn;
        __syncthreads();
        if (d < 64) {
            float c = cos_table[(size_t)pos * 64 + d];
            float s = sin_table[(size_t)pos * 64 + d];
            float rot = (d < 32) ? (-s_rope[d + 32]) : s_rope[d - 32];
            qn = qn * c + rot * s;
        }
        Q_out[((size_t)h * T_stride + t) * 256 + d] = __float2bfloat16(qn);
    } else {
        const int kvh = h - 16; // 0 or 1
        const __nv_bfloat16* k_in = row + 8192 + kvh * 256;
        const __nv_bfloat16* v_in = row + 8192 + 512 + kvh * 256;

        // Scatter V directly
        V_cache[((size_t)kvh * max_seq + pos) * 256 + d] = v_in[d];

        float v = __bfloat162float(k_in[d]);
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
        float kn = bf16_r(v * sm[0] * k_norm_w[d]);
        if (d < 64) s_rope[d] = kn;
        __syncthreads();
        if (d < 64) {
            float c = cos_table[(size_t)pos * 64 + d];
            float s = sin_table[(size_t)pos * 64 + d];
            float rot = (d < 32) ? (-s_rope[d + 32]) : s_rope[d - 32];
            kn = kn * c + rot * s;
        }
        K_cache[((size_t)kvh * max_seq + pos) * 256 + d] = __float2bfloat16(kn);
    }
}

// ============================================================================
// 7. Attention Output Gate + Reorder: (16, T, 256) * sigmoid(gate(T, 4096)) -> (T, 4096)
// ============================================================================
__global__ void qwen4_attn_gate_out_kernel(
    const __nv_bfloat16* __restrict__ ATTN,      // (16, T, 256)
    const __nv_bfloat16* __restrict__ GATE,      // (T, 4096)
    __nv_bfloat16* __restrict__ OUT,             // (T, 4096)
    int T)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 4096) return;
    const int t = idx >> 12;
    const int rem = idx & 4095;
    const int h = rem >> 8;
    const int d = rem & 255;
    float a = __bfloat162float(ATTN[((size_t)h * T + t) * 256 + d]);
    float g = __bfloat162float(GATE[idx]);
    float sg = 1.0f / (1.0f + expf(-g));
    OUT[idx] = __float2bfloat16(a * sg);
}

// ============================================================================
// 8. PLE Dilated (dil=3, k=4, state_len=9) Deferred-Commit Conv1d + SiLU + Residual Add
//    streams[t, c] += gated_val[t, c] + silu(conv1d(normed_gv)[t, c])
// ============================================================================
__global__ void qwen4_ple_conv_deferred_kernel(
    const __nv_bfloat16* __restrict__ GV_NORMED, // (T, 8192)
    const __nv_bfloat16* __restrict__ GV_RAW,    // (T, 8192)
    __nv_bfloat16* __restrict__ STREAMS,         // (T, 8192) in-place!
    __nv_bfloat16* __restrict__ conv_state,      // (8192, 9)
    __nv_bfloat16* __restrict__ prev_x,          // (MAX_T, 8192)
    const int32_t* __restrict__ r_prev_ptr,
    const __nv_bfloat16* __restrict__ weight,    // (8192, 4)
    int T, int commit_now)
{
    constexpr int C = 8192;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;

    const int r_prev = (r_prev_ptr != nullptr) ? *r_prev_ptr : 0;
    __nv_bfloat16* cs = conv_state + (size_t)c * PLE_STATE_LEN;
    __nv_bfloat16 win[PLE_STATE_LEN];
    #pragma unroll
    for (int i = 0; i < PLE_STATE_LEN; ++i) win[i] = cs[i];

    for (int p = 0; p < r_prev; ++p) {
        #pragma unroll
        for (int i = 0; i < PLE_STATE_LEN - 1; ++i) win[i] = win[i + 1];
        win[PLE_STATE_LEN - 1] = prev_x[(size_t)p * C + c];
    }
    if (r_prev > 0 && !commit_now) {
        #pragma unroll
        for (int i = 0; i < PLE_STATE_LEN; ++i) cs[i] = win[i];
    }

    float cw[PLE_CONV_W];
    #pragma unroll
    for (int i = 0; i < PLE_CONV_W; ++i) cw[i] = __bfloat162float(weight[(size_t)c * PLE_CONV_W + i]);

    // Causal dilated conv with dilation=3, k=4: lags are 9, 6, 3, 0
    // In win[0..8]: win[0]=lag 9, win[3]=lag 6, win[6]=lag 3, xn=lag 0!
    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16 xn = GV_NORMED[(size_t)t * C + c];
        if (!commit_now && prev_x != nullptr) {
            prev_x[(size_t)t * C + c] = xn;
        }
        float acc = cw[0] * __bfloat162float(win[0])
                  + cw[1] * __bfloat162float(win[3])
                  + cw[2] * __bfloat162float(win[6])
                  + cw[3] * __bfloat162float(xn);
        acc = acc / (1.0f + expf(-acc));
        float st = __bfloat162float(STREAMS[(size_t)t * C + c]);
        float gv = __bfloat162float(GV_RAW[(size_t)t * C + c]);
        STREAMS[(size_t)t * C + c] = __float2bfloat16(st + gv + acc);

        #pragma unroll
        for (int i = 0; i < PLE_STATE_LEN - 1; ++i) win[i] = win[i + 1];
        win[PLE_STATE_LEN - 1] = xn;
    }

    if (commit_now) {
        #pragma unroll
        for (int i = 0; i < PLE_STATE_LEN; ++i) cs[i] = win[i];
    }
}

// ============================================================================
// 9. Fused MoE Weighted Sum + Shared Expert Sigmoid Gate Merge
//    out[t, d] = sum_{k=0..7}(W[t,k] * DN[t,k,d]) + sigmoid(SG[t]) * SH[t,d]
// ============================================================================
__global__ void qwen4_moe_accum_shared_kernel(
    const __nv_bfloat16* __restrict__ DN,        // (T, 8, 2048)
    const __nv_bfloat16* __restrict__ W,         // (T, 8)
    const __nv_bfloat16* __restrict__ SG,        // (T,)
    const __nv_bfloat16* __restrict__ SH,        // (T, 2048)
    __nv_bfloat16* __restrict__ OUT,             // (T, 2048)
    int T)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 2048) return;
    const int t = idx >> 11;
    const int d = idx & 2047;

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float w = __bfloat162float(W[(size_t)t * 8 + k]);
        float v = __bfloat162float(DN[((size_t)t * 8 + k) * 2048 + d]);
        acc += w * v;
    }
    float sg = 1.0f / (1.0f + expf(-__bfloat162float(SG[t])));
    float sh = __bfloat162float(SH[idx]);
    OUT[idx] = __float2bfloat16(acc + sg * sh);
}

// ============================================================================
// C Entrypoints (ctypes zero-overhead launch)
// ============================================================================

// ============================================================================
// 10. Fast GDN AB Projection: (T, 2048) @ (64, 2048)^T -> (T, 64)
//     Grid: (T * 8) blocks, 256 threads (8 warps/block, 1 warp per output col).
//     Each thread sums 32 bfloat162 pairs (= 64 elems * 32 lanes = 2048).
// ============================================================================
__global__ void qwen4_gdn_ab_proj_kernel(
    const __nv_bfloat16* __restrict__ X,         // (T, 2048)
    const __nv_bfloat16* __restrict__ W,         // (64, 2048)
    __nv_bfloat16* __restrict__ OUT,             // (T, 64)
    int T)
{
    const int bid = blockIdx.x;
    const int t = bid >> 3;
    const int g = bid & 7;
    if (t >= T) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = (g << 3) + wid; // 0..63

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(X + (size_t)t * 2048);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(W + (size_t)col * 2048);

    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int idx = lane + (i << 5); // 0..1023 half2s = 2048 bf16s
        float2 xf = __bfloat1622float2(x2[idx]);
        float2 wf = __bfloat1622float2(w2[idx]);
        acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) OUT[(size_t)t * 64 + col] = __float2bfloat16(acc);
}

// ============================================================================
// 11. Fused Router Softmax + Order-Statistic Top-8 + Renorm -> (int32 idx, bf16 w)
//     Grid: T blocks, 256 threads (1 thread per expert, E = 256).
// ============================================================================
__global__ void qwen4_router_top8_kernel(
    const __nv_bfloat16* __restrict__ LOGITS,    // (T, 256)
    int32_t* __restrict__ IDX_OUT,               // (T, 8) int32
    __nv_bfloat16* __restrict__ W_OUT,           // (T, 8) bf16
    int norm_topk, int T)
{
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ float s_prob[256];
    __shared__ float s_red[8];

    float v = __bfloat162float(LOGITS[(size_t)t * 256 + tid]);
    float m = v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
    if (lane == 0) s_red[wid] = m;
    __syncthreads();
    if (wid == 0) {
        float w = (lane < 8) ? s_red[lane] : -INFINITY;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) w = fmaxf(w, __shfl_down_sync(0xffu, w, o));
        if (lane == 0) s_red[0] = w;
    }
    __syncthreads();
    m = s_red[0];

    float e = expf(v - m);
    float s = e;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) s_red[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float w = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) w += __shfl_down_sync(0xffu, w, o);
        if (lane == 0) s_red[0] = w;
    }
    __syncthreads();
    s_prob[tid] = e / s_red[0];
    __syncthreads();

    if (wid == 0) {
        float lp[8];
        int li[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int idx = (lane << 3) + j;
            lp[j] = s_prob[idx];
            li[j] = idx;
        }
        unsigned used = 0u;
        float topv[8];
        int topi[8];
        float sum_top = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float best = -INFINITY;
            int bi = 0;
            int bj = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if ((used & (1u << j)) == 0u) {
                    if (lp[j] > best) { best = lp[j]; bi = li[j]; bj = j; }
                }
            }
            float wv = best;
            int wi = bi;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, o);
                int oi = __shfl_xor_sync(0xffffffffu, wi, o);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (bi == wi) used |= (1u << bj);
            if (lane == 0) {
                topv[r] = wv;
                topi[r] = wi;
                sum_top += wv;
            }
        }
        if (lane == 0) {
            float inv = (norm_topk && sum_top > 0.0f) ? (1.0f / sum_top) : 1.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                IDX_OUT[(size_t)t * 8 + r] = topi[r];
                W_OUT[(size_t)t * 8 + r] = __float2bfloat16(topv[r] * inv);
            }
        }
    }
}


__device__ __forceinline__ void q4_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// 12. Fused BF16 Tensor-Core HC Prep (WD(256,8192) + WI(4,8192) stacked, T=1..8)
//     Grid = (17, SK), 128 threads (4 warps split K).
//     WD is already pre-scaled by 0.25; WI is scaled by 0.25 in epilogue.
//     Writes M (T, 256) = silu(WD @ HN) and INJ (T, 4) = 2 * sigmoid(0.25 * WI @ HN)
//     (if INJ != nullptr). Uses self-resetting atomic counters (100% CUDA Graph safe).
// ============================================================================
__global__ void qwen4_hc_prep_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ HN,        // (T, 8192)
    const __nv_bfloat16* __restrict__ WD,        // (256, 8192) pre-scaled by 0.25
    const __nv_bfloat16* __restrict__ WI,        // (4, 8192) or nullptr
    __nv_bfloat16* __restrict__ M_out,           // (T, 256)
    __nv_bfloat16* __restrict__ INJ_out,         // (T, 4) or nullptr
    float* __restrict__ scratch,                 // (SK, 272, 8) float32
    unsigned int* __restrict__ counters,         // (17,) uint32 zeroed
    int T)
{
    constexpr int K = 8192;
    constexpr int R = 256;
    const int N = (WI != nullptr) ? 260 : 256;
    const int rb = blockIdx.x;
    const int sk = blockIdx.y;
    const int SK = gridDim.y;
    const int r0 = rb * 16;
    if (r0 >= N) return;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;  // 0..3 intra-CTA split-K
    const int g = lane >> 2;           // 0..7
    const int lt = lane & 3;           // 0..3

    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const bool v0 = row0 < N;
    const bool v1 = row1 < N;

    const __nv_bfloat16* wp0 = v0 ? (row0 < R ? (WD + (size_t)row0 * K) : (WI + (size_t)(row0 - R) * K)) : WD;
    const __nv_bfloat16* wp1 = v1 ? (row1 < R ? (WD + (size_t)row1 * K) : (WI + (size_t)(row1 - R) * K)) : WD;
    const uint4* wrow0 = reinterpret_cast<const uint4*>(wp0);
    const uint4* wrow1 = reinterpret_cast<const uint4*>(wp1);

    const bool vt = g < T;
    const uint4* xrow = reinterpret_cast<const uint4*>(HN + (size_t)(vt ? g : 0) * K);

    constexpr int kv32 = K >> 5; // 256 chunks of 32 bf16s
    const int total_slices = SK * 4;
    const int my_slice = sk * 4 + wid;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int c = my_slice; c < kv32; c += total_slices) {
        const int idx = (c << 2) + lt; // each uint4 = 8 bf16s
        const uint4 w0 = v0 ? __ldg(&wrow0[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 w1 = v1 ? __ldg(&wrow1[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x  = vt ? __ldg(&xrow[idx])  : make_uint4(0, 0, 0, 0);
        q4_mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, x.x, x.y);
        q4_mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, x.z, x.w);
    }

    __shared__ float smem[4][16][8];
    const int col0 = lt << 1;
    const int col1 = col0 + 1;
    smem[wid][g][col0] = d0;
    smem[wid][g][col1] = d1;
    smem[wid][g + 8][col0] = d2;
    smem[wid][g + 8][col1] = d3;
    __syncthreads();

    const int n_pad = gridDim.x * 16;
    const size_t sk_stride = (size_t)n_pad * 8;

    if (threadIdx.x < 128) {
        const int rloc = threadIdx.x >> 3;
        const int col = threadIdx.x & 7;
        if (col < T && r0 + rloc < N) {
            float sum = smem[0][rloc][col] + smem[1][rloc][col] + smem[2][rloc][col] + smem[3][rloc][col];
            scratch[(size_t)sk * sk_stride + (size_t)(r0 + rloc) * 8 + col] = sum;
        }
    }
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        s_last = (atomicAdd(&counters[rb], 1u) == (unsigned int)(SK - 1));
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    if (threadIdx.x < 128) {
        const int rloc = threadIdx.x >> 3;
        const int col = threadIdx.x & 7;
        const int r = r0 + rloc;
        if (col < T && r < N) {
            float s = 0.0f;
            for (int k = 0; k < SK; ++k) {
                s += __ldcg(&scratch[(size_t)k * sk_stride + (size_t)r * 8 + col]);
            }
            if (r < R) {
                M_out[(size_t)col * R + r] = __float2bfloat16(s / (1.0f + expf(-s)));
            } else if (INJ_out != nullptr) {
                float q = s * 0.25f;
                INJ_out[(size_t)col * 4 + (r - R)] = __float2bfloat16(2.0f / (1.0f + expf(-q)));
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) counters[rb] = 0u;
}

// ============================================================================
// 13. Fused BF16 Tensor-Core HC Up + Sigmoid + Stream Mix (T=1..8, G=4, Hd=2048)
//     Grid = 128 blocks (16 output indices/block), 128 threads (4 warps = 4 streams).
//     Zero UP (T, 8192) global memory materialization!
// ============================================================================
__global__ void qwen4_hc_up_mixed_tc_kernel(
    const __nv_bfloat16* __restrict__ Mv,        // (T, 256)
    const __nv_bfloat16* __restrict__ WU,        // (8192, 256)
    const __nv_bfloat16* __restrict__ HN,        // (T, 8192)
    __nv_bfloat16* __restrict__ OUT,             // (T, 2048)
    int T)
{
    constexpr int R = 256;
    constexpr int Hd = 2048;
    const int i0 = blockIdx.x * 16;
    if (i0 >= Hd) return;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;  // stream s = 0..3
    const int g = lane >> 2;           // 0..7
    const int lt = lane & 3;           // 0..3

    __shared__ __align__(16) __nv_bfloat16 s_M[8][256];
    const int total_u4 = (T * R) >> 3;
    const uint4* mg = reinterpret_cast<const uint4*>(Mv);
    uint4* ms = reinterpret_cast<uint4*>(&s_M[0][0]);
    for (int idx = threadIdx.x; idx < total_u4; idx += blockDim.x) {
        ms[idx] = __ldg(&mg[idx]);
    }
    __syncthreads();

    const int o0 = wid * Hd + i0 + g;
    const int o1 = wid * Hd + i0 + g + 8;
    const uint4* wrow0 = reinterpret_cast<const uint4*>(WU + (size_t)o0 * R);
    const uint4* wrow1 = reinterpret_cast<const uint4*>(WU + (size_t)o1 * R);
    const bool vt = g < T;
    const uint4* xrow = reinterpret_cast<const uint4*>(&s_M[vt ? g : 0][0]);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) { // R/32 = 8 chunks
        const int idx = (c << 2) + lt;
        const uint4 w0 = __ldg(&wrow0[idx]);
        const uint4 w1 = __ldg(&wrow1[idx]);
        const uint4 x  = vt ? xrow[idx] : make_uint4(0, 0, 0, 0);
        q4_mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, x.x, x.y);
        q4_mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, x.z, x.w);
    }

    __shared__ float s_prod[4][16][8];
    const int col0 = lt << 1;
    const int col1 = col0 + 1;
    auto st_p = [&](int iloc, int o, int col, float d) {
        if (col >= T) { s_prod[wid][iloc][col] = 0.0f; return; }
        float iw = 1.0f / (1.0f + expf(-d));
        float hn = __bfloat162float(HN[(size_t)col * 8192 + o]);
        s_prod[wid][iloc][col] = iw * hn;
    };
    st_p(g,     o0, col0, d0);
    st_p(g,     o0, col1, d1);
    st_p(g + 8, o1, col0, d2);
    st_p(g + 8, o1, col1, d3);
    __syncthreads();

    if (threadIdx.x < 128) {
        const int iloc = threadIdx.x >> 3;
        const int col = threadIdx.x & 7;
        if (col < T) {
            float s = s_prod[0][iloc][col] + s_prod[1][iloc][col]
                    + s_prod[2][iloc][col] + s_prod[3][iloc][col];
            OUT[(size_t)col * Hd + i0 + iloc] = __float2bfloat16(s * 0.25f);
        }
    }
}

// ============================================================================
// 14. Pre-activated HC Inject (when INJ already contains 2*sigmoid(0.25*lg)):
//     streams[t, s, d] += INJ[t, s] * block_out[t, d]  (no expf!)
// ============================================================================
__global__ void qwen4_hc_inject_preact_kernel(
    __nv_bfloat16* __restrict__ STREAMS,
    const __nv_bfloat16* __restrict__ BLOCK_OUT,
    const __nv_bfloat16* __restrict__ INJ_W,     // (T, 4) already 2*sigmoid(...)
    int T)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 8192) return;
    const int t = idx >> 13;
    const int rem = idx & 8191;
    const int s = rem >> 11;
    const int d = rem & 2047;
    float iw = __bfloat162float(INJ_W[(size_t)t * 4 + s]);
    float bo = __bfloat162float(BLOCK_OUT[(size_t)t * 2048 + d]);
    float st = __bfloat162float(STREAMS[idx]);
    STREAMS[idx] = __float2bfloat16(st + iw * bo);
}


__device__ __forceinline__ uint32_t q4_i8x2_to_bf16x2(int8_t a, int8_t b) {
    uint32_t out;
    float fa = (float)a;
    float fb = (float)b;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(fa), "f"(fb));
    return out;
}

__global__ void qwen4_hc_prep_i8tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ HN,        // (T, 8192)
    const int8_t* __restrict__ WD,               // (256, 8192) int8
    const float* __restrict__ SD,                // (256,) pre-scaled by 0.25
    const __nv_bfloat16* __restrict__ WI,        // (4, 8192) bf16 or nullptr
    __nv_bfloat16* __restrict__ M_out,           // (T, 256)
    __nv_bfloat16* __restrict__ INJ_out,         // (T, 4) or nullptr
    float* __restrict__ scratch,                 // (SK, 272, 8)
    unsigned int* __restrict__ counters,         // (17,)
    int T)
{
    constexpr int K = 8192;
    constexpr int R = 256;
    const int N = (WI != nullptr) ? 260 : 256;
    const int rb = blockIdx.x;
    const int sk = blockIdx.y;
    const int SK = gridDim.y;
    const int r0 = rb * 16;
    if (r0 >= N) return;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int lt = lane & 3;
    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const bool v0 = row0 < N;
    const bool vt = g < T;
    const uint4* xrow = reinterpret_cast<const uint4*>(HN + (size_t)(vt ? g : 0) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (r0 < R) {
        // INT8 WD rows (each uint4 = 16 int8s = 2 uint4s of BF16 x!)
        const uint4* wrow0 = reinterpret_cast<const uint4*>(WD + (size_t)row0 * K);
        const uint4* wrow1 = reinterpret_cast<const uint4*>(WD + (size_t)row1 * K);
        constexpr int kv64 = K >> 6; // 128 chunks of 64
        const int total_slices = SK * 4;
        const int my_slice = sk * 4 + wid;
        for (int c = my_slice; c < kv64; c += total_slices) {
            const int idx = (c << 2) + lt;
            const uint4 wq0 = __ldg(&wrow0[idx]);
            const uint4 wq1 = __ldg(&wrow1[idx]);
            const uint4 x0 = vt ? __ldg(&xrow[2 * idx])     : make_uint4(0, 0, 0, 0);
            const uint4 x1 = vt ? __ldg(&xrow[2 * idx + 1]) : make_uint4(0, 0, 0, 0);
            const int8_t* p0 = reinterpret_cast<const int8_t*>(&wq0);
            const int8_t* p1 = reinterpret_cast<const int8_t*>(&wq1);
            q4_mma_m16n8k16_bf16(d0, d1, d2, d3,
                q4_i8x2_to_bf16x2(p0[0], p0[1]), q4_i8x2_to_bf16x2(p1[0], p1[1]),
                q4_i8x2_to_bf16x2(p0[2], p0[3]), q4_i8x2_to_bf16x2(p1[2], p1[3]),
                x0.x, x0.y);
            q4_mma_m16n8k16_bf16(d0, d1, d2, d3,
                q4_i8x2_to_bf16x2(p0[4], p0[5]), q4_i8x2_to_bf16x2(p1[4], p1[5]),
                q4_i8x2_to_bf16x2(p0[6], p0[7]), q4_i8x2_to_bf16x2(p1[6], p1[7]),
                x0.z, x0.w);
            q4_mma_m16n8k16_bf16(d0, d1, d2, d3,
                q4_i8x2_to_bf16x2(p0[8], p0[9]), q4_i8x2_to_bf16x2(p1[8], p1[9]),
                q4_i8x2_to_bf16x2(p0[10], p0[11]), q4_i8x2_to_bf16x2(p1[10], p1[11]),
                x1.x, x1.y);
            q4_mma_m16n8k16_bf16(d0, d1, d2, d3,
                q4_i8x2_to_bf16x2(p0[12], p0[13]), q4_i8x2_to_bf16x2(p1[12], p1[13]),
                q4_i8x2_to_bf16x2(p0[14], p0[15]), q4_i8x2_to_bf16x2(p1[14], p1[15]),
                x1.z, x1.w);
        }
    } else {
        // Last block (rb=16): 4 BF16 WI rows
        const uint4* wrow0 = reinterpret_cast<const uint4*>(v0 ? (WI + (size_t)(row0 - R) * K) : WI);
        constexpr int kv32 = K >> 5;
        const int total_slices = SK * 4;
        const int my_slice = sk * 4 + wid;
        for (int c = my_slice; c < kv32; c += total_slices) {
            const int idx = (c << 2) + lt;
            const uint4 w0 = v0 ? __ldg(&wrow0[idx]) : make_uint4(0, 0, 0, 0);
            const uint4 x  = vt ? __ldg(&xrow[idx])  : make_uint4(0, 0, 0, 0);
            q4_mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, 0u, w0.y, 0u, x.x, x.y);
            q4_mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, 0u, w0.w, 0u, x.z, x.w);
        }
    }

    __shared__ float smem[4][16][8];
    const int col0 = lt << 1;
    const int col1 = col0 + 1;
    smem[wid][g][col0] = d0;
    smem[wid][g][col1] = d1;
    smem[wid][g + 8][col0] = d2;
    smem[wid][g + 8][col1] = d3;
    __syncthreads();

    const int n_pad = gridDim.x * 16;
    const size_t sk_stride = (size_t)n_pad * 8;
    if (threadIdx.x < 128) {
        const int rloc = threadIdx.x >> 3;
        const int col = threadIdx.x & 7;
        if (col < T && r0 + rloc < N) {
            float sum = smem[0][rloc][col] + smem[1][rloc][col] + smem[2][rloc][col] + smem[3][rloc][col];
            scratch[(size_t)sk * sk_stride + (size_t)(r0 + rloc) * 8 + col] = sum;
        }
    }
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = (atomicAdd(&counters[rb], 1u) == (unsigned int)(SK - 1));
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    if (threadIdx.x < 128) {
        const int rloc = threadIdx.x >> 3;
        const int col = threadIdx.x & 7;
        const int r = r0 + rloc;
        if (col < T && r < N) {
            float s = 0.0f;
            for (int k = 0; k < SK; ++k) s += __ldcg(&scratch[(size_t)k * sk_stride + (size_t)r * 8 + col]);
            if (r < R) {
                float q = s * SD[r];
                M_out[(size_t)col * R + r] = __float2bfloat16(q / (1.0f + expf(-q)));
            } else if (INJ_out != nullptr) {
                float q = s * 0.25f;
                INJ_out[(size_t)col * 4 + (r - R)] = __float2bfloat16(2.0f / (1.0f + expf(-q)));
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) counters[rb] = 0u;
}

__global__ void qwen4_hc_up_mixed_i8tc_kernel(
    const __nv_bfloat16* __restrict__ Mv,        // (T, 256)
    const int8_t* __restrict__ WU,               // (8192, 256) int8
    const float* __restrict__ SU,                // (8192,)
    const __nv_bfloat16* __restrict__ HN,        // (T, 8192)
    __nv_bfloat16* __restrict__ OUT,             // (T, 2048)
    int T)
{
    constexpr int R = 256;
    constexpr int Hd = 2048;
    const int i0 = blockIdx.x * 16;
    if (i0 >= Hd) return;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int lt = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 s_M[8][256];
    const int total_u4 = (T * R) >> 3;
    const uint4* mg = reinterpret_cast<const uint4*>(Mv);
    uint4* ms = reinterpret_cast<uint4*>(&s_M[0][0]);
    for (int idx = threadIdx.x; idx < total_u4; idx += blockDim.x) ms[idx] = __ldg(&mg[idx]);
    __syncthreads();

    const int o0 = wid * Hd + i0 + g;
    const int o1 = wid * Hd + i0 + g + 8;
    const uint4* wrow0 = reinterpret_cast<const uint4*>(WU + (size_t)o0 * R);
    const uint4* wrow1 = reinterpret_cast<const uint4*>(WU + (size_t)o1 * R);
    const bool vt = g < T;
    const uint4* xrow = reinterpret_cast<const uint4*>(&s_M[vt ? g : 0][0]);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) { // R/64 = 4 chunks
        const int idx = (c << 2) + lt;
        const uint4 wq0 = __ldg(&wrow0[idx]);
        const uint4 wq1 = __ldg(&wrow1[idx]);
        const uint4 x0 = vt ? xrow[2 * idx]     : make_uint4(0, 0, 0, 0);
        const uint4 x1 = vt ? xrow[2 * idx + 1] : make_uint4(0, 0, 0, 0);
        const int8_t* p0 = reinterpret_cast<const int8_t*>(&wq0);
        const int8_t* p1 = reinterpret_cast<const int8_t*>(&wq1);
        q4_mma_m16n8k16_bf16(d0, d1, d2, d3,
            q4_i8x2_to_bf16x2(p0[0], p0[1]), q4_i8x2_to_bf16x2(p1[0], p1[1]),
            q4_i8x2_to_bf16x2(p0[2], p0[3]), q4_i8x2_to_bf16x2(p1[2], p1[3]),
            x0.x, x0.y);
        q4_mma_m16n8k16_bf16(d0, d1, d2, d3,
            q4_i8x2_to_bf16x2(p0[4], p0[5]), q4_i8x2_to_bf16x2(p1[4], p1[5]),
            q4_i8x2_to_bf16x2(p0[6], p0[7]), q4_i8x2_to_bf16x2(p1[6], p1[7]),
            x0.z, x0.w);
        q4_mma_m16n8k16_bf16(d0, d1, d2, d3,
            q4_i8x2_to_bf16x2(p0[8], p0[9]), q4_i8x2_to_bf16x2(p1[8], p1[9]),
            q4_i8x2_to_bf16x2(p0[10], p0[11]), q4_i8x2_to_bf16x2(p1[10], p1[11]),
            x1.x, x1.y);
        q4_mma_m16n8k16_bf16(d0, d1, d2, d3,
            q4_i8x2_to_bf16x2(p0[12], p0[13]), q4_i8x2_to_bf16x2(p1[12], p1[13]),
            q4_i8x2_to_bf16x2(p0[14], p0[15]), q4_i8x2_to_bf16x2(p1[14], p1[15]),
            x1.z, x1.w);
    }

    const float su0 = __ldg(&SU[o0]);
    const float su1 = __ldg(&SU[o1]);
    __shared__ float s_prod[4][16][8];
    const int col0 = lt << 1;
    const int col1 = col0 + 1;
    auto st_p = [&](int iloc, int o, int col, float d, float su) {
        if (col >= T) { s_prod[wid][iloc][col] = 0.0f; return; }
        float q = d * su;
        float iw = 1.0f / (1.0f + expf(-q));
        float hn = __bfloat162float(HN[(size_t)col * 8192 + o]);
        s_prod[wid][iloc][col] = iw * hn;
    };
    st_p(g,     o0, col0, d0, su0);
    st_p(g,     o0, col1, d1, su0);
    st_p(g + 8, o1, col0, d2, su1);
    st_p(g + 8, o1, col1, d3, su1);
    __syncthreads();

    if (threadIdx.x < 128) {
        const int iloc = threadIdx.x >> 3;
        const int col = threadIdx.x & 7;
        if (col < T) {
            float s = s_prod[0][iloc][col] + s_prod[1][iloc][col]
                    + s_prod[2][iloc][col] + s_prod[3][iloc][col];
            OUT[(size_t)col * Hd + i0 + iloc] = __float2bfloat16(s * 0.25f);
        }
    }
}

extern "C" {

void launch_qwen4_hc_norm(const void* X, const void* W_folded, void* OUT, float eps, int T, void* stream) {
    qwen4_hc_norm_kernel<<<T * 4, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)X, (const float*)W_folded, (__nv_bfloat16*)OUT, eps, T);
}

void launch_qwen4_hc_mix(const void* UP, const void* NORMED, void* MIXED, int T, void* stream) {
    int blocks = (T * 2048 + 255) / 256;
    qwen4_hc_mix_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)UP, (const __nv_bfloat16*)NORMED, (__nv_bfloat16*)MIXED, T);
}

void launch_qwen4_hc_inj_proj(const void* NORMED, const void* INJ_W, void* INJ_OUT, int T, void* stream) {
    qwen4_hc_inj_proj_kernel<<<T * 4, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)NORMED, (const __nv_bfloat16*)INJ_W, (__nv_bfloat16*)INJ_OUT, T);
}

void launch_qwen4_hc_inject(void* STREAMS, const void* BLOCK_OUT, const void* INJ_LOGITS, int T, void* stream) {
    int blocks = (T * 8192 + 255) / 256;
    qwen4_hc_inject_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)STREAMS, (const __nv_bfloat16*)BLOCK_OUT, (const __nv_bfloat16*)INJ_LOGITS, T);
}

void launch_qwen4_gdn_conv_gate_deferred(
    const void* QKV, const void* AB, void* conv_state, void* prev_x, const void* r_prev_ptr,
    const void* weight, void* Q_out, void* K_out, void* V_out,
    const void* A_log, const void* dt_bias, void* beta_out, void* g_out,
    int T, int commit_now, void* stream)
{
    qwen4_gdn_conv_gate_deferred_kernel<<<33, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)QKV, (const __nv_bfloat16*)AB,
        (__nv_bfloat16*)conv_state, (__nv_bfloat16*)prev_x, (const int32_t*)r_prev_ptr,
        (const __nv_bfloat16*)weight, (__nv_bfloat16*)Q_out, (__nv_bfloat16*)K_out, (__nv_bfloat16*)V_out,
        (const float*)A_log, (const float*)dt_bias, (__nv_bfloat16*)beta_out, (float*)g_out,
        T, commit_now);
}

void launch_qwen4_gdn_recurrent_deferred_fusednorm(
    const void* Q, const void* K_cur, const void* V_cur, const void* Z_cur,
    const void* G_cur, const void* B_cur,
    const void* K_prev, const void* V_prev, const void* G_prev, const void* B_prev,
    const void* r_prev_ptr, void* S, const void* NW, float norm_eps,
    void* O_out, float q_scale, int T, int commit_now, void* stream)
{
    qwen4_gdn_recurrent_deferred_fusednorm_kernel<<<32, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K_cur, (const __nv_bfloat16*)V_cur,
        (const __nv_bfloat16*)Z_cur, (const float*)G_cur, (const __nv_bfloat16*)B_cur,
        (const __nv_bfloat16*)K_prev, (const __nv_bfloat16*)V_prev,
        (const float*)G_prev, (const __nv_bfloat16*)B_prev,
        (const int32_t*)r_prev_ptr, (float*)S, (const float*)NW, norm_eps,
        (__nv_bfloat16*)O_out, q_scale, T, commit_now);
}

void launch_qwen4_attn_qkv_prep(
    const void* QKV_raw, const void* q_norm_w, const void* k_norm_w,
    const void* cos_table, const void* sin_table, const void* past_ptr,
    void* Q_out, void* gate_out, void* K_cache, void* V_cache,
    float eps, int T, int T_stride, int max_seq, void* stream)
{
    qwen4_attn_qkv_prep_kernel<<<T * 18, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)QKV_raw, (const float*)q_norm_w, (const float*)k_norm_w,
        (const float*)cos_table, (const float*)sin_table, (const int32_t*)past_ptr,
        (__nv_bfloat16*)Q_out, (__nv_bfloat16*)gate_out,
        (__nv_bfloat16*)K_cache, (__nv_bfloat16*)V_cache,
        eps, T, T_stride, max_seq);
}

void launch_qwen4_attn_gate_out(const void* ATTN, const void* GATE, void* OUT, int T, void* stream) {
    int blocks = (T * 4096 + 255) / 256;
    qwen4_attn_gate_out_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)ATTN, (const __nv_bfloat16*)GATE, (__nv_bfloat16*)OUT, T);
}

void launch_qwen4_ple_conv_deferred(
    const void* GV_NORMED, const void* GV_RAW, void* STREAMS,
    void* conv_state, void* prev_x, const void* r_prev_ptr, const void* weight,
    int T, int commit_now, void* stream)
{
    qwen4_ple_conv_deferred_kernel<<<32, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)GV_NORMED, (const __nv_bfloat16*)GV_RAW, (__nv_bfloat16*)STREAMS,
        (__nv_bfloat16*)conv_state, (__nv_bfloat16*)prev_x, (const int32_t*)r_prev_ptr,
        (const __nv_bfloat16*)weight, T, commit_now);
}

void launch_qwen4_moe_accum_shared(
    const void* DN, const void* W, const void* SG, const void* SH, void* OUT, int T, void* stream)
{
    int blocks = (T * 2048 + 255) / 256;
    qwen4_moe_accum_shared_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)DN, (const __nv_bfloat16*)W, (const __nv_bfloat16*)SG,
        (const __nv_bfloat16*)SH, (__nv_bfloat16*)OUT, T);
}


void launch_qwen4_gdn_ab_proj(const void* X, const void* W, void* OUT, int T, void* stream) {
    qwen4_gdn_ab_proj_kernel<<<T * 8, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)X, (const __nv_bfloat16*)W, (__nv_bfloat16*)OUT, T);
}

void launch_qwen4_router_top8(const void* LOGITS, void* IDX_OUT, void* W_OUT, int norm_topk, int T, void* stream) {
    qwen4_router_top8_kernel<<<T, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)LOGITS, (int32_t*)IDX_OUT, (__nv_bfloat16*)W_OUT, norm_topk, T);
}


void launch_qwen4_hc_prep_tc(
    const void* HN, const void* WD, const void* WI, void* M_out, void* INJ_out,
    void* scratch, void* counters, int T, int SK, void* stream)
{
    int n_rb = (WI != nullptr) ? 17 : 16;
    qwen4_hc_prep_tc_splitk_kernel<<<dim3(n_rb, SK), 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)HN, (const __nv_bfloat16*)WD, (const __nv_bfloat16*)WI,
        (__nv_bfloat16*)M_out, (__nv_bfloat16*)INJ_out, (float*)scratch, (unsigned int*)counters, T);
}

void launch_qwen4_hc_up_mixed_tc(
    const void* Mv, const void* WU, const void* HN, void* OUT, int T, void* stream)
{
    qwen4_hc_up_mixed_tc_kernel<<<128, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)Mv, (const __nv_bfloat16*)WU, (const __nv_bfloat16*)HN, (__nv_bfloat16*)OUT, T);
}

void launch_qwen4_hc_inject_preact(
    void* STREAMS, const void* BLOCK_OUT, const void* INJ_W, int T, void* stream)
{
    int blocks = (T * 8192 + 255) / 256;
    qwen4_hc_inject_preact_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)STREAMS, (const __nv_bfloat16*)BLOCK_OUT, (const __nv_bfloat16*)INJ_W, T);
}


void launch_qwen4_hc_prep_i8tc(
    const void* HN, const void* WD, const void* SD, const void* WI, void* M_out, void* INJ_out,
    void* scratch, void* counters, int T, int SK, void* stream)
{
    int n_rb = (WI != nullptr) ? 17 : 16;
    qwen4_hc_prep_i8tc_splitk_kernel<<<dim3(n_rb, SK), 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)HN, (const int8_t*)WD, (const float*)SD, (const __nv_bfloat16*)WI,
        (__nv_bfloat16*)M_out, (__nv_bfloat16*)INJ_out, (float*)scratch, (unsigned int*)counters, T);
}

void launch_qwen4_hc_up_mixed_i8tc(
    const void* Mv, const void* WU, const void* SU, const void* HN, void* OUT, int T, void* stream)
{
    qwen4_hc_up_mixed_i8tc_kernel<<<128, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)Mv, (const int8_t*)WU, (const float*)SU,
        (const __nv_bfloat16*)HN, (__nv_bfloat16*)OUT, T);
}

} // extern "C"
