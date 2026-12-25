// Water: kernels of the shared decoder (water/decoder.py): attention inputs and gates, gated delta
// recurrence, short convolution, norms around residuals. Compiled with NVRTC by water/decoder_kernels.py,
// which defines the sizes HEAD_DIM, ROPE_DIM and SHORT_CONV_W and the activation ACT(x).
// Every kernel takes T consecutive tokens: 1 to decode, a chunk of the prompt to prefill.
#include <cuda_bf16.h>

typedef __nv_bfloat16 B;
typedef __nv_bfloat162 B2;

#define GDN_DIM 128
#define GDN_CONV_W 4

static __device__ __forceinline__ float bf16_f(B x) { return __bfloat162float(x); }
static __device__ __forceinline__ float bf16_r(float x) { return __bfloat162float(__float2bfloat16(x)); }

static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ----------------------------------------------------------------------------
// 1. Fused in_proj_[a, b] GEMV: (T, K) x (out_cols, K)^T -> (T, out_cols) BF16
//    Grid: T * (out_cols + 1) / 2 blocks, 64 threads (2 warps per block, 1 output col per warp).
// ----------------------------------------------------------------------------
extern "C" __global__ void gdn_ab_proj_kernel(
    const B* __restrict__ X,
    const B* __restrict__ W,
    B* __restrict__ OUT,
    int K,
    int out_cols)
{
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_blocks = (out_cols + 1) >> 1;
    const int t = blockIdx.x / col_blocks;
    const int col = ((blockIdx.x - t * col_blocks) << 1) + wid;
    if (col >= out_cols) return;

    const B2* x2 = reinterpret_cast<const B2*>(X + (size_t)t * K);
    const B2* w2 = reinterpret_cast<const B2*>(W + (size_t)col * K);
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
extern "C" __global__ void gdn_conv_gate_kernel(
    const B* __restrict__ QKV,
    const B* __restrict__ AB,
    B* __restrict__ conv_state,
    const B* __restrict__ weight,
    B* __restrict__ Q_out,
    B* __restrict__ K_out,
    B* __restrict__ V_out,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    B* __restrict__ beta_out,
    float* __restrict__ g_out,
    int gdn_hk,
    int gdn_hv,
    int T,
    int qkv_stride)
{
    const int gdn_kd = gdn_hk * GDN_DIM;
    const int gdn_vd = gdn_hv * GDN_DIM;
    const int gdn_c = 2 * gdn_kd + gdn_vd;
    const int cblocks = (gdn_c + 255) >> 8;
    if (blockIdx.x == cblocks) {
        const int h = threadIdx.x;
        if (h >= gdn_hv) return;
        const float bias = dt_bias[h];
        const float neg_a = -expf(A_log[h]);
        for (int t = 0; t < T; ++t) {
            const B* ab = AB + (size_t)t * (2 * gdn_hv);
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

    B* cs = conv_state + (size_t)c * GDN_CONV_W;
    const B* cw = weight + (size_t)c * GDN_CONV_W;
    const float cw0 = __bfloat162float(cw[0]), cw1 = __bfloat162float(cw[1]);
    const float cw2 = __bfloat162float(cw[2]), cw3 = __bfloat162float(cw[3]);
    B w0 = cs[0], w1 = cs[1], w2 = cs[2], xn = cs[3];

    B* out;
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
//    Matches GatedDeltaNet of Qwen3.5 (activation="silu").
//    Grid: gdn_hv blocks (1 per HV head), 256 threads (2 halves of 64 K-rows).
// ----------------------------------------------------------------------------
extern "C" __global__ void gdn_recurrent_silu_norm_kernel(
    const B* __restrict__ Q,
    const B* __restrict__ K_cur,
    const B* __restrict__ V_cur,
    const B* __restrict__ Z_cur,
    const float* __restrict__ G_cur,
    const B* __restrict__ B_cur,
    float* __restrict__ S,
    const float* __restrict__ NW,
    float norm_eps,
    B* __restrict__ O_out,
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

    float* S_head = S + (size_t)i_hv * (GDN_DIM * GDN_DIM);
    float h[64];
    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        h[j] = S_head[(size_t)(k0 + j) * GDN_DIM + v_col];
    }

    __shared__ float s_k[GDN_DIM];
    __shared__ float s_q[GDN_DIM];
    __shared__ float s_part[GDN_DIM];
    __shared__ float s_nred[4];

    for (int t = 0; t < T; ++t) {
        const size_t row_h = (size_t)t * gdn_hk + i_h;
        const size_t row_hv = (size_t)t * gdn_hv + i_hv;
        const B* k_src = K_cur + row_h * GDN_DIM;
        const B* q_src = Q + row_h * GDN_DIM;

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
        const float v_val = __bfloat162float(V_cur[row_hv * GDN_DIM + v_col]);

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
            const float xh = bf16_r(s_part[v_col] * rs);
            const float hv_val = NW[v_col] * xh;
            const float gv = __bfloat162float(Z_cur[(size_t)t * z_stride + (size_t)i_hv * GDN_DIM + v_col]);
            const float silu_g = gv / (1.0f + expf(-gv));
            O_out[row_hv * GDN_DIM + v_col] = __float2bfloat16(hv_val * silu_g);
        }
        __syncthreads();  // the next token overwrites the shared buffers
    }

    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        S_head[(size_t)(k0 + j) * GDN_DIM + v_col] = h[j];
    }
}

// ----------------------------------------------------------------------------
// 4. Attention inputs: optional QK RMSNorm + RoPE of the first ROPE_DIM dimensions + new cache rows.
//    With gate_out, each query head is followed by its elementwise output gate.
//    Grid: T * (H_q + 2 * H_kv) blocks, HEAD_DIM threads. Tokens take consecutive positions from *pos_ptr.
//    round_norm rounds the normalized value to BF16 before the weight, as models with plain RMSNorm do.
// ----------------------------------------------------------------------------
extern "C" __global__ void attn_qkv_kernel(
    const B* __restrict__ Q_in,          // (T, q_stride)
    const B* __restrict__ K_in,          // (T, kv_stride)
    const B* __restrict__ V_in,          // (T, kv_stride)
    const float* __restrict__ q_norm_w,  // (HEAD_DIM,) or nullptr
    const float* __restrict__ k_norm_w,
    const float* __restrict__ cos_table, // (positions, ROPE_DIM)
    const float* __restrict__ sin_table,
    const int* __restrict__ pos_ptr,
    B* __restrict__ Q_out,               // (T, H_q, HEAD_DIM)
    B* __restrict__ gate_out,            // (T, H_q, HEAD_DIM) or nullptr
    B* __restrict__ K_cache,             // (H_kv, cap, HEAD_DIM), a ring when is_ring
    B* __restrict__ V_cache,
    float eps, int cap, int is_ring, int H_q, int H_kv, int T, int q_stride, int kv_stride, int round_norm)
{
    const int blocks = H_q + 2 * H_kv;
    const int t = blockIdx.x / blocks;
    const int bid = blockIdx.x - t * blocks;
    const int d = threadIdx.x;
    const int pos = *pos_ptr + t;
    const int row = is_ring ? pos % cap : pos;

    if (bid >= H_q + H_kv) {
        const int h = bid - (H_q + H_kv);
        V_cache[((size_t)h * cap + row) * HEAD_DIM + d] = V_in[(size_t)t * kv_stride + h * HEAD_DIM + d];
        return;
    }
    const bool is_q = bid < H_q;
    const int h = is_q ? bid : bid - H_q;
    const B* src;
    if (is_q) {
        src = Q_in + (size_t)t * q_stride + (size_t)h * (gate_out ? 2 * HEAD_DIM : HEAD_DIM);
        if (gate_out) gate_out[((size_t)t * H_q + h) * HEAD_DIM + d] = src[HEAD_DIM + d];
    } else {
        src = K_in + (size_t)t * kv_stride + h * HEAD_DIM;
    }
    const float* nw = is_q ? q_norm_w : k_norm_w;

    __shared__ float s_sum[HEAD_DIM / 32];
    __shared__ float s_x[HEAD_DIM];
    float x = bf16_f(src[d]);
    if (nw) {
        const float ss = warp_sum(x * x);
        if ((d & 31) == 0) s_sum[d >> 5] = ss;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < HEAD_DIM / 32; ++i) tot += s_sum[i];
        x *= rsqrtf(tot / (float)HEAD_DIM + eps);
        if (round_norm) x = bf16_r(x);
        x = bf16_r(x * nw[d]);
    }
    s_x[d] = x;
    __syncthreads();
    if (d < ROPE_DIM) {
        const float other = (d < ROPE_DIM / 2) ? -s_x[d + ROPE_DIM / 2] : s_x[d - ROPE_DIM / 2];
        x = x * cos_table[(size_t)pos * ROPE_DIM + d] + other * sin_table[(size_t)pos * ROPE_DIM + d];
    }
    if (is_q) Q_out[((size_t)t * H_q + h) * HEAD_DIM + d] = __float2bfloat16(x);
    else K_cache[((size_t)h * cap + row) * HEAD_DIM + d] = __float2bfloat16(x);
}

// ----------------------------------------------------------------------------
// 5. One sigmoid gate per head, computed from the layer input, times the attention output.
//    Grid: T * H_q blocks, 128 threads.
// ----------------------------------------------------------------------------
extern "C" __global__ void attn_head_gate_kernel(
    const B* __restrict__ attn_out,  // (T, H_q, HEAD_DIM)
    const B* __restrict__ X,         // (T, K), K even
    const B* __restrict__ W,         // (H_q, K)
    B* __restrict__ out,             // (T, H_q, HEAD_DIM)
    int H_q, int K)
{
    const int t = blockIdx.x / H_q, h = blockIdx.x - t * H_q, tid = threadIdx.x;
    const B2* x2 = reinterpret_cast<const B2*>(X + (size_t)t * K);
    const B2* w2 = reinterpret_cast<const B2*>(W + (size_t)h * K);
    float acc = 0.0f;
    for (int i = tid; i < (K >> 1); i += 128) {
        const float2 a = __bfloat1622float2(x2[i]), b = __bfloat1622float2(w2[i]);
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
    }
    __shared__ float s_sum[4];
    acc = warp_sum(acc);
    if ((tid & 31) == 0) s_sum[tid >> 5] = acc;
    __syncthreads();
    const float gate = bf16_r(1.0f / (1.0f + expf(-bf16_r(s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]))));
    const size_t base = ((size_t)t * H_q + h) * HEAD_DIM;
    for (int i = tid; i < HEAD_DIM; i += 128) out[base + i] = __float2bfloat16(bf16_f(attn_out[base + i]) * gate);
}

// ----------------------------------------------------------------------------
// 6. Gated short convolution: y = C * conv(B * x), window held in registers.
//    Grid: ceil(D / 256) blocks, 256 threads.
// ----------------------------------------------------------------------------
extern "C" __global__ void short_conv_kernel(
    const B* __restrict__ BCx,       // (T, 3 * D): B, C, x
    B* __restrict__ state,           // (D, SHORT_CONV_W - 1), oldest first
    const B* __restrict__ weight,    // (D, SHORT_CONV_W)
    const B* __restrict__ bias,      // (D,) or nullptr
    B* __restrict__ out,             // (T, D)
    int D, int T)
{
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D) return;
    float win[SHORT_CONV_W], w[SHORT_CONV_W];
    #pragma unroll
    for (int i = 0; i < SHORT_CONV_W; ++i) w[i] = bf16_f(weight[(size_t)d * SHORT_CONV_W + i]);
    B* st = state + (size_t)d * (SHORT_CONV_W - 1);
    #pragma unroll
    for (int i = 1; i < SHORT_CONV_W; ++i) win[i] = bf16_f(st[i - 1]);
    const float b = bias ? bf16_f(bias[d]) : 0.0f;
    for (int t = 0; t < T; ++t) {
        const B* row = BCx + (size_t)t * 3 * D + d;
        #pragma unroll
        for (int i = 1; i < SHORT_CONV_W; ++i) win[i - 1] = win[i];
        win[SHORT_CONV_W - 1] = bf16_r(bf16_f(row[0]) * bf16_f(row[2 * D]));
        float acc = win[0] * w[0];
        #pragma unroll
        for (int i = 1; i < SHORT_CONV_W; ++i) acc = fmaf(win[i], w[i], acc);
        out[(size_t)t * D + d] = __float2bfloat16(bf16_f(row[D]) * bf16_r(acc + b));
    }
    #pragma unroll
    for (int i = 1; i < SHORT_CONV_W; ++i) st[i - 1] = __float2bfloat16(win[i]);
}

// ----------------------------------------------------------------------------
// 7. Residual between two norms: h += rmsnorm(x) * post_w, then next = rmsnorm(h) * next_w.
//    Grid: T blocks, 256 threads.
// ----------------------------------------------------------------------------
static __device__ __forceinline__ float inv_rms_256(float ss, float* s_sum, int H, float eps) {
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += s_sum[i];
    __syncthreads();
    return rsqrtf(tot / (float)H + eps);
}

extern "C" __global__ void residual_norms_kernel(
    B* __restrict__ h_io,            // (T, H), updated in place
    const B* __restrict__ X,         // (T, H)
    const B* __restrict__ post_w,    // (H,)
    const B* __restrict__ next_w,    // (H,)
    B* __restrict__ next_out,        // (T, H)
    int H, float eps)
{
    const int tid = threadIdx.x;
    __shared__ float s_sum[8];
    h_io += (size_t)blockIdx.x * H;
    X += (size_t)blockIdx.x * H;
    next_out += (size_t)blockIdx.x * H;
    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) { const float x = bf16_f(X[i]); ss += x * x; }
    const float inv_x = inv_rms_256(ss, s_sum, H, eps);
    ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float r = bf16_r(bf16_f(h_io[i]) + bf16_r(bf16_r(bf16_f(X[i]) * inv_x) * bf16_f(post_w[i])));
        h_io[i] = __float2bfloat16(r);
        ss += r * r;
    }
    const float inv_h = inv_rms_256(ss, s_sum, H, eps);
    for (int i = tid; i < H; i += 256) next_out[i] = __float2bfloat16(bf16_r(bf16_f(h_io[i]) * inv_h) * bf16_f(next_w[i]));
}

// ----------------------------------------------------------------------------
// 8. ACT(gate) * up. Grid: ceil(T * H / 256) blocks, 256 threads.
// ----------------------------------------------------------------------------
extern "C" __global__ void gated_act_kernel(const B* __restrict__ GU, B* __restrict__ out, int H, int T)
{
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)T * H) return;
    const size_t t = i / H, c = i - t * H;
    const float g = bf16_f(GU[t * 2 * H + c]);
    out[i] = __float2bfloat16(bf16_r(ACT(g)) * bf16_f(GU[t * 2 * H + H + c]));
}
