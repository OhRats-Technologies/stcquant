// Water: kernels of the shared decoder (water/decoder): attention inputs and gates, gated delta
// recurrence, short convolution, norms around residuals. Compiled with NVRTC by water/decoder/kernels.py,
// which defines the sizes HEAD_DIM, ROPE_DIM, INDEX_DIM and SHORT_CONV_W and the activation ACT(x).
// Every kernel takes T consecutive tokens: 1 to decode, a chunk of the prompt to prefill.
#include <cuda_bf16.h>

typedef __nv_bfloat16 B;
typedef __nv_bfloat162 B2;

#define GDN_DIM 128
#define GDN_CONV_W 4
#define CONV_SEGMENT 16  // tokens one block convolves; a chunk is split over blocks

static __device__ __forceinline__ float bf16_f(B x) { return __bfloat162float(x); }
static __device__ __forceinline__ B f_bf16(float x) { return __float2bfloat16(x); }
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
//    Grid: (ceil(gdn_c / 256) + 1) x ceil(T / CONV_SEGMENT) blocks, 256 threads. With more than one segment
//    another block still reads the state, so gdn_conv_state_kernel updates it afterwards.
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
    const int column = blockIdx.x % (cblocks + 1);
    const int t0 = (blockIdx.x / (cblocks + 1)) * CONV_SEGMENT;
    const int t1 = min(T, t0 + CONV_SEGMENT);
    if (column == cblocks) {
        const int h = threadIdx.x;
        if (h >= gdn_hv) return;
        const float bias = dt_bias[h];
        const float neg_a = -expf(A_log[h]);
        for (int t = t0; t < t1; ++t) {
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

    const int c = column * 256 + threadIdx.x;
    if (c >= gdn_c) return;

    B* cs = conv_state + (size_t)c * GDN_CONV_W;
    const B* cw = weight + (size_t)c * GDN_CONV_W;
    const float cw0 = __bfloat162float(cw[0]), cw1 = __bfloat162float(cw[1]);
    const float cw2 = __bfloat162float(cw[2]), cw3 = __bfloat162float(cw[3]);
    // The last inputs before t0: the state holds those before the chunk, and a segment is longer than the filter.
    const B* before = QKV + (size_t)t0 * qkv_stride + c;
    B w0 = cs[0];
    B w1 = t0 ? before[-3 * (ptrdiff_t)qkv_stride] : cs[1];
    B w2 = t0 ? before[-2 * (ptrdiff_t)qkv_stride] : cs[2];
    B xn = t0 ? before[-(ptrdiff_t)qkv_stride] : cs[3];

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
    for (int t = t0; t < t1; ++t) {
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
    if (T > CONV_SEGMENT) return;
    cs[0] = w0;
    cs[1] = w1;
    cs[2] = w2;
    cs[3] = xn;
}

// The last GDN_CONV_W inputs of a chunk longer than one segment. Grid: ceil(gdn_c / 256) blocks, 256 threads.
extern "C" __global__ void gdn_conv_state_kernel(
    const B* __restrict__ QKV,
    B* __restrict__ conv_state,
    int gdn_c,
    int T,
    int qkv_stride)
{
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= gdn_c) return;
    #pragma unroll
    for (int i = 0; i < GDN_CONV_W; ++i) {
        conv_state[(size_t)c * GDN_CONV_W + i] = QKV[(size_t)(T - GDN_CONV_W + i) * qkv_stride + c];
    }
}

// ----------------------------------------------------------------------------
// 3. One token of the GDN recurrence + fused gated RMSNorm, state held in registers.
//    The output gate is SiLU(z), or sigmoid(z) with sigmoid_gate. Section 4 computes a chunk.
//    Grid: gdn_hv blocks (1 per HV head), 256 threads (2 halves of 64 K-rows).
// ----------------------------------------------------------------------------
extern "C" __global__ void gdn_recurrent_kernel(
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
    int z_stride,
    int sigmoid_gate)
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
            const float gate = (sigmoid_gate ? 1.0f : gv) / (1.0f + expf(-gv));
            O_out[row_hv * GDN_DIM + v_col] = __float2bfloat16(hv_val * gate);
        }
        __syncthreads();  // the next token overwrites the shared buffers
    }

    #pragma unroll
    for (int j = 0; j < 64; ++j) {
        S_head[(size_t)(k0 + j) * GDN_DIM + v_col] = h[j];
    }
}

// ----------------------------------------------------------------------------
// 4. A chunk of the GDN recurrence. The state columns are independent, so each gets a warp for the whole
//    chunk and the GPU is full; everything that does not depend on the state is computed before and after.
//      gdn_prep: per token and key head [1/|k|, scale/|q|, k.q of the unit vectors * scale, 0]
//      gdn_scan: one warp per state column: S = decay * S + delta * k,  delta = beta * (v - decay * S.k)
//      gdn_norm: SiLU-gated RMSNorm of the results, in place
// ----------------------------------------------------------------------------
extern "C" __global__ void gdn_prep_kernel(  // grid: ceil(T * gdn_hk / 4), 128 threads
    const B* __restrict__ Q,
    const B* __restrict__ K,
    float4* __restrict__ prep,
    float q_scale,
    int gdn_hk,
    int T)
{
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= T * gdn_hk) return;
    const uint2 qp = reinterpret_cast<const uint2*>(Q + (size_t)row * GDN_DIM)[lane];
    const uint2 kp = reinterpret_cast<const uint2*>(K + (size_t)row * GDN_DIM)[lane];
    float qq = 0.0f, kk = 0.0f, qk = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float q = bf16_f(reinterpret_cast<const B*>(&qp)[i]);
        const float k = bf16_f(reinterpret_cast<const B*>(&kp)[i]);
        qq = fmaf(q, q, qq);
        kk = fmaf(k, k, kk);
        qk = fmaf(q, k, qk);
    }
    qq = warp_sum(qq);
    kk = warp_sum(kk);
    qk = warp_sum(qk);
    if (lane) return;
    const float k_inv = rsqrtf(kk + 1e-6f), q_inv = rsqrtf(qq + 1e-6f) * q_scale;
    prep[row] = make_float4(k_inv, q_inv, qk * k_inv * q_inv, 0.0f);
}

struct GdnToken { uint2 q, k; float4 prep; float g; B beta, v; };

extern "C" __global__ void gdn_scan_kernel(  // grid: gdn_hv * GDN_DIM / 8, 256 threads
    const B* __restrict__ Q,
    const B* __restrict__ K,
    const B* __restrict__ V,
    const float4* __restrict__ prep,
    const float* __restrict__ G,
    const B* __restrict__ BETA,
    float* __restrict__ S,
    B* __restrict__ out,
    int gdn_hk,
    int gdn_hv,
    int T)
{
    const int lane = threadIdx.x & 31;
    const int column = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int hv = column / GDN_DIM, j = column % GDN_DIM;
    const int hk = hv / (gdn_hv / gdn_hk);
    float* state = S + ((size_t)hv * GDN_DIM + lane * 4) * GDN_DIM + j;
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = state[i * GDN_DIM];

    #define GDN_LOAD(d, t) { \
        const size_t rk_ = (size_t)(t) * gdn_hk + hk, rv_ = (size_t)(t) * gdn_hv + hv; \
        d.q = reinterpret_cast<const uint2*>(Q + rk_ * GDN_DIM)[lane]; \
        d.k = reinterpret_cast<const uint2*>(K + rk_ * GDN_DIM)[lane]; \
        d.prep = prep[rk_]; d.g = G[rv_]; d.beta = BETA[rv_]; d.v = V[rv_ * GDN_DIM + j]; }
    GdnToken next;
    GDN_LOAD(next, 0)
    for (int t = 0; t < T; ++t) {
        const GdnToken now = next;
        if (t + 1 < T) GDN_LOAD(next, t + 1)  // in flight while this token is computed
        float k[4], sk = 0.0f, sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            k[i] = bf16_f(reinterpret_cast<const B*>(&now.k)[i]);
            sk = fmaf(s[i], k[i], sk);
            sq = fmaf(s[i], bf16_f(reinterpret_cast<const B*>(&now.q)[i]), sq);
        }
        // Two sums at once: after the first exchange even lanes add up sk and odd lanes sq.
        const bool odd = lane & 1;
        float y = (odd ? sq : sk) + __shfl_xor_sync(0xffffffffu, odd ? sk : sq, 1);
        #pragma unroll
        for (int o = 16; o > 1; o >>= 1) y += __shfl_xor_sync(0xffffffffu, y, o);
        const float other = __shfl_xor_sync(0xffffffffu, y, 1);
        sk = odd ? other : y;
        sq = odd ? y : other;

        const float decay = expf(now.g);
        const float delta = bf16_f(now.beta) * (bf16_f(now.v) - decay * sk * now.prep.x);
        const float dk = delta * now.prep.x;
        #pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = fmaf(dk, k[i], decay * s[i]);
        if (lane == 0) {
            out[((size_t)t * gdn_hv + hv) * GDN_DIM + j] = __float2bfloat16(fmaf(delta, now.prep.z, decay * sq * now.prep.y));
        }
    }
    #undef GDN_LOAD
    #pragma unroll
    for (int i = 0; i < 4; ++i) state[i * GDN_DIM] = s[i];
}

extern "C" __global__ void gdn_norm_kernel(  // grid: ceil(T * gdn_hv / 4), 128 threads
    B* __restrict__ out,
    const B* __restrict__ Z,
    const float* __restrict__ NW,
    float norm_eps,
    int gdn_hv,
    int T,
    int z_stride,
    int sigmoid_gate)  // the output gate is sigmoid(z), not SiLU(z)
{
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= T * gdn_hv) return;
    const int t = row / gdn_hv, hv = row % gdn_hv;
    B* o = out + (size_t)row * GDN_DIM + lane * 4;
    const B* z = Z + (size_t)t * z_stride + hv * GDN_DIM + lane * 4;
    float v[4], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = bf16_f(o[i]);
        ss = fmaf(v[i], v[i], ss);
    }
    const float rs = rsqrtf(warp_sum(ss) / (float)GDN_DIM + norm_eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g = bf16_f(z[i]);
        o[i] = __float2bfloat16(NW[lane * 4 + i] * bf16_r(v[i] * rs) * ((sigmoid_gate ? 1.0f : g) / (1.0f + expf(-g))));
    }
}

// ----------------------------------------------------------------------------
// 5. Attention inputs: optional QK RMSNorm + RoPE of the first ROPE_DIM dimensions + new cache rows.
//    With gate_out, each query head is followed by its elementwise output gate.
//    Grid: T * (H_q + 2 * H_kv) blocks, HEAD_DIM threads. Tokens take consecutive cache rows from *first_row,
//    modulo cap in a ring, and turn by row angle_row[t] of the tables. Without tables nothing turns.
//    round_norm rounds the normalized value to BF16 before the weight, as models with plain RMSNorm do.
// ----------------------------------------------------------------------------
extern "C" __global__ void attn_qkv_kernel(
    const B* __restrict__ Q_in,          // (T, q_stride)
    const B* __restrict__ K_in,          // (T, kv_stride)
    const B* __restrict__ V_in,          // (T, kv_stride)
    const float* __restrict__ q_norm_w,  // (HEAD_DIM,) or nullptr
    const float* __restrict__ k_norm_w,
    const float* __restrict__ cos_table, // (positions, ROPE_DIM / 2) or nullptr
    const float* __restrict__ sin_table,
    const int* __restrict__ first_row,   // (1,)
    const int* __restrict__ angle_row,   // (T,)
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
    const int row = is_ring ? (*first_row + t) % cap : *first_row + t;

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
    if (cos_table && d < ROPE_DIM) {
        const float other = (d < ROPE_DIM / 2) ? -s_x[d + ROPE_DIM / 2] : s_x[d - ROPE_DIM / 2];
        const size_t angle = (size_t)angle_row[t] * (ROPE_DIM / 2) + (d < ROPE_DIM / 2 ? d : d - ROPE_DIM / 2);
        x = x * cos_table[angle] + other * sin_table[angle];
    }
    if (is_q) Q_out[((size_t)t * H_q + h) * HEAD_DIM + d] = __float2bfloat16(x);
    else K_cache[((size_t)h * cap + row) * HEAD_DIM + d] = __float2bfloat16(x);
}

// ----------------------------------------------------------------------------
// 6. One sigmoid gate per head, computed from the layer input, times the attention output.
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
// 7. Gated short convolution: y = C * conv(B * x), window held in registers.
//    Grid: ceil(D / 256) x ceil(T / SHORT_CONV_SEGMENT) blocks, 256 threads. With more than one segment
//    another block still reads the state, so a second launch with `state_only` updates it afterwards.
// ----------------------------------------------------------------------------
#define SHORT_CONV_SEGMENT (SHORT_CONV_W > CONV_SEGMENT ? SHORT_CONV_W : CONV_SEGMENT)

extern "C" __global__ void short_conv_kernel(
    const B* __restrict__ BCx,       // (T, 3 * D): B, C, x
    B* __restrict__ state,           // (D, SHORT_CONV_W - 1), oldest first
    const B* __restrict__ weight,    // (D, SHORT_CONV_W)
    const B* __restrict__ bias,      // (D,) or nullptr
    B* __restrict__ out,             // (T, D)
    int D, int T, int state_only)
{
    const int columns = (D + 255) >> 8;
    const int d = (blockIdx.x % columns) * 256 + threadIdx.x;
    if (d >= D) return;
    const int t0 = state_only ? T : (blockIdx.x / columns) * SHORT_CONV_SEGMENT;
    const int t1 = min(T, t0 + SHORT_CONV_SEGMENT);
    float win[SHORT_CONV_W], w[SHORT_CONV_W];
    #pragma unroll
    for (int i = 0; i < SHORT_CONV_W; ++i) w[i] = bf16_f(weight[(size_t)d * SHORT_CONV_W + i]);
    B* st = state + (size_t)d * (SHORT_CONV_W - 1);
    #pragma unroll
    for (int i = 1; i < SHORT_CONV_W; ++i) {  // the last inputs before t0
        if (t0) {
            const B* row = BCx + (size_t)(t0 - SHORT_CONV_W + i) * 3 * D + d;
            win[i] = bf16_r(bf16_f(row[0]) * bf16_f(row[2 * D]));
        } else {
            win[i] = bf16_f(st[i - 1]);
        }
    }
    const float b = bias ? bf16_f(bias[d]) : 0.0f;
    for (int t = t0; t < t1; ++t) {
        const B* row = BCx + (size_t)t * 3 * D + d;
        #pragma unroll
        for (int i = 1; i < SHORT_CONV_W; ++i) win[i - 1] = win[i];
        win[SHORT_CONV_W - 1] = bf16_r(bf16_f(row[0]) * bf16_f(row[2 * D]));
        float acc = win[0] * w[0];
        #pragma unroll
        for (int i = 1; i < SHORT_CONV_W; ++i) acc = fmaf(win[i], w[i], acc);
        out[(size_t)t * D + d] = __float2bfloat16(bf16_f(row[D]) * bf16_r(acc + b));
    }
    if (T > SHORT_CONV_SEGMENT && !state_only) return;
    #pragma unroll
    for (int i = 1; i < SHORT_CONV_W; ++i) st[i - 1] = __float2bfloat16(win[i]);
}

// ----------------------------------------------------------------------------
// 8. Residual between two norms: h += rmsnorm(x) * post_w, then next = rmsnorm(h) * next_w.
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
    int H, float post_eps, float next_eps)
{
    const int tid = threadIdx.x;
    __shared__ float s_sum[8];
    h_io += (size_t)blockIdx.x * H;
    X += (size_t)blockIdx.x * H;
    next_out += (size_t)blockIdx.x * H;
    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) { const float x = bf16_f(X[i]); ss += x * x; }
    const float inv_x = inv_rms_256(ss, s_sum, H, post_eps);
    ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float r = bf16_r(bf16_f(h_io[i]) + bf16_r(bf16_r(bf16_f(X[i]) * inv_x) * bf16_f(post_w[i])));
        h_io[i] = __float2bfloat16(r);
        ss += r * r;
    }
    const float inv_h = inv_rms_256(ss, s_sum, H, next_eps);
    for (int i = tid; i < H; i += 256) next_out[i] = __float2bfloat16(bf16_r(bf16_f(h_io[i]) * inv_h) * bf16_f(next_w[i]));
}

// ----------------------------------------------------------------------------
// 9. ACT(gate) * up. Grid: ceil(T * H / 256) blocks, 256 threads.
// ----------------------------------------------------------------------------
extern "C" __global__ void gated_act_kernel(const B* __restrict__ GU, B* __restrict__ out, int H, int T)
{
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)T * H) return;
    const size_t t = i / H, c = i - t * H;
    const float g = bf16_f(GU[t * 2 * H + c]);
    out[i] = __float2bfloat16(bf16_r(ACT(g)) * bf16_f(GU[t * 2 * H + H + c]));
}

// ----------------------------------------------------------------------------
// 10. Gated delta over a block of drafted tokens. The state may only read tokens that were accepted, so a block
//     leaves it alone and keeps its own inputs. The next block first reads the accepted ones, *r_prev_ptr in number.
//     Grids as in sections 2 and 3, for one segment.
// ----------------------------------------------------------------------------
extern "C" __global__ void gdn_conv_gate_draft_kernel(
    const B* __restrict__ QKV,
    const B* __restrict__ AB,
    B* __restrict__ conv_state,
    B* __restrict__ prev_x,
    const int* __restrict__ r_prev_ptr,      // device scalar in [0, MAX_T]
    const B* __restrict__ weight,
    B* __restrict__ Q_out,
    B* __restrict__ K_out,
    B* __restrict__ V_out,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    B* __restrict__ beta_out,
    float* __restrict__ g_out,
    int gdn_hk, int gdn_hv, int T, int qkv_stride)
{
    const int kd = gdn_hk * GDN_DIM, vd = gdn_hv * GDN_DIM, C = 2 * kd + vd, HV = gdn_hv;
    const int cblocks = (C + 255) / 256;

    if (blockIdx.x == cblocks) {
        for (int idx = threadIdx.x; idx < T * HV; idx += blockDim.x) {
            const int t = idx / HV;
            const int h = idx - t * HV;
            const B* abt = AB + (size_t)t * (2 * HV);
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

    const int r_prev = *r_prev_ptr;
    B* cs = conv_state + (size_t)c * GDN_CONV_W;
    B win[GDN_CONV_W];
    #pragma unroll
    for (int i = 0; i < GDN_CONV_W; ++i) win[i] = cs[i];

    for (int p = 0; p < r_prev; ++p) {
        #pragma unroll
        for (int i = 0; i < GDN_CONV_W - 1; ++i) win[i] = win[i + 1];
        win[GDN_CONV_W - 1] = prev_x[(size_t)p * C + c];
    }
    if (r_prev > 0) {
        #pragma unroll
        for (int i = 0; i < GDN_CONV_W; ++i) cs[i] = win[i];
    }

    float cw[GDN_CONV_W];
    #pragma unroll
    for (int i = 0; i < GDN_CONV_W; ++i) cw[i] = __bfloat162float(weight[(size_t)c * GDN_CONV_W + i]);

    for (int t = 0; t < T; ++t) {
        const B xn = QKV[(size_t)t * qkv_stride + c];
        prev_x[(size_t)t * C + c] = xn;
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < GDN_CONV_W - 1; ++i) acc += cw[i] * __bfloat162float(win[i + 1]);
        acc += cw[GDN_CONV_W - 1] * __bfloat162float(xn);
        acc = acc / (1.0f + expf(-acc));
        const B outv = __float2bfloat16(acc);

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
}

extern "C" __global__ void gdn_recurrent_draft_kernel(
    const B* __restrict__ Q,
    const B* __restrict__ K_cur,
    const B* __restrict__ V_cur,
    const B* __restrict__ Z_cur,
    const float* __restrict__ G_cur,
    const B* __restrict__ B_cur,
    const B* __restrict__ K_prev,
    const B* __restrict__ V_prev,
    const float* __restrict__ G_prev,
    const B* __restrict__ B_prev,
    const int* __restrict__ r_prev_ptr,
    float* __restrict__ S,
    const float* __restrict__ NW,
    float norm_eps,
    B* __restrict__ O_out,
    float q_scale, int gdn_hk, int gdn_hv, int T, int z_stride, int sigmoid_gate)
{
    const int H = gdn_hk, HV = gdn_hv;
    const int i_hv = blockIdx.x;
    if (i_hv >= HV) return;
    const int i_h = i_hv / (HV / H);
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

    auto load_norm128 = [&](const B* src, float* dst, float sc) {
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

    const int r_prev = *r_prev_ptr;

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

    if (r_prev > 0) {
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
            const float gv = __bfloat162float(Z_cur[(size_t)t * z_stride + (size_t)i_hv * 128 + v_col]);
            const float sig_g = (sigmoid_gate ? 1.0f : gv) / (1.0f + expf(-gv));
            O_out[((size_t)t * HV + i_hv) * 128 + v_col] = __float2bfloat16(hv_val * sig_g);
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 11. Index of sparse attention. Row p of KEYS holds the index key of token p, and the last row of a complete group
//     of INDEX_GROUP tokens holds the key of the group instead: the mean of its tokens, normalized and turned to the
//     position of its first token. So the rows can be cut at any position like those of attention.
// ----------------------------------------------------------------------------
#ifdef INDEX_DIM
static __device__ __forceinline__ void index_norm_turn(float x, const float* w, const float* cos_row, const float* sin_row, float eps, B* out) {
    const int d = threadIdx.x;
    __shared__ float s_sum[INDEX_DIM / 32], s_x[INDEX_DIM];
    const float ss = warp_sum(x * x);
    if ((d & 31) == 0) s_sum[d >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < INDEX_DIM / 32; ++i) total += s_sum[i];
    x = bf16_r(x * rsqrtf(total / (float)INDEX_DIM + eps) * w[d]);
    s_x[d] = x;
    __syncthreads();
    if (d < ROPE_DIM) {
        const int half = ROPE_DIM / 2, i = d < half ? d : d - half;
        x = x * cos_row[i] + (d < half ? -s_x[d + half] : s_x[d - half]) * sin_row[i];
    }
    out[d] = f_bf16(x);
}

// Grid: T * (heads + 1) blocks, INDEX_DIM threads. QK holds the queries of the heads and then the key.
extern "C" __global__ void index_tokens_kernel(
    const B* __restrict__ QK, const float* __restrict__ q_norm, const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    const int* __restrict__ first_row, B* __restrict__ Q_out, B* __restrict__ KEYS, float eps, int heads, int qk_stride)
{
    const int t = blockIdx.x / (heads + 1), h = blockIdx.x % (heads + 1), d = threadIdx.x, row = *first_row + t;
    const B* src = QK + (size_t)t * qk_stride + h * INDEX_DIM;
    if (h == heads) { KEYS[(size_t)row * INDEX_DIM + d] = src[d]; return; }
    const size_t angle = (size_t)row * (ROPE_DIM / 2);
    index_norm_turn(bf16_f(src[d]), q_norm, cos_table + angle, sin_table + angle, eps, Q_out + ((size_t)t * heads + h) * INDEX_DIM);
}

// Grid: T blocks, INDEX_DIM threads.
extern "C" __global__ void index_groups_kernel(
    const float* __restrict__ k_norm, const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    const int* __restrict__ first_row, B* __restrict__ KEYS, float eps)
{
    const int last = *first_row + blockIdx.x, d = threadIdx.x;
    if ((last + 1) % INDEX_GROUP) return;
    const int first = last + 1 - INDEX_GROUP;
    float mean = 0.0f;
    for (int p = first; p <= last; ++p) mean += bf16_f(KEYS[(size_t)p * INDEX_DIM + d]);
    const size_t angle = (size_t)first * (ROPE_DIM / 2);
    index_norm_turn(bf16_r(mean / INDEX_GROUP), k_norm, cos_table + angle, sin_table + angle, eps, KEYS + (size_t)last * INDEX_DIM);
}

static __device__ __forceinline__ void mma_bf16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// scores[t][g] = sum over the 4 heads of relu(query . group key) * scale, for the groups complete at the last token.
// Grid: (any number, ceil(T / 4)) blocks, 128 threads. A warp multiplies 16 rows, 4 tokens of 4 heads, with 8 groups.
extern "C" __global__ void index_scores_kernel(
    const B* __restrict__ Q, const B* __restrict__ KEYS, const int* __restrict__ first_row, float* __restrict__ scores,
    int T, int stride, float scale)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const int t0 = blockIdx.y * 4, groups = (*first_row + T) / INDEX_GROUP;
    uint4 lo[INDEX_DIM / 32], hi[INDEX_DIM / 32];
    #pragma unroll
    for (int i = 0; i < INDEX_DIM / 32; ++i) {
        const int a = min(t0 * 4 + g, T * 4 - 1), b = min(t0 * 4 + g + 8, T * 4 - 1);
        lo[i] = reinterpret_cast<const uint4*>(Q + (size_t)a * INDEX_DIM)[i * 4 + c];
        hi[i] = reinterpret_cast<const uint4*>(Q + (size_t)b * INDEX_DIM)[i * 4 + c];
    }
    for (int k0 = (blockIdx.x * 4 + warp) * 8; k0 < groups; k0 += gridDim.x * 32) {
        const int k = min(k0 + g, groups - 1);
        const uint4* key = reinterpret_cast<const uint4*>(KEYS + ((size_t)(k + 1) * INDEX_GROUP - 1) * INDEX_DIM);
        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < INDEX_DIM / 32; ++i) {
            const uint4 x = key[i * 4 + c];
            mma_bf16(p, lo[i].x, hi[i].x, lo[i].y, hi[i].y, x.x, x.y);
            mma_bf16(p, lo[i].z, hi[i].z, lo[i].w, hi[i].w, x.z, x.w);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            p[i] = fmaxf(p[i], 0.0f);
            p[i] += __shfl_xor_sync(0xffffffffu, p[i], 4);
            p[i] += __shfl_xor_sync(0xffffffffu, p[i], 8);
        }
        if (g & 3) continue;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = t0 + (g >> 2) + (i & 2), column = k0 + 2 * c + (i & 1);
            if (t < T && column < groups) scores[(size_t)t * stride + column] = p[i] * scale;
        }
    }
}

// Rows that token t attends to: the tokens of its chosen groups, then those after the last complete group, then -1.
// Grid: T blocks, 128 threads.
extern "C" __global__ void index_rows_kernel(
    const int* __restrict__ chosen, const int* __restrict__ first_row, int* __restrict__ rows, int top_k, int width)
{
    const int t = blockIdx.x, p = *first_row + t, complete = (p + 1) / INDEX_GROUP, taken = min(complete, top_k);
    chosen += (size_t)t * top_k;
    rows += (size_t)t * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const int group = i / INDEX_GROUP, tail = (complete - taken) * INDEX_GROUP + i;
        rows[i] = group < taken ? chosen[group] * INDEX_GROUP + i % INDEX_GROUP : tail <= p ? tail : -1;
    }
}
#endif
