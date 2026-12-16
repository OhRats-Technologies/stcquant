#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Flat-cost Deferred-Commit Multi-Token GDN Verify Kernels (T = 1..8).
//
// Proved in STCQuant.ParetoWall (delta_deferred_commit_exact, conv_deferred_commit_exact):
// Keeping the committed state S_prev (and conv_state) one speculative cycle behind and
// replaying the previous cycle's accepted prefix `r_prev` (0..8) in registers before
// stepping through the current cycle's `T` speculative tokens:
//   1. Commits the exact state `deltaRun S_prev accepted_prev` to HBM in 1 read + 1 write;
//   2. Produces the exact outputs `o[0..T-1]` for all T speculative tokens in registers
//      without overwriting the committed state;
//   3. Needs ZERO state snapshot copies, ZERO extra 63 MB VRAM, and works inside a static
//      CUDA graph (`r_prev` is a device int32 scalar).

constexpr int CONV_W = 4;
constexpr int MAX_T = 8;

// ============================================================================
// 1. Deferred-commit multi-token causal conv + gates (T = 1..8)
//    Y layout: (T, y_stride) bf16 where y_stride = C + vd + 2*HV (12352 for Qwen4).
//    Writes contiguous Q (T, kd), K (T, kd), V (T, vd), beta (T, HV), g (T, HV).
//    Also updates committed conv_state by r_prev steps from prev_x, and saves Y[0..T-1, 0..C-1]
//    into prev_x (double-buffered or in-place after reading r_prev!).
// ============================================================================
__global__ void gdn_conv_gate_deferred_kernel(
    const __nv_bfloat16* __restrict__ Y,         // (T, y_stride)
    __nv_bfloat16* __restrict__ conv_state,      // (C, 4) committed at start of prev cycle
    __nv_bfloat16* __restrict__ prev_x,          // (MAX_T, C) saved raw qkv from prev cycle
    const int32_t* __restrict__ r_prev_ptr,      // device scalar in [0, MAX_T]
    const __nv_bfloat16* __restrict__ weight,    // (C, 4)
    __nv_bfloat16* __restrict__ Q_out,           // (T, kd)
    __nv_bfloat16* __restrict__ K_out,           // (T, kd)
    __nv_bfloat16* __restrict__ V_out,           // (T, vd)
    __nv_bfloat16* __restrict__ Z_out,           // (T, vd) contiguous z slice
    const __nv_bfloat16* __restrict__ A_log,     // (HV,)
    const __nv_bfloat16* __restrict__ dt_bias,   // (HV,)
    __nv_bfloat16* __restrict__ beta_out,        // (T, HV)
    float* __restrict__ g_out,                   // (T, HV)
    int64_t* __restrict__ cum_len,               // optional cache counter
    int kd, int vd, int HV, int T)
{
    const int C = 2 * kd + vd;
    const int y_stride = C + vd + 2 * HV;
    const int r_prev = (r_prev_ptr != nullptr) ? *r_prev_ptr : 0;

    if (blockIdx.x == 0 && threadIdx.x == 0 && cum_len != nullptr && r_prev > 0) {
        *cum_len += (int64_t)r_prev;
    }

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int cblocks = (C + blockDim.x - 1) / blockDim.x;
    if (blockIdx.x >= cblocks) {
        // Gate + Z-copy blocks
        const int idx = (blockIdx.x - cblocks) * blockDim.x + threadIdx.x;
        if (idx < T * HV) {
            const int t = idx / HV;
            const int h = idx - t * HV;
            const __nv_bfloat16* yt = Y + (size_t)t * y_stride;
            const float bv = __bfloat162float(yt[C + vd + h]);
            beta_out[(size_t)t * HV + h] = __float2bfloat16(1.0f / (1.0f + expf(-bv)));
            const float x = __bfloat162float(yt[C + vd + HV + h]) + __bfloat162float(dt_bias[h]);
            const float sp = x > 20.0f ? x : log1pf(expf(x));
            g_out[(size_t)t * HV + h] = -expf(__bfloat162float(A_log[h])) * sp;
        }
        return;
    }
    if (c >= C) return;

    // 1. Load committed conv window and advance by r_prev accepted tokens from prev_x
    __nv_bfloat16* cs = conv_state + (size_t)c * CONV_W;
    __nv_bfloat16 win[CONV_W];
    #pragma unroll
    for (int i = 0; i < CONV_W; ++i) win[i] = cs[i];

    for (int p = 0; p < r_prev; ++p) {
        #pragma unroll
        for (int i = 0; i < CONV_W - 1; ++i) win[i] = win[i + 1];
        win[CONV_W - 1] = prev_x[(size_t)p * C + c];
    }
    if (r_prev > 0) {
        #pragma unroll
        for (int i = 0; i < CONV_W; ++i) cs[i] = win[i];
    }

    // 2. Load 4 conv weights once
    float cw[CONV_W];
    #pragma unroll
    for (int i = 0; i < CONV_W; ++i) cw[i] = __bfloat162float(weight[(size_t)c * CONV_W + i]);

    // 3. Step through T speculative tokens in registers, saving raw inputs into prev_x
    //    and emitting contiguous Q, K, V (plus copying Z for c < vd!)
    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16 xn = Y[(size_t)t * y_stride + c];
        prev_x[(size_t)t * C + c] = xn;

        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < CONV_W - 1; ++i) acc += cw[i] * __bfloat162float(win[i + 1]);
        acc += cw[CONV_W - 1] * __bfloat162float(xn);
        acc = __fdividef(acc, 1.0f + __expf(-acc));
        const __nv_bfloat16 outv = __float2bfloat16(acc);

        if (c < kd) {
            Q_out[(size_t)t * kd + c] = outv;
        } else if (c < 2 * kd) {
            K_out[(size_t)t * kd + (c - kd)] = outv;
        } else {
            V_out[(size_t)t * vd + (c - 2 * kd)] = outv;
        }
        if (c < vd && Z_out != nullptr) {
            Z_out[(size_t)t * vd + c] = Y[(size_t)t * y_stride + C + c];
        }

        #pragma unroll
        for (int i = 0; i < CONV_W - 1; ++i) win[i] = win[i + 1];
        win[CONV_W - 1] = xn;
    }
}

// ============================================================================
// 2A. Deferred-commit Register-Resident GDN Recurrent Kernel (BV=32, 128 blocks/layer)
//     Grid = (HV * (V / 32)) = 128 blocks, 128 threads (4 warps x 32 V-lanes).
//     Each thread holds 32 state floats h[0..31] in registers -> 100% coalesced 128B
//     reads/writes of S (HV, K, V) float32!
//     Performs:
//       1. Read S_committed once into registers h[0..31].
//       2. Advance r_prev steps from prev_(k, v, g, beta); write S_committed back to HBM once!
//       3. Roll forward T speculative steps from cur_(q, k, v, g, beta); write O[0..T-1].
//     (Note: saving cur_(k, v, g, beta) into prev_* is done by simply swapping buffer pointers
//      on the host or copying inside block 0 / or passing ping-pong buffers — zero extra HBM copy!)
// ============================================================================
__device__ __forceinline__ void gdn_l2norm_128(
    const __nv_bfloat16* __restrict__ src, float* s_vec, float scale, int tid)
{
    const int lane = tid & 31, wid = tid >> 5;
    __shared__ float s_nred[4];
    float v = __bfloat162float(src[tid]);
    float ss = v * v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) s_nred[wid] = ss;
    __syncthreads();
    const float tot = s_nred[0] + s_nred[1] + s_nred[2] + s_nred[3];
    const float inv = rsqrtf(tot + 1e-6f) * scale;
    s_vec[tid] = v * inv;
    __syncthreads();
}

__global__ void gdn_recurrent_deferred_bv32_kernel(
    const __nv_bfloat16* __restrict__ Q,         // (T, H, 128)
    const __nv_bfloat16* __restrict__ K_cur,     // (T, H, 128)
    const __nv_bfloat16* __restrict__ V_cur,     // (T, HV, 128)
    const float* __restrict__ G_cur,             // (T, HV)
    const __nv_bfloat16* __restrict__ B_cur,     // (T, HV)
    const __nv_bfloat16* __restrict__ K_prev,    // (MAX_T, H, 128)
    const __nv_bfloat16* __restrict__ V_prev,    // (MAX_T, HV, 128)
    const float* __restrict__ G_prev,            // (MAX_T, HV)
    const __nv_bfloat16* __restrict__ B_prev,    // (MAX_T, HV)
    const int32_t* __restrict__ r_prev_ptr,      // device scalar in [0, MAX_T]
    float* __restrict__ S,                       // (HV, 128, 128) committed state
    __nv_bfloat16* __restrict__ O_out,           // (T, HV, 128)
    int H, int HV, float q_scale, int T, int commit_now)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;  // 0..31 along V
    const int wid = tid >> 5;   // 0..3 along K (each owns 32 rows: wid*32 .. wid*32+31)

    const int i_v = blockIdx.x & 3;
    const int i_hv = blockIdx.x >> 2;
    if (i_hv >= HV) return;
    const int i_h = i_hv / (HV / H);
    const int v_col = i_v * 32 + lane;

    float* S_head = S + (size_t)i_hv * (128 * 128);
    float h[32];
    const int k0 = wid * 32;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        h[j] = S_head[(size_t)(k0 + j) * 128 + v_col];
    }

    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_red[4][32];

    const int r_prev = (r_prev_ptr != nullptr) ? *r_prev_ptr : 0;

    // Phase 1: Replay r_prev accepted steps from previous cycle and commit S to HBM
    for (int p = 0; p < r_prev; ++p) {
        gdn_l2norm_128(K_prev + ((size_t)p * H + i_h) * 128, s_k, 1.0f, tid);
        const float decay = expf(G_prev[(size_t)p * HV + i_hv]);
        const float beta = __bfloat162float(B_prev[(size_t)p * HV + i_hv]);
        const float v_val = __bfloat162float(V_prev[((size_t)p * HV + i_hv) * 128 + v_col]);

        float dot_k = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            h[j] *= decay;
            dot_k = fmaf(h[j], s_k[k0 + j], dot_k);
        }
        s_red[wid][lane] = dot_k;
        __syncthreads();
        const float pred = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
        const float delta = beta * (v_val - pred);
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            h[j] = fmaf(s_k[k0 + j], delta, h[j]);
        }
        __syncthreads();
    }

    if (r_prev > 0) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            S_head[(size_t)(k0 + j) * 128 + v_col] = h[j];
        }
    }

    // Phase 2: Roll forward T speculative steps in registers and emit O_out[0..T-1]
    for (int t = 0; t < T; ++t) {
        gdn_l2norm_128(K_cur + ((size_t)t * H + i_h) * 128, s_k, 1.0f, tid);
        gdn_l2norm_128(Q + ((size_t)t * H + i_h) * 128, s_q, q_scale, tid);
        const float decay = expf(G_cur[(size_t)t * HV + i_hv]);
        const float beta = __bfloat162float(B_cur[(size_t)t * HV + i_hv]);
        const float v_val = __bfloat162float(V_cur[((size_t)t * HV + i_hv) * 128 + v_col]);

        float dot_k = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            h[j] *= decay;
            dot_k = fmaf(h[j], s_k[k0 + j], dot_k);
        }
        s_red[wid][lane] = dot_k;
        __syncthreads();
        const float pred = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
        const float delta = beta * (v_val - pred);

        float dot_q = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            h[j] = fmaf(s_k[k0 + j], delta, h[j]);
            dot_q = fmaf(h[j], s_q[k0 + j], dot_q);
        }
        s_red[wid][lane] = dot_q;
        __syncthreads();
        if (wid == 0) {
            const float ov = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
            O_out[((size_t)t * HV + i_hv) * 128 + v_col] = __float2bfloat16(ov);
        }
        __syncthreads();
    }

    // Optional immediate commit (for T=1 standard non-speculative mode!)
    if (commit_now) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            S_head[(size_t)(k0 + j) * 128 + v_col] = h[j];
        }
    }
}

// ============================================================================
// 2B. Fused Deferred-Commit GDN + Gated RMSNorm Epilogue (BV=128, 32 blocks x 256 threads)
//     Each block owns 1 full value head (V=128, K=128):
//       - 256 threads = (kw = 0..1) x (v = 0..127), so each thread owns 64 rows of K
//         for 1 contiguous column v = tid & 127 (100% coalesced!).
//       - Because 1 block holds all 128 output elements o[0..127] for head i_hv, it applies
//         the exact Qwen4MoeTextRMSNormGated in registers/shared memory with ZERO extra launch!
// ============================================================================
__global__ void gdn_recurrent_deferred_fusednorm_kernel(
    const __nv_bfloat16* __restrict__ Q,         // (T, H, 128)
    const __nv_bfloat16* __restrict__ K_cur,     // (T, H, 128)
    const __nv_bfloat16* __restrict__ V_cur,     // (T, HV, 128)
    const __nv_bfloat16* __restrict__ Z_cur,     // (T, HV, 128)
    const float* __restrict__ G_cur,             // (T, HV)
    const __nv_bfloat16* __restrict__ B_cur,     // (T, HV)
    const __nv_bfloat16* __restrict__ K_prev,    // (MAX_T, H, 128)
    const __nv_bfloat16* __restrict__ V_prev,    // (MAX_T, HV, 128)
    const float* __restrict__ G_prev,            // (MAX_T, HV)
    const __nv_bfloat16* __restrict__ B_prev,    // (MAX_T, HV)
    const int32_t* __restrict__ r_prev_ptr,
    float* __restrict__ S,                       // (HV, 128, 128)
    const void* __restrict__ NW, int w_f32, float norm_eps,
    __nv_bfloat16* __restrict__ O_out,           // (T, HV, 128) already gated-normed!
    int H, int HV, float q_scale, int T, int commit_now)
{
    const int i_hv = blockIdx.x;
    if (i_hv >= HV) return;
    const int i_h = i_hv / (HV / H);
    const int tid = threadIdx.x;
    const int v_col = tid & 127;     // 0..127
    const int kw = tid >> 7;         // 0 or 1 (owns 64 rows: kw*64 .. kw*64+63)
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

    // Phase 1: Replay r_prev accepted steps and commit S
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

    const float nw_val = (kw == 0)
        ? (w_f32 ? ((const float*)NW)[v_col] : __bfloat162float(((const __nv_bfloat16*)NW)[v_col]))
        : 0.0f;

    // Phase 2: Speculative T steps + fused gated RMSNorm epilogue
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
            // Round o to bf16 to match separate recurrent -> gated norm rounding point
            const float ov = __bfloat162float(__float2bfloat16(dot_q + s_part[v_col]));
            const int lane = v_col & 31, wid = v_col >> 5;
            float ss = ov * ov;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            if (lane == 0) s_nred[wid] = ss;
            __syncwarp();
            // Note: need block sync across warps 0..3
            s_part[v_col] = ov;
        }
        __syncthreads();
        if (kw == 0) {
            const float tot = s_nred[0] + s_nred[1] + s_nred[2] + s_nred[3];
            const float rs = rsqrtf(tot / 128.0f + norm_eps);
            const float ov = s_part[v_col];
            const float xh = __bfloat162float(__float2bfloat16(ov * rs));
            const float hv_val = w_f32 ? (nw_val * xh) : __bfloat162float(__float2bfloat16(nw_val * xh));
            const float gv = __bfloat162float(Z_cur[((size_t)t * HV + i_hv) * 128 + v_col]);
            const float silu_g = gv / (1.0f + expf(-gv));
            O_out[((size_t)t * HV + i_hv) * 128 + v_col] = __float2bfloat16(hv_val * silu_g);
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

extern "C" void launch_gdn_conv_gate_deferred(
    const void* Y, void* conv_state, void* prev_x, const void* r_prev_ptr,
    const void* weight, void* Q_out, void* K_out, void* V_out, void* Z_out,
    const void* A_log, const void* dt_bias, void* beta_out, void* g_out, void* cum_len,
    int kd, int vd, int HV, int T, cudaStream_t stream)
{
    const int C = 2 * kd + vd;
    const int threads = 256;
    const int blocks = (C + threads - 1) / threads + (T * HV + threads - 1) / threads;
    gdn_conv_gate_deferred_kernel<<<blocks, threads, 0, stream>>>(
        (const __nv_bfloat16*)Y, (__nv_bfloat16*)conv_state, (__nv_bfloat16*)prev_x,
        (const int32_t*)r_prev_ptr, (const __nv_bfloat16*)weight,
        (__nv_bfloat16*)Q_out, (__nv_bfloat16*)K_out, (__nv_bfloat16*)V_out, (__nv_bfloat16*)Z_out,
        (const __nv_bfloat16*)A_log, (const __nv_bfloat16*)dt_bias,
        (__nv_bfloat16*)beta_out, (float*)g_out, (int64_t*)cum_len,
        kd, vd, HV, T);
}

extern "C" void launch_gdn_recurrent_deferred_bv32(
    const void* Q, const void* K_cur, const void* V_cur, const void* G_cur, const void* B_cur,
    const void* K_prev, const void* V_prev, const void* G_prev, const void* B_prev,
    const void* r_prev_ptr, void* S, void* O_out,
    int H, int HV, float q_scale, int T, int commit_now, cudaStream_t stream)
{
    gdn_recurrent_deferred_bv32_kernel<<<HV * 4, 128, 0, stream>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K_cur, (const __nv_bfloat16*)V_cur,
        (const float*)G_cur, (const __nv_bfloat16*)B_cur,
        (const __nv_bfloat16*)K_prev, (const __nv_bfloat16*)V_prev,
        (const float*)G_prev, (const __nv_bfloat16*)B_prev,
        (const int32_t*)r_prev_ptr, (float*)S, (__nv_bfloat16*)O_out,
        H, HV, q_scale, T, commit_now);
}

extern "C" void launch_gdn_recurrent_deferred_fusednorm(
    const void* Q, const void* K_cur, const void* V_cur, const void* Z_cur,
    const void* G_cur, const void* B_cur,
    const void* K_prev, const void* V_prev, const void* G_prev, const void* B_prev,
    const void* r_prev_ptr, void* S, const void* NW, int w_f32, float norm_eps,
    void* O_out, int H, int HV, float q_scale, int T, int commit_now, cudaStream_t stream)
{
    gdn_recurrent_deferred_fusednorm_kernel<<<HV, 256, 0, stream>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K_cur, (const __nv_bfloat16*)V_cur,
        (const __nv_bfloat16*)Z_cur, (const float*)G_cur, (const __nv_bfloat16*)B_cur,
        (const __nv_bfloat16*)K_prev, (const __nv_bfloat16*)V_prev,
        (const float*)G_prev, (const __nv_bfloat16*)B_prev,
        (const int32_t*)r_prev_ptr, (float*)S, NW, w_f32, norm_eps, (__nv_bfloat16*)O_out,
        H, HV, q_scale, T, commit_now);
}
