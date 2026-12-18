#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Flat-cost Multi-Query Causal Full-Attention Verify Kernels (T = 1..8).
//
// Proved in STCQuant.ParetoWall.causal_split_attention_exact & Fuse2Rotary:
//   1. attn_pre_multi: T blocks of 256 threads apply q_norm, k_norm, RoPE and write
//      rotated K[t], V[t] to StaticCache slots pos + t (reading device scalar *POS_PTR).
//      Bit-identical to fuse2_attn_pre_kernel for each token t. Zero speculative mutation
//      of CUM when advance_cum == 0 (rejected suffix slots are simply overwritten next round).
//   2. attn_verify_partial + attn_verify_merge_gate: grid dim3(NC, HKV, T) streams
//      each 64-slot KV chunk across all T queries via L2 cache, enforcing exact causal
//      prefix p <= pos + t directly with zero boolean mask tensor and early chunk exit.

constexpr int ATTN_D = 256;
constexpr int ATTN_G = 8;
constexpr int ATTN_CH = 64;
constexpr int ATTN_WARPS = 8;
constexpr int ATTN_DL = ATTN_D / 32;
constexpr int ATTN_MAX_SPLITS = 64;
constexpr int ATTN_TILE_P = 8;

__device__ __forceinline__ float av_bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// ============================================================================
// 1. Multi-token attn_pre (T blocks x 256 threads)
//    QKV layout: (T, qkv_stride) where qkv_stride = (HQ * 2 + 2 * HKV) * D.
//    COS, SIN layout: (T, cos_stride) where first rot_dim entries per token are used.
// ============================================================================
__global__ void attn_pre_multi_kernel(
    const __nv_bfloat16* __restrict__ QKV,
    const void* __restrict__ QW,
    const void* __restrict__ KW,
    int q_w_f32, int k_w_f32,
    float eps_q, float eps_k,
    const __nv_bfloat16* __restrict__ COS,
    const __nv_bfloat16* __restrict__ SIN,
    int cos_stride,
    __nv_bfloat16* __restrict__ KCACHE,
    __nv_bfloat16* __restrict__ VCACHE,
    long long* __restrict__ POS_PTR,
    __nv_bfloat16* __restrict__ QOUT,      // (T, HQ, D)
    int HQ, int HKV, int max_len, int D, int rot_dim, int T, int advance_cum,
    int ring_sink, int ring_mask)
{
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int sub = tid >> 6;          // 0..3 row group
    const int l64 = tid & 63;          // lane within 64-thread row group
    const int half = rot_dim >> 1;

    __shared__ long long s_pos;
    __shared__ float s_red[4][2];
    __shared__ __nv_bfloat16 s_norm[4][256];

    if (tid == 0) s_pos = *POS_PTR;
    __syncthreads();
    const long long pos = s_pos + (long long)t;
    const long long phys_pos = (ring_mask > 0 && pos >= (long long)ring_sink)
        ? ((long long)ring_sink + ((pos - (long long)ring_sink) & (long long)ring_mask))
        : pos;

    const size_t qkv_stride = (size_t)(HQ * 2 + 2 * HKV) * D;
    const __nv_bfloat16* qkv_t = QKV + (size_t)t * qkv_stride;
    const __nv_bfloat16* cos_t = COS + (size_t)t * cos_stride;
    const __nv_bfloat16* sin_t = SIN + (size_t)t * cos_stride;

    // Copy the HKV value heads into the static cache at pos.
    const __nv_bfloat16* vbase = qkv_t + (size_t)(HQ * 2 + HKV) * D;
    for (int idx = tid; idx < HKV * D; idx += blockDim.x) {
        const int kh = idx / D;
        const int d = idx - kh * D;
        VCACHE[((size_t)kh * max_len + (size_t)phys_pos) * D + d] = vbase[idx];
    }

    const int rows = HQ + HKV;
    for (int row0 = 0; row0 < rows; row0 += 4) {
        const int row = row0 + sub;
        const bool active = row < rows;
        const __nv_bfloat16* src = nullptr;
        const void* wptr = nullptr;
        int wf32 = 0;
        float eps = eps_q;
        if (active) {
            if (row < HQ) {
                src = qkv_t + (size_t)row * (2 * D);
                wptr = QW;
                wf32 = q_w_f32;
                eps = eps_q;
            } else {
                const int kh = row - HQ;
                src = qkv_t + (size_t)(HQ * 2 * D) + (size_t)kh * D;
                wptr = KW;
                wf32 = k_w_f32;
                eps = eps_k;
            }
        }

        if (active) {
            float ss = 0.0f;
            for (int i = l64; i < D; i += 64) {
                const float v = __bfloat162float(src[i]);
                ss += v * v;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            if ((l64 & 31) == 0) s_red[sub][l64 >> 5] = ss;
        }
        __syncthreads();

        if (active) {
            const float total = s_red[sub][0] + s_red[sub][1];
            const float rs = rsqrtf(total / (float)D + eps);
            for (int i = l64; i < D; i += 64) {
                const float x = __bfloat162float(src[i]);
                const float w = wf32 ? ((const float*)wptr)[i]
                                     : __bfloat162float(((const __nv_bfloat16*)wptr)[i]);
                s_norm[sub][i] = __float2bfloat16((x * rs) * (1.0f + w));
            }
        }
        __syncthreads();

        if (active) {
            for (int i = l64; i < D; i += 64) {
                __nv_bfloat16 outv;
                if (i < rot_dim) {
                    const int partner = (i < half) ? (i + half) : (i - half);
                    const float xj = __bfloat162float(s_norm[sub][i]);
                    const float xp = __bfloat162float(s_norm[sub][partner]);
                    const float rot = (i < half) ? -xp : xp;
                    const float c = __bfloat162float(cos_t[i]);
                    const float s = __bfloat162float(sin_t[i]);
                    const float p1 = av_bf16_round(xj * c);
                    const float p2 = av_bf16_round(rot * s);
                    outv = __float2bfloat16(p1 + p2);
                } else {
                    outv = s_norm[sub][i];
                }
                if (row < HQ) {
                    QOUT[((size_t)t * HQ + row) * D + i] = outv;
                } else {
                    const int kh = row - HQ;
                    KCACHE[((size_t)kh * max_len + (size_t)phys_pos) * D + i] = outv;
                }
            }
        }
        __syncthreads();
    }

    if (advance_cum && t == 0 && tid == 0) {
        *POS_PTR = s_pos + (long long)T;
    }
}

// ============================================================================
// 2a. Single-Query (T=1) Dynamic Fixed-Split Causal Partial Kernel
//     Grid: dim3(NC, HKV, 1) with NC <= ATTN_MAX_SPLITS (64), 256 threads.
//     Partitions [0, max_p + 1) dynamically across NC splits so cost is O(pos)
//     and completely independent of Lmax (even at 256K).
// ============================================================================
__global__ void attn_verify_partial_t1_kernel(
    const __nv_bfloat16* __restrict__ Q,   // (1, HQ, D)
    const __nv_bfloat16* __restrict__ Kc,  // (HKV, Lmax, D)
    const __nv_bfloat16* __restrict__ Vc,  // (HKV, Lmax, D)
    const long long* __restrict__ POS_PTR, // device scalar pos
    float* __restrict__ Om,                // (1, NC, HQ, D)
    float* __restrict__ Mx,                // (1, NC, HQ)
    float* __restrict__ Lx,                // (1, NC, HQ)
    int Lmax, int pos_bias, float scale,
    int sink_len, int recent_len, int ring_sink, int ring_mask)
{
    const int c = blockIdx.x;
    const int kh = blockIdx.y;
    const int NC = gridDim.x;
    const int HQ = gridDim.y * ATTN_G;

    const long long max_p = (*POS_PTR) + (long long)pos_bias;
    const int total_len = (ring_mask > 0) ? (int)(max_p + 1) : min((int)(max_p + 1), Lmax);
    const bool windowed = (recent_len > 0) && (total_len > sink_len + recent_len);
    const int eff_len = windowed ? (sink_len + recent_len) : total_len;
    const int tail_base = total_len - recent_len;
    const int chunk = max(16, (eff_len + NC - 1) / NC);
    const int start_p = c * chunk;
    if (start_p >= eff_len) {
        if (threadIdx.x < ATTN_G) {
            const int h = threadIdx.x;
            const size_t idx = (size_t)c * HQ + kh * ATTN_G + h;
            Mx[idx] = -INFINITY;
            Lx[idx] = 0.0f;
        }
        return;
    }

    const int end_p = min(eff_len, start_p + chunk);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __shared__ float s_m[ATTN_WARPS][ATTN_G], s_l[ATTN_WARPS][ATTN_G];
    __shared__ float s_o[ATTN_G][ATTN_D];
    float q[ATTN_G][ATTN_DL], acc[ATTN_G][ATTN_DL], m[ATTN_G], l[ATTN_G];

    #pragma unroll
    for (int h = 0; h < ATTN_G; ++h) {
        const uint4 u = *(const uint4*)(Q + (size_t)(kh * ATTN_G + h) * ATTN_D + lane * ATTN_DL);
        const __nv_bfloat16* qb = (const __nv_bfloat16*)&u;
        #pragma unroll
        for (int j = 0; j < ATTN_DL; ++j) {
            q[h][j] = __bfloat162float(qb[j]);
            acc[h][j] = 0.f;
        }
        m[h] = -INFINITY;
        l[h] = 0.f;
    }

    for (int idx_p = start_p + w; idx_p < end_p; idx_p += ATTN_WARPS) {
        const int p_log = (windowed && idx_p >= sink_len) ? (tail_base + (idx_p - sink_len)) : idx_p;
        const int p = (ring_mask > 0 && p_log >= ring_sink) ? (ring_sink + ((p_log - ring_sink) & ring_mask)) : p_log;
        const size_t off = ((size_t)kh * Lmax + (size_t)p) * ATTN_D + lane * ATTN_DL;
        const uint4 ku = __ldg((const uint4*)(Kc + off));
        const uint4 vu = __ldg((const uint4*)(Vc + off));
        const __nv_bfloat16* kb = (const __nv_bfloat16*)&ku;
        const __nv_bfloat16* vb = (const __nv_bfloat16*)&vu;
        float kf[ATTN_DL], vf[ATTN_DL];
        #pragma unroll
        for (int j = 0; j < ATTN_DL; ++j) {
            kf[j] = __bfloat162float(kb[j]);
            vf[j] = __bfloat162float(vb[j]);
        }
        #pragma unroll
        for (int h = 0; h < ATTN_G; ++h) {
            float s = 0.f;
            #pragma unroll
            for (int j = 0; j < ATTN_DL; ++j) s = fmaf(q[h][j], kf[j], s);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            s *= scale;
            const float mn = fmaxf(m[h], s);
            const float a = __expf(m[h] - mn), e = __expf(s - mn);
            l[h] = l[h] * a + e;
            #pragma unroll
            for (int j = 0; j < ATTN_DL; ++j) acc[h][j] = fmaf(acc[h][j], a, e * vf[j]);
            m[h] = mn;
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < ATTN_G; ++h) { s_m[w][h] = m[h]; s_l[w][h] = l[h]; }
    }
    for (int i = threadIdx.x; i < ATTN_G * ATTN_D; i += blockDim.x) (&s_o[0][0])[i] = 0.f;
    __syncthreads();

    float M[ATTN_G];
    #pragma unroll
    for (int h = 0; h < ATTN_G; ++h) {
        M[h] = -INFINITY;
        #pragma unroll
        for (int v = 0; v < ATTN_WARPS; ++v) M[h] = fmaxf(M[h], s_m[v][h]);
    }
    for (int v = 0; v < ATTN_WARPS; ++v) {
        if (w == v) {
            #pragma unroll
            for (int h = 0; h < ATTN_G; ++h) {
                const float a = m[h] == -INFINITY ? 0.f : expf(m[h] - M[h]);
                #pragma unroll
                for (int j = 0; j < ATTN_DL; ++j) s_o[h][lane * ATTN_DL + j] += acc[h][j] * a;
            }
        }
        __syncthreads();
    }

    const size_t base_om = (size_t)c * HQ;
    for (int i = threadIdx.x; i < ATTN_G * ATTN_D; i += blockDim.x) {
        const int h = i / ATTN_D, d = i % ATTN_D;
        Om[(base_om + kh * ATTN_G + h) * ATTN_D + d] = s_o[h][d];
    }
    if (threadIdx.x < ATTN_G) {
        const int h = threadIdx.x;
        float L = 0.f;
        for (int v = 0; v < ATTN_WARPS; ++v)
            if (s_m[v][h] != -INFINITY) L += s_l[v][h] * expf(s_m[v][h] - M[h]);
        Mx[base_om + kh * ATTN_G + h] = M[h];
        Lx[base_om + kh * ATTN_G + h] = L;
    }
}

// ============================================================================
// 2b. Fused Multi-Query (T = 2..8) KV-Reuse Split-KV Partial Kernel
//     Grid: dim3(NC, HKV, 1) with NC <= ATTN_MAX_SPLITS (64), T * 32 threads.
//     Warp t owns verify token t (all G=8 Q heads); all T warps cooperatively
//     load each (K, V) tile ONCE from HBM into SMEM -> T-fold HBM KV reduction!
// ============================================================================
__global__ void attn_verify_partial_fused_multi_kernel(
    const __nv_bfloat16* __restrict__ Q,   // (T, HQ, D)
    const __nv_bfloat16* __restrict__ Kc,  // (HKV, Lmax, D)
    const __nv_bfloat16* __restrict__ Vc,  // (HKV, Lmax, D)
    const long long* __restrict__ POS_PTR, // device scalar start pos of token 0
    float* __restrict__ Om,                // (T, NC, HQ, D)
    float* __restrict__ Mx,                // (T, NC, HQ)
    float* __restrict__ Lx,                // (T, NC, HQ)
    int Lmax, int pos_bias, float scale)
{
    const int c = blockIdx.x;
    const int kh = blockIdx.y;
    const int NC = gridDim.x;
    const int HQ = gridDim.y * ATTN_G;
    constexpr int HG = ATTN_G / 2; // 4 heads per warp -> 2 warps per token -> zero register spill
    const int warp_id = threadIdx.x >> 5;
    const int t = warp_id >> 1;
    const int h_off = (warp_id & 1) * HG;
    const int lane = threadIdx.x & 31;
    const int T = (blockDim.x >> 5) >> 1;

    const long long base_pos = (*POS_PTR) + (long long)pos_bias;
    const int max_total = min((int)(base_pos + (long long)T), Lmax);
    const int chunk = max(16, (max_total + NC - 1) / NC);
    const int start_p = c * chunk;
    if (start_p >= max_total) {
        if (lane < HG) {
            const size_t idx = ((size_t)t * NC + c) * HQ + kh * ATTN_G + h_off + lane;
            Mx[idx] = -INFINITY;
            Lx[idx] = 0.0f;
        }
        return;
    }

    const int end_p = min(max_total, start_p + chunk);
    const long long my_max_p = base_pos + (long long)t;

    __shared__ __nv_bfloat16 s_K[ATTN_TILE_P][ATTN_D];
    __shared__ __nv_bfloat16 s_V[ATTN_TILE_P][ATTN_D];

    float q[HG][ATTN_DL], acc[HG][ATTN_DL], m[HG], l[HG];
    const __nv_bfloat16* qt = Q + (size_t)t * HQ * ATTN_D;
    #pragma unroll
    for (int h = 0; h < HG; ++h) {
        const uint4 u = *(const uint4*)(qt + (size_t)(kh * ATTN_G + h_off + h) * ATTN_D + lane * ATTN_DL);
        const __nv_bfloat16* qb = (const __nv_bfloat16*)&u;
        #pragma unroll
        for (int j = 0; j < ATTN_DL; ++j) {
            q[h][j] = __bfloat162float(qb[j]);
            acc[h][j] = 0.f;
        }
        m[h] = -INFINITY;
        l[h] = 0.f;
    }

    for (int p0 = start_p; p0 < end_p; p0 += ATTN_TILE_P) {
        const int n_tile = min(ATTN_TILE_P, end_p - p0);
        const int total_u4 = n_tile * 32;
        for (int idx = threadIdx.x; idx < total_u4; idx += blockDim.x) {
            const int row = idx >> 5;
            const int col = idx & 31;
            const size_t off = ((size_t)kh * Lmax + (p0 + row)) * ATTN_D + col * 8;
            *(uint4*)(&s_K[row][col * 8]) = __ldg((const uint4*)(Kc + off));
            *(uint4*)(&s_V[row][col * 8]) = __ldg((const uint4*)(Vc + off));
        }
        __syncthreads();

        for (int r = 0; r < n_tile; ++r) {
            if ((long long)(p0 + r) > my_max_p) break;
            const uint4 ku = *(const uint4*)(&s_K[r][lane * ATTN_DL]);
            const uint4 vu = *(const uint4*)(&s_V[r][lane * ATTN_DL]);
            const __nv_bfloat16* kb = (const __nv_bfloat16*)&ku;
            const __nv_bfloat16* vb = (const __nv_bfloat16*)&vu;
            float kf[ATTN_DL], vf[ATTN_DL];
            #pragma unroll
            for (int j = 0; j < ATTN_DL; ++j) {
                kf[j] = __bfloat162float(kb[j]);
                vf[j] = __bfloat162float(vb[j]);
            }
            #pragma unroll
            for (int h = 0; h < HG; ++h) {
                float s = 0.f;
                #pragma unroll
                for (int j = 0; j < ATTN_DL; ++j) s = fmaf(q[h][j], kf[j], s);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                s *= scale;
                const float mn = fmaxf(m[h], s);
                const float a = __expf(m[h] - mn), e = __expf(s - mn);
                l[h] = l[h] * a + e;
                #pragma unroll
                for (int j = 0; j < ATTN_DL; ++j) acc[h][j] = fmaf(acc[h][j], a, e * vf[j]);
                m[h] = mn;
            }
        }
        __syncthreads();
    }

    const size_t base_om = ((size_t)t * NC + c) * HQ + kh * ATTN_G + h_off;
    #pragma unroll
    for (int h = 0; h < HG; ++h) {
        float* dst = Om + (base_om + h) * ATTN_D + lane * ATTN_DL;
        float4 v0 = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
        float4 v1 = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
        *(float4*)(dst) = v0;
        *(float4*)(dst + 4) = v1;
    }
    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < HG; ++h) {
            Mx[base_om + h] = m[h];
            Lx[base_om + h] = l[h];
        }
    }
}

// ============================================================================
// 3. Multi-Query Merge + Output Gate Kernel (dim3(HQ, T), D=256 threads)
//    Loops strictly over NC <= 64 splits (O(1) regardless of Lmax!).
// ============================================================================
__global__ void attn_verify_merge_gate_kernel(
    const float* __restrict__ Om,              // (T, NC, HQ, D)
    const float* __restrict__ Mx,              // (T, NC, HQ)
    const float* __restrict__ Lx,              // (T, NC, HQ)
    const __nv_bfloat16* __restrict__ gate0,   // QKV + D
    int gate_head_stride,                      // 2*D
    int qkv_tok_stride,                        // (HQ*2 + 2*HKV)*D
    __nv_bfloat16* __restrict__ out,           // (T, HQ * D)
    int NC)
{
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const int HQ = gridDim.x;
    const size_t t_off = (size_t)t * NC * HQ;

    float Mg = -INFINITY;
    for (int c = 0; c < NC; ++c) {
        const size_t idx = t_off + (size_t)c * HQ + h;
        if (Lx[idx] > 0.f) Mg = fmaxf(Mg, Mx[idx]);
    }
    float num = 0.f, den = 0.f;
    for (int c = 0; c < NC; ++c) {
        const size_t idx = t_off + (size_t)c * HQ + h;
        const float L = Lx[idx];
        if (L > 0.f) {
            const float a = expf(Mx[idx] - Mg);
            num = fmaf(a, Om[idx * ATTN_D + d], num);
            den = fmaf(a, L, den);
        }
    }
    const float o = av_bf16_round(num / den);
    const float gv = __bfloat162float(gate0[(size_t)t * qkv_tok_stride + (size_t)h * gate_head_stride + d]);
    const float sg = av_bf16_round(1.0f / (1.0f + expf(-gv)));
    out[((size_t)t * HQ + h) * ATTN_D + d] = __float2bfloat16(o * sg);
}

extern "C" int attn_verify_chunk() { return ATTN_CH; }

extern "C" int attn_verify_num_splits(int Lmax) {
    int nc = (Lmax + ATTN_CH - 1) / ATTN_CH;
    return nc < ATTN_MAX_SPLITS ? nc : ATTN_MAX_SPLITS;
}

extern "C" void launch_attn_pre_multi(
    const void* QKV, const void* QW, const void* KW, int q_w_f32, int k_w_f32,
    float eps_q, float eps_k, const void* COS, const void* SIN, int cos_stride,
    void* KCACHE, void* VCACHE, void* POS_PTR, void* QOUT,
    int HQ, int HKV, int max_len, int D, int rot_dim, int T, int advance_cum,
    cudaStream_t stream)
{
    attn_pre_multi_kernel<<<T, 256, 0, stream>>>(
        (const __nv_bfloat16*)QKV, QW, KW, q_w_f32, k_w_f32, eps_q, eps_k,
        (const __nv_bfloat16*)COS, (const __nv_bfloat16*)SIN, cos_stride,
        (__nv_bfloat16*)KCACHE, (__nv_bfloat16*)VCACHE, (long long*)POS_PTR,
        (__nv_bfloat16*)QOUT, HQ, HKV, max_len, D, rot_dim, T, advance_cum, 0, 0);
}

extern "C" void launch_attn_verify_multi(
    const void* Q, const void* K, const void* V, const void* POS_PTR,
    void* Om, void* Mx, void* Lx, const void* gate0,
    int gate_head_stride, int qkv_tok_stride, void* out,
    int HKV, int Lmax, int T, float scale, cudaStream_t stream)
{
    const int NC = attn_verify_num_splits(Lmax);
    const int HQ = HKV * ATTN_G;
    if (T == 1) {
        attn_verify_partial_t1_kernel<<<dim3(NC, HKV, 1), ATTN_WARPS * 32, 0, stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const long long*)POS_PTR, (float*)Om, (float*)Mx, (float*)Lx, Lmax, 0, scale, 0, 0, 0, 0);
    } else {
        attn_verify_partial_fused_multi_kernel<<<dim3(NC, HKV, 1), T * 64, 0, stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const long long*)POS_PTR, (float*)Om, (float*)Mx, (float*)Lx, Lmax, 0, scale);
    }
    attn_verify_merge_gate_kernel<<<dim3(HQ, T), ATTN_D, 0, stream>>>(
        (const float*)Om, (const float*)Mx, (const float*)Lx,
        (const __nv_bfloat16*)gate0, gate_head_stride, qkv_tok_stride,
        (__nv_bfloat16*)out, NC);
}

extern "C" void launch_attn_verify_t1_maskless(
    const void* Q, const void* K, const void* V, const void* CUM_PTR,
    void* Om, void* Mx, void* Lx, const void* gate0,
    int gate_head_stride, void* out,
    int HKV, int Lmax, float scale, cudaStream_t stream)
{
    const int NC = attn_verify_num_splits(Lmax);
    const int HQ = HKV * ATTN_G;
    attn_verify_partial_t1_kernel<<<dim3(NC, HKV, 1), ATTN_WARPS * 32, 0, stream>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
        (const long long*)CUM_PTR, (float*)Om, (float*)Mx, (float*)Lx, Lmax, -1, scale, 0, 0, 0, 0);
    attn_verify_merge_gate_kernel<<<dim3(HQ, 1), ATTN_D, 0, stream>>>(
        (const float*)Om, (const float*)Mx, (const float*)Lx,
        (const __nv_bfloat16*)gate0, gate_head_stride, 0,
        (__nv_bfloat16*)out, NC);
}

extern "C" void launch_attn_verify_t1_windowed(
    const void* Q, const void* K, const void* V, const void* POS_PTR,
    void* Om, void* Mx, void* Lx, const void* gate0,
    int gate_head_stride, int qkv_tok_stride, void* out,
    int HKV, int Lmax, float scale, int sink_len, int recent_len, cudaStream_t stream)
{
    const int NC = attn_verify_num_splits(Lmax);
    const int HQ = HKV * ATTN_G;
    attn_verify_partial_t1_kernel<<<dim3(NC, HKV, 1), ATTN_WARPS * 32, 0, stream>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
        (const long long*)POS_PTR, (float*)Om, (float*)Mx, (float*)Lx,
        Lmax, 0, scale, sink_len, recent_len, 0, 0);
    attn_verify_merge_gate_kernel<<<dim3(HQ, 1), ATTN_D, 0, stream>>>(
        (const float*)Om, (const float*)Mx, (const float*)Lx,
        (const __nv_bfloat16*)gate0, gate_head_stride, qkv_tok_stride,
        (__nv_bfloat16*)out, NC);
}

extern "C" void launch_attn_pre_ring(
    const void* QKV, const void* QW, const void* KW, int q_w_f32, int k_w_f32,
    float eps_q, float eps_k, const void* COS, const void* SIN, int cos_stride,
    void* KCACHE, void* VCACHE, void* POS_PTR, void* QOUT,
    int HQ, int HKV, int cache_cap, int D, int rot_dim, int T, int advance_cum,
    int ring_sink, int ring_mask, cudaStream_t stream)
{
    attn_pre_multi_kernel<<<T, 256, 0, stream>>>(
        (const __nv_bfloat16*)QKV, QW, KW, q_w_f32, k_w_f32, eps_q, eps_k,
        (const __nv_bfloat16*)COS, (const __nv_bfloat16*)SIN, cos_stride,
        (__nv_bfloat16*)KCACHE, (__nv_bfloat16*)VCACHE, (long long*)POS_PTR,
        (__nv_bfloat16*)QOUT, HQ, HKV, cache_cap, D, rot_dim, T, advance_cum,
        ring_sink, ring_mask);
}

extern "C" void launch_attn_verify_t1_ring(
    const void* Q, const void* K, const void* V, const void* POS_PTR,
    void* Om, void* Mx, void* Lx, const void* gate0,
    int gate_head_stride, int qkv_tok_stride, void* out,
    int HKV, int cache_cap, float scale,
    int sink_len, int recent_len, int ring_sink, int ring_mask, cudaStream_t stream)
{
    const int NC = attn_verify_num_splits(cache_cap);
    const int HQ = HKV * ATTN_G;
    attn_verify_partial_t1_kernel<<<dim3(NC, HKV, 1), ATTN_WARPS * 32, 0, stream>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
        (const long long*)POS_PTR, (float*)Om, (float*)Mx, (float*)Lx,
        cache_cap, 0, scale, sink_len, recent_len, ring_sink, ring_mask);
    attn_verify_merge_gate_kernel<<<dim3(HQ, 1), ATTN_D, 0, stream>>>(
        (const float*)Om, (const float*)Mx, (const float*)Lx,
        (const __nv_bfloat16*)gate0, gate_head_stride, qkv_tok_stride,
        (__nv_bfloat16*)out, NC);
}
