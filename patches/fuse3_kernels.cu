#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Pillar 3 exact intra-layer decode fusions (all bit-identical to current deployed kernels):
//   1. fuse3_hc_inject_norm: fuses hc_inject_kernel + next Scout_hc_norm_kernel
//      (4 blocks of 256 threads, 1 block per stream g, zero global re-read of OUT).
//   2. fuse3_moe_epilogue_norm: fuses fuse2_moe_epilogue_kernel + next Scout_hc_norm_kernel
//      (two variants: 4 blocks x 256 threads, and 1 block x 256 threads).
//   3. fuse3_hc_prep_rows_82: 82-block (1 full SM wave on 3090) grid-strided int8 prep_rows.
//   4. fuse3_hc_up_mixed_transposed: reads WU transposed to (Hd, G, R) for contiguous 1 KB loads.
//   5. fuse3_router_fused: 64-block (4 experts/block, 2 warps/expert) or 32-block (8 experts/block,
//      1 warp/expert) fused router GEMV + top-8, cutting 256-block atomic contention and waves.

__device__ __forceinline__ float f3_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float f3_bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ float f3_load_w(const void* w, int i, int w_f32) {
    return w_f32 ? ((const float*)w)[i] : __bfloat162float(((const __nv_bfloat16*)w)[i]);
}

__device__ __forceinline__ float f3_dot16_q8(uint4 wq, uint4 x0, uint4 x1, float acc) {
    const int8_t* wb = (const int8_t*)&wq;
    const __nv_bfloat16* xa = (const __nv_bfloat16*)&x0;
    const __nv_bfloat16* xb = (const __nv_bfloat16*)&x1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[j], __bfloat162float(xa[j]), acc);
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[8 + j], __bfloat162float(xb[j]), acc);
    return acc;
}

// ============================================================================
// 1. Producer-side hc_norm fused into hc_inject (4 blocks x 256 threads)
// Exact same 256-thread strided reduction order as Scout_hc_norm_kernel.
// ============================================================================
__global__ void fuse3_hc_inject_norm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ HS,
    const __nv_bfloat16* __restrict__ W,
    const void* __restrict__ NW, int w_f32, float eps,
    __nv_bfloat16* __restrict__ OUT,
    __nv_bfloat16* __restrict__ HN,
    float* __restrict__ RS,
    int Hd, int G)
{
    const int g = blockIdx.x;
    if (g >= G) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const float wg = __bfloat162float(W[g]);
    const __nv_bfloat16* xr = X + (size_t)g * Hd;
    __nv_bfloat16* outr = OUT + (size_t)g * Hd;
    __nv_bfloat16* hnr = HN + (size_t)g * Hd;

    // Hd = 2048 -> 8 elements per thread in registers (no global re-read of OUT)
    float vals[8];
    float ss = 0.0f;
    int cnt = 0;
    for (int i = tid; i < Hd; i += 256) {
        const float p = f3_bf16_round(__bfloat162float(HS[i]) * wg);
        const __nv_bfloat16 ov = __float2bfloat16(__bfloat162float(xr[i]) + p);
        outr[i] = ov;
        const float vf = __bfloat162float(ov);
        if (cnt < 8) vals[cnt] = vf;
        cnt++;
        ss += vf * vf;
    }

    __shared__ float red[8];
    ss = f3_warp_sum(ss);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? red[lane] : 0.0f;
        v = f3_warp_sum(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float rs = rsqrtf(red[0] / (float)Hd + eps);
    if (tid == 0) RS[g] = rs;

    cnt = 0;
    for (int i = tid; i < Hd; i += 256) {
        const float xv = (cnt < 8) ? vals[cnt] : __bfloat162float(outr[i]);
        cnt++;
        const float wv = f3_load_w(NW, g * Hd + i, w_f32);
        hnr[i] = __float2bfloat16((xv * rs) * (1.0f + wv));
    }
}

extern "C" void launch_fuse3_hc_inject_norm(
    const void* X, const void* HS, const void* W, const void* NW, int w_f32, float eps,
    void* OUT, void* HN, void* RS, int Hd, int G, cudaStream_t stream)
{
    fuse3_hc_inject_norm_kernel<<<G, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const __nv_bfloat16*)HS, (const __nv_bfloat16*)W,
        NW, w_f32, eps, (__nv_bfloat16*)OUT, (__nv_bfloat16*)HN, (float*)RS, Hd, G);
}

// ============================================================================
// 2. Producer-side hc_norm fused into fuse2_moe_epilogue (T=1, S=8, H=2048, G=4)
// Variant A: 4 blocks x 256 threads (1 block per stream g).
// ============================================================================
__global__ void fuse3_moe_epilogue_norm_4b_kernel(
    const float* __restrict__ Y,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ G_gate,
    const __nv_bfloat16* __restrict__ SH,
    const __nv_bfloat16* __restrict__ RES,
    const __nv_bfloat16* __restrict__ INJ,
    const void* __restrict__ NW, int w_f32, float eps,
    __nv_bfloat16* __restrict__ OUT,
    __nv_bfloat16* __restrict__ HN,
    float* __restrict__ RS,
    int S, int H, int Gcnt)
{
    const int gidx = blockIdx.x;
    if (gidx >= Gcnt) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;

    const float gval = __bfloat162float(G_gate[0]);
    const float sg = f3_bf16_round(1.0f / (1.0f + expf(-gval)));
    const float inj_g = __bfloat162float(INJ[gidx]);

    float ws[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) ws[s] = (s < S) ? __bfloat162float(W[s]) : 0.0f;

    __nv_bfloat16* outr = OUT + (size_t)gidx * H;
    __nv_bfloat16* hnr = HN + (size_t)gidx * H;
    const __nv_bfloat16* resr = RES + (size_t)gidx * H;

    float vals[8];
    float ss = 0.0f;
    int cnt = 0;
    for (int i = tid; i < H; i += 256) {
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) {
            const float p = ws[s] * Y[(size_t)s * H + i];
            acc = f3_bf16_round(acc + f3_bf16_round(p));
        }
        const float st = f3_bf16_round(sg * __bfloat162float(SH[i]));
        const float mlp = f3_bf16_round(acc + st);
        const float p = f3_bf16_round(mlp * inj_g);
        const __nv_bfloat16 ov = __float2bfloat16(__bfloat162float(resr[i]) + p);
        outr[i] = ov;
        const float vf = __bfloat162float(ov);
        if (cnt < 8) vals[cnt] = vf;
        cnt++;
        ss += vf * vf;
    }

    __shared__ float red[8];
    ss = f3_warp_sum(ss);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? red[lane] : 0.0f;
        v = f3_warp_sum(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float rs = rsqrtf(red[0] / (float)H + eps);
    if (tid == 0) RS[gidx] = rs;

    cnt = 0;
    for (int i = tid; i < H; i += 256) {
        const float xv = (cnt < 8) ? vals[cnt] : __bfloat162float(outr[i]);
        cnt++;
        const float wv = f3_load_w(NW, gidx * H + i, w_f32);
        hnr[i] = __float2bfloat16((xv * rs) * (1.0f + wv));
    }
}

extern "C" void launch_fuse3_moe_epilogue_norm_4b(
    const void* Y, const void* W, const void* G_gate, const void* SH,
    const void* RES, const void* INJ, const void* NW, int w_f32, float eps,
    void* OUT, void* HN, void* RS, int S, int H, int Gcnt, cudaStream_t stream)
{
    fuse3_moe_epilogue_norm_4b_kernel<<<Gcnt, 256, 0, stream>>>(
        (const float*)Y, (const __nv_bfloat16*)W, (const __nv_bfloat16*)G_gate,
        (const __nv_bfloat16*)SH, (const __nv_bfloat16*)RES, (const __nv_bfloat16*)INJ,
        NW, w_f32, eps, (__nv_bfloat16*)OUT, (__nv_bfloat16*)HN, (float*)RS, S, H, Gcnt);
}

// ============================================================================
// 3. 82-block (1 full wave on RTX 3090) int8 prep_rows from HN
// Exact same 4-warp-per-row reduction order as Scout_hc_prep_rows_kernel.
// ============================================================================
__global__ void fuse3_hc_prep_rows_82_kernel(
    const __nv_bfloat16* __restrict__ HN,
    const int8_t* __restrict__ WD, const float* __restrict__ SD,
    const int8_t* __restrict__ WI, const float* __restrict__ SI,
    __nv_bfloat16* __restrict__ M, __nv_bfloat16* __restrict__ INJ,
    int K, int R, int G, float inv_G)
{
    __shared__ float part[16];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int rloc = wid / 4, slice = wid % 4;
    const int r = blockIdx.x + rloc * 82;
    const bool valid = r < R + G;
    const int8_t* W = r < R ? WD + (size_t)r * K : WI + (size_t)(r - R) * K;
    const int kv = K >> 4, per = kv / 4;
    const uint4* row = (const uint4*)W;
    const uint4* hn = (const uint4*)HN;
    float acc = 0.0f;
    if (valid) {
        const int i0 = slice * 128 + lane;
        if (per == 128) {
            const uint4 w0 = __ldg(&row[i0]);
            const uint4 w1 = __ldg(&row[i0 + 32]);
            const uint4 w2 = __ldg(&row[i0 + 64]);
            const uint4 w3 = __ldg(&row[i0 + 96]);
            acc = f3_dot16_q8(w0, __ldg(&hn[2 * i0]), __ldg(&hn[2 * i0 + 1]), acc);
            acc = f3_dot16_q8(w1, __ldg(&hn[2 * (i0 + 32)]), __ldg(&hn[2 * (i0 + 32) + 1]), acc);
            acc = f3_dot16_q8(w2, __ldg(&hn[2 * (i0 + 64)]), __ldg(&hn[2 * (i0 + 64) + 1]), acc);
            acc = f3_dot16_q8(w3, __ldg(&hn[2 * (i0 + 96)]), __ldg(&hn[2 * (i0 + 96) + 1]), acc);
        } else {
            for (int i = slice * per + lane; i < (slice + 1) * per; i += 32)
                acc = f3_dot16_q8(__ldg(&row[i]), __ldg(&hn[2 * i]), __ldg(&hn[2 * i + 1]), acc);
        }
    }
    acc = f3_warp_sum(acc);
    if (lane == 0) part[wid] = acc;
    __syncthreads();
    if (slice == 0 && lane == 0 && valid) {
        float s = 0.0f;
        #pragma unroll
        for (int t = 0; t < 4; ++t) s += part[rloc * 4 + t];
        if (r < R) {
            const float q = f3_bf16_round(s * SD[r]) * inv_G;
            M[r] = __float2bfloat16(q / (1.0f + expf(-q)));
        } else {
            const float q = f3_bf16_round(s * SI[r - R]) * inv_G;
            INJ[r - R] = __float2bfloat16(2.0f / (1.0f + expf(-q)));
        }
    }
}

extern "C" void launch_fuse3_hc_prep_rows_82(
    const void* HN, const void* WD, const void* SD, const void* WI, const void* SI,
    void* M, void* INJ, int K, int R, int G, float inv_G, cudaStream_t stream)
{
    fuse3_hc_prep_rows_82_kernel<<<82, 512, 0, stream>>>(
        (const __nv_bfloat16*)HN, (const int8_t*)WD, (const float*)SD,
        (const int8_t*)WI, (const float*)SI, (__nv_bfloat16*)M, (__nv_bfloat16*)INJ,
        K, R, G, inv_G);
}

// ============================================================================
// 4. Transposed WU (Hd, G, R) + SU (Hd, G) for contiguous 1 KB reads in hc_up_mixed
// ============================================================================
__global__ void fuse3_hc_up_mixed_T_kernel(
    const __nv_bfloat16* __restrict__ Mv,
    const int8_t* __restrict__ WU_T, const float* __restrict__ SU_T,
    const __nv_bfloat16* __restrict__ HN,
    __nv_bfloat16* __restrict__ OUT,
    int K, int Hd, int G, float inv_G)
{
    const int lane = threadIdx.x & 31;
    const int warpid = threadIdx.x >> 5;
    const int i = blockIdx.x * (blockDim.x >> 5) + warpid;
    if (i >= Hd) return;
    const int sub = lane & 7;
    const int g = lane >> 3;
    const int o = i * G + g;  // contiguous across g=0..3 for same i!
    const int kv = K >> 4;
    const uint4* row = (const uint4*)(WU_T + (size_t)o * K);
    const uint4* mv = (const uint4*)Mv;
    float acc = 0.0f;
    if (kv == 16) {
        const uint4 w0 = __ldg(&row[sub]);
        const uint4 w1 = __ldg(&row[sub + 8]);
        acc = f3_dot16_q8(w0, __ldg(&mv[2 * sub]), __ldg(&mv[2 * sub + 1]), acc);
        acc = f3_dot16_q8(w1, __ldg(&mv[2 * (sub + 8)]), __ldg(&mv[2 * (sub + 8) + 1]), acc);
    } else {
        for (int idx = sub; idx < kv; idx += 8)
            acc = f3_dot16_q8(__ldg(&row[idx]), __ldg(&mv[2 * idx]), __ldg(&mv[2 * idx + 1]), acc);
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 8);
    acc = __shfl_sync(0xffffffffu, acc, 0, 8);
    const float q = f3_bf16_round(acc * SU_T[o]);
    const float iw = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-q))));
    float s = 0.0f;
    #pragma unroll
    for (int g2 = 0; g2 < 4; ++g2) {
        const float val = __shfl_sync(0xffffffffu, iw, 8 * g2);
        if (g2 < G && lane == 0) {
            const float hn = __bfloat162float(HN[g2 * Hd + i]);
            s += f3_bf16_round(val * hn);
        }
    }
    if (lane == 0) OUT[i] = __float2bfloat16(s * inv_G);
}

extern "C" void launch_fuse3_hc_up_mixed_T(
    const void* M, const void* WU_T, const void* SU_T, const void* HN, void* OUT,
    int K, int Hd, int G, float inv_G, cudaStream_t stream)
{
    const int warps = 8;
    fuse3_hc_up_mixed_T_kernel<<<(Hd + warps - 1) / warps, warps * 32, 0, stream>>>(
        (const __nv_bfloat16*)M, (const int8_t*)WU_T, (const float*)SU_T,
        (const __nv_bfloat16*)HN, (__nv_bfloat16*)OUT, K, Hd, G, inv_G);
}

// ============================================================================
// 5. Low-contention fused router: EPB experts per block (32 or 64 blocks total,
//    fitting in 1 wave on 82 SMs instead of 256 blocks / 4 waves + 256 atomics).
// ============================================================================
__device__ __forceinline__ void f3_top8_body(const __nv_bfloat16* LOGITS, __nv_bfloat16* SCORES,
                                             int64_t* IDX, int E, int norm) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float s_logit[256];
    __shared__ float s_red[8];
    __shared__ float s_topv[8];
    __shared__ int s_topi[8];

    float v = (tid < E) ? __bfloat162float(__ldcg(LOGITS + tid)) : -INFINITY;
    s_logit[tid] = v;

    float m = v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
    if (lane == 0) s_red[wid] = m;
    __syncthreads();
    if (wid == 0) {
        float w = (lane < 8) ? s_red[lane] : -INFINITY;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) w = fmaxf(w, __shfl_down_sync(0xffffffffu, w, o));
        if (lane == 0) s_red[0] = w;
    }
    __syncthreads();
    m = s_red[0];
    float e = (tid < E) ? expf(v - m) : 0.0f;
    float s = e;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) s_red[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float w = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) w += __shfl_down_sync(0xffffffffu, w, o);
        if (lane == 0) s_red[0] = w;
    }
    __syncthreads();
    float inv = 1.0f / s_red[0];
    if (tid < E) s_logit[tid] = e * inv;
    __syncthreads();

    if (wid == 0) {
        float lp[8];
        int li[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = lane * 8 + j;
            lp[j] = s_logit[idx];
            li[j] = idx;
        }
        unsigned used = 0u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float best = -INFINITY;
            int bi = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if ((used & (1u << j)) == 0u) {
                    const float p = lp[j];
                    if (p > best || (p == best && li[j] < bi)) { best = p; bi = li[j]; }
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float op = __shfl_down_sync(0xffffffffu, best, o);
                const int oi = __shfl_down_sync(0xffffffffu, bi, o);
                if (op > best || (op == best && oi < bi)) { best = op; bi = oi; }
            }
            best = __shfl_sync(0xffffffffu, best, 0);
            bi = __shfl_sync(0xffffffffu, bi, 0);
            if (lane == 0) { s_topv[r] = best; s_topi[r] = bi; }
            if (lane == (bi >> 3)) used |= (1u << (bi & 7));
        }
    }
    __syncthreads();

    if (tid < 8) {
        float p = s_topv[tid];
        if (norm) {
            float s8 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) s8 += s_topv[r];
            p = p / s8;
        }
        SCORES[tid] = __float2bfloat16(p);
        IDX[tid] = (int64_t)s_topi[tid];
    }
}

// 64 blocks x 256 threads: 4 experts per block, 2 warps per expert (kv=256 -> 4 uint4/lane)
__global__ void fuse3_router_64b_kernel(
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ LOGITS,
    __nv_bfloat16* __restrict__ SCORES,
    int64_t* __restrict__ IDX,
    unsigned* __restrict__ counter,
    int K, int E, int norm)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int eloc = wid >> 1;   // 0..3
    const int slice = wid & 1;   // 0..1
    const int e = blockIdx.x * 4 + eloc;
    __shared__ float s_part[8];
    if (e < E) {
        const int kv = K >> 3;
        const int half = kv >> 1;
        const uint4* xv = (const uint4*)H;
        const uint4* row = (const uint4*)(W + (size_t)e * K);
        float acc = 0.0f;
        for (int i = slice * half + lane; i < (slice + 1) * half; i += 32) {
            uint4 wv = __ldg(&row[i]);
            uint4 hv = __ldg(&xv[i]);
            const __nv_bfloat16* wb = (const __nv_bfloat16*)&wv;
            const __nv_bfloat16* xb = (const __nv_bfloat16*)&hv;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
        }
        acc = f3_warp_sum(acc);
        if (lane == 0) s_part[wid] = acc;
    }
    __syncthreads();
    if (slice == 0 && lane == 0 && e < E) {
        LOGITS[e] = __float2bfloat16(s_part[eloc * 2] + s_part[eloc * 2 + 1]);
    }
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    f3_top8_body(LOGITS, SCORES, IDX, E, norm);
    if (tid == 0) *counter = 0u;
}

// 32 blocks x 256 threads: 8 experts per block, 1 warp per expert (zero shared reduction)
__global__ void fuse3_router_32b_kernel(
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ LOGITS,
    __nv_bfloat16* __restrict__ SCORES,
    int64_t* __restrict__ IDX,
    unsigned* __restrict__ counter,
    int K, int E, int norm)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int e = blockIdx.x * 8 + wid;
    if (e < E) {
        const int kv = K >> 3;
        const uint4* xv = (const uint4*)H;
        const uint4* row = (const uint4*)(W + (size_t)e * K);
        float acc = 0.0f;
        for (int i = lane; i < kv; i += 32) {
            uint4 wv = __ldg(&row[i]);
            uint4 hv = __ldg(&xv[i]);
            const __nv_bfloat16* wb = (const __nv_bfloat16*)&wv;
            const __nv_bfloat16* xb = (const __nv_bfloat16*)&hv;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
        }
        acc = f3_warp_sum(acc);
        if (lane == 0) LOGITS[e] = __float2bfloat16(acc);
    }
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    f3_top8_body(LOGITS, SCORES, IDX, E, norm);
    if (tid == 0) *counter = 0u;
}

extern "C" void launch_fuse3_router_64b(const void* H, const void* W, void* LOGITS, void* SCORES,
                                        void* IDX, void* counter, int K, int E, int norm,
                                        cudaStream_t stream) {
    fuse3_router_64b_kernel<<<(E + 3) / 4, 256, 0, stream>>>(
        (const __nv_bfloat16*)H, (const __nv_bfloat16*)W, (__nv_bfloat16*)LOGITS,
        (__nv_bfloat16*)SCORES, (int64_t*)IDX, (unsigned*)counter, K, E, norm);
}

extern "C" void launch_fuse3_router_32b(const void* H, const void* W, void* LOGITS, void* SCORES,
                                        void* IDX, void* counter, int K, int E, int norm,
                                        cudaStream_t stream) {
    fuse3_router_32b_kernel<<<(E + 7) / 8, 256, 0, stream>>>(
        (const __nv_bfloat16*)H, (const __nv_bfloat16*)W, (__nv_bfloat16*)LOGITS,
        (__nv_bfloat16*)SCORES, (int64_t*)IDX, (unsigned*)counter, K, E, norm);
}
