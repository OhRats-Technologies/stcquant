#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Flat-cost Multi-Token (T = 1..8) Shared Expert + Gate + Multi-Token hc_inject using exact
// BF16 Tensor Cores (mma.m16n8k16, STCQuant.TensorVerify.sym_int8_exact_bf16).
//
// 1. shared_gu_silu_tc_multi: fuses gate_proj, up_proj, AND silu(gate) * up into ONE launch!
//    Each block handles 16 gate rows r0..r0+15 AND their matching 16 up rows NI+r0..NI+r0+15,
//    streaming X[0..T-1] ONCE for both projections and evaluating bf16(bf16(silu(g)) * u)
//    exactly once per (t, r) with zero redundant expf in down_proj.
//    One extra block computes the bf16 shared_expert_gate dot for all T tokens.
// 2. shared_down_tc_multi: pure BF16-TC int8 GEMM on the already-gated P (T, NI), zero expf!
// 3. hc_inject_norm_multi: multi-token (T = 1..8) exact broadcast inject + producer hc_norm.

__device__ __forceinline__ uint32_t stc_i8x2_to_bf16x2(int8_t a, int8_t b) {
    uint32_t out;
    float fa = (float)a;
    float fb = (float)b;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(fa), "f"(fb));
    return out;
}

__device__ __forceinline__ float stc_bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ void stc_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Grid = (NI / 16 + 1) = 33 blocks x 256 threads (8 warps = split-K=8 over K=2048 -> 4 chunks/warp).
// Actually 32 blocks on 82 SMs is 0.4 waves; with 16 rows per block split into 4 warps for gate
// + 4 warps for up (256 threads), both halves share X in L1 and finish in 1 launch!
__global__ void shared_gu_silu_tc_multi_kernel(
    const int8_t* __restrict__ Q,         // (2*NI, K) stacked [gate; up]
    const float* __restrict__ S,          // (2*NI,)
    const __nv_bfloat16* __restrict__ WG, // (K,)
    const __nv_bfloat16* __restrict__ X,  // (T, K)
    __nv_bfloat16* __restrict__ P_out,    // (T, NI) = bf16(bf16(silu(gate)) * up)
    __nv_bfloat16* __restrict__ GATE,     // (T,)
    int K, int NI, int T)
{
    const int nblocks = (NI + 15) >> 4;
    if (blockIdx.x == nblocks) {
        const int lane = threadIdx.x & 31;
        const int wid = threadIdx.x >> 5;
        const int kv = K >> 3;
        const uint4* wrow = (const uint4*)WG;
        for (int t = wid; t < T; t += 8) {
            const uint4* xrow = (const uint4*)(X + (size_t)t * K);
            float acc = 0.0f;
            for (int i = lane; i < kv; i += 32) {
                const uint4 wv = __ldg(&wrow[i]), xv = __ldg(&xrow[i]);
                const __nv_bfloat16* wb = (const __nv_bfloat16*)&wv;
                const __nv_bfloat16* xb = (const __nv_bfloat16*)&xv;
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
            if (lane == 0) GATE[t] = __float2bfloat16(acc);
        }
        return;
    }

    // 8 warps: wid 0..3 compute gate (split-K=4), wid 4..7 compute up (split-K=4)
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int is_up = wid >> 2;        // 0 = gate, 1 = up
    const int slice = wid & 3;         // 0..3
    const int r0 = blockIdx.x * 16;
    const int g = lane >> 2;
    const int lt = lane & 3;
    const int base_row = is_up ? (NI + r0) : r0;
    const int row0 = base_row + g;
    const int row1 = base_row + g + 8;
    const bool v0 = (r0 + g) < NI;
    const bool v1 = (r0 + g + 8) < NI;

    const uint4* wrow0 = (const uint4*)(Q + (size_t)(v0 ? row0 : 0) * K);
    const uint4* wrow1 = (const uint4*)(Q + (size_t)(v1 ? row1 : 0) * K);
    const bool vt = g < T;
    const uint4* xrow = (const uint4*)(X + (size_t)(vt ? g : 0) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int kv64 = K >> 6;
    for (int c = slice; c < kv64; c += 4) {
        const int idx = c * 4 + lt;
        const uint4 wq0 = v0 ? __ldg(&wrow0[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 wq1 = v1 ? __ldg(&wrow1[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x0 = vt ? __ldg(&xrow[2 * idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x1 = vt ? __ldg(&xrow[2 * idx + 1]) : make_uint4(0, 0, 0, 0);
        const int8_t* p0 = (const int8_t*)&wq0;
        const int8_t* p1 = (const int8_t*)&wq1;
        stc_mma_m16n8k16(d0, d1, d2, d3,
            stc_i8x2_to_bf16x2(p0[0], p0[1]), stc_i8x2_to_bf16x2(p1[0], p1[1]),
            stc_i8x2_to_bf16x2(p0[2], p0[3]), stc_i8x2_to_bf16x2(p1[2], p1[3]),
            x0.x, x0.y);
        stc_mma_m16n8k16(d0, d1, d2, d3,
            stc_i8x2_to_bf16x2(p0[4], p0[5]), stc_i8x2_to_bf16x2(p1[4], p1[5]),
            stc_i8x2_to_bf16x2(p0[6], p0[7]), stc_i8x2_to_bf16x2(p1[6], p1[7]),
            x0.z, x0.w);
        stc_mma_m16n8k16(d0, d1, d2, d3,
            stc_i8x2_to_bf16x2(p0[8], p0[9]), stc_i8x2_to_bf16x2(p1[8], p1[9]),
            stc_i8x2_to_bf16x2(p0[10], p0[11]), stc_i8x2_to_bf16x2(p1[10], p1[11]),
            x1.x, x1.y);
        stc_mma_m16n8k16(d0, d1, d2, d3,
            stc_i8x2_to_bf16x2(p0[12], p0[13]), stc_i8x2_to_bf16x2(p1[12], p1[13]),
            stc_i8x2_to_bf16x2(p0[14], p0[15]), stc_i8x2_to_bf16x2(p1[14], p1[15]),
            x1.z, x1.w);
    }

    __shared__ float smem[2][4][16][8];
    const int col0 = 2 * lt, col1 = 2 * lt + 1;
    smem[is_up][slice][g][col0] = d0;
    smem[is_up][slice][g][col1] = d1;
    smem[is_up][slice][g + 8][col0] = d2;
    smem[is_up][slice][g + 8][col1] = d3;
    __syncthreads();

    if (threadIdx.x < 128) {
        const int rloc = threadIdx.x >> 3;  // 0..15
        const int col = threadIdx.x & 7;    // 0..7
        const int r = r0 + rloc;
        if (r < NI && col < T) {
            const float sg = smem[0][0][rloc][col] + smem[0][1][rloc][col]
                           + smem[0][2][rloc][col] + smem[0][3][rloc][col];
            const float su = smem[1][0][rloc][col] + smem[1][1][rloc][col]
                           + smem[1][2][rloc][col] + smem[1][3][rloc][col];
            const float g_bf = stc_bf16_round(sg * __ldg(&S[r]));
            const float u_bf = stc_bf16_round(su * __ldg(&S[NI + r]));
            const float a = stc_bf16_round(g_bf / (1.0f + expf(-g_bf)));
            P_out[(size_t)col * NI + r] = __float2bfloat16(a * u_bf);
        }
    }
}

// Pure BF16-TC down_proj (H=2048, NI=512): split-K=4 -> 128 blocks x 128 threads (zero expf!)
__global__ void shared_down_tc_pure_kernel(
    const int8_t* __restrict__ Q,        // (H, NI)
    const float* __restrict__ S,         // (H,)
    const __nv_bfloat16* __restrict__ P, // (T, NI)
    __nv_bfloat16* __restrict__ Y,       // (T, H)
    int NI, int H, int T)
{
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;  // 0..3 split-K
    const int r0 = blockIdx.x * 16;
    if (r0 >= H) return;
    const int g = lane >> 2;
    const int lt = lane & 3;
    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const bool v0 = row0 < H;
    const bool v1 = row1 < H;

    const uint4* wrow0 = (const uint4*)(Q + (size_t)(v0 ? row0 : 0) * NI);
    const uint4* wrow1 = (const uint4*)(Q + (size_t)(v1 ? row1 : 0) * NI);
    const bool vt = g < T;
    const uint4* xrow = (const uint4*)(P + (size_t)(vt ? g : 0) * NI);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int kv64 = NI >> 6;  // 8 chunks for NI=512 -> 2 chunks/warp
    for (int c = wid; c < kv64; c += 4) {
        const int idx = c * 4 + lt;
        const uint4 wq0 = v0 ? __ldg(&wrow0[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 wq1 = v1 ? __ldg(&wrow1[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x0 = vt ? __ldg(&xrow[2 * idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x1 = vt ? __ldg(&xrow[2 * idx + 1]) : make_uint4(0, 0, 0, 0);
        const int8_t* p0 = (const int8_t*)&wq0;
        const int8_t* p1 = (const int8_t*)&wq1;
        stc_mma_m16n8k16(d0, d1, d2, d3,
            stc_i8x2_to_bf16x2(p0[0], p0[1]), stc_i8x2_to_bf16x2(p1[0], p1[1]),
            stc_i8x2_to_bf16x2(p0[2], p0[3]), stc_i8x2_to_bf16x2(p1[2], p1[3]),
            x0.x, x0.y);
        stc_mma_m16n8k16(d0, d1, d2, d3,
            stc_i8x2_to_bf16x2(p0[4], p0[5]), stc_i8x2_to_bf16x2(p1[4], p1[5]),
            stc_i8x2_to_bf16x2(p0[6], p0[7]), stc_i8x2_to_bf16x2(p1[6], p1[7]),
            x0.z, x0.w);
        stc_mma_m16n8k16(d0, d1, d2, d3,
            stc_i8x2_to_bf16x2(p0[8], p0[9]), stc_i8x2_to_bf16x2(p1[8], p1[9]),
            stc_i8x2_to_bf16x2(p0[10], p0[11]), stc_i8x2_to_bf16x2(p1[10], p1[11]),
            x1.x, x1.y);
        stc_mma_m16n8k16(d0, d1, d2, d3,
            stc_i8x2_to_bf16x2(p0[12], p0[13]), stc_i8x2_to_bf16x2(p1[12], p1[13]),
            stc_i8x2_to_bf16x2(p0[14], p0[15]), stc_i8x2_to_bf16x2(p1[14], p1[15]),
            x1.z, x1.w);
    }

    __shared__ float smem[4][16][8];
    const int col0 = 2 * lt, col1 = 2 * lt + 1;
    smem[wid][g][col0] = d0;
    smem[wid][g][col1] = d1;
    smem[wid][g + 8][col0] = d2;
    smem[wid][g + 8][col1] = d3;
    __syncthreads();
    if (wid == 0) {
        if (v0) {
            const float s0 = __ldg(&S[row0]);
            if (col0 < T) Y[(size_t)col0 * H + row0] = __float2bfloat16((smem[0][g][col0] + smem[1][g][col0] + smem[2][g][col0] + smem[3][g][col0]) * s0);
            if (col1 < T) Y[(size_t)col1 * H + row0] = __float2bfloat16((smem[0][g][col1] + smem[1][g][col1] + smem[2][g][col1] + smem[3][g][col1]) * s0);
        }
        if (v1) {
            const float s1 = __ldg(&S[row1]);
            if (col0 < T) Y[(size_t)col0 * H + row1] = __float2bfloat16((smem[0][g + 8][col0] + smem[1][g + 8][col0] + smem[2][g + 8][col0] + smem[3][g + 8][col0]) * s1);
            if (col1 < T) Y[(size_t)col1 * H + row1] = __float2bfloat16((smem[0][g + 8][col1] + smem[1][g + 8][col1] + smem[2][g + 8][col1] + smem[3][g + 8][col1]) * s1);
        }
    }
}

__global__ void hc_inject_norm_multi_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ HS,
    const __nv_bfloat16* __restrict__ W,
    const void* __restrict__ NW, int w_f32, float eps,
    __nv_bfloat16* __restrict__ OUT,
    __nv_bfloat16* __restrict__ HN,
    int Hd, int G)
{
    const int tg = blockIdx.x;
    const int t = tg / G;
    const int g = tg - t * G;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;

    const float wg = __bfloat162float(W[(size_t)t * G + g]);
    const __nv_bfloat16* hs_t = HS + (size_t)t * Hd;
    const __nv_bfloat16* xr = X + ((size_t)t * G + g) * Hd;
    __nv_bfloat16* outr = OUT + ((size_t)t * G + g) * Hd;
    __nv_bfloat16* hnr = HN + ((size_t)t * G + g) * Hd;

    float vals[8];
    float ss = 0.0f;
    int cnt = 0;
    for (int i = tid; i < Hd; i += 256) {
        const float p = stc_bf16_round(__bfloat162float(hs_t[i]) * wg);
        const __nv_bfloat16 ov = __float2bfloat16(__bfloat162float(xr[i]) + p);
        outr[i] = ov;
        const float vf = __bfloat162float(ov);
        if (cnt < 8) vals[cnt] = vf;
        cnt++;
        ss += vf * vf;
    }
    __shared__ float red[8];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? red[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float rs = rsqrtf(red[0] / (float)Hd + eps);
    cnt = 0;
    for (int i = tid; i < Hd; i += 256) {
        const float xv = (cnt < 8) ? vals[cnt] : __bfloat162float(outr[i]);
        cnt++;
        const float wv = w_f32 ? ((const float*)NW)[g * Hd + i]
                               : __bfloat162float(((const __nv_bfloat16*)NW)[g * Hd + i]);
        hnr[i] = __float2bfloat16((xv * rs) * (1.0f + wv));
    }
}

extern "C" void launch_shared_expert_tc_multi(
    const void* QGU, const void* SGU, const void* WG,
    const void* QD, const void* SD, const void* X,
    void* P_buf, void* GATE, void* Y,
    int K, int NI, int H, int T, cudaStream_t stream)
{
    const int nblocks_gu = (NI + 15) / 16 + 1;
    shared_gu_silu_tc_multi_kernel<<<nblocks_gu, 256, 0, stream>>>(
        (const int8_t*)QGU, (const float*)SGU, (const __nv_bfloat16*)WG,
        (const __nv_bfloat16*)X, (__nv_bfloat16*)P_buf, (__nv_bfloat16*)GATE,
        K, NI, T);
    shared_down_tc_pure_kernel<<<(H + 15) / 16, 128, 0, stream>>>(
        (const int8_t*)QD, (const float*)SD, (const __nv_bfloat16*)P_buf,
        (__nv_bfloat16*)Y, NI, H, T);
}

extern "C" void launch_hc_inject_norm_multi(
    const void* X, const void* HS, const void* W, const void* NW, int w_f32, float eps,
    void* OUT, void* HN, int Hd, int G, int T, cudaStream_t stream)
{
    hc_inject_norm_multi_kernel<<<T * G, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const __nv_bfloat16*)HS, (const __nv_bfloat16*)W,
        NW, w_f32, eps, (__nv_bfloat16*)OUT, (__nv_bfloat16*)HN, Hd, G);
}
