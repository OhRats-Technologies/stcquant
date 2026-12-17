#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Cell-probed lm_head for greedy decode.
//
// Rows of the per-row int8 lm_head are permuted so each Voronoi cell is contiguous:
// cell c owns permuted rows [OFF[c], OFF[c+1]), and permuted row r is vocabulary row
// PERM[r]. Block p probes cell SEL[p] and writes Y[PERM[r]] for every row r of that
// cell. Unprobed vocabulary entries keep the value the caller filled (-inf), so the
// argmax of Y is the argmax over probed rows. Each written logit uses the arithmetic of
// dense_int8_gemv.cu, so it is bit-identical to the full int8 head for that row.
// Requires K % 16 == 0 and 16-byte aligned rows.

__global__ void lmhead_cell_probe_kernel(const int8_t* __restrict__ Q,
                                         const float* __restrict__ S,
                                         const __nv_bfloat16* __restrict__ X,
                                         const int64_t* __restrict__ SEL,
                                         const int32_t* __restrict__ OFF,
                                         const int32_t* __restrict__ PERM,
                                         __nv_bfloat16* __restrict__ Y,
                                         int K) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int c = (int)SEL[blockIdx.x];
    const int r0 = OFF[c], r1 = OFF[c + 1];
    const int kv = K >> 4;
    const uint4* xv = (const uint4*)X;
    for (int r = r0 + warp; r < r1; r += nwarps) {
        const uint4* row = (const uint4*)(Q + (size_t)r * K);
        float acc = 0.0f;
        for (int i = lane; i < kv; i += 32) {
            uint4 wq = __ldg(&row[i]);
            uint4 x0 = __ldg(&xv[2 * i]);
            uint4 x1 = __ldg(&xv[2 * i + 1]);
            const int8_t* wb = (const int8_t*)&wq;
            const __nv_bfloat16* xa = (const __nv_bfloat16*)&x0;
            const __nv_bfloat16* xb = (const __nv_bfloat16*)&x1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[j], __bfloat162float(xa[j]), acc);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[8 + j], __bfloat162float(xb[j]), acc);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) Y[PERM[r]] = __float2bfloat16(acc * S[r]);
    }
}

extern "C" void launch_lmhead_cell_probe(const void* Q, const void* S, const void* X,
                                         const void* SEL, const void* OFF, const void* PERM,
                                         void* Y, int K, int P, cudaStream_t stream) {
    const int warps = 8;
    lmhead_cell_probe_kernel<<<P, warps * 32, 0, stream>>>(
        (const int8_t*)Q, (const float*)S, (const __nv_bfloat16*)X, (const int64_t*)SEL,
        (const int32_t*)OFF, (const int32_t*)PERM, (__nv_bfloat16*)Y, K);
}

// Deterministic top-P cell selection over bf16 scores. The 32-bit key is the
// sign-ordered bf16 value in the high 16 bits and the reversed index in the low
// 16 bits, so keys are unique for C <= 65536. Four MSD radix passes find the
// P-th largest key, then one pass compacts the selected cell indices.
__global__ void lmhead_cell_select_kernel(const __nv_bfloat16* __restrict__ scores,
                                          int64_t* __restrict__ SEL, int C, int P) {
    __shared__ int hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rank;
    __shared__ int s_count;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_prefix = 0u;
        s_rank = P;
    }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix_mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
        for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < C; i += blockDim.x) {
            const uint16_t u = *reinterpret_cast<const uint16_t*>(&scores[i]);
            const uint32_t ord = (u & 0x8000u) ? (uint32_t)(uint16_t)(~u) : (uint32_t)(u ^ 0x8000u);
            const uint32_t key = (ord << 16) | (uint32_t)(0xFFFF - i);
            if ((key & prefix_mask) == s_prefix)
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, b = 0;
            for (int v = 255; v >= 0; --v) {
                if (acc + hist[v] >= s_rank) { b = v; break; }
                acc += hist[v];
            }
            s_prefix |= ((uint32_t)b) << shift;
            s_rank -= acc;
        }
        __syncthreads();
    }
    if (tid == 0) s_count = 0;
    __syncthreads();
    for (int i = tid; i < C; i += blockDim.x) {
        const uint16_t u = *reinterpret_cast<const uint16_t*>(&scores[i]);
        const uint32_t ord = (u & 0x8000u) ? (uint32_t)(uint16_t)(~u) : (uint32_t)(u ^ 0x8000u);
        const uint32_t key = (ord << 16) | (uint32_t)(0xFFFF - i);
        if (key >= s_prefix) {
            const int pos = atomicAdd(&s_count, 1);
            if (pos < P) SEL[pos] = (int64_t)i;
        }
    }
}

extern "C" void launch_lmhead_cell_select(const void* scores, void* SEL, int C, int P,
                                          cudaStream_t stream) {
    lmhead_cell_select_kernel<<<1, 512, 0, stream>>>(
        (const __nv_bfloat16*)scores, (int64_t*)SEL, C, P);
}

// Compact probe: write each probed cell's logits at fixed stride cap and record the
// cell's best bf16-rounded logit and vocabulary token for the global max reduction.
__device__ __forceinline__ void warp_reduce_max_idx(float& v, int& idx) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, v, o);
        const int oi = __shfl_down_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
}

__global__ void lmhead_cell_probe_compact_kernel(const int8_t* __restrict__ Q,
                                                 const float* __restrict__ S,
                                                 const __nv_bfloat16* __restrict__ X,
                                                 const int64_t* __restrict__ SEL,
                                                 const int32_t* __restrict__ OFF,
                                                 const int32_t* __restrict__ PERM,
                                                 __nv_bfloat16* __restrict__ Y,
                                                 float* __restrict__ CELL_MAX,
                                                 int32_t* __restrict__ CELL_TOK,
                                                 int K, int cap) {
    __shared__ float s_val[16];
    __shared__ int s_tok[16];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int p = blockIdx.x;
    const int c = (int)SEL[p];
    const int r0 = OFF[c], r1 = OFF[c + 1];
    const int kv = K >> 4;
    const uint4* xv = (const uint4*)X;
    __nv_bfloat16* dst = Y + (size_t)p * cap;
    float wbest = -__int_as_float(0x7f800000);
    int wtok = 0x7fffffff;
    for (int r = r0 + warp; r < r1; r += nwarps) {
        const uint4* row = (const uint4*)(Q + (size_t)r * K);
        float acc = 0.0f;
        for (int i = lane; i < kv; i += 32) {
            uint4 wq = __ldg(&row[i]);
            uint4 x0 = __ldg(&xv[2 * i]);
            uint4 x1 = __ldg(&xv[2 * i + 1]);
            const int8_t* wb = (const int8_t*)&wq;
            const __nv_bfloat16* xa = (const __nv_bfloat16*)&x0;
            const __nv_bfloat16* xb = (const __nv_bfloat16*)&x1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[j], __bfloat162float(xa[j]), acc);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[8 + j], __bfloat162float(xb[j]), acc);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) {
            const __nv_bfloat16 logit = __float2bfloat16(acc * S[r]);
            dst[r - r0] = logit;
            const float lv = __bfloat162float(logit);
            const int tok = PERM[r];
            if (lv > wbest || (lv == wbest && tok < wtok)) { wbest = lv; wtok = tok; }
        }
    }
    if (lane == 0) { s_val[warp] = wbest; s_tok[warp] = wtok; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = -__int_as_float(0x7f800000);
        int bt = 0x7fffffff;
        for (int w = 0; w < nwarps; ++w) {
            const float v = s_val[w];
            const int t = s_tok[w];
            if (v > bv || (v == bv && t < bt)) { bv = v; bt = t; }
        }
        CELL_MAX[p] = bv;
        CELL_TOK[p] = bt;
    }
}

__global__ void lmhead_probe_global_max_kernel(const float* __restrict__ CELL_MAX,
                                               const int32_t* __restrict__ CELL_TOK,
                                               float* __restrict__ GMAX,
                                               int64_t* __restrict__ OUT_TOK, int P) {
    __shared__ float s_val[16];
    __shared__ int s_tok[16];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    float bv = -__int_as_float(0x7f800000);
    int bt = 0x7fffffff;
    for (int i = tid; i < P; i += blockDim.x) {
        const float v = CELL_MAX[i];
        const int t = CELL_TOK[i];
        if (v > bv || (v == bv && t < bt)) { bv = v; bt = t; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int ot = __shfl_down_sync(0xffffffffu, bt, o);
        if (ov > bv || (ov == bv && ot < bt)) { bv = ov; bt = ot; }
    }
    if (lane == 0) { s_val[wid] = bv; s_tok[wid] = bt; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < nwarps) ? s_val[lane] : -__int_as_float(0x7f800000);
        bt = (lane < nwarps) ? s_tok[lane] : 0x7fffffff;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int ot = __shfl_down_sync(0xffffffffu, bt, o);
            if (ov > bv || (ov == bv && ot < bt)) { bv = ov; bt = ot; }
        }
        if (lane == 0) { GMAX[0] = bv; OUT_TOK[0] = (int64_t)bt; }
    }
}

__global__ void lmhead_probe_sum_kernel(const __nv_bfloat16* __restrict__ Y,
                                        const int64_t* __restrict__ SEL,
                                        const int32_t* __restrict__ OFF,
                                        const float* __restrict__ GMAX,
                                        float* __restrict__ CELL_SUM, int cap) {
    __shared__ float s_val[16];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int p = blockIdx.x;
    const int c = (int)SEL[p];
    const int r0 = OFF[c], r1 = OFF[c + 1];
    const int size = r1 - r0;
    const float maxv = GMAX[0];
    const __nv_bfloat16* src = Y + (size_t)p * cap;
    float sum = 0.0f;
    for (int j = tid; j < size; j += blockDim.x)
        sum += expf(__bfloat162float(src[j]) - maxv);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) s_val[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? s_val[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) CELL_SUM[p] = sum;
    }
}

__global__ void lmhead_probe_finalize_kernel(const float* __restrict__ CELL_SUM,
                                             float* __restrict__ OUT_PMAX, int P) {
    __shared__ float s_val[16];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    float sum = 0.0f;
    for (int i = tid; i < P; i += blockDim.x) sum += CELL_SUM[i];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) s_val[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarps) ? s_val[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) OUT_PMAX[0] = 1.0f / sum;
    }
}

extern "C" void launch_lmhead_probe_compact(const void* Q, const void* S, const void* X,
                                            const void* SEL, const void* OFF, const void* PERM,
                                            void* Y, void* CELL_MAX, void* CELL_TOK,
                                            int K, int P, int cap, cudaStream_t stream) {
    lmhead_cell_probe_compact_kernel<<<P, 256, 0, stream>>>(
        (const int8_t*)Q, (const float*)S, (const __nv_bfloat16*)X, (const int64_t*)SEL,
        (const int32_t*)OFF, (const int32_t*)PERM, (__nv_bfloat16*)Y,
        (float*)CELL_MAX, (int32_t*)CELL_TOK, K, cap);
}

extern "C" void launch_lmhead_probe_global_max(const void* CELL_MAX, const void* CELL_TOK,
                                               void* GMAX, void* out_tok, int P, cudaStream_t stream) {
    lmhead_probe_global_max_kernel<<<1, 512, 0, stream>>>(
        (const float*)CELL_MAX, (const int32_t*)CELL_TOK, (float*)GMAX,
        (int64_t*)out_tok, P);
}

extern "C" void launch_lmhead_probe_sum(const void* Y, const void* SEL, const void* OFF,
                                        const void* GMAX, void* CELL_SUM, int P, int cap,
                                        cudaStream_t stream) {
    lmhead_probe_sum_kernel<<<P, 128, 0, stream>>>(
        (const __nv_bfloat16*)Y, (const int64_t*)SEL, (const int32_t*)OFF,
        (const float*)GMAX, (float*)CELL_SUM, cap);
}

extern "C" void launch_lmhead_probe_finalize(const void* CELL_SUM, void* out_pmax, int P,
                                             cudaStream_t stream) {
    lmhead_probe_finalize_kernel<<<1, 512, 0, stream>>>(
        (const float*)CELL_SUM, (float*)out_pmax, P);
}
