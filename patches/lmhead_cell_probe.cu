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
