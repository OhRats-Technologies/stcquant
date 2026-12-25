// Logits from int8 rows of the output matrix.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

typedef __nv_bfloat16 B;

static __device__ __forceinline__ float bf16_f(B x) { return __bfloat162float(x); }
static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// logits = W x, W int8 [V, H] with one scale for each row and 512-column group. 8 warps, 4 rows a warp.
extern "C" __global__ void lm_head_i8(
    const B* __restrict__ x, const signed char* __restrict__ w, const float* __restrict__ sc,
    float* __restrict__ out, int V, int H
) {
    __shared__ float sx[8192];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ng = H / 512;
    for (int i = tid; i < H; i += 256) sx[i] = bf16_f(x[i]);
    __syncthreads();
    for (int r0 = (blockIdx.x * 8 + warp) * 4; r0 < V; r0 += gridDim.x * 32) {
        float acc[4] = {0, 0, 0, 0};
        for (int g = 0; g < ng; ++g) {
            const float4* xp = (const float4*)(sx + g * 512 + lane * 16);
            float4 xv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) xv[j] = xp[j];
            int4 wv[4]; float s[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                wv[r] = *(const int4*)(w + (size_t)(r0 + r) * H + g * 512 + lane * 16);
                s[r] = sc[(size_t)(r0 + r) * ng + g];
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int* wi = &wv[r].x;
                float d = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    d = fmaf((float)(signed char)(wi[j]), xv[j].x, d);
                    d = fmaf((float)(signed char)(wi[j] >> 8), xv[j].y, d);
                    d = fmaf((float)(signed char)(wi[j] >> 16), xv[j].z, d);
                    d = fmaf((float)(wi[j] >> 24), xv[j].w, d);
                }
                acc[r] = fmaf(d, s[r], acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) { float v = warp_sum(acc[r]); if (lane == 0) out[r0 + r] = v; }
    }
}
