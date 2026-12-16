#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Fused MoE combine, shared-expert gate and hyper-connection injection epilogue.
//
// Replaces moe_accum_shared_kernel followed by hc_inject_kernel:
//   mlp[i] = bf16(sum_s bf16_round(acc + bf16_round(w_s * Y_s[i])) + shared_term)
//   out[g, i] = bf16(res[g, i] + bf16_round(mlp[i] * inj[g]))
// The intermediate mlp vector stays in registers; only the final G-stream output
// is written. Every bf16 rounding of the reference chain is preserved.

__device__ __forceinline__ float bf16_round_fuse2(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__global__ void fuse2_moe_epilogue_kernel(const float* __restrict__ Y,
                                          const __nv_bfloat16* __restrict__ W,
                                          const __nv_bfloat16* __restrict__ G,
                                          const __nv_bfloat16* __restrict__ SH,
                                          const __nv_bfloat16* __restrict__ RES,
                                          const __nv_bfloat16* __restrict__ INJ,
                                          __nv_bfloat16* __restrict__ OUT,
                                          int T, int S, int H, int Gcnt) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)T * H) return;
    const int t = (int)(idx / H);
    const int i = (int)(idx - (long long)t * H);

    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        const float p = __bfloat162float(W[(size_t)t * S + s]) *
                        Y[(size_t)(t * S + s) * H + i];
        acc = bf16_round_fuse2(acc + bf16_round_fuse2(p));
    }
    const float g = __bfloat162float(G[t]);
    const float sg = bf16_round_fuse2(1.0f / (1.0f + expf(-g)));
    const float st = bf16_round_fuse2(sg * __bfloat162float(SH[idx]));
    const float mlp = bf16_round_fuse2(acc + st);

    for (int gidx = 0; gidx < Gcnt; ++gidx) {
        const float p = bf16_round_fuse2(mlp * __bfloat162float(INJ[(size_t)t * Gcnt + gidx]));
        const size_t off = ((size_t)t * Gcnt + gidx) * H + i;
        OUT[off] = __float2bfloat16(__bfloat162float(RES[off]) + p);
    }
}

extern "C" void launch_fuse2_moe_epilogue(const void* Y, const void* W, const void* G,
                                          const void* SH, const void* RES, const void* INJ,
                                          void* OUT, int T, int S, int H, int Gcnt,
                                          cudaStream_t stream) {
    const long long total = (long long)T * H;
    const int blocks = (int)((total + 255) / 256);
    fuse2_moe_epilogue_kernel<<<blocks, 256, 0, stream>>>(
        (const float*)Y, (const __nv_bfloat16*)W, (const __nv_bfloat16*)G,
        (const __nv_bfloat16*)SH, (const __nv_bfloat16*)RES, (const __nv_bfloat16*)INJ,
        (__nv_bfloat16*)OUT, T, S, H, Gcnt);
}
