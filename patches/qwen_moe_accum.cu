#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Fused routed-expert accumulation and shared-expert merge.
//
// Reference semantics reproduced exactly:
//   final = zeros(bf16); for s in slot order: final[t] += bf16(w[t,s] * d[t,s])
//   shared_term = bf16(sigmoid(gate[t]) * shared[t])
//   out = bf16(final + shared_term)
//
// The accumulate dtype is bf16 because the reference buffer is zeros_like(hidden_states),
// so every slot addition rounds. Fused here with the weight multiply, the gate sigmoid,
// its product with the shared-expert output, and the final add: six launches per layer
// become one.

__device__ __forceinline__ float bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__global__ void moe_accum_shared_kernel(const float* __restrict__ Y,
                                        const __nv_bfloat16* __restrict__ W,
                                        const __nv_bfloat16* __restrict__ G,
                                        const __nv_bfloat16* __restrict__ SH,
                                        __nv_bfloat16* __restrict__ OUT,
                                        int T, int S, int H) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)T * H) return;
    const int t = (int)(idx / H);
    const int i = (int)(idx - (long long)t * H);

    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        float p = __bfloat162float(W[(size_t)t * S + s]) * Y[(size_t)(t * S + s) * H + i];
        acc = bf16_round(acc + bf16_round(p));
    }
    float g = __bfloat162float(G[t]);
    float sg = bf16_round(1.0f / (1.0f + expf(-g)));
    float st = bf16_round(sg * __bfloat162float(SH[idx]));
    OUT[idx] = __float2bfloat16(acc + st);
}

extern "C" void launch_moe_accum_shared(const void* Y, const void* W, const void* G,
                                        const void* SH, void* OUT, int T, int S, int H,
                                        cudaStream_t stream) {
    const long long total = (long long)T * H;
    const int blocks = (int)((total + 255) / 256);
    moe_accum_shared_kernel<<<blocks, 256, 0, stream>>>(
        (const float*)Y, (const __nv_bfloat16*)W, (const __nv_bfloat16*)G,
        (const __nv_bfloat16*)SH, (__nv_bfloat16*)OUT, T, S, H);
}
