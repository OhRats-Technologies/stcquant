#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Single-token decode front end of a Qwen4 gated DeltaNet layer, one launch.
//
// Channels c < C: depthwise causal conv over the window (state[1..W-1], x[c]) with
// fp32 accumulation and SiLU (fast-math exp and division, as the reference build),
// rounded to bf16, then the state shifts left by one and appends x[c]. Mirrors
// causal_conv1d_update (state_len == width) operation by operation. Blocks past C
// compute the per-head gates as the reference module does:
//   beta[h] = bf16(sigmoid(float(b[h])))
//   g[h]    = -exp(float(A_log[h])) * softplus(float(a[h]) + float(dt_bias[h]))
// with torch's softplus (threshold 20). Each channel's state is owned by one thread,
// so the in-place update has no race. Optional cum_len increments the cache token
// counter in the same launch, removing 30 scalar add_(1) kernels per token.

constexpr int W = 4;

__global__ void gdn_conv_gate_kernel(const __nv_bfloat16* __restrict__ X,
                                     __nv_bfloat16* __restrict__ state,
                                     const __nv_bfloat16* __restrict__ weight,
                                     __nv_bfloat16* __restrict__ out,
                                     const __nv_bfloat16* __restrict__ b,
                                     const __nv_bfloat16* __restrict__ a,
                                     const __nv_bfloat16* __restrict__ A_log,
                                     const __nv_bfloat16* __restrict__ dt_bias,
                                     __nv_bfloat16* __restrict__ beta,
                                     float* __restrict__ g,
                                     int64_t* __restrict__ cum_len,
                                     int C, int HV) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && cum_len != nullptr) {
        *cum_len += 1;
    }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int cblocks = (C + blockDim.x - 1) / blockDim.x;
    if (blockIdx.x >= cblocks) {
        const int h = (blockIdx.x - cblocks) * blockDim.x + threadIdx.x;
        if (h >= HV) return;
        const float bv = __bfloat162float(b[h]);
        beta[h] = __float2bfloat16(1.0f / (1.0f + expf(-bv)));
        const float x = __bfloat162float(a[h]) + __bfloat162float(dt_bias[h]);
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        g[h] = -expf(__bfloat162float(A_log[h])) * sp;
        return;
    }
    if (c >= C) return;
    __nv_bfloat16* s = state + (size_t)c * W;
    float xv[W];
    #pragma unroll
    for (int i = 0; i < W - 1; ++i) xv[i] = __bfloat162float(s[i + 1]);
    const __nv_bfloat16 xn = X[c];
    xv[W - 1] = __bfloat162float(xn);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < W; ++i) acc += __bfloat162float(weight[(size_t)c * W + i]) * xv[i];
    acc = __fdividef(acc, 1.0f + __expf(-acc));   // causal-conv1d is built with --use_fast_math
    out[c] = __float2bfloat16(acc);
    #pragma unroll
    for (int i = 0; i < W - 1; ++i) s[i] = s[i + 1];
    s[W - 1] = xn;
}

extern "C" void launch_gdn_conv_gate(const void* X, void* state, const void* weight, void* out,
                                     const void* b, const void* a, const void* A_log,
                                     const void* dt_bias, void* beta, void* g, int C, int HV,
                                     cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (C + threads - 1) / threads + (HV + threads - 1) / threads;
    gdn_conv_gate_kernel<<<blocks, threads, 0, stream>>>(
        (const __nv_bfloat16*)X, (__nv_bfloat16*)state, (const __nv_bfloat16*)weight,
        (__nv_bfloat16*)out, (const __nv_bfloat16*)b, (const __nv_bfloat16*)a,
        (const __nv_bfloat16*)A_log, (const __nv_bfloat16*)dt_bias, (__nv_bfloat16*)beta,
        (float*)g, nullptr, C, HV);
}

extern "C" void launch_gdn_conv_gate_cnt(const void* X, void* state, const void* weight, void* out,
                                         const void* b, const void* a, const void* A_log,
                                         const void* dt_bias, void* beta, void* g, void* cum_len,
                                         int C, int HV, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (C + threads - 1) / threads + (HV + threads - 1) / threads;
    gdn_conv_gate_kernel<<<blocks, threads, 0, stream>>>(
        (const __nv_bfloat16*)X, (__nv_bfloat16*)state, (const __nv_bfloat16*)weight,
        (__nv_bfloat16*)out, (const __nv_bfloat16*)b, (const __nv_bfloat16*)a,
        (const __nv_bfloat16*)A_log, (const __nv_bfloat16*)dt_bias, (__nv_bfloat16*)beta,
        (float*)g, (int64_t*)cum_len, C, HV);
}
