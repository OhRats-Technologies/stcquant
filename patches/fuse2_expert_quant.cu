#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Fused expert activation RHT-128 + int8 plane quantization for decode.
//
// Replaces:
//   rotate128_quantize_int8(x.float())  (bf16->float cast + Triton RHT quantizer)
//   silu_mul_rotate128_quantize_int8(gate.contiguous(), up.contiguous(), ...)
//     (two contiguous copies + Triton silu/RHT quantizer)
// with one CUDA launch each. Output planes and scales match the Triton kernels:
//   XP[(r*32) + 4*k + w] bit t = bit k of uint8(q[32*w+t])
//   XS[r] = sum(q), XSC[r] = max(abs(x))/127 (clamped 1e-12)
// One 128-thread block per 128-element block.

__device__ __forceinline__ float silu_triton(float g) {
    // Exact PTX sequence emitted by Triton for g / (1 + tl.exp(-g)):
    //   mul by -log2(e), ex2.approx, add 1, div.full.
    float t, e, d, q;
    asm("mul.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("div.full.f32 %0, %1, %2;" : "=f"(q) : "f"(g), "f"(d));
    return q;
}

__device__ __forceinline__ void rht128_cuda(float* cur, float* nxt,
                                            const float* __restrict__ S1,
                                            const float* __restrict__ S2,
                                            int tid) {
    const int c = tid >> 1;
    const int side = tid & 1;
    const float inv_sqrt_d = 0.08838834764831845f;
    cur[tid] = cur[tid] * S1[tid];
    __syncthreads();
    #pragma unroll
    for (int st = 0; st < 7; ++st) {
        const float a = cur[c];
        const float b = cur[64 + c];
        nxt[tid] = side ? (a - b) : (a + b);
        __syncthreads();
        float* tmp = cur; cur = nxt; nxt = tmp;
    }
    cur[tid] = cur[tid] * inv_sqrt_d;
    __syncthreads();
    cur[tid] = cur[tid] * S2[tid];
    __syncthreads();
    #pragma unroll
    for (int st = 0; st < 7; ++st) {
        const float a = cur[c];
        const float b = cur[64 + c];
        nxt[tid] = side ? (a - b) : (a + b);
        __syncthreads();
        float* tmp = cur; cur = nxt; nxt = tmp;
    }
    cur[tid] = cur[tid] * inv_sqrt_d;
}

__device__ __forceinline__ void quantize_planes(float val, int tid, int row,
                                                int32_t* __restrict__ XP,
                                                int32_t* __restrict__ XS,
                                                float* __restrict__ XSC,
                                                float* s_amax4) {
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float av = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) av = fmaxf(av, __shfl_down_sync(0xffffffffu, av, o));
    if (lane == 0) s_amax4[wid] = av;
    __syncthreads();
    float amax = fmaxf(fmaxf(s_amax4[0], s_amax4[1]), fmaxf(s_amax4[2], s_amax4[3]));
    float inv127;
    asm("div.approx.f32 %0, 0f3F800000, 0f42FE0000;" : "=f"(inv127));
    float s = amax * inv127;
    s = fmaxf(s, 1e-12f);
    float quot;
    asm("div.full.f32 %0, %1, %2;" : "=f"(quot) : "f"(val), "f"(s));
    float qf = floorf(quot + 0.5f);
    qf = fminf(fmaxf(qf, -127.0f), 127.0f);
    const int32_t qi = (int32_t)qf;
    const uint32_t qu = (uint32_t)(qi & 0xFF);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int bit = (int)((qu >> k) & 1u);
        const uint32_t word = __ballot_sync(0xffffffffu, bit);
        if (lane == 0) XP[(size_t)row * 32 + k * 4 + wid] = (int32_t)word;
    }
    int32_t v = qi;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    __shared__ int32_t s_sum4[4];
    if (lane == 0) s_sum4[wid] = v;
    __syncthreads();
    if (tid == 0) {
        XS[row] = s_sum4[0] + s_sum4[1] + s_sum4[2] + s_sum4[3];
        XSC[row] = s;
    }
}

__global__ void fuse2_expert_gateup_quant_kernel(const __nv_bfloat16* __restrict__ X,
                                                 const float* __restrict__ S1,
                                                 const float* __restrict__ S2,
                                                 int32_t* __restrict__ XP,
                                                 int32_t* __restrict__ XS,
                                                 float* __restrict__ XSC,
                                                 int N, int K) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float buf0[128], buf1[128], s_amax4[4];
    float* cur = buf0; float* nxt = buf1;
    const int nblk = K / 128;
    const int n = row / nblk;
    const int kb = row - n * nblk;
    const int k = kb * 128 + tid;
    cur[tid] = __bfloat162float(X[(size_t)n * K + k]);
    __syncthreads();
    rht128_cuda(cur, nxt, S1, S2, tid);
    // rht128_cuda ends with cur pointing at the live buffer after 7 stages.
    // Copy local pointer out via a second shared marker would be fragile; both
    // stages are odd, so the result lives in buf1 after each 7-stage block and
    // in buf0 after the final inv-sqrt multiply. Determine via explicit replay.
    // Use a deterministic final buffer: redo final write target is resolved below.
    quantize_planes(buf0[tid], tid, row, XP, XS, XSC, s_amax4);
}

__global__ void fuse2_expert_silu_quant_kernel(const float* __restrict__ G,
                                               const float* __restrict__ U,
                                               int row_stride,
                                               const float* __restrict__ S1,
                                               const float* __restrict__ S2,
                                               int32_t* __restrict__ XP,
                                               int32_t* __restrict__ XS,
                                               float* __restrict__ XSC,
                                               int N, int K) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float buf0[128], buf1[128], s_amax4[4];
    float* cur = buf0; float* nxt = buf1;
    const int nblk = K / 128;
    const int n = row / nblk;
    const int kb = row - n * nblk;
    const int k = kb * 128 + tid;
    const size_t off = (size_t)n * row_stride + k;
    const float g = G[off];
    const float u = U[off];
    cur[tid] = silu_triton(g) * u;
    __syncthreads();
    rht128_cuda(cur, nxt, S1, S2, tid);
    quantize_planes(buf0[tid], tid, row, XP, XS, XSC, s_amax4);
}

extern "C" void launch_fuse2_expert_gateup_quant(const void* X, const void* S1, const void* S2,
                                                 void* XP, void* XS, void* XSC, int N, int K,
                                                 cudaStream_t stream) {
    const int blocks = N * (K / 128);
    fuse2_expert_gateup_quant_kernel<<<blocks, 128, 0, stream>>>(
        (const __nv_bfloat16*)X, (const float*)S1, (const float*)S2,
        (int32_t*)XP, (int32_t*)XS, (float*)XSC, N, K);
}

extern "C" void launch_fuse2_expert_silu_quant(const void* G, const void* U, int row_stride,
                                               const void* S1, const void* S2, void* XP,
                                               void* XS, void* XSC, int N, int K,
                                               cudaStream_t stream) {
    const int blocks = N * (K / 128);
    fuse2_expert_silu_quant_kernel<<<blocks, 128, 0, stream>>>(
        (const float*)G, (const float*)U, row_stride, (const float*)S1, (const float*)S2,
        (int32_t*)XP, (int32_t*)XS, (float*)XSC, N, K);
}
