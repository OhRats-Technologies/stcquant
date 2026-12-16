#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Qwen4 RMSNorm variants, fused to one launch per call.
//
// Qwen4MoeTextRMSNorm computes, entirely in fp32:
//   y = (fp32(x) * rsqrt(mean(fp32(x)^2) + eps)) * (1 + fp32(w))
// rounded once to bf16 at the end.  With group_size g the last dimension is
// reshaped to (-1, g); row r then reads weight slice (r % (|w|/g)) * g.
//
// Qwen4MoeTextRMSNormGated computes, in this exact order:
//   xh = bf16(fp32(x) * rsqrt(mean(fp32(x)^2) + eps))
//   h  = w * xh        (fp32 if w is fp32, else rounded bf16 multiply)
//   y  = bf16(fp32(h) * act(fp32(gate)))
// act is sigmoid or silu applied in fp32.
//
// Weight tensors may be bf16 or fp32; `w_f32` selects the load path.

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float load_w(const void* w, int i, int w_f32) {
    return w_f32 ? ((const float*)w)[i] : __bfloat162float(((const __nv_bfloat16*)w)[i]);
}

__device__ __forceinline__ float act_fwd(float g, int silu) {
    if (silu) return g / (1.0f + expf(-g));
    return 1.0f / (1.0f + expf(-g));
}

// One block per row.
__global__ void qwen_rmsnorm_kernel(const __nv_bfloat16* __restrict__ x,
                                    const void* __restrict__ w,
                                    __nv_bfloat16* __restrict__ out,
                                    int n, int w_groups, int w_f32, float eps) {
    const int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    __shared__ float red[32];
    ss = warp_reduce_sum(ss);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    const int nwarp = blockDim.x >> 5;
    if (wid == 0) {
        float v = (lane < nwarp) ? red[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float rs = rsqrtf(red[0] / (float)n + eps);
    const int wbase = (row % w_groups) * n;
    __nv_bfloat16* yr = out + (size_t)row * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float y = (__bfloat162float(xr[i]) * rs) * (1.0f + load_w(w, wbase + i, w_f32));
        yr[i] = __float2bfloat16(y);
    }
}

// One warp per row of width n.
__global__ void qwen_rmsnorm_gated_kernel(const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ gate,
                                          const void* __restrict__ w,
                                          __nv_bfloat16* __restrict__ out,
                                          int n, int rows, int silu, int w_f32, float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)row * n;
    const __nv_bfloat16* gr = gate + (size_t)row * n;
    __nv_bfloat16* yr = out + (size_t)row * n;
    float ss = 0.0f;
    for (int i = lane; i < n; i += 32) {
        float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    const float rs = rsqrtf(ss / (float)n + eps);
    for (int i = lane; i < n; i += 32) {
        float xh = __float2bfloat16(__bfloat162float(xr[i]) * rs);
        float h = w_f32 ? (load_w(w, i, 1) * xh)
                        : __bfloat162float(__float2bfloat16(load_w(w, i, 0) * xh));
        float g = __bfloat162float(gr[i]);
        yr[i] = __float2bfloat16(h * act_fwd(g, silu));
    }
}

extern "C" void launch_qwen_rmsnorm(const void* x, const void* w, void* out,
                                    int rows, int n, int w_groups, int w_f32, float eps,
                                    cudaStream_t stream) {
    qwen_rmsnorm_kernel<<<rows, (n >= 2048 ? 256 : (n >= 512 ? 128 : 64)), 0, stream>>>(
        (const __nv_bfloat16*)x, w, (__nv_bfloat16*)out, n, w_groups, w_f32, eps);
}

extern "C" void launch_qwen_rmsnorm_gated(const void* x, const void* gate, const void* w,
                                          void* out, int rows, int n, int silu, int w_f32,
                                          float eps, cudaStream_t stream) {
    const int warps = 8;
    qwen_rmsnorm_gated_kernel<<<(rows + warps - 1) / warps, warps * 32, 0, stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)gate, w,
        (__nv_bfloat16*)out, n, rows, silu, w_f32, eps);
}
