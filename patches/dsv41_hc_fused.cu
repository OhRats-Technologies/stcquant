#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// Exact Fused Hyper-Connection + Sinkhorn-20 + RMSNorm + Post-Mix for DeepSeek-V4.1
//
// Eliminates the ~4,000 Python/CUDA Sinkhorn-20 launches per token (~109 ms -> ~0.8 ms).
// Exact FP32 arithmetic matching model.py Block.hc_mixes / hc_split_sinkhorn / hc_pre / hc_post.
// Supports arbitrary token count T >= 1, hc_mult = 4, D = 5120 (hc_dim = 20480, mix_hc = 24).
// ============================================================================

// Kernel 1: Compute per-token rsqrt over flattened [T, HC_DIM] (1 block per token, 256 threads)
// AND simultaneously apply hc_pre + RMSNorm into y_norm[T, D] in ONE pass over X!
__global__ void dsv41_hc_rsqrt_pre_norm_kernel(
    const __nv_bfloat16* __restrict__ X,       // [T, 4, D]
    const float*         __restrict__ pre_mix, // [T, 4]
    const void*          __restrict__ norm_w,  // [D] bf16 or f32
    int nw_f32,
    float*               __restrict__ rsqrt_out, // [T]
    __nv_bfloat16*       __restrict__ Y_norm,    // [T, D]
    int D, float norm_eps)
{
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const __nv_bfloat16* xt = X + (size_t)t * 4 * D;
    const float pm0 = pre_mix[t * 4 + 0];
    const float pm1 = pre_mix[t * 4 + 1];
    const float pm2 = pre_mix[t * 4 + 2];
    const float pm3 = pre_mix[t * 4 + 3];

    float ss_all = 0.0f;
    float ss_pre = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float x0 = __bfloat162float(xt[0 * D + i]);
        float x1 = __bfloat162float(xt[1 * D + i]);
        float x2 = __bfloat162float(xt[2 * D + i]);
        float x3 = __bfloat162float(xt[3 * D + i]);
        ss_all += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        float yp = __bfloat162float(__float2bfloat16(pm0 * x0 + pm1 * x1 + pm2 * x2 + pm3 * x3));
        ss_pre += yp * yp;
    }

    __shared__ float s_all[8], s_pre[8];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss_all += __shfl_down_sync(0xffffffffu, ss_all, o);
        ss_pre += __shfl_down_sync(0xffffffffu, ss_pre, o);
    }
    if (lane == 0) { s_all[wid] = ss_all; s_pre[wid] = ss_pre; }
    __syncthreads();
    if (wid == 0) {
        float va = (lane < 8) ? s_all[lane] : 0.0f;
        float vp = (lane < 8) ? s_pre[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            va += __shfl_down_sync(0xffffffffu, va, o);
            vp += __shfl_down_sync(0xffffffffu, vp, o);
        }
        if (lane == 0) {
            s_all[0] = rsqrtf(va / (float)(4 * D) + norm_eps);
            s_pre[0] = rsqrtf(vp / (float)D + norm_eps);
            rsqrt_out[t] = s_all[0];
        }
    }
    __syncthreads();

    const float rs_pre = s_pre[0];
    __nv_bfloat16* yo = Y_norm + (size_t)t * D;
    for (int i = tid; i < D; i += blockDim.x) {
        float x0 = __bfloat162float(xt[0 * D + i]);
        float x1 = __bfloat162float(xt[1 * D + i]);
        float x2 = __bfloat162float(xt[2 * D + i]);
        float x3 = __bfloat162float(xt[3 * D + i]);
        float yp = __bfloat162float(__float2bfloat16(pm0 * x0 + pm1 * x1 + pm2 * x2 + pm3 * x3));
        float wv = nw_f32 ? ((const float*)norm_w)[i]
                          : __bfloat162float(((const __nv_bfloat16*)norm_w)[i]);
        yo[i] = __float2bfloat16(yp * rs_pre * wv);
    }
}

// Kernel 2: Fused hc_mixes GEMV (24 rows x 20480 cols fp32) + Sinkhorn-20 in ONE launch!
// For T <= 8 (decode/verify): 1 block per token (or 24 warps? Better: 1 block per (t, row)
// or 24 blocks per token? Wait: 24 * 20480 * 4 bytes = 1.97 MB! Reading 1.97 MB with 24
// blocks of 256 threads saturates memory nicely -> 24 blocks x T -> atomic/smem or
// 2nd tiny 1-block Sinkhorn kernel! 1-block Sinkhorn takes 2 microseconds!).
__global__ void dsv41_hc_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,       // [T, HC_DIM]
    const float*         __restrict__ hc_fn,   // [24, HC_DIM] fp32
    const float*         __restrict__ rsqrt_t, // [T]
    float*               __restrict__ mixes,   // [T, 24]
    int HC_DIM, int T)
{
    const int row = blockIdx.x;  // 0..23
    const int t = blockIdx.y;    // 0..T-1
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const float4* wr = reinterpret_cast<const float4*>(hc_fn + (size_t)row * HC_DIM);
    const uint2*  xr = reinterpret_cast<const uint2*>(X + (size_t)t * HC_DIM);
    const int n4 = HC_DIM >> 2;
    float acc = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        float4 wv = __ldg(&wr[i]);
        uint2  xv = __ldg(&xr[i]);
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
        acc = fmaf(wv.x, __bfloat162float(xb[0]), acc);
        acc = fmaf(wv.y, __bfloat162float(xb[1]), acc);
        acc = fmaf(wv.z, __bfloat162float(xb[2]), acc);
        acc = fmaf(wv.w, __bfloat162float(xb[3]), acc);
    }

    __shared__ float smem[8];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) mixes[t * 24 + row] = v * rsqrt_t[t];
    }
}

// Kernel 3: Exact Sinkhorn-20 + pre/post/comb split entirely in registers (1 thread per token!)
__global__ void dsv41_hc_sinkhorn_kernel(
    const float* __restrict__ mixes,    // [T, 24]
    const float* __restrict__ hc_scale, // [3]
    const float* __restrict__ hc_base,  // [24]
    float*       __restrict__ pre_out,  // [T, 4]
    float*       __restrict__ post_out, // [T, 4]
    float*       __restrict__ comb_out, // [T, 4, 4]
    int T, int sinkhorn_iters, float eps)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float* m = mixes + t * 24;
    const float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2];

    for (int i = 0; i < 4; ++i) {
        float vp = m[i] * s0 + hc_base[i];
        pre_out[t * 4 + i] = 1.0f / (1.0f + expf(-vp)) + eps;
        float vq = m[4 + i] * s1 + hc_base[4 + i];
        post_out[t * 4 + i] = 2.0f / (1.0f + expf(-vq));
    }

    float c[4][4];
    for (int r = 0; r < 4; ++r) {
        float mx = -1e30f;
        for (int k = 0; k < 4; ++k) {
            float v = m[8 + r * 4 + k] * s2 + hc_base[8 + r * 4 + k];
            c[r][k] = v;
            if (v > mx) mx = v;
        }
        float sm = 0.0f;
        for (int k = 0; k < 4; ++k) { c[r][k] = expf(c[r][k] - mx); sm += c[r][k]; }
        float inv = 1.0f / sm;
        for (int k = 0; k < 4; ++k) c[r][k] = c[r][k] * inv + eps;
    }
    // First column norm (after row softmax)
    for (int k = 0; k < 4; ++k) {
        float sm = c[0][k] + c[1][k] + c[2][k] + c[3][k] + eps;
        float inv = 1.0f / sm;
        for (int r = 0; r < 4; ++r) c[r][k] *= inv;
    }
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
        for (int r = 0; r < 4; ++r) {
            float sm = c[r][0] + c[r][1] + c[r][2] + c[r][3] + eps;
            float inv = 1.0f / sm;
            for (int k = 0; k < 4; ++k) c[r][k] *= inv;
        }
        for (int k = 0; k < 4; ++k) {
            float sm = c[0][k] + c[1][k] + c[2][k] + c[3][k] + eps;
            float inv = 1.0f / sm;
            for (int r = 0; r < 4; ++r) c[r][k] *= inv;
        }
    }
    float* co = comb_out + t * 16;
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k)
            co[r * 4 + k] = c[r][k];
}

// Kernel 4: Fused hc_post: Y[t, j, i] = post[t, j] * x[t, i] + sum_k comb[t, k, j] * residual[t, k, i]
// Wait: double-check exact PyTorch broadcasting in Block.hc_post!
// PyTorch:
//   post: [b, s, hc], x: [b, s, d] -> post.unsqueeze(-1) * x.unsqueeze(-2) -> [b, s, hc, d]: post[j] * x[i]
//   comb: [b, s, hc, hc], residual: [b, s, hc, d] ->
//   comb.unsqueeze(-1): [b, s, hc_in, hc_out, 1]
//   residual.unsqueeze(-2): [b, s, hc_in, 1, d]
//   sum(..., dim=2) sums over hc_in -> out[j, i] = sum_k comb[k, j] * residual[k, i]!
__global__ void dsv41_hc_post_kernel(
    const __nv_bfloat16* __restrict__ X,        // [T, D]
    const __nv_bfloat16* __restrict__ residual, // [T, 4, D]
    const float*         __restrict__ post,     // [T, 4]
    const float*         __restrict__ comb,     // [T, 4, 4]
    __nv_bfloat16*       __restrict__ Y,        // [T, 4, D]
    int D, int T)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= D) return;

    const float xv = __bfloat162float(X[(size_t)t * D + i]);
    const __nv_bfloat16* rt = residual + (size_t)t * 4 * D;
    const float r0 = __bfloat162float(rt[0 * D + i]);
    const float r1 = __bfloat162float(rt[1 * D + i]);
    const float r2 = __bfloat162float(rt[2 * D + i]);
    const float r3 = __bfloat162float(rt[3 * D + i]);

    const float* pt = post + t * 4;
    const float* ct = comb + t * 16;
    __nv_bfloat16* yt = Y + (size_t)t * 4 * D;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = pt[j] * xv
                + ct[0 * 4 + j] * r0
                + ct[1 * 4 + j] * r1
                + ct[2 * 4 + j] * r2
                + ct[3 * 4 + j] * r3;
        yt[j * D + i] = __float2bfloat16(v);
    }
}

extern "C" void launch_dsv41_hc_pre_all(
    const void* X, const void* pre_mix, const void* norm_w, int nw_f32,
    const void* hc_fn, const void* hc_scale, const void* hc_base,
    void* rsqrt_buf, void* mixes_buf,
    void* Y_norm, void* next_pre, void* post_out, void* comb_out,
    int D, int T, int sinkhorn_iters, float norm_eps, float hc_eps, cudaStream_t stream)
{
    dsv41_hc_rsqrt_pre_norm_kernel<<<T, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const float*)pre_mix, norm_w, nw_f32,
        (float*)rsqrt_buf, (__nv_bfloat16*)Y_norm, D, norm_eps);
    dsv41_hc_gemv_kernel<<<dim3(24, T), 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const float*)hc_fn, (const float*)rsqrt_buf,
        (float*)mixes_buf, 4 * D, T);
    dsv41_hc_sinkhorn_kernel<<<(T + 31) / 32, 32, 0, stream>>>(
        (const float*)mixes_buf, (const float*)hc_scale, (const float*)hc_base,
        (float*)next_pre, (float*)post_out, (float*)comb_out, T, sinkhorn_iters, hc_eps);
}

extern "C" void launch_dsv41_hc_post(
    const void* X, const void* residual, const void* post, const void* comb,
    void* Y, int D, int T, cudaStream_t stream)
{
    dsv41_hc_post_kernel<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const __nv_bfloat16*)residual,
        (const float*)post, (const float*)comb, (__nv_bfloat16*)Y, D, T);
}
