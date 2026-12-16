#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Fused attention pre-processing for Qwen4 full-attention decode.
//
// Replaces, for one full-attention layer:
//   q_norm / k_norm (qwen_rmsnorm_kernel + q-slice contiguous copy),
//   apply_rotary_pos_emb (12 torch elementwise/cat kernels),
//   StaticLayer.update (arange, add, cumulative_length.add_, 2x index_copy_)
// with one launch. The arithmetic mirrors the reference bf16 rounding points:
//   xh = bf16((fp32(x) * rs) * (1 + fp32(w)))
//   rope pair = bf16(bf16(x0 * cos) + bf16(rot * sin))
// and the new key/value are stored at the position read from the cache counter,
// after which the counter is incremented by one.
//
// Qwen4 decode shape: D = 256, rotary_dim = 64, HQ = 16, HKV = 2.
// Block = 256 threads (4 row groups of 64 threads); one block processes all rows
// and the two value-head copies, so the counter read/increment has no race.

__device__ __forceinline__ float bf16_round_fuse2(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__global__ void fuse2_attn_pre_kernel(const __nv_bfloat16* __restrict__ QKV,
                                      const void* __restrict__ QW,
                                      const void* __restrict__ KW,
                                      int q_w_f32, int k_w_f32,
                                      float eps_q, float eps_k,
                                      const __nv_bfloat16* __restrict__ COS,
                                      const __nv_bfloat16* __restrict__ SIN,
                                      __nv_bfloat16* __restrict__ KCACHE,
                                      __nv_bfloat16* __restrict__ VCACHE,
                                      long long* __restrict__ CUM,
                                      __nv_bfloat16* __restrict__ QOUT,
                                      int HQ, int HKV, int max_len, int D, int rot_dim) {
    const int tid = threadIdx.x;
    const int sub = tid >> 6;          // 0..3 row group
    const int l64 = tid & 63;          // lane within 64-thread row group
    const int half = rot_dim >> 1;

    __shared__ long long s_pos;
    __shared__ float s_red[4][2];
    __shared__ __nv_bfloat16 s_norm[4][256];

    if (tid == 0) s_pos = *CUM;
    __syncthreads();
    const long long pos = s_pos;

    // Copy the two value heads into the static cache at pos.
    const __nv_bfloat16* vbase = QKV + (size_t)(HQ * 2 + HKV) * D;
    for (int idx = tid; idx < HKV * D; idx += blockDim.x) {
        const int kh = idx / D;
        const int d = idx - kh * D;
        VCACHE[((size_t)kh * max_len + (size_t)pos) * D + d] = vbase[idx];
    }

    const int rows = HQ + HKV;
    for (int row0 = 0; row0 < rows; row0 += 4) {
        const int row = row0 + sub;
        const bool active = row < rows;
        const __nv_bfloat16* src = nullptr;
        const void* wptr = nullptr;
        int wf32 = 0;
        float eps = eps_q;
        if (active) {
            if (row < HQ) {
                src = QKV + (size_t)row * (2 * D);   // per-head q slice has stride 2*D
                wptr = QW;
                wf32 = q_w_f32;
                eps = eps_q;
            } else {
                const int kh = row - HQ;
                src = QKV + (size_t)(HQ * 2 * D) + (size_t)kh * D;
                wptr = KW;
                wf32 = k_w_f32;
                eps = eps_k;
            }
        }

        if (active) {
            float ss = 0.0f;
            for (int i = l64; i < D; i += 64) {
                const float v = __bfloat162float(src[i]);
                ss += v * v;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            if ((l64 & 31) == 0) s_red[sub][l64 >> 5] = ss;
        }
        __syncthreads();

        if (active) {
            const float total = s_red[sub][0] + s_red[sub][1];
            const float rs = rsqrtf(total / (float)D + eps);
            for (int i = l64; i < D; i += 64) {
                const float x = __bfloat162float(src[i]);
                const float w = wf32 ? ((const float*)wptr)[i]
                                     : __bfloat162float(((const __nv_bfloat16*)wptr)[i]);
                const float y = (x * rs) * (1.0f + w);
                s_norm[sub][i] = __float2bfloat16(y);
            }
        }
        __syncthreads();

        if (active) {
            for (int i = l64; i < D; i += 64) {
                __nv_bfloat16 outv;
                if (i < rot_dim) {
                    const int partner = (i < half) ? (i + half) : (i - half);
                    const float xj = __bfloat162float(s_norm[sub][i]);
                    const float xp = __bfloat162float(s_norm[sub][partner]);
                    const float rot = (i < half) ? -xp : xp;
                    const float c = __bfloat162float(COS[i]);
                    const float s = __bfloat162float(SIN[i]);
                    const float p1 = bf16_round_fuse2(xj * c);
                    const float p2 = bf16_round_fuse2(rot * s);
                    outv = __float2bfloat16(p1 + p2);
                } else {
                    outv = s_norm[sub][i];
                }
                if (row < HQ) {
                    QOUT[(size_t)row * D + i] = outv;
                } else {
                    const int kh = row - HQ;
                    KCACHE[((size_t)kh * max_len + (size_t)pos) * D + i] = outv;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) *CUM = pos + 1;
}

extern "C" void launch_fuse2_attn_pre(const void* QKV, const void* QW, const void* KW,
                                      int q_w_f32, int k_w_f32, float eps_q, float eps_k,
                                      const void* COS, const void* SIN,
                                      const void* KCACHE, const void* VCACHE, void* CUM,
                                      void* QOUT, int HQ, int HKV, int max_len, int D,
                                      int rot_dim, cudaStream_t stream) {
    fuse2_attn_pre_kernel<<<1, 256, 0, stream>>>(
        (const __nv_bfloat16*)QKV, QW, KW, q_w_f32, k_w_f32, eps_q, eps_k,
        (const __nv_bfloat16*)COS, (const __nv_bfloat16*)SIN,
        (__nv_bfloat16*)KCACHE, (__nv_bfloat16*)VCACHE, (long long*)CUM,
        (__nv_bfloat16*)QOUT, HQ, HKV, max_len, D, rot_dim);
}
