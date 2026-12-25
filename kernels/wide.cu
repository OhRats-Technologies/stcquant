// The wide residual of NemoChonk: three running sums that every part reads through one learned mix and writes with its own gains.
// The clamped squared ReLU of its feed-forward parts.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

typedef __nv_bfloat16 B;

static __device__ __forceinline__ float bf16_f(B x) { return __bfloat162float(x); }
static __device__ __forceinline__ B f_bf16(float x) { return __float2bfloat16_rn(x); }
static __device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float relu2_clamped(float x) {
    if (!(x > 0.0f)) return 0.0f;
    float a = 16.0f * tanhf(x * (1.0f / 16.0f));
    return a * a;
}
static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

extern "C" __global__ void wide_init(const B* __restrict__ emb, float* __restrict__ r, int T, int H) {
    int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || i >= H) return;
    float v = bf16_f(emb[(size_t)t * H + i]);
    size_t base = (size_t)t * 3 * H + i;
    r[base] = v; r[base + H] = v; r[base + 2 * H] = v;
}

// Writes the output of a part into the three sums and reads the inputs of the next one or two, normalized.
// One pass over memory for H = 3072 with 768 threads: values stay in registers.
extern "C" __global__ void wide_step(
    float* __restrict__ r, const B* __restrict__ w_logit, const B* __restrict__ ret_logit,
    const B* __restrict__ upd, const B* __restrict__ extra,
    const B* __restrict__ r1_logit, const B* __restrict__ r1_norm, B* __restrict__ r1_out,
    const B* __restrict__ r2_logit, const B* __restrict__ r2_norm, B* __restrict__ r2_out,
    int has_write, int n_reads, int T, int H
) {
    int t = blockIdx.x, tid = threadIdx.x;
    if (t >= T) return;
    float4* base = (float4*)(r + (size_t)t * 3 * 3072);
    size_t row = (size_t)t * 768;
    float a[3], b[3], w1[3], w2[3];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        a[c] = has_write ? 1.0f - 0.1f * sigm(-bf16_f(ret_logit[c])) : 1.0f;
        b[c] = has_write ? 2.0f * sigm(bf16_f(w_logit[c])) : 0.0f;
        w1[c] = sigm(bf16_f(r1_logit[c]));
        w2[c] = n_reads >= 2 ? sigm(bf16_f(r2_logit[c])) : 0.0f;
    }
    float z1[4], z2[4], sq1 = 0.0f, sq2 = 0.0f;
    #pragma unroll
    for (int p = 0; p < 1; ++p) {
        int i = tid + p * 768;
        float4 v[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) v[c] = base[c * 768 + i];
        if (has_write) {
            uint2 u2 = ((const uint2*)upd)[row + i], e2 = extra ? ((const uint2*)extra)[row + i] : make_uint2(0, 0);
            const B* up = (const B*)&u2; const B* ep = (const B*)&e2;
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                float* f = &v[c].x;
                #pragma unroll
                for (int j = 0; j < 4; ++j) f[j] = fmaf(b[c], bf16_f(up[j]) + bf16_f(ep[j]), a[c] * f[j]);
                base[c * 768 + i] = v[c];
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x0 = (&v[0].x)[j], x1 = (&v[1].x)[j], x2 = (&v[2].x)[j];
            float p1 = w1[0] * x0 + w1[1] * x1 + w1[2] * x2, p2 = w2[0] * x0 + w2[1] * x1 + w2[2] * x2;
            z1[p * 4 + j] = p1; sq1 += p1 * p1;
            z2[p * 4 + j] = p2; sq2 += p2 * p2;
        }
    }
    __shared__ float2 ws[24];
    sq1 = warp_sum(sq1); sq2 = warp_sum(sq2);
    if ((tid & 31) == 0) ws[tid >> 5] = make_float2(sq1, sq2);
    __syncthreads();
    sq1 = 0.0f; sq2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 24; ++i) { sq1 += ws[i].x; sq2 += ws[i].y; }
    sq1 = rsqrtf(sq1 / 3072.0f + 1e-5f); sq2 = rsqrtf(sq2 / 3072.0f + 1e-5f);
    #pragma unroll
    for (int p = 0; p < 1; ++p) {
        int i = tid + p * 768;
        uint2 n2 = ((const uint2*)r1_norm)[i], o2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) ((B*)&o2)[j] = f_bf16(z1[p * 4 + j] * sq1 * bf16_f(((const B*)&n2)[j]));
        ((uint2*)r1_out)[row + i] = o2;
        if (n_reads >= 2) {
            n2 = ((const uint2*)r2_norm)[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) ((B*)&o2)[j] = f_bf16(z2[p * 4 + j] * sq2 * bf16_f(((const B*)&n2)[j]));
            ((uint2*)r2_out)[row + i] = o2;
        }
    }
}

extern "C" __global__ void clamped_relu2(B* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = f_bf16(relu2_clamped(bf16_f(x[i])));
}
