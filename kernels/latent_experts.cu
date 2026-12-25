// Routed experts that work in a narrower space: the choice of experts, their activation and the sum of what they return.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

typedef __nv_bfloat16 B;
typedef unsigned int uint32_t;

static __device__ __forceinline__ float bf16_f(B x) { return __bfloat162float(x); }
static __device__ __forceinline__ B f_bf16(float x) { return __float2bfloat16_rn(x); }
static __device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float expert_relu2_exact(float x) {
    float xb = bf16_f(f_bf16(x));
    if (!(xb > 0.0f)) return 0.0f;
    float a = bf16_f(f_bf16(16.0f * tanhf(xb * (1.0f / 16.0f))));
    return a * a;
}
static __device__ __forceinline__ float expert_relu2_fast(float x) {
    float xb = bf16_f(f_bf16(x));
    if (!(xb > 0.0f)) return 0.0f;
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(xb * 0.0625f));
    float a = bf16_f(f_bf16(16.0f * t));
    return a * a;
}
static __device__ __forceinline__ uint32_t funnel_extract(uint32_t lo, uint32_t hi, int bo, uint32_t mask) {
    return __funnelshift_r(lo, hi, bo) & mask;
}
static __device__ __forceinline__ void fwht8_reg(float v[8]) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i+2]; v[i] = a0 + b0; v[i+2] = a0 - b0;
        float a1 = v[i+1], b1 = v[i+3]; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) { float a = v[j], b = v[j+4]; v[j] = a + b; v[j+4] = a - b; }
}
static __device__ __forceinline__ void fwht16_reg(float r[16]) {
    #pragma unroll
    for (int i = 0; i < 16; i += 2) { float a = r[i], b = r[i+1]; r[i] = a + b; r[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        float a0 = r[i], b0 = r[i+2]; r[i] = a0 + b0; r[i+2] = a0 - b0;
        float a1 = r[i+1], b1 = r[i+3]; r[i+1] = a1 + b1; r[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float a = r[i+j], b = r[i+j+4]; r[i+j] = a + b; r[i+j+4] = a - b; }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) { float a = r[j], b = r[j+8]; r[j] = a + b; r[j+8] = a - b; }
}
static __device__ __forceinline__ void fwht32_warp_16(float r[16], int lane) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = r[i];
        #pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            float o = __shfl_xor_sync(0xffffffffu, v, h);
            v = (lane & h) ? (o - v) : (v + o);
        }
        r[i] = v;
    }
}
static __device__ __forceinline__ void r15_tile_acc_smem(
    const uint32_t* __restrict__ s_cb,
    const uint32_t* __restrict__ xp,
    uint32_t mw_0, uint32_t mw_1, uint32_t mw_2,
    __half2 &h_r0, __half2 &h_r1
) {
    uint32_t prev = 0u;
    #define SUB_R15(CH_EXPR, S) { \
        uint32_t ch = (CH_EXPR); \
        uint32_t x0 = ch & 7u, x1 = (ch >> 3) & 7u, x2 = (ch >> 6) & 7u, x3 = (ch >> 9) & 7u; \
        uint32_t wa0 = s_cb[((prev & 7u) << 3) | x0]; \
        uint32_t wa1 = s_cb[(x0 << 3) | x1]; \
        uint32_t wa2 = s_cb[(x1 << 3) | x2]; \
        uint32_t wa3 = s_cb[(x2 << 3) | x3]; \
        prev = x3; \
        uint32_t xv0 = __ldg(xp + ((S) << 3)); \
        uint32_t xv1 = __ldg(xp + ((S) << 3) + 4); \
        h_r0 = __hfma2(*reinterpret_cast<const __half2*>(&wa0), *reinterpret_cast<const __half2*>(&xv0), h_r0); \
        h_r0 = __hfma2(*reinterpret_cast<const __half2*>(&wa2), *reinterpret_cast<const __half2*>(&xv1), h_r0); \
        h_r1 = __hfma2(*reinterpret_cast<const __half2*>(&wa1), *reinterpret_cast<const __half2*>(&xv0), h_r1); \
        h_r1 = __hfma2(*reinterpret_cast<const __half2*>(&wa3), *reinterpret_cast<const __half2*>(&xv1), h_r1); \
    }
    SUB_R15(mw_0 & 4095u, 0)
    SUB_R15(funnel_extract(mw_0, mw_1, 12, 4095u), 1)
    SUB_R15(funnel_extract(mw_0, mw_1, 24, 4095u), 2)
    SUB_R15(funnel_extract(mw_1, mw_2, 4, 4095u), 3)
    SUB_R15(funnel_extract(mw_1, mw_2, 16, 4095u), 4)
    SUB_R15(funnel_extract(mw_1, mw_2, 28, 4095u), 5)
    SUB_R15(funnel_extract(mw_2, 0u, 8, 4095u), 6)
    SUB_R15(funnel_extract(mw_2, 0u, 20, 4095u), 7)
    #undef SUB_R15
}
static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
static __device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float s[8];
    int tid = threadIdx.x;
    v = warp_sum(v);
    if ((tid & 31) == 0) s[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float x = (tid < 8) ? s[tid] : 0.0f;
        x = warp_sum(x);
        if (tid == 0) s[0] = x;
    }
    __syncthreads();
    return s[0];
}
static __device__ __forceinline__ void fwht_smem(float* s, int n, int tid, int nt) {
    int half_n = n >> 1;
    for (int len = 1; len < n; len <<= 1) {
        int step = len << 1;
        for (int p = tid; p < half_n; p += nt) {
            int g = p / len;
            int j = p - g * len;
            int i0 = g * step + j;
            int i1 = i0 + len;
            float a = s[i0], b = s[i1];
            s[i0] = a + b; s[i1] = a - b;
        }
        __syncthreads();
    }
}

extern "C" __global__ void choose_experts(
    const B* __restrict__ logits, const float* __restrict__ bias,
    int* __restrict__ ids, float* __restrict__ weights, int T, float routed_scale
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int i = threadIdx.x, lane = i & 31, warp = i >> 5;
    float p = sigm(bf16_f(logits[(size_t)t * 512 + i]));
    float rank = p + bias[i];
    __shared__ float wv[16][10], wp[16][10];
    __shared__ int wi[16][10];
    for (int k = 0; k < 10; ++k) {
        float bv = rank; int bi = i;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, d);
            int oi = __shfl_xor_sync(0xffffffffu, bi, d);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        float bp = __shfl_sync(0xffffffffu, p, bi & 31);
        if (lane == 0) { wv[warp][k] = bv; wp[warp][k] = bp; wi[warp][k] = bi; }
        if (i == bi) rank = -1e38f;
    }
    __syncthreads();
    if (warp == 0) {
        int pos = 0; float prob[10];
        for (int k = 0; k < 10; ++k) {
            float bv = (lane < 16) ? wv[lane][pos] : -1e38f;
            float bp = (lane < 16) ? wp[lane][pos] : 0.0f;
            int bi = (lane < 16) ? wi[lane][pos] : 512, bw = lane;
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, d);
                float op = __shfl_xor_sync(0xffffffffu, bp, d);
                int oi = __shfl_xor_sync(0xffffffffu, bi, d);
                int ow = __shfl_xor_sync(0xffffffffu, bw, d);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bp = op; bi = oi; bw = ow; }
            }
            if (lane == 0) { ids[t * 10 + k] = bi; prob[k] = bp; }
            if (lane == bw) pos++;
        }
        if (lane == 0) {
            float sum = 0.0f;
            for (int k = 0; k < 10; ++k) sum += prob[k];
            float sc = routed_scale / fmaxf(sum, 1.17549435e-38f);
            for (int k = 0; k < 10; ++k) weights[t * 10 + k] = prob[k] * sc;
        }
    }
}

// The activation and the input transform of the experts' second matrix.
// Fast path for b_k == 4096, nt == 256: 8 warps x 32 lanes x 16 regs, bank-conflict-free
// transposed SMEM, 4 __syncthreads() total (vs 24 in naive fwht_smem), vectorized IO.
extern "C" __global__ void expert_input(
    const B* __restrict__ x_in, const float* __restrict__ s1, const float* __restrict__ s2,
    half* __restrict__ x_out, int n_pairs, int K, int b_k
) {
    extern __shared__ float smem[];
    int n_blks = K / b_k;
    int row = blockIdx.x / n_blks;
    int blk = blockIdx.x - row * n_blks;
    if (row >= n_pairs) return;
    int tid = threadIdx.x, nt = blockDim.x, col_base = blk * b_k;
    if (b_k == 4096 && nt == 256) {
        int warp = tid >> 5;
        int lane = tid & 31;
        int local_base = (warp << 9) + (lane << 4);
        int wbase = warp << 9;
        const uint4* xr4 = reinterpret_cast<const uint4*>(x_in + (size_t)row * K + col_base + local_base);
        uint4 v0 = xr4[0], v1 = xr4[1];
        const B* b0 = reinterpret_cast<const B*>(&v0);
        const B* b1 = reinterpret_cast<const B*>(&v1);
        const float4* s1_4 = reinterpret_cast<const float4*>(s1 + local_base);
        float4 p0 = s1_4[0], p1 = s1_4[1], p2 = s1_4[2], p3 = s1_4[3];
        float r[16];
        r[0]  = expert_relu2_fast(bf16_f(b0[0])) * p0.x; r[1]  = expert_relu2_fast(bf16_f(b0[1])) * p0.y;
        r[2]  = expert_relu2_fast(bf16_f(b0[2])) * p0.z; r[3]  = expert_relu2_fast(bf16_f(b0[3])) * p0.w;
        r[4]  = expert_relu2_fast(bf16_f(b0[4])) * p1.x; r[5]  = expert_relu2_fast(bf16_f(b0[5])) * p1.y;
        r[6]  = expert_relu2_fast(bf16_f(b0[6])) * p1.z; r[7]  = expert_relu2_fast(bf16_f(b0[7])) * p1.w;
        r[8]  = expert_relu2_fast(bf16_f(b1[0])) * p2.x; r[9]  = expert_relu2_fast(bf16_f(b1[1])) * p2.y;
        r[10] = expert_relu2_fast(bf16_f(b1[2])) * p2.z; r[11] = expert_relu2_fast(bf16_f(b1[3])) * p2.w;
        r[12] = expert_relu2_fast(bf16_f(b1[4])) * p3.x; r[13] = expert_relu2_fast(bf16_f(b1[5])) * p3.y;
        r[14] = expert_relu2_fast(bf16_f(b1[6])) * p3.z; r[15] = expert_relu2_fast(bf16_f(b1[7])) * p3.w;

        fwht16_reg(r);
        fwht32_warp_16(r, lane);
        #pragma unroll
        for (int i = 0; i < 16; ++i) smem[wbase + (i << 5) + lane] = r[i];
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int col = tid + (pass << 8);
            float v[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) v[w] = smem[(w << 9) + col];
            fwht8_reg(v);
            #pragma unroll
            for (int w = 0; w < 8; ++w) smem[(w << 9) + col] = v[w];
        }
        __syncthreads();

        const float4* s2_4 = reinterpret_cast<const float4*>(s2 + local_base);
        float4 q0 = s2_4[0], q1 = s2_4[1], q2 = s2_4[2], q3 = s2_4[3];
        const float inv_s = 0.015625f;
        r[0]  = smem[wbase + (0  << 5) + lane] * (q0.x * inv_s);
        r[1]  = smem[wbase + (1  << 5) + lane] * (q0.y * inv_s);
        r[2]  = smem[wbase + (2  << 5) + lane] * (q0.z * inv_s);
        r[3]  = smem[wbase + (3  << 5) + lane] * (q0.w * inv_s);
        r[4]  = smem[wbase + (4  << 5) + lane] * (q1.x * inv_s);
        r[5]  = smem[wbase + (5  << 5) + lane] * (q1.y * inv_s);
        r[6]  = smem[wbase + (6  << 5) + lane] * (q1.z * inv_s);
        r[7]  = smem[wbase + (7  << 5) + lane] * (q1.w * inv_s);
        r[8]  = smem[wbase + (8  << 5) + lane] * (q2.x * inv_s);
        r[9]  = smem[wbase + (9  << 5) + lane] * (q2.y * inv_s);
        r[10] = smem[wbase + (10 << 5) + lane] * (q2.z * inv_s);
        r[11] = smem[wbase + (11 << 5) + lane] * (q2.w * inv_s);
        r[12] = smem[wbase + (12 << 5) + lane] * (q3.x * inv_s);
        r[13] = smem[wbase + (13 << 5) + lane] * (q3.y * inv_s);
        r[14] = smem[wbase + (14 << 5) + lane] * (q3.z * inv_s);
        r[15] = smem[wbase + (15 << 5) + lane] * (q3.w * inv_s);

        fwht16_reg(r);
        fwht32_warp_16(r, lane);
        #pragma unroll
        for (int i = 0; i < 16; ++i) smem[wbase + (i << 5) + lane] = r[i];
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int col = tid + (pass << 8);
            float v[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) v[w] = smem[(w << 9) + col];
            fwht8_reg(v);
            #pragma unroll
            for (int w = 0; w < 8; ++w) smem[(w << 9) + col] = v[w];
        }
        __syncthreads();

        uint4 o0, o1;
        half2* h0 = reinterpret_cast<half2*>(&o0);
        half2* h1 = reinterpret_cast<half2*>(&o1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            h0[i] = __floats2half2_rn(smem[wbase + ((2 * i) << 5) + lane] * inv_s,
                                      smem[wbase + ((2 * i + 1) << 5) + lane] * inv_s);
            h1[i] = __floats2half2_rn(smem[wbase + ((8 + 2 * i) << 5) + lane] * inv_s,
                                      smem[wbase + ((8 + 2 * i + 1) << 5) + lane] * inv_s);
        }
        uint4* out4 = reinterpret_cast<uint4*>(x_out + (size_t)row * K + col_base + local_base);
        out4[0] = o0;
        out4[1] = o1;
        return;
    }
    float inv_sqrt = rsqrtf((float)b_k);
    const B* xr = x_in + (size_t)row * K + col_base;
    for (int i = tid; i < b_k; i += nt) smem[i] = expert_relu2_exact(bf16_f(xr[i])) * s1[i];
    __syncthreads();
    fwht_smem(smem, b_k, tid, nt);
    for (int i = tid; i < b_k; i += nt) smem[i] = smem[i] * inv_sqrt * s2[i];
    __syncthreads();
    fwht_smem(smem, b_k, tid, nt);
    for (int i = tid; i < b_k; i += nt) x_out[(size_t)row * K + col_base + i] = __float2half(smem[i] * inv_sqrt);
}

extern "C" __global__ void expert_input_i8(
    const B* __restrict__ x_in, const float* __restrict__ s1, const float* __restrict__ s2,
    signed char* __restrict__ x_out, float* __restrict__ x_scale, int n_pairs, int K, int b_k
) {
    extern __shared__ float smem[];
    __shared__ float s_wmax[8];
    int row = blockIdx.x;
    if (row >= n_pairs) return;
    int tid = threadIdx.x, nt = blockDim.x;
    if (K == 4096 && b_k == 4096 && nt == 256) {
        int warp = tid >> 5;
        int lane = tid & 31;
        int local_base = (warp << 9) + (lane << 4);
        int wbase = warp << 9;
        const uint4* xr4 = reinterpret_cast<const uint4*>(x_in + (size_t)row * K + local_base);
        uint4 v0 = xr4[0], v1 = xr4[1];
        const B* b0 = reinterpret_cast<const B*>(&v0);
        const B* b1 = reinterpret_cast<const B*>(&v1);
        const float4* s1_4 = reinterpret_cast<const float4*>(s1 + local_base);
        float4 p0 = s1_4[0], p1 = s1_4[1], p2 = s1_4[2], p3 = s1_4[3];
        float r[16];
        r[0]  = expert_relu2_fast(bf16_f(b0[0])) * p0.x; r[1]  = expert_relu2_fast(bf16_f(b0[1])) * p0.y;
        r[2]  = expert_relu2_fast(bf16_f(b0[2])) * p0.z; r[3]  = expert_relu2_fast(bf16_f(b0[3])) * p0.w;
        r[4]  = expert_relu2_fast(bf16_f(b0[4])) * p1.x; r[5]  = expert_relu2_fast(bf16_f(b0[5])) * p1.y;
        r[6]  = expert_relu2_fast(bf16_f(b0[6])) * p1.z; r[7]  = expert_relu2_fast(bf16_f(b0[7])) * p1.w;
        r[8]  = expert_relu2_fast(bf16_f(b1[0])) * p2.x; r[9]  = expert_relu2_fast(bf16_f(b1[1])) * p2.y;
        r[10] = expert_relu2_fast(bf16_f(b1[2])) * p2.z; r[11] = expert_relu2_fast(bf16_f(b1[3])) * p2.w;
        r[12] = expert_relu2_fast(bf16_f(b1[4])) * p3.x; r[13] = expert_relu2_fast(bf16_f(b1[5])) * p3.y;
        r[14] = expert_relu2_fast(bf16_f(b1[6])) * p3.z; r[15] = expert_relu2_fast(bf16_f(b1[7])) * p3.w;

        fwht16_reg(r);
        fwht32_warp_16(r, lane);
        #pragma unroll
        for (int i = 0; i < 16; ++i) smem[wbase + (i << 5) + lane] = r[i];
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int col = tid + (pass << 8);
            float v[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) v[w] = smem[(w << 9) + col];
            fwht8_reg(v);
            #pragma unroll
            for (int w = 0; w < 8; ++w) smem[(w << 9) + col] = v[w];
        }
        __syncthreads();

        const float4* s2_4 = reinterpret_cast<const float4*>(s2 + local_base);
        float4 q0 = s2_4[0], q1 = s2_4[1], q2 = s2_4[2], q3 = s2_4[3];
        const float inv_s = 0.015625f;
        r[0]  = smem[wbase + (0  << 5) + lane] * (q0.x * inv_s);
        r[1]  = smem[wbase + (1  << 5) + lane] * (q0.y * inv_s);
        r[2]  = smem[wbase + (2  << 5) + lane] * (q0.z * inv_s);
        r[3]  = smem[wbase + (3  << 5) + lane] * (q0.w * inv_s);
        r[4]  = smem[wbase + (4  << 5) + lane] * (q1.x * inv_s);
        r[5]  = smem[wbase + (5  << 5) + lane] * (q1.y * inv_s);
        r[6]  = smem[wbase + (6  << 5) + lane] * (q1.z * inv_s);
        r[7]  = smem[wbase + (7  << 5) + lane] * (q1.w * inv_s);
        r[8]  = smem[wbase + (8  << 5) + lane] * (q2.x * inv_s);
        r[9]  = smem[wbase + (9  << 5) + lane] * (q2.y * inv_s);
        r[10] = smem[wbase + (10 << 5) + lane] * (q2.z * inv_s);
        r[11] = smem[wbase + (11 << 5) + lane] * (q2.w * inv_s);
        r[12] = smem[wbase + (12 << 5) + lane] * (q3.x * inv_s);
        r[13] = smem[wbase + (13 << 5) + lane] * (q3.y * inv_s);
        r[14] = smem[wbase + (14 << 5) + lane] * (q3.z * inv_s);
        r[15] = smem[wbase + (15 << 5) + lane] * (q3.w * inv_s);

        fwht16_reg(r);
        fwht32_warp_16(r, lane);
        #pragma unroll
        for (int i = 0; i < 16; ++i) smem[wbase + (i << 5) + lane] = r[i];
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int col = tid + (pass << 8);
            float v[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) v[w] = smem[(w << 9) + col];
            fwht8_reg(v);
            #pragma unroll
            for (int w = 0; w < 8; ++w) smem[(w << 9) + col] = v[w];
        }
        __syncthreads();

        float vals[16];
        float lmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = smem[wbase + (i << 5) + lane] * inv_s;
            lmax = fmaxf(lmax, fabsf(vals[i]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
        if (lane == 0) s_wmax[warp] = lmax;
        __syncthreads();
        float rmax = s_wmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) rmax = fmaxf(rmax, s_wmax[w]);
        float sc = fmaxf(rmax * (1.0f / 127.0f), 1e-12f);
        if (tid == 0) x_scale[row] = sc;
        float inv_sc = 1.0f / sc;

        uint4 out_v;
        signed char* ob = reinterpret_cast<signed char*>(&out_v);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int q = __float2int_rn(vals[i] * inv_sc);
            ob[i] = (signed char)(q < -127 ? -127 : (q > 127 ? 127 : q));
        }
        *reinterpret_cast<uint4*>(x_out + (size_t)row * K + local_base) = out_v;
        return;
    }
    // Generic fallback for K != 4096 or b_k != 4096
    float inv_sqrt = rsqrtf((float)b_k);
    const B* xr = x_in + (size_t)row * K;
    float lmax = 0.0f;
    for (int i = tid; i < b_k; i += nt) smem[i] = expert_relu2_exact(bf16_f(xr[i])) * s1[i];
    __syncthreads();
    fwht_smem(smem, b_k, tid, nt);
    for (int i = tid; i < b_k; i += nt) smem[i] *= s2[i] * inv_sqrt;
    __syncthreads();
    fwht_smem(smem, b_k, tid, nt);
    for (int i = tid; i < b_k; i += nt) {
        float v = smem[i] * inv_sqrt;
        smem[i] = v;
        lmax = fmaxf(lmax, fabsf(v));
    }
    int warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    if (lane == 0) s_wmax[warp] = lmax;
    __syncthreads();
    float rmax = s_wmax[0];
    int nw = nt >> 5;
    for (int w = 1; w < nw; ++w) rmax = fmaxf(rmax, s_wmax[w]);
    float sc = fmaxf(rmax * (1.0f / 127.0f), 1e-12f);
    if (tid == 0) x_scale[row] = sc;
    float inv_sc = 1.0f / sc;
    for (int i = tid; i < b_k; i += nt) {
        int q = __float2int_rn(smem[i] * inv_sc);
        x_out[(size_t)row * K + i] = (signed char)(q < -127 ? -127 : (q > 127 ? 127 : q));
    }
}

// Wave-aware Split-K 1.5 bpw routed MoE w2 with kt+1 software prefetch, FP32 per-kt
// accumulation. Every split of every pair fills its own row of Z_f32, scaled and weighted; summed_norm adds them.
extern "C" __global__ void expert_sum_r15(
    const uint32_t* __restrict__ W_packed,
    const uint32_t* __restrict__ cb_u32,
    const float* __restrict__ row_scale,
    const uint32_t* __restrict__ X_h2,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_wts,
    float* __restrict__ Z_f32,
    int n_pairs, int N, int K, int k_splits
) {
    __shared__ uint32_t s_cb[64];
    int tid = threadIdx.x;
    if (tid < 64) s_cb[tid] = cb_u32[tid];
    __syncthreads();

    int n_m32 = (N + 31) >> 5;
    int n_m_blks = (n_m32 + 3) >> 2;
    int bid = blockIdx.x;
    int total_m_ks = n_m_blks * k_splits;
    int p = bid / total_m_ks;
    int rem = bid - p * total_m_ks;
    int m_blk = rem / k_splits;
    int ks = rem - m_blk * k_splits;
    if (p >= n_pairs) return;

    int wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid_g = lane & 3;
    int m32 = (m_blk << 2) + wid;
    if (m32 >= n_m32) return;
    int m0 = m32 << 5;
    int e = expert_ids[p];
    int n_k128 = K >> 7;
    int K_h2 = K >> 1;
    int k0 = (ks * n_k128) / k_splits;
    int k1 = ((ks + 1) * n_k128) / k_splits;
    const uint32_t* x_row = X_h2 + (size_t)p * (size_t)K_h2;
    size_t expert_stride = (size_t)n_m32 * (size_t)n_k128 * 192u;
    const uint32_t* w_base = W_packed + (size_t)e * expert_stride + (size_t)m32 * (size_t)n_k128 * 192u + lane;

    float acc0_0 = 0.0f, acc1_0 = 0.0f, acc0_1 = 0.0f, acc1_1 = 0.0f;
    uint32_t m0w0 = 0u, m0w1 = 0u, m0w2 = 0u, m1w0 = 0u, m1w1 = 0u, m1w2 = 0u;
    if (k0 < k1) {
        const uint32_t* wp = w_base + (size_t)k0 * 192u;
        m0w0 = __ldg(wp + 0);  m0w1 = __ldg(wp + 32);  m0w2 = __ldg(wp + 64);
        m1w0 = __ldg(wp + 96); m1w1 = __ldg(wp + 128); m1w2 = __ldg(wp + 160);
    }
    for (int kt = k0; kt < k1; ++kt) {
        uint32_t n0w0 = 0u, n0w1 = 0u, n0w2 = 0u, n1w0 = 0u, n1w1 = 0u, n1w2 = 0u;
        if (kt + 1 < k1) {
            const uint32_t* wp_n = w_base + (size_t)(kt + 1) * 192u;
            n0w0 = __ldg(wp_n + 0);  n0w1 = __ldg(wp_n + 32);  n0w2 = __ldg(wp_n + 64);
            n1w0 = __ldg(wp_n + 96); n1w1 = __ldg(wp_n + 128); n1w2 = __ldg(wp_n + 160);
        }
        const uint32_t* xp = x_row + (kt << 6) + tid_g;
        __half2 h0_0 = __float2half2_rn(0.0f), h1_0 = __float2half2_rn(0.0f);
        __half2 h0_1 = __float2half2_rn(0.0f), h1_1 = __float2half2_rn(0.0f);
        r15_tile_acc_smem(s_cb, xp, m0w0, m0w1, m0w2, h0_0, h1_0);
        r15_tile_acc_smem(s_cb, xp, m1w0, m1w1, m1w2, h0_1, h1_1);
        float2 f0 = __half22float2(h0_0), f1 = __half22float2(h1_0);
        float2 g0 = __half22float2(h0_1), g1 = __half22float2(h1_1);
        acc0_0 += f0.x + f0.y; acc1_0 += f1.x + f1.y;
        acc0_1 += g0.x + g0.y; acc1_1 += g1.x + g1.y;
        m0w0 = n0w0; m0w1 = n0w1; m0w2 = n0w2;
        m1w0 = n1w0; m1w1 = n1w1; m1w2 = n1w2;
    }
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        acc0_0 += __shfl_xor_sync(0xffffffffu, acc0_0, off);
        acc1_0 += __shfl_xor_sync(0xffffffffu, acc1_0, off);
        acc0_1 += __shfl_xor_sync(0xffffffffu, acc0_1, off);
        acc1_1 += __shfl_xor_sync(0xffffffffu, acc1_1, off);
    }
    if (tid_g == 0) {
        const float* rs = row_scale + (size_t)e * N;
        float w = expert_wts[p];
        float* z = Z_f32 + (size_t)(p * k_splits + ks) * N;
        int r0 = m0 + gid, r1 = r0 + 8;
        int r2 = m0 + 16 + gid, r3 = r2 + 8;
        if (r0 < N) z[r0] = acc0_0 * (rs[r0] * w);
        if (r1 < N) z[r1] = acc1_0 * (rs[r1] * w);
        if (r2 < N) z[r2] = acc0_1 * (rs[r2] * w);
        if (r3 < N) z[r3] = acc1_1 * (rs[r3] * w);
    }
}

// Adds the rows of expert_sum_r15 in their order and normalizes the sum.
extern "C" __global__ void summed_norm(
    float* __restrict__ z_f32, const B* __restrict__ norm, B* __restrict__ y, int latent, int parts
) {
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < latent; i += 256) {
        float z = z_f32[i];
        for (int p = 1; p < parts; ++p) z += z_f32[(size_t)p * latent + i];
        z_f32[i] = z;
        sq += z * z;
    }
    float inv = rsqrtf(block_sum_256(sq) / (float)latent + 1e-5f);
    for (int i = tid; i < latent; i += 256) {
        float z = z_f32[i];
        y[i] = f_bf16(z * inv * bf16_f(norm[i]));
    }
}

extern "C" __global__ void weighted_sum_norm(
    const B* __restrict__ products, const float* __restrict__ weights,
    const B* __restrict__ norm, B* __restrict__ y, int T, int top_k, int latent
) {
    int t = blockIdx.x, tid = threadIdx.x;
    if (t >= T) return;
    float sq = 0.0f;
    for (int i = tid; i < latent; i += 256) {
        float z = 0.0f;
        for (int k = 0; k < top_k; ++k) z += weights[t * top_k + k] * bf16_f(products[(size_t)(t * top_k + k) * latent + i]);
        sq += z * z;
    }
    float inv = rsqrtf(block_sum_256(sq) / (float)latent + 1e-5f);
    for (int i = tid; i < latent; i += 256) {
        float z = 0.0f;
        for (int k = 0; k < top_k; ++k) z += weights[t * top_k + k] * bf16_f(products[(size_t)(t * top_k + k) * latent + i]);
        y[(size_t)t * latent + i] = f_bf16(z * inv * bf16_f(norm[i]));
    }
}
