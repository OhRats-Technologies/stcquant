#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Single-query GQA decode attention over a static KV cache, split over the KV axis.
//
// Partial kernel: block (c, kh) covers slots [c*CH, (c+1)*CH) for the G query heads of
// KV head kh. Masked slots are skipped (a boolean mask, as SDPA's). It writes the chunk
// max M, the shifted partition function L and the shifted numerator O (fp32).
// Merge kernel: one block per query head combines the chunks with exp(M_c - M_max)
// (STCQuant.DecodeFusion `split_attention_shift`), rounds to bf16 as SDPA's output, and
// applies the output gate as the reference does: bf16(o * bf16(sigmoid(gate))).
// Reduction order differs from the reference kernel, so results agree to fp32 rounding,
// not bitwise. Head dim D = 256, G = 8 query heads per KV head, 8 warps per block.

constexpr int D = 256;
constexpr int G = 8;
constexpr int CH = 64;
constexpr int WARPS = 8;
constexpr int DL = D / 32;   // dims per lane

__global__ void attn_partial_kernel(const __nv_bfloat16* __restrict__ Q,   // (HQ, D)
                                    const __nv_bfloat16* __restrict__ Kc,  // (HKV, Lmax, D)
                                    const __nv_bfloat16* __restrict__ Vc,
                                    const bool* __restrict__ mask,         // (Lmax)
                                    float* __restrict__ Om,                // (NC, HQ, D)
                                    float* __restrict__ Mx,                // (NC, HQ)
                                    float* __restrict__ Lx,
                                    int Lmax, float scale) {
    const int c = blockIdx.x, kh = blockIdx.y, HQ = gridDim.y * G;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __shared__ float s_m[WARPS][G], s_l[WARPS][G];
    __shared__ float s_o[G][D];
    float q[G][DL], acc[G][DL], m[G], l[G];
    #pragma unroll
    for (int h = 0; h < G; ++h) {
        const uint4 u = *(const uint4*)(Q + (size_t)(kh * G + h) * D + lane * DL);
        const __nv_bfloat16* qb = (const __nv_bfloat16*)&u;
        #pragma unroll
        for (int j = 0; j < DL; ++j) { q[h][j] = __bfloat162float(qb[j]); acc[h][j] = 0.f; }
        m[h] = -INFINITY; l[h] = 0.f;
    }
    const int end = min((c + 1) * CH, Lmax);
    for (int p = c * CH + w; p < end; p += WARPS) {
        if (!mask[p]) continue;
        const size_t off = ((size_t)kh * Lmax + p) * D + lane * DL;
        const uint4 ku = *(const uint4*)(Kc + off);
        const uint4 vu = *(const uint4*)(Vc + off);
        const __nv_bfloat16* kb = (const __nv_bfloat16*)&ku;
        const __nv_bfloat16* vb = (const __nv_bfloat16*)&vu;
        float kf[DL], vf[DL];
        #pragma unroll
        for (int j = 0; j < DL; ++j) { kf[j] = __bfloat162float(kb[j]); vf[j] = __bfloat162float(vb[j]); }
        #pragma unroll
        for (int h = 0; h < G; ++h) {
            float s = 0.f;
            #pragma unroll
            for (int j = 0; j < DL; ++j) s = fmaf(q[h][j], kf[j], s);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            s *= scale;
            const float mn = fmaxf(m[h], s);
            const float a = expf(m[h] - mn), e = expf(s - mn);
            l[h] = l[h] * a + e;
            #pragma unroll
            for (int j = 0; j < DL; ++j) acc[h][j] = fmaf(acc[h][j], a, e * vf[j]);
            m[h] = mn;
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < G; ++h) { s_m[w][h] = m[h]; s_l[w][h] = l[h]; }
    }
    for (int i = threadIdx.x; i < G * D; i += blockDim.x) (&s_o[0][0])[i] = 0.f;
    __syncthreads();
    float M[G];
    #pragma unroll
    for (int h = 0; h < G; ++h) {
        M[h] = -INFINITY;
        #pragma unroll
        for (int v = 0; v < WARPS; ++v) M[h] = fmaxf(M[h], s_m[v][h]);
    }
    for (int v = 0; v < WARPS; ++v) {          // fixed order: deterministic
        if (w == v) {
            #pragma unroll
            for (int h = 0; h < G; ++h) {
                const float a = m[h] == -INFINITY ? 0.f : expf(m[h] - M[h]);
                #pragma unroll
                for (int j = 0; j < DL; ++j) s_o[h][lane * DL + j] += acc[h][j] * a;
            }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < G * D; i += blockDim.x) {
        const int h = i / D, d = i % D;
        Om[((size_t)c * HQ + kh * G + h) * D + d] = s_o[h][d];
    }
    if (threadIdx.x < G) {
        const int h = threadIdx.x;
        float L = 0.f;
        for (int v = 0; v < WARPS; ++v)
            if (s_m[v][h] != -INFINITY) L += s_l[v][h] * expf(s_m[v][h] - M[h]);
        Mx[(size_t)c * HQ + kh * G + h] = M[h];
        Lx[(size_t)c * HQ + kh * G + h] = L;
    }
}

__global__ void attn_merge_gate_kernel(const float* __restrict__ Om, const float* __restrict__ Mx,
                                       const float* __restrict__ Lx,
                                       const __nv_bfloat16* __restrict__ gate, int gate_stride,
                                       __nv_bfloat16* __restrict__ out, int NC) {
    const int h = blockIdx.x, d = threadIdx.x, HQ = gridDim.x;
    float Mg = -INFINITY;
    for (int c = 0; c < NC; ++c)
        if (Lx[c * HQ + h] > 0.f) Mg = fmaxf(Mg, Mx[c * HQ + h]);
    float num = 0.f, den = 0.f;
    for (int c = 0; c < NC; ++c) {
        const float L = Lx[c * HQ + h];
        if (L > 0.f) {
            const float a = expf(Mx[c * HQ + h] - Mg);
            num = fmaf(a, Om[((size_t)c * HQ + h) * D + d], num);
            den = fmaf(a, L, den);
        }
    }
    const float o = __bfloat162float(__float2bfloat16(num / den));
    const float gv = __bfloat162float(gate[(size_t)h * gate_stride + d]);
    const float sg = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gv))));
    out[(size_t)h * D + d] = __float2bfloat16(o * sg);
}

extern "C" void launch_attn_decode(const void* Q, const void* K, const void* V, const void* mask,
                                   void* Om, void* Mx, void* Lx, const void* gate,
                                   int gate_stride, void* out, int HKV, int Lmax, float scale,
                                   cudaStream_t stream) {
    const int NC = (Lmax + CH - 1) / CH;
    attn_partial_kernel<<<dim3(NC, HKV), WARPS * 32, 0, stream>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
        (const bool*)mask, (float*)Om, (float*)Mx, (float*)Lx, Lmax, scale);
    attn_merge_gate_kernel<<<HKV * G, D, 0, stream>>>(
        (const float*)Om, (const float*)Mx, (const float*)Lx, (const __nv_bfloat16*)gate,
        gate_stride, (__nv_bfloat16*)out, NC);
}

extern "C" int attn_decode_chunk() { return CH; }
