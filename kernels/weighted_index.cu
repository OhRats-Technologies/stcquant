// Sparse attention whose index scores every key for four query heads and adds the scores with weights.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

typedef __nv_bfloat16 B;

static __device__ __forceinline__ float bf16_f(B x) { return __bfloat162float(x); }
static __device__ __forceinline__ B f_bf16(float x) { return __float2bfloat16_rn(x); }
static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ void mma_bf16_f32(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned bf16_pair(float x, float y) {
    B p[2] = {f_bf16(x), f_bf16(y)};
    return *(unsigned*)p;
}

// Keep the index keys of T tokens, one row of 128 per position.
extern "C" __global__ void index_store(const B* __restrict__ k, const int* __restrict__ first, B* __restrict__ keys) {
    keys[(size_t)(*first + (int)blockIdx.x) * 128 + threadIdx.x] = k[(size_t)blockIdx.x * 128 + threadIdx.x];
}

// One query against the index keys 0..pos.
extern "C" __global__ void index_score(
    const B* __restrict__ q, const B* __restrict__ w, const B* __restrict__ keys,
    const int* __restrict__ pos_buf, float* __restrict__ scores, int top_k, float scale
) {
    int n = pos_buf[0] + 1, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (n <= top_k) return;
    float qv[4][4], wv[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        wv[h] = bf16_f(w[h]) * scale;
        #pragma unroll
        for (int i = 0; i < 4; ++i) qv[h][i] = bf16_f(q[h * 128 + lane * 4 + i]);
    }
    int nw = blockDim.x >> 5;
    for (int p = blockIdx.x * nw + warp; p < n; p += gridDim.x * nw) {
        const B* kr = keys + (size_t)p * 128 + lane * 4;
        float kv[4], s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = bf16_f(kr[i]);
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) d += qv[h][i] * kv[i];
            s += wv[h] * fmaxf(warp_sum(d), 0.0f);
        }
        if (lane == 0) scores[p] = s;
    }
}

// One query, 16 heads sharing one key/value head, over the selected positions. Grid (parts, 16):
// each block reduces every parts-th row to FP32 [max, weight sum, 256 sums]; attend_merge joins them.
extern "C" __global__ void attend_step(
    const B* __restrict__ q, const B* __restrict__ keys, const B* __restrict__ values, const int* __restrict__ sel,
    const int* __restrict__ pos_buf, float* __restrict__ part, int top_k
) {
    int h = blockIdx.y, np = gridDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int n = pos_buf[0] + 1;
    if (n > top_k) n = top_k;
    uint4 qb = *(const uint4*)(q + h * 256 + lane * 8);
    float m = -1e38f, l = 0.0f, acc[8] = {0,0,0,0,0,0,0,0};
    for (int s = blockIdx.x * 32 + warp; s < n; s += 64 * np) {
        bool two = s + 32 * np < n;
        size_t a = (size_t)sel[s] * 256 + lane * 8, b = two ? (size_t)sel[s + 32 * np] * 256 + lane * 8 : a;
        uint4 ka = *(const uint4*)(keys + a), kb = *(const uint4*)(keys + b);
        uint4 va = *(const uint4*)(values + a), vb = *(const uint4*)(values + b);
        float da = 0.0f, db = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float qf = bf16_f(((const B*)&qb)[i]);
            da = fmaf(qf, bf16_f(((const B*)&ka)[i]), da);
            db = fmaf(qf, bf16_f(((const B*)&kb)[i]), db);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            da += __shfl_xor_sync(0xffffffffu, da, o);
            db += __shfl_xor_sync(0xffffffffu, db, o);
        }
        da *= 0.0625f; db = two ? db * 0.0625f : -1e38f;
        float nm = fmaxf(m, fmaxf(da, db)), alpha = expf(m - nm), wa = expf(da - nm), wb = expf(db - nm);
        l = l * alpha + wa + wb;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            acc[i] = acc[i] * alpha + wa * bf16_f(((const B*)&va)[i]) + wb * bf16_f(((const B*)&vb)[i]);
        m = nm;
    }
    __shared__ float sm[32], sl[32], sacc[32][256];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sacc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    if (tid >= 256) return;
    float gm = sm[0], den = 0.0f, num = 0.0f;
    for (int x = 1; x < 32; ++x) gm = fmaxf(gm, sm[x]);
    for (int x = 0; x < 32; ++x) {
        float a = expf(sm[x] - gm);
        den += sl[x] * a; num += sacc[x][tid] * a;
    }
    part += (size_t)(h * np + blockIdx.x) * 258;
    if (tid == 0) { part[0] = gm; part[1] = den; }
    part[2 + tid] = num;
}

extern "C" __global__ void attend_merge(const float* __restrict__ part, B* __restrict__ out, int np) {
    int h = blockIdx.x, tid = threadIdx.x;
    part += (size_t)h * np * 258;
    float gm = -1e38f, den = 0.0f, num = 0.0f;
    for (int x = 0; x < np; ++x) gm = fmaxf(gm, part[x * 258]);
    for (int x = 0; x < np; ++x) {
        float a = expf(part[x * 258] - gm);
        den += part[x * 258 + 1] * a; num += part[x * 258 + 2 + tid] * a;
    }
    out[h * 256 + tid] = f_bf16(num / fmaxf(den, 1e-38f));
}

// Prefill form of attend_step: block t attends row t of `sel`, reading the cache in place.
// Each warp takes 16 selected rows at a time. Dimensions are permuted so that every load is 16 bytes:
// lane group c = lane & 3 owns key dimensions [64c, 64c + 64), g = lane >> 2 owns value dimensions [32g, 32g + 32).
extern "C" __global__ void attend_prompt(
    const B* __restrict__ q, const B* __restrict__ keys, const B* __restrict__ values, const int* __restrict__ sel, B* __restrict__ out,
    int top_k
) {
    int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c = lane & 3, g = lane >> 2;
    __shared__ uint4 sq[512];
    __shared__ float sm[8][16], sl[8][16];
    __shared__ float so[4096];
    sq[tid] = ((const uint4*)(q + (size_t)t * 4096))[tid];
    sq[tid + 256] = ((const uint4*)(q + (size_t)t * 4096))[tid + 256];
    __syncthreads();
    const int* st = sel + (size_t)t * top_k;
    float acc[32][4];
    #pragma unroll
    for (int j = 0; j < 32; ++j) { acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f; }
    float m0 = -1e38f, m1 = -1e38f, l0 = 0.0f, l1 = 0.0f;
    for (int s0 = warp * 16; s0 < top_k; s0 += 128) {
        float p[2][4];
        const B* ka = keys + (size_t)st[s0 + g] * 256 + c * 64;
        const B* kb = keys + (size_t)st[s0 + 8 + g] * 256 + c * 64;
        uint4 ra[8], rb[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { ra[j] = ((const uint4*)ka)[j]; rb[j] = ((const uint4*)kb)[j]; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) p[0][i] = p[1][i] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint4 qa = sq[g * 32 + c * 8 + j], qb = sq[(g + 8) * 32 + c * 8 + j];
            mma_bf16_f32(p[0], qa.x, qb.x, qa.y, qb.y, ra[j].x, ra[j].y);
            mma_bf16_f32(p[0], qa.z, qb.z, qa.w, qb.w, ra[j].z, ra[j].w);
            mma_bf16_f32(p[1], qa.x, qb.x, qa.y, qb.y, rb[j].x, rb[j].y);
            mma_bf16_f32(p[1], qa.z, qb.z, qa.w, qb.w, rb[j].z, rb[j].w);
        }
        float n0 = m0, n1 = m1;
        #pragma unroll
        for (int x = 0; x < 2; ++x) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) p[x][i] *= 0.0625f;
            n0 = fmaxf(n0, fmaxf(p[x][0], p[x][1])); n1 = fmaxf(n1, fmaxf(p[x][2], p[x][3]));
        }
        #pragma unroll
        for (int o = 1; o < 4; o <<= 1) { n0 = fmaxf(n0, __shfl_xor_sync(~0u, n0, o)); n1 = fmaxf(n1, __shfl_xor_sync(~0u, n1, o)); }
        float a0 = expf(m0 - n0), a1 = expf(m1 - n1);
        m0 = n0; m1 = n1; l0 *= a0; l1 *= a1;
        #pragma unroll
        for (int j = 0; j < 32; ++j) { acc[j][0] *= a0; acc[j][1] *= a0; acc[j][2] *= a1; acc[j][3] *= a1; }
        #pragma unroll
        for (int x = 0; x < 2; ++x) {
            p[x][0] = expf(p[x][0] - n0); p[x][1] = expf(p[x][1] - n0);
            p[x][2] = expf(p[x][2] - n1); p[x][3] = expf(p[x][3] - n1);
            l0 += p[x][0] + p[x][1]; l1 += p[x][2] + p[x][3];
        }
        unsigned pa0 = bf16_pair(p[0][0], p[0][1]), pa1 = bf16_pair(p[0][2], p[0][3]);
        unsigned pa2 = bf16_pair(p[1][0], p[1][1]), pa3 = bf16_pair(p[1][2], p[1][3]);
        const uint4* v0 = (const uint4*)(values + (size_t)st[s0 + 2 * c] * 256 + g * 32);
        const uint4* v1 = (const uint4*)(values + (size_t)st[s0 + 2 * c + 1] * 256 + g * 32);
        const uint4* v2 = (const uint4*)(values + (size_t)st[s0 + 2 * c + 8] * 256 + g * 32);
        const uint4* v3 = (const uint4*)(values + (size_t)st[s0 + 2 * c + 9] * 256 + g * 32);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 x0 = v0[j], x1 = v1[j], x2 = v2[j], x3 = v3[j];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                unsigned y0 = (&x0.x)[w], y1 = (&x1.x)[w], y2 = (&x2.x)[w], y3 = (&x3.x)[w];
                mma_bf16_f32(acc[j * 8 + w * 2], pa0, pa1, pa2, pa3, (y0 & 0xffffu) | (y1 << 16), (y2 & 0xffffu) | (y3 << 16));
                mma_bf16_f32(acc[j * 8 + w * 2 + 1], pa0, pa1, pa2, pa3, (y0 >> 16) | (y1 & 0xffff0000u), (y2 >> 16) | (y3 & 0xffff0000u));
            }
        }
    }
    #pragma unroll
    for (int o = 1; o < 4; o <<= 1) { l0 += __shfl_xor_sync(~0u, l0, o); l1 += __shfl_xor_sync(~0u, l1, o); }
    if (c == 0) { sm[warp][g] = m0; sm[warp][g + 8] = m1; sl[warp][g] = l0; sl[warp][g + 8] = l1; }
    for (int i = tid; i < 4096; i += 256) so[i] = 0.0f;
    __syncthreads();
    float g0 = -1e38f, g1 = -1e38f, d0 = 0.0f, d1 = 0.0f;
    for (int x = 0; x < 8; ++x) { g0 = fmaxf(g0, sm[x][g]); g1 = fmaxf(g1, sm[x][g + 8]); }
    for (int x = 0; x < 8; ++x) { d0 += sl[x][g] * expf(sm[x][g] - g0); d1 += sl[x][g + 8] * expf(sm[x][g + 8] - g1); }
    float r0 = expf(m0 - g0) / d0, r1 = expf(m1 - g1) / d1;
    for (int x = 0; x < 8; ++x) {
        if (x == warp) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                so[g * 256 + (2 * c) * 32 + j] += acc[j][0] * r0;
                so[g * 256 + (2 * c + 1) * 32 + j] += acc[j][1] * r0;
                so[(g + 8) * 256 + (2 * c) * 32 + j] += acc[j][2] * r1;
                so[(g + 8) * 256 + (2 * c + 1) * 32 + j] += acc[j][3] * r1;
            }
        }
        __syncthreads();
    }
    for (int i = tid; i < 4096; i += 256) out[(size_t)t * 4096 + i] = f_bf16(so[i]);
}
