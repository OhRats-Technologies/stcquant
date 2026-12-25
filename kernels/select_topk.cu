// Water: exact selection of the k best scores of each query of sparse attention (water/kv/select_topk.py).
#include <cuda_bf16.h>

__device__ __forceinline__ unsigned topk_key(float s) {
    unsigned u = __float_as_uint(s + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Highest bin b of hist[0, nb) whose suffix count reaches `need`, and what is still needed inside it.
__device__ __forceinline__ void topk_find_bin(
    const unsigned* hist, unsigned* coarse, int nb, unsigned need, unsigned* out_bin, unsigned* out_need, int tid
) {
    int w = tid >> 5;
    if (w < (nb >> 5)) {
        unsigned c = hist[tid];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if ((tid & 31) == 0) coarse[w] = c;
    }
    __syncthreads();
    if (tid == 0) {
        int g = (nb >> 5) - 1;
        while (g > 0 && coarse[g] < need) { need -= coarse[g]; --g; }
        int b = g * 32 + 31;
        while (b > g * 32 && hist[b] < need) { need -= hist[b]; --b; }
        *out_bin = b; *out_need = need;
    }
    __syncthreads();
}

// Exact top-k positions of row t (candidates 0 to (pos + t + 1) / group - 1) in ascending order, one block a row.
// A linear histogram isolates the bin of the k-th score; radix passes over that bin find it.
extern "C" __global__ void select_topk(
    const float* __restrict__ scores, const int* __restrict__ pos_buf,
    int* __restrict__ out, int stride, int top_k, int group
) {
    int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nt = blockDim.x;
    int n = (pos_buf[0] + t + 1) / group;
    out += (size_t)t * top_k;
    if (n <= top_k) {
        for (int i = tid; i < n; i += nt) out[i] = i;
        return;
    }
    const float4* row = (const float4*)(scores + (size_t)t * stride);
    __shared__ unsigned hist[1024], coarse[32];
    __shared__ float slo[32], shi[32];
    __shared__ unsigned cand[4096], n_cand;
    __shared__ unsigned s_bin, s_need;
    __shared__ int cnt_eq[32], cnt_sel[32];
    int n4 = (n + 3) >> 2;

    float lo = 3e38f, hi = -3e38f;
    for (int i = tid; i < n4; i += nt) {
        float4 v4 = row[i];
        const float* v = &v4.x;
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (i * 4 + j < n) { lo = fminf(lo, v[j]); hi = fmaxf(hi, v[j]); }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    if (lane == 0) { slo[warp] = lo; shi[warp] = hi; }
    for (int i = tid; i < 1024; i += nt) hist[i] = 0;
    n_cand = 0;
    __syncthreads();
    for (int i = 0; i < (nt >> 5); ++i) { lo = fminf(lo, slo[i]); hi = fmaxf(hi, shi[i]); }
    float sc = hi > lo ? 1024.0f / (hi - lo) : 0.0f;
    #define TOPK_BIN(x) ((unsigned)fminf(1023.0f, ((x) - lo) * sc))

    for (int i = tid; i < n4; i += nt) {
        float4 v4 = row[i];
        const float* v = &v4.x;
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (i * 4 + j < n) atomicAdd(&hist[TOPK_BIN(v[j])], 1u);
    }
    __syncthreads();
    topk_find_bin(hist, coarse, 1024, top_k, &s_bin, &s_need, tid);
    unsigned bin = s_bin, prefix = 0;
    // The bin usually fits in shared memory, and then the radix passes need not read the row again.
    bool fits = hist[bin] <= 4096u;
    __syncthreads();
    if (fits) {
        for (int i = tid; i < n4; i += nt) {
            float4 v4 = row[i];
            const float* v = &v4.x;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (i * 4 + j < n && TOPK_BIN(v[j]) == bin) cand[atomicAdd(&n_cand, 1u)] = topk_key(v[j]);
        }
        __syncthreads();
    }
    for (int pass = 0; pass < 4; ++pass) {
        for (int i = tid; i < 256; i += nt) hist[i] = 0;
        __syncthreads();
        int sh = 24 - 8 * pass;
        if (fits) {
            for (unsigned i = tid; i < n_cand; i += nt) {
                unsigned key = cand[i];
                if (pass == 0 || (key >> (sh + 8)) == prefix) atomicAdd(&hist[(key >> sh) & 255u], 1u);
            }
        } else for (int i = tid; i < n4; i += nt) {
            float4 v4 = row[i];
            const float* v = &v4.x;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (i * 4 + j >= n || TOPK_BIN(v[j]) != bin) continue;
                unsigned key = topk_key(v[j]);
                if (pass == 0 || (key >> (sh + 8)) == prefix) atomicAdd(&hist[(key >> sh) & 255u], 1u);
            }
        }
        __syncthreads();
        topk_find_bin(hist, coarse, 256, s_need, &s_bin, &s_need, tid);
        prefix = (prefix << 8) | s_bin;
    }
    int ties = (int)s_need, base_eq = 0, base_sel = 0, nw = nt >> 5;
    unsigned lt = (1u << lane) - 1u;
    for (int i0 = 0; i0 < n4 && base_sel < top_k; i0 += nt) {
        int i = i0 + tid;
        unsigned gt = 0, eq = 0;
        if (i < n4) {
            float4 v4 = row[i];
            const float* v = &v4.x;
            #pragma unroll
            for (int j = 0; j < 4; ++j) if (i * 4 + j < n) {
                unsigned key = topk_key(v[j]);
                gt |= (unsigned)(key > prefix) << j;
                eq |= (unsigned)(key == prefix) << j;
            }
        }
        int before = 0, total = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned m = __ballot_sync(0xffffffffu, (eq >> j) & 1u);
            before += __popc(m & lt); total += __popc(m);
        }
        if (lane == 0) cnt_eq[warp] = total;
        __syncthreads();
        int sum = 0;
        for (int x = 0; x < nw; ++x) { if (x == warp) before += sum; sum += cnt_eq[x]; }
        int r = base_eq + before;
        base_eq += sum;
        unsigned sel = gt;
        #pragma unroll
        for (int j = 0; j < 4; ++j) if ((eq >> j) & 1u) { if (r < ties) sel |= 1u << j; ++r; }
        before = 0; total = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned m = __ballot_sync(0xffffffffu, (sel >> j) & 1u);
            before += __popc(m & lt); total += __popc(m);
        }
        if (lane == 0) cnt_sel[warp] = total;
        __syncthreads();
        sum = 0;
        for (int x = 0; x < nw; ++x) { if (x == warp) before += sum; sum += cnt_sel[x]; }
        int o = base_sel + before;
        base_sel += sum;
        #pragma unroll
        for (int j = 0; j < 4; ++j) if ((sel >> j) & 1u) out[o++] = i * 4 + j;
        __syncthreads();
    }
    #undef TOPK_BIN
}
