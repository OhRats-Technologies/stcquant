"""Native NemoChonk sparse attention: a four-head indexer picks the causal keys each query reads.

For a query at position p the indexer scores every cached key j <= p,

    score(p, j) = sum_h w_h * relu(q_h . k_j) / sqrt(n_heads * head_dim),

and the attention layer reads the `top_k` best keys. While p + 1 <= top_k every causal key is
read, so the layer equals full attention there. Selection is exact, ties go to the lower position.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import torch
import torch.nn.functional as F

DSA_CUDA_SRC = r"""
// One query against keys 0..pos. Row layout: [key 256 | value 256 | index key 128].
extern "C" __global__ void dsa_index_score_bf16(
    const B* __restrict__ q, const B* __restrict__ w, const B* __restrict__ cache,
    const int* __restrict__ pos_buf, float* __restrict__ scores, int cache_w, int top_k, float scale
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
        const B* kr = cache + (size_t)p * cache_w + 512 + lane * 4;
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

__device__ __forceinline__ unsigned dsa_key(float s) {
    unsigned u = __float_as_uint(s + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Highest bin b of hist[0, nb) whose suffix count reaches `need`, and what is still needed inside it.
__device__ __forceinline__ void dsa_find_bin(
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

// Exact top-k positions of row t (candidates 0..pos+t) in ascending order, one block a row.
// A linear histogram isolates the bin of the k-th score; radix passes over that bin find it.
extern "C" __global__ void dsa_select_topk(
    const float* __restrict__ scores, const int* __restrict__ pos_buf,
    int* __restrict__ out, int stride, int top_k
) {
    int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nt = blockDim.x;
    int n = pos_buf[0] + t + 1;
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
    #define DSA_BIN(x) ((unsigned)fminf(1023.0f, ((x) - lo) * sc))

    for (int i = tid; i < n4; i += nt) {
        float4 v4 = row[i];
        const float* v = &v4.x;
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (i * 4 + j < n) atomicAdd(&hist[DSA_BIN(v[j])], 1u);
    }
    __syncthreads();
    dsa_find_bin(hist, coarse, 1024, top_k, &s_bin, &s_need, tid);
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
                if (i * 4 + j < n && DSA_BIN(v[j]) == bin) cand[atomicAdd(&n_cand, 1u)] = dsa_key(v[j]);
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
                if (i * 4 + j >= n || DSA_BIN(v[j]) != bin) continue;
                unsigned key = dsa_key(v[j]);
                if (pass == 0 || (key >> (sh + 8)) == prefix) atomicAdd(&hist[(key >> sh) & 255u], 1u);
            }
        }
        __syncthreads();
        dsa_find_bin(hist, coarse, 256, s_need, &s_bin, &s_need, tid);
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
                unsigned key = dsa_key(v[j]);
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
    #undef DSA_BIN
}

// One query, 16 heads sharing one key/value head, over the selected positions. Grid (parts, 16):
// each block reduces every parts-th row to FP32 [max, weight sum, 256 sums]; dsa_attend_merge_bf16 joins them.
extern "C" __global__ void dsa_attend_selected_bf16(
    const B* __restrict__ q, const B* __restrict__ cache, const int* __restrict__ sel,
    const int* __restrict__ pos_buf, float* __restrict__ part, int cache_w, int top_k
) {
    int h = blockIdx.y, np = gridDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int n = pos_buf[0] + 1;
    if (n > top_k) n = top_k;
    uint4 qb = *(const uint4*)(q + h * 256 + lane * 8);
    float m = -1e38f, l = 0.0f, acc[8] = {0,0,0,0,0,0,0,0};
    for (int s = blockIdx.x * 32 + warp; s < n; s += 64 * np) {
        bool two = s + 32 * np < n;
        const B* ra = cache + (size_t)sel[s] * cache_w + lane * 8;
        const B* rb = two ? cache + (size_t)sel[s + 32 * np] * cache_w + lane * 8 : ra;
        uint4 ka = *(const uint4*)ra, kb = *(const uint4*)rb;
        uint4 va = *(const uint4*)(ra + 256), vb = *(const uint4*)(rb + 256);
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

extern "C" __global__ void dsa_attend_merge_bf16(const float* __restrict__ part, B* __restrict__ out, int np) {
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

// 16 query heads against 8 keys, FP32 accumulation.
__device__ __forceinline__ void mma_bf16_f32(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned bf16_pair(float x, float y) {
    B p[2] = {f_bf16(x), f_bf16(y)};
    return *(unsigned*)p;
}

// Prefill form of dsa_attend_selected_bf16: block t attends row t of `sel`, reading the cache in place.
// Each warp takes 16 selected rows at a time. Dimensions are permuted so that every load is 16 bytes:
// lane group c = lane & 3 owns key dimensions [64c, 64c + 64), g = lane >> 2 owns value dimensions [32g, 32g + 32).
extern "C" __global__ void dsa_attend_prefill_bf16(
    const B* __restrict__ q, const B* __restrict__ cache, const int* __restrict__ sel, B* __restrict__ out,
    int cache_w, int top_k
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
        const B* ka = cache + (size_t)st[s0 + g] * cache_w + c * 64;
        const B* kb = cache + (size_t)st[s0 + 8 + g] * cache_w + c * 64;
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
        const uint4* v0 = (const uint4*)(cache + (size_t)st[s0 + 2 * c] * cache_w + 256 + g * 32);
        const uint4* v1 = (const uint4*)(cache + (size_t)st[s0 + 2 * c + 1] * cache_w + 256 + g * 32);
        const uint4* v2 = (const uint4*)(cache + (size_t)st[s0 + 2 * c + 8] * cache_w + 256 + g * 32);
        const uint4* v3 = (const uint4*)(cache + (size_t)st[s0 + 2 * c + 9] * cache_w + 256 + g * 32);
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
"""

DSA_KERNEL_NAMES = ("dsa_index_score_bf16", "dsa_select_topk", "dsa_attend_selected_bf16", "dsa_attend_merge_bf16",
                    "dsa_attend_prefill_bf16")

SELECT_THREADS = 1024
# Work tensors of one selected-attention micro-batch. Fewer rows per batch, same result.
WORK_BYTES = 128 * 1024 * 1024


@dataclass
class SparseIndexer:
    """Low-dimensional key and query maps of one sparse-attention layer, fed by the mixer input.

    The reference runtime rounds these activations to FP8; here they stay BF16.
    """

    wk: Callable[[torch.Tensor], torch.Tensor]
    wq: Callable[[torch.Tensor], torch.Tensor]
    head_weights: torch.Tensor
    k_norm: Tuple[torch.Tensor, torch.Tensor]
    q_norm: Tuple[torch.Tensor, torch.Tensor]
    eps: float

    def _norm(self, x: torch.Tensor, wb: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return F.layer_norm(x.float(), (x.shape[-1],), wb[0], wb[1], self.eps).to(torch.bfloat16)

    def keys(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(self.wk(x), self.k_norm)

    def queries(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Index queries [T, heads * dim] and head weights [T, heads]."""
        return self.wq(self._norm(x, self.q_norm)), F.linear(x, self.head_weights)


ATTEND_PARTS = 4
PART_FLOATS = 16 * ATTEND_PARTS * 258


def attend_selected(nk, q, kv, sel, pos_buf, part, out, stream: int) -> None:
    """One query over the rows in `sel`. `part` is FP32 scratch of PART_FLOATS."""
    from water.models.nemochonk_kernels import launch

    launch(nk["dsa_attend_selected_bf16"], (ATTEND_PARTS, 16, 1), (1024, 1, 1), (q, kv, sel, pos_buf, part, kv.shape[1], sel.shape[0]), stream=stream)
    launch(nk["dsa_attend_merge_bf16"], (16, 1, 1), (256, 1, 1), (part, out, ATTEND_PARTS), stream=stream)


def decode_selected(
    nk: Dict[str, object],
    q: torch.Tensor,
    idx_q: torch.Tensor,
    idx_w: torch.Tensor,
    kv: torch.Tensor,
    pos_buf: torch.Tensor,
    scores: torch.Tensor,
    sel: torch.Tensor,
    part: torch.Tensor,
    out: torch.Tensor,
    stream: int,
) -> None:
    """One query at pos_buf. Fixed launch shapes and no allocation, so a CUDA graph can replay it."""
    from water.models.nemochonk_kernels import launch

    w, top_k = kv.shape[1], sel.shape[0]
    scale = idx_q.shape[-1] ** -0.5
    launch(nk["dsa_index_score_bf16"], (164, 1, 1), (256, 1, 1), (idx_q, idx_w, kv, pos_buf, scores, w, top_k, scale), stream=stream)
    launch(nk["dsa_select_topk"], (1, 1, 1), (SELECT_THREADS, 1, 1), (scores, pos_buf, sel, scores.shape[0], top_k), stream=stream)
    attend_selected(nk, q, kv, sel, pos_buf, part, out, stream)


def select_topk(nk: Dict[str, object], scores: torch.Tensor, pos_buf: torch.Tensor, top_k: int, stream: int) -> torch.Tensor:
    """Row t of `scores` [T, stride] covers positions 0..pos_buf+t. Returns int32 [T, top_k]."""
    from water.models.nemochonk_kernels import launch

    t, stride = scores.shape
    assert stride % 4 == 0
    out = torch.empty((t, top_k), device=scores.device, dtype=torch.int32)
    launch(nk["dsa_select_topk"], (t, 1, 1), (SELECT_THREADS, 1, 1), (scores, pos_buf, out, stride, top_k), stream=stream)
    return out


def attend_selected_prefill(
    nk: Dict[str, object],
    q: torch.Tensor,
    idx_q: torch.Tensor,
    idx_w: torch.Tensor,
    kv: torch.Tensor,
    pos0: int,
    top_k: int,
    stream: int,
) -> torch.Tensor:
    """Selected attention for T consecutive queries from `pos0`, all with more than `top_k` keys.

    q [T, 4096], idx_q [T, 512], idx_w [T, 4], kv [capacity, 640] with rows < pos0 + T written.
    """
    from water.models.nemochonk_kernels import launch

    t_all = q.shape[0]
    total = pos0 + t_all
    assert pos0 >= top_k and top_k % 128 == 0 and q.is_contiguous()
    stride = (total + 3) // 4 * 4
    keys = torch.zeros((128, stride), device=q.device, dtype=torch.float32)
    keys[:, :total] = kv[:total, 512:].T
    rows = max(1, WORK_BYTES // (stride * 5 * 4 + top_k * 4))
    scale = (idx_w.shape[1] * 128) ** -0.5
    out = torch.empty((t_all, 4096), device=q.device, dtype=q.dtype)
    for a in range(0, t_all, rows):
        b = min(t_all, a + rows)
        n = b - a
        s = torch.matmul(idx_q[a:b].float().reshape(n * 4, 128), keys).relu_().view(n, 4, stride)
        scores = torch.bmm(idx_w[a:b].float().view(n, 1, 4) * scale, s).view(n, stride)
        del s
        pos = torch.tensor([pos0 + a], device=q.device, dtype=torch.int32)
        sel = select_topk(nk, scores, pos, top_k, stream)
        del scores
        launch(nk["dsa_attend_prefill_bf16"], (n, 1, 1), (256, 1, 1), (q[a:b], kv, sel, out[a:b], kv.shape[1], top_k), stream=stream)
    return out
