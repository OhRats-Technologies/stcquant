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
    __shared__ unsigned hist[1024];
    __shared__ float slo[16], shi[16];
    __shared__ unsigned s_bin, s_need;
    __shared__ int cnt_eq[17], cnt_sel[17];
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
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 16; ++i) { lo = fminf(lo, slo[i]); hi = fmaxf(hi, shi[i]); }
    float sc = hi > lo ? 1024.0f / (hi - lo) : 0.0f;
    #define DSA_BIN(x) ((unsigned)fminf(1023.0f, ((x) - lo) * sc))

    for (int i = tid; i < n4; i += nt) {
        float4 v4 = row[i];
        const float* v = &v4.x;
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (i * 4 + j < n) atomicAdd(&hist[DSA_BIN(v[j])], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        unsigned need = top_k; int b = 1023;
        while (b > 0 && hist[b] < need) { need -= hist[b]; --b; }
        s_bin = b; s_need = need;
    }
    __syncthreads();
    unsigned bin = s_bin, prefix = 0;
    for (int pass = 0; pass < 4; ++pass) {
        for (int i = tid; i < 256; i += nt) hist[i] = 0;
        __syncthreads();
        int sh = 24 - 8 * pass;
        for (int i = tid; i < n4; i += nt) {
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
        if (tid == 0) {
            unsigned need = s_need; int b = 255;
            while (b > 0 && hist[b] < need) { need -= hist[b]; --b; }
            s_bin = b; s_need = need;
        }
        __syncthreads();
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

// One query, 16 heads sharing one key/value head, over the selected positions.
extern "C" __global__ void dsa_attend_selected_bf16(
    const B* __restrict__ q, const B* __restrict__ cache, const int* __restrict__ sel,
    const int* __restrict__ pos_buf, B* __restrict__ out, int cache_w, int top_k
) {
    int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int n = pos_buf[0] + 1;
    if (n > top_k) n = top_k;
    float qv[8];
    const B* qh = q + h * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = bf16_f(qh[i]);
    float m = -1e38f, l = 0.0f, acc[8] = {0,0,0,0,0,0,0,0};
    for (int s = warp; s < n; s += 8) {
        const B* kr = cache + (size_t)sel[s] * cache_w + lane * 8;
        float kv[8], vv[8], dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { kv[i] = bf16_f(kr[i]); vv[i] = bf16_f(kr[256 + i]); }
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot += qv[i] * kv[i];
        dot = warp_sum(dot) * 0.0625f;
        float nm = fmaxf(m, dot), alpha = expf(m - nm), w = expf(dot - nm);
        l = l * alpha + w;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * alpha + w * vv[i];
        m = nm;
    }
    __shared__ float sm[8], sl[8], sacc[8][256];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sacc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    float gm = sm[0], den = 0.0f, num = 0.0f;
    #pragma unroll
    for (int x = 1; x < 8; ++x) gm = fmaxf(gm, sm[x]);
    #pragma unroll
    for (int x = 0; x < 8; ++x) {
        float a = expf(sm[x] - gm);
        den += sl[x] * a; num += sacc[x][tid] * a;
    }
    out[h * 256 + tid] = f_bf16(num / fmaxf(den, 1e-38f));
}
"""

DSA_KERNEL_NAMES = ("dsa_index_score_bf16", "dsa_select_topk", "dsa_attend_selected_bf16")

SELECT_THREADS = 512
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


def decode_selected(
    nk: Dict[str, object],
    q: torch.Tensor,
    idx_q: torch.Tensor,
    idx_w: torch.Tensor,
    kv: torch.Tensor,
    pos_buf: torch.Tensor,
    scores: torch.Tensor,
    sel: torch.Tensor,
    out: torch.Tensor,
    stream: int,
) -> None:
    """One query at pos_buf. Fixed launch shapes and no allocation, so a CUDA graph can replay it."""
    from water.nemochonk_kernels import launch

    w, top_k = kv.shape[1], sel.shape[0]
    scale = idx_q.shape[-1] ** -0.5
    launch(nk["dsa_index_score_bf16"], (16, 1, 1), (256, 1, 1), (idx_q, idx_w, kv, pos_buf, scores, w, top_k, scale), stream=stream)
    launch(nk["dsa_select_topk"], (1, 1, 1), (SELECT_THREADS, 1, 1), (scores, pos_buf, sel, scores.shape[0], top_k), stream=stream)
    launch(nk["dsa_attend_selected_bf16"], (16, 1, 1), (256, 1, 1), (q, kv, sel, pos_buf, out, w, top_k), stream=stream)


def select_topk(nk: Dict[str, object], scores: torch.Tensor, pos_buf: torch.Tensor, top_k: int, stream: int) -> torch.Tensor:
    """Row t of `scores` [T, stride] covers positions 0..pos_buf+t. Returns int32 [T, top_k]."""
    from water.nemochonk_kernels import launch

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
    t_all = q.shape[0]
    total = pos0 + t_all
    assert pos0 >= top_k
    stride = (total + 3) // 4 * 4
    keys = torch.zeros((128, stride), device=q.device, dtype=torch.float32)
    keys[:, :total] = kv[:total, 512:].T
    rows = max(1, WORK_BYTES // (stride * 5 * 4 + top_k * kv.shape[1] * 2))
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
        # The one shared key/value head turns the 16 query heads into 16 queries of one head.
        rows_kv = kv[:, :512].index_select(0, sel.view(-1)).view(n, 1, top_k, 512)
        y = F.scaled_dot_product_attention(q[a:b].view(n, 1, 16, 256), rows_kv[..., :256], rows_kv[..., 256:], scale=0.0625)
        out[a:b] = y.reshape(n, 4096)
    return out
