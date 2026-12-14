// stc2_engine/engine.cu - standalone STC2 decode engine prototype.
//
// Loads an STC2 sidecar (scripts/export_stc2_sidecar.py) and runs greedy
// decode with zero Python in the loop: STC2 plane-SoA linears (in-kernel
// block-128 RHT), in-kernel Q_butterfly activation staging, RMSNorm, RoPE,
// GQA attention over an fp16 KV cache, tied lm_head. This is the engine-loop
// counterpart of the HF `STC2WalshLinear` path: same kernels, no per-linear
// Python/Triton launch overhead. Correctness of the GEMV kernels themselves
// is covered by stc2_gemv_parity (patches/strata_stc2_gemv.diff).
//
// Build: nvcc -O3 -std=c++17 -arch=sm_86 engine.cu -o stc2_engine
// Run:   ./stc2_engine <sidecar_dir> <prompt_ids.txt> <n_new> [--check]
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cooperative_groups.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

// ---------------- STC2 GEMV (plane-SoA v2, in-kernel RHT) ----------------
__constant__ uint16_t c_hom_s8[16];
__constant__ uint16_t c_hom_t8[256];
__constant__ float c_walsh[4];

__global__ void stc2_gemv_rht_kernel(const uint32_t* __restrict__ A, const uint32_t* __restrict__ B,
                                     const uint32_t* __restrict__ hdr, const half* __restrict__ x,
                                     const float* __restrict__ S1, const float* __restrict__ S2,
                                     float* __restrict__ y, int M, int K_blk128, int split_k) {
    __shared__ uint16_t s_hom_s8[16];
    __shared__ uint16_t s_hom_t8[256];
    __shared__ float s_xlut[32][16];
    __shared__ float s_xr[128];
    const int tid = threadIdx.x;
    if (tid < 16) s_hom_s8[tid] = c_hom_s8[tid];
    s_hom_t8[tid] = c_hom_t8[tid];
    s_hom_t8[tid + 128] = c_hom_t8[tid + 128];
    const int row = blockIdx.x * 128 + tid;
    const int sk = blockIdx.y;
    const int kb_start = (sk * K_blk128) / split_k;
    const int kb_end = ((sk + 1) * K_blk128) / split_k;
    const float c0 = c_walsh[0], c1 = c_walsh[1], c2 = c_walsh[2], c3 = c_walsh[3];
    const float inv_sqrt128 = 0.08838834764831845f;
    float acc = 0.0f;
    for (int kb = kb_start; kb < kb_end; ++kb) {
        s_xr[tid] = __half2float(__ldg(&x[kb * 128 + tid]));
        s_xr[tid] *= __ldg(&S1[tid]);
        __syncthreads();
#pragma unroll
        for (int stride = 64; stride >= 1; stride >>= 1) {
            if ((tid & stride) == 0) {
                float u = s_xr[tid], v = s_xr[tid + stride];
                s_xr[tid] = u + v;
                s_xr[tid + stride] = u - v;
            }
            __syncthreads();
        }
        s_xr[tid] *= inv_sqrt128;
        s_xr[tid] *= __ldg(&S2[tid]);
        __syncthreads();
#pragma unroll
        for (int stride = 64; stride >= 1; stride >>= 1) {
            if ((tid & stride) == 0) {
                float u = s_xr[tid], v = s_xr[tid + stride];
                s_xr[tid] = u + v;
                s_xr[tid + stride] = u - v;
            }
            __syncthreads();
        }
        s_xr[tid] *= inv_sqrt128;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 128;
            const int g = idx >> 4, mask = idx & 15;
            float x0 = s_xr[g * 4 + 0], x1 = s_xr[g * 4 + 1], x2 = s_xr[g * 4 + 2], x3 = s_xr[g * 4 + 3];
            s_xlut[g][mask] = ((mask & 1) ? -x0 : x0) + ((mask & 2) ? -x1 : x1) +
                              ((mask & 4) ? -x2 : x2) + ((mask & 8) ? -x3 : x3);
        }
        __syncthreads();
        if (row < M) {
            const uint32_t h = __ldg(&hdr[(size_t)kb * M + row]);
            const float sc = __half2float(__ushort_as_half((uint16_t)(h & 0xFFFFu)));
            int st = (int)((h >> 16) & 15u);
            const uint32_t* a_blk = A + ((size_t)kb * 4) * M + row;
            const uint32_t* b_blk = B + ((size_t)kb * 4) * M + row;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint32_t aw = __ldg(&a_blk[(size_t)sub * M]);
                const uint32_t bw = __ldg(&b_blk[(size_t)sub * M]);
#pragma unroll
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const uint32_t a8 = (aw >> (chunk * 8)) & 0xFFu;
                    const uint32_t b8 = (bw >> (chunk * 8)) & 0xFFu;
                    const uint32_t comb = (uint32_t)(s_hom_s8[st] ^ s_hom_t8[a8 ^ b8]);
                    st = (int)(comb & 255u);
                    const uint32_t s8 = (comb >> 8) ^ a8;
                    const uint32_t pl0 = s8, pl1 = s8 ^ a8, pl2 = s8 ^ b8, pl3 = pl1 ^ b8;
                    const int g0 = sub * 8 + chunk * 2, g1 = g0 + 1;
                    p0 += s_xlut[g0][pl0 & 15u] + s_xlut[g1][pl0 >> 4];
                    p1 += s_xlut[g0][pl1 & 15u] + s_xlut[g1][pl1 >> 4];
                    p2 += s_xlut[g0][pl2 & 15u] + s_xlut[g1][pl2 >> 4];
                    p3 += s_xlut[g0][pl3 & 15u] + s_xlut[g1][pl3 >> 4];
                }
            }
            acc = fmaf(c0 * p0 + c1 * p1 + c2 * p2 + c3 * p3, sc, acc);
        }
        __syncthreads();
    }
    if (row < M) {
        if (split_k == 1) y[row] = acc;
        else atomicAdd(&y[row], acc);
    }
}

// ---------------- Q_butterfly activation staging ----------------
// Stage 1: per-512-block 2-stage RHT (signs s1a,s1b), transposed write.
// Stage 2: per-512-block 2-stage RHT (signs s2a,s2b) on permuted vector, cast fp16 out.
__device__ __forceinline__ void fwht512_stage(float* b, const float* s_a, const float* s_b, int tid) {
    const float inv = 0.04419417382415922f;  // 1/sqrt(512)
#pragma unroll
    for (int k = 0; k < 4; ++k) b[tid + 128 * k] *= s_a[tid + 128 * k];
    __syncthreads();
#pragma unroll
    for (int stride = 256; stride >= 1; stride >>= 1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + 128 * k;
            if ((i & stride) == 0) {
                float u = b[i], v = b[i + stride];
                b[i] = u + v;
                b[i + stride] = u - v;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) b[tid + 128 * k] *= inv * s_b[tid + 128 * k];
    __syncthreads();
#pragma unroll
    for (int stride = 256; stride >= 1; stride >>= 1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + 128 * k;
            if ((i & stride) == 0) {
                float u = b[i], v = b[i + stride];
                b[i] = u + v;
                b[i + stride] = u - v;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) b[tid + 128 * k] *= inv;
    __syncthreads();
}

__global__ void butterfly_stage1_kernel(const float* __restrict__ x, float* __restrict__ tmp,
                                        const float* __restrict__ signs, int r) {
    __shared__ float b[512];
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
#pragma unroll
    for (int k = 0; k < 4; ++k) b[tid + 128 * k] = x[blk * 512 + tid + 128 * k];
    fwht512_stage(b, signs, signs + 512, tid);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int j = tid + 128 * k;
        tmp[j * r + blk] = b[j];
    }
}

__global__ void butterfly_stage2_kernel(const float* __restrict__ tmp, half* __restrict__ out,
                                        const float* __restrict__ signs) {
    __shared__ float b[512];
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
#pragma unroll
    for (int k = 0; k < 4; ++k) b[tid + 128 * k] = tmp[blk * 512 + tid + 128 * k];
    fwht512_stage(b, signs + 1024, signs + 1536, tid);
#pragma unroll
    for (int k = 0; k < 4; ++k) out[blk * 512 + tid + 128 * k] = __float2half(b[tid + 128 * k]);
}

// Fused butterfly: stage1 + grid sync + stage2 in one cooperative launch.
__global__ void butterfly_fused_kernel(const float* __restrict__ x, float* __restrict__ tmp,
                                       half* __restrict__ out, const float* __restrict__ signs, int r) {
    namespace cg = cooperative_groups;
    __shared__ float b[512];
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
#pragma unroll
    for (int k = 0; k < 4; ++k) b[tid + 128 * k] = x[blk * 512 + tid + 128 * k];
    fwht512_stage(b, signs, signs + 512, tid);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int j = tid + 128 * k;
        tmp[j * r + blk] = b[j];
    }
    cg::this_grid().sync();
#pragma unroll
    for (int k = 0; k < 4; ++k) b[tid + 128 * k] = tmp[blk * 512 + tid + 128 * k];
    fwht512_stage(b, signs + 1024, signs + 1536, tid);
#pragma unroll
    for (int k = 0; k < 4; ++k) out[blk * 512 + tid + 128 * k] = __float2half(b[tid + 128 * k]);
}

__global__ void cast_f32_to_f16_kernel(const float* __restrict__ x, half* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(x[i]);
}

// ---------------- elementwise / norm / rope / attention ----------------
__global__ void embed_kernel(const half* __restrict__ emb, float* __restrict__ x, int token, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) x[i] = __half2float(__ldg(&emb[(size_t)token * hidden + i]));
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const half* __restrict__ w,
                               float* __restrict__ out, int n, float eps) {
    __shared__ float red[256];
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) ss += x[i] * x[i];
    red[tid] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid < 32) {
        volatile float* r = red;
        r[tid] += r[tid + 32];
        r[tid] += r[tid + 16];
        r[tid] += r[tid + 8];
        r[tid] += r[tid + 4];
        r[tid] += r[tid + 2];
        r[tid] += r[tid + 1];
    }
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(red[0] / n + eps);
    __syncthreads();
    const float inv = inv_rms;
    for (int i = tid; i < n; i += blockDim.x) out[i] = x[i] * inv * __half2float(__ldg(&w[i]));
}

__global__ void qk_norm_rope_kernel(const float* __restrict__ src, const half* __restrict__ w,
                                    float* __restrict__ dst_f32, half* __restrict__ dst_cache,
                                    const float* __restrict__ inv_freq, int pos, int head_dim,
                                    int max_seq) {
    // One block per head. dst: dst_f32 (q) XOR dst_cache (k, fp16 cache layout
    // [head][max_seq][head_dim] given base pointer already offset).
    __shared__ float v[128];
    __shared__ float red[128];
    const int tid = threadIdx.x;
    const float* s = src + (size_t)blockIdx.x * head_dim;
    v[tid] = s[tid];
    __syncthreads();
    red[tid] = v[tid] * v[tid];
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(red[0] / head_dim + 1e-6f);
    __syncthreads();
    v[tid] *= inv_rms * __half2float(__ldg(&w[tid]));
    const int half_dim = head_dim / 2;
    if (tid < half_dim) {
        float ang = (float)pos * inv_freq[tid];
        float c = cosf(ang), sn = sinf(ang);
        float a = v[tid], b = v[tid + half_dim];
        v[tid] = a * c - b * sn;
        v[tid + half_dim] = b * c + a * sn;
    }
    __syncthreads();
    if (dst_cache) {
        half* d = dst_cache + ((size_t)blockIdx.x * max_seq + pos) * head_dim;
        d[tid] = __float2half(v[tid]);
    } else {
        dst_f32[(size_t)blockIdx.x * head_dim + tid] = v[tid];
    }
}

__global__ void attention_kernel(const float* __restrict__ q, const half* __restrict__ kcache,
                                 const half* __restrict__ vcache, float* __restrict__ out,
                                 int q_heads, int seq_len, int head_dim, int max_seq, int group) {
    // Warp per q head (4 warps per 128-thread block): lane owns 4 dims (128/32),
    // warp-shuffle reductions only - no block syncs in the position loop.
    const int lane = threadIdx.x & 31;
    const int qh = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (qh >= q_heads) return;
    const int kvh = qh / group;
    float qv[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) qv[t] = q[(size_t)qh * head_dim + lane * 4 + t];
    const float scale = 0.08838834764831845f;  // 1/sqrt(128)
    float m = -1e30f, l = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const half* kbase = kcache + ((size_t)kvh * max_seq) * head_dim;
    const half* vbase = vcache + ((size_t)kvh * max_seq) * head_dim;
    for (int p = 0; p < seq_len; ++p) {
        float dot = 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t)
            dot += qv[t] * __half2float(__ldg(&kbase[(size_t)p * head_dim + lane * 4 + t]));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        const float score = __shfl_sync(0xFFFFFFFFu, dot * scale, 0);
        const float nm = fmaxf(m, score);
        const float wgt = expf(score - nm);
        const float old_scale = (l == 0.0f) ? 0.0f : expf(m - nm);
#pragma unroll
        for (int t = 0; t < 4; ++t)
            acc[t] = acc[t] * old_scale + wgt * __half2float(__ldg(&vbase[(size_t)p * head_dim + lane * 4 + t]));
        l = l * old_scale + wgt;
        m = nm;
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) out[(size_t)qh * head_dim + lane * 4 + t] = acc[t] / l;
}

__global__ void v_copy_kernel(const float* __restrict__ src, half* __restrict__ dst_base, int pos,
                              int head_dim, int max_seq) {
    // One block per KV head: dst layout [layer_offset already in dst_base][head][pos][dim].
    const int tid = threadIdx.x;
    half* d = dst_base + ((size_t)blockIdx.x * max_seq + pos) * head_dim;
    d[tid] = __float2half(src[(size_t)blockIdx.x * head_dim + tid]);
}

__global__ void silu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = g[i];
        float silu = gv / (1.0f + expf(-gv));
        out[i] = silu * u[i];
    }
}

__global__ void add_inplace_kernel(float* __restrict__ x, const float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void lm_head_kernel(const half* __restrict__ emb, const float* __restrict__ x,
                               float* __restrict__ logits, int vocab, int hidden) {
    // Warp per row, uint4-vectorized loads (8 fp16 per lane-step), shared x.
    __shared__ float xs[2560];
    const int tid = threadIdx.x;
    for (int j = tid; j < hidden; j += blockDim.x) xs[j] = x[j];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row < vocab) {
        const uint4* r = reinterpret_cast<const uint4*>(emb + (size_t)row * hidden);
        const int nvec = hidden / 8;
        float acc = 0.0f;
        for (int v = lane; v < nvec; v += 32) {
            uint4 packed = __ldg(&r[v]);
            const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 fv = __half22float2(reinterpret_cast<const half2&>(words[q]));
                int base = v * 8 + q * 2;
                acc += fv.x * xs[base] + fv.y * xs[base + 1];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) logits[row] = acc;
    }
}

// ---------------- host side ----------------
struct Manifest {
    int vocab = 0, hidden = 0, inter = 0, layers = 0, q_heads = 0, kv_heads = 0, head_dim = 0;
    float rope_theta = 1000000.0f, eps = 1e-6f;
    std::map<std::string, size_t> dense_off;  // name -> fp16 element offset
    struct Tensor { std::string tag; int out = 0, in = 0, seed_q = 0, block_b = 512, rht_seed = 0; };
    std::vector<Tensor> tensors;
};

struct LinearDev {
    uint32_t *A = nullptr, *B = nullptr, *H = nullptr;
    float *bf_signs = nullptr, *rht_signs = nullptr;
    int in = 0, out = 0, r = 0;
};

void* load_file(const std::string& path, size_t bytes) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes));
    std::vector<char> buf(bytes);
    if (std::fread(buf.data(), 1, bytes, f) != bytes) { std::fprintf(stderr, "short read %s\n", path.c_str()); std::exit(1); }
    std::fclose(f);
    CK(cudaMemcpy(p, buf.data(), bytes, cudaMemcpyHostToDevice));
    return p;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <sidecar_dir> <prompt_ids.txt> <n_new> [--check]\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1];
    const bool check_mode = argc > 4 && std::string(argv[4]) == "--check";
    const int n_new = std::atoi(argv[3]);

    // --- manifest ---
    Manifest man;
    {
        FILE* f = std::fopen((dir + "/manifest.txt").c_str(), "r");
        if (!f) { std::fprintf(stderr, "no manifest\n"); return 1; }
        char line[1024];
        while (std::fgets(line, sizeof(line), f)) {
            std::string s(line);
            auto kv = [&](const char* k, int& v) { if (s.rfind(k, 0) == 0) v = std::atoi(s.c_str() + std::strlen(k)); };
            auto kvf = [&](const char* k, float& v) { if (s.rfind(k, 0) == 0) v = std::strtof(s.c_str() + std::strlen(k), nullptr); };
            kv("vocab=", man.vocab); kv("hidden=", man.hidden); kv("intermediate=", man.inter);
            kv("layers=", man.layers); kv("q_heads=", man.q_heads); kv("kv_heads=", man.kv_heads);
            kv("head_dim=", man.head_dim);
            kvf("rope_theta=", man.rope_theta); kvf("eps=", man.eps);
            if (s.rfind("tensor ", 0) == 0) {
                Manifest::Tensor t;
                char tagbuf[64];
                std::sscanf(s.c_str(), "tensor %63s out=%d in=%d seed_q=%d block_b=%d rht_seed=%d",
                            tagbuf, &t.out, &t.in, &t.seed_q, &t.block_b, &t.rht_seed);
                t.tag = tagbuf;
                man.tensors.push_back(t);
            } else if (s.rfind("dense ", 0) == 0) {
                char name[128]; long long off = 0, numel = 0;
                std::sscanf(s.c_str(), "dense %127s off=%lld numel=%lld", name, &off, &numel);
                man.dense_off[name] = (size_t)(off / 2);
            }
        }
        std::fclose(f);
    }
    const int H = man.hidden, I = man.inter, L = man.layers;
    const int QH = man.q_heads, KVH = man.kv_heads, HD = man.head_dim;
    const int MAX_SEQ = 8192;
    std::fprintf(stderr, "model: vocab=%d hidden=%d inter=%d layers=%d q=%d kv=%d hd=%d theta=%g\n",
                 man.vocab, H, I, L, QH, KVH, HD, man.rope_theta);
    if (H > 2560 || HD != 128) { std::fprintf(stderr, "prototype supports hidden<=2560, head_dim=128\n"); return 1; }

    // --- tables ---
    {
        const int m_tap = 12, b_tap = 7;
        auto rollout = [&](int s0, int tau8, int& ym) {
            int s = s0, m = 0;
            for (int j = 0; j < 8; ++j) {
                int y0 = s & 1;
                m |= y0 << j;
                int tau = (tau8 >> j) & 1;
                s = (s >> 1) ^ (y0 ? m_tap : 0) ^ (tau ? b_tap : 0);
            }
            ym = m;
            return (uint16_t)s;
        };
        uint16_t hs[16], ht[256];
        for (int s = 0; s < 16; ++s) { int ym = 0; uint16_t nxt = rollout(s, 0, ym); hs[s] = (uint16_t)(nxt | (ym << 8)); }
        for (int t = 0; t < 256; ++t) { int ym = 0; uint16_t nxt = rollout(0, t, ym); ht[t] = (uint16_t)(nxt | (ym << 8)); }
        const float mags[4] = {0.1767f, 0.6035f, 1.0558f, 1.8525f};
        float w[4] = {0.25f * (mags[0] + mags[1] + mags[2] + mags[3]),
                      0.25f * (mags[0] - mags[1] + mags[2] - mags[3]),
                      0.25f * (mags[0] + mags[1] - mags[2] - mags[3]),
                      0.25f * (mags[0] - mags[1] - mags[2] + mags[3])};
        CK(cudaMemcpyToSymbol(c_hom_s8, hs, 16 * 2));
        CK(cudaMemcpyToSymbol(c_hom_t8, ht, 256 * 2));
        CK(cudaMemcpyToSymbol(c_walsh, w, 4 * 4));
    }

    // --- dense tensors (one upload) ---
    half* d_dense = nullptr;
    {
        FILE* f = std::fopen((dir + "/tensors.f16").c_str(), "rb");
        std::fseek(f, 0, SEEK_END);
        long bytes = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        CK(cudaMalloc(&d_dense, bytes));
        std::vector<char> buf(bytes);
        if (std::fread(buf.data(), 1, bytes, f) != (size_t)bytes) { std::fprintf(stderr, "short tensors.f16\n"); return 1; }
        std::fclose(f);
        CK(cudaMemcpy(d_dense, buf.data(), bytes, cudaMemcpyHostToDevice));
    }
    auto dense_ptr = [&](const std::string& name) -> half* {
        auto it = man.dense_off.find(name);
        if (it == man.dense_off.end()) { std::fprintf(stderr, "missing dense %s\n", name.c_str()); std::exit(1); }
        return d_dense + it->second;
    };

    // --- STC2 tensors ---
    std::map<std::string, LinearDev> linears;
    std::map<std::string, float*> sign_cache;
    auto get_signs = [&](const std::string& file, size_t nfloat) -> float* {
        auto it = sign_cache.find(file);
        if (it != sign_cache.end()) return it->second;
        float* p = (float*)load_file(dir + "/" + file, nfloat * 4);
        sign_cache[file] = p;
        return p;
    };
    for (auto& t : man.tensors) {
        LinearDev d;
        d.in = t.in; d.out = t.out; d.r = t.in / t.block_b;
        int nb = t.in / 128;
        d.A = (uint32_t*)load_file(dir + "/" + t.tag + ".A", (size_t)nb * 4 * t.out * 4);
        d.B = (uint32_t*)load_file(dir + "/" + t.tag + ".B", (size_t)nb * 4 * t.out * 4);
        d.H = (uint32_t*)load_file(dir + "/" + t.tag + ".H", (size_t)nb * t.out * 4);
        if (t.seed_q != 0) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "bf_%d_%d.bin", t.seed_q, t.block_b);
            d.bf_signs = get_signs(buf, 4 * t.block_b);
        }
        {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "rht_%d.bin", t.rht_seed);
            d.rht_signs = get_signs(buf, 256);
        }
        linears[t.tag] = d;
    }

    // --- workspace ---
    float *x_res, *x_norm, *qkv, *qbuf, *attn_out, *gate_b, *up_b, *mid_b, *tmp_bf, *logits, *inv_freq_d;
    half *x16, *kcache, *vcache;
    CK(cudaMalloc(&x_res, H * 4)); CK(cudaMalloc(&x_norm, H * 4));
    CK(cudaMalloc(&qkv, (QH + 2 * KVH) * HD * 4));
    CK(cudaMalloc(&qbuf, QH * HD * 4));
    CK(cudaMalloc(&attn_out, QH * HD * 4));
    CK(cudaMalloc(&gate_b, I * 4)); CK(cudaMalloc(&up_b, I * 4)); CK(cudaMalloc(&mid_b, I * 4));
    CK(cudaMalloc(&tmp_bf, I * 4)); CK(cudaMalloc(&x16, I * 2));
    CK(cudaMalloc(&logits, (size_t)man.vocab * 4));
    CK(cudaMalloc(&kcache, (size_t)L * KVH * MAX_SEQ * HD * 2));
    CK(cudaMalloc(&vcache, (size_t)L * KVH * MAX_SEQ * HD * 2));
    {
        std::vector<float> invf(HD / 2);
        for (int i = 0; i < HD / 2; ++i) invf[i] = powf(man.rope_theta, -2.0f * i / HD);
        CK(cudaMalloc(&inv_freq_d, invf.size() * 4));
        CK(cudaMemcpy(inv_freq_d, invf.data(), invf.size() * 4, cudaMemcpyHostToDevice));
    }
    const int GROUP = QH / KVH;
    auto pick_split = [](int n_in, int n_out) {
        int m_blocks = (n_out + 127) / 128;
        int s = (512 + m_blocks - 1) / m_blocks;
        if (s > 16) s = 16;
        int kb = n_in / 128;
        return s < kb ? s : kb;
    };

    auto do_linear = [&](const std::string& tag, const float* x, float* y) {
        const LinearDev& d = linears.at(tag);
        half* x_in = x16;
        if (d.bf_signs) {
            void* args[] = {(void*)&x, (void*)&tmp_bf, (void*)&x16, (void*)&d.bf_signs, (void*)&d.r};
            dim3 grid(d.r);
            CK(cudaLaunchCooperativeKernel((void*)butterfly_fused_kernel, grid, 128, (void**)args));
        } else {
            cast_f32_to_f16_kernel<<<(d.in + 255) / 256, 256>>>(x, x16, d.in);
        }
        (void)x_in;
        const int sk = pick_split(d.in, d.out);
        if (sk > 1) CK(cudaMemsetAsync(y, 0, (size_t)d.out * 4));
        dim3 grid((d.out + 127) / 128, sk);
        stc2_gemv_rht_kernel<<<grid, 128>>>(d.A, d.B, d.H, x16, d.rht_signs, d.rht_signs + 128, y, d.out,
                                           d.in / 128, sk);
    };

    // prompt ids
    std::vector<int> prompt;
    {
        FILE* f = std::fopen(argv[2], "r");
        if (!f) { std::fprintf(stderr, "cannot open prompt file\n"); return 1; }
        int v;
        while (std::fscanf(f, "%d", &v) == 1) prompt.push_back(v);
        std::fclose(f);
    }
    std::vector<int> generated;
    int pos = 0;
    const bool dbg = std::getenv("STC2_DEBUG") != nullptr;
    auto dump4 = [&](const char* label, const float* buf) {
        float v[4];
        CK(cudaMemcpy(v, buf, 16, cudaMemcpyDeviceToHost));
        std::fprintf(stderr, "DBG %s: %.6g %.6g %.6g %.6g\n", label, v[0], v[1], v[2], v[3]);
    };
    auto step = [&](int token) -> int {
        char tag[64];
        embed_kernel<<<(H + 255) / 256, 256>>>(dense_ptr("embed"), x_res, token, H);
        if (dbg && pos == 0) dump4("embed", x_res);
        for (int li = 0; li < L; ++li) {
            std::snprintf(tag, sizeof(tag), "l%d_in_norm", li);
            rmsnorm_kernel<<<1, 256>>>(x_res, dense_ptr(tag), x_norm, H, man.eps);
            if (dbg && pos == 0 && li == 0) dump4("x_norm", x_norm);
            std::snprintf(tag, sizeof(tag), "l%d_q_proj", li); do_linear(tag, x_norm, qkv);
            if (dbg && pos == 0 && li == 0) {
                dump4("q_out", qkv);
                half hv[4];
                CK(cudaMemcpy(hv, x16, 8, cudaMemcpyDeviceToHost));
                std::fprintf(stderr, "DBG x16_qin: %.6g %.6g %.6g %.6g\n", (double)__half2float(hv[0]),
                             (double)__half2float(hv[1]), (double)__half2float(hv[2]), (double)__half2float(hv[3]));
            }
            std::snprintf(tag, sizeof(tag), "l%d_k_proj", li); do_linear(tag, x_norm, qkv + QH * HD);
            std::snprintf(tag, sizeof(tag), "l%d_v_proj", li); do_linear(tag, x_norm, qkv + (QH + KVH) * HD);
            std::snprintf(tag, sizeof(tag), "l%d_q_norm", li);
            half* qn = dense_ptr(tag);
            std::snprintf(tag, sizeof(tag), "l%d_k_norm", li);
            half* kn = dense_ptr(tag);
            qk_norm_rope_kernel<<<QH, 128>>>(qkv, qn, qbuf, nullptr, inv_freq_d, pos, HD, MAX_SEQ);
            half* kbase = kcache + (size_t)li * KVH * MAX_SEQ * HD;
            qk_norm_rope_kernel<<<KVH, 128>>>(qkv + QH * HD, kn, nullptr, kbase, inv_freq_d, pos, HD, MAX_SEQ);
            // v: plain copy into cache (no norm/rope)
            v_copy_kernel<<<KVH, 128>>>(qkv + (QH + KVH) * HD, vcache + (size_t)li * KVH * MAX_SEQ * HD, pos, HD,
                                        MAX_SEQ);
            attention_kernel<<<(QH + 3) / 4, 128>>>(qbuf, kbase, vcache + (size_t)li * KVH * MAX_SEQ * HD,
                                                     attn_out, QH, pos + 1, HD, MAX_SEQ, GROUP);
            if (dbg && pos == 0 && li == 0) dump4("attn_out", attn_out);
            std::snprintf(tag, sizeof(tag), "l%d_o_proj", li); do_linear(tag, attn_out, x_norm);
            if (dbg && pos == 0 && li == 0) dump4("o_out", x_norm);
            add_inplace_kernel<<<(H + 255) / 256, 256>>>(x_res, x_norm, H);
            std::snprintf(tag, sizeof(tag), "l%d_post_norm", li);
            rmsnorm_kernel<<<1, 256>>>(x_res, dense_ptr(tag), x_norm, H, man.eps);
            std::snprintf(tag, sizeof(tag), "l%d_gate_proj", li); do_linear(tag, x_norm, gate_b);
            if (dbg && pos == 0 && li == 0) dump4("gate_out", gate_b);
            std::snprintf(tag, sizeof(tag), "l%d_up_proj", li); do_linear(tag, x_norm, up_b);
            silu_mul_kernel<<<(I + 255) / 256, 256>>>(gate_b, up_b, mid_b, I);
            std::snprintf(tag, sizeof(tag), "l%d_down_proj", li); do_linear(tag, mid_b, x_norm);
            add_inplace_kernel<<<(H + 255) / 256, 256>>>(x_res, x_norm, H);
            if (dbg && pos == 0 && li == 0) dump4("after_layer0", x_res);
        }
        rmsnorm_kernel<<<1, 256>>>(x_res, dense_ptr("final_norm"), x_norm, H, man.eps);
        if (dbg && pos == 0) dump4("final_norm", x_norm);
        half* lm_ptr = man.dense_off.count("lm_head") ? dense_ptr("lm_head") : dense_ptr("embed");
        lm_head_kernel<<<(man.vocab + 3) / 4, 128>>>(lm_ptr, x_norm, logits, man.vocab, H);
        std::vector<float> hlog(man.vocab);
        CK(cudaMemcpy(hlog.data(), logits, (size_t)man.vocab * 4, cudaMemcpyDeviceToHost));
        int best = 0;
        for (int i = 1; i < man.vocab; ++i) if (hlog[i] > hlog[best]) best = i;
        return best;
    };

    // prefill (step-by-step) + generate. Invariant: step(token) feeds `token`
    // at position `pos` (cache/rope) and returns the next-token prediction;
    // caller advances pos after each feed.
    CK(cudaDeviceSynchronize());
    int next_tok = -1;
    for (int t : prompt) {
        next_tok = step(t);
        if (check_mode) std::printf("argmax %d\n", next_tok);
        ++pos;
    }
    CK(cudaDeviceSynchronize());
    {
        auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t0 = now();
        for (int i = 0; i < n_new; ++i) {
            generated.push_back(next_tok);
            if (check_mode) std::printf("gen %d\n", next_tok);
            next_tok = step(next_tok);
            ++pos;
        }
        CK(cudaDeviceSynchronize());
        double dt = now() - t0;
        std::printf("generated %d tokens in %.3f s (%.1f tok/s)\n", n_new, dt, n_new / dt);
    }
    std::printf("ids:");
    for (int g : generated) std::printf(" %d", g);
    std::printf("\n");
    return 0;
}
