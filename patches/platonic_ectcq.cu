// Shared-memory nu=8 (256-state) RD-Lagrangian ECTCQ CUDA kernels.
// Compiled in-memory via NVRTC (zero .so binaries on disk, zero nvcc needed).
// Symmetric 4-coset lattice D_c = delta * (4k + off_c), off = [0, 1, 2, -1],
// Ungerboeck optimal free-distance polynomials (0561, 0753).

typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned int uint32_t;

static __device__ __forceinline__ int parity9(int w) {
    return __popc(w) & 1;
}

static __device__ __forceinline__ int coset_nu8(int s, int a) {
    // g0 = 0o561 = 369, g1 = 0o753 = 491
    int w = (a << 8) | s;
    return (parity9(w & 491) << 1) | parity9(w & 369);
}

template <int MODE>
__device__ __forceinline__ void ectcq_nu8_body(
    const float* __restrict__ X,
    int M, int T,
    float delta, float lam,
    const float* __restrict__ len_k,
    int kmax,
    const float* __restrict__ var_m,
    const float* __restrict__ logZ,
    const float* __restrict__ ru0,
    const float* __restrict__ ru1,
    float* __restrict__ U_out,
    int16_t* __restrict__ k_out,
    uint8_t* __restrict__ cs_out,
    uint8_t* __restrict__ prev_out,
    uint8_t* __restrict__ u_out
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int s = threadIdx.x;

    const float offs[4] = {0.0f, 1.0f, 2.0f, -1.0f};
    const int p0 = s >> 1;
    const int p1 = p0 | 128;
    const int c0 = coset_nu8(s, 0);
    const int c1 = coset_nu8(s, 1);
    const float r0 = ru0[s];
    const float r1 = ru1[s];

    extern __shared__ unsigned char smem[];
    float* cost_cur = reinterpret_cast<float*>(smem);
    float* cost_nxt = cost_cur + 256;
    float* e_coset  = cost_nxt + 256;
    int*   k_best_t = reinterpret_cast<int*>(e_coset + 4);
    uint32_t* bp_sh = reinterpret_cast<uint32_t*>(k_best_t + 4);
    int16_t* k_hist = reinterpret_cast<int16_t*>(bp_sh + T * 8);

    cost_cur[s] = (s == 0) ? 0.0f : 1e20f;
    __syncthreads();

    const float* x_row = X + (size_t)m * T;
    const float inv_delta = 1.0f / delta;
    float inv_2ln2_var = 0.0f;
    float lz0 = 0.0f, lz1 = 0.0f, lz2 = 0.0f, lz3 = 0.0f;
    if (MODE == 1) {
        float vm = fmaxf(var_m[m], 1e-12f);
        inv_2ln2_var = 1.0f / (1.3862943611198906f * vm);
        lz0 = logZ[m * 4 + 0];
        lz1 = logZ[m * 4 + 1];
        lz2 = logZ[m * 4 + 2];
        lz3 = logZ[m * 4 + 3];
    }

    int stride_k = 2 * kmax + 1;

    for (int t = 0; t < T; ++t) {
        if (s < 4) {
            int c = s;
            float x = x_row[t];
            float off = offs[c];
            float best_c = 1e30f;
            int best_k = 0;
            if (MODE == 0) {
                int k0 = (int)rintf((x * inv_delta - off) * 0.25f);
                int cands[8] = {k0 - 2, k0 - 1, k0, k0 + 1, k0 + 2, -1, 0, 1};
                const float* lk_c = len_k + c * stride_k;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int kv = cands[j];
                    if (kv < -kmax) kv = -kmax;
                    if (kv > kmax) kv = kmax;
                    float y = delta * (4.0f * (float)kv + off);
                    float d = x - y;
                    float jc = d * d + lam * lk_c[kv + kmax];
                    if (jc < best_c) {
                        best_c = jc;
                        best_k = kv;
                    }
                }
            } else {
                float lz = (c == 0) ? lz0 : (c == 1 ? lz1 : (c == 2 ? lz2 : lz3));
                int k0 = (int)rintf((x * inv_delta - off) * 0.25f);
                int cands[6] = {k0 - 2, k0 - 1, k0, k0 + 1, k0 + 2, 0};
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    int kv = cands[j];
                    float y = delta * (4.0f * (float)kv + off);
                    float d = x - y;
                    float lk = y * y * inv_2ln2_var + lz;
                    float jc = d * d + lam * lk;
                    if (jc < best_c) {
                        best_c = jc;
                        best_k = kv;
                    }
                }
            }
            e_coset[c] = best_c;
            k_hist[t * 4 + c] = (int16_t)best_k;
        }
        __syncthreads();

        float v0 = cost_cur[p0] + e_coset[c0] + r0;
        float v1 = cost_cur[p1] + e_coset[c1] + r1;
        bool tk = (v1 < v0);
        cost_nxt[s] = tk ? v1 : v0;
        unsigned mask = __ballot_sync(0xffffffffu, tk);
        if ((s & 31) == 0) {
            bp_sh[t * 8 + (s >> 5)] = mask;
        }
        __syncthreads();

        cost_cur[s] = cost_nxt[s];
        __syncthreads();
    }

    if (s == 0) {
        int cur = 0;
        float best = cost_cur[0];
        for (int i = 1; i < 256; ++i) {
            if (cost_cur[i] < best) {
                best = cost_cur[i];
                cur = i;
            }
        }
        size_t base = (size_t)m * T;
        for (int t = T - 1; t >= 0; --t) {
            uint32_t word = bp_sh[t * 8 + (cur >> 5)];
            int a = (int)((word >> (cur & 31)) & 1u);
            int prev = (cur >> 1) | (a << 7);
            int cs = coset_nu8(cur, a);
            int16_t kv = k_hist[t * 4 + cs];
            float y = delta * (4.0f * (float)kv + offs[cs]);
            U_out[base + t] = y;
            if (k_out) k_out[base + t] = kv;
            if (cs_out) cs_out[base + t] = (uint8_t)cs;
            if (prev_out) prev_out[base + t] = (uint8_t)prev;
            if (u_out) u_out[base + t] = (uint8_t)(cur & 1);
            cur = prev;
        }
    }
}

extern "C" __global__ void ectcq_nu8_emp_kernel(
    const float* __restrict__ X,
    int M, int T,
    float delta, float lam,
    const float* __restrict__ len_k,
    int kmax,
    const float* __restrict__ ru0,
    const float* __restrict__ ru1,
    float* __restrict__ U_out,
    int16_t* __restrict__ k_out,
    uint8_t* __restrict__ cs_out,
    uint8_t* __restrict__ prev_out,
    uint8_t* __restrict__ u_out
) {
    ectcq_nu8_body<0>(X, M, T, delta, lam, len_k, kmax, nullptr, nullptr, ru0, ru1,
                      U_out, k_out, cs_out, prev_out, u_out);
}

extern "C" __global__ void ectcq_nu8_gauss_kernel(
    const float* __restrict__ X,
    int M, int T,
    float delta, float lam,
    const float* __restrict__ var_m,
    const float* __restrict__ logZ,
    const float* __restrict__ ru0,
    const float* __restrict__ ru1,
    float* __restrict__ U_out,
    uint8_t* __restrict__ cs_out
) {
    ectcq_nu8_body<1>(X, M, T, delta, lam, nullptr, 0, var_m, logZ, ru0, ru1,
                      U_out, nullptr, cs_out, nullptr, nullptr);
}
