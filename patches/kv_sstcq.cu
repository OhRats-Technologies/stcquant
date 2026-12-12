#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace opq::cuda_kernels {

namespace {

// Rate-1/2 systematic feedback Ungerboeck trellis (nu=6, S=64 states):
// parity y0 = s & 1, input bit b in {0, 1}, next state ns = (s >> 1) ^ (y0 * 0x20) ^ (b * 0x0c),
// coset c = (b << 1) | y0 in {0, 1, 2, 3}.
__device__ __forceinline__ int sstcq64_next_state(int s, int b) {
    const int y0 = s & 1;
    return (s >> 1) ^ (y0 * 0x20) ^ (b * 0x0c);
}

__device__ __forceinline__ float snap_coset_half_int(float z, int coset) {
    const float off = 0.5f + (float) coset;
    return 4.0f * floorf((z - off) * 0.25f + 0.5f) + off;
}

__global__ void sstcq64_viterbi_kernel(const float* __restrict__ src,
                                       float* __restrict__ dst,
                                       int64_t n_rows,
                                       int dim,
                                       float target_rms) {
    const int64_t row = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;
    const float* x_row = src + row * dim;
    float* y_row = dst + row * dim;

    float sum_sq = 1e-20f;
    for (int t = 0; t < dim; ++t) {
        const float v = x_row[t];
        sum_sq += v * v;
    }
    const float scale_in = (target_rms * sqrtf((float) dim)) / sqrtf(sum_sq);

    constexpr int S = 64;
    constexpr float INF = 1e30f;
    float cost[S];
    for (int s = 0; s < S; ++s) cost[s] = INF;
    cost[0] = 0.0f;

    uint8_t bp[1024][S];
    const int T = (dim < 1024) ? dim : 1024;
    for (int t = 0; t < T; ++t) {
        const float z = x_row[t] * scale_in;
        const float d[4] = {
            (z - snap_coset_half_int(z, 0)) * (z - snap_coset_half_int(z, 0)),
            (z - snap_coset_half_int(z, 1)) * (z - snap_coset_half_int(z, 1)),
            (z - snap_coset_half_int(z, 2)) * (z - snap_coset_half_int(z, 2)),
            (z - snap_coset_half_int(z, 3)) * (z - snap_coset_half_int(z, 3)),
        };
        float next_c[S];
        for (int s = 0; s < S; ++s) next_c[s] = INF;
        for (int s = 0; s < S; ++s) {
            const float c_cur = cost[s];
            if (c_cur >= INF * 0.5f) continue;
            const int y0 = s & 1;
            for (int b = 0; b < 2; ++b) {
                const int ns = sstcq64_next_state(s, b);
                const int coset = (b << 1) | y0;
                const float cand = c_cur + d[coset];
                if (cand < next_c[ns]) {
                    next_c[ns] = cand;
                    bp[t][ns] = (uint8_t) ((s << 2) | coset);
                }
            }
        }
        for (int s = 0; s < S; ++s) cost[s] = next_c[s];
    }

    int best_s = 0;
    float best_cost = cost[0];
    for (int s = 1; s < S; ++s) {
        if (cost[s] < best_cost) {
            best_cost = cost[s];
            best_s = s;
        }
    }

    float u_path[1024];
    float dot_xu = 1e-20f;
    float norm_u2 = 1e-20f;
    int cur_s = best_s;
    for (int t = T - 1; t >= 0; --t) {
        const uint8_t code = bp[t][cur_s];
        const int coset = code & 0x3;
        const int prev_s = code >> 2;
        const float z = x_row[t] * scale_in;
        const float u_val = snap_coset_half_int(z, coset);
        u_path[t] = u_val;
        dot_xu += x_row[t] * u_val;
        norm_u2 += u_val * u_val;
        cur_s = prev_s;
    }

    const float s_out = dot_xu / norm_u2;
    for (int t = 0; t < T; ++t) y_row[t] = s_out * u_path[t];
}

}  // namespace

extern "C" void launch_sstcq64_viterbi(const float* src,
                                      float* dst,
                                      int64_t n_rows,
                                      int dim,
                                      float target_rms,
                                      cudaStream_t stream) {
    if (n_rows <= 0 || dim <= 0) return;
    const int block = 128;
    const int grid = (int) ((n_rows + block - 1) / block);
    sstcq64_viterbi_kernel<<<grid, block, 0, stream>>>(src, dst, n_rows, dim, target_rms);
}

}  // namespace opq::cuda_kernels
