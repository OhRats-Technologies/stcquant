// Parallel 32-bit byte-renormalized conditional rANS encoder & decoder for nu=8 ECTCQ.
// Compiled in-memory via NVRTC (zero .so binaries on disk).
// Contexts:
//   u_t in {0, 1} conditioned on prev_state in 0..255 (12-bit freq_u0[256] in [1, 4095])
//   k_idx in 0..stride_k-1 conditioned on coset cs in 0..3 (k_bits-bit freq_k, cum_k, lut_k;
//   k_bits = 16 for new packs, 12 for packs written before the alphabet fix).
// State invariant: x in [2^23, 2^31); a symbol coded at precision b bits renormalizes
// while x >= 2^(31 - b) * f. Symbols with zero frequency are never coded.

typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

static __device__ __forceinline__ int parity9_r(int w) {
    return __popc(w) & 1;
}

static __device__ __forceinline__ int coset_nu8_r(int s, int a) {
    int w = (a << 8) | s;
    return (parity9_r(w & 491) << 1) | parity9_r(w & 369);
}

static __device__ __forceinline__ uint32_t rans_enc_sym(
    uint32_t state, uint32_t f, uint32_t c, int bits, uint8_t* dst, int& pos, int cap
) {
    uint64_t x_max = (1ULL << (31 - bits)) * (uint64_t)f;  // ((1<<23)>>bits)<<8 * f
    while ((uint64_t)state >= x_max) {
        if (pos < cap) dst[pos] = (uint8_t)(state & 0xFFu);
        pos++;
        state >>= 8;
    }
    return ((state / f) << bits) + (state % f) + c;
}

extern "C" __global__ void rans_encode_kernel(
    const uint8_t* __restrict__ u_buf,      // (M, T)
    const uint8_t* __restrict__ prev_buf,   // (M, T)
    const int16_t* __restrict__ k_buf,      // (M, T)
    const uint8_t* __restrict__ cs_buf,     // (M, T)
    int M, int T, int kmax, int stride_k, int k_bits, int n_lanes,
    const uint16_t* __restrict__ freq_u0,   // (256,) in [1, 4095]
    const uint32_t* __restrict__ freq_k,    // (4, stride_k), sums to 2^k_bits per coset
    const uint32_t* __restrict__ cum_k,     // (4, stride_k)
    uint8_t* __restrict__ lane_buf,         // (n_lanes, max_lane_bytes)
    int max_lane_bytes,
    uint32_t* __restrict__ lane_states,     // (n_lanes,)
    uint32_t* __restrict__ lane_lengths     // (n_lanes,)
) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= n_lanes) return;

    int m0 = (int)(((long long)lane * M) / n_lanes);
    int m1 = (int)(((long long)(lane + 1) * M) / n_lanes);
    uint8_t* dst = lane_buf + (size_t)lane * max_lane_bytes;

    uint32_t state = (1u << 23);
    int pos = 0;

    for (int m = m1 - 1; m >= m0; --m) {
        size_t base = (size_t)m * T;
        for (int t = T - 1; t >= 0; --t) {
            int cs = (int)cs_buf[base + t];
            int k_idx = (int)k_buf[base + t] + kmax;
            uint32_t fk = (uint32_t)freq_k[cs * stride_k + k_idx];
            uint32_t ck = (uint32_t)cum_k[cs * stride_k + k_idx];
            state = rans_enc_sym(state, fk, ck, k_bits, dst, pos, max_lane_bytes);

            int pv = (int)prev_buf[base + t];
            int ub = (int)u_buf[base + t];
            uint32_t f0 = (uint32_t)freq_u0[pv];
            uint32_t fu = ub ? (4096u - f0) : f0;
            uint32_t cu = ub ? f0 : 0u;
            state = rans_enc_sym(state, fu, cu, 12, dst, pos, max_lane_bytes);
        }
    }

    // Reverse emitted bytes in-place so decoder reads forward
    int actual = (pos <= max_lane_bytes) ? pos : max_lane_bytes;
    for (int i = 0; i < actual / 2; ++i) {
        uint8_t tmp = dst[i];
        dst[i] = dst[actual - 1 - i];
        dst[actual - 1 - i] = tmp;
    }
    lane_states[lane] = state;
    lane_lengths[lane] = (uint32_t)pos;  // > max_lane_bytes signals overflow
}

extern "C" __global__ void rans_decode_kernel(
    const uint8_t* __restrict__ payload,    // concatenated lane bytes
    const uint32_t* __restrict__ lane_offs, // (n_lanes + 1,)
    const uint32_t* __restrict__ lane_states,
    int M, int T, int kmax, int stride_k, int k_bits, int n_lanes,
    float delta,
    const uint16_t* __restrict__ freq_u0,   // (256,)
    const uint32_t* __restrict__ freq_k,    // (4, stride_k)
    const uint32_t* __restrict__ cum_k,     // (4, stride_k)
    const uint16_t* __restrict__ lut_k,     // (4, 2^k_bits)
    float* __restrict__ U_out               // (M, T)
) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= n_lanes) return;

    const float offs[4] = {0.0f, 1.0f, 2.0f, -1.0f};
    int m0 = (int)(((long long)lane * M) / n_lanes);
    int m1 = (int)(((long long)(lane + 1) * M) / n_lanes);

    uint32_t state = lane_states[lane];
    uint32_t p = lane_offs[lane];
    uint32_t p_end = lane_offs[lane + 1];

    for (int m = m0; m < m1; ++m) {
        size_t base = (size_t)m * T;
        int prev = 0;
        for (int t = 0; t < T; ++t) {
            // Decode u_t | prev
            uint32_t slot_u = state & 4095u;
            uint32_t f0 = (uint32_t)freq_u0[prev];
            int ub = (slot_u >= f0) ? 1 : 0;
            uint32_t fu = ub ? (4096u - f0) : f0;
            uint32_t cu = ub ? f0 : 0u;
            state = fu * (state >> 12) + slot_u - cu;
            while (state < (1u << 23) && p < p_end) {
                state = (state << 8) | (uint32_t)payload[p++];
            }

            int cur = ((prev << 1) & 255) | ub;
            int a = (prev >> 7) & 1;
            int cs = coset_nu8_r(cur, a);

            // Decode k_idx | cs
            uint32_t k_mask = (1u << k_bits) - 1u;
            uint32_t slot_k = state & k_mask;
            uint32_t k_idx = (uint32_t)lut_k[(size_t)cs * (k_mask + 1u) + slot_k];
            uint32_t fk = freq_k[cs * stride_k + k_idx];
            uint32_t ck = cum_k[cs * stride_k + k_idx];
            state = fk * (state >> k_bits) + slot_k - ck;
            while (state < (1u << 23) && p < p_end) {
                state = (state << 8) | (uint32_t)payload[p++];
            }

            int kv = (int)k_idx - kmax;
            U_out[base + t] = delta * (4.0f * (float)kv + offs[cs]);
            prev = cur;
        }
    }
}
