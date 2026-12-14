// STC2 delay coordinates for a rotated, blockwise INT8 activation.
// Each uint32 stores 16 pairs (a,u), least significant pair first.
// Words are tiled across warp-sized row groups, scales are contiguous across rows.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

struct stc2_source {
    half scale;
    uint8_t state, pad, a[16], b[16];
};
static_assert(sizeof(stc2_source) == 36);

static __device__ __forceinline__ uint32_t spread16(uint32_t x) {
    x = (x | (x << 8)) & 0x00ff00ff;
    x = (x | (x << 4)) & 0x0f0f0f0f;
    x = (x | (x << 2)) & 0x33333333;
    return (x | (x << 1)) & 0x55555555;
}

static __device__ __forceinline__ uint32_t delay(const uint32_t *v, int i, int shift) {
    const int j = (i + 4 - shift/32) % 4;
    return __funnelshift_l(v[(j+3)%4], v[j], shift%32);
}

static __device__ __forceinline__ size_t offset(int k, int row, int rows, int word) {
    const int first = row & ~31;
    return ((size_t)k * rows + first) * 8 + word * min(32, rows - first) + row - first;
}

// Convert once at load time. A non-closing source must not be consumed.
static __global__ void pack_delay(const stc2_source *src, uint32_t *words, half *scales,
                                 int rows, int blocks, int *bad) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int k = blockIdx.y;
    const auto &x = src[(size_t)row * blocks + k];
    constexpr unsigned history[] = {0,10,13,7,6,12,11,1,3,9,14,4,5,15,8,2};
    const unsigned init = history[x.state & 15];
    scales[(size_t)k * rows + row] = x.scale;
    uint32_t a[4], t[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t b;
        memcpy(&a[i], x.a + 4*i, 4);
        memcpy(&b, x.b + 4*i, 4);
        t[i] = a[i] ^ b;
    }
    // P = 1+D^3+D^4, P^32 = D^96, so P^-1 = D^32 P^31.
    // Each round multiplies by P^(2^j) over F2, with no bitwise recurrence.
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        uint32_t next[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            next[i] = t[i] ^ delay(t, i, 3 << j) ^ delay(t, i, 4 << j);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) t[i] = next[i];
    }
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const int shift = 16 * (w%2);
        const unsigned lo = (a[w/2] >> shift) & 65535;
        const unsigned hi = (t[(w/2+3)%4] >> shift) & 65535;
        words[offset(k, row, rows, w)] = spread16(lo) | (spread16(hi) << 1);
    }
    if ((__brev(t[2]) & 15) != init || x.state >= 16) atomicAdd(bad, 1);
}

static __device__ __forceinline__ int dot16(uint32_t prev, uint32_t v, const int *x, int acc) {
    const unsigned d1 = __funnelshift_l(prev, v, 2);
    const unsigned d2 = __funnelshift_l(prev, v, 4);
    const unsigned d3 = __funnelshift_l(prev, v, 6);
    const unsigned d4 = __funnelshift_l(prev, v, 8);
    // D is a one-symbol cyclic delay. b = a xor (1+D^3+D^4)u.
    const unsigned b = (v << 1) ^ v ^ d3 ^ d4;
    const unsigned ab = (v & 0x55555555u) | (b & 0xaaaaaaaau);
    const unsigned neg = v ^ ((d1 ^ d2 ^ d3) >> 1);
    // One 3-bit selector per nibble. PRMT reads the signed integer alphabet.
    const unsigned even = (ab & 0x33333333u) | ((neg << 2) & 0x44444444u);
    const unsigned odd = ((ab >> 2) & 0x33333333u) | (neg & 0x44444444u);
    constexpr unsigned pos = 0x7f48290c, minus = 0x81b8d7f4;
    acc = __dp4a((int)__byte_perm(pos, minus, even), x[0], acc);
    acc = __dp4a((int)__byte_perm(pos, minus, odd), x[1], acc);
    acc = __dp4a((int)__byte_perm(pos, minus, even >> 16), x[2], acc);
    return __dp4a((int)__byte_perm(pos, minus, odd >> 16), x[3], acc);
}

template<bool single>
static __global__ void delay_gemv(const uint32_t *__restrict__ words, const half *__restrict__ scales,
                                  const int *__restrict__ x, const float *__restrict__ xs,
                                  float *out, int rows, int blocks) {
    __shared__ int activation[32];
    if constexpr (single) {
        if (threadIdx.x < 32) activation[threadIdx.x] = x[blockIdx.y*32 + threadIdx.x];
        __syncthreads();
    }
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0;
    for (int k = blockIdx.y; k < blocks; k += gridDim.y) {
        uint32_t v[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            v[w] = words[offset(k, row, rows, w)];
        }
        int acc = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            acc = dot16(v[(w+7)%8], v[w], (single ? activation : x + k*32) + w*4, acc);
        }
        sum = fmaf((float)acc, (__half2float(scales[(size_t)k * rows + row]) * (1.8525f/127)) * xs[k], sum);
        if constexpr (single) break;
    }
    if (gridDim.y == 1) out[row] = sum;
    else atomicAdd(out + row, sum);
}

extern "C" void stc2_pack_delay(const stc2_source *src, uint32_t *words, half *scales,
                               int rows, int blocks, int *bad, cudaStream_t stream) {
    pack_delay<<<dim3((rows+127)/128, blocks),128,0,stream>>>(src, words, scales, rows, blocks, bad);
}

// x is packed in groups of eight INT8 values ordered [0,2,4,6,1,3,5,7].
extern "C" void stc2_delay_gemv(const uint32_t *words, const half *scales, const int *x,
                               const float *xs, float *out, int rows, int blocks,
                               int splits, cudaStream_t stream) {
    if (splits > 1) cudaMemsetAsync(out, 0, (size_t)rows * sizeof(float), stream);
    if (splits == blocks) {
        delay_gemv<true><<<dim3((rows+127)/128,splits),128,0,stream>>>(words, scales, x, xs, out, rows, blocks);
    } else {
        delay_gemv<false><<<dim3((rows+127)/128,splits),128,0,stream>>>(words, scales, x, xs, out, rows, blocks);
    }
}
