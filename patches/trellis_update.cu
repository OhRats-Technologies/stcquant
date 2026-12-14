// One warp per 128 weights. The two half-warps search opposite polarities.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr unsigned full = 0xffffffffu;
struct Scratch {
    float z[128];
    unsigned back[128];
    uint8_t coset[2][128];
};

__device__ float sum32(float x) {
    #pragma unroll
    for (int d = 16; d; d /= 2) x += __shfl_xor_sync(full, x, d);
    return x;
}

struct Vec {
    float a[4];
    __device__ float maxabs() const {
        float x = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) x = fmaxf(x, fabsf(a[i]));
        #pragma unroll
        for (int d = 16; d; d /= 2) x = fmaxf(x, __shfl_xor_sync(full, x, d));
        return x;
    }
};

__device__ int8_t quant8(float x, float step) {
    return step == 0 ? 0 : (int8_t)max(-127, min(127, __float2int_rn(x/step)));
}

// Two predecessor states per destination. The incoming cosets are c and c xor 2.
__device__ int search(Scratch &s, int lane, const float *mags) {
    const int dst = lane & 15, sign = lane >> 4;
    const int y = dst >> 3;
    const int tau = ((dst >> 2) & 1) ^ y;
    const int p = ((dst ^ (y*12) ^ (tau*7)) << 1) | y;
    const int c = (3*y) ^ (2*tau);
    const float a0 = mags[c], b0 = mags[3-c], a1 = mags[c^2], b1 = mags[3-(c^2)];
    int boundary = 0;
    bool closed = false;
    // A failed wrap needs a second pass pinned to zero, as in the Turbo encoder.
    for (int pass = 0; pass < 2; ++pass) {
        float cost = (pass && dst) ? 1.e20f : 0.f;
        for (int i = pass ? 0 : -16; i < 128; ++i) {
            float x = s.z[i & 127];
            if (sign) x = -x;
            const float u = fminf(fabsf(x-a0), fabsf(x+b0));
            const float v = fminf(fabsf(x-a1), fabsf(x+b1));
            const float left = __shfl_sync(full, cost, p, 16) + u*u;
            const float right = __shfl_sync(full, cost, p^14, 16) + v*v;
            cost = fminf(left, right);
            const unsigned bp = __ballot_sync(full, right < left);
            if (i >= 0 && lane == 0) s.back[i] = bp;
        }
        float best = cost;
        #pragma unroll
        for (int d = 8; d; d /= 2) best = fminf(best, __shfl_xor_sync(full, best, d));
        const unsigned wins = __ballot_sync(full, cost == best);
        const int end = pass ? 0 : __ffs(wins >> (16*sign)) - 1;
        __syncwarp();
        int cur = end;
        for (int i = 127; i >= 0; --i) {
            const int branch = (s.back[i] >> (cur + 16*sign)) & 1;
            const int parity = cur >> 3;
            const int t = ((cur >> 2) & 1) ^ parity ^ branch;
            if (dst == 0 && !closed) s.coset[sign][i] = ((3*parity) ^ (2*t));
            cur = ((cur ^ (parity*12) ^ (t*7)) << 1) | parity;
        }
        if (!closed) boundary = end;
        closed |= cur == end;
        __syncwarp();
        if (__all_sync(full, closed)) break;
    }
    return boundary;
}

struct Fit {
    float scale, cost;
};

__device__ float energy(const Vec &shape, float scale, const Vec &x, const Vec &metric) {
    float err = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float d = x.a[i] - scale*shape.a[i];
        err += metric.a[i]*d*d;
    }
    return sum32(err);
}

__device__ Fit fit(const Vec &shape, const Vec &x, const Vec &metric) {
    float dot = 0, norm = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u = shape.a[i] * metric.a[i];
        dot += u*x.a[i];
        norm += u*shape.a[i];
    }
    const float scale = __half2float(__float2half(sum32(dot)/sum32(norm)));
    return {scale, energy(shape, scale, x, metric)};
}

template<bool compact>
__global__ void update(const float *weights, const float *grad, void *m, void *v, void *res,
                       float *scales, unsigned *words, half *gain, uint8_t *initial,
                       const float *mags, const int *hom_s, const int *hom_t,
                       float *movement, int n, float lr, float b1, float b2,
                       float eps, float decay, float bc1, float bc2) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;
    const int lane = threadIdx.x;
    __shared__ Scratch scratch[4];
    Scratch &s = scratch[threadIdx.y];
    Vec x, metric, mom, var;
    float ss = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = row*128 + lane + i*32;
        const float g = grad[k];
        const float mi = compact ? ((int8_t*)m)[k]*scales[row] : ((float*)m)[k];
        const float vi = compact ? __half2float(((half*)v)[k])*scales[n+row] : ((float*)v)[k];
        const float r = compact ? ((int8_t*)res)[k]*scales[2*n+row] : __half2float(((half*)res)[k]);
        mom.a[i] = mi + (1-b1)*(g-mi);
        var.a[i] = b2*vi + (1-b2)*g*g;
        metric.a[i] = sqrtf(var.a[i]/bc2) + eps;
        x.a[i] = weights[k]*(1-lr*decay) - (lr/bc1)*mom.a[i]/metric.a[i] + r;
        ss += x.a[i]*x.a[i];
    }
    const float inv = sqrtf(128.f)/fmaxf(sqrtf(sum32(ss)), 1.e-12f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) s.z[lane+i*32] = x.a[i]*inv;
    __syncwarp();
    const int end = search(s, lane, mags);
    Vec paths[2], old;
    unsigned symbols[2][4];
    float errors[2];
    #pragma unroll
    for (int sign = 0; sign < 2; ++sign) {
        float dot = 0, norm = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = lane+i*32;
            const int c = s.coset[sign][k];
            const bool positive = (sign ? -s.z[k] : s.z[k]) >= 0.5f*(mags[c]-mags[3-c]);
            symbols[sign][i] = positive ? c : 3-c;
            const float a = positive ? mags[c] : -mags[3-c];
            paths[sign].a[i] = a;
            dot += a*x.a[i];
            norm += a*a;
        }
        dot = sum32(dot);
        errors[sign] = dot*dot/sum32(norm);
    }
    const int sign = errors[1] > errors[0];
    const int new_state = __shfl_sync(full, end, sign*16);
    Vec candidate;
    int state = initial[row];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        candidate.a[i] = sign ? paths[1].a[i] : paths[0].a[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned w = words[(2*i+j/2)*n+row] >> (16*(j%2));
            unsigned t = (w ^ (w >> 1)) & 0x5555;
            t = (t | (t >> 1)) & 0x3333;
            t = (t | (t >> 2)) & 0x0f0f;
            const int pair = hom_s[state] ^ hom_t[(t | (t >> 4)) & 255];
            state = pair & 15;
            if (lane/8 == j) {
                const int mag = (w >> (2*(lane%8))) & 3;
                old.a[i] = ((mag ^ (pair >> (8+lane%8))) & 1) ? -mags[mag] : mags[mag];
            }
        }
    }
    const float original = __half2float(gain[row]);
    const float cost = energy(old, original, x, metric);
    const Fit refit = fit(old, x, metric), proposal = fit(candidate, x, metric);
    const bool take = proposal.cost < fminf(cost, refit.cost);
    const float chosen = take ? proposal.scale : (refit.cost < cost ? refit.scale : original);
    Vec residual;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        residual.a[i] = x.a[i] - chosen*(take ? candidate.a[i] : old.a[i]);
        unsigned w = (sign ? symbols[1][i] : symbols[0][i]) << (2*(lane%16));
        #pragma unroll
        for (int d = 8; d; d /= 2) w |= __shfl_xor_sync(full, w, d);
        if (take && lane%16 == 0) words[(2*i+lane/16)*n + row] = w;
    }
    float sm = 0, sv = 0, sr = 0;
    if constexpr (compact) {
        sm = mom.maxabs()/127;
        sv = var.maxabs();
        sr = residual.maxabs()/127;
        if (lane == 0) {
            scales[row] = sm;
            scales[n+row] = sv;
            scales[2*n+row] = sr;
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = row*128 + lane + i*32;
        if constexpr (compact) {
            ((int8_t*)m)[k] = quant8(mom.a[i], sm);
            ((half*)v)[k] = __float2half(sv == 0 ? 0 : var.a[i]/sv);
            ((int8_t*)res)[k] = quant8(residual.a[i], sr);
        } else {
            ((float*)m)[k] = mom.a[i];
            ((float*)v)[k] = var.a[i];
            ((half*)res)[k] = __float2half(residual.a[i]);
        }
    }
    if (lane == 0) {
        gain[row] = __float2half(chosen);
        if (take) initial[row] = new_state;
        movement[row] = take;
    }
}
} // namespace

extern "C" int trellis_update(bool compact, const float *weights, const float *grad, void *m,
                              void *v, void *res, float *scales, unsigned *words, half *gain,
                              uint8_t *initial, const float *mags, const int *hom_s, const int *hom_t,
                              float *movement, int n, float lr, float b1, float b2, float eps,
                              float decay, float bc1, float bc2, cudaStream_t stream) {
    const auto kernel = compact ? update<true> : update<false>;
    kernel<<<(n+3)/4, dim3(32,4), 0, stream>>>(weights, grad, m, v, res, scales, words, gain,
        initial, mags, hom_s, hom_t, movement, n, lr, b1, b2, eps, decay, bc1, bc2);
    return cudaGetLastError();
}
