// Benchmark-only binary arithmetic coder. Encoder and decoder use the same
// executable and math library; neural probability rounding is platform-specific.
#include "../patches/ggml_stc2.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace {
constexpr size_t model_bytes = 1280 * 35;
struct Model {
    std::vector<float> weights;
    float hidden[128], cdf[257];

    explicit Model(const uint8_t *data) : weights(1280 * 128) {
        for (int i = 0; i < 1280; ++i) {
            block_stc2 block{};
            std::memcpy(&block.d, data, 2);
            block.s0 = data[2];
            std::memcpy(block.a, data+3, 16);
            std::memcpy(block.b, data+19, 16);
            dequantize_block_stc2(&block, weights.data()+128*i);
            data += 35;
        }
    }

    float logit(int node) const {
        const float *w = weights.data() + (1024+node)*128;
        float sum = 0;
        for (int j = 0; j < 128; ++j) sum += hidden[j]*w[j];
        return sum;
    }

    void predict(const uint8_t *context, bool tree) {
        for (int i = 0; i < 128; ++i) {
            const float *w = weights.data()+1024*i;
            float x = 0;
            for (int j = 0; j < 4; ++j) x += w[256*j+context[j]];
            hidden[i] = 0.5f*x*(1+std::erf(x/std::sqrt(2.f)));
        }
        if (tree) return;
        cdf[0] = 0;
        for (int i = 0; i < 256; ++i) cdf[i+1] = logit(i);
        const float peak = *std::max_element(cdf+1, cdf+257);
        for (int i = 1; i <= 256; ++i) cdf[i] = cdf[i-1]+std::exp(cdf[i]-peak);
    }
};

// Modes: 0 = adaptive binary counts, 1 = byte softmax, 2 = prefix-conditioned bits.
template<bool decode>
size_t run(int mode, const uint8_t *src, size_t length, uint8_t *dst, size_t capacity,
           const uint8_t *packed) {
    if (length < 4 || capacity < 4 || mode < 0 || mode > 2) return 0;
    uint32_t n;
    if (decode) {
        std::memcpy(&n, src, 4);
        if (n > capacity || n < 4) return 0;
    } else {
        if (length > UINT32_MAX) return 0;
        n = length;
        std::memcpy(dst, &n, 4);
    }
    const size_t limit = decode ? length : capacity;
    size_t pos = 4;
    if (limit < pos + (mode ? model_bytes : 0) + 8) return 0;
    std::vector<Model> model;
    std::vector<std::array<uint32_t,2>> counts;
    if (mode) {
        if (!decode) std::memcpy(dst+pos, packed, model_bytes);
        model.emplace_back(decode ? src+pos : dst+pos);
        pos += model_bytes;
    } else {
        counts.resize(256*256);
    }
    if (decode) std::memcpy(dst, src+pos, 4);
    else std::memcpy(dst+pos, src, 4);
    pos += 4;
    uint32_t lo = 0, hi = UINT32_MAX, code = 0;
    if (decode) for (int j = 0; j < 4; ++j) code = (code<<8) | src[pos++];
    for (uint32_t i = 4; i < n; ++i) {
        const uint8_t *prev = (decode ? dst : src)+i-4;
        if (mode) model[0].predict(prev, mode == 2);
        int prefix = 1;
        for (int shift = 7; shift >= 0; --shift) {
            const unsigned key = 256*prev[3]+prefix;
            double prob0;
            if (mode == 0) {
                const auto &c = counts[key];
                prob0 = (c[0]+0.5)/(double(c[0])+c[1]+1);
            } else if (mode == 2) {
                prob0 = 1/(1+std::exp(double(model[0].logit(prefix))));
            } else {
                const int start = (prefix << (shift+1))-256;
                const float *p = model[0].cdf + start;
                const double mass = p[2<<shift]-p[0];
                prob0 = mass > 0 ? (p[1<<shift]-p[0])/mass : 0.5;
            }
            const uint32_t p = std::clamp(int(prob0*65536+0.5), 1, 65535);
            const uint32_t mid = lo + ((uint64_t(hi-lo)*p)>>16);
            const int bit = decode ? code > mid : ((src[i] >> shift) & 1);
            if (!mode) ++counts[key][bit];
            prefix = 2*prefix + bit;
            if (bit) lo = mid+1;
            else hi = mid;
            while ((lo>>24) == (hi>>24)) {
                if (pos == limit) return 0;
                if (decode) code = (code<<8) | src[pos++];
                else dst[pos++] = lo>>24;
                lo <<= 8;
                hi = (hi<<8) | 255;
            }
        }
        if (decode) dst[i] = uint8_t(prefix);
    }
    if (decode) return pos == length ? n : 0;
    if (limit-pos < 4) return 0;
    for (int j = 3; j >= 0; --j) dst[pos++] = lo >> (8*j);
    return pos;
}
} // namespace

extern "C" size_t text_codec(bool decode, int mode, const uint8_t *src, size_t length,
                             uint8_t *dst, size_t capacity, const uint8_t *packed) {
    if (!decode && mode && !packed) return 0;
    return decode ? run<true>(mode, src, length, dst, capacity, nullptr)
                  : run<false>(mode, src, length, dst, capacity, packed);
}
