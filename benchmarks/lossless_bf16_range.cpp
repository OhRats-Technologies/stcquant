#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#include <chrono>

struct BitOut {
    std::vector<uint8_t> bytes;
    uint8_t cur = 0;
    int nb = 0;
    void put(int bit) {
        cur = (uint8_t)((cur << 1) | (bit & 1));
        if (++nb == 8) { bytes.push_back(cur); cur = 0; nb = 0; }
    }
    void finish() { if (nb) { cur <<= (8 - nb); bytes.push_back(cur); cur = 0; nb = 0; } }
};
struct BitIn {
    const std::vector<uint8_t>& b;
    size_t pos = 0; int nb = 0; uint8_t cur = 0;
    BitIn(const std::vector<uint8_t>& bb): b(bb) {}
    int get() {
        if (nb == 0) { cur = pos < b.size() ? b[pos++] : 0; nb = 8; }
        int bit = (cur >> 7) & 1; cur <<= 1; nb--; return bit;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }
    fseek(f, 0, SEEK_END); long bytes = ftell(f); fseek(f, 0, SEEK_SET);
    size_t N = (size_t)bytes / 2;
    std::vector<uint16_t> data(N);
    if (fread(data.data(), 2, N, f) != N) return 1;
    fclose(f);
    std::vector<uint64_t> cnt(65536, 0);
    for (auto v : data) cnt[v]++;
    std::vector<uint16_t> syms;
    std::vector<int> sym_to_idx(65536, -1);
    for (int i = 0; i < 65536; i++) if (cnt[i]) { sym_to_idx[i] = (int)syms.size(); syms.push_back((uint16_t)i); }
    size_t support = syms.size();
    const uint32_t TOT_BITS = 22;
    const uint64_t TOTAL = 1ULL << TOT_BITS;
    std::vector<uint32_t> freq(support), cum(support+1,0);
    uint64_t rem = TOTAL - support;
    std::vector<std::pair<double,size_t>> order;
    uint64_t used = 0;
    for (size_t j = 0; j < support; j++) {
        uint64_t c = cnt[syms[j]];
        double exact = (double)rem * (double)c / (double)N;
        uint64_t fl = (uint64_t)std::floor(exact);
        freq[j] = (uint32_t)(1 + fl);
        used += freq[j];
        order.push_back({exact - fl, j});
    }
    std::sort(order.begin(), order.end(), [](auto& a, auto& b){ return a.first > b.first; });
    uint64_t extra = TOTAL - used;
    for (size_t k = 0; k < extra; k++) freq[order[k % order.size()].second]++;
    for (size_t j = 0; j < support; j++) cum[j+1] = cum[j] + freq[j];

    const uint64_t HALF = 1ULL << 61;
    const uint64_t QUARTER = 1ULL << 60;
    const uint64_t THREEQ = 3ULL * QUARTER;
    auto t0 = std::chrono::steady_clock::now();
    uint64_t low = 0, high = (1ULL << 62) - 1;
    uint64_t pending = 0;
    BitOut bo;
    bo.bytes.reserve((size_t)(N * 10.5 / 8) + 32);
    auto emit = [&](int bit) {
        bo.put(bit);
        while (pending) { bo.put(!bit); pending--; }
    };
    for (size_t i = 0; i < N; i++) {
        int idx = sym_to_idx[data[i]];
        uint64_t range = high - low + 1;
        __uint128_t r = range;
        uint64_t c = cum[idx], fr = freq[idx];
        high = low + (uint64_t)((r * (c + fr)) / TOTAL) - 1;
        low  = low + (uint64_t)((r * c) / TOTAL);
        for (;;) {
            if (high < HALF) {
                emit(0);
            } else if (low >= HALF) {
                emit(1); low -= HALF; high -= HALF;
            } else if (low >= QUARTER && high < THREEQ) {
                pending++; low -= QUARTER; high -= QUARTER;
            } else break;
            low <<= 1;
            high = (high << 1) | 1;
        }
    }
    pending++;
    if (low < QUARTER) emit(0); else emit(1);
    bo.finish();
    auto t1 = std::chrono::steady_clock::now();
    double enc_sec = std::chrono::duration<double>(t1-t0).count();
    double bits_per_w = (double)bo.bytes.size() * 8.0 / (double)N;
    double table_bytes = support * 6.0 + 16;
    printf("N=%zu support=%zu encoded_bytes=%zu bits_per_weight=%.6f table_bytes=%.0f total_bits_per_weight=%.6f enc_sec=%.3f\n",
           N, support, bo.bytes.size(), bits_per_w, table_bytes,
           ((double)bo.bytes.size()*8.0 + table_bytes*8.0)/(double)N, enc_sec);

    // decode
    BitIn bi(bo.bytes);
    uint64_t code = 0;
    for (int i = 0; i < 62; i++) code = (code << 1) | bi.get();
    low = 0; high = (1ULL << 62) - 1;
    std::vector<uint16_t> dec(N);
    auto t2 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < N; i++) {
        uint64_t range = high - low + 1;
        __uint128_t r = range;
        // find symbol with cum <= value < cum+freq
        uint64_t v = (uint64_t)(((( __uint128_t)(code - low) + 1) * TOTAL - 1) / range);
        auto it = std::upper_bound(cum.begin(), cum.end(), (uint32_t)v);
        size_t idx = (size_t)(it - cum.begin()) - 1;
        if (idx >= support) { fprintf(stderr, "bad idx %zu\n", idx); return 2; }
        uint64_t c = cum[idx], fr = freq[idx];
        high = low + (uint64_t)((r * (c + fr)) / TOTAL) - 1;
        low  = low + (uint64_t)((r * c) / TOTAL);
        for (;;) {
            if (high < HALF) {
            } else if (low >= HALF) {
                code -= HALF; low -= HALF; high -= HALF;
            } else if (low >= QUARTER && high < THREEQ) {
                code -= QUARTER; low -= QUARTER; high -= QUARTER;
            } else break;
            low <<= 1; high = (high << 1) | 1;
            code = (code << 1) | bi.get();
        }
        dec[i] = syms[idx];
    }
    auto t3 = std::chrono::steady_clock::now();
    bool ok = true;
    for (size_t i = 0; i < N; i++) if (dec[i] != data[i]) { ok=false; fprintf(stderr,"mismatch %zu %u %u\n", i, dec[i], data[i]); break; }
    printf("roundtrip=%s decode_sec=%.3f\n", ok?"OK":"FAIL", std::chrono::duration<double>(t3-t2).count());
    return ok ? 0 : 3;
}
