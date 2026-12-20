#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <fstream>
#include <sstream>
#include <omp.h>

struct Model {
    std::vector<uint16_t> syms;
    std::vector<uint32_t> freq, cum;
    uint32_t total = 0;
    std::vector<int> sym_to_idx; // 65536
};

struct Tensor {
    int category;
    std::string path;
    uint64_t offset;
    uint64_t numel;
    std::string name;
};

static constexpr uint64_t HALF = 1ULL << 61;
static constexpr uint64_t QUARTER = 1ULL << 60;
static constexpr uint64_t THREEQ = 3ULL * QUARTER;
static constexpr size_t CHUNK = 1u << 20; // weights per independent coder chunk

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
    const uint8_t* data;
    size_t size;
    size_t pos = 0; int nb = 0; uint8_t cur = 0;
    BitIn(const uint8_t* d, size_t s): data(d), size(s) {}
    int get() {
        if (nb == 0) { cur = pos < size ? data[pos++] : 0; nb = 8; }
        int bit = (cur >> 7) & 1; cur <<= 1; nb--; return bit;
    }
};

static std::vector<Tensor> read_manifest(const char* path) {
    std::ifstream in(path);
    std::vector<Tensor> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        Tensor t;
        std::string cat;
        std::getline(ss, cat, '\t');
        t.category = std::stoi(cat);
        std::getline(ss, t.path, '\t');
        std::string off, num;
        std::getline(ss, off, '\t');
        std::getline(ss, num, '\t');
        t.offset = std::stoull(off);
        t.numel = std::stoull(num);
        std::getline(ss, t.name);
        out.push_back(std::move(t));
    }
    return out;
}

static void read_raw(const Tensor& t, std::vector<uint16_t>& buf) {
    buf.resize((size_t)t.numel);
    FILE* f = fopen(t.path.c_str(), "rb");
    if (!f) { perror(t.path.c_str()); exit(2); }
    if (fseeko(f, (off_t)t.offset, SEEK_SET) != 0) { perror("fseeko"); exit(2); }
    size_t got = fread(buf.data(), 2, (size_t)t.numel, f);
    if (got != (size_t)t.numel) {
        fprintf(stderr, "short read %s: %zu / %llu\n", t.name.c_str(), got, (unsigned long long)t.numel);
        exit(2);
    }
    fclose(f);
}

static void build_model_from_counts(const std::vector<uint64_t>& counts, uint32_t total_bits, Model& m) {
    m = Model();
    m.sym_to_idx.assign(65536, -1);
    uint64_t N = 0;
    for (int i = 0; i < 65536; i++) if (counts[i]) {
        m.sym_to_idx[i] = (int)m.syms.size();
        m.syms.push_back((uint16_t)i);
        N += counts[i];
    }
    size_t support = m.syms.size();
    if (support == 0) { fprintf(stderr, "empty model\n"); exit(2); }
    uint64_t TOTAL = 1ULL << total_bits;
    m.total = (uint32_t)TOTAL;
    m.freq.resize(support);
    m.cum.resize(support + 1);
    uint64_t rem = TOTAL - support;
    std::vector<std::pair<double,size_t>> order;
    order.reserve(support);
    uint64_t used = 0;
    for (size_t j = 0; j < support; j++) {
        uint64_t c = counts[m.syms[j]];
        double exact = (double)rem * (double)c / (double)N;
        uint64_t fl = (uint64_t)std::floor(exact);
        m.freq[j] = (uint32_t)(1 + fl);
        used += m.freq[j];
        order.push_back({exact - fl, j});
    }
    std::sort(order.begin(), order.end(), [](auto& a, auto& b){ return a.first > b.first; });
    uint64_t extra = TOTAL - used;
    for (uint64_t k = 0; k < extra; k++) m.freq[order[k % order.size()].second]++;
    m.cum[0] = 0;
    for (size_t j = 0; j < support; j++) m.cum[j+1] = m.cum[j] + m.freq[j];
}

static std::vector<uint8_t> encode_chunk(const uint16_t* data, size_t n, const Model& m) {
    uint64_t low = 0, high = (1ULL << 62) - 1;
    uint64_t pending = 0;
    BitOut bo;
    bo.bytes.reserve(n * 11 / 8 + 32);
    auto emit = [&](int bit) {
        bo.put(bit);
        while (pending) { bo.put(!bit); pending--; }
    };
    for (size_t i = 0; i < n; i++) {
        int idx = m.sym_to_idx[data[i]];
        if (idx < 0) { fprintf(stderr, "symbol %u missing from model\n", data[i]); exit(3); }
        uint64_t range = high - low + 1;
        __uint128_t r = range;
        uint64_t c = m.cum[idx], fr = m.freq[idx];
        high = low + (uint64_t)((r * (c + fr)) / m.total) - 1;
        low  = low + (uint64_t)((r * c) / m.total);
        for (;;) {
            if (high < HALF) emit(0);
            else if (low >= HALF) { emit(1); low -= HALF; high -= HALF; }
            else if (low >= QUARTER && high < THREEQ) { pending++; low -= QUARTER; high -= QUARTER; }
            else break;
            low <<= 1; high = (high << 1) | 1;
        }
    }
    pending++;
    if (low < QUARTER) emit(0); else emit(1);
    bo.finish();
    return bo.bytes;
}

static void decode_chunk(const uint8_t* bytes, size_t nbytes, size_t n, const Model& m, uint16_t* out) {
    BitIn bi(bytes, nbytes);
    uint64_t code = 0;
    for (int i = 0; i < 62; i++) code = (code << 1) | bi.get();
    uint64_t low = 0, high = (1ULL << 62) - 1;
    for (size_t i = 0; i < n; i++) {
        uint64_t range = high - low + 1;
        __uint128_t r = range;
        uint64_t v = (uint64_t)(((( __uint128_t)(code - low) + 1) * m.total - 1) / range);
        auto it = std::upper_bound(m.cum.begin(), m.cum.end(), (uint32_t)v);
        size_t idx = (size_t)(it - m.cum.begin()) - 1;
        if (idx >= m.syms.size()) { fprintf(stderr, "decode index error\n"); exit(4); }
        uint64_t c = m.cum[idx], fr = m.freq[idx];
        high = low + (uint64_t)((r * (c + fr)) / m.total) - 1;
        low  = low + (uint64_t)((r * c) / m.total);
        for (;;) {
            if (high < HALF) {}
            else if (low >= HALF) { code -= HALF; low -= HALF; high -= HALF; }
            else if (low >= QUARTER && high < THREEQ) { code -= QUARTER; low -= QUARTER; high -= QUARTER; }
            else break;
            low <<= 1; high = (high << 1) | 1;
            code = (code << 1) | bi.get();
        }
        out[i] = m.syms[idx];
    }
}

static void write_u16(FILE* f, uint16_t v) { fwrite(&v, 2, 1, f); }
static void write_u32(FILE* f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void write_u64(FILE* f, uint64_t v) { fwrite(&v, 8, 1, f); }
static uint16_t read_u16(FILE* f) { uint16_t v; if (fread(&v,2,1,f)!=1) exit(5); return v; }
static uint32_t read_u32(FILE* f) { uint32_t v; if (fread(&v,4,1,f)!=1) exit(5); return v; }
static uint64_t read_u64(FILE* f) { uint64_t v; if (fread(&v,8,1,f)!=1) exit(5); return v; }

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s pack|verify manifest.tsv pack.bin [summary.json]\n", argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    std::vector<Tensor> tensors = read_manifest(argv[2]);
    const char* pack_path = argv[3];
    const char* summary_path = argc > 4 ? argv[4] : nullptr;
    int nthreads = omp_get_max_threads();
    auto t_start = std::chrono::steady_clock::now();

    if (mode == "pack") {
        // Pass 1: exact global histograms per category.
        std::vector<std::array<uint64_t,65536>> local_hists((size_t)nthreads * 3);
        for (auto& h : local_hists) h.fill(0);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& h0 = local_hists[(size_t)tid*3 + 0];
            auto& h1 = local_hists[(size_t)tid*3 + 1];
            auto& h2 = local_hists[(size_t)tid*3 + 2];
            std::vector<uint16_t> buf;
            #pragma omp for schedule(dynamic)
            for (size_t ti = 0; ti < tensors.size(); ti++) {
                read_raw(tensors[ti], buf);
                auto* h = tensors[ti].category == 0 ? &h0 : (tensors[ti].category == 1 ? &h1 : &h2);
                for (auto v : buf) (*h)[v]++;
            }
        }
        std::vector<uint64_t> counts[3];
        for (int c = 0; c < 3; c++) {
            counts[c].assign(65536, 0);
            for (int t = 0; t < nthreads; t++) {
                auto& h = local_hists[(size_t)t*3 + c];
                for (int i = 0; i < 65536; i++) counts[c][i] += h[i];
            }
        }
        std::array<Model,3> models;
        for (int c = 0; c < 3; c++) build_model_from_counts(counts[c], 22, models[c]);
        auto t_scan = std::chrono::steady_clock::now();

        FILE* out = fopen(pack_path, "wb");
        if (!out) { perror(pack_path); return 2; }
        const char magic[8] = {'Q','4','B','F','1','6','P','K'};
        fwrite(magic, 1, 8, out);
        write_u32(out, 1);
        write_u32(out, 3);
        for (int c = 0; c < 3; c++) {
            uint32_t support = (uint32_t)models[c].syms.size();
            write_u32(out, support);
            fwrite(models[c].syms.data(), 2, support, out);
            fwrite(models[c].freq.data(), 4, support, out);
        }
        write_u64(out, (uint64_t)tensors.size());
        uint64_t total_chunks = 0, total_data_bytes = 0;
        uint64_t cat_weights[3] = {0,0,0};
        uint64_t cat_bytes[3] = {0,0,0};
        std::vector<uint16_t> buf;
        for (size_t ti = 0; ti < tensors.size(); ti++) {
            const auto& t = tensors[ti];
            read_raw(t, buf);
            cat_weights[t.category] += t.numel;
            size_t nchunks = (size_t)((t.numel + CHUNK - 1) / CHUNK);
            std::vector<std::vector<uint8_t>> encoded(nchunks);
            #pragma omp parallel for schedule(dynamic)
            for (size_t ci = 0; ci < nchunks; ci++) {
                size_t st = ci * CHUNK;
                size_t en = std::min((size_t)t.numel, st + CHUNK);
                encoded[ci] = encode_chunk(buf.data() + st, en - st, models[t.category]);
            }
            uint16_t nlen = (uint16_t)t.name.size();
            write_u16(out, nlen);
            fwrite(t.name.data(), 1, nlen, out);
            uint8_t cat8 = (uint8_t)t.category;
            fwrite(&cat8, 1, 1, out);
            write_u64(out, t.numel);
            write_u32(out, (uint32_t)nchunks);
            uint64_t tensor_bytes = 0;
            for (size_t ci = 0; ci < nchunks; ci++) {
                write_u32(out, (uint32_t)encoded[ci].size());
                tensor_bytes += encoded[ci].size();
            }
            for (size_t ci = 0; ci < nchunks; ci++) fwrite(encoded[ci].data(), 1, encoded[ci].size(), out);
            total_chunks += nchunks;
            total_data_bytes += tensor_bytes;
            cat_bytes[t.category] += tensor_bytes;
            if ((ti + 1) % 50 == 0 || ti + 1 == tensors.size()) {
                fprintf(stderr, "[pack] tensor %zu/%zu name=%s chunks=%zu bytes=%llu\n",
                        ti+1, tensors.size(), t.name.c_str(), nchunks, (unsigned long long)tensor_bytes);
                fflush(stderr);
            }
        }
        long file_size = ftell(out);
        fclose(out);
        auto t_end = std::chrono::steady_clock::now();
        FILE* sf = summary_path ? fopen(summary_path, "w") : nullptr;
        FILE* pf = sf ? sf : stdout;
        fprintf(pf, "{\n");
        fprintf(pf, "  \"tensors\": %zu,\n", tensors.size());
        fprintf(pf, "  \"chunks\": %llu,\n", (unsigned long long)total_chunks);
        fprintf(pf, "  \"pack_bytes\": %ld,\n", file_size);
        fprintf(pf, "  \"weights\": [%llu, %llu, %llu],\n",
                (unsigned long long)cat_weights[0], (unsigned long long)cat_weights[1], (unsigned long long)cat_weights[2]);
        fprintf(pf, "  \"encoded_chunk_bytes\": [%llu, %llu, %llu],\n",
                (unsigned long long)cat_bytes[0], (unsigned long long)cat_bytes[1], (unsigned long long)cat_bytes[2]);
        fprintf(pf, "  \"bits_per_weight\": [%.9f, %.9f, %.9f],\n",
                cat_bytes[0]*8.0/cat_weights[0], cat_bytes[1]*8.0/cat_weights[1], cat_bytes[2]*8.0/cat_weights[2]);
        fprintf(pf, "  \"scan_seconds\": %.2f,\n", std::chrono::duration<double>(t_scan-t_start).count());
        fprintf(pf, "  \"pack_seconds\": %.2f,\n", std::chrono::duration<double>(t_end-t_scan).count());
        fprintf(pf, "  \"total_seconds\": %.2f\n", std::chrono::duration<double>(t_end-t_start).count());
        fprintf(pf, "}\n");
        if (sf) fclose(sf);
        return 0;
    }

    if (mode == "verify") {
        FILE* in = fopen(pack_path, "rb");
        if (!in) { perror(pack_path); return 2; }
        char magic[8]; fread(magic,1,8,in);
        if (memcmp(magic,"Q4BF16PK",8)!=0) { fprintf(stderr,"bad magic\n"); return 3; }
        uint32_t ver = read_u32(in), ncat = read_u32(in);
        if (ver != 1 || ncat != 3) { fprintf(stderr,"bad header\n"); return 3; }
        std::array<Model,3> models;
        for (int c = 0; c < 3; c++) {
            uint32_t support = read_u32(in);
            auto& m = models[c];
            m.syms.resize(support);
            m.freq.resize(support);
            m.cum.assign(support+1, 0);
            m.total = 1u << 22;
            m.sym_to_idx.assign(65536, -1);
            if (fread(m.syms.data(), 2, support, in) != support) return 4;
            if (fread(m.freq.data(), 4, support, in) != support) return 4;
            for (size_t j = 0; j < support; j++) {
                m.sym_to_idx[m.syms[j]] = (int)j;
                m.cum[j+1] = m.cum[j] + m.freq[j];
            }
        }
        uint64_t nt = read_u64(in);
        if (nt != tensors.size()) { fprintf(stderr,"tensor count mismatch %llu vs %zu\n",(unsigned long long)nt,tensors.size()); return 3; }
        uint64_t total_mismatch = 0, total_weights = 0;
        std::vector<uint16_t> orig;
        for (uint64_t ti = 0; ti < nt; ti++) {
            uint16_t nlen = read_u16(in);
            std::string name(nlen, '\0');
            if (fread(&name[0], 1, nlen, in) != nlen) return 4;
            uint8_t cat = 0; if (fread(&cat,1,1,in)!=1) return 4;
            uint64_t numel = read_u64(in);
            uint32_t nchunks = read_u32(in);
            std::vector<uint32_t> sizes(nchunks);
            uint64_t total_bytes = 0;
            for (uint32_t c = 0; c < nchunks; c++) { sizes[c] = read_u32(in); total_bytes += sizes[c]; }
            std::vector<uint8_t> packed(total_bytes);
            if (fread(packed.data(), 1, total_bytes, in) != total_bytes) return 4;
            if (name != tensors[ti].name || numel != tensors[ti].numel || cat != tensors[ti].category) {
                fprintf(stderr,"header mismatch at %llu: %s vs %s\n",(unsigned long long)ti,name.c_str(),tensors[ti].name.c_str()); return 5;
            }
            read_raw(tensors[ti], orig);
            uint64_t mism = 0;
            #pragma omp parallel for schedule(dynamic) reduction(+:mism)
            for (uint32_t ci = 0; ci < nchunks; ci++) {
                size_t st = (size_t)ci * CHUNK;
                size_t en = std::min((size_t)numel, st + CHUNK);
                const uint8_t* p = packed.data();
                uint64_t off = 0;
                for (uint32_t k = 0; k < ci; k++) off += sizes[k];
                std::vector<uint16_t> dec(en - st);
                decode_chunk(p + off, sizes[ci], en - st, models[cat], dec.data());
                for (size_t j = 0; j < dec.size(); j++) if (dec[j] != orig[st+j]) mism++;
            }
            total_mismatch += mism;
            total_weights += numel;
            if (mism || (ti + 1) % 100 == 0 || ti + 1 == nt) {
                fprintf(stderr, "[verify] tensor %llu/%llu name=%s weights=%llu mismatch=%llu\n",
                        (unsigned long long)(ti+1),(unsigned long long)nt,name.c_str(),
                        (unsigned long long)numel,(unsigned long long)mism);
                fflush(stderr);
            }
        }
        fclose(in);
        auto t_end = std::chrono::steady_clock::now();
        FILE* sf = summary_path ? fopen(summary_path, "w") : stdout;
        fprintf(sf, "{\n  \"tensors\": %llu,\n  \"weights\": %llu,\n  \"mismatches\": %llu,\n  \"verified\": %s,\n  \"seconds\": %.2f\n}\n",
                (unsigned long long)nt, (unsigned long long)total_weights, (unsigned long long)total_mismatch,
                total_mismatch == 0 ? "true" : "false", std::chrono::duration<double>(t_end-t_start).count());
        if (summary_path) fclose(sf);
        return total_mismatch == 0 ? 0 : 6;
    }
    fprintf(stderr, "unknown mode\n");
    return 1;
}
