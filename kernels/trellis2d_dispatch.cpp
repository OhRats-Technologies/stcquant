// Launches the kernels that one projection needs without a Python call between them.
//
// Every kernel argument sits in its own 8-byte slot. The CPU is little-endian, so a pointer to the slot is also
// a pointer to the 32-bit integer or float in it.
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

typedef int (*cuLaunchKernel_t)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);

static const int MAX_SLOTS = 24;

struct Launch {
    void* fn;
    uint32_t blocks, threads, smem, count;
    uint64_t slots[MAX_SLOTS];
};

// A packed matrix. The kernels for 8 and 16 rows write BF16 when `splits` is 1; otherwise each split
// fills FP32 rows of its own, which `finish` adds and turns into BF16.
struct Matrix {
    void *rows8, *rows16, *rows8_residual, *rows16_residual, *finish, *finish_residual;
    uint64_t weight, codebook, row_scale, bias;
    int32_t N, K, blocks, splits;
};

static cuLaunchKernel_t find_launch() {
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_GLOBAL);
    return h ? (cuLaunchKernel_t)dlsym(h, "cuLaunchKernel") : nullptr;
}

static int launch(void* fn, unsigned blocks, unsigned threads, unsigned smem, void** args, void* stream) {
    static const cuLaunchKernel_t call = find_launch();
    return call ? call(fn, blocks, 1, 1, threads, 1, 1, smem, stream, args, nullptr) : -1;
}

// Runs one kernel. Returns the CUDA error code, or -1 without a CUDA driver.
extern "C" int water_launch(Launch* l, void* stream) {
    void* args[MAX_SLOTS];
    for (uint32_t i = 0; i < l->count; ++i) args[i] = &l->slots[i];
    return launch(l->fn, l->blocks, l->threads, l->smem, args, stream);
}

// Runs `transform`, which writes `rows` rows to `x`, and multiplies them by the matrix. `sums` has room for `rows * splits` rows.
extern "C" int trellis2d_project(
    Launch* transform, Matrix* m, uint64_t x, uint64_t sums, uint64_t residual, uint64_t out, int rows, void* stream
) {
    int err = water_launch(transform, stream);
    const bool split = m->splits > 1;
    for (int first = 0; first < rows && !err; first += 16) {
        int n = rows - first < 16 ? rows - first : 16;
        uint64_t x_i = x + (uint64_t)first * m->K * 2, at = (uint64_t)first * m->N;
        uint64_t sums_i = sums + at * m->splits * 4, out_i = out + at * 2, residual_i = residual + at * 2;
        void* args[11] = {&m->weight, &m->codebook, &x_i, &sums_i, &out_i, &m->row_scale, &m->N, &m->K, &n, &m->splits, &residual_i};
        bool add = residual && !split;
        void* fn = n <= 8 ? (add ? m->rows8_residual : m->rows8) : (add ? m->rows16_residual : m->rows16);
        err = launch(fn, (unsigned)m->blocks, 128, 0, args, stream);
    }
    if (split && !err) {
        unsigned blocks = (unsigned)(((size_t)rows * m->N + 255) / 256);
        void* plain[7] = {&sums, &m->row_scale, &m->bias, &out, &rows, &m->N, &m->splits};
        void* add[8] = {&sums, &m->row_scale, &m->bias, &residual, &out, &rows, &m->N, &m->splits};
        err = residual ? launch(m->finish_residual, blocks, 256, 0, add, stream) : launch(m->finish, blocks, 256, 0, plain, stream);
    }
    return err;
}
