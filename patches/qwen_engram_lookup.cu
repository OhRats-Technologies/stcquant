#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// Qwen4 PLE engram lookup: gather STC2 rows by id from resident (optionally
// host-pinned mapped) code arenas, decode the trellis in-register, apply the
// inverse RHT-128, and store BF16 rows. One thread per row; shapes are static
// so the kernel is CUDA-graph capturable (no host synchronization).
//
// Codes layout per layer (concatenated shard pieces in vocab order):
//   M: (rows, 8) uint32 words (row-major per row: 1 block of 128)
//   SC: (rows,) fp16 scales, S0: (rows,) uint8 trellis states
// ============================================================================

__device__ __forceinline__ void fwht128(float* v) {
    #pragma unroll
    for (int stride = 1; stride < 128; stride *= 2) {
        #pragma unroll
        for (int i = 0; i < 128; i += 2 * stride) {
            #pragma unroll
            for (int j = 0; j < stride; ++j) {
                float a = v[i + j];
                float b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    const float inv = 0.08838834764831845f; // 1/sqrt(128)
    #pragma unroll
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}

__global__ void engram_lookup_kernel(
    const uint32_t* __restrict__ Mptr,
    const uint16_t* __restrict__ SCptr,
    const uint8_t*  __restrict__ S0ptr,
    const int32_t*  __restrict__ HSptr,
    const int32_t*  __restrict__ HTptr,
    const float*    __restrict__ MAGptr,
    const float*    __restrict__ S1ptr,
    const float*    __restrict__ S2ptr,
    const int64_t*  __restrict__ IDSptr,
    __nv_bfloat16*  __restrict__ OUTptr,
    int rows_total)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows_total) return;
    int64_t gid = IDSptr[row];
    const uint32_t* Mp = Mptr + gid * 8;
    uint32_t w[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = Mp[i];
    float scale = __half2float(__ushort_as_half(SCptr[gid]));
    int st = (int)S0ptr[gid] & 15;
    float v[128];
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        uint32_t word = w[c / 2];
        int h16 = (int)((word >> (16 * (c % 2))) & 0xFFFFu);
        int gray = (h16 ^ (h16 >> 1)) & 0x5555;
        int t = (gray | (gray >> 1)) & 0x3333;
        t = (t | (t >> 2)) & 0x0F0F;
        int tau8 = (t | (t >> 4)) & 0xFF;
        int comb = HSptr[st] ^ HTptr[tau8];
        int ym = (comb >> 8) & 0xFF;
        st = comb & 15;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m2 = (h16 >> (2 * j)) & 3;
            float mag = MAGptr[m2];
            int neg = (m2 & 1) ^ ((ym >> j) & 1);
            v[c * 8 + j] = (neg ? -mag : mag) * scale;
        }
    }
    // inverse RHT: for s in reversed(signs): v = FWHT(v) * s
    fwht128(v);
    #pragma unroll
    for (int i = 0; i < 128; ++i) v[i] *= S2ptr[i];
    fwht128(v);
    #pragma unroll
    for (int i = 0; i < 128; ++i) v[i] *= S1ptr[i];
    __nv_bfloat16* out = OUTptr + (size_t)row * 128;
    #pragma unroll
    for (int i = 0; i < 128; ++i) out[i] = __float2bfloat16(v[i]);
}

extern "C" void launch_engram_lookup(const void* M, const void* SC, const void* S0,
                                     const void* HS, const void* HT, const void* MAG,
                                     const void* S1, const void* S2,
                                     const void* IDS, void* OUT, int rows, cudaStream_t stream) {
    engram_lookup_kernel<<<rows, 32, 0, stream>>>(
        (const uint32_t*)M, (const uint16_t*)SC, (const uint8_t*)S0,
        (const int32_t*)HS, (const int32_t*)HT, (const float*)MAG,
        (const float*)S1, (const float*)S2,
        (const int64_t*)IDS, (__nv_bfloat16*)OUT, rows);
}
