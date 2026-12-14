#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

// ============================================================================
// PLATONIC ZERO-LDS SWAR-SPREAD + __dp4a STC2 KERNEL (2.25 bpw)
// ============================================================================
// Eliminates ALL weight-unpacking shared-memory LDS loads (s_mag4, s_xor4, s_add4, s_xlut)!
// Uses the exact 4-bit SWAR bit-spread identity (zero byte-boundary carries):
//   a_b = (a4 * 0x00204081u) & 0x01010101u   -> 0x01 or 0x00 in bytes 0..3
//   b_b = (b4 * 0x00204081u) & 0x01010101u   -> 0x01 or 0x00 in bytes 0..3
//   s_b = (s4 * 0x00204081u) & 0x01010101u   -> 0x01 or 0x00 in bytes 0..3
//   mag4 = 0x0C0C0C0Cu + a_b * 29u + b_b * 60u + (a_b & b_b) * 26u  -> exact {12, 41, 72, 127}
//   w4   = (int)((mag4 ^ (s_b * 0xFFu)) + s_b)                      -> exact signed int8x4!
//
// Plus: 1 warp (32 lanes) = 32 contiguous rows, 100% coalesced 128B HBM loads,
// and __dp4a (4 INT8 MACs/cycle) directly from registers!

__constant__ uint16_t c_hom_s8[16];
__constant__ uint16_t c_hom_t8[256];

extern "C" void swar_dp4a_init(const uint16_t* h_s8, const uint16_t* h_t8) {
    cudaMemcpyToSymbol(c_hom_s8, h_s8, 16 * sizeof(uint16_t));
    cudaMemcpyToSymbol(c_hom_t8, h_t8, 256 * sizeof(uint16_t));
}

__device__ __forceinline__ int swar_pack_4_i8(uint32_t a4, uint32_t b4, uint32_t s4) {
    uint32_t a_b = (a4 * 0x00204081u) & 0x01010101u;
    uint32_t b_b = (b4 * 0x00204081u) & 0x01010101u;
    uint32_t s_b = (s4 * 0x00204081u) & 0x01010101u;
    uint32_t mag4 = 0x0C0C0C0Cu + a_b * 29u + b_b * 60u + (a_b & b_b) * 26u;
    uint32_t xor4 = s_b * 0xFFu;
    return (int)((mag4 ^ xor4) + s_b);
}

template <int B_TOK>
__global__ void stc2_swar_dp4a_kernel(
    const uint32_t* __restrict__ A_u32,
    const uint32_t* __restrict__ B_u32,
    const uint32_t* __restrict__ H_u32,
    const int32_t*  __restrict__ X_i32,
    const float*    __restrict__ X_sc,
    float*          __restrict__ Y_f32,
    int M, int K_blk128, int split_k
) {
    __shared__ uint16_t s_hom_s8[16];
    __shared__ uint16_t s_hom_t8[256];
    __shared__ int32_t  s_x[B_TOK][32];
    __shared__ float    s_xsc[B_TOK];

    int tid = threadIdx.x; // 0..127
    if (tid < 16) s_hom_s8[tid] = c_hom_s8[tid];
    s_hom_t8[tid]       = c_hom_t8[tid];
    s_hom_t8[tid + 128] = c_hom_t8[tid + 128];

    int row = blockIdx.x * 128 + tid;
    int sk  = blockIdx.y;
    int kb_start = (sk * K_blk128) / split_k;
    int kb_end   = ((sk + 1) * K_blk128) / split_k;

    float acc[B_TOK];
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) acc[bt] = 0.0f;

    for (int kb = kb_start; kb < kb_end; ++kb) {
        if (tid < 32) {
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                s_x[bt][tid] = __ldg(&X_i32[(size_t)(bt * K_blk128 + kb) * 32 + tid]);
            }
        }
        if (tid < B_TOK) s_xsc[tid] = __ldg(&X_sc[tid * K_blk128 + kb]);
        __syncthreads();

        if (row < M) {
            uint32_t hdr = __ldg(&H_u32[(size_t)kb * M + row]);
            float w_sc = __half2float(__ushort_as_half((uint16_t)(hdr & 0xFFFFu))) * (1.8525f / 127.0f);
            int st = (int)((hdr >> 16) & 15u);

            const uint32_t* a_blk = A_u32 + ((size_t)kb * 4) * M + row;
            const uint32_t* b_blk = B_u32 + ((size_t)kb * 4) * M + row;

            int32_t iacc[B_TOK];
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) iacc[bt] = 0;

            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t aw = __ldg(&a_blk[(size_t)w * M]);
                uint32_t bw = __ldg(&b_blk[(size_t)w * M]);
                uint32_t tw = aw ^ bw;

                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t a8 = (aw >> (c * 8)) & 0xFFu;
                    uint32_t b8 = (bw >> (c * 8)) & 0xFFu;
                    uint32_t t8 = (tw >> (c * 8)) & 0xFFu;
                    uint32_t comb = (uint32_t)(s_hom_s8[st] ^ s_hom_t8[t8]);
                    st = (int)(comb & 15u);
                    uint32_t s8 = ((comb >> 8) & 0xFFu) ^ a8;

                    int w_lo = swar_pack_4_i8(a8 & 15u, b8 & 15u, s8 & 15u);
                    int w_hi = swar_pack_4_i8(a8 >> 4,  b8 >> 4,  s8 >> 4);

                    int x_idx = w * 8 + c * 2;
                    #pragma unroll
                    for (int bt = 0; bt < B_TOK; ++bt) {
                        iacc[bt] = __dp4a(w_lo, s_x[bt][x_idx],     iacc[bt]);
                        iacc[bt] = __dp4a(w_hi, s_x[bt][x_idx + 1], iacc[bt]);
                    }
                }
            }

            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                acc[bt] = fmaf((float)iacc[bt], w_sc * s_xsc[bt], acc[bt]);
            }
        }
        __syncthreads();
    }

    if (row < M) {
        #pragma unroll
        for (int bt = 0; bt < B_TOK; ++bt) {
            if (split_k == 1) Y_f32[(size_t)bt * M + row] = acc[bt];
            else atomicAdd(&Y_f32[(size_t)bt * M + row], acc[bt]);
        }
    }
}

extern "C" void launch_swar_b1_stream(const void* A, const void* B, const void* H, const void* X, const void* Xsc, void* Y, int M, int kb, int sk, cudaStream_t stream) {
    if (sk > 1) cudaMemsetAsync(Y, 0, (size_t)M * sizeof(float), stream);
    stc2_swar_dp4a_kernel<1><<<dim3((M+127)/128, sk), 128, 0, stream>>>((const uint32_t*)A,(const uint32_t*)B,(const uint32_t*)H,(const int32_t*)X,(const float*)Xsc,(float*)Y, M, kb, sk);
}
extern "C" void launch_swar_b1(const void* A, const void* B, const void* H, const void* X, const void* Xsc, void* Y, int M, int kb, int sk) {
    launch_swar_b1_stream(A, B, H, X, Xsc, Y, M, kb, sk, nullptr);
}
extern "C" void launch_swar_b4(const void* A, const void* B, const void* H, const void* X, const void* Xsc, void* Y, int M, int kb, int sk) {
    if (sk > 1) cudaMemsetAsync(Y, 0, (size_t)4 * M * sizeof(float));
    stc2_swar_dp4a_kernel<4><<<dim3((M+127)/128, sk), 128>>>((const uint32_t*)A,(const uint32_t*)B,(const uint32_t*)H,(const int32_t*)X,(const float*)Xsc,(float*)Y, M, kb, sk);
}
extern "C" void launch_swar_b8(const void* A, const void* B, const void* H, const void* X, const void* Xsc, void* Y, int M, int kb, int sk) {
    if (sk > 1) cudaMemsetAsync(Y, 0, (size_t)8 * M * sizeof(float));
    stc2_swar_dp4a_kernel<8><<<dim3((M+127)/128, sk), 128>>>((const uint32_t*)A,(const uint32_t*)B,(const uint32_t*)H,(const int32_t*)X,(const float*)Xsc,(float*)Y, M, kb, sk);
}
