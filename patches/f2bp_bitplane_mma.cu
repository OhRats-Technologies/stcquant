#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// F2BP (nu=6, 6-plane uncoded-1bit, zero-carry D_c=512 chunks) bit-plane GEMV
// on Ampere+ binary tensor cores (`mma.sync.aligned.m8n8k128 ... and.popc`).
//
// Zero lookup tables, zero per-128-block headers, zero serial rollout.
// Masks (nu6_400):
//   plane 0: a_t ^ c_{t-3} ^ c_{t-4} ^ c_{t-5} ^ c_{t-6}
//   plane 1: c_t ^ c_{t-3} ^ c_{t-4} ^ c_{t-5} ^ c_{t-6}
//   plane 2: c_{t-1} ^ c_{t-4} ^ c_{t-5} ^ c_{t-6}
//   plane 3: c_{t-1} ^ c_{t-2} ^ c_{t-5}
//   plane 4: c_{t-3} ^ c_{t-5} ^ c_{t-6}
//   plane 5: c_{t-1} ^ c_{t-3} ^ c_{t-4} ^ c_{t-5}
//
// Weight: w_i = S[row] * (sum_m c_m - 2 * sum_m c_m * p_{m,i}).
// ============================================================================

__device__ __forceinline__ void mma_and_popc(uint32_t a, uint32_t b, int& d0, int& d1) {
    asm volatile(
        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(0), "r"(0));
}

// nu6_400 levels from benchmarks/results/f2bp_vs_stc2_structured.json
static constexpr float C0 = 0.69832325f;
static constexpr float C1 = 0.40421388f;
static constexpr float C2 = 0.37509182f;
static constexpr float C3 = 0.36818635f;
static constexpr float C4 = 0.36289221f;
static constexpr float C5 = 0.22031263f;
static constexpr float C_SUM = C0 + C1 + C2 + C3 + C4 + C5;

__device__ __forceinline__ float eval_6planes_nu6(
    uint32_t aw, uint32_t cw, uint32_t prev, uint32_t xb, int w0, int w1, int xs_val)
{
    const uint32_t c1 = __funnelshift_l(prev, cw, 1);
    const uint32_t c2 = __funnelshift_l(prev, cw, 2);
    const uint32_t c3 = __funnelshift_l(prev, cw, 3);
    const uint32_t c4 = __funnelshift_l(prev, cw, 4);
    const uint32_t c5 = __funnelshift_l(prev, cw, 5);
    const uint32_t c6 = __funnelshift_l(prev, cw, 6);

    const uint32_t t56 = c5 ^ c6;
    const uint32_t t456 = c4 ^ t56;
    const uint32_t t3456 = c3 ^ t456;

    const uint32_t p0 = aw ^ t3456;
    const uint32_t p1 = cw ^ t3456;
    const uint32_t p2 = c1 ^ t456;
    const uint32_t p3 = c1 ^ c2 ^ c5;
    const uint32_t p4 = c3 ^ t56;
    const uint32_t p5 = c1 ^ t3456 ^ c6;

    const uint32_t planes[6] = {p0, p1, p2, p3, p4, p5};
    const float neg2c[6] = {-2.0f * C0, -2.0f * C1, -2.0f * C2, -2.0f * C3, -2.0f * C4, -2.0f * C5};

    float t = 0.0f;
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        int d0, d1;
        mma_and_popc(planes[m], xb, d0, d1);
        t = fmaf(neg2c[m], (float)(w0 * d0 + w1 * d1), t);
    }
    t += __shfl_xor_sync(0xffffffffu, t, 1);
    t += __shfl_xor_sync(0xffffffffu, t, 2);
    return t + C_SUM * (float)xs_val;
}

// 1-stage routed-expert F2BP GEMV (2.0078 bpw, 6 mma.b1 planes, D_c=512 zero-carry).
// Layout: A_all, C_all are (E, KB, 4, M) uint32; S_all is (E, M) __half.
__global__ void f2bp_bitplane_routed_kernel(
    const uint32_t* __restrict__ A_all, const uint32_t* __restrict__ C_all,
    const __half* __restrict__ S_all, const int32_t* __restrict__ OFF,
    const int32_t* __restrict__ EID, const uint32_t* __restrict__ XP,
    const int* __restrict__ XS, const float* __restrict__ XSC,
    float* __restrict__ Y, int M, int KB, int expand, int chunk_blocks)
{
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int r0 = warp * 8;
    if (r0 >= M) return;
    const int item = blockIdx.y;
    const int xrow = item / expand;
    const int eid = EID[item];
    const int off = OFF[eid];
    const uint32_t* A_u32 = A_all + (size_t)off;
    const uint32_t* C_u32 = C_all + (size_t)off;
    const __half* S_row = S_all + (size_t)eid * M;

    const int q = lane & 3;
    const int row = r0 + (lane >> 2);
    const int q3_lane = (lane & ~3) | 3;
    const int w0 = 1 << (2 * q);
    const int w1 = (q == 3) ? -128 : (1 << (2 * q + 1));
    const uint32_t* xp = XP + (size_t)xrow * KB * 32 + (lane >> 2) * 4 + q;
    const int* xs = XS + (size_t)xrow * KB;
    const float* xsc = XSC + (size_t)xrow * KB;

    float acc = 0.0f;
    uint32_t c_prev_block = 0u;
    const int chunk_mask = chunk_blocks - 1;

    #pragma unroll 2
    for (int kb = 0; kb < KB; ++kb) {
        const uint32_t aw = __ldg(&A_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t cw = __ldg(&C_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t xb = __ldg(&xp[(size_t)kb * 32]);
        const uint32_t cp = __shfl_up_sync(0xffffffffu, cw, 1);
        const uint32_t prev = (q == 0) ? (((kb & chunk_mask) == 0) ? 0u : c_prev_block) : cp;
        c_prev_block = __shfl_sync(0xffffffffu, cw, q3_lane);

        const float t = eval_6planes_nu6(aw, cw, prev, xb, w0, w1, __ldg(&xs[kb]));
        acc = fmaf(__ldg(&xsc[kb]), t, acc);
    }
    if (q == 0) {
        Y[(size_t)item * M + row] = acc * __half2float(__ldg(&S_row[row]));
    }
}

// 2-stage residual dense F2BP GEMV (4.015 bpw, 12 mma.b1 planes, D_c=512 zero-carry).
// Layout: A0, C0, A1, C1 are (KB, 4, M) uint32; S0, S1 are (M,) __half.
// Single-token decode: Y[row] = bf16(S0[row] * acc0 + S1[row] * acc1).
__global__ void f2bp_bitplane_dense2_kernel(
    const uint32_t* __restrict__ A0, const uint32_t* __restrict__ C0_buf,
    const __half* __restrict__ S0,
    const uint32_t* __restrict__ A1, const uint32_t* __restrict__ C1_buf,
    const __half* __restrict__ S1,
    const uint32_t* __restrict__ XP, const int* __restrict__ XS,
    const float* __restrict__ XSC, __nv_bfloat16* __restrict__ Y,
    int M, int KB, int chunk_blocks)
{
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int r0 = warp * 8;
    if (r0 >= M) return;

    const int q = lane & 3;
    const int row = r0 + (lane >> 2);
    const int q3_lane = (lane & ~3) | 3;
    const int w0 = 1 << (2 * q);
    const int w1 = (q == 3) ? -128 : (1 << (2 * q + 1));
    const uint32_t* xp = XP + (lane >> 2) * 4 + q;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint32_t c0_prev = 0u;
    uint32_t c1_prev = 0u;
    const int chunk_mask = chunk_blocks - 1;

    #pragma unroll 2
    for (int kb = 0; kb < KB; ++kb) {
        const size_t idx = ((size_t)kb * 4 + q) * M + row;
        const uint32_t xb = __ldg(&xp[(size_t)kb * 32]);
        const int xs_val = __ldg(&XS[kb]);
        const float xsc_val = __ldg(&XSC[kb]);
        const bool is_start = ((kb & chunk_mask) == 0);

        const uint32_t a0w = __ldg(&A0[idx]);
        const uint32_t c0w = __ldg(&C0_buf[idx]);
        const uint32_t c0p = __shfl_up_sync(0xffffffffu, c0w, 1);
        const uint32_t prev0 = (q == 0) ? (is_start ? 0u : c0_prev) : c0p;
        c0_prev = __shfl_sync(0xffffffffu, c0w, q3_lane);
        acc0 = fmaf(xsc_val, eval_6planes_nu6(a0w, c0w, prev0, xb, w0, w1, xs_val), acc0);

        const uint32_t a1w = __ldg(&A1[idx]);
        const uint32_t c1w = __ldg(&C1_buf[idx]);
        const uint32_t c1p = __shfl_up_sync(0xffffffffu, c1w, 1);
        const uint32_t prev1 = (q == 0) ? (is_start ? 0u : c1_prev) : c1p;
        c1_prev = __shfl_sync(0xffffffffu, c1w, q3_lane);
        acc1 = fmaf(xsc_val, eval_6planes_nu6(a1w, c1w, prev1, xb, w0, w1, xs_val), acc1);
    }
    if (q == 0) {
        const float out = acc0 * __half2float(__ldg(&S0[row])) + acc1 * __half2float(__ldg(&S1[row]));
        Y[row] = __float2bfloat16(out);
    }
}

extern "C" void launch_f2bp_bitplane_routed(
    const void* A, const void* C, const void* S, const void* OFF,
    const void* EID, const void* XP, const void* XS, const void* XSC,
    void* Y, int M, int KB, int W, int expand, int chunk_blocks, cudaStream_t stream)
{
    const int warps_per_cta = 4;
    dim3 grid((M / 8 + warps_per_cta - 1) / warps_per_cta, W);
    f2bp_bitplane_routed_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
        (const uint32_t*)A, (const uint32_t*)C, (const __half*)S, (const int32_t*)OFF,
        (const int32_t*)EID, (const uint32_t*)XP, (const int*)XS, (const float*)XSC,
        (float*)Y, M, KB, expand, chunk_blocks);
}

extern "C" void launch_f2bp_bitplane_dense2(
    const void* A0, const void* C0_buf, const void* S0,
    const void* A1, const void* C1_buf, const void* S1,
    const void* XP, const void* XS, const void* XSC, void* Y,
    int M, int KB, int chunk_blocks, cudaStream_t stream)
{
    const int warps_per_cta = (M <= 2048) ? 1 : 2;
    int grid = (M / 8 + warps_per_cta - 1) / warps_per_cta;
    f2bp_bitplane_dense2_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
        (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
        (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
        (const uint32_t*)XP, (const int*)XS, (const float*)XSC, (__nv_bfloat16*)Y,
        M, KB, chunk_blocks);
}

// ============================================================================
// F2BP PLE engram lookup: gather rows (N, 4) uint32 A, C and (N,) __half S
// from resident (optionally host-pinned mapped) arenas, decode 6 planes
// in-register (zero lookup tables, zero S0), apply inverse RHT-128, store BF16.
// ============================================================================

__device__ __forceinline__ void fwht128_f2bp(float* v) {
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
    const float inv = 0.08838834764831845f; // 1 / sqrt(128)
    #pragma unroll
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}

__global__ void f2bp_engram_lookup_kernel(
    const uint32_t* __restrict__ Aptr,
    const uint32_t* __restrict__ Cptr,
    const __half*   __restrict__ Sptr,
    const float*    __restrict__ S1ptr,
    const float*    __restrict__ S2ptr,
    const int64_t*  __restrict__ IDSptr,
    __nv_bfloat16*  __restrict__ OUTptr,
    int rows_total)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows_total) return;
    int64_t gid = IDSptr[row];
    const uint32_t* Ap = Aptr + gid * 4;
    const uint32_t* Cp = Cptr + gid * 4;
    const float scale = __half2float(Sptr[gid]);

    float v[128];
    uint32_t prev = 0u;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t aw = Ap[q];
        const uint32_t cw = Cp[q];
        const uint32_t c1 = __funnelshift_l(prev, cw, 1);
        const uint32_t c2 = __funnelshift_l(prev, cw, 2);
        const uint32_t c3 = __funnelshift_l(prev, cw, 3);
        const uint32_t c4 = __funnelshift_l(prev, cw, 4);
        const uint32_t c5 = __funnelshift_l(prev, cw, 5);
        const uint32_t c6 = __funnelshift_l(prev, cw, 6);
        prev = cw;

        const uint32_t t56 = c5 ^ c6;
        const uint32_t t456 = c4 ^ t56;
        const uint32_t t3456 = c3 ^ t456;

        const uint32_t p0 = aw ^ t3456;
        const uint32_t p1 = cw ^ t3456;
        const uint32_t p2 = c1 ^ t456;
        const uint32_t p3 = c1 ^ c2 ^ c5;
        const uint32_t p4 = c3 ^ t56;
        const uint32_t p5 = c1 ^ t3456 ^ c6;

        #pragma unroll
        for (int b = 0; b < 32; ++b) {
            float val = C_SUM;
            if ((p0 >> b) & 1u) val -= 2.0f * C0;
            if ((p1 >> b) & 1u) val -= 2.0f * C1;
            if ((p2 >> b) & 1u) val -= 2.0f * C2;
            if ((p3 >> b) & 1u) val -= 2.0f * C3;
            if ((p4 >> b) & 1u) val -= 2.0f * C4;
            if ((p5 >> b) & 1u) val -= 2.0f * C5;
            v[q * 32 + b] = val * scale;
        }
    }
    fwht128_f2bp(v);
    #pragma unroll
    for (int i = 0; i < 128; ++i) v[i] *= S2ptr[i];
    fwht128_f2bp(v);
    __nv_bfloat16* out = OUTptr + (size_t)row * 128;
    #pragma unroll
    for (int i = 0; i < 128; ++i) out[i] = __float2bfloat16(v[i] * S1ptr[i]);
}

extern "C" void launch_f2bp_engram_lookup(
    const void* Aptr, const void* Cptr, const void* Sptr,
    const void* S1ptr, const void* S2ptr, const void* IDSptr,
    void* OUTptr, int rows_total, cudaStream_t stream)
{
    if (rows_total <= 0) return;
    int threads = 128;
    int blocks = (rows_total + threads - 1) / threads;
    f2bp_engram_lookup_kernel<<<blocks, threads, 0, stream>>>(
        (const uint32_t*)Aptr, (const uint32_t*)Cptr, (const __half*)Sptr,
        (const float*)S1ptr, (const float*)S2ptr, (const int64_t*)IDSptr,
        (__nv_bfloat16*)OUTptr, rows_total);
}

// Decode a 2-stage residual F2BP dense matrix (KB, 4, M) into rotated-domain float32 (M, K)
// for multi-token prefill (T > 1) where cuBLAS BF16 GEMM runs on rotated activations.
__global__ void f2bp_decode_dense2_rot_kernel(
    const uint32_t* __restrict__ A0, const uint32_t* __restrict__ C0_buf, const __half* __restrict__ S0,
    const uint32_t* __restrict__ A1, const uint32_t* __restrict__ C1_buf, const __half* __restrict__ S1,
    __nv_bfloat16* __restrict__ W_rot, int M, int KB, int chunk_blocks)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const float s0 = __half2float(S0[row]);
    const float s1 = __half2float(S1[row]);
    const int K = KB * 128;
    const int chunk_mask = chunk_blocks - 1;
    uint32_t prev0 = 0u, prev1 = 0u;

    for (int kb = 0; kb < KB; ++kb) {
        if ((kb & chunk_mask) == 0) { prev0 = 0u; prev1 = 0u; }
        for (int q = 0; q < 4; ++q) {
            const size_t idx = ((size_t)kb * 4 + q) * M + row;
            const uint32_t a0 = A0[idx], c0 = C0_buf[idx];
            const uint32_t a1 = A1[idx], c1 = C1_buf[idx];

            const uint32_t c0_1 = __funnelshift_l(prev0, c0, 1);
            const uint32_t c0_2 = __funnelshift_l(prev0, c0, 2);
            const uint32_t c0_3 = __funnelshift_l(prev0, c0, 3);
            const uint32_t c0_4 = __funnelshift_l(prev0, c0, 4);
            const uint32_t c0_5 = __funnelshift_l(prev0, c0, 5);
            const uint32_t c0_6 = __funnelshift_l(prev0, c0, 6);
            prev0 = c0;
            const uint32_t t0_56 = c0_5 ^ c0_6, t0_456 = c0_4 ^ t0_56, t0_3456 = c0_3 ^ t0_456;
            const uint32_t p0_0 = a0 ^ t0_3456, p0_1 = c0 ^ t0_3456, p0_2 = c0_1 ^ t0_456;
            const uint32_t p0_3 = c0_1 ^ c0_2 ^ c0_5, p0_4 = c0_3 ^ t0_56, p0_5 = c0_1 ^ t0_3456 ^ c0_6;

            const uint32_t c1_1 = __funnelshift_l(prev1, c1, 1);
            const uint32_t c1_2 = __funnelshift_l(prev1, c1, 2);
            const uint32_t c1_3 = __funnelshift_l(prev1, c1, 3);
            const uint32_t c1_4 = __funnelshift_l(prev1, c1, 4);
            const uint32_t c1_5 = __funnelshift_l(prev1, c1, 5);
            const uint32_t c1_6 = __funnelshift_l(prev1, c1, 6);
            prev1 = c1;
            const uint32_t t1_56 = c1_5 ^ c1_6, t1_456 = c1_4 ^ t1_56, t1_3456 = c1_3 ^ t1_456;
            const uint32_t p1_0 = a1 ^ t1_3456, p1_1 = c1 ^ t1_3456, p1_2 = c1_1 ^ t1_456;
            const uint32_t p1_3 = c1_1 ^ c1_2 ^ c1_5, p1_4 = c1_3 ^ t1_56, p1_5 = c1_1 ^ t1_3456 ^ c1_6;

            __nv_bfloat16* out = W_rot + (size_t)row * K + kb * 128 + q * 32;
            #pragma unroll
            for (int b = 0; b < 32; ++b) {
                float v0 = C_SUM;
                if ((p0_0 >> b) & 1u) v0 -= 2.0f * C0;
                if ((p0_1 >> b) & 1u) v0 -= 2.0f * C1;
                if ((p0_2 >> b) & 1u) v0 -= 2.0f * C2;
                if ((p0_3 >> b) & 1u) v0 -= 2.0f * C3;
                if ((p0_4 >> b) & 1u) v0 -= 2.0f * C4;
                if ((p0_5 >> b) & 1u) v0 -= 2.0f * C5;

                float v1 = C_SUM;
                if ((p1_0 >> b) & 1u) v1 -= 2.0f * C0;
                if ((p1_1 >> b) & 1u) v1 -= 2.0f * C1;
                if ((p1_2 >> b) & 1u) v1 -= 2.0f * C2;
                if ((p1_3 >> b) & 1u) v1 -= 2.0f * C3;
                if ((p1_4 >> b) & 1u) v1 -= 2.0f * C4;
                if ((p1_5 >> b) & 1u) v1 -= 2.0f * C5;

                out[b] = __float2bfloat16(v0 * s0 + v1 * s1);
            }
        }
    }
}

extern "C" void launch_f2bp_decode_dense2_rot(
    const void* A0, const void* C0_buf, const void* S0,
    const void* A1, const void* C1_buf, const void* S1,
    void* W_rot, int M, int KB, int chunk_blocks, cudaStream_t stream)
{
    int threads = 128;
    int blocks = (M + threads - 1) / threads;
    f2bp_decode_dense2_rot_kernel<<<blocks, threads, 0, stream>>>(
        (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
        (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
        (__nv_bfloat16*)W_rot, M, KB, chunk_blocks);
}

// ============================================================================
// Fused single-launch RHT-B (B in {128, 256, 512, 1024, 2048}) + per-128 int8
// quantization + mma.b1 bit-plane emission (XP, XS, XSC).
// Eliminates all eager PyTorch FWHT / bit-plane launches; 100% CUDA-graph safe.
// ============================================================================

__device__ __forceinline__ float silu_f32(float g) {
    return g / (1.0f + __expf(-g));
}

__device__ __forceinline__ void warp_fwht32(float& v) {
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, m);
        v = ((threadIdx.x & m) ? (o - v) : (v + o));
    }
}

__device__ __forceinline__ void reg_fwht4(float v[4]) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
}

__device__ __forceinline__ void reg_fwht8(float v[8]) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i+2], a1 = v[i+1], b1 = v[i+3];
        v[i] = a0 + b0; v[i+2] = a0 - b0; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i+4]; v[i] = a + b; v[i+4] = a - b; }
}

__device__ __forceinline__ void quantize_smem_planes(
    const float* smem, int32_t* __restrict__ XP, int32_t* __restrict__ XS,
    float* __restrict__ XSC, int B, int base_blk)
{
    // ZERO __syncthreads()! Each warp independently quantizes 128-element sub-blocks
    // (4 registers per lane: w=0..3 at offset w*32 + lane).
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nsub = B >> 7;
    const int nwarps = blockDim.x >> 5;

    for (int sub = wid; sub < nsub; sub += nwarps) {
        const float* p = smem + (sub << 7);
        float v0 = p[lane];
        float v1 = p[32 + lane];
        float v2 = p[64 + lane];
        float v3 = p[96 + lane];

        float av = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
        float sc = fmaxf(av * (1.0f / 127.0f), 1e-12f);
        float inv_sc = 1.0f / sc;

        int q0 = (int)fminf(fmaxf(rintf(v0 * inv_sc), -127.0f), 127.0f);
        int q1 = (int)fminf(fmaxf(rintf(v1 * inv_sc), -127.0f), 127.0f);
        int q2 = (int)fminf(fmaxf(rintf(v2 * inv_sc), -127.0f), 127.0f);
        int q3 = (int)fminf(fmaxf(rintf(v3 * inv_sc), -127.0f), 127.0f);

        int qs = q0 + q1 + q2 + q3;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) qs += __shfl_down_sync(0xffffffffu, qs, o);

        const int blk_idx = base_blk + sub;
        const uint32_t u0 = (uint32_t)(q0 & 0xFF);
        const uint32_t u1 = (uint32_t)(q1 & 0xFF);
        const uint32_t u2 = (uint32_t)(q2 & 0xFF);
        const uint32_t u3 = (uint32_t)(q3 & 0xFF);
        int32_t* xp_out = XP + (size_t)blk_idx * 32;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t m0 = __ballot_sync(0xffffffffu, (u0 >> k) & 1u);
            uint32_t m1 = __ballot_sync(0xffffffffu, (u1 >> k) & 1u);
            uint32_t m2 = __ballot_sync(0xffffffffu, (u2 >> k) & 1u);
            uint32_t m3 = __ballot_sync(0xffffffffu, (u3 >> k) & 1u);
            if (lane == 0) {
                xp_out[k * 4 + 0] = (int32_t)m0;
                xp_out[k * 4 + 1] = (int32_t)m1;
                xp_out[k * 4 + 2] = (int32_t)m2;
                xp_out[k * 4 + 3] = (int32_t)m3;
            }
        }
        if (lane == 0) {
            XS[blk_idx] = qs;
            XSC[blk_idx] = sc;
        }
    }
}

__device__ __forceinline__ void rht_smem_and_quantize(
    float* smem, const float* __restrict__ S1, const float* __restrict__ S2,
    int32_t* __restrict__ XP, int32_t* __restrict__ XS, float* __restrict__ XSC,
    int B, int base_blk)
{
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float inv_sqrtB = rsqrtf((float)B);

    if (B == 2048) {
        // 2-sync register+warp-shuffle double-RHT-2048: H_2048 = (H_8 x I_256)(I_8 x H_256)
        float v[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int idx = wid * 256 + e * 32 + lane;
            v[e] = smem[idx] * S1[idx];
            warp_fwht32(v[e]);
        }
        reg_fwht8(v);
        #pragma unroll
        for (int e = 0; e < 8; ++e) smem[wid * 256 + e * 32 + lane] = v[e];
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = smem[k * 256 + tid];
        reg_fwht8(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = v[k] * inv_sqrtB * S2[k * 256 + tid];
        reg_fwht8(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) smem[k * 256 + tid] = v[k];
        __syncthreads();

        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = smem[wid * 256 + e * 32 + lane];
            warp_fwht32(v[e]);
        }
        reg_fwht8(v);
        #pragma unroll
        for (int e = 0; e < 8; ++e) smem[wid * 256 + e * 32 + lane] = v[e] * inv_sqrtB;
        __syncthreads();
    } else if (B == 512) {
        // 2-sync register+warp-shuffle double-RHT-512: H_512 = (H_4 x I_128)(I_4 x H_128)
        // 4 warps active for H_128 (or all 8 warps: 2 elems/thread, H_64 x H_8 -> use 4 warps = 4 elems/thread)
        if (wid < 4) {
            float v[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int idx = wid * 128 + e * 32 + lane;
                v[e] = smem[idx] * S1[idx];
                warp_fwht32(v[e]);
            }
            reg_fwht4(v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) smem[wid * 128 + e * 32 + lane] = v[e];
        }
        __syncthreads();
        if (tid < 128) {
            float u[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) u[k] = smem[k * 128 + tid];
            reg_fwht4(u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) u[k] = u[k] * inv_sqrtB * S2[k * 128 + tid];
            reg_fwht4(u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) smem[k * 128 + tid] = u[k];
        }
        __syncthreads();
        if (wid < 4) {
            float v[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                v[e] = smem[wid * 128 + e * 32 + lane];
                warp_fwht32(v[e]);
            }
            reg_fwht4(v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) smem[wid * 128 + e * 32 + lane] = v[e] * inv_sqrtB;
        }
        __syncthreads();
    } else {
        // Generic fallback for B in {128, 256, 1024}
        const int halfB = B >> 1;
        for (int i = tid; i < B; i += blockDim.x) smem[i] *= S1[i];
        __syncthreads();
        for (int h = 1; h < B; h <<= 1) {
            const int hm1 = h - 1;
            for (int p = tid; p < halfB; p += blockDim.x) {
                const int i0 = ((p & ~hm1) << 1) | (p & hm1);
                const int i1 = i0 + h;
                const float a = smem[i0], b = smem[i1];
                smem[i0] = a + b; smem[i1] = a - b;
            }
            __syncthreads();
        }
        for (int i = tid; i < B; i += blockDim.x) smem[i] = smem[i] * inv_sqrtB * S2[i];
        __syncthreads();
        for (int h = 1; h < B; h <<= 1) {
            const int hm1 = h - 1;
            for (int p = tid; p < halfB; p += blockDim.x) {
                const int i0 = ((p & ~hm1) << 1) | (p & hm1);
                const int i1 = i0 + h;
                const float a = smem[i0], b = smem[i1];
                smem[i0] = a + b; smem[i1] = a - b;
            }
            __syncthreads();
        }
        for (int i = tid; i < B; i += blockDim.x) smem[i] *= inv_sqrtB;
        __syncthreads();
    }

    quantize_smem_planes(smem, XP, XS, XSC, B, base_blk);
}

__global__ void f2bp_rht_quant_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ S1, const float* __restrict__ S2,
    int32_t* __restrict__ XP, int32_t* __restrict__ XS, float* __restrict__ XSC,
    int K, int B)
{
    __shared__ float smem[2048];
    const int nchunks = K / B;
    const int cid = blockIdx.x;
    const int row = cid / nchunks;
    const int ch = cid - row * nchunks;
    const __nv_bfloat16* src = X + (size_t)row * K + (size_t)ch * B;
    for (int i = threadIdx.x; i < B; i += blockDim.x) smem[i] = __bfloat162float(src[i]);
    __syncthreads();
    const int base_blk = (row * (K >> 7)) + (ch * (B >> 7));
    rht_smem_and_quantize(smem, S1, S2, XP, XS, XSC, B, base_blk);
}

__global__ void f2bp_rht_quant_fp32_kernel(
    const float* __restrict__ X,
    const float* __restrict__ S1, const float* __restrict__ S2,
    int32_t* __restrict__ XP, int32_t* __restrict__ XS, float* __restrict__ XSC,
    int K, int B)
{
    __shared__ float smem[2048];
    const int nchunks = K / B;
    const int cid = blockIdx.x;
    const int row = cid / nchunks;
    const int ch = cid - row * nchunks;
    const float* src = X + (size_t)row * K + (size_t)ch * B;
    for (int i = threadIdx.x; i < B; i += blockDim.x) smem[i] = src[i];
    __syncthreads();
    const int base_blk = (row * (K >> 7)) + (ch * (B >> 7));
    rht_smem_and_quantize(smem, S1, S2, XP, XS, XSC, B, base_blk);
}

__global__ void f2bp_silu_rht_quant_fp32_kernel(
    const float* __restrict__ G, const float* __restrict__ U, int row_stride,
    const float* __restrict__ S1, const float* __restrict__ S2,
    int32_t* __restrict__ XP, int32_t* __restrict__ XS, float* __restrict__ XSC,
    int K, int B)
{
    __shared__ float smem[2048];
    const int nchunks = K / B;
    const int cid = blockIdx.x;
    const int row = cid / nchunks;
    const int ch = cid - row * nchunks;
    const size_t off = (size_t)row * row_stride + (size_t)ch * B;
    for (int i = threadIdx.x; i < B; i += blockDim.x) {
        smem[i] = silu_f32(G[off + i]) * U[off + i];
    }
    __syncthreads();
    const int base_blk = (row * (K >> 7)) + (ch * (B >> 7));
    rht_smem_and_quantize(smem, S1, S2, XP, XS, XSC, B, base_blk);
}

extern "C" void launch_f2bp_rht_quant_bf16(
    const void* X, const void* S1, const void* S2,
    void* XP, void* XS, void* XSC, int N, int K, int B, cudaStream_t stream)
{
    const int blocks = N * (K / B);
    f2bp_rht_quant_bf16_kernel<<<blocks, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const float*)S1, (const float*)S2,
        (int32_t*)XP, (int32_t*)XS, (float*)XSC, K, B);
}

extern "C" void launch_f2bp_rht_quant_fp32(
    const void* X, const void* S1, const void* S2,
    void* XP, void* XS, void* XSC, int N, int K, int B, cudaStream_t stream)
{
    const int blocks = N * (K / B);
    f2bp_rht_quant_fp32_kernel<<<blocks, 256, 0, stream>>>(
        (const float*)X, (const float*)S1, (const float*)S2,
        (int32_t*)XP, (int32_t*)XS, (float*)XSC, K, B);
}

extern "C" void launch_f2bp_silu_rht_quant_fp32(
    const void* G, const void* U, int row_stride,
    const void* S1, const void* S2,
    void* XP, void* XS, void* XSC, int N, int K, int B, cudaStream_t stream)
{
    const int blocks = N * (K / B);
    f2bp_silu_rht_quant_fp32_kernel<<<blocks, 256, 0, stream>>>(
        (const float*)G, (const float*)U, row_stride,
        (const float*)S1, (const float*)S2,
        (int32_t*)XP, (int32_t*)XS, (float*)XSC, K, B);
}

// Fused silu(gate) * up for contiguous BF16 [2 * K] (e.g. stacked shared_expert gate_up output)
__global__ void f2bp_silu_rht_quant_bf16_kernel(
    const __nv_bfloat16* __restrict__ GU, int K,
    const float* __restrict__ S1, const float* __restrict__ S2,
    int32_t* __restrict__ XP, int32_t* __restrict__ XS, float* __restrict__ XSC,
    int B)
{
    __shared__ float smem[2048];
    const int nchunks = K / B;
    const int cid = blockIdx.x;
    const int row = cid / nchunks;
    const int ch = cid - row * nchunks;
    const __nv_bfloat16* gptr = GU + (size_t)row * (2 * K) + (size_t)ch * B;
    const __nv_bfloat16* uptr = gptr + K;
    for (int i = threadIdx.x; i < B; i += blockDim.x) {
        smem[i] = silu_f32(__bfloat162float(gptr[i])) * __bfloat162float(uptr[i]);
    }
    __syncthreads();
    const int base_blk = (row * (K >> 7)) + (ch * (B >> 7));
    rht_smem_and_quantize(smem, S1, S2, XP, XS, XSC, B, base_blk);
}

extern "C" void launch_f2bp_silu_rht_quant_bf16(
    const void* GU, int N, int K,
    const void* S1, const void* S2,
    void* XP, void* XS, void* XSC, int B, cudaStream_t stream)
{
    const int blocks = N * (K / B);
    f2bp_silu_rht_quant_bf16_kernel<<<blocks, 256, 0, stream>>>(
        (const __nv_bfloat16*)GU, K,
        (const float*)S1, (const float*)S2,
        (int32_t*)XP, (int32_t*)XS, (float*)XSC, B);
}

// Fused RHT-B + int8 bit-planes + 1-row BF16 gate dot product (dot(X, WG) -> GATE_OUT).
__global__ void f2bp_rht_quant_bf16_gate_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ WG,
    const float* __restrict__ S1, const float* __restrict__ S2,
    int32_t* __restrict__ XP, int32_t* __restrict__ XS, float* __restrict__ XSC,
    __nv_bfloat16* __restrict__ GATE_OUT, int B)
{
    __shared__ float smem[2048];
    __shared__ float s_dot[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float d = 0.0f;
    for (int i = tid; i < B; i += blockDim.x) {
        float xv = __bfloat162float(X[i]);
        smem[i] = xv;
        d = fmaf(xv, __bfloat162float(WG[i]), d);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) d += __shfl_down_sync(0xffffffffu, d, o);
    if (lane == 0) s_dot[wid] = d;
    __syncthreads();
    if (tid == 0) {
        float tot = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3] + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];
        GATE_OUT[0] = __float2bfloat16(tot);
    }
    rht_smem_and_quantize(smem, S1, S2, XP, XS, XSC, B, 0);
}

extern "C" void launch_f2bp_rht_quant_bf16_gate(
    const void* X, const void* WG, const void* S1, const void* S2,
    void* XP, void* XS, void* XSC, void* GATE_OUT, int B, cudaStream_t stream)
{
    f2bp_rht_quant_bf16_gate_kernel<<<1, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const __nv_bfloat16*)WG,
        (const float*)S1, (const float*)S2,
        (int32_t*)XP, (int32_t*)XS, (float*)XSC,
        (__nv_bfloat16*)GATE_OUT, B);
}

// ============================================================================
// Batched T = 1..8 2-stage residual F2BP dense verify GEMM on binary tensor cores.
// Loads each 4.015-bpw weight tile ONCE from HBM, decodes the 12 bit-planes ONCE
// in registers, and accumulates all T verification tokens in register arrays
// acc0[T], acc1[T] (0 local-memory spills).
// ============================================================================

template <int T_CONST>
__global__ void f2bp_bitplane_dense2_multi_kernel(
    const uint32_t* __restrict__ A0, const uint32_t* __restrict__ C0_buf,
    const __half* __restrict__ S0,
    const uint32_t* __restrict__ A1, const uint32_t* __restrict__ C1_buf,
    const __half* __restrict__ S1,
    const uint32_t* __restrict__ XP, const int* __restrict__ XS,
    const float* __restrict__ XSC, __nv_bfloat16* __restrict__ Y,
    int M, int KB, int chunk_blocks)
{
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int r0 = warp * 8;
    if (r0 >= M) return;

    const int q = lane & 3;
    const int row = r0 + (lane >> 2);
    const int q3_lane = (lane & ~3) | 3;
    const int w0 = 1 << (2 * q);
    const int w1 = (q == 3) ? -128 : (1 << (2 * q + 1));
    const int xp_lane_off = (lane >> 2) * 4 + q;
    const int chunk_mask = chunk_blocks - 1;
    const float neg2c[6] = {-2.0f * C0, -2.0f * C1, -2.0f * C2, -2.0f * C3, -2.0f * C4, -2.0f * C5};

    float acc0[T_CONST];
    float acc1[T_CONST];
    #pragma unroll
    for (int t = 0; t < T_CONST; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    uint32_t c0_prev = 0u;
    uint32_t c1_prev = 0u;

    for (int kb = 0; kb < KB; ++kb) {
        const size_t idx = ((size_t)kb * 4 + q) * M + row;
        const bool is_start = ((kb & chunk_mask) == 0);

        // Stage 0: load & decode 6 planes ONCE for all T tokens
        const uint32_t a0w = __ldg(&A0[idx]);
        const uint32_t c0w = __ldg(&C0_buf[idx]);
        const uint32_t c0p = __shfl_up_sync(0xffffffffu, c0w, 1);
        const uint32_t prev0 = (q == 0) ? (is_start ? 0u : c0_prev) : c0p;
        c0_prev = __shfl_sync(0xffffffffu, c0w, q3_lane);

        const uint32_t s0_c1 = __funnelshift_l(prev0, c0w, 1);
        const uint32_t s0_c2 = __funnelshift_l(prev0, c0w, 2);
        const uint32_t s0_c3 = __funnelshift_l(prev0, c0w, 3);
        const uint32_t s0_c4 = __funnelshift_l(prev0, c0w, 4);
        const uint32_t s0_c5 = __funnelshift_l(prev0, c0w, 5);
        const uint32_t s0_c6 = __funnelshift_l(prev0, c0w, 6);
        const uint32_t s0_t56 = s0_c5 ^ s0_c6;
        const uint32_t s0_t456 = s0_c4 ^ s0_t56;
        const uint32_t s0_t3456 = s0_c3 ^ s0_t456;
        const uint32_t p0[6] = {
            a0w ^ s0_t3456, c0w ^ s0_t3456, s0_c1 ^ s0_t456,
            s0_c1 ^ s0_c2 ^ s0_c5, s0_c3 ^ s0_t56, s0_c1 ^ s0_t3456 ^ s0_c6
        };

        // Stage 1: load & decode 6 planes ONCE for all T tokens
        const uint32_t a1w = __ldg(&A1[idx]);
        const uint32_t c1w = __ldg(&C1_buf[idx]);
        const uint32_t c1p = __shfl_up_sync(0xffffffffu, c1w, 1);
        const uint32_t prev1 = (q == 0) ? (is_start ? 0u : c1_prev) : c1p;
        c1_prev = __shfl_sync(0xffffffffu, c1w, q3_lane);

        const uint32_t s1_c1 = __funnelshift_l(prev1, c1w, 1);
        const uint32_t s1_c2 = __funnelshift_l(prev1, c1w, 2);
        const uint32_t s1_c3 = __funnelshift_l(prev1, c1w, 3);
        const uint32_t s1_c4 = __funnelshift_l(prev1, c1w, 4);
        const uint32_t s1_c5 = __funnelshift_l(prev1, c1w, 5);
        const uint32_t s1_c6 = __funnelshift_l(prev1, c1w, 6);
        const uint32_t s1_t56 = s1_c5 ^ s1_c6;
        const uint32_t s1_t456 = s1_c4 ^ s1_t56;
        const uint32_t s1_t3456 = s1_c3 ^ s1_t456;
        const uint32_t p1[6] = {
            a1w ^ s1_t3456, c1w ^ s1_t3456, s1_c1 ^ s1_t456,
            s1_c1 ^ s1_c2 ^ s1_c5, s1_c3 ^ s1_t56, s1_c1 ^ s1_t3456 ^ s1_c6
        };

        #pragma unroll
        for (int t = 0; t < T_CONST; ++t) {
            const uint32_t xb = __ldg(&XP[((size_t)t * KB + kb) * 32 + xp_lane_off]);
            const float xs_sum = C_SUM * (float)__ldg(&XS[(size_t)t * KB + kb]);
            const float xsc_val = __ldg(&XSC[(size_t)t * KB + kb]);

            float v0 = 0.0f;
            float v1 = 0.0f;
            #pragma unroll
            for (int m = 0; m < 6; ++m) {
                int d0, d1;
                mma_and_popc(p0[m], xb, d0, d1);
                v0 = fmaf(neg2c[m], (float)(w0 * d0 + w1 * d1), v0);
                mma_and_popc(p1[m], xb, d0, d1);
                v1 = fmaf(neg2c[m], (float)(w0 * d0 + w1 * d1), v1);
            }
            v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
            acc0[t] = fmaf(xsc_val, v0 + xs_sum, acc0[t]);
            acc1[t] = fmaf(xsc_val, v1 + xs_sum, acc1[t]);
        }
    }

    if (q == 0) {
        const float s0 = __half2float(__ldg(&S0[row]));
        const float s1 = __half2float(__ldg(&S1[row]));
        #pragma unroll
        for (int t = 0; t < T_CONST; ++t) {
            Y[(size_t)t * M + row] = __float2bfloat16(acc0[t] * s0 + acc1[t] * s1);
        }
    }
}

extern "C" void launch_f2bp_bitplane_dense2_multi(
    const void* A0, const void* C0_buf, const void* S0,
    const void* A1, const void* C1_buf, const void* S1,
    const void* XP, const void* XS, const void* XSC, void* Y,
    int M, int KB, int T, int chunk_blocks, cudaStream_t stream)
{
    const int warps_per_cta = (M <= 2048) ? 1 : 2;
    const int grid = (M / 8 + warps_per_cta - 1) / warps_per_cta;
    const int threads = warps_per_cta * 32;
    switch (T) {
        case 1:
            f2bp_bitplane_dense2_multi_kernel<1><<<grid, threads, 0, stream>>>(
                (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
                (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
                (const uint32_t*)XP, (const int*)XS, (const float*)XSC, (__nv_bfloat16*)Y,
                M, KB, chunk_blocks);
            break;
        case 2:
            f2bp_bitplane_dense2_multi_kernel<2><<<grid, threads, 0, stream>>>(
                (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
                (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
                (const uint32_t*)XP, (const int*)XS, (const float*)XSC, (__nv_bfloat16*)Y,
                M, KB, chunk_blocks);
            break;
        case 3:
            f2bp_bitplane_dense2_multi_kernel<3><<<grid, threads, 0, stream>>>(
                (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
                (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
                (const uint32_t*)XP, (const int*)XS, (const float*)XSC, (__nv_bfloat16*)Y,
                M, KB, chunk_blocks);
            break;
        case 4:
            f2bp_bitplane_dense2_multi_kernel<4><<<grid, threads, 0, stream>>>(
                (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
                (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
                (const uint32_t*)XP, (const int*)XS, (const float*)XSC, (__nv_bfloat16*)Y,
                M, KB, chunk_blocks);
            break;
        case 5:
            f2bp_bitplane_dense2_multi_kernel<5><<<grid, threads, 0, stream>>>(
                (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
                (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
                (const uint32_t*)XP, (const int*)XS, (const float*)XSC, (__nv_bfloat16*)Y,
                M, KB, chunk_blocks);
            break;
        case 6:
            f2bp_bitplane_dense2_multi_kernel<6><<<grid, threads, 0, stream>>>(
                (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
                (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
                (const uint32_t*)XP, (const int*)XS, (const float*)XSC, (__nv_bfloat16*)Y,
                M, KB, chunk_blocks);
            break;
        case 7:
            f2bp_bitplane_dense2_multi_kernel<7><<<grid, threads, 0, stream>>>(
                (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
                (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
                (const uint32_t*)XP, (const int*)XS, (const float*)XSC, (__nv_bfloat16*)Y,
                M, KB, chunk_blocks);
            break;
        case 8:
            f2bp_bitplane_dense2_multi_kernel<8><<<grid, threads, 0, stream>>>(
                (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
                (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
                (const uint32_t*)XP, (const int*)XS, (const float*)XSC, (__nv_bfloat16*)Y,
                M, KB, chunk_blocks);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                f2bp_bitplane_dense2_multi_kernel<1><<<grid, threads, 0, stream>>>(
                    (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
                    (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
                    (const uint32_t*)XP + (size_t)t * KB * 32,
                    (const int*)XS + (size_t)t * KB,
                    (const float*)XSC + (size_t)t * KB,
                    (__nv_bfloat16*)Y + (size_t)t * M,
                    M, KB, chunk_blocks);
            }
            break;
    }
}

// Batched T-row fused RHT-B + int8 bit-planes + 1-row BF16 gate dot product.
__global__ void f2bp_rht_quant_bf16_gate_multi_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ WG,
    const float* __restrict__ S1, const float* __restrict__ S2,
    int32_t* __restrict__ XP, int32_t* __restrict__ XS, float* __restrict__ XSC,
    __nv_bfloat16* __restrict__ GATE_OUT, int B)
{
    __shared__ float smem[2048];
    __shared__ float s_dot[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xrow = X + (size_t)row * B;
    float d = 0.0f;
    for (int i = tid; i < B; i += blockDim.x) {
        float xv = __bfloat162float(xrow[i]);
        smem[i] = xv;
        d = fmaf(xv, __bfloat162float(WG[i]), d);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) d += __shfl_down_sync(0xffffffffu, d, o);
    if (lane == 0) s_dot[wid] = d;
    __syncthreads();
    if (tid == 0) {
        float tot = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3] + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];
        GATE_OUT[row] = __float2bfloat16(tot);
    }
    rht_smem_and_quantize(smem, S1, S2, XP, XS, XSC, B, row * (B >> 7));
}

extern "C" void launch_f2bp_rht_quant_bf16_gate_multi(
    const void* X, const void* WG, const void* S1, const void* S2,
    void* XP, void* XS, void* XSC, void* GATE_OUT, int T, int B, cudaStream_t stream)
{
    f2bp_rht_quant_bf16_gate_multi_kernel<<<T, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const __nv_bfloat16*)WG,
        (const float*)S1, (const float*)S2,
        (int32_t*)XP, (int32_t*)XS, (float*)XSC,
        (__nv_bfloat16*)GATE_OUT, B);
}

// ============================================================================
// Zero-Carry Chunk-Parallel Split-K F2BP -> BF16 Tensor Core (mma.m16n8k16)
// GEMM for multi-token verify (T = 2..8).
//
// Reads 4.015 bpw 2-stage F2BP weights (half the HBM traffic of int8), decodes
// 32 weights per lane in registers, and computes all T <= 8 tokens in a single
// mma.m16n8k16.row.col.f32.bf16.bf16.f32 instruction using K-index permutation
// invariance (ZERO inter-lane shuffles, ZERO shared memory for weights/acts).
// Because D_c = 512 (chunk_blocks = 4) is zero-carry, split-K warps start at
// chunk boundaries with c_prev = 0 and zero cross-warp carry!
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_bf16_f2bp(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t f32_pair_to_bf16x2(float fa, float fb) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(fa), "f"(fb));
    return out;
}

__device__ __forceinline__ float decode_1wt_f2bp(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, uint32_t p4, uint32_t p5, int j)
{
    float v = ((p0 >> j) & 1u) ? -C0 : C0;
    v += ((p1 >> j) & 1u) ? -C1 : C1;
    v += ((p2 >> j) & 1u) ? -C2 : C2;
    v += ((p3 >> j) & 1u) ? -C3 : C3;
    v += ((p4 >> j) & 1u) ? -C4 : C4;
    v += ((p5 >> j) & 1u) ? -C5 : C5;
    return v;
}

__device__ __forceinline__ void decode_6planes_word(
    uint32_t aw, uint32_t cw, uint32_t prev,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3, uint32_t& p4, uint32_t& p5)
{
    const uint32_t c1 = __funnelshift_l(prev, cw, 1);
    const uint32_t c2 = __funnelshift_l(prev, cw, 2);
    const uint32_t c3 = __funnelshift_l(prev, cw, 3);
    const uint32_t c4 = __funnelshift_l(prev, cw, 4);
    const uint32_t c5 = __funnelshift_l(prev, cw, 5);
    const uint32_t c6 = __funnelshift_l(prev, cw, 6);
    const uint32_t t56 = c5 ^ c6;
    const uint32_t t456 = c4 ^ t56;
    const uint32_t t3456 = c3 ^ t456;
    p0 = aw ^ t3456;
    p1 = cw ^ t3456;
    p2 = c1 ^ t456;
    p3 = c1 ^ c2 ^ c5;
    p4 = c3 ^ t56;
    p5 = c1 ^ t3456 ^ c6;
}

// 2-sync Kronecker RHT-B -> BF16 output (no quantization, no ballot).
__device__ __forceinline__ void rht_smem_to_bf16(
    float* smem, const float* __restrict__ S1, const float* __restrict__ S2,
    __nv_bfloat16* __restrict__ dst, int B)
{
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float inv_sqrtB = rsqrtf((float)B);

    if (B == 2048) {
        float v[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int idx = wid * 256 + e * 32 + lane;
            v[e] = smem[idx] * S1[idx];
            warp_fwht32(v[e]);
        }
        reg_fwht8(v);
        #pragma unroll
        for (int e = 0; e < 8; ++e) smem[wid * 256 + e * 32 + lane] = v[e];
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = smem[k * 256 + tid];
        reg_fwht8(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = v[k] * inv_sqrtB * S2[k * 256 + tid];
        reg_fwht8(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) smem[k * 256 + tid] = v[k];
        __syncthreads();

        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int idx = wid * 256 + e * 32 + lane;
            v[e] = smem[idx];
            warp_fwht32(v[e]);
        }
        reg_fwht8(v);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            dst[wid * 256 + e * 32 + lane] = __float2bfloat16(v[e] * inv_sqrtB);
        }
    } else if (B == 512) {
        if (wid < 4) {
            float v[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int idx = wid * 128 + e * 32 + lane;
                v[e] = smem[idx] * S1[idx];
                warp_fwht32(v[e]);
            }
            reg_fwht4(v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) smem[wid * 128 + e * 32 + lane] = v[e];
        }
        __syncthreads();
        if (tid < 128) {
            float u[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) u[k] = smem[k * 128 + tid];
            reg_fwht4(u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) u[k] = u[k] * inv_sqrtB * S2[k * 128 + tid];
            reg_fwht4(u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) smem[k * 128 + tid] = u[k];
        }
        __syncthreads();
        if (wid < 4) {
            float v[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                v[e] = smem[wid * 128 + e * 32 + lane];
                warp_fwht32(v[e]);
            }
            reg_fwht4(v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                dst[wid * 128 + e * 32 + lane] = __float2bfloat16(v[e] * inv_sqrtB);
            }
        }
    } else {
        const int halfB = B >> 1;
        for (int i = tid; i < B; i += blockDim.x) smem[i] *= S1[i];
        __syncthreads();
        for (int h = 1; h < B; h <<= 1) {
            const int hm1 = h - 1;
            for (int p = tid; p < halfB; p += blockDim.x) {
                const int i0 = ((p & ~hm1) << 1) | (p & hm1);
                const int i1 = i0 + h;
                const float a = smem[i0], b = smem[i1];
                smem[i0] = a + b; smem[i1] = a - b;
            }
            __syncthreads();
        }
        for (int i = tid; i < B; i += blockDim.x) smem[i] = smem[i] * inv_sqrtB * S2[i];
        __syncthreads();
        for (int h = 1; h < B; h <<= 1) {
            const int hm1 = h - 1;
            for (int p = tid; p < halfB; p += blockDim.x) {
                const int i0 = ((p & ~hm1) << 1) | (p & hm1);
                const int i1 = i0 + h;
                const float a = smem[i0], b = smem[i1];
                smem[i0] = a + b; smem[i1] = a - b;
            }
            __syncthreads();
        }
        for (int i = tid; i < B; i += blockDim.x) dst[i] = __float2bfloat16(smem[i] * inv_sqrtB);
    }
}

__global__ void f2bp_rht_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ S1, const float* __restrict__ S2,
    __nv_bfloat16* __restrict__ X_ROT, int K, int B)
{
    __shared__ float smem[2048];
    const int nchunks = K / B;
    const int cid = blockIdx.x;
    const int row = cid / nchunks;
    const int ch = cid - row * nchunks;
    const size_t off = (size_t)row * K + (size_t)ch * B;
    for (int i = threadIdx.x; i < B; i += blockDim.x) smem[i] = __bfloat162float(X[off + i]);
    __syncthreads();
    rht_smem_to_bf16(smem, S1, S2, X_ROT + off, B);
}

__global__ void f2bp_silu_rht_bf16_kernel(
    const __nv_bfloat16* __restrict__ GU, int K,
    const float* __restrict__ S1, const float* __restrict__ S2,
    __nv_bfloat16* __restrict__ X_ROT, int B)
{
    __shared__ float smem[2048];
    const int nchunks = K / B;
    const int cid = blockIdx.x;
    const int row = cid / nchunks;
    const int ch = cid - row * nchunks;
    const __nv_bfloat16* gptr = GU + (size_t)row * (2 * K) + (size_t)ch * B;
    const __nv_bfloat16* uptr = gptr + K;
    for (int i = threadIdx.x; i < B; i += blockDim.x) {
        smem[i] = silu_f32(__bfloat162float(gptr[i])) * __bfloat162float(uptr[i]);
    }
    __syncthreads();
    rht_smem_to_bf16(smem, S1, S2, X_ROT + (size_t)row * K + (size_t)ch * B, B);
}

// Fused RHT-B -> BOTH rotated BF16 (for shared_expert BF16 TC) AND int8 bit-planes (for routed mma.b1)
// AND shared_expert_gate dot(X, WG) in ONE single kernel launch!
__global__ void f2bp_rht_dual_gate_multi_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ WG,
    const float* __restrict__ S1, const float* __restrict__ S2,
    __nv_bfloat16* __restrict__ X_ROT,
    int32_t* __restrict__ XP, int32_t* __restrict__ XS, float* __restrict__ XSC,
    __nv_bfloat16* __restrict__ GATE_OUT, int B)
{
    __shared__ float smem[2048];
    __shared__ float s_dot[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xrow = X + (size_t)row * B;
    float d = 0.0f;
    for (int i = tid; i < B; i += blockDim.x) {
        float xv = __bfloat162float(xrow[i]);
        smem[i] = xv;
        d = fmaf(xv, __bfloat162float(WG[i]), d);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) d += __shfl_down_sync(0xffffffffu, d, o);
    if (lane == 0) s_dot[wid] = d;
    __syncthreads();
    if (tid == 0) {
        float tot = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3] + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];
        GATE_OUT[row] = __float2bfloat16(tot);
    }
    // Run 2-sync RHT-B in smem, then emit BOTH X_ROT (BF16) and (XP, XS, XSC) (int8 planes)
    rht_smem_and_quantize(smem, S1, S2, XP, XS, XSC, B, row * (B >> 7));
    __nv_bfloat16* dst = X_ROT + (size_t)row * B;
    for (int i = tid; i < B; i += blockDim.x) dst[i] = __float2bfloat16(smem[i]);
}

// Zero-carry chunk-parallel Split-K F2BP -> BF16 TC GEMM.
// SPLITK in {1, 2, 4}: 4 warps per block.
//   SPLITK=4 -> 16 rows/block (4 warps split chunks of 4 blocks = 512 weights)
//   SPLITK=2 -> 32 rows/block (2 warps per 16 rows)
//   SPLITK=1 -> 64 rows/block (1 warp per 16 rows)
template <int SPLITK>
__global__ void f2bp_dense2_bf16mma_kernel(
    const uint32_t* __restrict__ A0, const uint32_t* __restrict__ C0_buf, const __half* __restrict__ S0,
    const uint32_t* __restrict__ A1, const uint32_t* __restrict__ C1_buf, const __half* __restrict__ S1,
    const __nv_bfloat16* __restrict__ X_ROT, __nv_bfloat16* __restrict__ Y,
    int M, int KB, int T, int chunk_blocks)
{
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int rloc = wid / SPLITK;
    const int slice = wid % SPLITK;
    const int rows_per_block = (4 / SPLITK) * 16;
    const int r0 = blockIdx.x * rows_per_block + rloc * 16;
    if (r0 >= M) return;

    const int g = lane >> 2;        // 0..7
    const int q = lane & 3;         // 0..3 (32-weight word index within 128-weight block)
    const int q3_lane = (lane & ~3) | 3;
    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const bool v0 = row0 < M;
    const bool v1 = row1 < M;
    const int rr0 = v0 ? row0 : 0;
    const int rr1 = v1 ? row1 : 0;

    const float s0_r0 = v0 ? __half2float(__ldg(&S0[rr0])) : 0.0f;
    const float s1_r0 = v0 ? __half2float(__ldg(&S1[rr0])) : 0.0f;
    const float s0_r1 = v1 ? __half2float(__ldg(&S0[rr1])) : 0.0f;
    const float s1_r1 = v1 ? __half2float(__ldg(&S1[rr1])) : 0.0f;

    const bool vt = g < T;
    const int K = KB * 128;
    const uint4* xrow = (const uint4*)(X_ROT + (size_t)(vt ? g : 0) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int nchunks = KB / chunk_blocks;

    for (int ch = slice; ch < nchunks; ch += SPLITK) {
        // Zero-carry chunk boundary: c_prev is EXACTLY 0 at the start of every chunk!
        uint32_t c0p_r0 = 0u, c1p_r0 = 0u;
        uint32_t c0p_r1 = 0u, c1p_r1 = 0u;

        for (int b = 0; b < chunk_blocks; ++b) {
            const int kb = ch * chunk_blocks + b;
            const size_t base = ((size_t)kb * 4 + q) * M;

            // Load 2-stage F2BP words for row0 and row1
            const uint32_t a0_0 = __ldg(&A0[base + rr0]);
            const uint32_t c0_0 = __ldg(&C0_buf[base + rr0]);
            const uint32_t a1_0 = __ldg(&A1[base + rr0]);
            const uint32_t c1_0 = __ldg(&C1_buf[base + rr0]);

            const uint32_t a0_1 = __ldg(&A0[base + rr1]);
            const uint32_t c0_1 = __ldg(&C0_buf[base + rr1]);
            const uint32_t a1_1 = __ldg(&A1[base + rr1]);
            const uint32_t c1_1 = __ldg(&C1_buf[base + rr1]);

            const uint32_t c0_0_sh = __shfl_up_sync(0xffffffffu, c0_0, 1);
            const uint32_t c1_0_sh = __shfl_up_sync(0xffffffffu, c1_0, 1);
            const uint32_t c0_1_sh = __shfl_up_sync(0xffffffffu, c0_1, 1);
            const uint32_t c1_1_sh = __shfl_up_sync(0xffffffffu, c1_1, 1);

            const uint32_t pr0_0 = (q == 0) ? c0p_r0 : c0_0_sh;
            const uint32_t pr1_0 = (q == 0) ? c1p_r0 : c1_0_sh;
            const uint32_t pr0_1 = (q == 0) ? c0p_r1 : c0_1_sh;
            const uint32_t pr1_1 = (q == 0) ? c1p_r1 : c1_1_sh;

            c0p_r0 = __shfl_sync(0xffffffffu, c0_0, q3_lane);
            c1p_r0 = __shfl_sync(0xffffffffu, c1_0, q3_lane);
            c0p_r1 = __shfl_sync(0xffffffffu, c0_1, q3_lane);
            c1p_r1 = __shfl_sync(0xffffffffu, c1_1, q3_lane);

            uint32_t p00, p01, p02, p03, p04, p05;
            uint32_t q00, q01, q02, q03, q04, q05;
            decode_6planes_word(a0_0, c0_0, pr0_0, p00, p01, p02, p03, p04, p05);
            decode_6planes_word(a1_0, c1_0, pr1_0, q00, q01, q02, q03, q04, q05);

            uint32_t p10, p11, p12, p13, p14, p15;
            uint32_t q10, q11, q12, q13, q14, q15;
            decode_6planes_word(a0_1, c0_1, pr0_1, p10, p11, p12, p13, p14, p15);
            decode_6planes_word(a1_1, c1_1, pr1_1, q10, q11, q12, q13, q14, q15);

            // Load 32 consecutive BF16 activations (4 uint4 = 64 bytes) for token g at kb*128 + q*32
            const int x_base = (kb * 4 + q) * 4;
            const uint4 xv[4] = {
                vt ? __ldg(&xrow[x_base + 0]) : make_uint4(0, 0, 0, 0),
                vt ? __ldg(&xrow[x_base + 1]) : make_uint4(0, 0, 0, 0),
                vt ? __ldg(&xrow[x_base + 2]) : make_uint4(0, 0, 0, 0),
                vt ? __ldg(&xrow[x_base + 3]) : make_uint4(0, 0, 0, 0),
            };

            // 8 mma.m16n8k16 instructions covering all 32 weights per lane (= 128 weights per warp)
            #pragma unroll
            for (int seg = 0; seg < 4; ++seg) {
                const int j0 = seg * 8;
                // First 4 weights (j0..j0+3) paired with xv[seg].x, xv[seg].y
                float r0_w0 = fmaf(s0_r0, decode_1wt_f2bp(p00,p01,p02,p03,p04,p05, j0+0), s1_r0 * decode_1wt_f2bp(q00,q01,q02,q03,q04,q05, j0+0));
                float r0_w1 = fmaf(s0_r0, decode_1wt_f2bp(p00,p01,p02,p03,p04,p05, j0+1), s1_r0 * decode_1wt_f2bp(q00,q01,q02,q03,q04,q05, j0+1));
                float r0_w2 = fmaf(s0_r0, decode_1wt_f2bp(p00,p01,p02,p03,p04,p05, j0+2), s1_r0 * decode_1wt_f2bp(q00,q01,q02,q03,q04,q05, j0+2));
                float r0_w3 = fmaf(s0_r0, decode_1wt_f2bp(p00,p01,p02,p03,p04,p05, j0+3), s1_r0 * decode_1wt_f2bp(q00,q01,q02,q03,q04,q05, j0+3));

                float r1_w0 = fmaf(s0_r1, decode_1wt_f2bp(p10,p11,p12,p13,p14,p15, j0+0), s1_r1 * decode_1wt_f2bp(q10,q11,q12,q13,q14,q15, j0+0));
                float r1_w1 = fmaf(s0_r1, decode_1wt_f2bp(p10,p11,p12,p13,p14,p15, j0+1), s1_r1 * decode_1wt_f2bp(q10,q11,q12,q13,q14,q15, j0+1));
                float r1_w2 = fmaf(s0_r1, decode_1wt_f2bp(p10,p11,p12,p13,p14,p15, j0+2), s1_r1 * decode_1wt_f2bp(q10,q11,q12,q13,q14,q15, j0+2));
                float r1_w3 = fmaf(s0_r1, decode_1wt_f2bp(p10,p11,p12,p13,p14,p15, j0+3), s1_r1 * decode_1wt_f2bp(q10,q11,q12,q13,q14,q15, j0+3));

                mma_m16n8k16_bf16_f2bp(
                    d0, d1, d2, d3,
                    f32_pair_to_bf16x2(r0_w0, r0_w1), f32_pair_to_bf16x2(r1_w0, r1_w1),
                    f32_pair_to_bf16x2(r0_w2, r0_w3), f32_pair_to_bf16x2(r1_w2, r1_w3),
                    xv[seg].x, xv[seg].y);

                // Second 4 weights (j0+4..j0+7) paired with xv[seg].z, xv[seg].w
                float r0_w4 = fmaf(s0_r0, decode_1wt_f2bp(p00,p01,p02,p03,p04,p05, j0+4), s1_r0 * decode_1wt_f2bp(q00,q01,q02,q03,q04,q05, j0+4));
                float r0_w5 = fmaf(s0_r0, decode_1wt_f2bp(p00,p01,p02,p03,p04,p05, j0+5), s1_r0 * decode_1wt_f2bp(q00,q01,q02,q03,q04,q05, j0+5));
                float r0_w6 = fmaf(s0_r0, decode_1wt_f2bp(p00,p01,p02,p03,p04,p05, j0+6), s1_r0 * decode_1wt_f2bp(q00,q01,q02,q03,q04,q05, j0+6));
                float r0_w7 = fmaf(s0_r0, decode_1wt_f2bp(p00,p01,p02,p03,p04,p05, j0+7), s1_r0 * decode_1wt_f2bp(q00,q01,q02,q03,q04,q05, j0+7));

                float r1_w4 = fmaf(s0_r1, decode_1wt_f2bp(p10,p11,p12,p13,p14,p15, j0+4), s1_r1 * decode_1wt_f2bp(q10,q11,q12,q13,q14,q15, j0+4));
                float r1_w5 = fmaf(s0_r1, decode_1wt_f2bp(p10,p11,p12,p13,p14,p15, j0+5), s1_r1 * decode_1wt_f2bp(q10,q11,q12,q13,q14,q15, j0+5));
                float r1_w6 = fmaf(s0_r1, decode_1wt_f2bp(p10,p11,p12,p13,p14,p15, j0+6), s1_r1 * decode_1wt_f2bp(q10,q11,q12,q13,q14,q15, j0+6));
                float r1_w7 = fmaf(s0_r1, decode_1wt_f2bp(p10,p11,p12,p13,p14,p15, j0+7), s1_r1 * decode_1wt_f2bp(q10,q11,q12,q13,q14,q15, j0+7));

                mma_m16n8k16_bf16_f2bp(
                    d0, d1, d2, d3,
                    f32_pair_to_bf16x2(r0_w4, r0_w5), f32_pair_to_bf16x2(r1_w4, r1_w5),
                    f32_pair_to_bf16x2(r0_w6, r0_w7), f32_pair_to_bf16x2(r1_w6, r1_w7),
                    xv[seg].z, xv[seg].w);
            }
        }
    }

    const int col0 = 2 * q;
    const int col1 = 2 * q + 1;
    if constexpr (SPLITK == 1) {
        if (v0) {
            if (col0 < T) Y[(size_t)col0 * M + row0] = __float2bfloat16(d0);
            if (col1 < T) Y[(size_t)col1 * M + row0] = __float2bfloat16(d1);
        }
        if (v1) {
            if (col0 < T) Y[(size_t)col0 * M + row1] = __float2bfloat16(d2);
            if (col1 < T) Y[(size_t)col1 * M + row1] = __float2bfloat16(d3);
        }
    } else if constexpr (SPLITK == 2) {
        __shared__ float smem[2][16][8];
        if (slice == 1) {
            smem[rloc][g][col0] = d0;
            smem[rloc][g][col1] = d1;
            smem[rloc][g + 8][col0] = d2;
            smem[rloc][g + 8][col1] = d3;
        }
        __syncthreads();
        if (slice == 0) {
            if (v0) {
                if (col0 < T) Y[(size_t)col0 * M + row0] = __float2bfloat16(d0 + smem[rloc][g][col0]);
                if (col1 < T) Y[(size_t)col1 * M + row0] = __float2bfloat16(d1 + smem[rloc][g][col1]);
            }
            if (v1) {
                if (col0 < T) Y[(size_t)col0 * M + row1] = __float2bfloat16(d2 + smem[rloc][g + 8][col0]);
                if (col1 < T) Y[(size_t)col1 * M + row1] = __float2bfloat16(d3 + smem[rloc][g + 8][col1]);
            }
        }
    } else {
        __shared__ float smem[4][16][8];
        smem[wid][g][col0] = d0;
        smem[wid][g][col1] = d1;
        smem[wid][g + 8][col0] = d2;
        smem[wid][g + 8][col1] = d3;
        __syncthreads();
        if (wid == 0) {
            if (v0) {
                if (col0 < T) Y[(size_t)col0 * M + row0] = __float2bfloat16(smem[0][g][col0] + smem[1][g][col0] + smem[2][g][col0] + smem[3][g][col0]);
                if (col1 < T) Y[(size_t)col1 * M + row0] = __float2bfloat16(smem[0][g][col1] + smem[1][g][col1] + smem[2][g][col1] + smem[3][g][col1]);
            }
            if (v1) {
                if (col0 < T) Y[(size_t)col0 * M + row1] = __float2bfloat16(smem[0][g+8][col0] + smem[1][g+8][col0] + smem[2][g+8][col0] + smem[3][g+8][col0]);
                if (col1 < T) Y[(size_t)col1 * M + row1] = __float2bfloat16(smem[0][g+8][col1] + smem[1][g+8][col1] + smem[2][g+8][col1] + smem[3][g+8][col1]);
            }
        }
    }
}

extern "C" void launch_f2bp_rht_bf16(
    const void* X, const void* S1, const void* S2, void* X_ROT,
    int N, int K, int B, cudaStream_t stream)
{
    const int blocks = N * (K / B);
    f2bp_rht_bf16_kernel<<<blocks, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const float*)S1, (const float*)S2,
        (__nv_bfloat16*)X_ROT, K, B);
}

extern "C" void launch_f2bp_silu_rht_bf16(
    const void* GU, int N, int K,
    const void* S1, const void* S2, void* X_ROT, int B, cudaStream_t stream)
{
    const int blocks = N * (K / B);
    f2bp_silu_rht_bf16_kernel<<<blocks, 256, 0, stream>>>(
        (const __nv_bfloat16*)GU, K, (const float*)S1, (const float*)S2,
        (__nv_bfloat16*)X_ROT, B);
}

extern "C" void launch_f2bp_rht_dual_gate_multi(
    const void* X, const void* WG, const void* S1, const void* S2,
    void* X_ROT, void* XP, void* XS, void* XSC, void* GATE_OUT,
    int T, int B, cudaStream_t stream)
{
    f2bp_rht_dual_gate_multi_kernel<<<T, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const __nv_bfloat16*)WG,
        (const float*)S1, (const float*)S2,
        (__nv_bfloat16*)X_ROT, (int32_t*)XP, (int32_t*)XS, (float*)XSC,
        (__nv_bfloat16*)GATE_OUT, B);
}

extern "C" void launch_f2bp_dense2_bf16mma(
    const void* A0, const void* C0_buf, const void* S0,
    const void* A1, const void* C1_buf, const void* S1,
    const void* X_ROT, void* Y,
    int M, int KB, int T, int chunk_blocks, int splitk, cudaStream_t stream)
{
    const int nchunks = KB / chunk_blocks;
    int sk = splitk;
    if (sk == 4 && (nchunks < 4 || M >= 6144)) sk = 2;
    if (sk == 2 && nchunks < 2) sk = 1;
    if (sk == 4) {
        int blocks = (M + 15) / 16;
        f2bp_dense2_bf16mma_kernel<4><<<blocks, 128, 0, stream>>>(
            (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
            (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
            (const __nv_bfloat16*)X_ROT, (__nv_bfloat16*)Y, M, KB, T, chunk_blocks);
    } else if (sk == 2) {
        int blocks = (M + 31) / 32;
        f2bp_dense2_bf16mma_kernel<2><<<blocks, 128, 0, stream>>>(
            (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
            (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
            (const __nv_bfloat16*)X_ROT, (__nv_bfloat16*)Y, M, KB, T, chunk_blocks);
    } else {
        int blocks = (M + 63) / 64;
        f2bp_dense2_bf16mma_kernel<1><<<blocks, 128, 0, stream>>>(
            (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
            (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
            (const __nv_bfloat16*)X_ROT, (__nv_bfloat16*)Y, M, KB, T, chunk_blocks);
    }
}

// ============================================================================
// Ultra-fast half2 3x16-LUT + FP16 Tensor Core (mma.m16n8k16.f16) F2BP dense2
// verify GEMM. Decodes 2 weights per half2 in 3 LDS + 2 HADD2, combines both
// stages in 1 HMUL2 + 1 HFMA2, and feeds mma.m16n8k16.f16 directly with ZERO
// cvt instructions!
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_f16_f2bp(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ __half2 decode_2wt_h2(
    const __half2* __restrict__ t012,
    const __half2* __restrict__ t345,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, uint32_t p4, uint32_t p5)
{
    const uint32_t i012 = (p0 & 3u) | ((p1 & 3u) << 2) | ((p2 & 3u) << 4);
    const uint32_t i345 = (p3 & 3u) | ((p4 & 3u) << 2) | ((p5 & 3u) << 4);
    return __hadd2(t012[i012], t345[i345]);
}

__device__ __forceinline__ uint32_t combine_2wt_h2(
    const __half2* __restrict__ t012,
    const __half2* __restrict__ t345,
    __half2 s0_h2, __half2 s1_h2,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, uint32_t p4, uint32_t p5,
    uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint32_t q4, uint32_t q5)
{
    __half2 w0 = decode_2wt_h2(t012, t345, p0, p1, p2, p3, p4, p5);
    __half2 w1 = decode_2wt_h2(t012, t345, q0, q1, q2, q3, q4, q5);
    __half2 res = __hfma2(s0_h2, w0, __hmul2(s1_h2, w1));
    return *reinterpret_cast<const uint32_t*>(&res);
}

// 2-sync Kronecker RHT-B -> FP16 output
__device__ __forceinline__ void rht_smem_to_f16(
    float* smem, const float* __restrict__ S1, const float* __restrict__ S2,
    __half* __restrict__ dst, int B)
{
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float inv_sqrtB = rsqrtf((float)B);

    if (B == 2048) {
        float v[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int idx = wid * 256 + e * 32 + lane;
            v[e] = smem[idx] * S1[idx];
            warp_fwht32(v[e]);
        }
        reg_fwht8(v);
        #pragma unroll
        for (int e = 0; e < 8; ++e) smem[wid * 256 + e * 32 + lane] = v[e];
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = smem[k * 256 + tid];
        reg_fwht8(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = v[k] * inv_sqrtB * S2[k * 256 + tid];
        reg_fwht8(v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) smem[k * 256 + tid] = v[k];
        __syncthreads();

        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int idx = wid * 256 + e * 32 + lane;
            v[e] = smem[idx];
            warp_fwht32(v[e]);
        }
        reg_fwht8(v);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            dst[wid * 256 + e * 32 + lane] = __float2half(v[e] * inv_sqrtB);
        }
    } else if (B == 512) {
        if (wid < 4) {
            float v[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int idx = wid * 128 + e * 32 + lane;
                v[e] = smem[idx] * S1[idx];
                warp_fwht32(v[e]);
            }
            reg_fwht4(v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) smem[wid * 128 + e * 32 + lane] = v[e];
        }
        __syncthreads();
        if (tid < 128) {
            float u[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) u[k] = smem[k * 128 + tid];
            reg_fwht4(u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) u[k] = u[k] * inv_sqrtB * S2[k * 128 + tid];
            reg_fwht4(u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) smem[k * 128 + tid] = u[k];
        }
        __syncthreads();
        if (wid < 4) {
            float v[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                v[e] = smem[wid * 128 + e * 32 + lane];
                warp_fwht32(v[e]);
            }
            reg_fwht4(v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                dst[wid * 128 + e * 32 + lane] = __float2half(v[e] * inv_sqrtB);
            }
        }
    } else {
        const int halfB = B >> 1;
        for (int i = tid; i < B; i += blockDim.x) smem[i] *= S1[i];
        __syncthreads();
        for (int h = 1; h < B; h <<= 1) {
            const int hm1 = h - 1;
            for (int p = tid; p < halfB; p += blockDim.x) {
                const int i0 = ((p & ~hm1) << 1) | (p & hm1);
                const int i1 = i0 + h;
                const float a = smem[i0], b = smem[i1];
                smem[i0] = a + b; smem[i1] = a - b;
            }
            __syncthreads();
        }
        for (int i = tid; i < B; i += blockDim.x) smem[i] = smem[i] * inv_sqrtB * S2[i];
        __syncthreads();
        for (int h = 1; h < B; h <<= 1) {
            const int hm1 = h - 1;
            for (int p = tid; p < halfB; p += blockDim.x) {
                const int i0 = ((p & ~hm1) << 1) | (p & hm1);
                const int i1 = i0 + h;
                const float a = smem[i0], b = smem[i1];
                smem[i0] = a + b; smem[i1] = a - b;
            }
            __syncthreads();
        }
        for (int i = tid; i < B; i += blockDim.x) dst[i] = __float2half(smem[i] * inv_sqrtB);
    }
}

__global__ void f2bp_rht_f16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ S1, const float* __restrict__ S2,
    __half* __restrict__ X_ROT, int K, int B)
{
    __shared__ float smem[2048];
    const int nchunks = K / B;
    const int cid = blockIdx.x;
    const int row = cid / nchunks;
    const int ch = cid - row * nchunks;
    const size_t off = (size_t)row * K + (size_t)ch * B;
    for (int i = threadIdx.x; i < B; i += blockDim.x) smem[i] = __bfloat162float(X[off + i]);
    __syncthreads();
    rht_smem_to_f16(smem, S1, S2, X_ROT + off, B);
}

__global__ void f2bp_silu_rht_f16_kernel(
    const __nv_bfloat16* __restrict__ GU, int K,
    const float* __restrict__ S1, const float* __restrict__ S2,
    __half* __restrict__ X_ROT, int B)
{
    __shared__ float smem[2048];
    const int nchunks = K / B;
    const int cid = blockIdx.x;
    const int row = cid / nchunks;
    const int ch = cid - row * nchunks;
    const __nv_bfloat16* gptr = GU + (size_t)row * (2 * K) + (size_t)ch * B;
    const __nv_bfloat16* uptr = gptr + K;
    for (int i = threadIdx.x; i < B; i += blockDim.x) {
        smem[i] = silu_f32(__bfloat162float(gptr[i])) * __bfloat162float(uptr[i]);
    }
    __syncthreads();
    rht_smem_to_f16(smem, S1, S2, X_ROT + (size_t)row * K + (size_t)ch * B, B);
}

__global__ void f2bp_rht_dual_f16_gate_multi_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ WG,
    const float* __restrict__ S1, const float* __restrict__ S2,
    __half* __restrict__ X_ROT,
    int32_t* __restrict__ XP, int32_t* __restrict__ XS, float* __restrict__ XSC,
    __nv_bfloat16* __restrict__ GATE_OUT, int B)
{
    __shared__ float smem[2048];
    __shared__ float s_dot[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xrow = X + (size_t)row * B;
    float d = 0.0f;
    for (int i = tid; i < B; i += blockDim.x) {
        float xv = __bfloat162float(xrow[i]);
        smem[i] = xv;
        d = fmaf(xv, __bfloat162float(WG[i]), d);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) d += __shfl_down_sync(0xffffffffu, d, o);
    if (lane == 0) s_dot[wid] = d;
    __syncthreads();
    if (tid == 0) {
        float tot = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3] + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];
        GATE_OUT[row] = __float2bfloat16(tot);
    }
    rht_smem_and_quantize(smem, S1, S2, XP, XS, XSC, B, row * (B >> 7));
    __half* dst = X_ROT + (size_t)row * B;
    for (int i = tid; i < B; i += blockDim.x) dst[i] = __float2half(smem[i]);
}

template <int SPLITK>
__global__ void f2bp_dense2_f16mma_kernel(
    const uint32_t* __restrict__ A0, const uint32_t* __restrict__ C0_buf, const __half* __restrict__ S0,
    const uint32_t* __restrict__ A1, const uint32_t* __restrict__ C1_buf, const __half* __restrict__ S1,
    const __half* __restrict__ X_ROT, __nv_bfloat16* __restrict__ Y,
    int M, int KB, int T, int chunk_blocks)
{
    __shared__ __half2 s_t012[64];
    __shared__ __half2 s_t345[64];
    if (threadIdx.x < 64) {
        const int idx = threadIdx.x;
        const float b0a = (idx & 1) ? -1.0f : 1.0f;
        const float b0b = (idx & 2) ? -1.0f : 1.0f;
        const float b1a = (idx & 4) ? -1.0f : 1.0f;
        const float b1b = (idx & 8) ? -1.0f : 1.0f;
        const float b2a = (idx & 16) ? -1.0f : 1.0f;
        const float b2b = (idx & 32) ? -1.0f : 1.0f;
        s_t012[idx] = __floats2half2_rn(b0a * C0 + b1a * C1 + b2a * C2, b0b * C0 + b1b * C1 + b2b * C2);
        s_t345[idx] = __floats2half2_rn(b0a * C3 + b1a * C4 + b2a * C5, b0b * C3 + b1b * C4 + b2b * C5);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int rloc = wid / SPLITK;
    const int slice = wid % SPLITK;
    const int rows_per_block = (4 / SPLITK) * 16;
    const int r0 = blockIdx.x * rows_per_block + rloc * 16;
    if (r0 >= M) return;

    const int g = lane >> 2;
    const int q = lane & 3;
    const int q3_lane = (lane & ~3) | 3;
    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const bool v0 = row0 < M;
    const bool v1 = row1 < M;
    const int rr0 = v0 ? row0 : 0;
    const int rr1 = v1 ? row1 : 0;

    const __half2 s0_r0 = v0 ? __half2half2(__ldg(&S0[rr0])) : __float2half2_rn(0.0f);
    const __half2 s1_r0 = v0 ? __half2half2(__ldg(&S1[rr0])) : __float2half2_rn(0.0f);
    const __half2 s0_r1 = v1 ? __half2half2(__ldg(&S0[rr1])) : __float2half2_rn(0.0f);
    const __half2 s1_r1 = v1 ? __half2half2(__ldg(&S1[rr1])) : __float2half2_rn(0.0f);

    const bool vt = g < T;
    const int K = KB * 128;
    const uint4* xrow = (const uint4*)(X_ROT + (size_t)(vt ? g : 0) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int nchunks = KB / chunk_blocks;

    for (int ch = slice; ch < nchunks; ch += SPLITK) {
        uint32_t c0p_r0 = 0u, c1p_r0 = 0u;
        uint32_t c0p_r1 = 0u, c1p_r1 = 0u;

        for (int b = 0; b < chunk_blocks; ++b) {
            const int kb = ch * chunk_blocks + b;
            const size_t base = ((size_t)kb * 4 + q) * M;

            const uint32_t a0_0 = __ldg(&A0[base + rr0]);
            const uint32_t c0_0 = __ldg(&C0_buf[base + rr0]);
            const uint32_t a1_0 = __ldg(&A1[base + rr0]);
            const uint32_t c1_0 = __ldg(&C1_buf[base + rr0]);

            const uint32_t a0_1 = __ldg(&A0[base + rr1]);
            const uint32_t c0_1 = __ldg(&C0_buf[base + rr1]);
            const uint32_t a1_1 = __ldg(&A1[base + rr1]);
            const uint32_t c1_1 = __ldg(&C1_buf[base + rr1]);

            const uint32_t c0_0_sh = __shfl_up_sync(0xffffffffu, c0_0, 1);
            const uint32_t c1_0_sh = __shfl_up_sync(0xffffffffu, c1_0, 1);
            const uint32_t c0_1_sh = __shfl_up_sync(0xffffffffu, c0_1, 1);
            const uint32_t c1_1_sh = __shfl_up_sync(0xffffffffu, c1_1, 1);

            const uint32_t pr0_0 = (q == 0) ? c0p_r0 : c0_0_sh;
            const uint32_t pr1_0 = (q == 0) ? c1p_r0 : c1_0_sh;
            const uint32_t pr0_1 = (q == 0) ? c0p_r1 : c0_1_sh;
            const uint32_t pr1_1 = (q == 0) ? c1p_r1 : c1_1_sh;

            c0p_r0 = __shfl_sync(0xffffffffu, c0_0, q3_lane);
            c1p_r0 = __shfl_sync(0xffffffffu, c1_0, q3_lane);
            c0p_r1 = __shfl_sync(0xffffffffu, c0_1, q3_lane);
            c1p_r1 = __shfl_sync(0xffffffffu, c1_1, q3_lane);

            uint32_t p00, p01, p02, p03, p04, p05;
            uint32_t q00, q01, q02, q03, q04, q05;
            decode_6planes_word(a0_0, c0_0, pr0_0, p00, p01, p02, p03, p04, p05);
            decode_6planes_word(a1_0, c1_0, pr1_0, q00, q01, q02, q03, q04, q05);

            uint32_t p10, p11, p12, p13, p14, p15;
            uint32_t q10, q11, q12, q13, q14, q15;
            decode_6planes_word(a0_1, c0_1, pr0_1, p10, p11, p12, p13, p14, p15);
            decode_6planes_word(a1_1, c1_1, pr1_1, q10, q11, q12, q13, q14, q15);

            const int x_base = (kb * 4 + q) * 4;
            const uint4 xv[4] = {
                vt ? __ldg(&xrow[x_base + 0]) : make_uint4(0, 0, 0, 0),
                vt ? __ldg(&xrow[x_base + 1]) : make_uint4(0, 0, 0, 0),
                vt ? __ldg(&xrow[x_base + 2]) : make_uint4(0, 0, 0, 0),
                vt ? __ldg(&xrow[x_base + 3]) : make_uint4(0, 0, 0, 0),
            };

            #pragma unroll
            for (int seg = 0; seg < 4; ++seg) {
                uint32_t a0 = combine_2wt_h2(s_t012, s_t345, s0_r0, s1_r0, p00,p01,p02,p03,p04,p05, q00,q01,q02,q03,q04,q05);
                uint32_t a1 = combine_2wt_h2(s_t012, s_t345, s0_r1, s1_r1, p10,p11,p12,p13,p14,p15, q10,q11,q12,q13,q14,q15);
                p00>>=2; p01>>=2; p02>>=2; p03>>=2; p04>>=2; p05>>=2;
                q00>>=2; q01>>=2; q02>>=2; q03>>=2; q04>>=2; q05>>=2;
                p10>>=2; p11>>=2; p12>>=2; p13>>=2; p14>>=2; p15>>=2;
                q10>>=2; q11>>=2; q12>>=2; q13>>=2; q14>>=2; q15>>=2;

                uint32_t a2 = combine_2wt_h2(s_t012, s_t345, s0_r0, s1_r0, p00,p01,p02,p03,p04,p05, q00,q01,q02,q03,q04,q05);
                uint32_t a3 = combine_2wt_h2(s_t012, s_t345, s0_r1, s1_r1, p10,p11,p12,p13,p14,p15, q10,q11,q12,q13,q14,q15);
                p00>>=2; p01>>=2; p02>>=2; p03>>=2; p04>>=2; p05>>=2;
                q00>>=2; q01>>=2; q02>>=2; q03>>=2; q04>>=2; q05>>=2;
                p10>>=2; p11>>=2; p12>>=2; p13>>=2; p14>>=2; p15>>=2;
                q10>>=2; q11>>=2; q12>>=2; q13>>=2; q14>>=2; q15>>=2;

                mma_m16n8k16_f16_f2bp(d0, d1, d2, d3, a0, a1, a2, a3, xv[seg].x, xv[seg].y);

                uint32_t b0 = combine_2wt_h2(s_t012, s_t345, s0_r0, s1_r0, p00,p01,p02,p03,p04,p05, q00,q01,q02,q03,q04,q05);
                uint32_t b1 = combine_2wt_h2(s_t012, s_t345, s0_r1, s1_r1, p10,p11,p12,p13,p14,p15, q10,q11,q12,q13,q14,q15);
                p00>>=2; p01>>=2; p02>>=2; p03>>=2; p04>>=2; p05>>=2;
                q00>>=2; q01>>=2; q02>>=2; q03>>=2; q04>>=2; q05>>=2;
                p10>>=2; p11>>=2; p12>>=2; p13>>=2; p14>>=2; p15>>=2;
                q10>>=2; q11>>=2; q12>>=2; q13>>=2; q14>>=2; q15>>=2;

                uint32_t b2 = combine_2wt_h2(s_t012, s_t345, s0_r0, s1_r0, p00,p01,p02,p03,p04,p05, q00,q01,q02,q03,q04,q05);
                uint32_t b3 = combine_2wt_h2(s_t012, s_t345, s0_r1, s1_r1, p10,p11,p12,p13,p14,p15, q10,q11,q12,q13,q14,q15);
                p00>>=2; p01>>=2; p02>>=2; p03>>=2; p04>>=2; p05>>=2;
                q00>>=2; q01>>=2; q02>>=2; q03>>=2; q04>>=2; q05>>=2;
                p10>>=2; p11>>=2; p12>>=2; p13>>=2; p14>>=2; p15>>=2;
                q10>>=2; q11>>=2; q12>>=2; q13>>=2; q14>>=2; q15>>=2;

                mma_m16n8k16_f16_f2bp(d0, d1, d2, d3, b0, b1, b2, b3, xv[seg].z, xv[seg].w);
            }
        }
    }

    const int col0 = 2 * q;
    const int col1 = 2 * q + 1;
    if constexpr (SPLITK == 1) {
        if (v0) {
            if (col0 < T) Y[(size_t)col0 * M + row0] = __float2bfloat16(d0);
            if (col1 < T) Y[(size_t)col1 * M + row0] = __float2bfloat16(d1);
        }
        if (v1) {
            if (col0 < T) Y[(size_t)col0 * M + row1] = __float2bfloat16(d2);
            if (col1 < T) Y[(size_t)col1 * M + row1] = __float2bfloat16(d3);
        }
    } else if constexpr (SPLITK == 2) {
        __shared__ float smem[2][16][8];
        if (slice == 1) {
            smem[rloc][g][col0] = d0; smem[rloc][g][col1] = d1;
            smem[rloc][g + 8][col0] = d2; smem[rloc][g + 8][col1] = d3;
        }
        __syncthreads();
        if (slice == 0) {
            if (v0) {
                if (col0 < T) Y[(size_t)col0 * M + row0] = __float2bfloat16(d0 + smem[rloc][g][col0]);
                if (col1 < T) Y[(size_t)col1 * M + row0] = __float2bfloat16(d1 + smem[rloc][g][col1]);
            }
            if (v1) {
                if (col0 < T) Y[(size_t)col0 * M + row1] = __float2bfloat16(d2 + smem[rloc][g + 8][col0]);
                if (col1 < T) Y[(size_t)col1 * M + row1] = __float2bfloat16(d3 + smem[rloc][g + 8][col1]);
            }
        }
    } else {
        __shared__ float smem[4][16][8];
        smem[wid][g][col0] = d0; smem[wid][g][col1] = d1;
        smem[wid][g + 8][col0] = d2; smem[wid][g + 8][col1] = d3;
        __syncthreads();
        if (wid == 0) {
            if (v0) {
                if (col0 < T) Y[(size_t)col0 * M + row0] = __float2bfloat16(smem[0][g][col0] + smem[1][g][col0] + smem[2][g][col0] + smem[3][g][col0]);
                if (col1 < T) Y[(size_t)col1 * M + row0] = __float2bfloat16(smem[0][g][col1] + smem[1][g][col1] + smem[2][g][col1] + smem[3][g][col1]);
            }
            if (v1) {
                if (col0 < T) Y[(size_t)col0 * M + row1] = __float2bfloat16(smem[0][g+8][col0] + smem[1][g+8][col0] + smem[2][g+8][col0] + smem[3][g+8][col0]);
                if (col1 < T) Y[(size_t)col1 * M + row1] = __float2bfloat16(smem[0][g+8][col1] + smem[1][g+8][col1] + smem[2][g+8][col1] + smem[3][g+8][col1]);
            }
        }
    }
}

extern "C" void launch_f2bp_rht_f16(
    const void* X, const void* S1, const void* S2, void* X_ROT,
    int N, int K, int B, cudaStream_t stream)
{
    const int blocks = N * (K / B);
    f2bp_rht_f16_kernel<<<blocks, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const float*)S1, (const float*)S2,
        (__half*)X_ROT, K, B);
}

extern "C" void launch_f2bp_silu_rht_f16(
    const void* GU, int N, int K,
    const void* S1, const void* S2, void* X_ROT, int B, cudaStream_t stream)
{
    const int blocks = N * (K / B);
    f2bp_silu_rht_f16_kernel<<<blocks, 256, 0, stream>>>(
        (const __nv_bfloat16*)GU, K, (const float*)S1, (const float*)S2,
        (__half*)X_ROT, B);
}

extern "C" void launch_f2bp_rht_dual_f16_gate_multi(
    const void* X, const void* WG, const void* S1, const void* S2,
    void* X_ROT, void* XP, void* XS, void* XSC, void* GATE_OUT,
    int T, int B, cudaStream_t stream)
{
    f2bp_rht_dual_f16_gate_multi_kernel<<<T, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const __nv_bfloat16*)WG,
        (const float*)S1, (const float*)S2,
        (__half*)X_ROT, (int32_t*)XP, (int32_t*)XS, (float*)XSC,
        (__nv_bfloat16*)GATE_OUT, B);
}

extern "C" void launch_f2bp_dense2_f16mma(
    const void* A0, const void* C0_buf, const void* S0,
    const void* A1, const void* C1_buf, const void* S1,
    const void* X_ROT, void* Y,
    int M, int KB, int T, int chunk_blocks, int splitk, cudaStream_t stream)
{
    const int nchunks = KB / chunk_blocks;
    int sk = splitk;
    if (sk == 4 && (nchunks < 4 || M >= 6144)) sk = 2;
    if (sk == 2 && nchunks < 2) sk = 1;
    if (sk == 4) {
        int blocks = (M + 15) / 16;
        f2bp_dense2_f16mma_kernel<4><<<blocks, 128, 0, stream>>>(
            (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
            (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
            (const __half*)X_ROT, (__nv_bfloat16*)Y, M, KB, T, chunk_blocks);
    } else if (sk == 2) {
        int blocks = (M + 31) / 32;
        f2bp_dense2_f16mma_kernel<2><<<blocks, 128, 0, stream>>>(
            (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
            (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
            (const __half*)X_ROT, (__nv_bfloat16*)Y, M, KB, T, chunk_blocks);
    } else {
        int blocks = (M + 63) / 64;
        f2bp_dense2_f16mma_kernel<1><<<blocks, 128, 0, stream>>>(
            (const uint32_t*)A0, (const uint32_t*)C0_buf, (const __half*)S0,
            (const uint32_t*)A1, (const uint32_t*)C1_buf, (const __half*)S1,
            (const __half*)X_ROT, (__nv_bfloat16*)Y, M, KB, T, chunk_blocks);
    }
}


// ============================================================================
// Zero-Spill Unique-Expert Grouped F2BP Routed Bit-Plane GEMV (T = 2..8 verify).
// Loads each unique expert's (A, C, S) ONCE from HBM and reuses the 6 decoded
// bit-planes across all routed tokens in registers (STCQuant.ParetoWall.unique_expert_eval_eq).
// ============================================================================

__global__ void f2bp_group_experts_kernel(
    const int64_t* __restrict__ EID64,   // (W,)
    int32_t* __restrict__ UEID,          // (W,)
    int32_t* __restrict__ UOFF,          // (W + 1,)
    int32_t* __restrict__ USLOT,         // (W,)
    int32_t* __restrict__ N_UNIQ,        // (1,)
    int W, int E)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ uint64_t s_mask[256];
    __shared__ int32_t s_wu[8];
    __shared__ int32_t s_ws[8];
    __shared__ int32_t s_wu_off[8];
    __shared__ int32_t s_ws_off[8];

    if (tid < E) s_mask[tid] = 0ULL;
    __syncthreads();

    if (tid < W) {
        const int e = (int)EID64[tid];
        if (e >= 0 && e < E) atomicOr((unsigned long long*)&s_mask[e], 1ULL << tid);
    }
    __syncthreads();

    const uint64_t m = (tid < E) ? s_mask[tid] : 0ULL;
    const int is_act = (m != 0ULL) ? 1 : 0;
    const int cnt = is_act ? __popcll(m) : 0;

    const uint32_t act_ballot = __ballot_sync(0xffffffffu, is_act);
    const int u_in_warp = __popc(act_ballot & ((1u << lane) - 1u));
    int s_scan = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, s_scan, off);
        if (lane >= off) s_scan += v;
    }
    const int s_in_warp = s_scan - cnt;

    if (lane == 31) {
        s_wu[wid] = __popc(act_ballot);
        s_ws[wid] = s_scan;
    }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int uo = 0, so = 0;
        for (int w = 0; w < lane; ++w) { uo += s_wu[w]; so += s_ws[w]; }
        s_wu_off[lane] = uo;
        s_ws_off[lane] = so;
        if (lane == 7) {
            const int tot_u = uo + s_wu[7];
            const int tot_s = so + s_ws[7];
            *N_UNIQ = tot_u;
            UOFF[tot_u] = tot_s;
        }
    }
    __syncthreads();

    if (is_act) {
        const int u = s_wu_off[wid] + u_in_warp;
        int off = s_ws_off[wid] + s_in_warp;
        UEID[u] = tid;
        UOFF[u] = off;
        uint64_t tmp = m;
        while (tmp != 0ULL) {
            const int slot = __ffsll((long long)tmp) - 1;
            USLOT[off++] = slot;
            tmp &= (tmp - 1ULL);
        }
    }
}

template <int MAX_M>
__device__ __forceinline__ void eval_f2bp_grouped_mult(
    const uint32_t* __restrict__ A_u32,
    const uint32_t* __restrict__ C_u32,
    const __half* __restrict__ S_row,
    const uint32_t* __restrict__ XP,
    const int* __restrict__ XS,
    const float* __restrict__ XSC,
    float* __restrict__ Y,
    const int* s_slots, const int* s_xrows,
    int mult, int M, int KB, int row, int q, int q3_lane, int w0, int w1, int xp_lane_off, int chunk_mask)
{
    const float neg2c[6] = {-2.0f * C0, -2.0f * C1, -2.0f * C2, -2.0f * C3, -2.0f * C4, -2.0f * C5};
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    uint32_t c_prev_block = 0u;

    #pragma unroll 2
    for (int kb = 0; kb < KB; ++kb) {
        const uint32_t aw = __ldg(&A_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t cw = __ldg(&C_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t cp = __shfl_up_sync(0xffffffffu, cw, 1);
        const uint32_t prev = (q == 0) ? (((kb & chunk_mask) == 0) ? 0u : c_prev_block) : cp;
        c_prev_block = __shfl_sync(0xffffffffu, cw, q3_lane);

        uint32_t p0, p1, p2, p3, p4, p5;
        decode_6planes_word(aw, cw, prev, p0, p1, p2, p3, p4, p5);
        const uint32_t planes[6] = {p0, p1, p2, p3, p4, p5};

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < mult) {
                const int xr = s_xrows[m];
                const uint32_t xb = __ldg(&XP[((size_t)xr * KB + kb) * 32 + xp_lane_off]);
                float t = 0.0f;
                #pragma unroll
                for (int p = 0; p < 6; ++p) {
                    int d0, d1;
                    mma_and_popc(planes[p], xb, d0, d1);
                    t = fmaf(neg2c[p], (float)(w0 * d0 + w1 * d1), t);
                }
                t += __shfl_xor_sync(0xffffffffu, t, 1);
                t += __shfl_xor_sync(0xffffffffu, t, 2);
                t += C_SUM * (float)__ldg(&XS[(size_t)xr * KB + kb]);
                acc[m] = fmaf(__ldg(&XSC[(size_t)xr * KB + kb]), t, acc[m]);
            }
        }
    }

    if (q == 0) {
        const float sc = __half2float(__ldg(&S_row[row]));
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < mult) Y[(size_t)s_slots[m] * M + row] = acc[m] * sc;
        }
    }
}

__global__ void f2bp_bitplane_routed_grouped_kernel(
    const uint32_t* __restrict__ A_all,
    const uint32_t* __restrict__ C_all,
    const __half* __restrict__ S_all,
    const int32_t* __restrict__ OFF,
    const int32_t* __restrict__ UEID,
    const int32_t* __restrict__ UOFF,
    const int32_t* __restrict__ USLOT,
    const int32_t* __restrict__ N_UNIQ,
    const uint32_t* __restrict__ XP,
    const int* __restrict__ XS,
    const float* __restrict__ XSC,
    float* __restrict__ Y,
    int M, int KB, int expand, int chunk_blocks)
{
    const int u = blockIdx.y;
    if (u >= *N_UNIQ) return;

    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int r0 = warp * 8;
    if (r0 >= M) return;

    __shared__ int s_slots[8];
    __shared__ int s_xrows[8];
    __shared__ int s_mult;
    __shared__ int s_eid;
    __shared__ int s_off;

    if (threadIdx.x == 0) {
        const int j0 = UOFF[u];
        const int j1 = UOFF[u + 1];
        const int mult = j1 - j0;
        const int eid = UEID[u];
        s_mult = mult;
        s_eid = eid;
        s_off = OFF[eid];
        for (int m = 0; m < mult; ++m) {
            const int sl = USLOT[j0 + m];
            s_slots[m] = sl;
            s_xrows[m] = sl / expand;
        }
    }
    __syncthreads();

    const int mult = s_mult;
    const int off = s_off;
    const uint32_t* A_u32 = A_all + (size_t)off;
    const uint32_t* C_u32 = C_all + (size_t)off;
    const __half* S_row = S_all + (size_t)s_eid * M;
    const int q = lane & 3;
    const int row = r0 + (lane >> 2);
    const int q3_lane = (lane & ~3) | 3;
    const int w0 = 1 << (2 * q);
    const int w1 = (q == 3) ? -128 : (1 << (2 * q + 1));
    const int xp_lane_off = (lane >> 2) * 4 + q;
    const int chunk_mask = chunk_blocks - 1;

    if (mult == 1) {
        eval_f2bp_grouped_mult<1>(A_u32, C_u32, S_row, XP, XS, XSC, Y, s_slots, s_xrows, 1, M, KB, row, q, q3_lane, w0, w1, xp_lane_off, chunk_mask);
    } else if (mult == 2) {
        eval_f2bp_grouped_mult<2>(A_u32, C_u32, S_row, XP, XS, XSC, Y, s_slots, s_xrows, 2, M, KB, row, q, q3_lane, w0, w1, xp_lane_off, chunk_mask);
    } else if (mult <= 4) {
        eval_f2bp_grouped_mult<4>(A_u32, C_u32, S_row, XP, XS, XSC, Y, s_slots, s_xrows, mult, M, KB, row, q, q3_lane, w0, w1, xp_lane_off, chunk_mask);
    } else {
        eval_f2bp_grouped_mult<8>(A_u32, C_u32, S_row, XP, XS, XSC, Y, s_slots, s_xrows, mult, M, KB, row, q, q3_lane, w0, w1, xp_lane_off, chunk_mask);
    }
}

extern "C" void launch_f2bp_group_experts(
    const void* EID64, void* UEID, void* UOFF, void* USLOT, void* N_UNIQ,
    int W, int E, cudaStream_t stream)
{
    f2bp_group_experts_kernel<<<1, 256, 0, stream>>>(
        (const int64_t*)EID64, (int32_t*)UEID, (int32_t*)UOFF,
        (int32_t*)USLOT, (int32_t*)N_UNIQ, W, E);
}

extern "C" void launch_f2bp_bitplane_routed_grouped(
    const void* A, const void* C, const void* S, const void* OFF,
    const void* UEID, const void* UOFF, const void* USLOT, const void* N_UNIQ,
    const void* XP, const void* XS, const void* XSC, void* Y,
    int M, int KB, int W, int expand, int chunk_blocks, cudaStream_t stream)
{
    const int warps_per_cta = 4;
    dim3 grid((M / 8 + warps_per_cta - 1) / warps_per_cta, W);
    f2bp_bitplane_routed_grouped_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
        (const uint32_t*)A, (const uint32_t*)C, (const __half*)S, (const int32_t*)OFF,
        (const int32_t*)UEID, (const int32_t*)UOFF, (const int32_t*)USLOT, (const int32_t*)N_UNIQ,
        (const uint32_t*)XP, (const int*)XS, (const float*)XSC, (float*)Y,
        M, KB, expand, chunk_blocks);
}

// ============================================================================
// Breakthrough v2 kernels (STCQuant/F2BPBreakthrough.lean):
//   1. Balanced zero-carry start state prev_init = __brev(s_init)
//      (0xC0000000u for nu6_400 s_init=3; 0x80000000u for F2BP-1 s_init=1),
//      eliminating the t=0 rank-1 coherent startup bias at 0 bit / 0 cycle cost.
//   2. Direct 1-bit F2BP-1 (nu=6, 6 mma.b1 planes, 1.0078 bpw routed):
//      masks = [85, 97, 110, 71, 36, 56], s_init = 1 (prev_init = 0x80000000u).
//      Reads only C_u32 (half the payload bandwidth of F2BP-2).
// ============================================================================

static constexpr float R1_C0 = 0.53564000f;
static constexpr float R1_C1 = 0.40603000f;
static constexpr float R1_C2 = 0.35813001f;
static constexpr float R1_C3 = 0.33616999f;
static constexpr float R1_C4 = 0.21005000f;
static constexpr float R1_C5 = 0.13555001f;
static constexpr float R1_C_SUM = R1_C0 + R1_C1 + R1_C2 + R1_C3 + R1_C4 + R1_C5;

__device__ __forceinline__ float eval_6planes_r1_nu6(
    uint32_t cw, uint32_t prev, uint32_t xb, int w0, int w1, int xs_val)
{
    const uint32_t c1 = __funnelshift_l(prev, cw, 1);
    const uint32_t c2 = __funnelshift_l(prev, cw, 2);
    const uint32_t c3 = __funnelshift_l(prev, cw, 3);
    const uint32_t c4 = __funnelshift_l(prev, cw, 4);
    const uint32_t c5 = __funnelshift_l(prev, cw, 5);
    const uint32_t c6 = __funnelshift_l(prev, cw, 6);

    // Masks: [85, 97, 110, 71, 36, 56]
    const uint32_t c06 = cw ^ c6;
    const uint32_t c25 = c2 ^ c5;
    const uint32_t c12 = c1 ^ c2;
    const uint32_t p0 = c06 ^ c2 ^ c4;      // 85  = 0b1010101
    const uint32_t p1 = c06 ^ c5;           // 97  = 0b1100001
    const uint32_t p2 = c12 ^ c3 ^ c5 ^ c6; // 110 = 0b1101110
    const uint32_t p3 = c06 ^ c12;          // 71  = 0b1000111
    const uint32_t p4 = c25;                // 36  = 0b0100100
    const uint32_t p5 = c3 ^ c4 ^ c5;       // 56  = 0b0111000

    const uint32_t planes[6] = {p0, p1, p2, p3, p4, p5};
    const float neg2c[6] = {
        -2.0f * R1_C0, -2.0f * R1_C1, -2.0f * R1_C2,
        -2.0f * R1_C3, -2.0f * R1_C4, -2.0f * R1_C5
    };

    float t = 0.0f;
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        int d0, d1;
        mma_and_popc(planes[m], xb, d0, d1);
        t = fmaf(neg2c[m], (float)(w0 * d0 + w1 * d1), t);
    }
    t += __shfl_xor_sync(0xffffffffu, t, 1);
    t += __shfl_xor_sync(0xffffffffu, t, 2);
    return t + R1_C_SUM * (float)xs_val;
}

// 1-stage F2BP-2 routed GEMV with configurable balanced chunk start state (prev_init = __brev(s_init)).
// Supports both overwrite (accum_mode == 0) and residual add (accum_mode != 0) for fresh multi-stage execution.
__global__ void f2bp_bitplane_routed_v2_kernel(
    const uint32_t* __restrict__ A_all, const uint32_t* __restrict__ C_all,
    const __half* __restrict__ S_all, const int32_t* __restrict__ OFF,
    const int32_t* __restrict__ EID, const uint32_t* __restrict__ XP,
    const int* __restrict__ XS, const float* __restrict__ XSC,
    float* __restrict__ Y, int M, int KB, int expand, int chunk_blocks,
    uint32_t prev_init, int accum_mode)
{
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int r0 = warp * 8;
    if (r0 >= M) return;
    const int item = blockIdx.y;
    const int xrow = item / expand;
    const int eid = EID[item];
    const int off = OFF[eid];
    const uint32_t* A_u32 = A_all + (size_t)off;
    const uint32_t* C_u32 = C_all + (size_t)off;
    const __half* S_row = S_all + (size_t)eid * M;

    const int q = lane & 3;
    const int row = r0 + (lane >> 2);
    const int q3_lane = (lane & ~3) | 3;
    const int w0 = 1 << (2 * q);
    const int w1 = (q == 3) ? -128 : (1 << (2 * q + 1));
    const uint32_t* xp = XP + (size_t)xrow * KB * 32 + (lane >> 2) * 4 + q;
    const int* xs = XS + (size_t)xrow * KB;
    const float* xsc = XSC + (size_t)xrow * KB;

    float acc = 0.0f;
    uint32_t c_prev_block = prev_init;
    const int chunk_mask = chunk_blocks - 1;

    #pragma unroll 2
    for (int kb = 0; kb < KB; ++kb) {
        const uint32_t aw = __ldg(&A_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t cw = __ldg(&C_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t xb = __ldg(&xp[(size_t)kb * 32]);
        const uint32_t cp = __shfl_up_sync(0xffffffffu, cw, 1);
        const uint32_t prev = (q == 0) ? (((kb & chunk_mask) == 0) ? prev_init : c_prev_block) : cp;
        c_prev_block = __shfl_sync(0xffffffffu, cw, q3_lane);

        const float t = eval_6planes_nu6(aw, cw, prev, xb, w0, w1, __ldg(&xs[kb]));
        acc = fmaf(__ldg(&xsc[kb]), t, acc);
    }
    if (q == 0) {
        const float val = acc * __half2float(__ldg(&S_row[row]));
        if (accum_mode) {
            Y[(size_t)item * M + row] += val;
        } else {
            Y[(size_t)item * M + row] = val;
        }
    }
}

// 1-stage F2BP-1 routed GEMV (1.0078 bpw, 6 mma.b1 planes, balanced prev_init = __brev(s_init)).
__global__ void f2bp_bitplane_routed_r1_kernel(
    const uint32_t* __restrict__ C_all,
    const __half* __restrict__ S_all, const int32_t* __restrict__ OFF,
    const int32_t* __restrict__ EID, const uint32_t* __restrict__ XP,
    const int* __restrict__ XS, const float* __restrict__ XSC,
    float* __restrict__ Y, int M, int KB, int expand, int chunk_blocks,
    uint32_t prev_init, int accum_mode)
{
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int r0 = warp * 8;
    if (r0 >= M) return;
    const int item = blockIdx.y;
    const int xrow = item / expand;
    const int eid = EID[item];
    const int off = OFF[eid];
    const uint32_t* C_u32 = C_all + (size_t)off;
    const __half* S_row = S_all + (size_t)eid * M;

    const int q = lane & 3;
    const int row = r0 + (lane >> 2);
    const int q3_lane = (lane & ~3) | 3;
    const int w0 = 1 << (2 * q);
    const int w1 = (q == 3) ? -128 : (1 << (2 * q + 1));
    const uint32_t* xp = XP + (size_t)xrow * KB * 32 + (lane >> 2) * 4 + q;
    const int* xs = XS + (size_t)xrow * KB;
    const float* xsc = XSC + (size_t)xrow * KB;

    float acc = 0.0f;
    uint32_t c_prev_block = prev_init;
    const int chunk_mask = chunk_blocks - 1;

    #pragma unroll 2
    for (int kb = 0; kb < KB; ++kb) {
        const uint32_t cw = __ldg(&C_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t xb = __ldg(&xp[(size_t)kb * 32]);
        const uint32_t cp = __shfl_up_sync(0xffffffffu, cw, 1);
        const uint32_t prev = (q == 0) ? (((kb & chunk_mask) == 0) ? prev_init : c_prev_block) : cp;
        c_prev_block = __shfl_sync(0xffffffffu, cw, q3_lane);

        const float t = eval_6planes_r1_nu6(cw, prev, xb, w0, w1, __ldg(&xs[kb]));
        acc = fmaf(__ldg(&xsc[kb]), t, acc);
    }
    if (q == 0) {
        const float val = acc * __half2float(__ldg(&S_row[row]));
        if (accum_mode) {
            Y[(size_t)item * M + row] += val;
        } else {
            Y[(size_t)item * M + row] = val;
        }
    }
}

extern "C" void launch_f2bp_bitplane_routed_v2(
    const void* A, const void* C, const void* S, const void* OFF,
    const void* EID, const void* XP, const void* XS, const void* XSC,
    void* Y, int M, int KB, int W, int expand, int chunk_blocks,
    uint32_t prev_init, int accum_mode, cudaStream_t stream)
{
    const int warps_per_cta = 4;
    dim3 grid((M / 8 + warps_per_cta - 1) / warps_per_cta, W);
    f2bp_bitplane_routed_v2_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
        (const uint32_t*)A, (const uint32_t*)C, (const __half*)S, (const int32_t*)OFF,
        (const int32_t*)EID, (const uint32_t*)XP, (const int*)XS, (const float*)XSC,
        (float*)Y, M, KB, expand, chunk_blocks, prev_init, accum_mode);
}

extern "C" void launch_f2bp_bitplane_routed_r1(
    const void* C, const void* S, const void* OFF,
    const void* EID, const void* XP, const void* XS, const void* XSC,
    void* Y, int M, int KB, int W, int expand, int chunk_blocks,
    uint32_t prev_init, int accum_mode, cudaStream_t stream)
{
    const int warps_per_cta = 4;
    dim3 grid((M / 8 + warps_per_cta - 1) / warps_per_cta, W);
    f2bp_bitplane_routed_r1_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
        (const uint32_t*)C, (const __half*)S, (const int32_t*)OFF,
        (const int32_t*)EID, (const uint32_t*)XP, (const int*)XS, (const float*)XSC,
        (float*)Y, M, KB, expand, chunk_blocks, prev_init, accum_mode);
}
