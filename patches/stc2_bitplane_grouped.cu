#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// Zero-Spill Unique-Expert Grouped STC2 Bit-Plane GEMV (binary tensor cores, sm_80+).
//
// Proved exact by STCQuant.ParetoWall.unique_expert_eval_eq:
//   - Parallel 8-warp ballot prefix-sum bucketing (group_experts_kernel): zero serial 256 loop.
//   - Zero local-memory spill: shared-memory slots/xrows + compile-time-unrolled mult paths
//     (fast path mult == 1 has identical register footprint to stc2_bitplane_u_kernel;
//     mult == 2..8 reuses the decoded 7 weight planes across all routed tokens in registers).
// ============================================================================

__device__ __forceinline__ void grp_mma_and_popc(uint32_t a, uint32_t b, int& d0, int& d1) {
    asm volatile(
        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(0), "r"(0));
}

// Parallel 8-warp ballot prefix sum over E <= 256 experts, W <= 64 slots.
__global__ void group_experts_kernel(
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
    __shared__ int32_t s_wu[8];     // unique experts per warp
    __shared__ int32_t s_ws[8];     // total slots per warp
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

    // Warp-level prefix sums for unique count (ballot) and slot count (shfl scan)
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
__device__ __forceinline__ void eval_grouped_mult(
    const uint32_t* __restrict__ A_u32,
    const uint32_t* __restrict__ U_u32,
    const uint32_t* __restrict__ H_u32,
    const uint32_t* __restrict__ XP,
    const int* __restrict__ XS,
    const float* __restrict__ XSC,
    float* __restrict__ Y,
    const int* s_slots, const int* s_xrows,
    int mult, int M, int KB, int row, int q, int w0, int w1, int xp_lane_off)
{
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    #pragma unroll 2
    for (int kb = 0; kb < KB; ++kb) {
        const uint32_t aw = __ldg(&A_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t uw = __ldg(&U_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t hdr = __ldg(&H_u32[(size_t)kb * M + row]);
        const uint32_t up = __shfl_up_sync(0xffffffffu, uw, 1);
        const uint32_t prev = (q == 0) ? ((hdr >> 16) & 15u) << 28 : up;
        const uint32_t u1 = __funnelshift_l(prev, uw, 1);
        const uint32_t u2 = __funnelshift_l(prev, uw, 2);
        const uint32_t u3 = __funnelshift_l(prev, uw, 3);
        const uint32_t u4 = __funnelshift_l(prev, uw, 4);
        const uint32_t bw = aw ^ uw ^ u3 ^ u4;
        const uint32_t sw = aw ^ u1 ^ u2 ^ u3;
        const uint32_t ab = aw & bw;
        const uint32_t planes[7] = {aw, bw, ab, sw, sw & aw, sw & bw, sw & ab};
        const int coef[7] = {29, 60, 26, -24, -58, -120, -52};
        const float w_sc = __half2float(__ushort_as_half((uint16_t)(hdr & 0xFFFFu))) * (1.8525f / 127.0f);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < mult) {
                const int xr = s_xrows[m];
                const uint32_t xb = __ldg(&XP[((size_t)xr * KB + kb) * 32 + xp_lane_off]);
                int t = 0;
                #pragma unroll
                for (int p = 0; p < 7; ++p) {
                    int d0, d1;
                    grp_mma_and_popc(planes[p], xb, d0, d1);
                    t += coef[p] * (w0 * d0 + w1 * d1);
                }
                t += __shfl_xor_sync(0xffffffffu, t, 1);
                t += __shfl_xor_sync(0xffffffffu, t, 2);
                t += 12 * __ldg(&XS[(size_t)xr * KB + kb]);
                acc[m] += w_sc * __ldg(&XSC[(size_t)xr * KB + kb]) * (float)t;
            }
        }
    }

    if (q == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < mult) Y[(size_t)s_slots[m] * M + row] = acc[m];
        }
    }
}

__global__ void stc2_bitplane_grouped_kernel(
    const uint32_t* __restrict__ A_all,
    const uint32_t* __restrict__ U_all,
    const uint32_t* __restrict__ H_all,
    const int32_t* __restrict__ OFF,
    const int32_t* __restrict__ UEID,
    const int32_t* __restrict__ UOFF,
    const int32_t* __restrict__ USLOT,
    const int32_t* __restrict__ N_UNIQ,
    const uint32_t* __restrict__ XP,
    const int* __restrict__ XS,
    const float* __restrict__ XSC,
    float* __restrict__ Y,
    int M, int KB, int expand)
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
    __shared__ int s_off;

    if (threadIdx.x == 0) {
        const int j0 = UOFF[u];
        const int j1 = UOFF[u + 1];
        const int mult = j1 - j0;
        s_mult = mult;
        s_off = OFF[UEID[u]];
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
    const uint32_t* U_u32 = U_all + (size_t)off;
    const uint32_t* H_u32 = H_all + (size_t)(off >> 2);
    const int q = lane & 3;
    const int row = r0 + (lane >> 2);
    const int w0 = 1 << (2 * q);
    const int w1 = (q == 3) ? -128 : (1 << (2 * q + 1));
    const int xp_lane_off = (lane >> 2) * 4 + q;

    if (mult == 1) {
        eval_grouped_mult<1>(A_u32, U_u32, H_u32, XP, XS, XSC, Y, s_slots, s_xrows, 1, M, KB, row, q, w0, w1, xp_lane_off);
    } else if (mult == 2) {
        eval_grouped_mult<2>(A_u32, U_u32, H_u32, XP, XS, XSC, Y, s_slots, s_xrows, 2, M, KB, row, q, w0, w1, xp_lane_off);
    } else if (mult <= 4) {
        eval_grouped_mult<4>(A_u32, U_u32, H_u32, XP, XS, XSC, Y, s_slots, s_xrows, mult, M, KB, row, q, w0, w1, xp_lane_off);
    } else {
        eval_grouped_mult<8>(A_u32, U_u32, H_u32, XP, XS, XSC, Y, s_slots, s_xrows, mult, M, KB, row, q, w0, w1, xp_lane_off);
    }
}

extern "C" void launch_group_experts(
    const void* EID64, void* UEID, void* UOFF, void* USLOT, void* N_UNIQ,
    int W, int E, cudaStream_t stream)
{
    group_experts_kernel<<<1, 256, 0, stream>>>(
        (const int64_t*)EID64, (int32_t*)UEID, (int32_t*)UOFF,
        (int32_t*)USLOT, (int32_t*)N_UNIQ, W, E);
}

extern "C" void launch_stc2_bitplane_grouped(
    const void* A, const void* U, const void* H, const void* OFF,
    const void* UEID, const void* UOFF, const void* USLOT, const void* N_UNIQ,
    const void* XP, const void* XS, const void* XSC, void* Y,
    int M, int KB, int W, int expand, cudaStream_t stream)
{
    const int warps_per_cta = 4;
    dim3 grid((M / 8 + warps_per_cta - 1) / warps_per_cta, W);
    stc2_bitplane_grouped_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
        (const uint32_t*)A, (const uint32_t*)U, (const uint32_t*)H, (const int32_t*)OFF,
        (const int32_t*)UEID, (const int32_t*)UOFF, (const int32_t*)USLOT, (const int32_t*)N_UNIQ,
        (const uint32_t*)XP, (const int*)XS, (const float*)XSC, (float*)Y, M, KB, expand);
}
