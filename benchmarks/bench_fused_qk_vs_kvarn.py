import numpy as np
import torch
import triton
import triton.language as tl
from stcquant.trellis import UNGERBOECK_POLYS

dev = torch.device("cuda:0")

# Warm up GPU clocks cleanly
a_w = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
for _ in range(30):
    a_w = a_w @ a_w
torch.cuda.synchronize()

nu = 6
h0, h1 = UNGERBOECK_POLYS[nu]
A_TAP = h0 >> 1
B_TAP = h1 >> 1
M_TAP = A_TAP ^ B_TAP  # since b = y0 ^ tau => y0*A ^ b*B = y0*(A^B) ^ tau*B!


@triton.jit
def kvarn_2b_fused_qk_kernel(
    Q2_T_ptr, SC_ptr, SR_ptr, ZP_ptr, Q_ptr, SCORES_ptr,
    H_kv, T,
    BLOCK_T: tl.constexpr,
):
    """Coalesced SoA KVarN 2b fused Q@K^T (strongest possible KVarN baseline)."""
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    N = H_kv * T
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    row = pid_h * T + t_offs
    tile = row >> 7
    sr = tl.load(SR_ptr + row, mask=t_mask, other=1.0).to(tl.float32)
    acc = tl.zeros([BLOCK_T], dtype=tl.float32)

    c16 = tl.arange(0, 16)
    shifts = (c16 * 2).to(tl.int32)[None, :]
    q_base = pid_h * 128
    for w in tl.static_range(8):
        word = tl.load(Q2_T_ptr + w * N + row, mask=t_mask, other=0)[:, None]
        q2 = ((word >> shifts) & 3).to(tl.float32)
        col = w * 16 + c16
        sc = tl.load(SC_ptr + tile[:, None] * 128 + col[None, :], mask=t_mask[:, None], other=1.0).to(tl.float32)
        zp = tl.load(ZP_ptr + tile[:, None] * 128 + col[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        qd = tl.load(Q_ptr + q_base + col)[None, :]
        acc += tl.sum((q2 * sc + zp) * qd, axis=1)

    tl.store(SCORES_ptr + row, acc * sr, mask=t_mask)


@triton.jit
def stcquant_pure_alu_2b_fused_qk_kernel(
    M_T_ptr, SCALE_ptr, S0_ptr, Q_ptr, SCORES_ptr,
    H_kv, T,
    M_TAP_C: tl.constexpr, B_TAP_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """
    Zero-LUT, Zero-Select, Zero-Multiply Pure-Register Bitwise ALU Trellis Fused Q@K^T!
    Exact half-integer grid: v_abs = (m << 1) | 1, signed = (v_abs ^ (-neg)) + neg.
    State update: s = (s >> 1) ^ (-(s & 1) & M_TAP) ^ (-tau & B_TAP).
    Reads ONLY 35 bytes/vec (32B magnitudes + 2B scale + 1B s0) vs BF16 256B/vec (7.31x less HBM!).
    """
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    N = H_kv * T
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    row = pid_h * T + t_offs
    sc = tl.load(SCALE_ptr + row, mask=t_mask, other=1.0).to(tl.float32) * 0.5
    s = tl.load(S0_ptr + row, mask=t_mask, other=0).to(tl.int32)
    acc = tl.zeros([BLOCK_T], dtype=tl.float32)
    q_base = pid_h * 128

    for wi in range(8):
        w = tl.load(M_T_ptr + wi * N + row, mask=t_mask, other=0)
        for j in tl.static_range(16):
            m2 = (w >> (2 * j)) & 3
            tau = (m2 ^ (m2 >> 1)) & 1
            y0 = s & 1
            s = (s >> 1) ^ ((-y0) & M_TAP_C) ^ ((-tau) & B_TAP_C)
            neg = (m2 & 1) ^ y0
            v_abs = (m2 << 1) | 1
            v_i = (v_abs ^ (-neg)) + neg
            qd = tl.load(Q_ptr + q_base + wi * 16 + j)
            acc += v_i.to(tl.float32) * qd

    tl.store(SCORES_ptr + row, acc * sc, mask=t_mask)


# GQA-4 version (8 KV heads x 4 Q heads = 32 Q heads, exact Llama-3.1-8B / Qwen3-8B shape!)
@triton.jit
def stcquant_pure_alu_2b_gqa4_fused_qk_kernel(
    M_T_ptr, SCALE_ptr, S0_ptr, Q_ptr, SCORES_ptr,
    H_kv, T,
    M_TAP_C: tl.constexpr, B_TAP_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    N = H_kv * T
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    row = pid_h * T + t_offs
    sc = tl.load(SCALE_ptr + row, mask=t_mask, other=1.0).to(tl.float32) * 0.5
    s = tl.load(S0_ptr + row, mask=t_mask, other=0).to(tl.int32)
    acc0 = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_T], dtype=tl.float32)
    q_base = pid_h * 4 * 128

    for wi in range(8):
        w = tl.load(M_T_ptr + wi * N + row, mask=t_mask, other=0)
        for j in tl.static_range(16):
            m2 = (w >> (2 * j)) & 3
            tau = (m2 ^ (m2 >> 1)) & 1
            y0 = s & 1
            s = (s >> 1) ^ ((-y0) & M_TAP_C) ^ ((-tau) & B_TAP_C)
            neg = (m2 & 1) ^ y0
            v_f = (( ( (m2 << 1) | 1 ) ^ (-neg) ) + neg).to(tl.float32)
            col = wi * 16 + j
            acc0 += v_f * tl.load(Q_ptr + q_base + 0 * 128 + col)
            acc1 += v_f * tl.load(Q_ptr + q_base + 1 * 128 + col)
            acc2 += v_f * tl.load(Q_ptr + q_base + 2 * 128 + col)
            acc3 += v_f * tl.load(Q_ptr + q_base + 3 * 128 + col)

    out_base = pid_h * 4 * T + t_offs
    tl.store(SCORES_ptr + out_base + 0 * T, acc0 * sc, mask=t_mask)
    tl.store(SCORES_ptr + out_base + 1 * T, acc1 * sc, mask=t_mask)
    tl.store(SCORES_ptr + out_base + 2 * T, acc2 * sc, mask=t_mask)
    tl.store(SCORES_ptr + out_base + 3 * T, acc3 * sc, mask=t_mask)


@triton.jit
def kvarn_2b_gqa4_fused_qk_kernel(
    Q2_T_ptr, SC_ptr, SR_ptr, ZP_ptr, Q_ptr, SCORES_ptr,
    H_kv, T,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    N = H_kv * T
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    row = pid_h * T + t_offs
    tile = row >> 7
    sr = tl.load(SR_ptr + row, mask=t_mask, other=1.0).to(tl.float32)
    acc0 = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_T], dtype=tl.float32)

    c16 = tl.arange(0, 16)
    shifts = (c16 * 2).to(tl.int32)[None, :]
    q_base = pid_h * 4 * 128
    for w in tl.static_range(8):
        word = tl.load(Q2_T_ptr + w * N + row, mask=t_mask, other=0)[:, None]
        q2 = ((word >> shifts) & 3).to(tl.float32)
        col = w * 16 + c16
        sc = tl.load(SC_ptr + tile[:, None] * 128 + col[None, :], mask=t_mask[:, None], other=1.0).to(tl.float32)
        zp = tl.load(ZP_ptr + tile[:, None] * 128 + col[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        val = q2 * sc + zp
        acc0 += tl.sum(val * tl.load(Q_ptr + q_base + 0 * 128 + col)[None, :], axis=1)
        acc1 += tl.sum(val * tl.load(Q_ptr + q_base + 1 * 128 + col)[None, :], axis=1)
        acc2 += tl.sum(val * tl.load(Q_ptr + q_base + 2 * 128 + col)[None, :], axis=1)
        acc3 += tl.sum(val * tl.load(Q_ptr + q_base + 3 * 128 + col)[None, :], axis=1)

    out_base = pid_h * 4 * T + t_offs
    tl.store(SCORES_ptr + out_base + 0 * T, acc0 * sr, mask=t_mask)
    tl.store(SCORES_ptr + out_base + 1 * T, acc1 * sr, mask=t_mask)
    tl.store(SCORES_ptr + out_base + 2 * T, acc2 * sr, mask=t_mask)
    tl.store(SCORES_ptr + out_base + 3 * T, acc3 * sr, mask=t_mask)


def bench(fn, warmup=15, reps=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    return float(np.median(times))


print("=== 1. Zero-LUT, Zero-Select, Zero-Multiply Pure-ALU Fused Q@K^T (16 heads, D=128, RTX 3090) ===")
for ctx_k in [4, 8, 16, 32]:
    H, T = 16, ctx_k * 1024
    N = H * T
    M_T = torch.randint(0, 1 << 30, (8, N), device=dev, dtype=torch.int32)
    SC_buf = torch.randn((N // 128, 128), device=dev, dtype=torch.float16)
    ZP_buf = torch.randn((N // 128, 128), device=dev, dtype=torch.float16)
    SR_buf = torch.randn((N,), device=dev, dtype=torch.float16)
    S0_buf = torch.randint(0, 64, (N,), device=dev, dtype=torch.uint8)
    Q_vec = torch.randn((H, 128), device=dev, dtype=torch.float32)
    K_bf16 = torch.randn((H, T, 128), device=dev, dtype=torch.bfloat16)
    SCORES = torch.empty((H, T), device=dev, dtype=torch.float32)

    t_bf16 = bench(lambda: torch.bmm(Q_vec.bfloat16().unsqueeze(1), K_bf16.transpose(1, 2)))
    t_kv = min(
        bench(lambda bt=bt: kvarn_2b_fused_qk_kernel[(triton.cdiv(T, bt), H)](M_T, SC_buf, SR_buf, ZP_buf, Q_vec, SCORES, H, T, BLOCK_T=bt, num_warps=4))
        for bt in (128, 256)
    )
    t_alu = min(
        bench(lambda bt=bt, nw=nw: stcquant_pure_alu_2b_fused_qk_kernel[(triton.cdiv(T, bt), H)](M_T, SR_buf, S0_buf, Q_vec, SCORES, H, T, M_TAP, B_TAP, BLOCK_T=bt, num_warps=nw))
        for bt in (256,) for nw in (4, 8)
    )
    bw_alu = (N * 39) / (t_alu * 1e-6) / 1e9
    print(f"  ctx={ctx_k:2d}k | BF16={t_bf16:6.1f} us | KVarN-SoA={t_kv:5.1f} us | STC-PureALU={t_alu:5.1f} us ({bw_alu:5.1f} GB/s) | vs BF16={t_bf16/t_alu:.2f}x | vs KVarN={t_kv/t_alu:.2f}x")

print("\n=== 2. GQA-4 Zero-LUT Pure-ALU Fused Q@K^T (8 KV heads x 4 Q heads = 32 Q heads, D=128, RTX 3090) ===")
for ctx_k in [4, 8, 16, 32]:
    H, T = 8, ctx_k * 1024
    N = H * T
    M_T = torch.randint(0, 1 << 30, (8, N), device=dev, dtype=torch.int32)
    SC_buf = torch.randn((N // 128, 128), device=dev, dtype=torch.float16)
    ZP_buf = torch.randn((N // 128, 128), device=dev, dtype=torch.float16)
    SR_buf = torch.randn((N,), device=dev, dtype=torch.float16)
    S0_buf = torch.randint(0, 64, (N,), device=dev, dtype=torch.uint8)
    Q_gqa = torch.randn((H, 4, 128), device=dev, dtype=torch.float32)
    K_bf16 = torch.randn((H, T, 128), device=dev, dtype=torch.bfloat16)
    SCORES = torch.empty((H, 4, T), device=dev, dtype=torch.float32)

    t_bf16 = bench(lambda: torch.bmm(Q_gqa.bfloat16(), K_bf16.transpose(1, 2)))
    t_kv = min(
        bench(lambda bt=bt: kvarn_2b_gqa4_fused_qk_kernel[(triton.cdiv(T, bt), H)](M_T, SC_buf, SR_buf, ZP_buf, Q_gqa, SCORES, H, T, BLOCK_T=bt, num_warps=4))
        for bt in (128, 256)
    )
    t_alu = min(
        bench(lambda bt=bt, nw=nw: stcquant_pure_alu_2b_gqa4_fused_qk_kernel[(triton.cdiv(T, bt), H)](M_T, SR_buf, S0_buf, Q_gqa, SCORES, H, T, M_TAP, B_TAP, BLOCK_T=bt, num_warps=nw))
        for bt in (256,) for nw in (4, 8)
    )
    bw_alu = (N * 51) / (t_alu * 1e-6) / 1e9
    print(f"  ctx={ctx_k:2d}k | BF16={t_bf16:6.1f} us | KVarN-GQA4={t_kv:5.1f} us | STC-PureALU-GQA4={t_alu:5.1f} us ({bw_alu:5.1f} GB/s) | vs BF16={t_bf16/t_alu:.2f}x | vs KVarN={t_kv/t_alu:.2f}x")
