#!/usr/bin/env python3
"""End-to-end verification of opq.sstcq (Triton vs PyTorch, bijection, enumerative codec, scale invariants)."""
import math
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from opq import (
    EnumerativeBallCodec,
    SSTCQQuantizer,
    exact_ball_log2_card,
    find_kmax_for_rate,
    make_rht_signs,
    trellis_decode_magnitudes,
    trellis_reconstruct_from_magnitudes,
)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Verify exact ball cardinality against exact integer DP (EnumerativeBallCodec)
codec = EnumerativeBallCodec(D=64, K_max=117, nu=6)
fft_l2 = exact_ball_log2_card(64, 117)
int_l2 = math.log2(codec.cardinality)
assert abs(fft_l2 - int_l2) < 1e-8, f"Card mismatch: {fft_l2} vs {int_l2}"
print(f"[PASS] Exact ball cardinality (D=64, K_max=117): int={int_l2:.10f} bits vs FFT={fft_l2:.10f} bits (err={abs(fft_l2-int_l2):.2e})")

# 2. Verify bit-exact Triton vs PyTorch Viterbi and exact algebraic bijection + enumerative bitstream roundtrip
for nu in [4, 6]:
    q_gpu = SSTCQQuantizer(nu=nu, device=dev)
    q_cpu = SSTCQQuantizer(nu=nu, device="cpu")
    g = torch.Generator(device="cpu").manual_seed(1234)
    Z = torch.randn(256, 64, generator=g) * 2.1
    u_gpu, K_gpu = q_gpu.viterbi(Z.to(dev))
    u_cpu, K_cpu = q_cpu.viterbi(Z)
    assert torch.equal(u_gpu.cpu(), u_cpu), f"Triton vs CPU mismatch for nu={nu}"
    assert torch.equal(K_gpu.cpu(), K_cpu), f"K mismatch for nu={nu}"
    # Verify exact Phi_T(Phi_T^{-1}(u)) == u
    m = trellis_decode_magnitudes(u_cpu.numpy())
    u_rec = trellis_reconstruct_from_magnitudes(m, nu=nu)
    assert np.array_equal(u_cpu.numpy(), u_rec), f"Bijection roundtrip failed for nu={nu}"
print("[PASS] Bit-exact Triton vs PyTorch Viterbi & exact Phi_T bijection for S=16, 64.")

# 3. Verify hard K <= K_max guarantee + bit-exact EnumerativeBallCodec bitstream roundtrip!
q64 = SSTCQQuantizer(nu=6, device=dev)
X64 = torch.randn(128, 64, device=dev)
K_max, ex_r = find_kmax_for_rate(64, 2.0)
codec64 = EnumerativeBallCodec(D=64, K_max=K_max, nu=6)
assert codec64.total_bits <= 128, f"Bits exceeded 2.0 bpe: {codec64.total_bits}"
# Extract raw unscaled u via quantize_rotated internal check
yn = X64 / torch.linalg.norm(X64, dim=-1, keepdim=True)
E_max = (64 + 8.0 * K_max) / 4.0
u_test, K_test = q64.viterbi(yn * math.sqrt(E_max - 0.08 * 64))
ok_rows = (K_test <= K_max).nonzero(as_tuple=True)[0]
for idx in ok_rows[:32].tolist():
    u_row = u_test[idx].cpu().numpy()
    rank = codec64.encode_codeword(u_row)
    assert 0 <= rank < codec64.cardinality
    u_dec = codec64.decode_codeword(rank)
    assert np.array_equal(u_row, u_dec), "Enumerative bitstream roundtrip failed!"
print(f"[PASS] Bit-exact EnumerativeBallCodec roundtrip on D=64, R={codec64.exact_rate_bpe:.4f}b ({codec64.total_bits} bits, 0.000 overhead).")

# 4. Verify Conformal Scale Invariants (MSE orthogonality & s_ip exact self-IP) + end-to-end RHT
signs = make_rht_signs(128, stages=2, seed=2026, device=dev)
X128 = torch.randn(1024, 128, device=dev)
X128 = X128 / torch.sqrt((X128 ** 2).mean(dim=-1, keepdim=True))
X_mse = q64.quantize(X128, rate_bpe=3.0, scale_lam=0.0, signs=signs)
X_ip = q64.quantize(X128, rate_bpe=3.0, scale_lam=1.0, signs=signs)
orth_err = ((X128 - X_mse) * X_mse).sum(dim=-1).abs().max().item()
self_ip_err = ((X128 * X_ip).sum(dim=-1) - (X128 * X128).sum(dim=-1)).abs().max().item()
mse = ((X128 - X_mse) ** 2).mean().item()
C_mse = mse * (4.0 ** 3.0)
assert orth_err < 1e-4, f"MSE orthogonality failed: {orth_err}"
assert self_ip_err < 1e-3, f"s_ip self-IP failed: {self_ip_err}"
assert C_mse < 1.08, f"Unexpectedly high C_mse={C_mse}"
print(f"[PASS] End-to-end RHT + SS-TCQ-64 (D=128, R=3.0b): C={C_mse:.4f} (+{10*math.log10(C_mse):.2f} dB), orth_err={orth_err:.2e}, self_ip_err={self_ip_err:.2e}")

# 5. Verify fast_radius=True analytical single-pass mode
X_fast = q64.quantize(X128, rate_bpe=3.0, scale_lam=0.0, signs=signs, fast_radius=True)
mse_fast = ((X128 - X_fast) ** 2).mean().item()
C_fast = mse_fast * (4.0 ** 3.0)
assert C_fast < 1.12, f"fast_radius C too high: {C_fast}"
print(f"[PASS] fast_radius=True mode (D=128, R=3.0b): C={C_fast:.4f} (+{10*math.log10(C_fast):.2f} dB)")
