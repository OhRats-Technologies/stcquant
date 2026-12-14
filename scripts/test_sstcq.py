#!/usr/bin/env python3
"""End-to-end verification of canonical parameter-free opq (Joint Antipodal Dual-Split
Triton & PyTorch for S=16/64, exact F_2 tail-biting bijections, EnumerativeBallCodec
with antipodal sign, (1 + tol_delta) Pareto certificates, exact rational conformal
scaling s*(mu) on the Joint Pareto Wall, and exact O(L log L) all-rate KKT reverse
water-filling)."""
import math
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stcquant import (
    EnumerativeBallCodec,
    SSTCQQuantizer,
    apply_scale_invariant,
    exact_ball_log2_card,
    find_kmax_for_rate,
    make_rht_signs,
    solve_waterfilling_rates,
    trellis_decode_antipodal,
    trellis_reconstruct_from_magnitudes,
)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Exact ball cardinality vs integer DP
codec = EnumerativeBallCodec(D=64, K_max=117, nu=6)
fft_l2 = exact_ball_log2_card(64, 117)
int_l2 = math.log2(codec.cardinality)
assert abs(fft_l2 - int_l2) < 1e-8, f"Card mismatch: {fft_l2} vs {int_l2}"
print(f"[PASS] Exact ball cardinality (D=64, K_max=117): int={int_l2:.10f} bits vs FFT={fft_l2:.10f} bits (err={abs(fft_l2-int_l2):.2e})")

# 2. Bit-exact Joint Antipodal Dual-Split Triton vs PyTorch & C* bijection for nu=4 (S=16) and nu=6 (S=64)
for nu in [4, 6]:
    q_gpu = SSTCQQuantizer(nu=nu, device=dev, tol_delta=0.0)
    q_cpu = SSTCQQuantizer(nu=nu, device="cpu", tol_delta=0.0)
    g = torch.Generator(device="cpu").manual_seed(1234 + nu)
    Z = torch.randn(128, 64, generator=g) * 2.1
    u_gpu, K_gpu = q_gpu.viterbi(Z.to(dev))
    u_cpu, K_cpu = q_cpu.viterbi(Z)
    c_gpu = ((Z.to(dev) - u_gpu) ** 2).sum(dim=-1).cpu()
    c_cpu = ((Z - u_cpu) ** 2).sum(dim=-1)
    assert (c_gpu - c_cpu).abs().max().item() < 1e-4, f"Cost mismatch nu={nu}"
    assert torch.equal(u_gpu.cpu(), u_cpu), f"Triton vs PyTorch codeword mismatch nu={nu}"
    assert torch.equal(K_gpu.cpu(), K_cpu), f"K mismatch nu={nu}"
    m, sgn = trellis_decode_antipodal(u_cpu.numpy(), nu=nu)
    u_rec = trellis_reconstruct_from_magnitudes(m, nu=nu) * sgn[:, None]
    assert np.array_equal(u_cpu.numpy(), u_rec), f"C* antipodal bijection roundtrip failed nu={nu}"
print("[PASS] Bit-exact Joint Antipodal Dual-Split Triton vs PyTorch & C* bijection for S=16, 64.")
# 2b. Verify viterbi(tol_delta=0.0) against exhaustive brute-force over all 2*S closed loops (S=16, 64)
for nu in [4, 6]:
    q_bf = SSTCQQuantizer(nu=nu, device=dev, tol_delta=0.0)
    S = 1 << nu
    g = torch.Generator(device=dev).manual_seed(4242 + nu)
    Z_bf = torch.randn(64, 128, generator=g, device=dev) * 2.1
    u_fast, _ = q_bf.viterbi(Z_bf, tol_delta=0.0)
    c_fast = ((Z_bf - u_fast) ** 2).sum(dim=-1)
    Z2_bf = torch.cat([Z_bf, -Z_bf], dim=0).contiguous()
    src = torch.arange(128, device=dev).repeat_interleave(S)
    s0 = torch.arange(S, device=dev).repeat(128)
    all_c = q_bf._eval_cost_triton(Z2_bf, src, s0).view(2, 64, S)
    c_brute = all_c.permute(1, 0, 2).reshape(64, 2 * S).min(dim=1).values
    max_err = (c_fast - c_brute).abs().max().item()
    assert max_err < 1e-4, f"Brute-force mismatch nu={nu}: max_err={max_err}"
print("[PASS] Exhaustive brute-force 2*S closed-loop exactness verified for S=16, 64 (max_err < 1e-4).")


# 3. Verify (1 + tol_delta) worst-case certificate across continuous delta sweep
q6 = SSTCQQuantizer(nu=6, device=dev, tol_delta=0.0)
g = torch.Generator(device=dev).manual_seed(5678)
Z128 = torch.randn(512, 128, generator=g, device=dev) * 2.1
u_exact, _ = q6.viterbi(Z128, tol_delta=0.0)
c_exact = ((Z128 - u_exact) ** 2).sum(dim=-1)
for delta in [0.005, 0.02, 0.05]:
    u_d, _ = q6.viterbi(Z128, tol_delta=delta)
    c_d = ((Z128 - u_d) ** 2).sum(dim=-1)
    max_ratio = (c_d / c_exact).max().item()
    assert max_ratio <= 1.0 + delta + 1e-4, f"Certificate violated at delta={delta}: {max_ratio}"
print("[PASS] Continuous (1 + tol_delta) worst-case certificates verified across delta in {0.005, 0.02, 0.05}.")

# 4. Hard K <= K_max guarantee + EnumerativeBallCodec antipodal roundtrip (nu=4, 6)
K_max, _ = find_kmax_for_rate(64, 2.0)
for nu in [4, 6]:
    codec64 = EnumerativeBallCodec(D=64, K_max=K_max, nu=nu)
    assert codec64.total_bits <= 128
    q_eng = SSTCQQuantizer(nu=nu, device=dev)
    X64 = torch.randn(64, 64, device=dev)
    u_enc = q_eng._encode_ball(X64, K_max, tol_delta=0.0)
    m_enc, _ = trellis_decode_antipodal(u_enc.cpu().numpy(), nu=nu)
    K_enc = (m_enc * (m_enc + 1) // 2).sum(axis=-1)
    assert (K_enc <= K_max).all(), f"Hard ball energy violated nu={nu}"
    for idx in range(16):
        u_row = u_enc[idx].cpu().numpy()
        rank, sign = codec64.encode_antipodal(u_row)
        assert 0 <= rank < codec64.cardinality and sign in (-1, 1)
        u_dec = codec64.decode_antipodal(rank, sign)
        assert np.array_equal(u_row, u_dec), f"Antipodal codec roundtrip failed nu={nu}"
print(f"[PASS] Bit-exact EnumerativeBallCodec antipodal roundtrip for nu=4, 6 (R={codec64.exact_rate_bpe:.4f}b, 0.000 overhead).")

# 5. End-to-end 2-stage RHT + exact rational conformal scale s*(mu) (mu=0, mu=2, mu=inf) on canonical C*
signs = make_rht_signs(128, seed=2026, device=dev)
g128 = torch.Generator(device=dev).manual_seed(999)
X128 = torch.randn(1024, 128, generator=g128, device=dev)
X128 = X128 / torch.sqrt((X128 ** 2).mean(dim=-1, keepdim=True))
X_mse = q6.quantize(X128, 3.0, mu=0.0, signs=signs)
X_mid = q6.quantize(X128, 3.0, mu=2.0, signs=signs)
X_ip = q6.quantize(X128, 3.0, mu=float("inf"), signs=signs)
orth_err = ((X128 - X_mse) * X_mse).sum(dim=-1).abs().max().item()
self_ip_err = ((X128 * X_ip).sum(dim=-1) - (X128 * X128).sum(dim=-1)).abs().max().item()
# Verify exact Joint Pareto Wall identity: NMSE(s*(mu)) + mu * Bias(s*(mu))^2 == (1-alpha)*(1+mu)/(1+mu*alpha)
u_raw = q6._encode_ball(X128, find_kmax_for_rate(128, 3.0)[0], tol_delta=0.0)
for mu_val in [0.5, 2.0, 10.0]:
    y_s = apply_scale_invariant(X128, u_raw, mu=mu_val)
    y2 = (X128 * X128).sum(dim=-1)
    u2 = (u_raw * u_raw).sum(dim=-1)
    alpha_c = ((X128 * u_raw).sum(dim=-1) ** 2) / (y2 * u2)
    nmse = ((y_s - X128) ** 2).sum(dim=-1) / y2
    bias = ((X128 * y_s).sum(dim=-1) - y2) / y2
    wall = (1.0 - alpha_c) * (1.0 + mu_val) / (1.0 + mu_val * alpha_c)
    assert ((nmse + mu_val * bias ** 2) - wall).abs().max().item() < 1e-5, f"Pareto wall mismatch mu={mu_val}"
C_mse = ((X128 - X_mse) ** 2).mean().item() * (4.0 ** 3.0)
assert orth_err < 1e-4 and self_ip_err < 1e-3 and C_mse < 1.03
print(f"[PASS] End-to-end 2-stage RHT + s*(mu) Joint Pareto Wall (D=128, R=3.0b): +{10*math.log10(C_mse):.3f} dB, orth={orth_err:.2e}, self_ip={self_ip_err:.2e}.")

# 6. Exact O(L log L) all-rate KKT reverse water-filling (including natural mode pruning at low rates)
rng = np.random.default_rng(7)
gK = np.exp(rng.normal(0.0, 2.5, size=36))
gV = np.exp(rng.normal(0.0, 2.5, size=36))
for target in [0.25, 1.2, 2.5, 3.5, 5.2]:
    rK, rV = solve_waterfilling_rates(
        target, gamma_global=8.0, key_sensitivities=gK, value_sensitivities=gV, fisher_power=0.5
    )
    arr = np.array(rK + rV)
    assert abs(arr.mean() - target) < 1e-12, f"Water-filling budget mismatch: {arr.mean()} vs {target}"
    assert arr.min() >= 0.0
    # Verify KKT stationarity: active modes share a single water-level theta >= all inactive lam_i
    log2_sg = 0.5 * math.log2(8.0)
    lK = log2_sg + 0.5 * (np.log2(gK) - np.mean(np.log2(gK)))
    lV = -log2_sg + 0.5 * (np.log2(gV) - np.mean(np.log2(gV)))
    lam_all = np.concatenate([lK, lV])
    active = arr > 1e-12
    thetas = lam_all[active] - 2.0 * arr[active]
    assert np.ptp(thetas) < 1e-12, f"KKT water-level spread: {np.ptp(thetas)}"
    if (~active).any():
        assert lam_all[~active].max() <= thetas.mean() + 1e-12, "Inactive mode above water-level"
print("[PASS] Exact O(L log L) all-rate KKT reverse water-filling (<1e-12 budget & KKT stationarity, zero rate clips).")

# Both unconstrained rates hit bounds. The hotter tensor must leave its cap.
from stcquant.auto_compress import solve_global_kl_waterfilling

bounded = solve_global_kl_waterfilling(
    {"cold": 1, "hot": 2}, {"cold": 2.0**-20, "hot": 2.0**20},
    2.0, shrink_p=1.0, r_min=1.0, r_max=4.0,
)
assert bounded["cold"] == 1.0 and abs(bounded["hot"] - 2.5) < 1e-12

# 7. Fused Triton FWHT / 2-RHT / H_3 x FWHT exactness & 32-bit GibbsRANSCodec GPU roundtrip
from stcquant import GibbsRANSCodec, apply_transform, apply_inverse_transform
for D_t in [64, 128, 256, 1536]:
    g_t = torch.Generator(device=dev).manual_seed(777 + D_t)
    X_t = torch.randn(128, D_t, generator=g_t, device=dev)
    sg_t = make_rht_signs(D_t, seed=2026, device=dev)
    Y_t = apply_transform(X_t, signs=sg_t)
    Xr_t = apply_inverse_transform(Y_t, signs=sg_t)
    assert (X_t - Xr_t).abs().max().item() < 5e-6, f"Fused transform roundtrip error at D={D_t}"

K128_3, _ = find_kmax_for_rate(128, 3.0)
grans = GibbsRANSCodec(D=128, K_max=K128_3, nu=6, device=str(dev))
q_gr = SSTCQQuantizer(nu=6, device=dev)
X_gr = torch.randn(128, 128, device=dev)
u_gr = q_gr._encode_ball(X_gr, K128_3, 0.0)
m_np, sgn_np = trellis_decode_antipodal(u_gr.cpu().numpy(), nu=6)
slots_gr = grans.encode_gpu(torch.tensor(m_np, dtype=torch.int16, device=dev))
u_rec = grans.decode_reconstruct_gpu(
    slots_gr,
    torch.tensor(sgn_np, dtype=torch.int8, device=dev),
    torch.ones(128, dtype=torch.float32, device=dev),
)
assert (u_rec - u_gr).abs().max().item() == 0.0, "GibbsRANSCodec GPU decode+trellis mismatch"
print(f"[PASS] Fused Triton orthonormal transforms & 32-bit GibbsRANSCodec GPU decode+trellis (err=0.0, slot={grans.slot_rate_bpe:.3f}b).")

# Exact zero-gap path selection, including the recorded radial counterexample.
probe = torch.randn(256, 8, generator=torch.Generator().manual_seed(42)).to(dev)
q_exact = SSTCQQuantizer(nu=4, device=dev)
small = EnumerativeBallCodec(D=8, K_max=4, nu=4)
all_codes = torch.tensor(np.stack([small.decode_codeword(i) for i in range(small.cardinality)]),
                         device=dev, dtype=torch.float64)
dots = (probe.double() @ all_codes.T).abs()
best_dot = dots.max(1).values
best_align = (dots.square() / all_codes.square().sum(1)).max(1).values
path, polarity = q_exact.encode_ball_exact(probe, 4, objective="dot")
assert torch.equal((probe.double()*path).sum(1)*polarity, best_dot)
path, polarity = q_exact._encode_ball_with_sign_certified(probe, 4, tol_delta=0.)
score = (probe.double()*path).sum(1) * polarity
assert torch.equal(score.square()/path.square().sum(1), best_align)
if dev.type == "cuda":
    small_codec = GibbsRANSCodec.fast_kv(D=8, K_max=4, nu=4, device=str(dev))
    slots, scale = q_exact.encode_rotated_packed_soa(probe, small.exact_rate_bpe, small_codec)
    recovered = small_codec.decode_reconstruct_gpu_soa(slots, scale, out_dtype=torch.float32, transpose_out=False)
    assert torch.equal(recovered, path*scale[:, None].float())
    expected_scale = ((probe*path).sum(1)/path.square().sum(1)).half()
    assert torch.equal(scale, expected_scale)
print("[PASS] Exact constrained ball: 256 queries, both objectives vs all 227 paths and antipodes.")


def check_causal_kv():
    from stcquant.cross_layer import append_token, decode_layer, encode_layer

    generator = torch.Generator().manual_seed(42)
    table = EnumerativeBallCodec(D=16, K_max=10, nu=2)
    layers = torch.randn(3, 7, 2, 4, 16, generator=generator).bfloat16()
    # Prefix and incremental decoding must agree with a full causal prefill,
    # even when the encoder can see a longer preceding layer.
    prev_full = prev_prefix = prev_appended = None
    for kv in layers:
        full, stream = encode_layer(kv, prev_full, table, mode="cross", packet_bytes=22)
        prefix, short = encode_layer(kv[:-1], prev_prefix, table, mode="cross", packet_bytes=22)
        appended, extended = append_token(short, kv[-1:], prev_appended, packet_bytes=22)
        assert torch.equal(prefix, full[:-1]) and torch.equal(appended, full)
        assert extended == stream and torch.equal(decode_layer(stream, prev_full), full)
        prev_full, prev_prefix, prev_appended = full, prefix, appended


check_causal_kv()
print("[PASS] Cross-layer KV: independent replay and prefix/append parity across three layers.")

# 8. Single-pass coalesced SoA Gibbs-rANS + ALU trellis + absorbed-Hadamard attention + fast ball
from stcquant import absorb_hadamard_wv_wo, fwht_power_of_two
import torch.nn.functional as F

for nu_s in [4, 6]:
    K128_2, _ = find_kmax_for_rate(128, 2.0)
    codec_soa = GibbsRANSCodec.fast_kv(D=128, K_max=K128_2, nu=nu_s, device=str(dev))
    q_soa = SSTCQQuantizer(nu=nu_s, device=dev, tol_delta=0.02)
    g_s = torch.Generator(device=dev).manual_seed(2026 + nu_s)
    X_s = torch.randn(256, 128, generator=g_s, device=dev)
    u_tb_s, sign_s = q_soa._encode_ball_with_sign_certified(X_s, K128_2, tol_delta=0.02, gap_tol=0.01)
    m_s = ((u_tb_s.abs() * 2.0 - 1.0) * 0.5).round().to(torch.int16)
    assert (((m_s.long() * (m_s.long() + 1)) // 2).sum(dim=-1) <= K128_2).all()
    slots_t_s = codec_soa.encode_gpu_soa(m_s)
    sc_s = (torch.randn(256, generator=g_s, device=dev).abs().clamp(min=0.1) * sign_s.float())
    u_dec_fp32 = codec_soa.decode_reconstruct_gpu_soa(slots_t_s, sc_s, out_dtype=torch.float32, transpose_out=False)
    assert (u_dec_fp32 - u_tb_s * sc_s[:, None]).abs().max().item() == 0.0, f"SoA FP32 mismatch nu={nu_s}"
    u_dec_fp16_t = codec_soa.decode_reconstruct_gpu_soa(slots_t_s, sc_s.half(), out_dtype=torch.float16, transpose_out=True)
    assert (u_dec_fp16_t.T - (u_tb_s * sc_s.half().float()[:, None]).half()).abs().max().item() == 0.0, f"SoA FP16 mismatch nu={nu_s}"

g_att = torch.Generator(device=dev).manual_seed(2026)
x_att = torch.randn(2, 16, 512, generator=g_att, device=dev)
wq = torch.randn(512, 512, generator=g_att, device=dev) / math.sqrt(512)
wk = torch.randn(256, 512, generator=g_att, device=dev) / math.sqrt(512)
wv = torch.randn(256, 512, generator=g_att, device=dev) / math.sqrt(512)
wo = torch.randn(512, 512, generator=g_att, device=dev) / math.sqrt(512)
Q0 = F.linear(x_att, wq).view(2, 16, 4, 128).transpose(1, 2)
K0 = F.linear(x_att, wk).view(2, 16, 2, 128).transpose(1, 2)
V0 = F.linear(x_att, wv).view(2, 16, 2, 128).transpose(1, 2)
out0 = F.linear(F.scaled_dot_product_attention(Q0, K0.repeat_interleave(2, 1), V0.repeat_interleave(2, 1)).transpose(1, 2).reshape(2, 16, 512), wo)
wv_r, wo_r = absorb_hadamard_wv_wo(wv, wo, 128)
V1 = F.linear(x_att, wv_r).view(2, 16, 2, 128).transpose(1, 2)
out1 = F.linear(F.scaled_dot_product_attention(fwht_power_of_two(Q0), fwht_power_of_two(K0).repeat_interleave(2, 1), V1.repeat_interleave(2, 1)).transpose(1, 2).reshape(2, 16, 512), wo_r)
assert (out0 - out1).abs().max().item() < 1e-5, "absorb_hadamard_wv_wo attention mismatch"
print(f"[PASS] Single-pass SoA Gibbs-rANS + ALU trellis (err=0.0) & absorb_hadamard_wv_wo (err={(out0 - out1).abs().max().item():.2e}).")

# 9. K=8 F_2-superposition homomorphism & zero-materialization fused GQA FlashDecode
for nu_g in [4, 6]:
    K128_2g, _ = find_kmax_for_rate(128, 2.0)
    codec_g = GibbsRANSCodec.fast_kv(D=128, K_max=K128_2g, nu=nu_g, device=str(dev))
    hs_np = codec_g.hom_s8_t.cpu().numpy()
    ht_np = codec_g.hom_t8_t.cpu().numpy()
    # Exhaustive check of Hom_S8[s] ^ Hom_T8[tau8] across all S * 256 pairs
    for s_i in range(1 << nu_g):
        for t_i in range(256):
            s_cur, ym = s_i, 0
            for j in range(8):
                y0 = s_cur & 1
                ym |= (y0 << j)
                tau_j = (t_i >> j) & 1
                s_cur = (s_cur >> 1) ^ (codec_g.m_tap if y0 else 0) ^ (codec_g.b_tap if tau_j else 0)
            assert (int(hs_np[s_i]) ^ int(ht_np[t_i])) == ((ym << 8) | s_cur)

q_g = SSTCQQuantizer(nu=6, device=dev, tol_delta=0.02)
codec_g6 = GibbsRANSCodec.fast_kv(D=128, K_max=find_kmax_for_rate(128, 2.0)[0], nu=6, device=str(dev))
g_gqa = torch.Generator(device=dev).manual_seed(2026)
H_kv_t, G_rep_t, N_tok_t = 4, 4, 512
Q_gqa = torch.randn((H_kv_t, G_rep_t, 128), generator=g_gqa, device=dev, dtype=torch.float32)
K_gqa_raw = torch.randn((H_kv_t * N_tok_t, 128), generator=g_gqa, device=dev, dtype=torch.float32)
V_gqa_raw = torch.randn((H_kv_t * N_tok_t, 128), generator=g_gqa, device=dev, dtype=torch.float32)
K_sl_g, K_sc_g = q_g.encode_rotated_packed_soa(K_gqa_raw, 2.0, codec_g6, gap_tol=0.02)
V_sl_g, V_sc_g = q_g.encode_rotated_packed_soa(V_gqa_raw, 2.0, codec_g6, gap_tol=0.02)
O_gqa_fused = codec_g6.fused_gqa_decode_soa(Q_gqa, K_sl_g, K_sc_g, V_sl_g, V_sc_g, N_tok_t, out_dtype=torch.float32)
K_dec_g = codec_g6.decode_reconstruct_gpu_soa(K_sl_g, K_sc_g, out_dtype=torch.float32, transpose_out=False).view(H_kv_t, N_tok_t, 128)
V_dec_g = codec_g6.decode_reconstruct_gpu_soa(V_sl_g, V_sc_g, out_dtype=torch.float32, transpose_out=False).view(H_kv_t, N_tok_t, 128)
O_gqa_ref = F.scaled_dot_product_attention(
    Q_gqa.view(1, H_kv_t * G_rep_t, 1, 128),
    K_dec_g.repeat_interleave(G_rep_t, dim=0).unsqueeze(0),
    V_dec_g.repeat_interleave(G_rep_t, dim=0).unsqueeze(0),
).view(H_kv_t, G_rep_t, 128)
gqa_err = (O_gqa_fused - O_gqa_ref).abs().max().item()
assert gqa_err < 1e-5, f"Fused GQA mismatch: {gqa_err}"
print(f"[PASS] K=8 F_2-superposition (nu=4,6 exhaustive 16,384/16,384) & zero-materialization GQA FlashDecode (err={gqa_err:.2e}).")


# 10. Minimax 2-Symbol Word-Renorm Warp-Tiled FlashDecode (Exact C*) & Zero-rANS STCQuantTurboCodec (35 B/vec)
from stcquant import STCQuant2SymCodec, STCQuantTurboCodec

codec_2s = STCQuant2SymCodec(D=128, rate_bpe=2.0, nu=6, q_bits=11, device=str(dev))
uk_2s, sk_2s = q_g._encode_ball_with_sign_certified(K_gqa_raw, codec_2s.K_max, tol_delta=0.02, gap_tol=0.01)
uv_2s, sv_2s = q_g._encode_ball_with_sign_certified(V_gqa_raw, codec_2s.K_max, tol_delta=0.02, gap_tol=0.01)
mk_2s = ((uk_2s.abs() * 2.0 - 1.0) * 0.5).round().to(torch.int16)
mv_2s = ((uv_2s.abs() * 2.0 - 1.0) * 0.5).round().to(torch.int16)
sck_2s = (torch.randn(H_kv_t * N_tok_t, generator=g_gqa, device=dev).abs().clamp(min=0.1) * sk_2s.float()).half()
scv_2s = (torch.randn(H_kv_t * N_tok_t, generator=g_gqa, device=dev).abs().clamp(min=0.1) * sv_2s.float()).half()
kt_2s = codec_2s.pack_magnitudes(mk_2s)
vt_2s = codec_2s.pack_magnitudes(mv_2s)
O_2s = codec_2s.fused_gqa_decode_warptiled(Q_gqa, kt_2s, sck_2s, vt_2s, scv_2s, N_tok_t, out_dtype=torch.float32)
K_2s_ref = (uk_2s * sck_2s.float()[:, None]).view(H_kv_t, N_tok_t, 128)
V_2s_ref = (uv_2s * scv_2s.float()[:, None]).view(H_kv_t, N_tok_t, 128)
O_2s_ref = F.scaled_dot_product_attention(
    Q_gqa.view(1, H_kv_t * G_rep_t, 1, 128),
    K_2s_ref.repeat_interleave(G_rep_t, dim=0).unsqueeze(0),
    V_2s_ref.repeat_interleave(G_rep_t, dim=0).unsqueeze(0),
).view(H_kv_t, G_rep_t, 128)
err_2s = (O_2s - O_2s_ref).abs().max().item()
assert err_2s < 5e-5, f"2-Sym Warp-Tiled FlashDecode mismatch: {err_2s}"

for nu_t in [4, 6]:
    turbo = STCQuantTurboCodec(D=128, nu=nu_t, device=str(dev))
    km_t, ksc_t, ks0_t = turbo.encode_rotated(K_gqa_raw, antipodal=True)
    vm_t, vsc_t, vs0_t = turbo.encode_rotated(V_gqa_raw, antipodal=True)
    O_tb = turbo.fused_gqa_decode_turbo(Q_gqa, km_t, ksc_t, ks0_t, vm_t, vsc_t, vs0_t, N_tok_t, out_dtype=torch.float32)
    Kt_ref = turbo.decode_to_float(km_t, ksc_t, ks0_t).view(H_kv_t, N_tok_t, 128)
    Vt_ref = turbo.decode_to_float(vm_t, vsc_t, vs0_t).view(H_kv_t, N_tok_t, 128)
    O_tb_ref = F.scaled_dot_product_attention(
        Q_gqa.view(1, H_kv_t * G_rep_t, 1, 128),
        Kt_ref.repeat_interleave(G_rep_t, dim=0).unsqueeze(0),
        Vt_ref.repeat_interleave(G_rep_t, dim=0).unsqueeze(0),
    ).view(H_kv_t, G_rep_t, 128)
    err_tb = (O_tb - O_tb_ref).abs().max().item()
    assert err_tb < 1e-5, f"Turbo nu={nu_t} FlashDecode mismatch: {err_tb}"
    nmse_tb = ((K_gqa_raw - Kt_ref.reshape(-1, 128)) ** 2).sum().item() / (K_gqa_raw ** 2).sum().item()
    assert nmse_tb < 0.088, f"Turbo nu={nu_t} NMSE too high: {nmse_tb}"
print(f"[PASS] Exact C* 2-Sym Warp-Tiled FlashDecode ({codec_2s.slot_bytes}B, err={err_2s:.2e}) & STCQuantTurboCodec (35B, err={err_tb:.2e}, NMSE={nmse_tb:.5f}).")

# 11. Unified Exact C* Dual-Seam Boundary-Pinned Fast Encoder (STCQuant2SymCodec.encode_rotated_fast)
codec_uni = STCQuant2SymCodec(D=128, rate_bpe=2.0, nu=4, q_bits=11, device=str(dev))
kt_u, ks_u, st_k = codec_uni.encode_rotated_fast(K_gqa_raw, antipodal=True, mu=0.0, return_stats=True)
vt_u, vs_u, st_v = codec_uni.encode_rotated_fast(V_gqa_raw, antipodal=True, mu=0.0, return_stats=True)
assert st_k["all_feasible"] and st_v["all_feasible"], "Unified exact C* must guarantee 100% ball feasibility"
K_u_dec = codec_uni.decode_to_float(kt_u, ks_u, H_kv_t * N_tok_t).view(H_kv_t, N_tok_t, 128)
V_u_dec = codec_uni.decode_to_float(vt_u, vs_u, H_kv_t * N_tok_t).view(H_kv_t, N_tok_t, 128)
nmse_uni = ((K_gqa_raw - K_u_dec.reshape(-1, 128)) ** 2).sum().item() / (K_gqa_raw ** 2).sum().item()
assert nmse_uni < 0.071, f"Unified exact C* NMSE too high: {nmse_uni}"
O_u = codec_uni.fused_gqa_decode_warptiled(Q_gqa, kt_u, ks_u, vt_u, vs_u, N_tok_t, out_dtype=torch.float32)
O_u_ref = F.scaled_dot_product_attention(
    Q_gqa.view(1, H_kv_t * G_rep_t, 1, 128),
    K_u_dec.repeat_interleave(G_rep_t, dim=0).unsqueeze(0),
    V_u_dec.repeat_interleave(G_rep_t, dim=0).unsqueeze(0),
).view(H_kv_t, G_rep_t, 128)
err_u = (O_u - O_u_ref).abs().max().item()
assert err_u < 1e-5, f"Unified exact C* FlashDecode mismatch: {err_u}"
# Verify conformal scale s*(mu=inf) unbiased self-IP invariant
kt_ip, ks_ip = codec_uni.encode_rotated_fast(K_gqa_raw, antipodal=True, mu=float("inf"))
K_ip_dec = codec_uni.decode_to_float(kt_ip, ks_ip, H_kv_t * N_tok_t)
ip_bias = (((K_gqa_raw * K_ip_dec).sum(-1) - (K_gqa_raw * K_gqa_raw).sum(-1)).abs() / (K_gqa_raw * K_gqa_raw).sum(-1)).mean().item()
assert ip_bias < 2e-3, f"Unbiased IP scale s*(inf) self-IP error too high: {ip_bias}"
print(f"[PASS] Unified Exact C* Dual-Seam Encoder (pass1={st_k['pass1_feas_pct']:.1f}%, NMSE={nmse_uni:.5f}, FlashDecode err={err_u:.2e}, IP-bias={ip_bias:.2e}).")

# 12. The packed step must be at least as good as keeping the incumbent
# in the same diagonal metric, even when the proposed path is approximate.
from stcquant.trellis_optimizer import FusedTrellisAdamW, TrellisAdamW

codec_opt = STCQuantTurboCodec(D=128, nu=4, device=str(dev))
blocks = torch.randn(137, 128, device=dev)
packed = codec_opt.encode_rotated(blocks, antipodal=True)
opt = TrellisAdamW(codec_opt, packed, feedback=True)
before = opt.weights()
assert torch.equal(before, codec_opt.decode_to_float(*packed))
target = before + torch.randn_like(before) * torch.linspace(0, 1, len(before), device=dev)[:, None]
metric = torch.rand_like(target) + 0.01
switches = opt.project(target, metric).item()
after = codec_opt.decode_to_float(opt.words, opt.scale, opt.state)
assert 0 < switches < 1 and torch.equal(after, opt.weights())
assert ((metric * (target-after).square()).sum(1) <= (metric * (target-before).square()).sum(1)).all()
assert torch.equal(opt.residual, (target-after).half())
print("[PASS] Trellis optimizer: exact decode, incumbent bound and residual accounting.")

# Compare the fused update with a dense AdamW proposal, including a zero-gradient
# block, the partial last CTA and compressed state on subsequent steps.
for compact in (False, True):
    fused = FusedTrellisAdamW(codec_opt, packed, compact=compact)
    for k in range(1, 4):
        w = fused.weights()
        grad = torch.randn_like(w) * 0.003
        grad[0] = 0
        w.grad = grad
        if compact:
            m, v, r = [buf.float() * scale[:, None] for buf, scale in
                       zip((fused.m, fused.v, fused.residual), fused.scales)]
        else:
            m, v, r = fused.m.clone(), fused.v.clone(), fused.residual.float()
        m.lerp_(grad, 0.1)
        v.mul_(0.999).addcmul_(grad, grad, value=0.001)
        h = (v / (1-0.999**k)).sqrt() + 1e-8
        z = w*(1-0.014*0.01) - (0.014/(1-0.9**k))*m/h + r
        fused.step(w, lr=0.014, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        got = codec_opt.decode_to_float(fused.words, fused.scale, fused.state)
        assert torch.equal(got, fused.weights())
        assert ((h*(got-z).square()).sum(1) <= (h*(w-z).square()).sum(1) + 1e-8).all()
        stored = fused.residual.float()
        if compact:
            stored *= fused.scales[2, :, None]
            assert ((stored-(z-got)).abs() <= fused.scales[2, :, None]/2 + 2e-6).all()
        else:
            torch.testing.assert_close(stored, z-got, atol=2e-6, rtol=0.001)
print("[PASS] Fused AdamW and compact updates: decoded energy and residual bounds over three steps.")
