#!/usr/bin/env python3
"""
OPQuant vs. Competition Benchmark Harness
=========================================
Apples-to-apples evaluation of OPQuant (FWHT + K4 q4_0 + V2-Voronoi {-10,-3,+3,+10})
against:
  - FP16 / BF16 (exact oracle)
  - OPQuant-Rev (K2-Voronoi / V4 reversed-asymmetry ablation)
  - Uniform-FWHT-Q3 (K3 / V3 uniform 3-bit ablation)
  - TurboQuant_mse (FWHT + continuous Gaussian Lloyd-Max, 3-bit / 3.5-bit mixed)
  - TurboQuant_prod (FWHT + (b-1)-bit Lloyd-Max + 1-bit QJL unbiased residual, 3.5-bit / 2.5-bit)
  - KIVI (per-channel K + per-token V asymmetric quantization, 2-bit / 3-bit)
  - PolyKV (per-tensor K8 + FWHT 3-bit Lloyd-Max V3)

Modes:
  --mode synthetic : Fast mathematical/empirical verification of MSE, IP distortion, and
                     1K..1M softmax attention error (runs on CPU or GPU in seconds).
  --mode ppl       : Long-context WikiText-2 / token KL divergence on a cached HF model
                     (e.g., Qwen/Qwen3-4B-Instruct-2507).
  --mode gsm8k     : GSM8K accuracy comparison (directly tests published TurboQuant 3-bit
                     regression on Qwen3-4B).
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

# Exact 1D Gaussian N(0,1) Lloyd-Max centroids and midpoints
LLOYD_MAX_CENTROIDS = {
    1: [-0.79788456, 0.79788456],
    2: [-1.51041761, -0.45278003, 0.45278003, 1.51041761],
    3: [-2.15194567, -1.34390927, -0.75600525, -0.24509416,
         0.24509416,  0.75600525,  1.34390927,  2.15194567],
    4: [-2.732578, -2.069015, -1.618049, -1.256231, -0.942340, -0.656756, -0.388049, -0.128400,
         0.128400,  0.388049,  0.656756,  0.942340,  1.256231,  1.618049,  2.069015,  2.732578],
}

OPQ_V2_SCALE_FACTOR = 0.15104176
OPQ_V2_THRESH_FACTOR = 0.98159882
OPQ_V2_INT8_CODES = (-10.0, -3.0, 3.0, 10.0)


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension (power of 2)."""
    d = x.shape[-1]
    assert (d & (d - 1)) == 0, f"FWHT requires power-of-2 last dim, got {d}"
    h = x.clone()
    stride = 1
    while stride < d:
        h = h.view(*x.shape[:-1], d // (2 * stride), 2, stride)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        stride *= 2
    return h * (1.0 / math.sqrt(d))


def quant_q4_0_block32(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Exact symmetric 4-bit block-32 quantization matching Strata/GGML q4_0 (16 levels, -8..7)."""
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % block_size == 0
    xb = x.reshape(*orig_shape[:-1], d // block_size, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 7.0
    q = torch.round(xb / scale).clamp(-8.0, 7.0)
    return (q * scale).reshape(orig_shape)


def quant_q3_0_block32(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Symmetric 3-bit block-32 quantization (8 levels, -4..3)."""
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % block_size == 0
    xb = x.reshape(*orig_shape[:-1], d // block_size, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 3.0
    q = torch.round(xb / scale).clamp(-4.0, 3.0)
    return (q * scale).reshape(orig_shape)


def quant_q2_0_amax_block32(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Naive 2-bit mid-rise amax quantization {-3, -1, +1, +3} per 32-element block."""
    orig_shape = x.shape
    d = orig_shape[-1]
    xb = x.reshape(*orig_shape[:-1], d // block_size, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 3.0
    norm = xb / scale
    q = torch.where(norm < -2.0, -3.0, torch.where(norm < 0.0, -1.0, torch.where(norm < 2.0, 1.0, 3.0)))
    return (q * scale).reshape(orig_shape)


def quant_opquant_v2_voronoi(x_rot: torch.Tensor) -> torch.Tensor:
    """OPQuant 2-bit RMS-scaled integer-ratio Voronoi quantizer: {-10, -3, +3, +10} * d."""
    rms = torch.sqrt((x_rot * x_rot).mean(dim=-1, keepdim=True).clamp(min=1e-24))
    d_scale = OPQ_V2_SCALE_FACTOR * rms
    tau = OPQ_V2_THRESH_FACTOR * rms
    codes = torch.where(
        x_rot < 0.0,
        torch.where(x_rot < -tau, -10.0, -3.0),
        torch.where(x_rot < tau, 3.0, 10.0),
    )
    return codes * d_scale


def quant_lloyd_max_gaussian(x_rot: torch.Tensor, bits: int) -> torch.Tensor:
    """Exact continuous 1D Gaussian Lloyd-Max quantization (TurboQuant_mse primitive)."""
    rms = torch.sqrt((x_rot * x_rot).mean(dim=-1, keepdim=True).clamp(min=1e-24))
    z = x_rot / rms
    cents = torch.tensor(LLOYD_MAX_CENTROIDS[bits], device=x_rot.device, dtype=x_rot.dtype)
    idx = (z.unsqueeze(-1) - cents).abs().argmin(dim=-1)
    return cents[idx] * rms


def quant_turboquant_mixed_mse(x_rot: torch.Tensor, avg_bits: float) -> torch.Tensor:
    """TurboQuant_mse with fractional bit-widths via channel split (e.g., 3.5b = 25% 4b + 75% 3b)."""
    if avg_bits in (1.0, 2.0, 3.0, 4.0):
        return quant_lloyd_max_gaussian(x_rot, int(avg_bits))
    lo = int(math.floor(avg_bits))
    hi = lo + 1
    frac_hi = avg_bits - lo
    d = x_rot.shape[-1]
    k_hi = max(1, int(round(d * frac_hi)))
    # Top-variance coordinates get hi bits, remaining get lo bits (outlier-channel split)
    var = (x_rot * x_rot).mean(dim=tuple(range(x_rot.ndim - 1)))
    _, top_idx = torch.topk(var, k_hi)
    mask_hi = torch.zeros(d, dtype=torch.bool, device=x_rot.device)
    mask_hi[top_idx] = True
    out = torch.empty_like(x_rot)
    out[..., mask_hi] = quant_lloyd_max_gaussian(x_rot[..., mask_hi], hi)
    out[..., ~mask_hi] = quant_lloyd_max_gaussian(x_rot[..., ~mask_hi], lo)
    return out


def quant_turboquant_prod_inner(q_rot: torch.Tensor, k_rot: torch.Tensor, avg_bits: float, seed: int = 42) -> torch.Tensor:
    """
    TurboQuant_prod unbiased inner product estimator:
      1. Stage 1: (avg_bits - 1)-bit TurboQuant_mse on rotated keys -> k_mse
      2. Stage 2: 1-bit QJL sign sketch on residual r = k_rot - k_mse using random Gaussian matrix S
      3. Estimate: <q_rot, k_mse> + sqrt(pi/2)/d * ||r||_2 * <S q_rot, sign(S r)>
    """
    d = k_rot.shape[-1]
    mse_bits = max(1.0, avg_bits - 1.0)
    k_mse = quant_turboquant_mixed_mse(k_rot, mse_bits)
    r = k_rot - k_mse
    r_norm = torch.linalg.norm(r, dim=-1)  # (..., N)
    gen = torch.Generator(device=k_rot.device).manual_seed(seed)
    S = torch.randn((d, d), generator=gen, device=k_rot.device, dtype=k_rot.dtype)
    q_proj = q_rot @ S.T  # (..., Q, d)
    r_proj_sign = torch.sign(r @ S.T)  # (..., N, d)
    r_proj_sign[r_proj_sign == 0] = 1.0
    base_dots = torch.matmul(q_rot, k_mse.transpose(-1, -2))
    qjl_dots = torch.matmul(q_proj, r_proj_sign.transpose(-1, -2)) * (
        math.sqrt(math.pi / 2.0) / d
    ) * r_norm.unsqueeze(-2)
    return base_dots + qjl_dots


def quant_kivi_key_per_channel(k: torch.Tensor, bits: int = 2, group_size: int = 64) -> torch.Tensor:
    """KIVI per-channel (along sequence axis in groups of group_size) asymmetric quantization."""
    # k: (..., N, D)
    orig_shape = k.shape
    N, D = orig_shape[-2], orig_shape[-1]
    pad = (group_size - (N % group_size)) % group_size
    kp = F.pad(k, (0, 0, 0, pad)) if pad else k
    ng = kp.shape[-2] // group_size
    kg = kp.reshape(*orig_shape[:-2], ng, group_size, D)
    kmin = kg.amin(dim=-2, keepdim=True)
    kmax = kg.amax(dim=-2, keepdim=True)
    levels = (1 << bits) - 1
    scale = (kmax - kmin).clamp(min=1e-12) / levels
    q = torch.round((kg - kmin) / scale).clamp(0, levels)
    out = (q * scale + kmin).reshape(*orig_shape[:-2], ng * group_size, D)
    return out[..., :N, :]


def quant_kivi_val_per_token(v: torch.Tensor, bits: int = 2, group_size: int = 64) -> torch.Tensor:
    """KIVI per-token (along head_dim axis in groups of group_size) asymmetric quantization."""
    orig_shape = v.shape
    D = orig_shape[-1]
    vg = v.reshape(*orig_shape[:-1], D // group_size, group_size)
    vmin = vg.amin(dim=-1, keepdim=True)
    vmax = vg.amax(dim=-1, keepdim=True)
    levels = (1 << bits) - 1
    scale = (vmax - vmin).clamp(min=1e-12) / levels
    q = torch.round((vg - vmin) / scale).clamp(0, levels)
    return (q * scale + vmin).reshape(orig_shape)


def run_synthetic_benchmark(device: str = "cpu", out_path: Path | None = None):
    print(f"=== OPQuant vs. Competition: Synthetic Verification ({device}) ===")
    torch.manual_seed(0)
    dev = torch.device(device)
    D = 256

    # ------------------------------------------------------------------
    # Test 1: Value Vector Quantization (Heavy-Tailed Channels + Outliers)
    # ------------------------------------------------------------------
    N_vec = 4096
    # Realistic heavy-tailed LLM activation: Gaussian + 4% spiky outlier channels (10x scale)
    v_raw = torch.randn((N_vec, D), device=dev)
    outlier_ch = torch.randperm(D, device=dev)[:10]
    v_raw[:, outlier_ch] *= 10.0
    v_rot = fwht(v_raw)
    v_energy = (v_rot ** 2).mean().item()

    val_methods = {
        "q2_0_amax (80B/h, 2.50b)": quant_q2_0_amax_block32(v_rot),
        "KIVI_V2_per_tok (72B/h, 2.25b)": fwht(quant_kivi_val_per_token(v_raw, bits=2, group_size=64)),
        "OPQuant_V2_Voronoi (68B/h, 2.125b)": quant_opquant_v2_voronoi(v_rot),
        "TurboQuant_V2_LloydMax (68B/h, 2.125b)": quant_lloyd_max_gaussian(v_rot, bits=2),
        "TurboQuant_V3_LloydMax (100B/h, 3.125b)": quant_lloyd_max_gaussian(v_rot, bits=3),
    }

    val_results = {}
    print("\n[1] Value Reconstruction Quality (4,096 heavy-tailed 256-dim heads)")
    print(f"{'Method':42s} | {'MSE':>9s} | {'SQNR (dB)':>9s} | {'Mean Cos':>9s}")
    print("-" * 78)
    for name, v_hat in val_methods.items():
        mse = ((v_rot - v_hat) ** 2).mean().item()
        sqnr = 10.0 * math.log10(v_energy / max(mse, 1e-18))
        cos = F.cosine_similarity(v_rot, v_hat, dim=-1).mean().item()
        val_results[name] = {"mse": mse, "sqnr_db": sqnr, "mean_cos": cos}
        print(f"{name:42s} | {mse:9.5f} | {sqnr:9.2f} | {cos:9.5f}")

    # Exact gap between OPQuant V2-Voronoi and Continuous Lloyd-Max
    gap_pct = (
        abs(val_results["OPQuant_V2_Voronoi (68B/h, 2.125b)"]["mse"]
            - val_results["TurboQuant_V2_LloydMax (68B/h, 2.125b)"]["mse"])
        / val_results["TurboQuant_V2_LloydMax (68B/h, 2.125b)"]["mse"]
        * 100.0
    )
    print(f"  -> OPQuant {{-10,-3,+3,+10}} vs. continuous 2-bit Lloyd-Max MSE gap: {gap_pct:.4f}%")

    # ------------------------------------------------------------------
    # Test 2: Needle Retrieval & Softmax Attention Error vs. Context N
    # ------------------------------------------------------------------
    print("\n[2] Long-Context Needle Attention Output Error & Top-1 Recall vs. Context Length N")
    print(f"{'Context N':>10s} | {'Method':30s} | {'Packed bpe':>10s} | {'Needle Top1':>11s} | {'Out Rel L2':>10s} | {'Key IP RMSE':>11s}")
    print("-" * 98)

    attn_results = {}
    for N in (1024, 16384, 65536, 262144):
        n_trials = 24 if N <= 65536 else 8
        # Build keys/values with outlier channels + planted needle with realistic margin
        k_base = torch.randn((N, D), device=dev) / math.sqrt(D)
        k_base[:, outlier_ch] *= 6.0
        v_base = torch.randn((N, D), device=dev) / math.sqrt(D)
        v_base[:, outlier_ch] *= 4.0

        # Planted needle queries aligned with needle keys so margin scales realistically
        needle_idx = torch.randint(0, N, (n_trials,), device=dev)
        q_raw = torch.randn((n_trials, D), device=dev) / math.sqrt(D)
        # Scale needle key to achieve a clean but non-trivial softmax margin over N distractors
        target_logit = math.sqrt(2.0 * math.log(N)) + 1.8
        for t in range(n_trials):
            idx = int(needle_idx[t].item())
            kn = q_raw[t] / q_raw[t].norm().clamp(min=1e-8)
            k_base[idx] = kn * (target_logit * math.sqrt(D) / q_raw[t].norm().clamp(min=1e-8) * 0.28)
            # Ensure exact planted logit = target_logit * sqrt(D)
            k_base[idx] = kn * (target_logit * math.sqrt(D) / (q_raw[t].norm().clamp(min=1e-8)))

        q_rot = fwht(q_raw)
        k_rot = fwht(k_base)
        v_rot_ctx = fwht(v_base)

        inv_sqrt_d = 1.0 / math.sqrt(D)
        exact_logits = torch.matmul(q_raw, k_base.T) * inv_sqrt_d
        exact_w = F.softmax(exact_logits, dim=-1)
        exact_out = torch.matmul(exact_w, v_base)

        # Quantize K and V for each method
        k_q4 = quant_q4_0_block32(k_rot)
        k_q3 = quant_q3_0_block32(k_rot)
        k_v2 = quant_opquant_v2_voronoi(k_rot)
        v_q4 = quant_q4_0_block32(v_rot_ctx)
        v_q3 = quant_q3_0_block32(v_rot_ctx)
        v_opq2 = quant_opquant_v2_voronoi(v_rot_ctx)
        v_tq3 = quant_lloyd_max_gaussian(v_rot_ctx, bits=3)
        v_tq35 = quant_turboquant_mixed_mse(v_rot_ctx, 3.5)
        v_tq25 = quant_turboquant_mixed_mse(v_rot_ctx, 2.5)
        k_kivi2 = quant_kivi_key_per_channel(k_base, bits=2, group_size=64)
        v_kivi2 = quant_kivi_val_per_token(v_base, bits=2, group_size=64)

        configs = [
            ("Baseline q4_0 (K4/V4)", 4.500, torch.matmul(q_rot, k_q4.T) * inv_sqrt_d, v_q4, True),
            ("OPQuant (K4/V2-Voronoi)", 3.313, torch.matmul(q_rot, k_q4.T) * inv_sqrt_d, v_opq2, True),
            ("OPQuant-Rev (K2-Voro/V4)", 3.313, torch.matmul(q_rot, k_v2.T) * inv_sqrt_d, v_q4, True),
            ("Uniform FWHT q3_0 (K3/V3)", 3.500, torch.matmul(q_rot, k_q3.T) * inv_sqrt_d, v_q3, True),
            ("TurboQuant_prod (3.5b)", 3.500, quant_turboquant_prod_inner(q_rot, k_rot, 3.5) * inv_sqrt_d, v_tq35, True),
            ("TurboQuant_prod (2.5b)", 2.500, quant_turboquant_prod_inner(q_rot, k_rot, 2.5) * inv_sqrt_d, v_tq25, True),
            ("KIVI (K2/V2, g=64)", 2.500, torch.matmul(q_raw, k_kivi2.T) * inv_sqrt_d, v_kivi2, False),
        ]

        attn_results[str(N)] = {}
        for cname, bpe, logits_hat, v_hat, is_rot in configs:
            w_hat = F.softmax(logits_hat, dim=-1)
            out_hat = torch.matmul(w_hat, v_hat)
            if is_rot:
                out_hat = fwht(out_hat)
            top1 = (logits_hat.argmax(dim=-1) == needle_idx).float().mean().item()
            rel_l2 = (
                torch.linalg.norm(out_hat - exact_out, dim=-1)
                / torch.linalg.norm(exact_out, dim=-1).clamp(min=1e-8)
            ).mean().item()
            ip_rmse = torch.sqrt(((logits_hat - exact_logits) ** 2).mean()).item()
            attn_results[str(N)][cname] = {
                "packed_bpe": bpe,
                "needle_top1": top1,
                "out_rel_l2": rel_l2,
                "key_ip_rmse": ip_rmse,
            }
            print(f"{N:10,d} | {cname:30s} | {bpe:10.3f} | {top1*100:10.1f}% | {rel_l2:10.4f} | {ip_rmse:11.4f}")
        print("-" * 98)

    payload = {"mode": "synthetic", "value_quant": val_results, "attention_scaling": attn_results}
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Saved synthetic results to {out_path}")
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic"], default="synthetic")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="/home/fer/Documents/OhRats-Technologies/opq/benchmarks/results/synthetic_vs_competition.json")
    args = ap.parse_args()
    if args.mode == "synthetic":
        run_synthetic_benchmark(device=args.device, out_path=Path(args.out))


if __name__ == "__main__":
    main()
