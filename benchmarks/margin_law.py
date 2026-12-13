#!/usr/bin/env python3
"""Margin scaling law for per-row Q8 indexer selection (Qwen4-35B-A3B QSA geometry).

Geometry (fixed by task): indexer block = 4 tokens, pooled key dim D = 128,
H = 4 indexer query heads, selection budget 2048 cells = 512 blocks per query.
At context length N tokens there are M = N/4 blocks per layer.

Model (ASSUMPTION, order-of-magnitude only; see RESULTS.md):
  fix a query; block scores S_1..S_M are iid with variance sigma^2.
  Per head a_h = <q_h, y> is a sum of D=128 weakly dependent terms, so by CLT
  a_h ~ N(0, tau^2), tau^2 = D * sigma_q^2 * sigma_y^2, and the block score
  S = sum_h relu(a_h).  We approximate the *spacing* near the selection
  boundary with a Gaussian density of the same variance:
      E[gap] ~= sigma / (M * phi(z_p)),   p = 512/M (upper-tail prob.),
      z_p = Phi^{-1}(1-p),  phi = standard normal pdf.
  (General density form: E[gap] ~= 1/(M f(t_p)), t_p the (1-p) quantile.)

Q8 error scales (isotropic unit-variance coordinates, sigma_q = sigma_y = 1):
  * proved worst case (OPQ.SpectralWaterFilling.idx_q8_score_error_bound):
        eps_wc = (s/2) * sum_{h,d} |q_hd|,  s = ||y||_inf / 127.
  * typical: rounding error ~ U(-s/2, s/2) per coordinate, measured by
    Monte Carlo on the exact sum-of-ReLU score.

numpy only, CPU.  Prints a markdown table and MC validation numbers.
"""
import math

import numpy as np

BLOCK_TOKENS = 4
K_BLOCKS = 512            # 2048 cells / 4 tokens per block
D = 128                   # pooled key dim
H = 4                     # indexer query heads
SQRT_2PI = math.sqrt(2.0 * math.pi)


def phi(z: float) -> float:
    return math.exp(-0.5 * z * z) / SQRT_2PI


def Phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def inv_Phi(p: float) -> float:
    """Inverse standard-normal CDF by bisection (p in (0,1))."""
    lo, hi = -12.0, 12.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if Phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gap_over_sigma(M: float) -> float:
    """E[s_(512) - s_(513)] / sigma for M blocks (Gaussian density approx)."""
    p = K_BLOCKS / M
    z = inv_Phi(1.0 - p)
    return 1.0 / (M * phi(z))


def sigma_score_analytic() -> float:
    """sd of S = sum_h relu(a_h), a_h ~ N(0, D), H heads, unit variances."""
    tau2 = float(D)  # sigma_q = sigma_y = 1
    var_relu = tau2 * (0.5 - 1.0 / (2.0 * math.pi))
    return math.sqrt(H * var_relu)


def crossover_M(target_eps_over_sigma: float) -> float:
    """M* where E[gap]/sigma = 2 * eps/sigma.  gap(M) strictly decreasing in M
    for M > 512 (M*phi(z) = 512 * phi(z)/p, Mills hazard increasing in z)."""
    target_gap = 2.0 * target_eps_over_sigma
    lo, hi = K_BLOCKS + 1e-9, 1e9
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if gap_over_sigma(mid) > target_gap:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mc_eps_scales(seed: int = 12345, trials: int = 40000):
    """Typical and worst-case Q8 score perturbation, in units of sigma_S."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((H, D))
    y = rng.standard_normal((trials, D))
    a = y @ q.T                                   # (trials, H) pre-ReLU scores
    s_row = np.max(np.abs(y), axis=1) / 127.0     # per-row Q8 scale
    y_hat = np.round(y / s_row[:, None]) * s_row[:, None]
    e = y - y_hat
    delta = e @ q.T                               # per-head perturbation
    dS = np.maximum(a + delta, 0.0).sum(axis=1) - np.maximum(a, 0.0).sum(axis=1)
    sig = sigma_score_analytic()
    eps_wc_rows = 0.5 * s_row * np.abs(q).sum()   # proved bound, per row
    return {
        "sigma_S": sig,
        "eps_typ_rms_over_sigma": float(np.sqrt(np.mean(dS**2)) / sig),
        "eps_typ_p99_over_sigma": float(np.quantile(np.abs(dS), 0.99) / sig),
        "eps_wc_mean_over_sigma": float(np.mean(eps_wc_rows) / sig),
        "eps_wc_p999_over_sigma": float(np.quantile(eps_wc_rows, 0.999) / sig),
        "c_inf_mean": float(np.mean(np.max(np.abs(y), axis=1))),
    }


def mc_empirical_gaps(seed: int = 777):
    """Validate the gap formula on the true sum-of-ReLU score distribution."""
    rng = np.random.default_rng(seed)
    out = {}
    for M, trials in [(2048, 40), (32768, 12), (131072, 4)]:
        gaps, sigs = [], []
        for _ in range(trials):
            q = rng.standard_normal((H, D))
            y = rng.standard_normal((M, D))
            S = np.maximum(y @ q.T, 0.0).sum(axis=1)
            Ss = np.sort(S)[::-1]
            gaps.append(Ss[K_BLOCKS - 1] - Ss[K_BLOCKS])  # s_512 - s_513 (1-indexed)
            sigs.append(float(np.std(S)))
        p = K_BLOCKS / M
        z = inv_Phi(1.0 - p)
        analytic = float(np.mean(sigs)) / (M * phi(z))
        out[M] = {
            "emp_gap": float(np.mean(gaps)),
            "emp_gap_se": float(np.std(gaps) / math.sqrt(trials)),
            "analytic_gap": analytic,
            "sigma_emp": float(np.mean(sigs)),
        }
    return out


def main():
    eps = mc_eps_scales()
    sig = eps["sigma_S"]
    r_typ = eps["eps_typ_rms_over_sigma"]
    r_wc = eps["eps_wc_mean_over_sigma"]
    print("=== Q8 perturbation scales (isotropic Gaussian coordinates, D=128, H=4) ===")
    print(f"sigma_S (analytic, sum-of-ReLU)      = {sig:.4f}  (sigma_q=sigma_y=1)")
    print(f"E||y||_inf / sigma_y (MC, D=128)     = {eps['c_inf_mean']:.3f}")
    print(f"eps_typ RMS  / sigma_S (MC)          = {r_typ:.5f}")
    print(f"eps_typ p99  / sigma_S (MC)          = {eps['eps_typ_p99_over_sigma']:.5f}")
    print(f"eps_wc mean  / sigma_S (proved bd)   = {r_wc:.5f}")
    print(f"eps_wc p99.9 / sigma_S (proved bd)   = {eps['eps_wc_p999_over_sigma']:.5f}")
    print(f"max-over-M-blocks factor sqrt(2 ln M) at M=262144: "
          f"{math.sqrt(2*math.log(262144)):.2f}  -> eps_max,typ/sigma ~ "
          f"{r_typ*math.sqrt(2*math.log(262144)):.4f}")
    print()
    print("=== Boundary gap law: E[gap]/sigma = 1/(M phi(z_p)), p=512/M ===")
    print("| N tokens | M blocks | p=512/M | z_p | phi(z_p) | gap/sigma | "
          "req eps/sigma=gap/2sigma | gap/(2 eps_typ) | E[swaps]~eps_typ/gap | "
          "P(gap>2eps_typ)~exp(-2eps_typ/gap) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for N in [8192, 32768, 131072, 262144, 1048576]:
        M = N // BLOCK_TOKENS
        p = K_BLOCKS / M
        z = inv_Phi(1.0 - p)
        ph = phi(z)
        g = 1.0 / (M * ph)
        ratio = g / (2.0 * r_typ)
        swaps = r_typ / g
        ppass = math.exp(-2.0 * r_typ / g) if 2.0 * r_typ / g < 700 else 0.0
        print(f"| {N} | {M} | {p:.6f} | {z:.3f} | {ph:.6f} | {g:.6f} | "
              f"{g/2:.6f} | {ratio:.4f} | {swaps:.2f} | {ppass:.3e} |")
    print()
    print("Per-cell note: token-level budget 2048/N gives the same p and z; with "
          "equal sigma the cell spacing is gap_block/4. Operative selection is "
          "blockwise, so the block gap above governs.")
    print()
    print("=== Crossover M* where E[gap] = 2 eps (margin condition on average) ===")
    for name, r in [("typical RMS eps", r_typ),
                    ("typical p99 eps", eps["eps_typ_p99_over_sigma"]),
                    ("worst-case proved eps (mean row)", r_wc)]:
        Mstar = crossover_M(r)
        print(f"{name}: eps/sigma={r:.5f} -> M*={Mstar:.1f} blocks "
              f"(N*={4*Mstar:.0f} tokens, budget fraction 512/M*={512/Mstar:.3f})")
    print()
    print("=== MC validation on true sum-of-ReLU scores (empirical vs Gaussian-density formula) ===")
    val = mc_empirical_gaps()
    for M, v in val.items():
        print(f"M={M}: emp gap={v['emp_gap']:.5f} +- {v['emp_gap_se']:.5f} | "
              f"analytic={v['analytic_gap']:.5f} | sigma_emp={v['sigma_emp']:.3f} | "
              f"emp/analytic={v['emp_gap']/v['analytic_gap']:.3f}")
    print()
    print("=== Shortfalls at N=1M (required eps/sigma = gap/(2 sigma)) ===")
    g1m = gap_over_sigma(262144)
    print(f"required eps/sigma            = {g1m/2:.6f}")
    print(f"typical RMS shortfall factor  = {r_typ/(g1m/2):.1f}x")
    print(f"worst-case bound shortfall    = {r_wc/(g1m/2):.1f}x")


if __name__ == "__main__":
    main()
