# Optimal shrinkage exponent for Fisher water-filling under noisy sensitivities

Worktree `opq-shrinkage` (branch snapshot without `shrinkage_regret_bound`:
verified absent in this worktree's `OPQ/SpectralWaterFilling.lean`; that theorem
exists only in the main checkout, added after branching). No GPU, no benchmarks,
no commits. Lean file: `OPQ/Shrinkage.lean` (namespace `OPQ.Shrinkage`).

## Verdict up front

**Dead end as a breakthrough; keep as a proved robustness corollary.**
The optimal exponent is classical Wiener shrinkage in the log-sensitivity domain,
with an exact transcendental refinement from the cosh distortion law. The refinement
changes `p*` by only ~1–4% (relative) over the quadratic rule in the tested range,
and the gain over `p = 1` is negligible unless the sensitivity estimates are very
noisy (RMS log2 error comparable to the signal spread). The existing flat-basin
cosh law already bounds the damage second-order; shrinkage only recovers part of
that small penalty and can never beat the oracle. Details and numbers below.

## 1. Model

- True log2-sensitivities `x_l`, centred signal `u_l = x_l - xbar`, `sum_l u_l = 0`,
  `gamma_l = G * 2^{u_l}` with `G = 2^{xbar}` the geometric mean.
- Estimates `xhat_l = x_l + eta_l`, finite-support noise `eta_l = eps * s_l`,
  `s_l = +/-1`, uniform over all `2^L` sign patterns. Centred noise
  `v_l = eta_l - etabar = eps * (s_l - (sum_j s_j)/L)`.
- Shrunk allocation (continuous rates, exact budget renormalization by centring):
  `b_l(p) = bbar + (p/2) * (xhat_l - xhatbar)`. Oracle is `p = 1` on true `x`.
- High-rate distortion `gamma_l * 4^{-b_l}`. Per-coordinate ratio to oracle
  (`G * 4^{-bbar}`) is `2^{(1-p) u_l - p v_l}`.

Signal variance: `sigma^2 = (1/L) sum_l u_l^2` (`signalVar` in Lean).
Centred-noise variance: `tau^2 := E[v_l^2] = eps^2 (1 - 1/L)`
(since `E[(s_l - sbar)^2] = 1 - 2/L + 1/L`; formalized as
`sum_centredNoise_sq` / `centredNoise_sq_average` via a sign-flip involution).

## 2. Exact expected distortion ratio (closed form in cosh)

Averaging `R(p,sigma) = (1/L) sum_l 2^{(1-p)u_l - p v_l}` over the uniform cube:

  `E[2^{-p v_l}] = cosh(a(1-1/L)) * cosh(a/L)^{L-1}`,  `a = p*eps*ln 2`.

Proof: `-p ln2 * v_l = sum_j c_j s_j` with `c_l = -a(1-1/L)`, `c_{j!=l} = a/L`;
the expectation of `exp(sum_j c_j s_j)` factorizes over independent signs, and each
binary average is `(e^{c}+e^{-c})/2 = cosh c`. Hence, with
`A(t) = (1/L) sum_l 2^{t u_l}`:

  **`Rbar(p) := E[R(p)] = cosh(p*eps*ln2*(1-1/L)) * cosh(p*eps*ln2/L)^{L-1} * A(1-p)`**

Special cases: `Rbar(1) = cosh(eps*ln2*(1-1/L)) * cosh(eps*ln2/L)^{L-1} >= 1`
(the `p=1` noise penalty, `A(0)=1`); `Rbar(0) = A(1)` (uniform allocation, the
AM/GM penalty); `eps = 0` gives `Rbar(p) = A(1-p)`, minimized at `p = 1` with
value `1` for centred `u`. For `L = 2`, `u = (+d,-d)` (`sigma^2 = d^2`):

  `Rbar(p) = cosh((1-p) * d * ln 2) * cosh(p*eps*ln2/2)^2`.

Brute-force check (plain Python enumeration, `L=3`, `u=(1,0,-1)`, `eps=0.7`):
factorized formula matches the `2^3`-pattern enumeration to machine precision
(max diff `2.2e-16` over `p in {0,0.3,0.5,0.8,1}`).

## 3. Convexity and the exact minimizer

`Rbar(p)` is a positive constant times a finite sum of exponentials of affine
functions of `p` (pattern representation), hence convex in `p`; strictly convex
whenever some slope `ln2 * (-u_l - v_l(sigma))` is nonzero. (Lean:
`convexOn_expectedRatioPatterns`, `strictConvexOn_expectedRatioPatterns_of_slope_ne_zero`.)

First-order condition (general `L`, analytic derivation; fully formalized for `L=2`):

  `eps(1-1/L) tanh(p*eps*ln2*(1-1/L)) + eps((L-1)/L) tanh(p*eps*ln2/L) = M(p)`,

where `M(p) = [sum_l u_l 2^{(1-p)u_l}] / [sum_l 2^{(1-p)u_l}]` is the tilted mean.
Uniqueness: the left side is strictly increasing in `p` (for `eps>0`, `L>1`), and
`M(p)` is decreasing (`M'(p) = -ln2 * tilted variance <= 0`). Endpoints:
derivative at `p=0` is `-ln2 * M(1) < 0` when `sigma>0` (because
`M(1) ∝ sum_l u_l (2^{u_l}-1) > 0` for centred nonzero `u`), and at `p=1` it is
the positive noise derivative (since `M(0)=0`). So there is a unique interior
minimizer `p* in (0,1)` for `eps>0`, `sigma>0`. For `L=2` this is
`eps * tanh(p* eps ln2/2) = d * tanh((1-p*) d ln2)`.

**The exact `p*` is not `sigma^2/(sigma^2+eps^2)`.** That ratio is the minimizer
of the second-order surrogate (next section). Claiming it as the exact minimizer
of the exponential distortion objective would be false; the exact `p*` solves the
transcendental equation above.

## 4. Second-order (Wiener) law

Expanding `log cosh t = t^2/2 + O(t^4)` and `log A(1-p)` to second order:

  `log Rbar(p) = (ln2)^2/2 * [ (1-p)^2 sigma^2 + p^2 eps^2 (1-1/L) ] + O(4th order)`.

The quadratic surrogate `Q(p) = (1-p)^2 sigma^2 + p^2 tau^2`,
`tau^2 = eps^2 (1-1/L)`, is minimized exactly at

  **`p*_quad = sigma^2 / (sigma^2 + eps^2 (1-1/L))`**        (large `L`: `sigma^2/(sigma^2+eps^2)`)

by completing the square (Lean: `quadObjective_eq_complete_square`,
`wiener_minimizes_quad`, `quadObjective_eq_wiener_iff`,
`quadShrinkage_minimizes`, `quadShrinkage_signalVar_minimizes`).
Limits: `eps = 0 => p* = 1` (for `sigma>0`); `eps -> inf => p* -> 0`
(`p*_quad ~ sigma^2/(eps^2 (1-1/L))`); `sigma = 0 => p* = 0`. `p*` is antitone in
`eps` (Lean: `wiener_antitone_tau`, `quadShrinkage_antitone_eps`; exact-objective
antitonicity for `L=2`: `fin2_root_antitone_eps`). Note: `wienerShrinkage` in Lean
is `s/(s+tau)` with `tau` the variance itself (`tau = eps^2 (1-1/L)`), so the
denominator is `sigma^2 + eps^2 (1-1/L)`, no extra square.

Exact-objective limits in Lean (`L=2`): `eps=0` gives the unique minimizer `p=1`
(`fin2_eps_zero_unique_minimizer`; general `L`: `expectedRatioPatterns_eps_zero_min`),
and roots satisfy `p < delta` whenever `eps >= 1` and
`|d| < eps * tanh(delta * ln2/2)`, i.e. `p*(eps) -> 0`
(`fin2_root_lt_of_large_eps`).

## 5. Numerics (computed with plain Python `math`, bisection on the FOC)

Exact `L=2` objective `F(p) = cosh((1-p)d ln2) cosh(p eps ln2/2)^2`, `d = sigma`:

| d | eps | exact p* | quad p* | F(p*) | F(1) | gain F(1)/F(p*)-1 |
|---|-----|----------|---------|-------|------|-------------------|
| 0.5 | 0.5 | 0.6667 | 0.6667 | 1.0202 | 1.0303 | 1.0% |
| 0.5 | 1.0 | 0.3304 | 0.3333 | 1.0406 | 1.1250 | 8.1% |
| 1.0 | 0.5 | 0.8895 | 0.8889 | 1.0270 | 1.0303 | 0.33% |
| 1.0 | 1.0 | 0.6667 | 0.6667 | 1.0826 | 1.1250 | 3.9% |
| 1.0 | 2.0 | 0.3215 | 0.3333 | 1.1688 | 1.5625 | 33.7% |
| 2.0 | 1.0 | 0.8912 | 0.8889 | 1.1110 | 1.1250 | 1.3% |
| 2.0 | 3.0 | 0.4441 | 0.4706 | 1.6121 | 2.5312 | 57.0% |

(When `eps = d`, both rules give exactly `2/3`.) Note `F(p_quad)` equals `F(p*)`
to 4 decimal places in most rows: the *value* is flat around `p*`, so the exact
transcendental correction buys almost nothing over the quadratic rule.

`p* = 0.5` condition. Quadratic: `eps = sigma / sqrt(1-1/L)`, i.e.
`eps/sigma = 1.4142 (L=2), 1.1547 (L=4), 1.0690 (L=8), 1.0160 (L=32), -> 1 (large L)`.
Exact `L=2`: solve `eps*tanh(eps*ln2/4) = d*tanh(d*ln2/2)`:

| d=sigma | 0.25 | 0.5 | 1.0 | 1.5 | 2.0 |
|---------|------|-----|-----|-----|-----|
| eps (exact p*=0.5) | 0.3533 | 0.7053 | 1.4004 | 2.0763 | 2.7263 |
| eps (quad p*=0.5) | 0.3536 | 0.7071 | 1.4142 | 2.1213 | 2.8284 |

Exact eps is 0.1% (d=0.25) to 3.6% (d=2) below the quadratic prediction at p*=0.5.

Realistic-accuracy check: `d=1`, `eps=0.03` bits (gamma within ~2%, rho~1.021):
`p* = 0.99955`, gain over `p=1` is `4.9e-6` relative. At `eps=0.1`: gain `6.0e-4`.

## 6. What is proved in Lean (`OPQ/Shrinkage.lean`, 1063 lines)

Verify: `export PATH="$HOME/.elan/bin:$PATH"; lake env lean OPQ/Shrinkage.lean`
(exit 0, no errors/warnings; no `sorry` token in file; `#print axioms` on the main
theorems gives exactly `[propext, Classical.choice, Quot.sound]`).

- `expectedRatioPatterns_eq_expectedRatio` — general-`L` exact factorization over
  all `2^L` patterns: pattern average = `noiseFactor * signalFactor(1-p)`
  (via `noise_sum_eq`, `Fintype.prod_sum`).
- `convexOn_expectedRatioPatterns`,
  `strictConvexOn_expectedRatioPatterns_of_slope_ne_zero` — convexity/strictness
  via `convexOn_exp_affine` / `strictConvexOn_exp_affine` and finite sums.
- `expectedRatio_fin2`, `expectedRatioPatterns_fin2` — L=2 closed form.
- `hasDerivAt_fin2Ratio` — derivative law `F'(p) = F(p) * ln2 * fin2LogDerivDiv`.
- `existsUnique_fin2_minimizer` — unique interior global minimizer `p* in (0,1)`
  for `d != 0`, `eps > 0`, with the tanh first-order equation (IVT + strict
  monotonicity of the divided log-derivative + convexity slope lemmas).
- `existsUnique_fin2_expectedRatioPatterns_minimizer` — same stated directly for
  the pattern expectation (Fermat for uniqueness transfer).
- `fin2_root_antitone_eps` — exact `p*` antitone in `eps` (L=2).
- `fin2_eps_zero_unique_minimizer`, `expectedRatioPatterns_eps_zero_min` —
  `eps=0 => p*=1` (unique for L=2; global for general L, centred signal);
  `signalFactor_ge_one_of_sum_zero` (Jensen) underneath.
- `fin2_root_lt_of_large_eps` — `p*(eps) -> 0` bound as `eps` grows.
- Quadratic/Wiener: `quadObjective_eq_complete_square`, `wiener_minimizes_quad`,
  `quadObjective_eq_wiener_iff`, `wiener_mem_Icc`, `wiener_eq_one_of_tau_zero`,
  `wiener_eq_zero_of_s_zero`, `wiener_antitone_tau`, `wiener_small_of_large_tau`,
  `wiener_eq_half_iff`, `quadShrinkage_eq_half_iff`,
  `quadShrinkage_antitone_eps`, `quadShrinkage_at_eps_zero`,
  `quadShrinkage_minimizes`, `quadShrinkage_signalVar_minimizes`,
  `quadShrinkage_signalVar_eq_half_iff`.
- Second moment: `sum_centredNoise_sq`, `centredNoise_sq_average`
  (`E[v_l^2] = eps^2 (1-1/L)` over the cube, via `flipAtEquiv` involution).
- Supporting: `noiseFactor_one_le`, `expectedRatio_at_one`,
  `noiseFactor_at_one_mono_eps`, `tanh_strictMono` (proved via derivative),
  `signal_term_strictAnti`, `one_sub_inv_nat_nonneg`, `signalVar_nonneg`.

Context vs main checkout: `shrinkage_regret_bound` there bounds the same shrunk
distortion by `(1-p) K_iso(gamma) + p K_iso(1/rho)` times oracle — linear in `p`,
and its docstring explicitly says worst-case analysis cannot justify an interior
exponent without an estimator-variance model. The finite-support noise model here
supplies exactly that missing model and yields an exact expectation, not a bound.

## 7. What remains open (exact obstructions)

1. **General-`L` exact minimizer in Lean.** The analytic proof (§3) is complete,
   and `L=2` is fully formalized. The missing formal step for general `L` is
   monotonicity of the tilted mean `M(p)` (equivalently the covariance identity
   `M'(p) = -ln2 * Var_tilt(u)`), or the pattern-derivative endpoint signs via a
   global sign-flip involution on `(Fin L -> Bool)`. Neither is formalized;
   existence of a minimizer on `[0,1]` alone would also need an interiority argument.
2. **Taylor identification in Lean.** The Wiener rule is proved as the exact
   minimizer of the quadratic surrogate and the centred-noise second moment
   `E[v_l^2] = eps^2 (1-1/L)` is formalized (`sum_centredNoise_sq`); the
   `O(4th order)` identification `log Rbar = (ln2)^2/2 * Q + O(.)` itself is
   an analytic derivation (§4), not a Lean lemma.
3. **Heteroscedasticity.** One global `p` assumes a single `eps`. Per-coordinate
   noise `eps_l` would give per-coordinate Wiener exponents
   `sigma_l^2/(sigma_l^2+eps_l^2)` only under a random-signal model; for fixed
   signal the exact objective couples coordinates through the budget constraint.
   Not formalized.
4. **Integer/KKT allocations.** Real allocations are snapped (`13/12` mixed-radix
   law) and clipped at `0` (`max(0, .)` water-filling). Shrinkage interacts with
   both; not modeled here.
5. **Estimating `eps` and `sigma^2` from data.** From `xhat` alone only the sum
   `sigma^2 + eps^2(1-1/L)` (observed variance) is identified. Using `p*_quad`
   requires an independent estimate of `eps` (e.g. split-half probes). No
   estimator is proved or benchmarked here (benchmarks were out of scope).

## 8. Verdict: breakthrough or dead end?

Dead end as a breakthrough, for three independent reasons:

1. **It is Wiener shrinkage, 60+ years old.** In the log domain the problem is
   "estimate centred signal `u` from `u+v`, then allocate"; the optimal linear
   rule `sigma^2/(sigma^2+tau^2)` is the classical signal-to-noise shrinkage.
   The cosh law only adds a transcendental correction that moves `p*` by
   ~0.1–4% and the objective value by <0.1% in the tested range (§5).
2. **The flat basin already absorbed the loss.** The cosh perturbation law says
   sensitivity-estimation error costs only second-order distortion
   (`<1.061x` for a 2x gamma error). Shrinkage recovers a fraction of an already
   second-order penalty: at `eps = sigma` the gain is 0.3–4%; at realistic
   accuracy (`eps ~ 0.03` bits) it is ~1e-5 relative. Large gains in the table
   only occur when `eps >> sigma`, i.e. when the estimates are mostly noise —
   and there `F(p*)` is still well above 1, approaching the uniform-allocation
   penalty `A(1)`, not the oracle.
3. **It needs knowledge it cannot get from the estimates themselves.**
   `p*` depends on the signal/noise variance split, which is not identified from
   `xhat` alone (§7.5). Without a separate noise probe, the formula is not
   directly usable.

What it *is* good for: a one-line, proved robustification rule
(`p = sigma^2/(sigma^2 + eps^2(1-1/L))`, or the exact L=2 tanh root) for regimes
where gamma is estimated from few probes and `eps` is honestly comparable to the
cross-layer spread `sigma`. In that regime it prevents the noise factor
`cosh(eps ln2)` blow-up at `p=1` (e.g. `1.56x -> 1.17x` at `d=1, eps=2, L=2`).
Recommendation: cite it as a corollary of the cosh law + Wiener rule, do not
present it as a new mechanism, and do not spend GPU time on it unless a measured
`eps ~ sigma` regime is first demonstrated.

## 9. Remaining assumptions (all of them)

1. High-rate separable distortion `gamma_l * 4^{-b_l}`; continuous (unclipped,
   unsnapped) bit allocations; average budget fixed exactly by centring.
2. Noise `eta_l = +/-eps` i.i.d. across patterns/layers, independent of signal,
   homoscedastic (single `eps`), zero-mean by construction of the cube.
3. Signal `u` fixed (expectation over noise only); `u` centred (`sum u = 0`).
4. `sigma^2` and `eps^2` known constants for the closed-form `p*`.
5. No measurement of `eps`/`sigma` on real models in this work (out of scope).
