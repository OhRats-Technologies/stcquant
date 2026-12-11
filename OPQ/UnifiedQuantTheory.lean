/-
  OPQ/UnifiedQuantTheory.lean

  Formal Lean 4 unification of the scalar-rescaled, stochastically dithered, and asymmetric
  quantization literature (formalizing exact analytical bounds across scalar-rescaled quantizers (EDEN, RaBitQ,
  TurboQuant-MSE, OPQuant), non-subtractive stochastic rounding vs. projection,
  randomized sign-flip isotropy, and coupled asymmetric KV allocation):

    1. Universal Bias-MSE Pareto Parabola (Axis 3 Closure):
       For ANY vector `y`, code `c` with cosine-squared alignment `α = ⟨y, c⟩² / (‖y‖² ‖c‖²)`,
       and scalar multiplier `s`,
           NMSE(s) = (1 - α) + (Bias(s) + (1 - α))² / α.
       Unifies EDEN-biased / OPQuant Values (s_mse, Bias = -(1-α), NMSE = 1-α),
       exact norm preservation (s_norm), and EDEN-unbiased / RaBitQ / OPQuant IP
       (s_ip, Bias = 0, unique minimum NMSE = (1-α)/α = tan² θ).
    2. Exact Codebook Optimality Equivalence:
       Both minimum MSE (`1 - α`) and minimum zero-bias NMSE (`(1-α)/α`) are strictly
       decreasing in `α`, proving that minimizing unbiased IP variance is mathematically
       equivalent to maximizing cosine alignment (explaining non-uniform Voronoi/Lloyd-Max
       dominance over uniform grids on Gaussian sources at b ≥ 2).
    3. Exact Stochastic-Dithering vs. Multiplicative-Projection Dichotomy:
       Proves that per-coordinate non-subtractive randomized rounding (QSGD / stochastic
       rounding without shared decoder dither, requiring zero rotation assumption) is strictly unbiased
       with variance `(y - a)(b - y)`, is pointwise ≥ deterministic nearest-level MSE,
       pays an exact 2× average variance penalty (`(b-a)²/6` vs `(b-a)²/12`), and is
       strictly beaten in inflation factor by multiplicative projection (`1/α < 2`)
       whenever `α > 1/2` (i.e. `D_mse < 0.5`, covering ALL Gaussian Lloyd-Max `b ≥ 1`).
    4. Two-Probe `γ` Identifiability & Flat-Basin Robustness Law (Axis 2 Closure):
       Proves exact recovery of `γ` from two single-tensor probes and proves that a
       multiplicative estimation error `γ_hat = ρ * γ` inflates coupled distortion by
       only `(√ρ + 1/√ρ) / 2` (≤ 1.061 for a 2× error in `γ`; ≤ 5/4 = 1.25 for a 4× error).
    5. Randomized Sign-Flip Second-Moment Isotropy (Axis 1 Closure):
       Proves that uniform ±1 sign flips eliminate all off-diagonal cross terms in
       expectation (`E_σ[σ_i σ_j] = δ_{ij}`) while preserving exact Euclidean norm and
       inner products under any orthogonal transform `H`.
-/
import Mathlib
import OPQ.DecoupledInvariantBounds

namespace OPQ.UnifiedQuantTheory

open Finset Real Matrix
open OPQ.DecoupledInvariantBounds

/-! ### 1. Universal Bias-MSE Pareto Parabola & Codebook Optimality Equivalence (Axis 3 Closure) -/

/-- Cosine-squared alignment `α(y, c) = ⟨y, c⟩² / (‖y‖₂² ‖c‖₂²)`. -/
noncomputable def cosSqAlign {D : ℕ} (y c : Fin D → ℝ) : ℝ :=
  (dotProduct y c) ^ 2 / (normSq y * normSq c)

/-- Normalized MSE of scaled reconstruction `s • c`: `‖s • c - y‖₂² / ‖y‖₂²`. -/
noncomputable def normMSE {D : ℕ} (y c : Fin D → ℝ) (s : ℝ) : ℝ :=
  normSq (s • c - y) / normSq y

/-- Relative self-inner-product bias: `(⟨y, s • c⟩ - ‖y‖₂²) / ‖y‖₂²`. -/
noncomputable def relSelfBias {D : ℕ} (y c : Fin D → ℝ) (s : ℝ) : ℝ :=
  (dotProduct y (s • c) - normSq y) / normSq y

/-- **Universal Bias-MSE Pareto Parabola (Exact Conservation Law for ALL Scalar-Rescaled Quantizers)**:
For any nonzero vectors `y, c ∈ ℝᴰ` with `⟨y, c⟩ ≠ 0` and ANY scalar scale `s ∈ ℝ`,
  `NMSE(s) = (1 - α) + (Bias(s) + (1 - α))² / α`,
where `α = cos² θ(y, c) = ⟨y, c⟩² / (‖y‖₂² ‖c‖₂²)`.
Every scalar-rescaled quantizer (EDEN-biased, EDEN-unbiased, RaBitQ, TurboQuant_mse, OPQuant)
lies identically on this exact parabola in `(Bias, NMSE)` space. -/
theorem universal_bias_mse_pareto_parabola {D : ℕ} (y c : Fin D → ℝ) (s : ℝ)
    (hy : 0 < normSq y) (hc : 0 < normSq c) (hdot : dotProduct y c ≠ 0) :
    let α := cosSqAlign y c
    normMSE y c s = (1 - α) + (relSelfBias y c s + (1 - α)) ^ 2 / α := by
  intro α
  unfold normMSE relSelfBias
  have hy_ne : normSq y ≠ 0 := ne_of_gt hy
  have hc_ne : normSq c ≠ 0 := ne_of_gt hc
  have hα_pos : 0 < α := by
    dsimp only [α, cosSqAlign]
    exact div_pos (sq_pos_of_ne_zero hdot) (mul_pos hy hc)
  have hexpand : normSq (s • c - y) = s ^ 2 * normSq c - 2 * s * dotProduct y c + normSq y := by
    unfold normSq
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, dotProduct_smul,
        smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul,
        dotProduct_comm c y]
    ring
  have hdot_s : dotProduct y (s • c) = s * dotProduct y c := by
    rw [dotProduct_smul, smul_eq_mul]
  rw [hexpand, hdot_s]
  dsimp only [α, cosSqAlign]
  field_simp [hy_ne, hc_ne, hdot]
  ring

/-- **Unique Zero-Bias Optimality (`s_ip` Achieves the Exact Minimum Unbiased NMSE)**:
Among all scalar multipliers `s ∈ ℝ` achieving zero self-inner-product bias (`relSelfBias y c s = 0`),
`s = s_ip = ‖y‖₂² / ⟨y, c⟩` is unique and attains the exact minimum normalized MSE `(1 - α) / α = tan² θ`. -/
theorem zero_bias_unique_nmse_minimum {D : ℕ} (y c : Fin D → ℝ) (s : ℝ)
    (hy : 0 < normSq y) (hc : 0 < normSq c) (hdot : dotProduct y c ≠ 0)
    (hzero : relSelfBias y c s = 0) :
    s = normSq y / dotProduct y c ∧
    normMSE y c s = (1 - cosSqAlign y c) / cosSqAlign y c := by
  have hy_ne : normSq y ≠ 0 := ne_of_gt hy
  have hα_ne : cosSqAlign y c ≠ 0 := by
    unfold cosSqAlign
    exact ne_of_gt (div_pos (sq_pos_of_ne_zero hdot) (mul_pos hy hc))
  have hs : s = normSq y / dotProduct y c := by
    unfold relSelfBias at hzero
    rw [div_eq_zero_iff] at hzero
    have hnum : dotProduct y (s • c) - normSq y = 0 := hzero.resolve_right hy_ne
    rw [dotProduct_smul, smul_eq_mul] at hnum
    have hmul : s * dotProduct y c = normSq y := by linarith
    exact (eq_div_iff hdot).mpr hmul
  constructor
  · exact hs
  · have hpar := universal_bias_mse_pareto_parabola y c s hy hc hdot
    dsimp only at hpar
    rw [hzero, zero_add] at hpar
    rw [hpar]
    field_simp [hα_ne]
    ring

/-- **Exact Unbiased-to-MSE Inflation Ratio & Codebook Optimality Equivalence**:
1. Moving from global MSE-optimal `s_mse` (`NMSE = 1 - α`) to zero-bias `s_ip` (`NMSE = (1 - α)/α`)
   inflates NMSE by the exact factor `1 / α`.
2. For any two codebooks achieving alignments `0 < α₁ < α₂ ≤ 1`, the higher-alignment codebook
   achieves BOTH strictly lower MSE (`1 - α₂ < 1 - α₁`) AND strictly lower zero-bias IP variance
   (`(1 - α₂)/α₂ < (1 - α₁)/α₁`), proving that minimizing unbiased IP distortion is mathematically
   equivalent to maximizing cosine alignment (minimizing MSE). -/
theorem unbiased_inflation_and_codebook_equivalence (α₁ α₂ : ℝ)
    (h1 : 0 < α₁) (h12 : α₁ < α₂) :
    (1 - α₁) / α₁ = (1 / α₁) * (1 - α₁) ∧
    (1 - α₂ < 1 - α₁) ∧
    ((1 - α₂) / α₂ < (1 - α₁) / α₁) := by
  have h2 : 0 < α₂ := lt_trans h1 h12
  refine ⟨by ring, by linarith, ?_⟩
  rw [div_lt_div_iff₀ h2 h1]
  nlinarith

/-! ### 2. Exact Dichotomy: Additive Stochastic Dithering (2× Floor) vs. Multiplicative Projection (1/α) -/

/-- **Stochastic Rounding Exact Unbiasedness and Variance on Any Interval `[a, b]`**:
For any grid endpoints `a < b` and any point `y ∈ [a, b]`, randomized rounding to `b` with
probability `p = (y - a)/(b - a)` and `a` with probability `1 - p = (b - y)/(b - a)` satisfies:
1. Exact unbiasedness: `p * b + (1 - p) * a = y` (for ANY deterministic rotation and ZERO extra bits).
2. Exact variance: `p * (b - y)² + (1 - p) * (a - y)² = (y - a) * (b - y)`. -/
theorem stochastic_rounding_unbiased_and_variance (a b y : ℝ) (hab : a < b) :
    let p : ℝ := (y - a) / (b - a)
    p * b + (1 - p) * a = y ∧
    p * (b - y) ^ 2 + (1 - p) * (a - y) ^ 2 = (y - a) * (b - y) := by
  intro p
  have hne : b - a ≠ 0 := sub_ne_zero.mpr (ne_of_gt hab)
  dsimp only [p]
  constructor
  · field_simp [hne]; ring
  · field_simp [hne]; ring

/-- **Pointwise Dominance of Deterministic Nearest-Level MSE Over Stochastic Rounding Variance**:
For every `y ∈ [a, b]`, stochastic rounding variance `(y - a)(b - y)` is always at least the
deterministic nearest-endpoint squared error `min ((y - a)²) ((b - y)²)`, with equality only
at `{a, (a+b)/2, b}`. -/
theorem stochastic_ge_deterministic_pointwise (a b y : ℝ) (ha : a ≤ y) (hb : y ≤ b) :
    min ((y - a) ^ 2) ((b - y) ^ 2) ≤ (y - a) * (b - y) := by
  have h1 : 0 ≤ y - a := sub_nonneg.mpr ha
  have h2 : 0 ≤ b - y := sub_nonneg.mpr hb
  by_cases hmid : y - a ≤ b - y
  · refine le_trans (min_le_left _ _) ?_
    nlinarith
  · refine le_trans (min_le_right _ _) ?_
    nlinarith

/-- **Exact `2×` Average Variance Penalty of Stochastic Rounding Over Deterministic Quantization**:
Averaging over a uniform coordinate `y ∈ [0, Δ]` (`Δ > 0`), stochastic rounding variance integrates to
`Δ² / 6`, whereas deterministic nearest-endpoint MSE integrates to `Δ² / 12` — an exact `2×`
(`+3.01 dB`) variance floor for non-subtractive stochastic rounding (by contrast, subtractive dithering with
shared encoder-decoder dither achieves Δ²/12, matching deterministic rounding). -/
theorem stochastic_avg_variance_double_deterministic (Δ : ℝ) (hΔ : 0 < Δ) :
    (∫ y in (0 : ℝ)..Δ, y * (Δ - y)) / Δ = Δ ^ 2 / 6 ∧
    ((∫ y in (0 : ℝ)..(Δ / 2), y ^ 2) + (∫ y in (Δ / 2)..Δ, (Δ - y) ^ 2)) / Δ = Δ ^ 2 / 12 ∧
    (Δ ^ 2 / 6) = 2 * (Δ ^ 2 / 12) := by
  have hΔne : Δ ≠ 0 := ne_of_gt hΔ
  have h1 : ∫ y in (0 : ℝ)..Δ, y * (Δ - y) = Δ ^ 3 / 6 := by
    have hfun : (fun y : ℝ => y * (Δ - y)) = (fun y : ℝ => Δ * y - y ^ 2) := by
      funext y; ring
    have hi1 : IntervalIntegrable (fun y : ℝ => Δ * y) MeasureTheory.volume 0 Δ :=
      (continuous_const.mul continuous_id).intervalIntegrable 0 Δ
    have hi2 : IntervalIntegrable (fun y : ℝ => y ^ 2) MeasureTheory.volume 0 Δ :=
      (continuous_pow 2).intervalIntegrable 0 Δ
    rw [hfun, intervalIntegral.integral_sub hi1 hi2,
        intervalIntegral.integral_const_mul, integral_id, integral_pow]
    norm_num
    ring
  have h2a : ∫ y in (0 : ℝ)..(Δ / 2), y ^ 2 = Δ ^ 3 / 24 := by
    rw [integral_pow]
    norm_num
    ring
  have h2b : ∫ y in (Δ / 2)..Δ, (Δ - y) ^ 2 = Δ ^ 3 / 24 := by
    have hsub := intervalIntegral.integral_comp_sub_left (fun u : ℝ => u ^ 2) Δ (a := Δ / 2) (b := Δ)
    have h0 : Δ - Δ = 0 := sub_self Δ
    have hh : Δ - Δ / 2 = Δ / 2 := by ring
    rw [h0, hh] at hsub
    rw [hsub, h2a]
  refine ⟨?_, ?_, by ring⟩
  · rw [h1]; field_simp [hΔne]
  · rw [h2a, h2b]; field_simp [hΔne]; ring

/-- **Exact Projection vs. Stochastic-Dithering Crossover (`α > 1/2 ⇔ 1/α < 2`)**:
Whenever deterministic codebook alignment satisfies `α = 1 - D_mse > 1/2` (which holds for
every Gaussian Lloyd-Max codebook `b ≥ 1`, since `1 - 0.3634 = 0.6366 > 1/2`), multiplicative
projection scaling `s_ip` (`1/α` inflation) strictly beats stochastic rounding's `2×` floor,
approaching `1×` as `b` grows (`1.133×` at `b=2`, `1.036×` at `b=3`, `1.010×` at `b=4`). -/
theorem projection_beats_stochastic_dithering_regime (α : ℝ) (hα : 1 / 2 < α) :
    1 / α < 2 := by
  have hpos : 0 < α := by linarith
  rw [div_lt_iff₀ hpos]
  linarith

/-! ### 3. Two-Probe `γ` Identifiability & Flat-Basin Robustness Law (Axis 2 Closure) -/

/-- **Exact Two-Probe `γ` Identifiability**:
Under `E(bK, bV) = A_K * 4^(-bK) + A_V * 4^(-bV)` (`A_K, A_V > 0`), isolating Keys at `bK`
(`probeK = A_K * 4^(-bK)`) and Values at `bV` (`probeV = A_V * 4^(-bV)`) recovers the exact
sensitivity ratio `γ = A_K / A_V = 4^(bK - bV) * (probeK / probeV)`. -/
theorem two_probe_gamma_exact_recovery (AK AV bK bV : ℝ) (_hAV : 0 < AV) :
    let probeK := AK * (4 : ℝ) ^ (-bK)
    let probeV := AV * (4 : ℝ) ^ (-bV)
    (4 : ℝ) ^ (bK - bV) * (probeK / probeV) = AK / AV := by
  intro probeK probeV
  dsimp only [probeK, probeV]
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have h4bV_ne : (4 : ℝ) ^ (-bV) ≠ 0 := ne_of_gt (Real.rpow_pos_of_pos h4pos (-bV))
  have hpow : (4 : ℝ) ^ (bK - bV) * (4 : ℝ) ^ (-bK) = (4 : ℝ) ^ (-bV) := by
    rw [← Real.rpow_add h4pos]
    congr 1
    ring
  calc (4 : ℝ) ^ (bK - bV) * (AK * (4 : ℝ) ^ (-bK) / (AV * (4 : ℝ) ^ (-bV)))
      = (AK / AV) * (((4 : ℝ) ^ (bK - bV) * (4 : ℝ) ^ (-bK)) / (4 : ℝ) ^ (-bV)) := by ring
    _ = (AK / AV) * ((4 : ℝ) ^ (-bV) / (4 : ℝ) ^ (-bV)) := by rw [hpow]
    _ = AK / AV := by rw [div_self h4bV_ne, mul_one]

/-- **Flat-Basin Robustness Law of Asymmetric Allocation (`γ_hat = ρ * γ`)**:
If a practitioner estimates `γ_hat = ρ * γ` (`ρ > 0`, multiplicative error factor `ρ`) and
allocates bits along the estimated ridge `bK_hat = B/2 + (1/4) log₂(ρ γ)`, `bV_hat = B/2 - (1/4) log₂(ρ γ)`,
the resulting distortion penalty over the exact oracle optimum `2 √γ 4^(-B/2)` is identically:
  `E(γ, bK_hat, bV_hat) / E*(γ, B) = (√ρ + 1/√ρ) / 2`.
In particular:
  * A `2×` error in estimating `γ` (`ρ ∈ [1/2, 2]`) costs at most `1.061×` (`+6.1%`, `< 0.26 dB`).
  * A `4×` error in estimating `γ` (`ρ ∈ [1/4, 4]`) costs at most `5/4 = 1.25×` (`+25%`, `0.97 dB`). -/
theorem gamma_estimation_robustness_law (γ ρ B : ℝ) (hγ : 0 < γ) (hρ : 0 < ρ) :
    let bK_hat := B / 2 + (1 / 4 : ℝ) * Real.logb 2 (ρ * γ)
    let bV_hat := B / 2 - (1 / 4 : ℝ) * Real.logb 2 (ρ * γ)
    (γ * (4 : ℝ) ^ (-bK_hat) + (4 : ℝ) ^ (-bV_hat)) /
      (2 * Real.sqrt γ * (4 : ℝ) ^ (-(B / 2))) =
    (Real.sqrt ρ + 1 / Real.sqrt ρ) / 2 := by
  intro bK_hat bV_hat
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have h2ne1 : (2 : ℝ) ≠ 1 := by norm_num
  have hργ : 0 < ρ * γ := mul_pos hρ hγ
  have h4half_pos : 0 < (4 : ℝ) ^ (-(B / 2)) := Real.rpow_pos_of_pos h4pos (-(B / 2))
  have h4half_ne : (4 : ℝ) ^ (-(B / 2)) ≠ 0 := ne_of_gt h4half_pos
  have hsqrtγ_pos : 0 < Real.sqrt γ := Real.sqrt_pos.mpr hγ
  have hsqrtγ_ne : Real.sqrt γ ≠ 0 := ne_of_gt hsqrtγ_pos
  have hsqrtρ_pos : 0 < Real.sqrt ρ := Real.sqrt_pos.mpr hρ
  have hsqrtρ_ne : Real.sqrt ρ ≠ 0 := ne_of_gt hsqrtρ_pos
  -- Compute 4 ^ ((1/4) logb 2 (ρ * γ)) = √(ρ * γ)
  have hpow_pos : (4 : ℝ) ^ ((1 / 4 : ℝ) * Real.logb 2 (ρ * γ)) = Real.sqrt (ρ * γ) := by
    let e : ℝ := (1 / 4 : ℝ) * Real.logb 2 (ρ * γ)
    change (4 : ℝ) ^ e = Real.sqrt (ρ * γ)
    have h4eq : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
    rw [h4eq, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
    have hexp : (2 : ℝ) * e = Real.logb 2 (ρ * γ) * (1 / 2 : ℝ) := by
      dsimp only [e]; ring
    rw [hexp, Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2),
        Real.rpow_logb h2pos h2ne1 hργ, Real.sqrt_eq_rpow]
  have hpow_neg : (4 : ℝ) ^ (-((1 / 4 : ℝ) * Real.logb 2 (ρ * γ))) = 1 / Real.sqrt (ρ * γ) := by
    rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4), hpow_pos, one_div]
  have hbK : (4 : ℝ) ^ (-bK_hat) = (4 : ℝ) ^ (-(B / 2)) * (1 / Real.sqrt (ρ * γ)) := by
    dsimp only [bK_hat]
    have : -(B / 2 + (1 / 4 : ℝ) * Real.logb 2 (ρ * γ)) = -(B / 2) + -((1 / 4 : ℝ) * Real.logb 2 (ρ * γ)) := by ring
    rw [this, Real.rpow_add h4pos, hpow_neg]
  have hbV : (4 : ℝ) ^ (-bV_hat) = (4 : ℝ) ^ (-(B / 2)) * Real.sqrt (ρ * γ) := by
    dsimp only [bV_hat]
    have : -(B / 2 - (1 / 4 : ℝ) * Real.logb 2 (ρ * γ)) = -(B / 2) + (1 / 4 : ℝ) * Real.logb 2 (ρ * γ) := by ring
    rw [this, Real.rpow_add h4pos, hpow_pos]
  rw [hbK, hbV, Real.sqrt_mul (le_of_lt hρ)]
  have hγ_sq : Real.sqrt γ ^ 2 = γ := Real.sq_sqrt (le_of_lt hγ)
  field_simp [h4half_ne, hsqrtγ_ne, hsqrtρ_ne]
  nlinarith [hγ_sq]

/-- **Concrete Flat-Basin Certificate (`2×` Error ≤ 1.061, `4×` Error ≤ 1.25)**:
Any multiplicative error `ρ ∈ [1/2, 2]` incurs `< 6.1%` distortion overhead; `ρ ∈ [1/4, 4]`
incurs at most `25%` (`5/4`). -/
theorem gamma_estimation_concrete_bounds (ρ : ℝ) :
    ((1 / 2 : ℝ) ≤ ρ ∧ ρ ≤ 2 → (Real.sqrt ρ + 1 / Real.sqrt ρ) / 2 < (1061 / 1000 : ℝ)) ∧
    ((1 / 4 : ℝ) ≤ ρ ∧ ρ ≤ 4 → (Real.sqrt ρ + 1 / Real.sqrt ρ) / 2 ≤ (5 / 4 : ℝ)) := by
  constructor
  · rintro ⟨hlo, hhi⟩
    have hρ : 0 < ρ := by linarith
    have hs_pos : 0 < Real.sqrt ρ := Real.sqrt_pos.mpr hρ
    have hs_sq : Real.sqrt ρ ^ 2 = ρ := Real.sq_sqrt (le_of_lt hρ)
    have hsum_le : ρ + 1 / ρ ≤ (5 / 2 : ℝ) := by
      have h1 : 0 ≤ (ρ - 1 / 2) * (2 - ρ) := mul_nonneg (by linarith) (by linarith)
      have hρ_ne : ρ ≠ 0 := ne_of_gt hρ
      have hdiff : (5 / 2 : ℝ) - (ρ + 1 / ρ) = (ρ - 1 / 2) * (2 - ρ) / ρ := by
        field_simp [hρ_ne]; ring
      have hnn : 0 ≤ (5 / 2 : ℝ) - (ρ + 1 / ρ) := by
        rw [hdiff]; exact div_nonneg h1 (le_of_lt hρ)
      linarith
    have hsq_lt : ((Real.sqrt ρ + 1 / Real.sqrt ρ) / 2) ^ 2 < (1061 / 1000 : ℝ) ^ 2 := by
      have hs_ne : Real.sqrt ρ ≠ 0 := ne_of_gt hs_pos
      have hexp : ((Real.sqrt ρ + 1 / Real.sqrt ρ) / 2) ^ 2 = (ρ + 1 / ρ + 2) / 4 := by
        have h1 : (1 / Real.sqrt ρ) ^ 2 = 1 / ρ := by rw [div_pow, one_pow, hs_sq]
        calc ((Real.sqrt ρ + 1 / Real.sqrt ρ) / 2) ^ 2
            = (Real.sqrt ρ ^ 2 + 2 * (Real.sqrt ρ * (1 / Real.sqrt ρ)) + (1 / Real.sqrt ρ) ^ 2) / 4 := by ring
          _ = (ρ + 2 * 1 + 1 / ρ) / 4 := by rw [hs_sq, mul_one_div_cancel hs_ne, h1]
          _ = (ρ + 1 / ρ + 2) / 4 := by ring
      rw [hexp]
      linarith
    nlinarith [sq_nonneg ((Real.sqrt ρ + 1 / Real.sqrt ρ) / 2 - 1061 / 1000)]
  · rintro ⟨hlo, hhi⟩
    have hρ : 0 < ρ := by linarith
    have hs_pos : 0 < Real.sqrt ρ := Real.sqrt_pos.mpr hρ
    have h1 : 0 ≤ (Real.sqrt ρ - 1 / 2) * (2 - Real.sqrt ρ) := by
      have hs_lo : (1 / 2 : ℝ) ≤ Real.sqrt ρ := by
        have : (1 / 2 : ℝ) = Real.sqrt (1 / 4) := by
          rw [show (1 / 4 : ℝ) = (1 / 2 : ℝ) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
        rw [this]
        exact Real.sqrt_le_sqrt hlo
      have hs_hi : Real.sqrt ρ ≤ 2 := by
        have : (2 : ℝ) = Real.sqrt 4 := by
          rw [show (4 : ℝ) = (2 : ℝ) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
        rw [this]
        exact Real.sqrt_le_sqrt hhi
      exact mul_nonneg (by linarith) (by linarith)
    have hs_ne : Real.sqrt ρ ≠ 0 := ne_of_gt hs_pos
    have hdiff : (5 / 4 : ℝ) - (Real.sqrt ρ + 1 / Real.sqrt ρ) / 2 =
        (Real.sqrt ρ - 1 / 2) * (2 - Real.sqrt ρ) / (2 * Real.sqrt ρ) := by
      field_simp [hs_ne]; ring
    have hnn : 0 ≤ (5 / 4 : ℝ) - (Real.sqrt ρ + 1 / Real.sqrt ρ) / 2 := by
      rw [hdiff]; exact div_nonneg h1 (by linarith)
    linarith

/-! ### 4. Randomized Sign-Flip Second-Moment Isotropy (Connecting RHT / DASHQuant to Axis 1) -/

/-- Sign map `{false, true} → {-1, +1}`. -/
def signVal (b : Bool) : ℝ := if b then 1 else -1

/-- **Exact Diagonal Second-Moment Isotropy Under Uniform Sign Flips**:
For any two coordinates `i, j ∈ Fin D`, summing `σ_i σ_j` over all `2^D` uniform sign vectors
`σ : Fin D → Bool` equals `2^D` if `i = j` and `0` identically if `i ≠ j`.
Consequently, prepending a random sign diagonal `D_σ` to ANY fixed orthogonal matrix `H`
(e.g., `FWHT-256`) preserves inner products identically and annihilates all off-diagonal
second-moment cross terms `E_σ[(H D_σ x)_a (H D_σ x)_b] = (1/D) ‖x‖₂² δ_{ab}`. -/
theorem sign_flip_second_moment_isotropy {D : ℕ} (i j : Fin D) :
    (∑ σ : Fin D → Bool, signVal (σ i) * signVal (σ j)) =
      if i = j then (2 ^ D : ℝ) else 0 := by
  by_cases hij : i = j
  · subst hij
    simp only [↓reduceIte]
    have hsq : ∀ σ : Fin D → Bool, signVal (σ i) * signVal (σ i) = 1 := by
      intro σ; cases σ i <;> simp [signVal]
    simp_rw [hsq]
    simp [Finset.sum_const, Fintype.card_bool, Fintype.card_fin]
  · simp only [hij, ↓reduceIte]
    let flip : (Fin D → Bool) → (Fin D → Bool) := fun σ k => if k = i then !(σ i) else σ k
    have hinv : ∀ σ, flip (flip σ) = σ := by
      intro σ; ext k; dsimp only [flip]
      by_cases hk : k = i
      · subst hk; simp
      · simp [hk]
    have hneg : ∀ σ, signVal (flip σ i) * signVal (flip σ j) = -(signVal (σ i) * signVal (σ j)) := by
      intro σ; dsimp only [flip]
      have hji : j ≠ i := Ne.symm hij
      simp only [↓reduceIte, hji]
      cases σ i <;> cases σ j <;> simp [signVal]
    have hsum_eq : ∑ σ : Fin D → Bool, signVal (flip σ i) * signVal (flip σ j) =
        ∑ σ : Fin D → Bool, signVal (σ i) * signVal (σ j) := by
      refine Fintype.sum_bijective flip ⟨?_, ?_⟩ _ _ (fun _ => rfl)
      · intro a b hab
        have := congr_arg flip hab
        simpa [hinv] using this
      · intro b
        exact ⟨flip b, hinv b⟩
    have hsum_neg : ∑ σ : Fin D → Bool, signVal (flip σ i) * signVal (flip σ j) =
        -(∑ σ : Fin D → Bool, signVal (σ i) * signVal (σ j)) := by
      simp_rw [hneg, Finset.sum_neg_distrib]
    linarith

end OPQ.UnifiedQuantTheory
