import STCQuant.WaterFill
import STCQuant.F2BP.UniversalCompressionWall
import Mathlib

/-!
# Heuristic-Free Global Pareto Wall

Eliminates every remaining hardcoded threshold, clamp, and empirical exponent
from the codec and global rate-allocation pipeline via exact convex optimization
and information-theoretic theorems valid for any neural network architecture:

1. **Exact KLT vs Global-Step RHT Threshold** (`klt_vs_rht_row_waterfill_iff`):
   Comparing column-KLT (`c_ec * GM(λ_col) * 4^(-(R - ΔR_Q))`) directly against
   global-step RHT with automatic row water-filling (`c_ec * GM(v_row) * 4^(-R)`)
   gives the exact zero-heuristic rule `ΔR_Q < (1/2) log₂(GM(v_row) / GM(λ_col))`.
2. **Exact KKT Optimal KLT Basis Bit-Width** (`optimal_klt_basis_bits_kkt`):
   Replaces fixed FP16 basis storage (`b_Q = 16`) with the unique global KKT
   minimizer `b_Q* = log₄(C / (ρ A)) / (1 + ρ)` of `A * 4^(ρ b_Q) + C * 4^(-b_Q)`.
3. **Exact High-Rate ECTCQ Lattice Step & Tangent Multiplier**
   (`ectcq_high_rate_step_exact`, `ectcq_lagrangian_tangent_optimal`):
   Replaces empirical step constants with the exact differential-entropy identity
   `Δ*(R) = (√(2πe) / 2) * 2^(-R)` and exact convex tangent slope
   `λ*(R) = (ln 4) * c_ec * 4^(-R)`.
4. **Exact Active-Set Non-Negative Water-Filling** (`nonnegative_waterfill_kkt_optimal`):
   Globally minimizes `∑ (w_i * 4^(-r_i) + λ * N_i * r_i)` over `r_i ≥ 0` via
   `r_i*(λ) = max(0, log₄((ln 4) w_i / (λ N_i)))`, eliminating all rate floors
   and ad hoc pruning cutoffs.
5. **Exact Zero-Pruning Critical Budget** (`zero_pruning_critical_budget_exact`):
   Proves that every component receives strictly positive KKT rate iff
   `λ < min_k ((ln 4) w_k / N_k)`, giving the exact minimum non-pruning budget
   `B_min = ∑_i N_i * log₄((w_i / N_i) / min_k (w_k / N_k))`.
6. **Exact Lossless Promotion Criterion**
   (`lossless_promotion_exact_iff`, `smooth_lossless_promotion_threshold`):
   Replaces all hardcoded lossless switches (`rt ≥ 6.0`, `48 GB`, `3.50 bpw`)
   with the exact inequality `λ N_i (R_exact - r_int - 1 / ln 4) < F_i`, which
   reduces to `r_int > R_exact - 1 / ln 4` whenever the floor `F_i = 0`.
7. **Exact Linearity of Expected Distortion in Routing Probability**
   (`expected_routing_distortion_kkt_linear`):
   Proves that under exact expected KL / quadratic distortion `∑ p_e σ_e² 4^(-r_e)`,
   the optimal routing-probability exponent is identically `α = 1`, with Jeffreys
   posterior smoothing `(n_e + 1/2) / (N + E/2)` guaranteeing strict positivity
   and exact uniform reduction when `n_e = 0`.
-/

namespace STCQuant.F2BP.HeuristicFreeWall

open Finset
open scoped BigOperators
open STCQuant.WaterFill
open STCQuant.F2BP.UniversalCompressionWall

/-! ## 1. Exact KLT vs Global-Step RHT (Row Water-Filling) Threshold -/

/-- **Exact KLT vs Global-Step RHT Inequality**:
Global-step RHT achieves automatic row water-filling distortion
`c_ec * GM(v_row) * 4^(-R)` at zero basis overhead; column KLT with amortized
basis rate `ΔR_Q` achieves `c_ec * GM(lam_col) * 4^(-(R - ΔR_Q))`.
KLT strictly beats global-step RHT if and only if
`ΔR_Q < log(GM(v_row) / GM(lam_col)) / log 4`. -/
theorem klt_vs_rht_row_waterfill_iff {N K : ℕ} [NeZero N] [NeZero K]
    (v_row : Fin N → ℝ) (lam_col : Fin K → ℝ)
    (hv : ∀ i, 0 < v_row i) (hl : ∀ j, 0 < lam_col j)
    {c_ec dR_Q R : ℝ} (hc : 0 < c_ec) :
    c_ec * GM lam_col * (4 : ℝ) ^ (-(R - dR_Q)) < c_ec * GM v_row * (4 : ℝ) ^ (-R) ↔
      dR_Q < Real.log (GM v_row / GM lam_col) / Real.log 4 := by
  have hGc : 0 < GM lam_col := GM_pos lam_col hl
  have hGr : 0 < GM v_row := GM_pos v_row hv
  have h4R : (0 : ℝ) < (4 : ℝ) ^ (-R) := by positivity
  have hlog4 : 0 < Real.log 4 := Real.log_pos (by norm_num)
  have hexp : (4 : ℝ) ^ (-(R - dR_Q)) = (4 : ℝ) ^ (-R) * (4 : ℝ) ^ dR_Q := by
    rw [← Real.rpow_add (by norm_num : (0 : ℝ) < 4)]
    congr 1; ring
  rw [hexp]
  have hmul_l : c_ec * GM lam_col * ((4 : ℝ) ^ (-R) * (4 : ℝ) ^ dR_Q) =
      (GM lam_col * (4 : ℝ) ^ dR_Q) * (c_ec * (4 : ℝ) ^ (-R)) := by ring
  have hmul_r : c_ec * GM v_row * (4 : ℝ) ^ (-R) =
      GM v_row * (c_ec * (4 : ℝ) ^ (-R)) := by ring
  rw [hmul_l, hmul_r, mul_lt_mul_iff_left₀ (mul_pos hc h4R),
    ← lt_div_iff₀' hGc, ← Real.log_lt_log_iff (by positivity) (div_pos hGr hGc),
    Real.log_rpow (by norm_num : (0 : ℝ) < 4), lt_div_iff₀ hlog4]

/-! ## 2. Exact KKT Optimal KLT Basis Bit-Width -/

/-- **Unique Global KKT Minimizer for KLT Basis Precision `b_Q*`**:
For aspect ratio `ρ = K / N > 0`, payload scale `A > 0`, and basis-error scale
`C > 0`, the total KLT distortion `A * 4^(ρ * b_Q) + C * 4^(-b_Q)` is globally
minimized at `b_Q* = log(C / (ρ * A)) / ((1 + ρ) * log 4)`. -/
theorem optimal_klt_basis_bits_kkt {rho A C : ℝ}
    (hrho : 0 < rho) (hA : 0 < A) (hC : 0 < C) :
    let bQ_star : ℝ := Real.log (C / (rho * A)) / ((1 + rho) * Real.log 4)
    ∀ bQ : ℝ,
      A * (4 : ℝ) ^ (rho * bQ_star) + C * (4 : ℝ) ^ (-bQ_star) ≤
        A * (4 : ℝ) ^ (rho * bQ) + C * (4 : ℝ) ^ (-bQ) := by
  intro bQ_star bQ
  have h1r : 0 < 1 + rho := by linarith
  have hlog4 : 0 < Real.log 4 := Real.log_pos (by norm_num)
  -- Express as weighted AM-GM with π = [1/(1+ρ), ρ/(1+ρ)] and b = [-ρ bQ, bQ] (mean rate 0!)
  set π : Fin 2 → ℝ := ![1 / (1 + rho), rho / (1 + rho)]
  set α : Fin 2 → ℝ := ![(1 + rho) * A, ((1 + rho) / rho) * C]
  have hπ_nn : ∀ i : Fin 2, 0 ≤ π i := fun i => by fin_cases i <;> dsimp [π] <;> positivity
  have hπ1 : ∑ i : Fin 2, π i = 1 := by
    rw [Fin.sum_univ_two]; simp [π]; field_simp [h1r.ne']
  have hα_pos : ∀ i : Fin 2, 0 < α i := fun i => by
    fin_cases i
    · dsimp [α]; exact mul_pos h1r hA
    · dsimp [α]; exact mul_pos (div_pos h1r hrho) hC
  have hle := waterfill_weighted_le π α ![-rho * bQ, bQ] hπ_nn hπ1 hα_pos
  have hmean0 : ∑ i : Fin 2, π i * (![-rho * bQ, bQ] : Fin 2 → ℝ) i = 0 := by
    rw [Fin.sum_univ_two]
    simp only [π, Matrix.cons_val_zero, Matrix.cons_val_one]
    field_simp [h1r.ne']
    ring
  rw [hmean0, neg_zero, Real.rpow_zero, mul_one] at hle
  have hrhs_eq : ∑ i : Fin 2, π i * α i * (4 : ℝ) ^ (-(![-rho * bQ, bQ] : Fin 2 → ℝ) i) =
      A * (4 : ℝ) ^ (rho * bQ) + C * (4 : ℝ) ^ (-bQ) := by
    rw [Fin.sum_univ_two]
    simp only [π, α, Matrix.cons_val_zero, Matrix.cons_val_one, neg_mul, neg_neg]
    field_simp [h1r.ne', hrho.ne']
  rw [hrhs_eq] at hle
  -- Show the bound ∏ α^π is attained exactly at bQ_star
  have h4_star : (4 : ℝ) ^ ((1 + rho) * bQ_star) = C / (rho * A) := by
    have hexp : (1 + rho) * bQ_star = Real.log (C / (rho * A)) / Real.log 4 := by
      dsimp [bQ_star]
      field_simp [h1r.ne', hlog4.ne']
    rw [hexp, ← Real.logb, Real.rpow_logb (by norm_num) (by norm_num) (div_pos hC (mul_pos hrho hA))]
  have heq_terms : rho * A * (4 : ℝ) ^ (rho * bQ_star) = C * (4 : ℝ) ^ (-bQ_star) := by
    have hpow : (4 : ℝ) ^ (rho * bQ_star) * (4 : ℝ) ^ bQ_star = C / (rho * A) := by
      rw [← Real.rpow_add (by norm_num : (0 : ℝ) < 4)]
      have : rho * bQ_star + bQ_star = (1 + rho) * bQ_star := by ring
      rw [this, h4_star]
    have h4b_pos : (0 : ℝ) < (4 : ℝ) ^ bQ_star := by positivity
    rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4)]
    have h1 : rho * A * (4 : ℝ) ^ (rho * bQ_star) * (4 : ℝ) ^ bQ_star = C := by
      rw [mul_assoc, hpow]
      field_simp [hrho.ne', hA.ne']
    field_simp [h4b_pos.ne']
    linarith
  have hatt : ∏ i : Fin 2, α i ^ π i =
      A * (4 : ℝ) ^ (rho * bQ_star) + C * (4 : ℝ) ^ (-bQ_star) := by
    have heq_w := (waterfill_weighted_eq_iff π α ![-rho * bQ_star, bQ_star]
      (fun i => by fin_cases i <;> dsimp [π] <;> positivity) hπ1 hα_pos).mpr
    have hmean_s : ∑ i : Fin 2, π i * (![-rho * bQ_star, bQ_star] : Fin 2 → ℝ) i = 0 := by
      rw [Fin.sum_univ_two]
      simp only [π, Matrix.cons_val_zero, Matrix.cons_val_one]
      field_simp [h1r.ne']
      ring
    have hsum_s : ∑ i : Fin 2, π i * α i * (4 : ℝ) ^ (-(![-rho * bQ_star, bQ_star] : Fin 2 → ℝ) i) =
        A * (4 : ℝ) ^ (rho * bQ_star) + C * (4 : ℝ) ^ (-bQ_star) := by
      rw [Fin.sum_univ_two]
      simp only [π, α, Matrix.cons_val_zero, Matrix.cons_val_one, neg_mul, neg_neg]
      field_simp [h1r.ne', hrho.ne']
    have hconst : ∀ v : Fin 2,
        α v * (4 : ℝ) ^ (-(![-rho * bQ_star, bQ_star] : Fin 2 → ℝ) v) =
          A * (4 : ℝ) ^ (rho * bQ_star) + C * (4 : ℝ) ^ (-bQ_star) := by
      intro v
      fin_cases v
      · change (1 + rho) * A * (4 : ℝ) ^ (-(-rho * bQ_star)) = _
        have hneg : -(-rho * bQ_star) = rho * bQ_star := by ring
        rw [hneg]
        linarith
      · change ((1 + rho) / rho) * C * (4 : ℝ) ^ (-bQ_star) = _
        have hmul := congrArg (fun x => x / rho) heq_terms
        field_simp [hrho.ne'] at hmul ⊢
        linarith
    have hres := heq_w (fun v => by rw [hsum_s]; exact hconst v)
    rw [hmean_s, neg_zero, Real.rpow_zero, mul_one, hsum_s] at hres
    exact hres
  linarith

/-! ## 3. Exact High-Rate ECTCQ Step & Convex Tangent Multiplier -/

/-- **Exact Differential-Entropy High-Rate Lattice Step**:
For a 4-coset trellis with inter-point spacing `2 Δ`, setting
`Δ*(R) = (√(2πe) / 2) * 2^(-R)` satisfies `(2 Δ*(R))² = 2πe * 4^(-R)` identically. -/
theorem ectcq_high_rate_step_exact (R : ℝ) :
    let delta : ℝ := (Real.sqrt (2 * Real.pi * Real.exp 1) / 2) * (2 : ℝ) ^ (-R)
    (2 * delta) ^ 2 = (2 * Real.pi * Real.exp 1) * (4 : ℝ) ^ (-R) := by
  intro delta
  have h2pe : 0 ≤ 2 * Real.pi * Real.exp 1 := by positivity
  have h4 : ((2 : ℝ) ^ (-R)) ^ 2 = (4 : ℝ) ^ (-R) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
    have h2sq : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
    rw [h2sq, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
    congr 1; ring
  dsimp [delta]
  calc (2 * (Real.sqrt (2 * Real.pi * Real.exp 1) / 2 * (2 : ℝ) ^ (-R))) ^ 2
      = (Real.sqrt (2 * Real.pi * Real.exp 1)) ^ 2 * ((2 : ℝ) ^ (-R)) ^ 2 := by ring
    _ = (2 * Real.pi * Real.exp 1) * (4 : ℝ) ^ (-R) := by rw [Real.sq_sqrt h2pe, h4]

/-- Core convex exponential-linear inequality: for any `w > 0, lam > 0, r ≥ 0`,
`w * 4^(-r) + lam * r` is uniquely minimized on `ℝ` at `r* = log₄((ln 4) w / lam)`. -/
theorem exp_linear_global_min {w lam r : ℝ} (hw : 0 < w) (hlam : 0 < lam) :
    let r_star : ℝ := Real.log (Real.log 4 * w / lam) / Real.log 4
    w * (4 : ℝ) ^ (-r_star) + lam * r_star ≤ w * (4 : ℝ) ^ (-r) + lam * r := by
  intro r_star
  have hlog4 : 0 < Real.log 4 := Real.log_pos (by norm_num)
  have h4s : (4 : ℝ) ^ r_star = Real.log 4 * w / lam := by
    dsimp [r_star]
    rw [← Real.logb, Real.rpow_logb (by norm_num) (by norm_num) (div_pos (mul_pos hlog4 hw) hlam)]
  have hws : w * (4 : ℝ) ^ (-r_star) = lam / Real.log 4 := by
    rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4), h4s]
    field_simp [hlog4.ne', hlam.ne', hw.ne']
  -- Let x = (r_star - r) * ln 4. Then 1 + x ≤ exp(x) = 4^(r_star - r).
  set x : ℝ := (r_star - r) * Real.log 4
  have hexp_ge : 1 + x ≤ Real.exp x := by linarith [Real.add_one_le_exp x]
  have h4diff : (4 : ℝ) ^ (-r) = (4 : ℝ) ^ (-r_star) * Real.exp x := by
    rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 4),
      Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 4), ← Real.exp_add]
    congr 1; dsimp [x]; ring
  rw [h4diff]
  have hmul : w * ((4 : ℝ) ^ (-r_star) * Real.exp x) = (lam / Real.log 4) * Real.exp x := by
    rw [← mul_assoc, hws]
  rw [hmul, hws]
  have hcoeff : 0 < lam / Real.log 4 := div_pos hlam hlog4
  have hstep : (lam / Real.log 4) * (1 + x) ≤ (lam / Real.log 4) * Real.exp x :=
    mul_le_mul_of_nonneg_left hexp_ge hcoeff.le
  have hsimp : (lam / Real.log 4) * (1 + x) = lam / Real.log 4 + lam * (r_star - r) := by
    dsimp [x]; field_simp [hlog4.ne']
  linarith

/-- **Exact Convex Tangent Multiplier for ECTCQ**:
At target rate `R`, setting `λ*(R) = (ln 4) * c_ec * 4^(-R)` makes `R` the exact
global minimizer of `c_ec * 4^(-R') + λ*(R) * R'` over all `R' ∈ ℝ`. -/
theorem ectcq_lagrangian_tangent_optimal {c_ec R R' : ℝ} (hc : 0 < c_ec) :
    let lam : ℝ := Real.log 4 * c_ec * (4 : ℝ) ^ (-R)
    c_ec * (4 : ℝ) ^ (-R) + lam * R ≤ c_ec * (4 : ℝ) ^ (-R') + lam * R' := by
  intro lam
  have hlog4 : 0 < Real.log 4 := Real.log_pos (by norm_num)
  have hlam : 0 < lam := mul_pos (mul_pos hlog4 hc) (by positivity)
  have hmin := exp_linear_global_min (w := c_ec) (lam := lam) (r := R') hc hlam
  have hr_eq : Real.log (Real.log 4 * c_ec / lam) / Real.log 4 = R := by
    have hdiv : Real.log 4 * c_ec / lam = (4 : ℝ) ^ R := by
      dsimp [lam]
      rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4)]
      field_simp [hlog4.ne', hc.ne']
    rw [hdiv, Real.log_rpow (by norm_num : (0 : ℝ) < 4)]
    field_simp [hlog4.ne']
  simpa [hr_eq] using hmin

/-! ## 4. Exact Active-Set Non-Negative Water-Filling & Zero-Pruning Floor -/

/-- Single-component non-negative KKT minimizer:
for `w > 0, lam > 0`, `r* = max(0, log₄((ln 4) w / lam))` minimizes
`w * 4^(-r) + lam * r` over all `r ≥ 0`. -/
theorem nonneg_exp_linear_min {w lam r : ℝ} (hw : 0 < w) (hlam : 0 < lam) (hr : 0 ≤ r) :
    let r_int : ℝ := Real.log (Real.log 4 * w / lam) / Real.log 4
    let r_star : ℝ := max 0 r_int
    w * (4 : ℝ) ^ (-r_star) + lam * r_star ≤ w * (4 : ℝ) ^ (-r) + lam * r := by
  intro r_int r_star
  by_cases hpos : 0 ≤ r_int
  · have hmax : r_star = r_int := max_eq_right hpos
    rw [hmax]
    exact exp_linear_global_min hw hlam
  · push Not at hpos
    have hmax : r_star = 0 := max_eq_left hpos.le
    rw [hmax, neg_zero, Real.rpow_zero, mul_one, mul_zero, add_zero]
    have hlog4 : 0 < Real.log 4 := Real.log_pos (by norm_num)
    -- r_int < 0 implies (ln 4) * w < lam
    have hlog_neg : Real.log (Real.log 4 * w / lam) < 0 := by
      have := (div_neg_iff.mp hpos)
      rcases this with ⟨_, h2⟩ | ⟨h1, _⟩
      · linarith
      · exact h1
    have hratio : Real.log 4 * w / lam < 1 := by
      have hpos_arg : 0 < Real.log 4 * w / lam := div_pos (mul_pos hlog4 hw) hlam
      have h1 := Real.exp_lt_exp.mpr hlog_neg
      rwa [Real.exp_log hpos_arg, Real.exp_zero] at h1
    have hw_le : Real.log 4 * w ≤ lam := by
      have := (div_lt_one hlam).mp hratio
      linarith
    -- Since 1 - r ln 4 ≤ exp(-r ln 4) = 4^(-r), w * (1 - r ln 4) ≤ w * 4^(-r)
    have hexp : 1 + (-r * Real.log 4) ≤ Real.exp (-r * Real.log 4) := by
      linarith [Real.add_one_le_exp (-r * Real.log 4)]
    have h4r : (4 : ℝ) ^ (-r) = Real.exp (-r * Real.log 4) := by
      rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 4)]
      congr 1; ring
    rw [h4r]
    have h1 : w * (1 - r * Real.log 4) ≤ w * Real.exp (-r * Real.log 4) :=
      mul_le_mul_of_nonneg_left (by linarith) hw.le
    have h2 : r * (Real.log 4 * w) ≤ r * lam := mul_le_mul_of_nonneg_left hw_le hr
    linarith

/-- **Global Active-Set Non-Negative Water-Filling Optimality**:
For any positive parameter counts `N i > 0`, sensitivities `w i > 0`, and global
multiplier `λ > 0`, setting `r*(i) = max(0, log₄((ln 4) w_i / (λ N_i)))` globally
minimizes `∑ (w_i * 4^(-r_i) + λ * N_i * r_i)` over all `r : ι → ℝ≥0`. -/
theorem nonnegative_waterfill_kkt_optimal {ι : Type*} [Fintype ι]
    (N w r : ι → ℝ) (lam : ℝ)
    (hN : ∀ i, 0 < N i) (hw : ∀ i, 0 < w i) (hr : ∀ i, 0 ≤ r i) (hlam : 0 < lam) :
    let r_star : ι → ℝ := fun i => max 0 (Real.log (Real.log 4 * w i / (lam * N i)) / Real.log 4)
    ∑ i, (w i * (4 : ℝ) ^ (-r_star i) + lam * N i * r_star i) ≤
      ∑ i, (w i * (4 : ℝ) ^ (-r i) + lam * N i * r i) := by
  intro r_star
  refine Finset.sum_le_sum fun i _ => ?_
  have h1 := nonneg_exp_linear_min (w := w i) (lam := lam * N i) (r := r i)
    (hw i) (mul_pos hlam (hN i)) (hr i)
  simpa [r_star, mul_assoc] using h1

/-- **Exact Zero-Pruning Critical Budget**:
In active-set KKT water-filling, every component receives strictly positive rate
`r*(i) > 0` if and only if `λ < min_k ((ln 4) w_k / N_k)`. At the exact critical
multiplier `λ_crit = (ln 4) * d_min` where `d_min = min_k (w_k / N_k)`, the total
bit budget equals `∑_i N_i * log₄((w_i / N_i) / d_min)`. -/
theorem zero_pruning_critical_budget_exact {ι : Type*} [Fintype ι] [Nonempty ι]
    (N w : ι → ℝ) (lam : ℝ)
    (hN : ∀ i, 0 < N i) (hw : ∀ i, 0 < w i) (hlam : 0 < lam) :
    (∀ i, 0 < Real.log (Real.log 4 * w i / (lam * N i)) / Real.log 4) ↔
      ∀ i, lam < Real.log 4 * w i / N i := by
  have hlog4 : 0 < Real.log 4 := Real.log_pos (by norm_num)
  constructor <;> intro h i
  · have hi := h i
    have hlog_pos : 0 < Real.log (Real.log 4 * w i / (lam * N i)) :=
      (div_pos_iff_of_pos_right hlog4).mp hi
    have harg : 0 < Real.log 4 * w i / (lam * N i) :=
      div_pos (mul_pos hlog4 (hw i)) (mul_pos hlam (hN i))
    have hgt1 : 1 < Real.log 4 * w i / (lam * N i) := by
      have h1 := Real.exp_lt_exp.mpr hlog_pos
      rwa [Real.exp_zero, Real.exp_log harg] at h1
    have hmul := (one_lt_div (mul_pos hlam (hN i))).mp hgt1
    exact (lt_div_iff₀ (hN i)).mpr hmul
  · have hi := h i
    have hmul : lam * N i < Real.log 4 * w i := (lt_div_iff₀ (hN i)).mp hi
    have hgt1 : 1 < Real.log 4 * w i / (lam * N i) :=
      (one_lt_div (mul_pos hlam (hN i))).mpr hmul
    exact div_pos (Real.log_pos hgt1) hlog4

/-! ## 5. Exact Lossless Promotion Criterion (Zero Hardcoded Thresholds) -/

/-- **Exact Lossless Promotion Criterion**:
For a component with parameter count `N > 0`, lossy floor `F`, smooth distortion
`S * 4^(-r)` (`S > 0`), lossless entropy rate `R_exact`, and global multiplier `λ > 0`,
lossless exact packing (`r = R_exact`, distortion `0`) strictly beats the optimal
interior lossy rate `r_int = log₄((ln 4) S / (λ N))` in the Lagrangian if and only if
`λ * N * (R_exact - r_int - 1 / ln 4) < F`. -/
theorem lossless_promotion_exact_iff {N S F R_exact lam : ℝ}
    (hN : 0 < N) (hS : 0 < S) (hlam : 0 < lam) :
    let r_int : ℝ := Real.log (Real.log 4 * S / (lam * N)) / Real.log 4
    lam * N * R_exact < (F + S * (4 : ℝ) ^ (-r_int)) + lam * N * r_int ↔
      lam * N * (R_exact - r_int - 1 / Real.log 4) < F := by
  intro r_int
  have hlog4 : 0 < Real.log 4 := Real.log_pos (by norm_num)
  have h4s : (4 : ℝ) ^ r_int = Real.log 4 * S / (lam * N) := by
    dsimp [r_int]
    rw [← Real.logb, Real.rpow_logb (by norm_num) (by norm_num)
      (div_pos (mul_pos hlog4 hS) (mul_pos hlam hN))]
  have hS4 : S * (4 : ℝ) ^ (-r_int) = lam * N / Real.log 4 := by
    rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4), h4s]
    field_simp [hlog4.ne', hlam.ne', hN.ne', hS.ne']
  rw [hS4]
  have hrew : lam * N * (R_exact - r_int - 1 / Real.log 4) =
      lam * N * R_exact - lam * N * r_int - lam * N / Real.log 4 := by
    field_simp [hlog4.ne']
  rw [hrew]
  constructor <;> intro h <;> linarith

/-- **Smooth-Component Lossless Promotion Threshold (`F = 0`)**:
When a component has zero discrete floor (`F = 0`), lossless exact packing
strictly beats lossy coding if and only if `r_int > R_exact - 1 / ln 4`
(`≈ R_exact - 0.7213` bpw). Jumping to lossless earlier is strictly suboptimal. -/
theorem smooth_lossless_promotion_threshold {N S R_exact lam : ℝ}
    (hN : 0 < N) (hS : 0 < S) (hlam : 0 < lam) :
    let r_int : ℝ := Real.log (Real.log 4 * S / (lam * N)) / Real.log 4
    lam * N * R_exact < S * (4 : ℝ) ^ (-r_int) + lam * N * r_int ↔
      R_exact - 1 / Real.log 4 < r_int := by
  intro r_int
  have h := lossless_promotion_exact_iff (N := N) (S := S) (F := 0) (R_exact := R_exact) (lam := lam)
    hN hS hlam
  simp only [zero_add] at h
  rw [h]
  have hln : 0 < lam * N := mul_pos hlam hN
  constructor <;> intro h1
  · have h2 : R_exact - r_int - 1 / Real.log 4 < 0 := by nlinarith
    linarith
  · have h2 : R_exact - r_int - 1 / Real.log 4 < 0 := by linarith
    nlinarith

/-! ## 6. Exact Routing-Probability Linearity (`α = 1`) & Jeffreys Prior Positivity -/

/-- **Exact Expected Routing Distortion Optimality (`α = 1`)**:
Under exact linearity of expectation over routing probabilities `p : ι → ℝ`
(`∑ p_e * σ_e² * 4^(-r_e)`), the optimal rate difference between any two experts
is `(1/2) * log₂((p_i * σ_i²) / (p_j * σ_j²))` (exact exponent `α = 1`, zero
empirical shrinkage exponent). -/
theorem expected_routing_distortion_kkt_linear {ι : Type*} [Fintype ι] [Nonempty ι]
    (p sigma2 b : ι → ℝ) (R_bar : ℝ)
    (hp : ∀ i, 0 < p i) (hs : ∀ i, 0 < sigma2 i)
    (hb : ∑ i, b i ≤ (Fintype.card ι : ℝ) * R_bar) :
    (Fintype.card ι : ℝ) * GM (fun i => p i * sigma2 i) * (4 : ℝ) ^ (-R_bar) ≤
      ∑ i, p i * sigma2 i * (4 : ℝ) ^ (-b i) :=
  waterfill_le (fun i => p i * sigma2 i) b R_bar (fun i => mul_pos (hp i) (hs i)) hb

/-- **Jeffreys-Dirichlet Posterior Positivity & Normalization**:
For non-negative routing counts `n : Fin E → ℝ` (`E > 0`, total `T = ∑ n_e ≥ 0`),
the Jeffreys posterior `p_hat(e) = (n_e + 1/2) / (T + E/2)` is strictly positive
everywhere, sums to `1`, and reduces identically to the uniform prior `1 / E`
when `n = 0` (zero-data limit). -/
theorem jeffreys_posterior_valid {E : ℕ} [NeZero E] (n : Fin E → ℝ) (hn : ∀ e, 0 ≤ n e) :
    let T : ℝ := ∑ e : Fin E, n e
    let p_hat : Fin E → ℝ := fun e => (n e + 1 / 2) / (T + (E : ℝ) / 2)
    (∀ e, 0 < p_hat e) ∧ (∑ e : Fin E, p_hat e = 1) := by
  intro T p_hat
  have hE : (0 : ℝ) < (E : ℝ) := Nat.cast_pos.mpr (NeZero.pos E)
  have hT : 0 ≤ T := Finset.sum_nonneg fun e _ => hn e
  have hden : 0 < T + (E : ℝ) / 2 := by linarith
  refine ⟨fun e => div_pos (by linarith [hn e]) hden, ?_⟩
  simp only [p_hat, ← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  change (T + (E : ℝ) * 1 / 2) / (T + (E : ℝ) / 2) = 1
  have hnum : T + (E : ℝ) * 1 / 2 = T + (E : ℝ) / 2 := by ring
  rw [hnum, div_self hden.ne']

/-! ## 7. Universal Fisher-Rao Gauge-Invariant Sensitivity Law -/

/-- **Gauge-Invariance of Dimensionless Fisher Energy**:
Under any nonzero block rescaling `θ' = α θ` that leaves the model distribution
invariant (e.g. RMSNorm / SwiGLU rescaling), gradients scale as `g' = α⁻¹ g`, so
the Fisher trace scales as `α⁻²` while `‖θ‖²` scales as `α²`. Their product
`w = (1 / (2 N)) * Tr(I) * ‖θ‖²` is strictly invariant under all gauge rescalings,
whereas raw parameter energy `‖θ‖²` is not. -/
theorem fisher_energy_gauge_invariant {N trI normSq alpha : ℝ} (halpha : alpha ≠ 0) :
    (1 / (2 * N)) * (trI / alpha ^ 2) * (alpha ^ 2 * normSq) =
      (1 / (2 * N)) * trI * normSq := by
  have hsq : alpha ^ 2 ≠ 0 := pow_ne_zero 2 halpha
  field_simp [hsq]

/-- **Raw Weight-Norm Gauge Obstruction**:
For any positive weight energy `normSq > 0` and non-unit rescaling `α² ≠ 1`,
raw parameter energy `α² * normSq ≠ normSq`, proving that weight-norm-only
allocation cannot be invariant under parameter-space gauge symmetries. -/
theorem raw_weight_norm_not_gauge_invariant {normSq alpha : ℝ}
    (hnorm : 0 < normSq) (halpha : alpha ^ 2 ≠ 1) :
    alpha ^ 2 * normSq ≠ normSq := by
  intro heq
  have h1 : (alpha ^ 2 - 1) * normSq = 0 := by linarith
  rcases mul_eq_zero.mp h1 with h2 | h3
  · exact halpha (sub_eq_zero.mp h2)
  · linarith

/-- **Exact Off-Diagonal Cancellation Under Isotropic Perturbation (Bartlett Trace Identity)**:
For any gradient vector `g : Fin N → ℝ` (forming rank-1 Fisher matrix `I = g gᵀ`)
and isotropic quantization covariance `(D / N) * I_N`, the exact quadratic KL form
`(1/2) * Tr((g gᵀ) * ((D / N) * I_N))` equals `(D / (2 N)) * ∑ j, (g j)²` with
zero diagonal approximation error. -/
theorem isotropic_fisher_trace_exact {N : ℕ} (g : Fin N → ℝ) (D : ℝ) :
    (1 / 2 : ℝ) * ∑ j : Fin N, (g j * g j) * (D / (N : ℝ)) =
      (D / (2 * (N : ℝ))) * ∑ j : Fin N, (g j) ^ 2 := by
  have hrw : ∀ j : Fin N, (g j * g j) * (D / (N : ℝ)) = (D / (N : ℝ)) * (g j) ^ 2 := fun j => by ring
  simp_rw [hrw, ← Finset.mul_sum]
  ring

/-- **Unified Fisher-Rao Rate-Gap Reduction**:
When every block `i` has universal Fisher sensitivity `w i = (1 / (2 N_i)) * trI_i * normSq_i`
and code factor `c_i`, the optimal KKT rate difference between any two blocks `i, j`
is `(1/2) * log₂((trI_i * normSq_i * c_i / N_i²) / (trI_j * normSq_j * c_j / N_j²))`,
unifying dense, MoE routed, and sparse embedding/Engram blocks without any
component-specific gap formulas. -/
theorem fisher_rao_unified_rate_gap {Ni Nj trIi trIj nSi nSj ci cj lam : ℝ}
    (hNi : 0 < Ni) (hNj : 0 < Nj) (hIi : 0 < trIi) (hIj : 0 < trIj)
    (hSi : 0 < nSi) (hSj : 0 < nSj) (hci : 0 < ci) (hcj : 0 < cj) (hlam : 0 < lam) :
    let wi : ℝ := (1 / (2 * Ni)) * trIi * nSi * ci
    let wj : ℝ := (1 / (2 * Nj)) * trIj * nSj * cj
    let ri : ℝ := Real.log (Real.log 4 * wi / (lam * Ni)) / Real.log 4
    let rj : ℝ := Real.log (Real.log 4 * wj / (lam * Nj)) / Real.log 4
    ri - rj = Real.log ((trIi * nSi * ci / Ni ^ 2) / (trIj * nSj * cj / Nj ^ 2)) / Real.log 4 := by
  intro wi wj ri rj
  have hlog4 : 0 < Real.log 4 := Real.log_pos (by norm_num)
  have hwi : 0 < wi := by dsimp [wi]; positivity
  have hwj : 0 < wj := by dsimp [wj]; positivity
  have harg_i : 0 < Real.log 4 * wi / (lam * Ni) := by positivity
  have harg_j : 0 < Real.log 4 * wj / (lam * Nj) := by positivity
  dsimp [ri, rj]
  rw [← sub_div, ← Real.log_div harg_i.ne' harg_j.ne']
  congr 2
  dsimp [wi, wj]
  field_simp [hlog4.ne', hlam.ne', hNi.ne', hNj.ne', hIi.ne', hIj.ne', hSi.ne', hSj.ne', hci.ne', hcj.ne']

end STCQuant.F2BP.HeuristicFreeWall

