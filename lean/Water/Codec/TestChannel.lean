import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Convex.SpecificFunctions.Pow
import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic
import Water.Allocation.Lagrangian

/-!
# Test-Channel Geometry, Shrinkage, and Anisotropic Fisher Debiasing

Unifies the backward test-channel ceiling, MMSE variance shrinkage, sub-1-bit
convexity, and zero-bit Anisotropic Fisher debiasing under one Hilbert-space
orthogonal decomposition `x = xHat + e_⊥`:

1. **Gaussian Backward Test Channel**: `test_channel_mse`, `test_channel_energy`,
   `test_channel_orthogonal`, `ideal_rate_monotone`, `distortion_gap_in_bits`.
2. **MMSE Shrinkage & Sub-1-Bit Convexity**: `pruning_secant_strictly_worse_than_shannon`,
   `backward_test_channel_variance_exact`, `variance_inflation_strictly_increases_mse`,
   `norm_preserving_rescale_mse_exact`.
3. **Anisotropic Fisher Debiasing & Low-Rate Barrier**: `debiased_orthogonality_exact`,
   `debiased_mse_exact`, `anisotropic_fisher_debiased_iff`, `debiased_barrier_deriv_and_gt`,
   `debiased_barrier_strict_convex`, `debiased_lagrangian_optimal`.
-/

namespace Water.Codec.TestChannel

open scoped BigOperators
open Finset

/-! ## 1. Gaussian Backward Test Channel -/

section IdealCeiling

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Simulated test-channel reconstruction. -/
noncomputable def channel (D : ℝ) (x z : E) : E :=
  (1 - D) • x + Real.sqrt (D * (1 - D)) • z

theorem test_channel_mse {D : ℝ} (hD0 : 0 ≤ D) (hD1 : D ≤ 1) {x z : E}
    (hxz : inner ℝ x z = 0) (hz : ‖z‖ = ‖x‖) :
    ‖channel D x z - x‖ ^ 2 = D * ‖x‖ ^ 2 := by
  have hs : Real.sqrt (D * (1 - D)) ^ 2 = D * (1 - D) :=
    Real.sq_sqrt (mul_nonneg hD0 (by linarith))
  have h : channel D x z - x = (-D) • x + Real.sqrt (D * (1 - D)) • z := by
    simp only [channel]; module
  rw [h, norm_add_sq_real, inner_smul_left, inner_smul_right, hxz, norm_smul, norm_smul,
    Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs, hs, hz]
  simp
  ring

theorem test_channel_energy {D : ℝ} (hD0 : 0 ≤ D) (hD1 : D ≤ 1) {x z : E}
    (hxz : inner ℝ x z = 0) (hz : ‖z‖ = ‖x‖) :
    ‖channel D x z‖ ^ 2 = (1 - D) * ‖x‖ ^ 2 := by
  have hs : Real.sqrt (D * (1 - D)) ^ 2 = D * (1 - D) :=
    Real.sq_sqrt (mul_nonneg hD0 (by linarith))
  rw [channel, norm_add_sq_real, inner_smul_left, inner_smul_right, hxz, norm_smul, norm_smul,
    Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs, hs, hz]
  simp
  ring

theorem test_channel_orthogonal {D : ℝ} (hD0 : 0 ≤ D) (hD1 : D ≤ 1) {x z : E}
    (hxz : inner ℝ x z = 0) (hz : ‖z‖ = ‖x‖) :
    inner ℝ (channel D x z) (x - channel D x z) = 0 := by
  have hs : Real.sqrt (D * (1 - D)) * Real.sqrt (D * (1 - D)) = D * (1 - D) :=
    Real.mul_self_sqrt (mul_nonneg hD0 (by linarith))
  have h : x - channel D x z = D • x - Real.sqrt (D * (1 - D)) • z := by
    simp only [channel]; module
  have hzx : inner ℝ z x = 0 := by rw [real_inner_comm]; exact hxz
  rw [h, channel]
  simp only [inner_add_left, inner_sub_right, inner_smul_left, inner_smul_right,
    hxz, hzx, real_inner_self_eq_norm_sq, hz]
  simp only [RCLike.conj_to_real]
  linear_combination (-‖x‖ ^ 2) * hs

theorem ideal_rate_monotone {R₁ R₂ : ℝ} (h : R₁ < R₂) :
    (4 : ℝ) ^ (-R₂) < (4 : ℝ) ^ (-R₁) :=
  Real.rpow_lt_rpow_of_exponent_lt (by norm_num) (by linarith)

theorem distortion_gap_in_bits (R Δ : ℝ) :
    (4 : ℝ) ^ (-R) * (4 : ℝ) ^ Δ = (4 : ℝ) ^ (-(R - Δ)) := by
  rw [← Real.rpow_add (by norm_num)]
  ring_nf

end IdealCeiling

/-! ## 2. Sub-1-Bit Convexity and MMSE Shrinkage -/

/-- **Strict convexity gap of pruning vs. fractional-rate coding**:
For any `R ∈ (0, 1)` and any 1-bit distortion `d₁ ≥ 1/4`, the `{0, 1}` pruning
secant `(1 - R) * 1 + R * d₁` is strictly worse than the Shannon Gaussian frontier
`4 ^ (-R)`. -/
theorem pruning_secant_strictly_worse_than_shannon {R d₁ : ℝ}
    (hR0 : 0 < R) (hR1 : R < 1) (hd1 : (1 : ℝ) / 4 ≤ d₁) :
    (4 : ℝ) ^ (-R) < (1 - R) + R * d₁ := by
  have hconv : StrictConvexOn ℝ (Set.Ici (0 : ℝ)) (fun x : ℝ => (4 : ℝ) ^ (-x)) := by
    have h1 : StrictConvexOn ℝ Set.univ (fun x : ℝ => Real.exp (-(Real.log 4) * x)) := by
      have hexp : StrictConvexOn ℝ Set.univ Real.exp := strictConvexOn_exp
      refine ⟨convex_univ, fun x _ y _ hxy a b ha hb hab => ?_⟩
      have hlog : Real.log 4 ≠ 0 := by
        have h4 : (1 : ℝ) < 4 := by norm_num
        exact (Real.log_pos h4).ne'
      have hne : -(Real.log 4) * x ≠ -(Real.log 4) * y := by
        intro heq
        apply hxy
        exact mul_left_cancel₀ (neg_ne_zero.mpr hlog) heq
      have hstep := hexp.2 (Set.mem_univ (-(Real.log 4) * x)) (Set.mem_univ (-(Real.log 4) * y)) hne ha hb hab
      simpa only [smul_eq_mul, mul_add, mul_left_comm, mul_assoc] using hstep
    refine ⟨convex_Ici 0, fun x hx y hy hxy a b ha hb hab => ?_⟩
    have hrew : ∀ z : ℝ, (4 : ℝ) ^ (-z) = Real.exp (-(Real.log 4) * z) := by
      intro z
      rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 4)]
      ring_nf
    simp_rw [hrew]
    exact h1.2 (Set.mem_univ x) (Set.mem_univ y) hxy ha hb hab
  have hstrict := hconv.2 (show (0 : ℝ) ∈ Set.Ici 0 by simp)
    (show (1 : ℝ) ∈ Set.Ici 0 by norm_num) (by norm_num : (0 : ℝ) ≠ 1)
    (by linarith : 0 < 1 - R) hR0 (by ring : (1 - R) + R = 1)
  have hval : (1 - R) • ((4 : ℝ) ^ (-(0 : ℝ))) + R • ((4 : ℝ) ^ (-(1 : ℝ))) =
      (1 - R) + R * ((1 : ℝ) / 4) := by
    simp only [smul_eq_mul, neg_zero, Real.rpow_zero, mul_one]
    rw [show (4 : ℝ) ^ (-(1 : ℝ)) = (1 : ℝ) / 4 by norm_num]
  have harg : (1 - R) • (0 : ℝ) + R • (1 : ℝ) = R := by
    simp [smul_eq_mul]
  rw [harg, hval] at hstrict
  have hmono : (1 - R) + R * ((1 : ℝ) / 4) ≤ (1 - R) + R * d₁ := by
    nlinarith
  exact lt_of_lt_of_le hstrict hmono

/-- **Backward test-channel variance shrinkage identity**:
If a reconstruction `xHat` satisfies MMSE orthogonality
`∑ i, xHat i * (x i - xHat i) = 0`, then `‖xHat‖² + ‖x - xHat‖² = ‖x‖²`. -/
theorem backward_test_channel_variance_exact {ι : Type*} [Fintype ι]
    (x xHat : ι → ℝ)
    (horth : ∑ i : ι, xHat i * (x i - xHat i) = 0) :
    (∑ i : ι, (xHat i) ^ 2) + (∑ i : ι, (x i - xHat i) ^ 2) = ∑ i : ι, (x i) ^ 2 := by
  have hpt : ∀ i : ι, (x i) ^ 2 = (xHat i) ^ 2 + (x i - xHat i) ^ 2 + 2 * (xHat i * (x i - xHat i)) := by
    intro i; ring
  calc
    (∑ i : ι, (xHat i) ^ 2) + (∑ i : ι, (x i - xHat i) ^ 2)
      = (∑ i : ι, (xHat i) ^ 2) + (∑ i : ι, (x i - xHat i) ^ 2) + 2 * (∑ i : ι, xHat i * (x i - xHat i)) := by
          rw [horth, mul_zero, add_zero]
    _ = ∑ i : ι, ((xHat i) ^ 2 + (x i - xHat i) ^ 2 + 2 * (xHat i * (x i - xHat i))) := by
          rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    _ = ∑ i : ι, (x i) ^ 2 := by
          refine Finset.sum_congr rfl fun i _ => (hpt i).symm

/-- **Variance-inflation distortion penalty** (isolated L2 MSE). -/
theorem variance_inflation_strictly_increases_mse {D : ℝ}
    (hD0 : 0 < D) (hD1 : D < 1) :
    D < 2 * (1 - Real.sqrt (1 - D)) := by
  have h1m_pos : 0 < 1 - D := by linarith
  have hs_lt_one : Real.sqrt (1 - D) < 1 := by
    rw [Real.sqrt_lt' (by norm_num : (0 : ℝ) < 1)]
    linarith
  have hs_sq : (Real.sqrt (1 - D)) ^ 2 = 1 - D := Real.sq_sqrt h1m_pos.le
  have hsq_pos : 0 < (1 - Real.sqrt (1 - D)) ^ 2 := sq_pos_of_pos (by linarith)
  nlinarith

/-- **Exact relative MSE formula under norm-preserving rescaling**. -/
theorem norm_preserving_rescale_mse_exact {ι : Type*} [Fintype ι]
    (x xHat : ι → ℝ) (S D : ℝ)
    (hD1 : D < 1)
    (hx : ∑ i : ι, (x i) ^ 2 = S)
    (hxhat : ∑ i : ι, (xHat i) ^ 2 = (1 - D) * S)
    (hdot : ∑ i : ι, x i * xHat i = (1 - D) * S) :
    let α := 1 / Real.sqrt (1 - D)
    ∑ i : ι, (x i - α * xHat i) ^ 2 = 2 * (1 - Real.sqrt (1 - D)) * S := by
  intro α
  have h1m_pos : 0 < 1 - D := by linarith
  have hs_pos : 0 < Real.sqrt (1 - D) := Real.sqrt_pos.mpr h1m_pos
  have hs_sq : (Real.sqrt (1 - D)) ^ 2 = 1 - D := Real.sq_sqrt h1m_pos.le
  have hexp :
      ∑ i : ι, (x i - α * xHat i) ^ 2 =
        (∑ i : ι, (x i) ^ 2) - 2 * α * (∑ i : ι, x i * xHat i) + α ^ 2 * (∑ i : ι, (xHat i) ^ 2) := by
    have hpt : ∀ i : ι, (x i - α * xHat i) ^ 2 =
        (x i) ^ 2 - 2 * α * (x i * xHat i) + α ^ 2 * (xHat i) ^ 2 := fun i => by ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hexp, hx, hdot, hxhat]
  dsimp only [α]
  have h1 : (1 / Real.sqrt (1 - D)) ^ 2 * ((1 - D) * S) = S := by
    field_simp [hs_pos.ne']
    rw [hs_sq]
  have h2 : 2 * (1 / Real.sqrt (1 - D)) * ((1 - D) * S) = 2 * Real.sqrt (1 - D) * S := by
    field_simp [hs_pos.ne']
    rw [hs_sq]
  linarith

/-! ## 3. Anisotropic Fisher Debiasing and the Low-Rate Barrier -/

/-- **Exact radial unbiasedness of the zero-bit debiased estimator**:
`xTilde = (1 / (1 - ρ)) * xHat` satisfies `⟨xTilde - x, x⟩ = 0`. -/
theorem debiased_orthogonality_exact {ι : Type*} [Fintype ι]
    (x xHat : ι → ℝ) (S ρ : ℝ)
    (hρ1 : ρ < 1)
    (hx : ∑ i : ι, (x i) ^ 2 = S)
    (hdot : ∑ i : ι, x i * xHat i = (1 - ρ) * S) :
    let α := 1 / (1 - ρ)
    ∑ i : ι, (α * xHat i - x i) * x i = 0 := by
  intro α
  have h1m : 1 - ρ ≠ 0 := by linarith
  have hexp :
      ∑ i : ι, (α * xHat i - x i) * x i =
        α * (∑ i : ι, x i * xHat i) - ∑ i : ι, (x i) ^ 2 := by
    have hpt : ∀ i : ι, (α * xHat i - x i) * x i = α * (x i * xHat i) - (x i) ^ 2 :=
      fun i => by ring
    simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hexp, hdot, hx]
  dsimp only [α]
  field_simp [h1m]
  ring

/-- **Exact squared error of the zero-bit debiased estimator**: `(ρ / (1 - ρ)) * S`. -/
theorem debiased_mse_exact {ι : Type*} [Fintype ι]
    (x xHat : ι → ℝ) (S ρ : ℝ)
    (hρ1 : ρ < 1)
    (hx : ∑ i : ι, (x i) ^ 2 = S)
    (hxhat : ∑ i : ι, (xHat i) ^ 2 = (1 - ρ) * S)
    (hdot : ∑ i : ι, x i * xHat i = (1 - ρ) * S) :
    let α := 1 / (1 - ρ)
    ∑ i : ι, (α * xHat i - x i) ^ 2 = (ρ / (1 - ρ)) * S := by
  intro α
  have h1m : 1 - ρ ≠ 0 := by linarith
  have hexp :
      ∑ i : ι, (α * xHat i - x i) ^ 2 =
        α ^ 2 * (∑ i : ι, (xHat i) ^ 2) - 2 * α * (∑ i : ι, x i * xHat i) +
          ∑ i : ι, (x i) ^ 2 := by
    have hpt : ∀ i : ι, (α * xHat i - x i) ^ 2 =
        α ^ 2 * (xHat i) ^ 2 - 2 * α * (x i * xHat i) + (x i) ^ 2 := fun i => by ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hexp, hxhat, hdot, hx]
  dsimp only [α]
  field_simp [h1m]
  ring

/-- **Exact Anisotropic Fisher Dominance Criterion**:
Debiased reconstruction strictly beats MMSE iff `fW > ((2 - ρ) / (1 - ρ)) * fBar`. -/
theorem anisotropic_fisher_debiased_iff {S ρ fBar fW : ℝ}
    (hS : 0 < S) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) :
    (ρ / (1 - ρ)) * fBar * S < (ρ * (1 - ρ) * fBar + ρ ^ 2 * fW) * S ↔
      ((2 - ρ) / (1 - ρ)) * fBar < fW := by
  have h1m : 0 < 1 - ρ := by linarith
  have hdiff :
      (ρ * (1 - ρ) * fBar + ρ ^ 2 * fW) * S - (ρ / (1 - ρ)) * fBar * S =
        (ρ ^ 2 * S) * (fW - ((2 - ρ) / (1 - ρ)) * fBar) := by
    field_simp [h1m.ne']
    ring
  have hρ2S : 0 < ρ ^ 2 * S := mul_pos (sq_pos_of_pos hρ0) hS
  constructor
  · intro hlt
    have hpos : 0 < (ρ ^ 2 * S) * (fW - ((2 - ρ) / (1 - ρ)) * fBar) := by linarith
    have hsub : 0 < fW - ((2 - ρ) / (1 - ρ)) * fBar := pos_of_mul_pos_right hpos hρ2S.le
    linarith
  · intro hfw
    have hpos : 0 < (ρ ^ 2 * S) * (fW - ((2 - ρ) / (1 - ρ)) * fBar) :=
      mul_pos hρ2S (by linarith)
    linarith

/-- **Debiased distortion barrier derivative**: `d/dρ (ρ / (1 - ρ)) = 1 / (1 - ρ)^2 > 1`. -/
theorem debiased_barrier_deriv_and_gt {ρ : ℝ} (hρ0 : 0 < ρ) (hρ1 : ρ < 1) :
    HasDerivAt (fun u : ℝ => u / (1 - u)) (1 / (1 - ρ) ^ 2) ρ ∧
      (1 : ℝ) < 1 / (1 - ρ) ^ 2 := by
  have h1m_pos : 0 < 1 - ρ := by linarith
  have h1m_lt1 : 1 - ρ < 1 := by linarith
  constructor
  · have hd : HasDerivAt (fun u : ℝ => u / (1 - u))
        ((1 * (1 - ρ) - ρ * (-1)) / (1 - ρ) ^ 2) ρ := by
      have hnum : HasDerivAt (fun u : ℝ => u) 1 ρ := hasDerivAt_id ρ
      have hden : HasDerivAt (fun u : ℝ => 1 - u) (-1) ρ := by
        simpa using (hasDerivAt_id ρ).const_sub (1 : ℝ)
      exact hnum.div hden h1m_pos.ne'
    convert hd using 1
    ring
  · rw [one_lt_div (sq_pos_of_pos h1m_pos)]
    nlinarith

/-- **Strict convexity of the debiased distortion barrier `ρ ↦ ρ / (1 - ρ)` on `[0, 1)`**. -/
theorem debiased_barrier_strict_convex {ρ₁ ρ₂ t : ℝ}
    (_h10 : 0 ≤ ρ₁) (h12 : ρ₁ < ρ₂) (h21 : ρ₂ < 1)
    (ht0 : 0 < t) (ht1 : t < 1) :
    let ρt := (1 - t) * ρ₁ + t * ρ₂
    ρt / (1 - ρt) < (1 - t) * (ρ₁ / (1 - ρ₁)) + t * (ρ₂ / (1 - ρ₂)) := by
  intro ρt
  have h1m1 : 0 < 1 - ρ₁ := by linarith
  have h1m2 : 0 < 1 - ρ₂ := by linarith
  have h1mt : 0 < 1 - ρt := by
    dsimp only [ρt]
    nlinarith
  have h1mt' : 1 - ((1 - t) * ρ₁ + t * ρ₂) ≠ 0 := h1mt.ne'
  have hdiff :
      (1 - t) * (ρ₁ / (1 - ρ₁)) + t * (ρ₂ / (1 - ρ₂)) - ρt / (1 - ρt) =
        t * (1 - t) * (ρ₂ - ρ₁) ^ 2 / ((1 - ρ₁) * (1 - ρ₂) * (1 - ρt)) := by
    dsimp only [ρt]
    field_simp [h1m1.ne', h1m2.ne', h1mt']
    ring
  have hnum : 0 < t * (1 - t) * (ρ₂ - ρ₁) ^ 2 := by
    have h1mt_pos : 0 < 1 - t := by linarith
    have hsq : 0 < (ρ₂ - ρ₁) ^ 2 := sq_pos_of_pos (by linarith)
    exact mul_pos (mul_pos ht0 h1mt_pos) hsq
  have hden : 0 < (1 - ρ₁) * (1 - ρ₂) * (1 - ρt) :=
    mul_pos (mul_pos h1m1 h1m2) h1mt
  have hpos : 0 < t * (1 - t) * (ρ₂ - ρ₁) ^ 2 / ((1 - ρ₁) * (1 - ρ₂) * (1 - ρt)) :=
    div_pos hnum hden
  linarith

/-- **Debiased Everett Optimality**. -/
theorem debiased_lagrangian_optimal {ι : Type*} [Fintype ι] {O : ι → Type*}
    (w E : ι → ℝ) (ρ r : ∀ i, O i → ℝ) (μ : ℝ) (hμ : 0 ≤ μ) (c : ∀ i, O i)
    (hc : ∀ i (o : O i),
      w i * E i * (ρ i (c i) / (1 - ρ i (c i))) + μ * r i (c i) ≤
        w i * E i * (ρ i o / (1 - ρ i o)) + μ * r i o)
    (c' : ∀ i, O i) (hr : ∑ i, r i (c' i) ≤ ∑ i, r i (c i)) :
    ∑ i, w i * E i * (ρ i (c i) / (1 - ρ i (c i))) ≤
      ∑ i, w i * E i * (ρ i (c' i) / (1 - ρ i (c' i))) :=
  Water.Allocation.Lagrangian.lagrangian_choice_optimal
    (fun i o => w i * E i * (ρ i o / (1 - ρ i o))) r μ hμ c hc c' hr

end Water.Codec.TestChannel
