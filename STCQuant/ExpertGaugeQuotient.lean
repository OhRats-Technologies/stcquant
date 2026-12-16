import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-! # Cross-Expert Gauge-Aligned Quotient Morphism

Formalizes the exact symmetry group and rate-distortion reduction for factoring a shared
layer centroid `W̄` out of routed SwiGLU experts `W_e = W̄ + Δ_e`:

1. `swiglu_gauge_invariance`: a SwiGLU MLP `∑ j, act(g_j) * u_j * v_j` is strictly
   invariant under the semidirect-product gauge group `Perm J ⋉ (J → ℝˣ)` acting by
   permuting hidden neurons `j ↦ π j`, scaling the `up` projection by `α j`, and
   scaling the `down` projection by `(α j)⁻¹` (including sign flips `α j = -1`).
2. `centroid_residual_pythagoras`: for any finite family of `E` expert weight vectors
   `W : Fin E → (K → ℝ)` with layer centroid `W̄ k = (1/E) ∑ e, W e k`,
   `∑ e, ∑ k, (W e k)² = E * ∑ k, (W̄ k)² + ∑ e, ∑ k, (W e k - W̄ k)²`.
3. `residual_energy_strict_drop`: whenever the centroid `W̄` is nonzero, the residual
   energy `∑ e, ‖W_e - W̄‖²` is strictly less than the raw energy `∑ e, ‖W_e‖²`.
4. `quotient_rate_reduction`: if residual coding reduces per-expert energy by factor
   `γ ∈ (0, 1]` (`∑ ‖Δ_e‖² = γ ∑ ‖W_e‖²`), then coding `Δ_e` at reduced rate
   `R - log₄(1/γ)` attains the exact same distortion as coding `W_e` at rate `R`.
5. `shared_centroid_factorization`: for any active expert weights `c_s`,
   `∑ s, c_s * ((W̄ + Δ_{e_s}) x) = (∑ s, c_s) * (W̄ x) + ∑ s, c_s * (Δ_{e_s} x)`,
   evaluating the shared centroid once per layer instead of once per active expert.
-/

namespace STCQuant.ExpertGaugeQuotient

open scoped BigOperators
open Finset

/-- SwiGLU expert evaluation for one output coordinate:
`∑ j, act(g j) * u j * v j`. -/
def swigluEval {J : Type*} [Fintype J] (act : ℝ → ℝ) (g u v : J → ℝ) : ℝ :=
  ∑ j, act (g j) * u j * v j

/-- **Exact SwiGLU gauge invariance (`Perm J ⋉ (J → ℝˣ)`)**:
Permuting hidden neurons by `π` and rescaling `u_j ↦ α_j * u_{π j}`,
`v_j ↦ (α_j)⁻¹ * v_{π j}` (with `α_j ≠ 0`) leaves the expert output bit-exact identical. -/
theorem swiglu_gauge_invariance {J : Type*} [Fintype J]
    (act : ℝ → ℝ) (g u v : J → ℝ) (π : Equiv.Perm J) (α : J → ℝ)
    (hα : ∀ j, α j ≠ 0) :
    swigluEval act (fun j => g (π j)) (fun j => α j * u (π j)) (fun j => (α j)⁻¹ * v (π j)) =
      swigluEval act g u v := by
  unfold swigluEval
  have hcancel : ∀ j : J,
      act (g (π j)) * (α j * u (π j)) * ((α j)⁻¹ * v (π j)) =
      act (g (π j)) * u (π j) * v (π j) := by
    intro j
    have hj := hα j
    field_simp
  simp_rw [hcancel]
  exact Equiv.sum_comp π (fun j => act (g j) * u j * v j)

/-- **Pythagorean energy decomposition around the layer centroid**:
`∑ e, ∑ k, (W e k)² = |E| * ∑ k, (W̄ k)² + ∑ e, ∑ k, (W e k - W̄ k)²`. -/
theorem centroid_residual_pythagoras {E K : Type*} [Fintype E] [Fintype K] [Nonempty E]
    (W : E → K → ℝ) :
    let n : ℝ := (Fintype.card E : ℝ)
    let Wbar : K → ℝ := fun k => (∑ e, W e k) / n
    (∑ e, ∑ k, (W e k) ^ 2) =
      n * (∑ k, (Wbar k) ^ 2) + ∑ e, ∑ k, (W e k - Wbar k) ^ 2 := by
  intro n Wbar
  have hn : n ≠ 0 := by
    simp only [n]
    exact_mod_cast Fintype.card_ne_zero
  rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ) (f := fun e k => (W e k) ^ 2)]
  rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ) (f := fun e k => (W e k - Wbar k) ^ 2)]
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  have hsum : ∑ e : E, W e k = n * Wbar k := by
    simp only [Wbar]
    field_simp
  have hexp : ∑ e : E, (W e k - Wbar k) ^ 2 =
      (∑ e : E, (W e k) ^ 2) - 2 * Wbar k * (∑ e : E, W e k) + n * (Wbar k) ^ 2 := by
    have h1 : ∀ e : E, (W e k - Wbar k) ^ 2 =
        (W e k) ^ 2 - 2 * Wbar k * W e k + (Wbar k) ^ 2 := fun e => by ring
    simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
             Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    simp only [n]
  rw [hexp, hsum]
  ring

/-- **Strict energy reduction from a nonzero centroid**:
If `W̄` has positive energy, then the residual energy `∑ ‖W_e - W̄‖²` is strictly less
than the raw energy `∑ ‖W_e‖²`. -/
theorem residual_energy_strict_drop {E K : Type*} [Fintype E] [Fintype K] [Nonempty E]
    (W : E → K → ℝ)
    (hpos : 0 < ∑ k, ((∑ e, W e k) / (Fintype.card E : ℝ)) ^ 2) :
    (∑ e, ∑ k, (W e k - (∑ e', W e' k) / (Fintype.card E : ℝ)) ^ 2) <
      ∑ e, ∑ k, (W e k) ^ 2 := by
  have hpyth := centroid_residual_pythagoras W
  have hn : (0 : ℝ) < (Fintype.card E : ℝ) := by exact_mod_cast Fintype.card_pos (α := E)
  have hterm : 0 < (Fintype.card E : ℝ) * ∑ k, ((∑ e, W e k) / (Fintype.card E : ℝ)) ^ 2 :=
    mul_pos hn hpos
  linarith

/-- **Exact quotient rate-distortion savings**:
If factoring out the gauge-aligned centroid leaves residual energy fraction `γ ∈ (0, 1]`,
then coding the residuals at rate `R - log₄(1/γ)` achieves the exact same distortion as
coding the raw experts at rate `R`. -/
theorem quotient_rate_reduction (E_raw γ R : ℝ) (hγ : 0 < γ) :
    let dR : ℝ := Real.log (1 / γ) / Real.log 4
    (γ * E_raw) * (4 : ℝ) ^ (-(R - dR)) = E_raw * (4 : ℝ) ^ (-R) := by
  intro dR
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have hlog4 : Real.log 4 ≠ 0 := (Real.log_pos (by norm_num : (1 : ℝ) < 4)).ne'
  have hpow : (4 : ℝ) ^ dR = 1 / γ := by
    rw [Real.rpow_def_of_pos h4pos]
    have hmul : Real.log 4 * dR = Real.log (1 / γ) := by
      simp only [dR]; field_simp
    rw [hmul, Real.exp_log (div_pos one_pos hγ)]
  have hsplit : (4 : ℝ) ^ (-(R - dR)) = (4 : ℝ) ^ dR * (4 : ℝ) ^ (-R) := by
    rw [← Real.rpow_add h4pos]
    congr 1; ring
  rw [hsplit, hpow]
  have hγ_ne : γ ≠ 0 := hγ.ne'
  field_simp

/-- **Runtime amortization of the shared centroid**:
For any active experts `e_s` with routing weights `c_s`, factoring `W_{e_s} = W̄ + Δ_{e_s}`
allows evaluating the shared centroid output `y_bar` once per layer and scaling by `∑ c_s`. -/
theorem shared_centroid_factorization {S : Type*} [Fintype S]
    (c : S → ℝ) (y_bar : ℝ) (dy : S → ℝ) :
    (∑ s, c s * (y_bar + dy s)) = (∑ s, c s) * y_bar + ∑ s, c s * dy s := by
  simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul]

end STCQuant.ExpertGaugeQuotient
