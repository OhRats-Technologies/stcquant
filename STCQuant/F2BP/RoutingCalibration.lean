import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Tactic

/-!
# Calibrated soft-boundary routing

Soft-boundary routing replaces the hard top-`k` indicator `Z* = 1[M* > 0]` of the
reference margin `M*` between experts `k` and `k + 1` by a weight `z`. Under squared
loss the posterior `q = P(M* > 0 | M)` is optimal. For a location family of margin
noise with scale `s`, `q = F (M / s)` with `F` strictly increasing (`F = Φ` for
Gaussian noise). This file proves which scale is optimal and how it evolves with depth.

1. `bayes_routing_risk_decomposition`, `calibrated_posterior_unique_minimizer`:
   aggregated over any finite set of token-layer boundaries, the risk equals the
   Bayes floor `∑ π q (1 - q)` plus `∑ π (z - q)²`; the floor is attained iff
   `z = q` at every boundary.
2. `strictMono_scale_injective`: for `M ≠ 0` the scale is identified by the
   posterior: `F (M / c) = F (M / s)` forces `c = s`.
3. `no_global_scale_attains_bayes_floor`: if two boundaries with nonzero margins
   have different true scales, no single constant `c` attains the floor.
   `layerwise_scale_attains_bayes_floor`: a scale indexed by layer attains it
   whenever the true scale is a function of the layer.
4. `soft_blend_residual_second_moment`: the calibrated blend leaves the residual
   `(Z* - q) Δy` with second moment exactly `q (1 - q) ‖Δy‖²`; this is the energy
   the blend injects into the next layer.
5. `uncorrelated_error_energy_additive`: pairwise uncorrelated error sources add in
   energy (Pythagoras in the `L²` inner product space of random vectors).
6. `accumulated_error_closed_form`, `accumulated_error_monotone`,
   `accumulated_error_strict_step`: the error energy recursion
   `V (L+1) = ρ L * V L + U L` has the closed form
   `V L = (∏ ρ) V 0 + ∑ (∏ ρ) U`, and is nondecreasing (strictly where `U L > 0`)
   when every gain `ρ L ≥ 1`.

Together: the optimal margin-noise scale at layer `L` for pair `(a, b)` is
`s² = Δwᵀ Σ_L Δw` with `Δw = γ ⊙ (w_a - w_b)`; with isotropic router-input error
of energy `V L` it is `s² = (V L / ‖x_L‖²) (1 - 1/d) ‖Δw‖²`, and `V` follows the
recursion of item 6 with `U L` the fresh codec energy plus the blend residual of
item 4. Isotropy and the gains `ρ L` are modelling hypotheses, not proved here.
-/

namespace STCQuant.F2BP.RoutingCalibration

open scoped BigOperators
open Finset

/-- Aggregated soft-routing risk splits into the Bayes floor plus calibration excess. -/
theorem bayes_routing_risk_decomposition {ι : Type*} (s : Finset ι) (π q z : ι → ℝ) :
    ∑ i ∈ s, π i * (q i * (z i - 1) ^ 2 + (1 - q i) * z i ^ 2) =
      ∑ i ∈ s, π i * (q i * (1 - q i)) + ∑ i ∈ s, π i * (z i - q i) ^ 2 := by
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun i _ => by ring)

/-- The Bayes floor is a lower bound for every soft-routing rule. -/
theorem bayes_routing_floor_le {ι : Type*} (s : Finset ι) (π q z : ι → ℝ)
    (hπ : ∀ i ∈ s, 0 ≤ π i) :
    ∑ i ∈ s, π i * (q i * (1 - q i)) ≤
      ∑ i ∈ s, π i * (q i * (z i - 1) ^ 2 + (1 - q i) * z i ^ 2) := by
  rw [bayes_routing_risk_decomposition]
  have : 0 ≤ ∑ i ∈ s, π i * (z i - q i) ^ 2 :=
    Finset.sum_nonneg (fun i hi => mul_nonneg (hπ i hi) (sq_nonneg _))
  linarith

/-- The floor is attained iff the rule equals the posterior at every boundary. -/
theorem calibrated_posterior_unique_minimizer {ι : Type*} (s : Finset ι) (π q z : ι → ℝ)
    (hπ : ∀ i ∈ s, 0 < π i) :
    (∑ i ∈ s, π i * (q i * (z i - 1) ^ 2 + (1 - q i) * z i ^ 2) =
        ∑ i ∈ s, π i * (q i * (1 - q i))) ↔ ∀ i ∈ s, z i = q i := by
  rw [bayes_routing_risk_decomposition]
  constructor
  · intro h i hi
    have h0 : ∑ i ∈ s, π i * (z i - q i) ^ 2 = 0 := by linarith
    have hnn : ∀ i ∈ s, 0 ≤ π i * (z i - q i) ^ 2 :=
      fun i hi => mul_nonneg (hπ i hi).le (sq_nonneg _)
    have hi0 := (Finset.sum_eq_zero_iff_of_nonneg hnn).1 h0 i hi
    have hsq : (z i - q i) ^ 2 = 0 := by
      rcases mul_eq_zero.1 hi0 with h | h
      · exact absurd h (hπ i hi).ne'
      · exact h
    have : z i - q i = 0 := by simpa using hsq
    linarith
  · intro h
    have : ∑ i ∈ s, π i * (z i - q i) ^ 2 = 0 :=
      Finset.sum_eq_zero (fun i hi => by rw [h i hi]; ring)
    linarith

/-- A strictly monotone posterior family identifies the noise scale from any nonzero margin. -/
theorem strictMono_scale_injective {F : ℝ → ℝ} (hF : StrictMono F) {M s c : ℝ}
    (hM : M ≠ 0) (hs : 0 < s) (hc : 0 < c) (h : F (M / c) = F (M / s)) : c = s := by
  have h1 : M / c = M / s := hF.injective h
  rw [div_eq_div_iff hc.ne' hs.ne'] at h1
  exact (mul_left_cancel₀ hM h1).symm

/-- One global scale cannot be calibrated at two boundaries with different true scales. -/
theorem no_global_scale_attains_bayes_floor {ι : Type*} (s : Finset ι) (π M σ : ι → ℝ)
    {F : ℝ → ℝ} (hF : StrictMono F) (hπ : ∀ i ∈ s, 0 < π i) (hσ : ∀ i ∈ s, 0 < σ i)
    {i j : ι} (hi : i ∈ s) (hj : j ∈ s) (hMi : M i ≠ 0) (hMj : M j ≠ 0)
    (hij : σ i ≠ σ j) {c : ℝ} (hc : 0 < c) :
    ∑ k ∈ s, π k * (F (M k / σ k) * (1 - F (M k / σ k))) <
      ∑ k ∈ s, π k * (F (M k / σ k) * (F (M k / c) - 1) ^ 2 +
        (1 - F (M k / σ k)) * F (M k / c) ^ 2) := by
  refine lt_of_le_of_ne
    (bayes_routing_floor_le s π (fun k => F (M k / σ k)) (fun k => F (M k / c))
      (fun k hk => (hπ k hk).le)) ?_
  intro heq
  have hall := (calibrated_posterior_unique_minimizer s π (fun k => F (M k / σ k))
    (fun k => F (M k / c)) hπ).1 heq.symm
  have hci := strictMono_scale_injective hF hMi (hσ i hi) hc (hall i hi)
  have hcj := strictMono_scale_injective hF hMj (hσ j hj) hc (hall j hj)
  exact hij (hci.symm.trans hcj)

/-- A layer-indexed scale attains the floor when the true scale depends only on the layer. -/
theorem layerwise_scale_attains_bayes_floor {ι Λ : Type*} (s : Finset ι) (π M σ : ι → ℝ)
    (F : ℝ → ℝ) (layer : ι → Λ) (σL : Λ → ℝ) (hσ : ∀ i ∈ s, σ i = σL (layer i)) :
    ∑ k ∈ s, π k * (F (M k / σ k) * (F (M k / σL (layer k)) - 1) ^ 2 +
        (1 - F (M k / σ k)) * F (M k / σL (layer k)) ^ 2) =
      ∑ k ∈ s, π k * (F (M k / σ k) * (1 - F (M k / σ k))) :=
  Finset.sum_congr rfl (fun k hk => by rw [← hσ k hk]; ring)

/-- The calibrated blend leaves residual second moment `q (1 - q) ‖Δy‖²`. -/
theorem soft_blend_residual_second_moment {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (q : ℝ) (Δy : E) :
    q * ‖(1 - q) • Δy‖ ^ 2 + (1 - q) * ‖(0 - q) • Δy‖ ^ 2 = q * (1 - q) * ‖Δy‖ ^ 2 := by
  rw [norm_smul, norm_smul, mul_pow, mul_pow, Real.norm_eq_abs, Real.norm_eq_abs,
    sq_abs, sq_abs]
  ring

/-- Pairwise uncorrelated error sources add in energy. -/
theorem uncorrelated_error_energy_additive {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {ι : Type*} [DecidableEq ι] (s : Finset ι) (ξ : ι → E)
    (horth : ∀ i ∈ s, ∀ j ∈ s, i ≠ j → inner ℝ (ξ i) (ξ j) = 0) :
    ‖∑ i ∈ s, ξ i‖ ^ 2 = ∑ i ∈ s, ‖ξ i‖ ^ 2 := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    have hin : inner ℝ (ξ a) (∑ i ∈ s, ξ i) = 0 := by
      rw [inner_sum]
      refine Finset.sum_eq_zero (fun j hj => ?_)
      refine horth a (mem_insert_self a s) j (mem_insert_of_mem hj) ?_
      rintro rfl
      exact ha hj
    rw [norm_add_sq_real, hin,
      ih (fun i hi j hj hij => horth i (mem_insert_of_mem hi) j (mem_insert_of_mem hj) hij)]
    ring

/-- Closed form of the error energy recursion `V (L+1) = ρ L * V L + U L`. -/
theorem accumulated_error_closed_form (ρ U V : ℕ → ℝ)
    (hrec : ∀ L, V (L + 1) = ρ L * V L + U L) (L : ℕ) :
    V L = (∏ j ∈ range L, ρ j) * V 0 +
      ∑ l ∈ range L, (∏ j ∈ Ico (l + 1) L, ρ j) * U l := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [hrec L, ih, prod_range_succ, sum_range_succ]
    have hsum : ∑ l ∈ range L, (∏ j ∈ Ico (l + 1) (L + 1), ρ j) * U l =
        ρ L * ∑ l ∈ range L, (∏ j ∈ Ico (l + 1) L, ρ j) * U l := by
      rw [mul_sum]
      refine Finset.sum_congr rfl (fun l hl => ?_)
      rw [prod_Ico_succ_top (Nat.succ_le_of_lt (mem_range.1 hl))]
      ring
    rw [hsum, Ico_self, prod_empty]
    ring

/-- With gains at least one and nonnegative fresh error, error energy never decreases with depth. -/
theorem accumulated_error_monotone (ρ U V : ℕ → ℝ)
    (hrec : ∀ L, V (L + 1) = ρ L * V L + U L) (hV0 : 0 ≤ V 0)
    (hρ : ∀ L, 1 ≤ ρ L) (hU : ∀ L, 0 ≤ U L) : Monotone V := by
  have hnn : ∀ L, 0 ≤ V L := by
    intro L
    induction L with
    | zero => exact hV0
    | succ L ih =>
      rw [hrec L]
      exact add_nonneg (mul_nonneg (le_trans zero_le_one (hρ L)) ih) (hU L)
  refine monotone_nat_of_le_succ (fun L => ?_)
  rw [hrec L]
  nlinarith [hρ L, hU L, hnn L]

/-- Every layer that injects fresh error strictly raises the accumulated energy. -/
theorem accumulated_error_strict_step (ρ U V : ℕ → ℝ)
    (hrec : ∀ L, V (L + 1) = ρ L * V L + U L) (L : ℕ) (hVL : 0 ≤ V L)
    (hρ : 1 ≤ ρ L) (hU : 0 < U L) : V L < V (L + 1) := by
  rw [hrec L]
  nlinarith

end STCQuant.F2BP.RoutingCalibration
