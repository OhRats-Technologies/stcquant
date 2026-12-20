import Mathlib

/-! # Softmax KL under bounded logit perturbations

For a distribution `p` with `p_i > 0` and a logit perturbation `Δ` with every
`Δ_i ∈ [a, b]`, `KL(p ‖ softmax(log p + Δ)) ≤ (b - a)² / 8` (Hoeffding's lemma). No
Gaussian or small-perturbation hypothesis enters. Popoviciu's inequality bounds the
variance that the proof integrates.
-/

open scoped BigOperators
open Finset

namespace Water.SoftmaxKL

/-- **Popoviciu variance inequality on `[a, b]`.**
    For any probability weights `q_i ≥ 0`, `∑ q_i = 1` and values `X_i ∈ [a, b]`,
      `∑ q_i X_i² - (∑ q_i X_i)² ≤ (b - a)² / 4`. -/
theorem popoviciu_variance_bound {N : ℕ} (q X : Fin N → ℝ)
    (hq_nn : ∀ i, 0 ≤ q i) (hq_sum : ∑ i, q i = 1)
    {a b : ℝ} (hX : ∀ i, a ≤ X i ∧ X i ≤ b) :
    (∑ i, q i * (X i) ^ 2) - (∑ i, q i * X i) ^ 2 ≤ (b - a) ^ 2 / 4 := by
  set m := (a + b) / 2
  set μ := ∑ i, q i * X i
  have hvar_eq : (∑ i, q i * (X i - m) ^ 2) =
      ((∑ i, q i * (X i) ^ 2) - μ ^ 2) + (μ - m) ^ 2 := by
    have h1 : ∀ i : Fin N, q i * (X i - m) ^ 2 =
        q i * (X i) ^ 2 - 2 * m * (q i * X i) + m ^ 2 * q i := fun i => by ring
    simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hq_sum]
    change (∑ i, q i * (X i) ^ 2) - 2 * m * μ + m ^ 2 * 1 =
      ((∑ i, q i * (X i) ^ 2) - μ ^ 2) + (μ - m) ^ 2
    ring
  have hle_m : (∑ i, q i * (X i - m) ^ 2) ≤ (b - a) ^ 2 / 4 := by
    calc
      ∑ i, q i * (X i - m) ^ 2
        ≤ ∑ i, q i * ((b - a) ^ 2 / 4) := by
          refine Finset.sum_le_sum fun i _ => ?_
          refine mul_le_mul_of_nonneg_left ?_ (hq_nn i)
          have hlo : -(b - a) / 2 ≤ X i - m := by dsimp only [m]; linarith [(hX i).1]
          have hhi : X i - m ≤ (b - a) / 2 := by dsimp only [m]; linarith [(hX i).2]
          nlinarith
      _ = (b - a) ^ 2 / 4 := by
          rw [← Finset.sum_mul, hq_sum, one_mul]
  nlinarith [sq_nonneg (μ - m)]

/-- Exact closed-form KL identity for a logit-perturbed discrete distribution. -/
theorem softmax_kl_exact_identity {N : ℕ} (p Δ : Fin N → ℝ)
    (hp_pos : ∀ i, 0 < p i) (hp_sum : ∑ i, p i = 1) :
    let Z := ∑ j, p j * Real.exp (Δ j)
    let phat : Fin N → ℝ := fun i => p i * Real.exp (Δ i) / Z
    (∑ i, p i * Real.log (p i / phat i)) = Real.log Z - ∑ i, p i * Δ i := by
  intro Z phat
  have hZ_pos : 0 < Z := by
    have hnonempty : (Finset.univ : Finset (Fin N)).Nonempty := by
      by_contra h
      rw [Finset.not_nonempty_iff_eq_empty] at h
      simp [h] at hp_sum
    exact Finset.sum_pos (fun i _ => mul_pos (hp_pos i) (Real.exp_pos _)) hnonempty
  have hterm : ∀ i : Fin N,
      p i * Real.log (p i / phat i) = p i * Real.log Z - p i * Δ i := by
    intro i
    have hfrac : p i / phat i = Z / Real.exp (Δ i) := by
      dsimp only [phat]
      field_simp [(hp_pos i).ne', (Real.exp_pos (Δ i)).ne', hZ_pos.ne']
    rw [hfrac, Real.log_div hZ_pos.ne' (Real.exp_pos (Δ i)).ne', Real.log_exp]
    ring
  simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul]

/-- **Softmax KL bound (Hoeffding lemma).**
    For ANY discrete distribution `p` (`p_i > 0, ∑ p_i = 1`) and ANY logit perturbation
    `Δ_i ∈ [a, b]` (NO Gaussian or small-perturbation assumption!):
      `KL(p ‖ p̂) = log(∑ p_i e^{Δ_i}) - ∑ p_i Δ_i ≤ (b - a)² / 8`. -/
theorem hoeffding_softmax_kl_bound {N : ℕ} (p Δ : Fin N → ℝ)
    (hp_pos : ∀ i, 0 < p i) (hp_sum : ∑ i, p i = 1)
    {a b : ℝ} (hΔ : ∀ i, a ≤ Δ i ∧ Δ i ≤ b) :
    Real.log (∑ i, p i * Real.exp (Δ i)) - ∑ i, p i * Δ i ≤ (b - a) ^ 2 / 8 := by
  have hnonempty : (Finset.univ : Finset (Fin N)).Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty] at h
    simp [h] at hp_sum
  -- Define CGF ψ(t) = log(∑_i p_i exp(t Δ_i)) and its derivatives
  let Z : ℝ → ℝ := fun t => ∑ i, p i * Real.exp (t * Δ i)
  let Z1 : ℝ → ℝ := fun t => ∑ i, p i * Δ i * Real.exp (t * Δ i)
  let Z2 : ℝ → ℝ := fun t => ∑ i, p i * (Δ i) ^ 2 * Real.exp (t * Δ i)
  let ψ : ℝ → ℝ := fun t => Real.log (Z t)
  let ψ1 : ℝ → ℝ := fun t => Z1 t / Z t
  let ψ2 : ℝ → ℝ := fun t => Z2 t / Z t - (Z1 t / Z t) ^ 2
  have hZ_pos : ∀ t : ℝ, 0 < Z t := fun t =>
    Finset.sum_pos (fun i _ => mul_pos (hp_pos i) (Real.exp_pos _)) hnonempty
  have hZ_deriv : ∀ t : ℝ, HasDerivAt Z (Z1 t) t := by
    intro t
    have hterm : ∀ i ∈ (Finset.univ : Finset (Fin N)),
        HasDerivAt (fun s => p i * Real.exp (s * Δ i)) (p i * Δ i * Real.exp (t * Δ i)) t := by
      intro i _
      have h1 : HasDerivAt (fun s => s * Δ i) (Δ i) t := by
        simpa using (hasDerivAt_id t).mul_const (Δ i)
      have h2 := h1.exp
      have h3 := h2.const_mul (p i)
      convert h3 using 1; ring
    simpa [Z, Z1] using HasDerivAt.fun_sum hterm
  have hZ1_deriv : ∀ t : ℝ, HasDerivAt Z1 (Z2 t) t := by
    intro t
    have hterm : ∀ i ∈ (Finset.univ : Finset (Fin N)),
        HasDerivAt (fun s => p i * Δ i * Real.exp (s * Δ i))
          (p i * (Δ i) ^ 2 * Real.exp (t * Δ i)) t := by
      intro i _
      have h1 : HasDerivAt (fun s => s * Δ i) (Δ i) t := by
        simpa using (hasDerivAt_id t).mul_const (Δ i)
      have h2 := h1.exp
      have h3 := h2.const_mul (p i * Δ i)
      convert h3 using 1; ring
    simpa [Z1, Z2] using HasDerivAt.fun_sum hterm
  have hψ_deriv : ∀ t : ℝ, HasDerivAt ψ (ψ1 t) t := by
    intro t
    exact (hZ_deriv t).log (hZ_pos t).ne'
  have hψ1_deriv : ∀ t : ℝ, HasDerivAt ψ1 (ψ2 t) t := by
    intro t
    have hdiv := (hZ1_deriv t).div (hZ_deriv t) (hZ_pos t).ne'
    convert hdiv using 1
    dsimp only [ψ2]
    field_simp [(hZ_pos t).ne']
  -- Popoviciu bound gives ψ''(t) ≤ (b - a)² / 4 for all t
  have hψ2_le : ∀ t : ℝ, ψ2 t ≤ (b - a) ^ 2 / 4 := by
    intro t
    let q : Fin N → ℝ := fun i => p i * Real.exp (t * Δ i) / Z t
    have hq_nn : ∀ i, 0 ≤ q i := fun i =>
      div_nonneg (mul_nonneg (hp_pos i).le (Real.exp_pos _).le) (hZ_pos t).le
    have hq_sum : ∑ i, q i = 1 := by
      dsimp only [q]
      rw [← Finset.sum_div, div_self (hZ_pos t).ne']
    have hpop := popoviciu_variance_bound q Δ hq_nn hq_sum hΔ
    have h1 : (∑ i, q i * (Δ i) ^ 2) = Z2 t / Z t := by
      dsimp only [q, Z2]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => ?_; ring
    have h2 : (∑ i, q i * Δ i) = Z1 t / Z t := by
      dsimp only [q, Z1]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => ?_; ring
    rw [h1, h2] at hpop
    exact hpop
  -- Define g(t) = ((b - a)² / 8) * t² + (∑ p_i Δ_i) * t - ψ(t)
  -- Then g(0) = 0, g'(0) = 0, g''(t) = (b - a)² / 4 - ψ''(t) ≥ 0, so g'(t) ≥ 0 for t ≥ 0, hence g(1) ≥ 0!
  let μ := ∑ i, p i * Δ i
  let g : ℝ → ℝ := fun t => ((b - a) ^ 2 / 8) * t ^ 2 + μ * t - ψ t
  let g1 : ℝ → ℝ := fun t => ((b - a) ^ 2 / 4) * t + μ - ψ1 t
  let g2 : ℝ → ℝ := fun t => (b - a) ^ 2 / 4 - ψ2 t
  have hg_deriv : ∀ t : ℝ, HasDerivAt g (g1 t) t := by
    intro t
    have h1 : HasDerivAt (fun s => ((b - a) ^ 2 / 8) * s ^ 2) (((b - a) ^ 2 / 4) * t) t := by
      have hp := (hasDerivAt_pow 2 t).const_mul ((b - a) ^ 2 / 8)
      convert hp using 1; ring
    have h2 : HasDerivAt (fun s => μ * s) μ t := by
      simpa using (hasDerivAt_id t).const_mul μ
    exact (h1.add h2).sub (hψ_deriv t)
  have hg1_deriv : ∀ t : ℝ, HasDerivAt g1 (g2 t) t := by
    intro t
    have h1 : HasDerivAt (fun s => ((b - a) ^ 2 / 4) * s) ((b - a) ^ 2 / 4) t := by
      simpa using (hasDerivAt_id t).const_mul ((b - a) ^ 2 / 4)
    have h2 : HasDerivAt (fun _ : ℝ => μ) 0 t := hasDerivAt_const t μ
    have h3 := (h1.add h2).sub (hψ1_deriv t)
    convert h3 using 1; dsimp only [g2]; ring
  have hg1_mono : Monotone g1 := by
    refine monotone_of_deriv_nonneg (fun t => (hg1_deriv t).differentiableAt) (fun t => ?_)
    rw [(hg1_deriv t).deriv]
    dsimp only [g2]
    linarith [hψ2_le t]
  have hg1_zero : g1 0 = 0 := by
    dsimp only [g1, ψ1, Z1, Z, μ]
    simp [hp_sum]
  have hg_mono_nonneg : MonotoneOn g (Set.Ici (0 : ℝ)) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0)
      (fun t _ => (hg_deriv t).continuousAt.continuousWithinAt)
      (fun t _ => (hg_deriv t).differentiableAt.differentiableWithinAt)
      (fun t ht => ?_)
    rw [(hg_deriv t).deriv]
    have ht0 : (0 : ℝ) ≤ t := le_of_lt (by simpa [interior_Ici] using ht)
    linarith [hg1_mono ht0, hg1_zero]
  have hg01 : g 0 ≤ g 1 := hg_mono_nonneg (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr (by norm_num)) (by norm_num)
  have hg0 : g 0 = 0 := by
    dsimp only [g, ψ, Z]
    simp [hp_sum]
  have hg1_val : g 1 = (b - a) ^ 2 / 8 + μ - Real.log (∑ i, p i * Real.exp (Δ i)) := by
    dsimp only [g, ψ, Z]
    simp
  linarith

end Water.SoftmaxKL
