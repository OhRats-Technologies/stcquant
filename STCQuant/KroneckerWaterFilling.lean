import STCQuant.EnergyFlowMorphisms
import STCQuant.WaterFill

/-! Two-sided (world x decision) water-filling.

Core coefficient `(i, j)` carries weight `μ i * lam j`: decision spectrum times world input
spectrum. The weighted-distortion wall factorizes into the two geometric means, and the
optimal bits separate into a decision term plus a world term, so `r + s` numbers determine
the whole `r * s` allocation. -/
namespace STCQuant.KroneckerWaterFilling

open Finset STCQuant.EnergyFlowMorphisms

variable {r s : ℕ}

/-- The geometric mean over the product spectrum factorizes. -/
theorem kron_geomean (μ : Fin r → ℝ) (lam : Fin s → ℝ) (hμ : ∀ i, 0 < μ i)
    (hl : ∀ j, 0 < lam j) (hr : 0 < r) (hs : 0 < s) :
    ∏ v : Fin r × Fin s, (μ v.1 * lam v.2) ^ (1 / ((r : ℝ) * s)) =
      (∏ i, μ i ^ (1 / (r : ℝ))) * ∏ j, lam j ^ (1 / (s : ℝ)) := by
  have hr' : (r : ℝ) ≠ 0 := by exact_mod_cast hr.ne'
  have hs' : (s : ℝ) ≠ 0 := by exact_mod_cast hs.ne'
  rw [Fintype.prod_prod_type]
  simp_rw [Real.mul_rpow (hμ _).le (hl _).le, Finset.prod_mul_distrib, Finset.prod_const,
    Finset.card_univ, Fintype.card_fin]
  rw [Finset.prod_pow, ← Finset.prod_pow]
  congr 1
  · refine Finset.prod_congr rfl fun i _ => ?_
    rw [← Real.rpow_natCast, ← Real.rpow_mul (hμ i).le]
    congr 1; field_simp
  · rw [← Finset.prod_pow]
    refine Finset.prod_congr rfl fun j _ => ?_
    rw [← Real.rpow_natCast, ← Real.rpow_mul (hl j).le]
    congr 1; field_simp

/-- **Two-sided water-filling**: any allocation with mean rate at most `R` has weighted
distortion at least `r s GM(μ) GM(lam) 4^{-R}`, and the separable allocation
`R + log₄(μ i / GM μ) + log₄(lam j / GM lam)` meets the budget and attains the bound. -/
theorem kron_waterfilling (μ : Fin r → ℝ) (lam : Fin s → ℝ) (hμ : ∀ i, 0 < μ i)
    (hl : ∀ j, 0 < lam j) (hr : 0 < r) (hs : 0 < s) (R : ℝ) (b : Fin r × Fin s → ℝ)
    (hb : (∑ v, (1 / ((r : ℝ) * s)) * b v) ≤ R) :
    let Gμ := ∏ i, μ i ^ (1 / (r : ℝ))
    let Gl := ∏ j, lam j ^ (1 / (s : ℝ))
    let bstar : Fin r × Fin s → ℝ := fun v =>
      R + Real.log (μ v.1 / Gμ) / Real.log 4 + Real.log (lam v.2 / Gl) / Real.log 4
    ((r : ℝ) * s * (Gμ * Gl) * (4 : ℝ) ^ (-R) ≤ ∑ v, μ v.1 * lam v.2 * (4 : ℝ) ^ (-b v)) ∧
      (∑ v, (1 / ((r : ℝ) * s)) * bstar v = R) ∧
      (∑ v, μ v.1 * lam v.2 * (4 : ℝ) ^ (-bstar v) =
        (r : ℝ) * s * (Gμ * Gl) * (4 : ℝ) ^ (-R)) := by
  intro Gμ Gl bstar
  have hp : ∀ v : Fin r × Fin s, 0 < μ v.1 * lam v.2 := fun v => mul_pos (hμ _) (hl _)
  have hcard : ((Fintype.card (Fin r × Fin s) : ℕ) : ℝ) = (r : ℝ) * s := by
    simp [Fintype.card_prod]
  have hb' : (∑ v : Fin r × Fin s,
      (1 / ((Fintype.card (Fin r × Fin s) : ℕ) : ℝ)) * b v) ≤ R := by rwa [hcard]
  have : Nonempty (Fin r × Fin s) := ⟨(⟨0, hr⟩, ⟨0, hs⟩)⟩
  have h := engram_zipf_waterfilling_optimal (fun v : Fin r × Fin s => μ v.1 * lam v.2) b 1 1 R
    hp one_pos one_pos hb'
  simp only [hcard, one_mul, mul_one] at h
  have hG : ∏ v : Fin r × Fin s, (μ v.1 * lam v.2) ^ (1 / ((r : ℝ) * s)) = Gμ * Gl :=
    kron_geomean μ lam hμ hl hr hs
  rw [hG] at h
  have hGμ : 0 < Gμ := Finset.prod_pos fun i _ => Real.rpow_pos_of_pos (hμ i) _
  have hGl : 0 < Gl := Finset.prod_pos fun j _ => Real.rpow_pos_of_pos (hl j) _
  have hsplit : ∀ v : Fin r × Fin s, R + Real.log (μ v.1 * lam v.2 / (Gμ * Gl)) / Real.log 4 = bstar v := by
    intro v
    simp only [bstar]
    rw [mul_div_mul_comm, Real.log_mul (div_pos (hμ _) hGμ).ne' (div_pos (hl _) hGl).ne']
    ring
  simp only [hsplit] at h
  exact ⟨h.1, h.2.1, h.2.2⟩

/-- Rate offset identity: `4^{-(R + log₄(x / G))} = 4^{-R} * (G / x)`. -/
theorem four_rpow_neg_offset (R x G : ℝ) (hx : 0 < x) (hG : 0 < G) :
    (4 : ℝ) ^ (-(R + Real.log (x / G) / Real.log 4)) = (4 : ℝ) ^ (-R) * (G / x) := by
  have h4 : (4 : ℝ) ^ (Real.log (x / G) / Real.log 4) = x / G := by
    rw [← Real.logb, Real.rpow_logb (by norm_num) (by norm_num) (div_pos hx hG)]
  rw [neg_add, Real.rpow_add (by norm_num),
    Real.rpow_neg (by norm_num : (0:ℝ) ≤ 4) (Real.log (x / G) / Real.log 4), h4, inv_div]

/-- **One-sided cost**: allocating by the world spectrum alone (an input-side Hessian with
the decision metric ignored) costs `(Σ μ) s GM(lam) 4^{-R}`, i.e. `AM(μ) / GM(μ)` times the
two-sided wall. -/
theorem one_sided_cost (μ : Fin r → ℝ) (lam : Fin s → ℝ) (hl : ∀ j, 0 < lam j) (R : ℝ) :
    let Gl := ∏ j, lam j ^ (1 / (s : ℝ))
    0 < Gl →
    ∑ v : Fin r × Fin s, μ v.1 * lam v.2 *
        (4 : ℝ) ^ (-(R + Real.log (lam v.2 / Gl) / Real.log 4)) =
      (∑ i, μ i) * s * Gl * (4 : ℝ) ^ (-R) := by
  intro Gl hGl
  simp_rw [four_rpow_neg_offset R _ Gl (hl _) hGl]
  rw [Fintype.sum_prod_type, Finset.sum_mul, Finset.sum_mul, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  have : ∀ j, μ i * lam j * ((4 : ℝ) ^ (-R) * (Gl / lam j)) = μ i * Gl * (4 : ℝ) ^ (-R) := by
    intro j; field_simp [(hl j).ne']
  simp_rw [this, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- The two-sided gain over one-sided allocation is at least one (AM-GM on the decision
spectrum), with equality exactly when the decision metric is isotropic. -/
theorem decision_gain_ge_one (μ : Fin r → ℝ) (hμ : ∀ i, 0 < μ i) (hr : 0 < r) :
    ∏ i, μ i ^ (1 / (r : ℝ)) ≤ (∑ i, μ i) / r := by
  have hr' : (r : ℝ) ≠ 0 := by exact_mod_cast hr.ne'
  have h := STCQuant.WaterFill.amgm_of_waterfill (fun _ : Fin r => 1 / (r : ℝ)) μ
    (fun _ => by positivity) (by simp; field_simp) hμ
  simpa [Finset.mul_sum, div_eq_inv_mul] using h

end STCQuant.KroneckerWaterFilling
