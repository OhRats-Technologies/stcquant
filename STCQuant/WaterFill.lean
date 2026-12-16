import Mathlib

/-! One water-filling law.

Every allocation result in this library minimizes `∑ v, w v * 4^(-b v)` at mean rate `R`
over some finite index: table rows, experts, eigen-directions, tokens, channels. The answer
is always `n * GM(w) * 4^(-R)`, attained by `b v = R + log₄ (w v / GM w)`. Weights that
factor over a product of indices have a factoring geometric mean, so optimal bits add
across axes. -/
namespace STCQuant.WaterFill

open Finset

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- Geometric mean of positive weights. -/
noncomputable def GM (w : ι → ℝ) : ℝ := ∏ v, w v ^ (1 / (Fintype.card ι : ℝ))

theorem GM_pos (w : ι → ℝ) (hw : ∀ v, 0 < w v) : 0 < GM w :=
  Finset.prod_pos fun v _ => Real.rpow_pos_of_pos (hw v) _

/-- `n * log GM = ∑ log w`. -/
theorem card_mul_log_GM [Nonempty ι] (w : ι → ℝ) (hw : ∀ v, 0 < w v) :
    (Fintype.card ι : ℝ) * Real.log (GM w) = ∑ v, Real.log (w v) := by
  have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [GM, Real.log_prod fun v _ => (Real.rpow_pos_of_pos (hw v) _).ne', Finset.mul_sum]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [Real.log_rpow (hw v)]; field_simp

/-- A real power of a product of nonnegative reals is the product of the powers. -/
theorem prod_rpow (f : ι → ℝ) (hf : ∀ v, 0 ≤ f v) (p : ℝ) :
    (∏ v, f v) ^ p = ∏ v, f v ^ p := by
  classical
  induction (Finset.univ : Finset ι) using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.prod_insert ha,
      Real.mul_rpow (hf a) (Finset.prod_nonneg fun v _ => hf v), ih]

/-- **The rate gauge**: under `z v = α v * 4^(-b v)` the weighted geometric mean splits into
the costs' geometric mean times `4` to the minus mean rate. Water-filling is AM-GM read
through this change of variables. -/
theorem rate_gauge (π α b : ι → ℝ) (hα : ∀ v, 0 < α v) :
    ∏ v, (α v * (4 : ℝ) ^ (-b v)) ^ π v = (∏ v, α v ^ π v) * (4 : ℝ) ^ (-∑ v, π v * b v) := by
  simp_rw [Real.mul_rpow (hα _).le (by positivity : (0 : ℝ) ≤ (4 : ℝ) ^ (-b _)),
    Finset.prod_mul_distrib, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 4)]
  rw [← Real.rpow_sum_of_pos (by norm_num : (0 : ℝ) < 4)]
  congr 2
  rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun v _ => by ring

/-- **The weighted law**: for probability weights `π` and positive costs `α`,
`(∏ α^π) * 4^(-∑ π b) ≤ ∑ π α 4^(-b)`. -/
theorem waterfill_weighted_le (π α b : ι → ℝ) (hπ : ∀ v, 0 ≤ π v) (hπ1 : ∑ v, π v = 1)
    (hα : ∀ v, 0 < α v) :
    (∏ v, α v ^ π v) * (4 : ℝ) ^ (-∑ v, π v * b v) ≤ ∑ v, π v * α v * (4 : ℝ) ^ (-b v) := by
  have h := Real.geom_mean_le_arith_mean_weighted (Finset.univ : Finset ι) π
    (fun v => α v * (4 : ℝ) ^ (-b v)) (fun v _ => hπ v) hπ1
    (fun v _ => (mul_pos (hα v) (by positivity)).le)
  rw [rate_gauge π α b hα] at h
  simpa [mul_assoc] using h

/-- **AM-GM is water-filling at zero rate**: `b = 0` in the weighted law. -/
theorem amgm_of_waterfill (π α : ι → ℝ) (hπ : ∀ v, 0 ≤ π v) (hπ1 : ∑ v, π v = 1)
    (hα : ∀ v, 0 < α v) : ∏ v, α v ^ π v ≤ ∑ v, π v * α v := by
  simpa using waterfill_weighted_le π α 0 hπ hπ1 hα

/-- **Equality is equal distortion**: the bound is tight exactly when every coefficient
contributes the same distortion `α v * 4^(-b v)`, which is then the mean. -/
theorem waterfill_weighted_eq_iff (π α b : ι → ℝ) (hπ : ∀ v, 0 < π v) (hπ1 : ∑ v, π v = 1)
    (hα : ∀ v, 0 < α v) :
    (∏ v, α v ^ π v) * (4 : ℝ) ^ (-∑ v, π v * b v) = ∑ v, π v * α v * (4 : ℝ) ^ (-b v) ↔
      ∀ v, α v * (4 : ℝ) ^ (-b v) = ∑ u, π u * α u * (4 : ℝ) ^ (-b u) := by
  have h := Real.geom_mean_eq_arith_mean_weighted_iff_of_pos' (Finset.univ : Finset ι) π
    (fun v => α v * (4 : ℝ) ^ (-b v)) (fun v _ => hπ v) hπ1
    (fun v _ => (mul_pos (hα v) (by positivity)).le)
  rw [rate_gauge π α b hα] at h
  simpa [mul_assoc] using h

/-- **Weighted attainment**: with `G = ∏ α^π`, the rates `b v = B + log₄ (α v / G)` have mean
`B` and every term equals `G * 4^(-B)`, so the bound `G * 4^(-B)` is reached. -/
theorem waterfill_weighted_attains (π α : ι → ℝ) (hπ1 : ∑ v, π v = 1) (hα : ∀ v, 0 < α v)
    (B : ℝ) :
    let G := ∏ v, α v ^ π v
    let b : ι → ℝ := fun v => B + Real.log (α v / G) / Real.log 4
    (∑ v, π v * b v = B) ∧ (∀ v, α v * (4 : ℝ) ^ (-b v) = G * (4 : ℝ) ^ (-B)) ∧
      (∑ v, π v * α v * (4 : ℝ) ^ (-b v) = G * (4 : ℝ) ^ (-B)) := by
  intro G b
  have hG : 0 < G := Finset.prod_pos fun v _ => Real.rpow_pos_of_pos (hα v) _
  have hterm : ∀ v, α v * (4 : ℝ) ^ (-b v) = G * (4 : ℝ) ^ (-B) := by
    intro v
    have h4 : (4 : ℝ) ^ (Real.log (α v / G) / Real.log 4) = α v / G := by
      rw [← Real.logb, Real.rpow_logb (by norm_num) (by norm_num) (div_pos (hα v) hG)]
    simp only [b]
    rw [neg_add, Real.rpow_add (by norm_num),
      Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4) (Real.log (α v / G) / Real.log 4), h4]
    field_simp [(hα v).ne']
  refine ⟨?_, hterm, ?_⟩
  · have hlogG : Real.log G = ∑ v, π v * Real.log (α v) := by
      simp only [G]
      rw [Real.log_prod fun v _ => (Real.rpow_pos_of_pos (hα v) _).ne']
      exact Finset.sum_congr rfl fun v _ => Real.log_rpow (hα v) _
    have hz : ∑ v, π v * Real.log (α v / G) = 0 := by
      simp_rw [Real.log_div (hα _).ne' hG.ne', mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul,
        hπ1, one_mul, ← hlogG, sub_self]
    calc ∑ v, π v * b v = B * ∑ v, π v + (∑ v, π v * Real.log (α v / G)) / Real.log 4 := by
          simp only [b]
          rw [Finset.mul_sum, Finset.sum_div, ← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun v _ => by ring
      _ = B := by rw [hπ1, hz]; ring
  · simp_rw [mul_assoc, hterm, ← Finset.sum_mul, hπ1, one_mul]

/-- **The lower bound**: no allocation at mean rate `R` beats `n * GM(w) * 4^(-R)`. -/
theorem waterfill_le [Nonempty ι] (w b : ι → ℝ) (R : ℝ) (hw : ∀ v, 0 < w v)
    (hb : ∑ v, b v ≤ (Fintype.card ι : ℝ) * R) :
    (Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-R) ≤ ∑ v, w v * (4 : ℝ) ^ (-b v) := by
  set n : ℝ := (Fintype.card ι : ℝ)
  have hn : 0 < n := by simp only [n]; exact_mod_cast (Fintype.card_pos : 0 < Fintype.card ι)
  have hx : ∀ v, 0 < w v * (4 : ℝ) ^ (-b v) := fun v => mul_pos (hw v) (by positivity)
  have amgm := Real.geom_mean_le_arith_mean_weighted (Finset.univ : Finset ι)
    (fun _ => 1 / n) (fun v => w v * (4 : ℝ) ^ (-b v)) (fun _ _ => by positivity)
    (by simp [Finset.card_univ, n]) (fun v _ => (hx v).le)
  have hprod : ∏ v, (w v * (4 : ℝ) ^ (-b v)) ^ (1 / n) =
      GM w * (4 : ℝ) ^ (-(∑ v, b v) / n) := by
    simp_rw [Real.mul_rpow (hw _).le (by positivity : (0 : ℝ) ≤ (4 : ℝ) ^ (-b _)),
      Finset.prod_mul_distrib, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 4)]
    rw [GM, ← Real.rpow_sum_of_pos (by norm_num : (0 : ℝ) < 4)]
    congr 2
    rw [neg_div, Finset.sum_div, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun v _ => by ring
  have hrate : (4 : ℝ) ^ (-R) ≤ (4 : ℝ) ^ (-(∑ v, b v) / n) := by
    apply Real.rpow_le_rpow_of_exponent_le (by norm_num)
    rw [neg_div, neg_le_neg_iff, div_le_iff₀ hn]; linarith
  rw [hprod, ← Finset.mul_sum] at amgm
  have hG := GM_pos w hw
  calc n * GM w * (4 : ℝ) ^ (-R) ≤ n * (GM w * (4 : ℝ) ^ (-(∑ v, b v) / n)) := by
        rw [mul_assoc]; gcongr
    _ ≤ n * (1 / n * ∑ v, w v * (4 : ℝ) ^ (-b v)) := by gcongr
    _ = ∑ v, w v * (4 : ℝ) ^ (-b v) := by field_simp

/-- **Attainment**: `b v = R + log₄ (w v / GM w)` meets the budget exactly and reaches the
bound; the uniform case `π = 1/n` of `waterfill_weighted_attains`. -/
theorem waterfill_attains [Nonempty ι] (w : ι → ℝ) (R : ℝ) (hw : ∀ v, 0 < w v) :
    let b : ι → ℝ := fun v => R + Real.log (w v / GM w) / Real.log 4
    (∑ v, b v = (Fintype.card ι : ℝ) * R) ∧
      (∑ v, w v * (4 : ℝ) ^ (-b v) = (Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-R)) := by
  intro b
  have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  obtain ⟨h1, -, h3⟩ := waterfill_weighted_attains (fun _ => 1 / (Fintype.card ι : ℝ)) w
    (by simp) hw R
  simp only [← Finset.mul_sum, mul_assoc] at h1 h3
  constructor
  · have e : ∑ v, b v = (Fintype.card ι : ℝ) * (1 / (Fintype.card ι : ℝ) * ∑ v, b v) := by
      field_simp
    rw [e]; simp only [b, GM]; rw [h1]
  · have e : ∑ v, w v * (4 : ℝ) ^ (-b v) =
        (Fintype.card ι : ℝ) * (1 / (Fintype.card ι : ℝ) * ∑ v, w v * (4 : ℝ) ^ (-b v)) := by
      field_simp
    rw [e]; simp only [b, GM]; rw [h3]; ring

/-- **Axes add**: the geometric mean of a product weight factors. -/
theorem GM_prod (μ : ι → ℝ) (lam : κ → ℝ) (hμ : ∀ i, 0 < μ i) (hl : ∀ j, 0 < lam j)
    [Nonempty ι] [Nonempty κ] :
    GM (fun v : ι × κ => μ v.1 * lam v.2) = GM μ * GM lam := by
  have hr : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hs : (Fintype.card κ : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  simp only [GM, Fintype.card_prod, Nat.cast_mul, Fintype.prod_prod_type]
  simp_rw [Real.mul_rpow (hμ _).le (hl _).le, Finset.prod_mul_distrib, Finset.prod_const,
    Finset.card_univ]
  rw [← Finset.prod_pow]
  congr 1
  · refine Finset.prod_congr rfl fun i _ => ?_
    rw [← Real.rpow_natCast, ← Real.rpow_mul (hμ i).le]; congr 1; field_simp
  · refine Finset.prod_congr rfl fun j _ => ?_
    rw [← Real.rpow_natCast, ← Real.rpow_mul (hl j).le]; congr 1; field_simp

/-- **Two-axis water-filling in one line**: for a product weight the wall is
`r s GM(μ) GM(lam) 4^(-R)`. -/
theorem waterfill_prod_le [Nonempty ι] [Nonempty κ] (μ : ι → ℝ) (lam : κ → ℝ)
    (hμ : ∀ i, 0 < μ i) (hl : ∀ j, 0 < lam j) (b : ι × κ → ℝ) (R : ℝ)
    (hb : ∑ v, b v ≤ (Fintype.card (ι × κ) : ℝ) * R) :
    (Fintype.card (ι × κ) : ℝ) * (GM μ * GM lam) * (4 : ℝ) ^ (-R) ≤
      ∑ v, μ v.1 * lam v.2 * (4 : ℝ) ^ (-b v) := by
  rw [← GM_prod μ lam hμ hl]
  exact waterfill_le _ b R (fun v => mul_pos (hμ _) (hl _)) hb

end STCQuant.WaterFill
