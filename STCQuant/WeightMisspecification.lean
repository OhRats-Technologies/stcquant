import STCQuant.WaterFill

/-! The price of allocating with estimated weights.

Water-filling for weights `ŵ` at rate `R` gives every coordinate the distortion
`GM ŵ * 4^(-R) / ŵ v` (equal weighted distortion). Evaluated under the true weights `w`, the
cost is `n * GM ŵ * 4^(-R) * AM r` with `r = w / ŵ`, while the true optimum is
`n * GM w * 4^(-R) = n * GM ŵ * GM r * 4^(-R)`. The regret factor is therefore exactly
`AM r / GM r`: the water-filling gain of the weight *ratio*. It depends on the spread of
`log w - log ŵ` alone, so a constant error in scale is free, and a weight estimated near zero
where the true weight is not (a rank-deficient estimate) makes the regret unbounded. -/
namespace STCQuant.WeightMisspecification

open STCQuant.WaterFill

variable {ι : Type*} [Fintype ι]

/-- The geometric mean is multiplicative. -/
theorem GM_mul (f h : ι → ℝ) (hf : ∀ v, 0 < f v) (hh : ∀ v, 0 < h v) :
    GM (fun v => f v * h v) = GM f * GM h := by
  unfold GM
  rw [← Finset.prod_mul_distrib]
  exact Finset.prod_congr rfl fun v _ => Real.mul_rpow (hf v).le (hh v).le

/-- **Misspecification regret**: allocating for `ŵ` and paying under `w` costs exactly
`AM(w/ŵ) / GM(w/ŵ)` times the true optimum. -/
theorem misspecified_cost [Nonempty ι] (w west : ι → ℝ) (hw : ∀ v, 0 < w v)
    (he : ∀ v, 0 < west v) (R : ℝ) :
    let r := fun v => w v / west v
    let n := (Fintype.card ι : ℝ)
    (∑ v, w v * (GM west * (4 : ℝ) ^ (-R) / west v)) =
      (n * GM w * (4 : ℝ) ^ (-R)) * ((∑ v, r v) / n / GM r) := by
  intro r n
  have hr : ∀ v, 0 < r v := fun v => div_pos (hw v) (he v)
  have hn : 0 < n := by simp only [n]; exact_mod_cast (Fintype.card_pos : 0 < Fintype.card ι)
  have hsplit : GM w = GM west * GM r := by
    rw [← GM_mul west r he hr]
    congr 1; funext v; simp only [r]; field_simp [(he v).ne']
  have hGr := GM_pos r hr
  have hGe := GM_pos west he
  rw [hsplit]
  have hsum : ∑ v, w v * (GM west * (4 : ℝ) ^ (-R) / west v) =
      GM west * (4 : ℝ) ^ (-R) * ∑ v, r v := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun v _ => by simp only [r]; field_simp
  rw [hsum]
  field_simp

/-- The regret factor is at least one, with equality iff the estimate is exact up to scale
(`waterfill_weighted_eq_iff` at zero rate). -/
theorem regret_ge_one [Nonempty ι] (r : ι → ℝ) (hr : ∀ v, 0 < r v) :
    1 ≤ (∑ v, r v) / (Fintype.card ι : ℝ) / GM r := by
  have hn : 0 < (Fintype.card ι : ℝ) := by exact_mod_cast (Fintype.card_pos : 0 < Fintype.card ι)
  have h := waterfill_le r (fun _ => 0) 0 hr (by simp)
  simp only [neg_zero, Real.rpow_zero, mul_one] at h
  rw [le_div_iff₀ (GM_pos r hr), le_div_iff₀ hn]
  linarith

/-- **Zero-rate floor**: coefficients given no bits keep their full weighted energy at every
rate. If the allocation zeroes the set `Z`, the true cost is at least `∑_{v ∈ Z} w v σ² v`,
independent of `R`, however accurate the estimate is on the active coefficients. -/
theorem zero_rate_floor (w σ2 b : ι → ℝ) (hw : ∀ v, 0 ≤ w v) (hσ : ∀ v, 0 ≤ σ2 v)
    (Z : Finset ι) (hz : ∀ v ∈ Z, b v = 0) :
    ∑ v ∈ Z, w v * σ2 v ≤ ∑ v, w v * σ2 v * (4 : ℝ) ^ (-b v) := by
  calc ∑ v ∈ Z, w v * σ2 v = ∑ v ∈ Z, w v * σ2 v * (4 : ℝ) ^ (-b v) :=
        Finset.sum_congr rfl fun v hv => by rw [hz v hv]; simp
    _ ≤ ∑ v, w v * σ2 v * (4 : ℝ) ^ (-b v) :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ Z)
          fun v _ _ => by have := hw v; have := hσ v; positivity

/-- **Regret from relative estimation error**: if every ratio `r v = w v / ŵ v` lies in
`[m, M]`, the regret factor is at most `M / m`. A relative weight error of at most `ε < 1`
(`1 - ε ≤ r ≤ 1 + ε`) costs at most `(1 + ε) / (1 - ε)`. -/
theorem regret_le_ratio_spread [Nonempty ι] (r : ι → ℝ) (m M : ℝ) (hm : 0 < m)
    (hlo : ∀ v, m ≤ r v) (hhi : ∀ v, r v ≤ M) :
    (∑ v, r v) / (Fintype.card ι : ℝ) / GM r ≤ M / m := by
  have hr : ∀ v, 0 < r v := fun v => hm.trans_le (hlo v)
  have hn : 0 < (Fintype.card ι : ℝ) := by exact_mod_cast (Fintype.card_pos : 0 < Fintype.card ι)
  have hAM : (∑ v, r v) / (Fintype.card ι : ℝ) ≤ M := by
    rw [div_le_iff₀ hn]
    calc ∑ v, r v ≤ ∑ _v : ι, M := Finset.sum_le_sum fun v _ => hhi v
      _ = M * (Fintype.card ι : ℝ) := by simp [mul_comm]
  have hGM : m ≤ GM r := by
    calc m = ∏ _v : ι, m ^ (1 / (Fintype.card ι : ℝ)) := by
          rw [Finset.prod_const, Finset.card_univ, ← Real.rpow_natCast,
            ← Real.rpow_mul hm.le, one_div_mul_cancel hn.ne', Real.rpow_one]
      _ ≤ GM r := by
          unfold GM
          gcongr with v
          all_goals first | exact hlo v | exact hm.le | exact fun i _ => (Real.rpow_pos_of_pos hm _).le
  have hG := GM_pos r hr
  have hM : 0 ≤ M := (hr (Classical.arbitrary ι)).le.trans (hhi _)
  calc (∑ v, r v) / (Fintype.card ι : ℝ) / GM r ≤ M / GM r :=
        div_le_div_of_nonneg_right hAM hG.le
    _ ≤ M / m := div_le_div_of_nonneg_left hM hm hGM

/-- **Nested allocations**: a lower water level gives every coefficient at least as many bits,
so the allocation for a larger budget refines the one for a smaller budget. -/
theorem waterfill_rates_nested (w θ θ' : ℝ) (hw : 0 < w) (hθ : 0 < θ') (h : θ' ≤ θ) :
    max 0 (Real.log (w / θ) / Real.log 4) ≤ max 0 (Real.log (w / θ') / Real.log 4) := by
  apply max_le_max le_rfl
  apply div_le_div_of_nonneg_right _ (Real.log_nonneg (by norm_num))
  exact Real.log_le_log (div_pos hw (hθ.trans_le h)) (div_le_div_of_nonneg_left hw.le hθ h)

end STCQuant.WeightMisspecification
