import STCQuant.SpectralWaterFilling

/-! Moving the predictable part of the values through attention. All identities
are for fixed attention weights, one query and one output coordinate. -/
namespace STCQuant.PredictiveExecution

open Finset

/-- Accumulate r coefficients, then synthesize the predicted value once.
The residual still has a separate weighted sum. -/
theorem push_prediction {T r : ℕ} (p residual : Fin T → ℝ)
    (c : Fin T → Fin r → ℝ) (basis : Fin r → ℝ) :
    ∑ t, p t * ((∑ j, c t j * basis j) + residual t) =
      (∑ j, (∑ t, p t * c t j) * basis j) + ∑ t, p t * residual t := by
  simp_rw [mul_add, sum_add_distrib, mul_sum, sum_mul, mul_assoc]
  rw [sum_comm]

/-- The order change need not commute with per-token rounding. A pointwise
error certificate covers rounding and truncation without a length factor.
Arithmetic error in the final reduction must be budgeted separately. -/
theorem push_prediction_error {T r : ℕ} (p residual actual : Fin T → ℝ)
    (c : Fin T → Fin r → ℝ) (basis : Fin r → ℝ) (ε : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hn : ∑ i, p i = 1)
    (he : ∀ t, |actual t - ((∑ j, c t j * basis j) + residual t)| ≤ ε) :
    |∑ t, p t * actual t -
      ((∑ j, (∑ t, p t * c t j) * basis j) + ∑ t, p t * residual t)| ≤ ε := by
  rw [← push_prediction]
  exact OPQ.SpectralWaterFilling.value_coord_convex_bound p _ actual ε hp hn he

/-- Dense path rounds each predicted value before attention; the pushed path
does not. With a per-token rounding model of relative error u and absolute
floor δ (BF16 round-to-nearest: u = 2^-8 in the normal range, δ covers
underflow), the two outputs differ by at most u times the attention-weighted
mean magnitude plus δ. The bound is relative to the weighted sum of magnitudes,
not to the output, so cancellation can make the relative output error large.
Arithmetic in either reduction is not covered. -/
theorem push_prediction_rounding {T r : ℕ} (p residual rounded : Fin T → ℝ)
    (c : Fin T → Fin r → ℝ) (basis : Fin r → ℝ) (u δ : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hn : ∑ i, p i = 1)
    (hr : ∀ t, |rounded t - ((∑ j, c t j * basis j) + residual t)| ≤
      u * |(∑ j, c t j * basis j) + residual t| + δ) :
    |∑ t, p t * rounded t -
      ((∑ j, (∑ t, p t * c t j) * basis j) + ∑ t, p t * residual t)| ≤
      u * ∑ t, p t * |(∑ j, c t j * basis j) + residual t| + δ := by
  rw [← push_prediction, ← sum_sub_distrib]
  calc |∑ t, (p t * rounded t - p t * ((∑ j, c t j * basis j) + residual t))|
      ≤ ∑ t, |p t * rounded t - p t * ((∑ j, c t j * basis j) + residual t)| :=
        abs_sum_le_sum_abs _ _
    _ ≤ ∑ t, p t * (u * |(∑ j, c t j * basis j) + residual t| + δ) := by
        refine sum_le_sum fun t _ => ?_
        rw [← mul_sub, abs_mul, abs_of_nonneg (hp t)]
        exact mul_le_mul_of_nonneg_left (hr t) (hp t)
    _ = u * ∑ t, p t * |(∑ j, c t j * basis j) + residual t| + δ := by
        simp_rw [mul_add, sum_add_distrib, ← sum_mul, hn, one_mul, mul_sum]
        congr 1
        exact sum_congr rfl fun t _ => by ring

/-- T rows of m coefficients versus T rows of r coordinates plus an r by m
map and h extra scalar slots. Also applies to operation counts in equal units. -/
theorem factor_budget_iff (T m r h : ℕ) (hT : 0 < T) :
    T*r + r*m + h < T*m ↔ h < T*m ∧ r ≤ (T*m-h-1)/(T+m) := by
  rw [Nat.le_div_iff_mul_le (by omega : 0 < T+m), mul_add r, mul_comm r T]
  omega

end STCQuant.PredictiveExecution
