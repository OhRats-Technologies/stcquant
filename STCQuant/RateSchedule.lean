import Mathlib

/-! Continuous bands: integer trellis step widths for any real rate profile.

Water-filling assigns each coordinate a real rate `b t`. A trellis step carries a whole
number of bits. The sigma-delta (Beatty) schedule `k t = ⌊S (t+1)⌋ - ⌊S t⌋`, with
`S` the running sum of `b`, realizes the profile: every prefix carries the target bits to
within one, every step uses `⌊b t⌋` or `⌊b t⌋ + 1` bits, and nonnegative rates give
nonnegative steps. The half-rate alternating mask is the case `b = 1/2`. -/
namespace STCQuant.RateSchedule

open Finset

/-- Running target bits after `t` steps. -/
noncomputable def S (b : ℕ → ℝ) (t : ℕ) : ℝ := ∑ s ∈ range t, b s

/-- Bits carried by trellis step `t`. -/
noncomputable def k (b : ℕ → ℝ) (t : ℕ) : ℤ := ⌊S b (t + 1)⌋ - ⌊S b t⌋

/-- The schedule telescopes: the first `T` steps carry `⌊S T⌋` bits. -/
theorem prefix_bits (b : ℕ → ℝ) (T : ℕ) : ∑ t ∈ range T, k b t = ⌊S b T⌋ := by
  induction T with
  | zero => simp [S]
  | succ T ih => rw [Finset.sum_range_succ, ih, k]; ring

/-- **Bounded discrepancy**: every prefix carries the target bits to within one bit,
never more than the target. -/
theorem prefix_discrepancy (b : ℕ → ℝ) (T : ℕ) :
    S b T - 1 < (∑ t ∈ range T, k b t : ℤ) ∧ ((∑ t ∈ range T, k b t : ℤ) : ℝ) ≤ S b T := by
  rw [prefix_bits]
  exact ⟨by linarith [Int.lt_floor_add_one (S b T)], Int.floor_le _⟩

/-- **Two widths per step**: step `t` carries `⌊b t⌋` or `⌊b t⌋ + 1` bits. -/
theorem step_two_widths (b : ℕ → ℝ) (t : ℕ) :
    k b t = ⌊b t⌋ ∨ k b t = ⌊b t⌋ + 1 := by
  have hS : S b (t + 1) = S b t + b t := by simp [S, Finset.sum_range_succ]
  simp only [k, hS]
  set x := S b t
  set y := b t
  have hx := Int.floor_le x; have hy := Int.floor_le y; have hxy := Int.floor_le (x + y)
  have hx1 := Int.lt_floor_add_one x; have hy1 := Int.lt_floor_add_one y
  have hxy1 := Int.lt_floor_add_one (x + y)
  have lo : ((⌊x⌋ + ⌊y⌋ - 1 : ℤ) : ℝ) < ⌊x + y⌋ := by push_cast; linarith
  have hi : (⌊x + y⌋ : ℝ) < ((⌊x⌋ + ⌊y⌋ + 2 : ℤ) : ℝ) := by push_cast; linarith
  have lo' := Int.cast_lt.mp lo; have hi' := Int.cast_lt.mp hi
  omega

/-- Nonnegative rates give nonnegative steps. -/
theorem step_nonneg (b : ℕ → ℝ) (hb : ∀ t, 0 ≤ b t) (t : ℕ) : 0 ≤ k b t := by
  have hS : S b t ≤ S b (t + 1) := by simp [S, Finset.sum_range_succ, hb t]
  simp only [k, sub_nonneg]; exact Int.floor_mono hS

/-- A constant rate `p / q` repeats with period `q`: every `q` consecutive steps carry
exactly `p` bits (the half-rate mask is `p = 1, q = 2`). -/
theorem periodic_rate (p q : ℕ) (hq : 0 < q) (T : ℕ) :
    ∑ t ∈ Finset.Ico T (T + q), k (fun _ => (p : ℝ) / q) t = p := by
  have hS : ∀ n, S (fun _ => (p : ℝ) / q) n = n * p / q := by
    intro n; simp [S]; ring
  rw [Finset.sum_Ico_eq_sub _ (by omega), prefix_bits, prefix_bits, hS, hS]
  have hq' : (q : ℝ) ≠ 0 := by exact_mod_cast hq.ne'
  rw [show ((T + q : ℕ) : ℝ) * p / q = (T : ℝ) * p / q + p by push_cast; field_simp]
  rw [Int.floor_add_natCast]
  ring

/-- Tangent lower bound: `4^(-f) ≥ 4^(-a) * (1 - (f - a) * log 4)`. -/
theorem four_rpow_tangent (a f : ℝ) :
    (4 : ℝ) ^ (-a) * (1 - (f - a) * Real.log 4) ≤ (4 : ℝ) ^ (-f) := by
  have h4 : (4 : ℝ) ^ (-f) = (4 : ℝ) ^ (-a) * Real.exp (-(f - a) * Real.log 4) := by
    rw [Real.rpow_def_of_pos (by norm_num), Real.rpow_def_of_pos (by norm_num), ← Real.exp_add]
    congr 1; ring
  rw [h4]
  have := Real.add_one_le_exp (-(f - a) * Real.log 4)
  have hp : 0 < (4 : ℝ) ^ (-a) := by positivity
  nlinarith

/-- **Two-width loss**: mixing the integer widths `n` and `n+1` in proportion `f` costs at
least the continuous rate `n+f` (convexity) and at most `4/3` of it, about 1.25 dB, when the
steps are coded independently. A trellis that shares state across steps can do better. -/
theorem two_width_loss (f : ℝ) (h0 : 0 ≤ f) (h1 : f ≤ 1) :
    (4 : ℝ) ^ (-f) ≤ (1 - f) + f / 4 ∧ (1 - f) + f / 4 ≤ 4 / 3 * (4 : ℝ) ^ (-f) := by
  constructor
  · -- convexity of `x ↦ 4^(-x)`: below the chord on [0,1]
    have hc : ConvexOn ℝ Set.univ (fun x : ℝ => (4 : ℝ) ^ (-x)) := by
      have : (fun x : ℝ => (4 : ℝ) ^ (-x)) = fun x => Real.exp (-(Real.log 4) * x) := by
        funext x; rw [Real.rpow_def_of_pos (by norm_num)]; ring_nf
      rw [this]
      exact (convexOn_exp.comp_linearMap ((LinearMap.lsmul ℝ ℝ) (-(Real.log 4))))
    have := hc.2 (Set.mem_univ 0) (Set.mem_univ 1) (sub_nonneg.mpr h1) h0 (by ring)
    simp only [smul_eq_mul, mul_zero, mul_one, zero_add, neg_zero, Real.rpow_zero] at this
    have h4 : (4 : ℝ) ^ (-1 : ℝ) = 1 / 4 := by rw [Real.rpow_neg_one]; norm_num
    rw [h4] at this; linarith
  · have hL1 : Real.log 4 < 1.3863 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]; push_cast
      linarith [Real.log_two_lt_d9]
    have hL0 : 1.386 < Real.log 4 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]; push_cast
      linarith [Real.log_two_gt_d9]
    rcases le_or_gt f 0.72 with hf | hf
    · have t := four_rpow_tangent (1 / 2) f
      have h : (4 : ℝ) ^ (-(1 / 2 : ℝ)) = 1 / 2 := by
        rw [Real.rpow_neg (by norm_num), show (4 : ℝ) = 2 ^ (2 : ℝ) by norm_num,
          ← Real.rpow_mul (by norm_num)]; norm_num
      rw [h] at t; nlinarith
    · have t := four_rpow_tangent 1 f
      have h : (4 : ℝ) ^ (-(1 : ℝ)) = 1 / 4 := by rw [Real.rpow_neg_one]; norm_num
      rw [h] at t; nlinarith

end STCQuant.RateSchedule
