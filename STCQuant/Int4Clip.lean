import Mathlib
import STCQuant.SpectralWaterFilling

/-!
# Int4 clipping: error split and the limits of the strict-clip claim

Per-128 symmetric int4 with clip `c = 7 s` and fp16 scale `s` maps a weight `w` to a
nearest level inside `[-c, c]`. This module isolates the two terms of the per-weight error:

* inside the clip, `|w - q| <= s / 2` (the granular term);
* outside the clip, `|w - q| = |w| - c` (the clipping term).

The experiment in `benchmarks/bench_int4clip_oracle.py` searches the clip ratio and also
refines the scale on calibration hidden states. The theory says what the search can and
cannot assume. In particular, the common claim that the MSE-optimal clip is *strictly*
below absmax whenever the top level holds one weight is false for a finite weight set;
`counterMSE_strict` gives a two-weight counterexample whose unique MSE optimum is exactly
absmax. Whether the Qwen4 groups are in the favorable regime is a measurement.

The rotation used by the experiment is an orthonormal change of basis. Its squared error
is unchanged by `OPQ.SpectralWaterFilling.orthonormal_dot_and_norm_invariance`; the
corollary `rotated_weight_mse_eq` records that reuse.
-/
namespace STCQuant.Int4Clip

open Finset
open scoped Matrix

/-- Nearest integer, ties toward `+infinity`. -/
noncomputable def nearestInt (x : ℝ) : ℤ := Int.floor (x + 1 / 2)

/-- Round-to-nearest is within half a step. This is the only rounding fact the error
split needs; it is not a floating-point claim. -/
theorem abs_sub_nearestInt_le_half (x : ℝ) :
    |x - (nearestInt x : ℝ)| ≤ 1 / 2 := by
  have h1 : (nearestInt x : ℝ) ≤ x + 1 / 2 := by
    simpa [nearestInt] using Int.floor_le (x + 1 / 2)
  have h2 : x + 1 / 2 < (nearestInt x : ℝ) + 1 := by
    simp [nearestInt]
  rw [abs_le]
  constructor <;> linarith

/-- Symmetric int4 quantizer with step `s`: nearest level of `s * Z` inside `[-7 s, 7 s]`,
and saturation at the endpoint outside. The scale is a real here; the experiment stores it
as fp16 and measures that rounding separately. -/
noncomputable def symQuant (s w : ℝ) : ℝ :=
  if |w| ≤ 7 * s then s * (nearestInt (w / s) : ℝ)
  else if 0 < w then 7 * s else -(7 * s)

/-- Inside the clip, the error is at most half a step. -/
theorem int4_error_inside (s w : ℝ) (hs : 0 < s) (hw : |w| ≤ 7 * s) :
    |w - symQuant s w| ≤ s / 2 := by
  rw [symQuant, ite_eq_left hw]
  have hq := abs_sub_nearestInt_le_half (w / s)
  have hrew : w - s * (nearestInt (w / s) : ℝ) =
      s * (w / s - (nearestInt (w / s) : ℝ)) := by
    rw [mul_sub, mul_div_cancel₀ w hs.ne']
  rw [hrew, abs_mul, abs_of_pos hs]
  nlinarith [hq]

/-- Outside the clip, the error is exactly the distance to the saturation endpoint. -/
theorem int4_error_outside (s w : ℝ) (hs : 0 < s) (hw : 7 * s < |w|) :
    |w - symQuant s w| = |w| - 7 * s := by
  have hnot : ¬ |w| ≤ 7 * s := by linarith
  rw [symQuant, ite_eq_right hnot]
  have hwne : w ≠ 0 := by
    intro h
    rw [h, abs_zero] at hw
    linarith
  rcases lt_or_gt_of_ne hwne with hneg | hpos
  · have hsym : ¬ 0 < w := not_lt.mpr (le_of_lt hneg)
    rw [ite_eq_right hsym]
    have habs : |w| = -w := abs_of_neg hneg
    have hlt : w - (-(7 * s)) < 0 := by linarith
    rw [abs_of_neg hlt, habs]
    ring
  · rw [ite_eq_left hpos]
    have habs : |w| = w := abs_of_pos hpos
    have hgt : 0 < w - 7 * s := by linarith
    rw [abs_of_pos hgt, habs]

/-- **Per-weight error split.** For a positive step, the int4 error is bounded by `s / 2`
inside the clip and equals `|w| - 7 s` outside it. -/
theorem int4_error_split (s w : ℝ) (hs : 0 < s) :
    (|w| ≤ 7 * s → |w - symQuant s w| ≤ s / 2) ∧
      (7 * s < |w| → |w - symQuant s w| = |w| - 7 * s) :=
  ⟨fun h => int4_error_inside s w hs h, fun h => int4_error_outside s w hs h⟩

/-- **Rotation preserves the squared error.** Reuses
`OPQ.SpectralWaterFilling.orthonormal_dot_and_norm_invariance` by substitution: an
orthonormal `H` preserves the squared distance between any weight vector and any
reconstruction. This is why the rotated and unrotated variants are compared at equal
weight-space error, not at equal rotated-domain error. -/
theorem rotated_weight_mse_eq {n : ℕ} (H : Matrix (Fin n) (Fin n) ℝ)
    (hH : Hᵀ * H = 1) (w q : Fin n → ℝ) :
    ∑ i, ((H *ᵥ w) i - (H *ᵥ q) i) ^ 2 = ∑ i, (w i - q i) ^ 2 := by
  have hsub : H *ᵥ w - H *ᵥ q = H *ᵥ (w - q) := by
    rw [Matrix.mulVec_sub]
  have h := (OPQ.SpectralWaterFilling.orthonormal_dot_and_norm_invariance
    H hH (w - q) (w - q) (w - q)).2
  rw [← hsub] at h
  simpa [dotProduct, sq] using h

/-- Clip-MSE of a finite weight group at clip `c` with scale `c / 7`. -/
noncomputable def clipMSE {ι : Type*} [Fintype ι] (w : ι → ℝ) (c : ℝ) : ℝ :=
  ∑ i, (w i - symQuant (c / 7) (w i)) ^ 2

/-- A nearest integer of a nonnegative number below `1 / 2` is zero. -/
theorem nearestInt_eq_zero_of_nonneg_lt_half (x : ℝ) (h0 : 0 ≤ x) (h1 : x < 1 / 2) :
    nearestInt x = 0 := by
  rw [nearestInt, Int.floor_eq_iff]
  constructor <;> linarith

/-- The two-weight counterexample: one weight at `1`, one at `1 / 100`. -/
noncomputable def counterW : Fin 2 → ℝ := ![1, 1 / 100]

/-- At absmax clip `c = 1` the first weight is exact and the small weight rounds to zero. -/
theorem counterMSE_one : clipMSE counterW 1 = 1 / 10000 := by
  norm_num [clipMSE, counterW, symQuant, nearestInt, Int.floor_eq_iff]

/-- For `c <= 9/10`, the top weight is clipped and its squared error already exceeds the
absmax-clip MSE. -/
theorem counterMSE_small (c : ℝ) (hc0 : 0 < c) (hc : c ≤ 9 / 10) :
    1 / 100 ≤ clipMSE counterW c := by
  have hnot : ¬ |(1 : ℝ)| ≤ 7 * (c / 7) := by
    have hc' : 7 * (c / 7) = c := by field_simp
    rw [hc', abs_one]
    linarith
  have hsym : symQuant (c / 7) (1 : ℝ) = c := by
    rw [symQuant, ite_eq_right hnot, ite_eq_left (by norm_num : (0 : ℝ) < 1)]
    field_simp
  have hterm : (1 - c) ^ 2 ≤ clipMSE counterW c := by
    rw [clipMSE, Fin.sum_univ_two]
    simp only [counterW, Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [hsym]
    nlinarith [sq_nonneg (1 / 100 - symQuant (c / 7) (1 / 100))]
  have hc1 : 1 / 10 ≤ 1 - c := by linarith
  have hsq : (1 / 10) ^ 2 ≤ (1 - c) ^ 2 := by nlinarith [sq_nonneg (1 - c - 1 / 10)]
  nlinarith

/-- For `9/10 <= c < 1`, the top weight is clipped and the small weight still rounds to
zero, so the MSE is `(1 - c)^2 + 1/10000`, strictly above the absmax value. -/
theorem counterMSE_large (c : ℝ) (hc0 : 0 < c) (hc09 : 9 / 10 ≤ c) (hc1 : c < 1) :
    1 / 10000 < clipMSE counterW c := by
  have hnot : ¬ |(1 : ℝ)| ≤ 7 * (c / 7) := by
    have hc' : 7 * (c / 7) = c := by field_simp
    rw [hc', abs_one]
    linarith
  have hsym : symQuant (c / 7) (1 : ℝ) = c := by
    rw [symQuant, ite_eq_right hnot, ite_eq_left (by norm_num : (0 : ℝ) < 1)]
    field_simp
  have hinside : |(1 / 100 : ℝ)| ≤ 7 * (c / 7) := by
    have hc' : 7 * (c / 7) = c := by field_simp
    rw [hc', abs_of_pos (by norm_num : (0 : ℝ) < 1 / 100)]
    linarith
  have hq : nearestInt ((1 / 100 : ℝ) / (c / 7)) = 0 := by
    apply nearestInt_eq_zero_of_nonneg_lt_half
    · positivity
    · have hx : (1 / 100 : ℝ) / (c / 7) = 7 / (100 * c) := by field_simp
      rw [hx, div_lt_iff₀ (by positivity : (0 : ℝ) < 100 * c)]
      nlinarith
  have hsym2 : symQuant (c / 7) (1 / 100 : ℝ) = 0 := by
    rw [symQuant, ite_eq_left hinside, hq]
    ring
  have hterm : clipMSE counterW c = (1 - c) ^ 2 + 1 / 10000 := by
    rw [clipMSE, Fin.sum_univ_two]
    simp only [counterW, Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [hsym, hsym2]
    norm_num
  rw [hterm]
  have hpos : 0 < (1 - c) ^ 2 := by
    have : 0 < 1 - c := by linarith
    positivity
  linarith

/-- **The strict-clip claim is false.** For the two-weight group `{1, 1/100}`, every clip
`c < 1` has strictly larger MSE than the absmax clip `c = 1`, so the unique MSE-optimal
clip is absmax. At `c = 1` the top level holds exactly the weight `1` and the other weight
sits at level zero, so the hypothesis "more than one level is used and the top level holds
one weight" is satisfied. -/
theorem counterMSE_strict (c : ℝ) (hc0 : 0 < c) (hc1 : c < 1) :
    clipMSE counterW 1 < clipMSE counterW c := by
  rw [counterMSE_one]
  by_cases hc : c ≤ 9 / 10
  · have h := counterMSE_small c hc0 hc
    linarith
  · have hc09 : 9 / 10 ≤ c := le_of_not_ge hc
    have h := counterMSE_large c hc0 hc09 hc1
    linarith

end STCQuant.Int4Clip
