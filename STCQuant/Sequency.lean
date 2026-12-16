import Mathlib
import STCQuant.WaterFill
import STCQuant.SpectralWaterFilling

/-!
# Sequency-ordered Walsh coding: invariance and the water-filling gain

This module isolates the two exact facts behind a channel-permutation plus
sequency-ordered Walsh experiment.

1. An orthogonal change of basis preserves squared error.  The Walsh-Hadamard
   transform is orthogonal, so transforming a weight row and its reconstruction
   cannot change the reconstruction error.  Any gain must come from the shape of
   the coefficient variances and from allocating rate to that shape.

2. Under the Gaussian reverse water-filling model, the best distortion at mean
   rate `R` is `n * GM(w) * 4^(-R)`, while the white (uniform-rate) code has
   distortion `n * AM(w) * 4^(-R)`.  The exact gain is therefore
   `AM(w) / GM(w)`, i.e. `10 log10(AM/GM)` dB or `log_4(AM/GM)` bits per weight.

For a block code with one transmitted scale `s_b` per block, only the
normalized profile `E[y_(b,k)^2 / s_b^2]` is available to a per-coefficient
allocation.  When `s_b` is the block RMS, the arithmetic mean of that profile is
exactly one, so the gain is `1 / GM` and the block energy cancels.

The empirical question, whether Qwen4 weight rows have a sufficiently
non-uniform normalized profile, is not a Lean claim.  It is measured in
`benchmarks/bench_sequency.py`.
-/

namespace STCQuant.Sequency

open Finset
open scoped Matrix

/-- Arithmetic mean of a finite family of positive weights. -/
noncomputable def AM {ι : Type*} [Fintype ι] (w : ι → ℝ) : ℝ :=
  (∑ i, w i) / (Fintype.card ι : ℝ)

/-- Distortion of the white code: every coefficient receives the same rate `R`. -/
noncomputable def whiteDistortion {ι : Type*} [Fintype ι] (w : ι → ℝ) (R : ℝ) : ℝ :=
  ∑ v, w v * (4 : ℝ) ^ (-R)

/-- **An orthogonal change of basis preserves squared error exactly.**
Reuses `orthonormal_dot_and_norm_invariance`; orthogonality is the only
hypothesis, so the result applies to any Walsh-Hadamard or RHT block. -/
theorem orthogonal_sq_error_invariant {D : ℕ}
    (G : Matrix (Fin D) (Fin D) ℝ) (hG : Gᵀ * G = 1)
    (x y : Fin D → ℝ) :
    dotProduct (G *ᵥ x - G *ᵥ y) (G *ᵥ x - G *ᵥ y) =
      dotProduct (x - y) (x - y) := by
  rw [← Matrix.mulVec_sub]
  exact (OPQ.SpectralWaterFilling.orthonormal_dot_and_norm_invariance G hG
    (x - y) (x - y) (x - y)).2

/-- **Orthogonal conjugation preserves the arithmetic mean of the diagonal.**
The diagonal of `G * S * Gᵀ` is the variance profile after an orthogonal basis
change.  Its sum, and hence its arithmetic mean, equals that of `S`; only the
geometric mean can move. -/
theorem orthogonal_am_diag_invariant {D : ℕ}
    (G S : Matrix (Fin D) (Fin D) ℝ) (hG : Gᵀ * G = 1) :
    (∑ i, (G * S * Gᵀ) i i) = ∑ i, S i i := by
  have h2 : Matrix.trace (G * S * Gᵀ) = Matrix.trace S := by
    rw [Matrix.trace_mul_comm (G * S) Gᵀ, ← Matrix.mul_assoc, hG, Matrix.one_mul]
  simpa [Matrix.trace] using h2

/-- **The white code's distortion in terms of the arithmetic mean.** -/
theorem whiteDistortion_eq_card_mul_AM_mul_rpow {ι : Type*} [Fintype ι] [Nonempty ι]
    (w : ι → ℝ) (R : ℝ) :
    whiteDistortion w R =
      (Fintype.card ι : ℝ) * AM w * (4 : ℝ) ^ (-R) := by
  have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [whiteDistortion, ← Finset.sum_mul, AM]
  field_simp

/-- **Reverse water-filling never loses to the white code.**  This is
`STCQuant.WaterFill.waterfill_le` at the uniform allocation `b = R`. -/
theorem waterfill_le_white {ι : Type*} [Fintype ι] [Nonempty ι]
    (w : ι → ℝ) (R : ℝ) (hw : ∀ v, 0 < w v) :
    (Fintype.card ι : ℝ) * STCQuant.WaterFill.GM w * (4 : ℝ) ^ (-R) ≤
      whiteDistortion w R := by
  have h := STCQuant.WaterFill.waterfill_le w (fun _ => R) R hw (by simp)
  simpa [whiteDistortion] using h

/-- **Exact water-filling gain over the white code: `AM / GM`.** -/
theorem white_over_waterfill_eq_AM_div_GM {ι : Type*} [Fintype ι] [Nonempty ι]
    (w : ι → ℝ) (R : ℝ) (hw : ∀ v, 0 < w v) :
    whiteDistortion w R /
        ((Fintype.card ι : ℝ) * STCQuant.WaterFill.GM w * (4 : ℝ) ^ (-R)) =
      AM w / STCQuant.WaterFill.GM w := by
  rw [whiteDistortion_eq_card_mul_AM_mul_rpow w R]
  have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hG : STCQuant.WaterFill.GM w ≠ 0 := (STCQuant.WaterFill.GM_pos w hw).ne'
  have h4 : (4 : ℝ) ^ (-R) ≠ 0 := by positivity
  field_simp

/-- **The rate that realizes the gain.**  Allocating
`b = log_4(AM/GM)` extra bits per weight turns the distortion factor
`AM/GM` into `GM/AM`, which is the reverse-water-filling gain. -/
theorem rpow_gain_bits_eq_GM_div_AM {ι : Type*} [Fintype ι] [Nonempty ι]
    (w : ι → ℝ) (hw : ∀ v, 0 < w v) :
    (4 : ℝ) ^ (-(Real.log (AM w / STCQuant.WaterFill.GM w) / Real.log 4)) =
      STCQuant.WaterFill.GM w / AM w := by
  have hAM : 0 < AM w := by
    rw [AM]
    exact div_pos (Finset.sum_pos (fun i _ => hw i) Finset.univ_nonempty)
      (by exact_mod_cast Fintype.card_pos)
  have hG : 0 < STCQuant.WaterFill.GM w := STCQuant.WaterFill.GM_pos w hw
  have hq : 0 < AM w / STCQuant.WaterFill.GM w := div_pos hAM hG
  have h4 : (4 : ℝ) ^ (Real.log (AM w / STCQuant.WaterFill.GM w) / Real.log 4) =
      AM w / STCQuant.WaterFill.GM w := by
    rw [← Real.logb, Real.rpow_logb (by norm_num) (by norm_num) hq]
  rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4), h4, inv_div]

/-- **The gain in bits per weight is `(1/2) log₂(AM/GM)`.** -/
theorem gain_bits_eq_half_log2 {ι : Type*} [Fintype ι] [Nonempty ι]
    (w : ι → ℝ) (_hw : ∀ v, 0 < w v) :
    Real.log (AM w / STCQuant.WaterFill.GM w) / Real.log 4 =
      (1 / 2) * (Real.log (AM w / STCQuant.WaterFill.GM w) / Real.log 2) := by
  have h2 : Real.log (2 : ℝ) ≠ 0 := (Real.log_pos (by norm_num)).ne'
  have h4 : Real.log (4 : ℝ) = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
    norm_num
  rw [h4]
  field_simp

/-- **Per-block RMS normalization makes the normalized coefficients sum to `D`.**
This is the exact algebraic reason a transmitted block scale removes block
energy from a per-coefficient allocation. -/
theorem rms_normalized_sum_eq_card {D : ℕ} (hD : 0 < D) (y : Fin D → ℝ)
    (hS : ∑ i, y i ^ 2 ≠ 0) :
    ∑ i, y i ^ 2 / ((1 / (D : ℝ)) * ∑ j, y j ^ 2) = (D : ℝ) := by
  have hD' : (D : ℝ) ≠ 0 := by exact_mod_cast hD.ne'
  rw [← Finset.sum_div]
  field_simp [hD', hS]

/-- **The arithmetic mean of an RMS-normalized 128-coefficient profile is one.**
Consequently the normalized water-filling gain is `1 / GM`, independent of the
block energy. -/
theorem rms_normalized_mean_one {D : ℕ} (hD : 0 < D) (y : Fin D → ℝ)
    (hS : ∑ i, y i ^ 2 ≠ 0) :
    (∑ i, y i ^ 2 / ((1 / (D : ℝ)) * ∑ j, y j ^ 2)) / (D : ℝ) = 1 := by
  rw [rms_normalized_sum_eq_card hD y hS]
  have hD' : (D : ℝ) ≠ 0 := by exact_mod_cast hD.ne'
  field_simp

end STCQuant.Sequency
