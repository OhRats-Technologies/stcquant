import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic

/-!
# Ideal-codec ceiling: the simulated backward test channel

`benchmarks/run_qwen4_ideal_codec_ceiling.py` replaces a weight row `x` by
`xHat = (1 - D) x + sqrt (D (1 - D)) z` with a noise row `z` that is uncorrelated with
`x` and has the energy of `x` (`⟪x, z⟫ = 0`, `‖z‖ = ‖x‖`; in the runner these hold in
expectation for `z ~ N(0, σ_row² I)`). This file proves that the construction is exactly
the Gaussian backward test channel at relative distortion `D`:

1. `test_channel_mse`: `‖xHat - x‖² = D ‖x‖²`.
2. `test_channel_energy`: `‖xHat‖² = (1 - D) ‖x‖²` (the MMSE shrinkage of
   `backward_test_channel_variance_exact`).
3. `test_channel_orthogonal`: `⟪xHat, x - xHat⟫ = 0`, the MMSE orthogonality condition.
4. `ideal_rate_monotone`: `D = 4^(-R)` strictly decreases in the effective rate, so at
   fixed bytes a codec at relative distortion `D_act > 4^(-R)` is beaten by the channel.
5. `distortion_gap_in_bits`: a distortion ratio `D_act / 4^(-R) = 4^Δ` equals an
   effective-rate loss of exactly `Δ` bits per weight.
-/

namespace STCQuant.F2BP.IdealCodecCeiling

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Simulated test-channel reconstruction. -/
noncomputable def channel (D : ℝ) (x z : E) : E :=
  (1 - D) • x + Real.sqrt (D * (1 - D)) • z

theorem test_channel_mse {D : ℝ} (hD0 : 0 ≤ D) (hD1 : D ≤ 1) {x z : E}
    (hxz : inner ℝ x z = 0) (hz : ‖z‖ = ‖x‖) :
    ‖channel D x z - x‖ ^ 2 = D * ‖x‖ ^ 2 := by
  have hs : Real.sqrt (D * (1 - D)) ^ 2 = D * (1 - D) :=
    Real.sq_sqrt (mul_nonneg hD0 (by linarith))
  have h : channel D x z - x = (-D) • x + Real.sqrt (D * (1 - D)) • z := by
    simp only [channel]; module
  rw [h, norm_add_sq_real, inner_smul_left, inner_smul_right, hxz, norm_smul, norm_smul,
    Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs, hs, hz]
  simp
  ring

theorem test_channel_energy {D : ℝ} (hD0 : 0 ≤ D) (hD1 : D ≤ 1) {x z : E}
    (hxz : inner ℝ x z = 0) (hz : ‖z‖ = ‖x‖) :
    ‖channel D x z‖ ^ 2 = (1 - D) * ‖x‖ ^ 2 := by
  have hs : Real.sqrt (D * (1 - D)) ^ 2 = D * (1 - D) :=
    Real.sq_sqrt (mul_nonneg hD0 (by linarith))
  rw [channel, norm_add_sq_real, inner_smul_left, inner_smul_right, hxz, norm_smul, norm_smul,
    Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs, hs, hz]
  simp
  ring

theorem test_channel_orthogonal {D : ℝ} (hD0 : 0 ≤ D) (hD1 : D ≤ 1) {x z : E}
    (hxz : inner ℝ x z = 0) (hz : ‖z‖ = ‖x‖) :
    inner ℝ (channel D x z) (x - channel D x z) = 0 := by
  have hs : Real.sqrt (D * (1 - D)) * Real.sqrt (D * (1 - D)) = D * (1 - D) :=
    Real.mul_self_sqrt (mul_nonneg hD0 (by linarith))
  have h : x - channel D x z = D • x - Real.sqrt (D * (1 - D)) • z := by
    simp only [channel]; module
  have hzx : inner ℝ z x = 0 := by rw [real_inner_comm]; exact hxz
  rw [h, channel]
  simp only [inner_add_left, inner_sub_right, inner_smul_left, inner_smul_right,
    hxz, hzx, real_inner_self_eq_norm_sq, hz]
  simp only [RCLike.conj_to_real]
  linear_combination (-‖x‖ ^ 2) * hs

theorem ideal_rate_monotone {R₁ R₂ : ℝ} (h : R₁ < R₂) :
    (4 : ℝ) ^ (-R₂) < (4 : ℝ) ^ (-R₁) :=
  Real.rpow_lt_rpow_of_exponent_lt (by norm_num) (by linarith)

theorem distortion_gap_in_bits (R Δ : ℝ) :
    (4 : ℝ) ^ (-R) * (4 : ℝ) ^ Δ = (4 : ℝ) ^ (-(R - Δ)) := by
  rw [← Real.rpow_add (by norm_num)]
  ring_nf

end STCQuant.F2BP.IdealCodecCeiling
