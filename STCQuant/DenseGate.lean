import Mathlib

/-!
# Rate gate and streaming time for the dense decode weights

## Model hypothesis

Teacher-forced KL of a quantized model against its bf16 reference is modeled as a floor
`F` plus a code excess `a * 4^(-R)` at rate `R` bits per weight. The floor is the KL any
tiny perturbation already produces: a one-ulp random perturbation of one projection
kind reached most of the dense-int8 KL. `a` is a code constant (quantizer, basis and
calibration fixed). This is a hypothesis about measured curves, not a theorem about
models. Everything below is conditional on it, except `streamTime_flat`.

## Results

* `excess_shift`: one extra bit divides the excess by 4.
* `gate_iff`: from one measured excess `E0` at rate `R0`, the excess at `R` is at most
  `ε` exactly when `R0 - R ≤ logb 4 (ε / E0)`.
* `int_code_one_more_bit`, `stc_code_rate`, `stc_constant_lt_gptq`: instances at the
  measured points.
* `timeshare_ge_uniform`: at equal sensitivity, time-sharing two rates is never better
  than coding at their average rate (convexity of `4^(-R)`).
* `streamTime_flat`: a streaming kernel with decode throughput `Θ` weights per second
  gains nothing from rates below `8 * BW / Θ`.
-/

namespace STCQuant.DenseGate

/-- Code excess at rate `R` with code constant `a`. -/
noncomputable def excess (a R : ℝ) : ℝ := a * (4 : ℝ) ^ (-R)

theorem excess_shift (a R d : ℝ) : excess a (R + d) = excess a R * (4 : ℝ) ^ (-d) := by
  unfold excess
  rw [show -(R + d) = -R + -d by ring, Real.rpow_add (by norm_num : (0 : ℝ) < 4)]
  ring

theorem excess_antitone (a : ℝ) (ha : 0 ≤ a) : Antitone (excess a) := by
  intro x y hxy
  unfold excess
  exact mul_le_mul_of_nonneg_left
    (Real.rpow_le_rpow_of_exponent_le (by norm_num) (by linarith)) ha

/-- **Gate rate.** If the code has excess `E0 > 0` at rate `R0`, its excess at rate `R` is
at most `ε > 0` exactly when `R0 - R ≤ logb 4 (ε / E0)`. -/
theorem gate_iff (a R0 R ε : ℝ) (hE : 0 < excess a R0) (hε : 0 < ε) :
    excess a R ≤ ε ↔ R0 - R ≤ Real.logb 4 (ε / excess a R0) := by
  have hR : excess a R = excess a R0 * (4 : ℝ) ^ (R0 - R) := by
    rw [show R = R0 + (R - R0) by ring, excess_shift]
    congr 2; ring
  rw [Real.le_logb_iff_rpow_le (by norm_num) (div_pos hε hE), hR, le_div_iff₀ hE, mul_comm]

/-- Measured GPTQ-rotated int4: excess `0.030` (KL `0.050` over the int8 floor `0.020`) at
`4.125` bits. One more bit (an int5 code, `5.125` bits) brings the excess to `0.0075`,
below the gate excess `0.010` (gate `1.5 F` with `F = 0.020`). -/
theorem int_code_one_more_bit (a : ℝ) (h : excess a (33 / 8) = 3 / 100) :
    excess a (41 / 8) = 3 / 400 ∧ excess a (41 / 8) ≤ 1 / 100 := by
  have e : excess a (41 / 8) = excess a (33 / 8) * (4 : ℝ) ^ (-(1 : ℝ)) := by
    rw [← excess_shift]; norm_num
  rw [e, h, Real.rpow_neg_one]
  constructor <;> norm_num

/-- Measured data-free STC2 on the dense linears: excess `0.26` at `2.25` bits. Under the
same law, `4.625` bits reach the gate excess `0.010` (since `26 ≤ 4^(19/8)`). -/
theorem stc_code_rate (a : ℝ) (h : excess a (9 / 4) = 26 / 100) :
    excess a (37 / 8) ≤ 1 / 100 := by
  have hE : 0 < excess a (9 / 4) := by rw [h]; norm_num
  rw [gate_iff a (9 / 4) (37 / 8) (1 / 100) hE (by norm_num), h,
    Real.le_logb_iff_rpow_le (by norm_num) (by norm_num)]
  have h8 : ((4 : ℝ) ^ (19 / 8 : ℝ)) ^ (8 : ℕ) = 4 ^ (19 : ℕ) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]; norm_num
  have h26 : (26 : ℝ) ≤ (4 : ℝ) ^ (19 / 8 : ℝ) := by
    have hp : (0 : ℝ) ≤ (4 : ℝ) ^ (19 / 8 : ℝ) := by positivity
    have : (26 : ℝ) ^ (8 : ℕ) ≤ ((4 : ℝ) ^ (19 / 8 : ℝ)) ^ (8 : ℕ) := by rw [h8]; norm_num
    exact (pow_le_pow_iff_left₀ (by norm_num) hp (by norm_num)).mp this
  have hneg : (4 : ℝ) ^ ((9 / 4 : ℝ) - 37 / 8) = ((4 : ℝ) ^ (19 / 8 : ℝ))⁻¹ := by
    rw [← Real.rpow_neg (by norm_num)]; norm_num
  rw [hneg, show (1 / 100 : ℝ) / (26 / 100) = (26 : ℝ)⁻¹ by norm_num]
  exact inv_anti₀ (by norm_num) h26

/-- The code constants `a = E0 * 4^R0` at the two measured points: data-free STC2
(`0.26` at `2.25` bits) has at most `0.7` times the constant of GPTQ-rotated int4
(`0.030` at `4.125` bits), a gain of more than 1.5 dB at equal rate. -/
theorem stc_constant_lt_gptq :
    (26 / 100 : ℝ) * (4 : ℝ) ^ (9 / 4 : ℝ) ≤ 7 / 10 * ((3 / 100) * (4 : ℝ) ^ (33 / 8 : ℝ)) := by
  have hsplit : (4 : ℝ) ^ (33 / 8 : ℝ) = (4 : ℝ) ^ (9 / 4 : ℝ) * (4 : ℝ) ^ (15 / 8 : ℝ) := by
    rw [← Real.rpow_add (by norm_num)]; norm_num
  have h8 : ((4 : ℝ) ^ (15 / 8 : ℝ)) ^ (8 : ℕ) = 4 ^ (15 : ℕ) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]; norm_num
  have hb : (260 / 21 : ℝ) ≤ (4 : ℝ) ^ (15 / 8 : ℝ) := by
    have hp : (0 : ℝ) ≤ (4 : ℝ) ^ (15 / 8 : ℝ) := by positivity
    have : (260 / 21 : ℝ) ^ (8 : ℕ) ≤ ((4 : ℝ) ^ (15 / 8 : ℝ)) ^ (8 : ℕ) := by rw [h8]; norm_num
    exact (pow_le_pow_iff_left₀ (by norm_num) hp (by norm_num)).mp this
  have hq : (0 : ℝ) < (4 : ℝ) ^ (9 / 4 : ℝ) := by positivity
  rw [hsplit]
  nlinarith

/-- **Time-sharing never beats the average rate** at equal sensitivity: a fraction `θ` of
weights at rate `R1` and the rest at `R2` has total excess at least that of every weight
at `θ R1 + (1 - θ) R2`. Per-matrix mixes gain only from unequal sensitivities. -/
theorem timeshare_ge_uniform (a R1 R2 θ : ℝ) (ha : 0 ≤ a) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) :
    excess a (θ * R1 + (1 - θ) * R2) ≤ θ * excess a R1 + (1 - θ) * excess a R2 := by
  have hc : ConvexOn ℝ Set.univ (fun x : ℝ => (4 : ℝ) ^ (-x)) := by
    have : (fun x : ℝ => (4 : ℝ) ^ (-x)) = fun x => Real.exp (-(Real.log 4) * x) := by
      funext x; rw [Real.rpow_def_of_pos (by norm_num)]; ring_nf
    rw [this]
    exact convexOn_exp.comp_linearMap ((LinearMap.lsmul ℝ ℝ) (-(Real.log 4)))
  have := hc.2 (Set.mem_univ R1) (Set.mem_univ R2) h0 (sub_nonneg.mpr h1) (by ring)
  simp only [smul_eq_mul] at this
  unfold excess
  nlinarith [mul_le_mul_of_nonneg_left this ha]

/-- Streaming time of `W` weights at `R` bits each: the larger of the bandwidth term
(bytes over `BW`) and the decode term (weights over the decoder throughput `Θ`). -/
noncomputable def streamTime (W R BW Θ : ℝ) : ℝ := max (W * R / (8 * BW)) (W / Θ)

/-- **Throughput floor.** Below the crossover rate `8 BW / Θ` the kernel is decode-bound:
lowering the rate further does not reduce its time. -/
theorem streamTime_flat (W R BW Θ : ℝ) (hW : 0 ≤ W) (hBW : 0 < BW) (hΘ : 0 < Θ)
    (hR : R ≤ 8 * BW / Θ) : streamTime W R BW Θ = W / Θ := by
  unfold streamTime
  apply max_eq_right
  have hRΘ : R * Θ ≤ 8 * BW := (le_div_iff₀ hΘ).mp hR
  rw [div_le_div_iff₀ (by positivity) hΘ]
  nlinarith

/-- Lowering the rate from `R1` to `R2` saves at most the bandwidth difference. -/
theorem streamTime_saving_le (W R1 R2 BW Θ : ℝ) (hW : 0 ≤ W) (hBW : 0 < BW)
    (h : R2 ≤ R1) :
    streamTime W R1 BW Θ - streamTime W R2 BW Θ ≤ W * (R1 - R2) / (8 * BW) := by
  unfold streamTime
  have hd : W * R1 / (8 * BW) = W * R2 / (8 * BW) + W * (R1 - R2) / (8 * BW) := by ring
  have hn : 0 ≤ W * (R1 - R2) / (8 * BW) := by
    apply div_nonneg (mul_nonneg hW (by linarith)) (by positivity)
  rcases le_total (W * R1 / (8 * BW)) (W / Θ) with h1 | h1
  · rw [max_eq_right h1]
    have : W / Θ ≤ max (W * R2 / (8 * BW)) (W / Θ) := le_max_right _ _
    linarith
  · rw [max_eq_left h1]
    have : W * R2 / (8 * BW) ≤ max (W * R2 / (8 * BW)) (W / Θ) := le_max_left _ _
    linarith

end STCQuant.DenseGate
