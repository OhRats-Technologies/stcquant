import Mathlib
import STCQuant.SpectralWaterFilling

/-! Seed selection for block-128 absmax uniform quantization.

For a block `w`, a symmetric `q`-bit uniform quantizer with positive level count
`L = 2^(q-1) - 1` and step `s = A / L` maps each coordinate to the nearest grid point
`k * s` with integer `k` clamped to `[-L, L]`. Inside the clip range `|w i| <= A = L s`,
every coordinate has error at most `s / 2`, hence mean squared error at most
`A^2 / (4 L^2)`. For int4 (`L = 7`) this is `A^2 / 196`.

An orthonormal rotation preserves squared norm (`orthonormal_dot_and_norm_invariance` from
`STCQuant.SpectralWaterFilling`), so every rotation has peak `A` at least the root mean
square `sqrt ((sum i, w i^2) / n)`. Selecting the best of `S` independent sign seeds cannot
push the peak below that RMS floor. Storing the selected seed index costs `log_2 S / n`
bits per weight; with a 4-bit payload and a 16-bit fp16 absmax scale per 128 weights the
total is `4 + 16 / n + log_2 S / n`, equal to `67 / 16` at `S = 256` and `135 / 32` at
`S = 4096`.

The expected order-statistic reduction of the best-of-S peak under independent sign draws
is a probabilistic hypothesis, not formalized in this module. -/
namespace STCQuant.SeedSelection

open Finset
open Matrix

/-- Signed uniform grid quantizer: nearest integer multiple of `s`, clipped to `[-L, L]`. -/
noncomputable def gridQuant (L : ℤ) (s x : ℝ) : ℝ :=
  ((max (-L) (min L (round (x / s))) : ℤ) : ℝ) * s

/-- Int4 symmetric absmax quantizer with scale `s = A / 7`. -/
noncomputable def int4Quant (A x : ℝ) : ℝ :=
  gridQuant 7 (A / 7) x

/-- **Absmax-quantizer error bound**: for positive step `s`, integer level bound `L > 0`,
and any coordinate inside the clip range `|x| <= L * s`, nearest-grid rounding with
clamping attains error at most `s / 2`. -/
theorem grid_quant_error_le_half {L : ℤ} (hL : 0 < L) (s x : ℝ) (hs : 0 < s)
    (hx : |x| ≤ (L : ℝ) * s) :
    |x - gridQuant L s x| ≤ s / 2 := by
  have hLr : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  have hx' : |x / s| ≤ (L : ℝ) := by
    rw [abs_div, abs_of_pos hs, div_le_iff₀ hs]
    exact hx
  have hxlo : -(L : ℝ) ≤ x / s := (abs_le.mp hx').1
  have hxhi : x / s ≤ (L : ℝ) := (abs_le.mp hx').2
  set k : ℤ := round (x / s)
  have hk_hi : k ≤ L := by
    have h1 : (k : ℝ) ≤ x / s + 1 / 2 := round_le_add_half (x / s)
    by_contra h
    push Not at h
    have h2 : ((L + 1 : ℤ) : ℝ) ≤ (k : ℝ) := by exact_mod_cast h
    have h3 : ((L + 1 : ℤ) : ℝ) = (L : ℝ) + 1 := by norm_num
    linarith
  have hk_lo : -L ≤ k := by
    have h1 : x / s - 1 / 2 < (k : ℝ) := sub_half_lt_round (x / s)
    by_contra h
    push Not at h
    have h2 : (k : ℝ) ≤ ((-L - 1 : ℤ) : ℝ) := by exact_mod_cast (show k ≤ -L - 1 by omega)
    have h3 : ((-L - 1 : ℤ) : ℝ) = -(L : ℝ) - 1 := by norm_num
    linarith
  have hclamp : max (-L) (min L k) = k := by
    rw [min_eq_right hk_hi, max_eq_right hk_lo]
  unfold gridQuant
  rw [hclamp]
  have hround : |x / s - (k : ℝ)| ≤ 1 / 2 := abs_sub_round (x / s)
  have hdist : x - (k : ℝ) * s = s * (x / s - (k : ℝ)) := by
    field_simp [hs.ne']
  rw [hdist, abs_mul, abs_of_pos hs]
  calc s * |x / s - (k : ℝ)| ≤ s * (1 / 2) :=
        mul_le_mul_of_nonneg_left hround hs.le
    _ = s / 2 := by ring

/-- Int4 special case of the absmax-quantizer error bound: inside `|x| <= A`, nearest
multiple of `s = A / 7` differs by at most `s / 2 = A / 14`. -/
theorem int4_quant_error_le_half (A x : ℝ) (hA : 0 < A) (hx : |x| ≤ A) :
    |x - int4Quant A x| ≤ (A / 7) / 2 := by
  unfold int4Quant
  refine grid_quant_error_le_half (by norm_num : (0 : ℤ) < 7) (A / 7) x (by positivity) ?_
  simpa [mul_div_cancel₀ _ (by norm_num : (7 : ℝ) ≠ 0)] using hx

/-- **Int4 MSE bound from the block peak**: if every coordinate satisfies `|w i| <= A`
with `A > 0`, absmax-scaled int4 quantization has mean squared error at most `A^2 / 196`. -/
theorem int4_mse_le_peak_sq {ι : Type*} [Fintype ι] [Nonempty ι]
    (w : ι → ℝ) (A : ℝ) (hA : 0 < A) (hmax : ∀ i, |w i| ≤ A) :
    (1 / (Fintype.card ι : ℝ)) * ∑ i, (w i - int4Quant A (w i)) ^ 2 ≤ A ^ 2 / 196 := by
  have hcard : (0 : ℝ) < (Fintype.card ι : ℝ) := by
    exact_mod_cast Fintype.card_pos
  have hterm : ∀ i, (w i - int4Quant A (w i)) ^ 2 ≤ (A / 14) ^ 2 := by
    intro i
    have h := int4_quant_error_le_half A (w i) hA (hmax i)
    have hnonneg : 0 ≤ |w i - int4Quant A (w i)| := abs_nonneg _
    have hsq : |w i - int4Quant A (w i)| ^ 2 ≤ ((A / 7) / 2) ^ 2 :=
      pow_le_pow_left₀ hnonneg h 2
    have h14 : (A / 7) / 2 = A / 14 := by ring
    rw [h14] at hsq
    rwa [sq_abs] at hsq
  have hsum : ∑ i, (w i - int4Quant A (w i)) ^ 2 ≤
      (Fintype.card ι : ℝ) * (A / 14) ^ 2 := by
    calc ∑ i, (w i - int4Quant A (w i)) ^ 2
        ≤ ∑ _i : ι, (A / 14) ^ 2 := Finset.sum_le_sum (fun i _ => hterm i)
      _ = (Fintype.card ι : ℝ) * (A / 14) ^ 2 := by simp
  have hscale : (1 / (Fintype.card ι : ℝ)) *
      ((Fintype.card ι : ℝ) * (A / 14) ^ 2) = A ^ 2 / 196 := by
    field_simp [hcard.ne']
    ring
  calc (1 / (Fintype.card ι : ℝ)) * ∑ i, (w i - int4Quant A (w i)) ^ 2
      ≤ (1 / (Fintype.card ι : ℝ)) * ((Fintype.card ι : ℝ) * (A / 14) ^ 2) :=
        mul_le_mul_of_nonneg_left hsum (by positivity)
    _ = A ^ 2 / 196 := hscale

/-- **Normalized MSE bound**: the same bound divided by the block mean square
`(sum w_i^2) / n`, expressed using the peak-to-RMS squared ratio `A^2 / rms^2`. -/
theorem int4_nmse_le_peak_ratio_sq {ι : Type*} [Fintype ι] [Nonempty ι]
    (w : ι → ℝ) (A : ℝ) (hA : 0 < A) (hmax : ∀ i, |w i| ≤ A)
    (hpos : 0 < ∑ i, w i ^ 2) :
    (∑ i, (w i - int4Quant A (w i)) ^ 2) / (∑ i, w i ^ 2) ≤
      (A ^ 2 / ((∑ i, w i ^ 2) / (Fintype.card ι : ℝ))) / 196 := by
  have hcard : (0 : ℝ) < (Fintype.card ι : ℝ) := by
    exact_mod_cast Fintype.card_pos
  have hmse := int4_mse_le_peak_sq w A hA hmax
  have hsumerr : ∑ i, (w i - int4Quant A (w i)) ^ 2 ≤
      (Fintype.card ι : ℝ) * (A ^ 2 / 196) := by
    have := mul_le_mul_of_nonneg_left hmse hcard.le
    have hc : (Fintype.card ι : ℝ) *
        ((1 / (Fintype.card ι : ℝ)) * ∑ i, (w i - int4Quant A (w i)) ^ 2) =
        ∑ i, (w i - int4Quant A (w i)) ^ 2 := by
      field_simp [hcard.ne']
    rw [hc] at this
    simpa [mul_div_assoc] using this
  have hrhs : (A ^ 2 / ((∑ i, w i ^ 2) / (Fintype.card ι : ℝ))) / 196 =
      ((Fintype.card ι : ℝ) * (A ^ 2 / 196)) / (∑ i, w i ^ 2) := by
    field_simp [hcard.ne', hpos.ne']
  rw [hrhs]
  exact div_le_div_of_nonneg_right hsumerr hpos.le

/-- **RMS floor of any orthonormal rotation**: an upper bound `A` on the rotated coordinates
of `w` is at least the root mean square of `w`, because the rotation preserves squared norm.
Reuses `orthonormal_dot_and_norm_invariance` from `STCQuant.SpectralWaterFilling`. -/
theorem orthonormal_peak_ge_rms {n : ℕ} (hn : 0 < n)
    (H : Matrix (Fin n) (Fin n) ℝ) (hH : Hᵀ * H = 1) (w : Fin n → ℝ) (A : ℝ)
    (hA : ∀ i, |(H *ᵥ w) i| ≤ A) :
    Real.sqrt ((∑ i, w i ^ 2) / (n : ℝ)) ≤ A := by
  have hn' : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hnorm := (OPQ.SpectralWaterFilling.orthonormal_dot_and_norm_invariance H hH w w w).2
  have hdot : (H *ᵥ w) ⬝ᵥ (H *ᵥ w) = ∑ i, ((H *ᵥ w) i) ^ 2 := by
    simp [dotProduct, pow_two]
  have hdotw : w ⬝ᵥ w = ∑ i, w i ^ 2 := by
    simp [dotProduct, pow_two]
  rw [hdot, hdotw] at hnorm
  have hsq : ∀ i, ((H *ᵥ w) i) ^ 2 ≤ A ^ 2 := by
    intro i
    have := hA i
    have hsqabs : ((H *ᵥ w) i) ^ 2 = |(H *ᵥ w) i| ^ 2 := (sq_abs _).symm
    rw [hsqabs]
    exact pow_le_pow_left₀ (abs_nonneg _) this 2
  have hsum : ∑ i, w i ^ 2 ≤ (n : ℝ) * A ^ 2 := by
    calc ∑ i, w i ^ 2 = ∑ i, ((H *ᵥ w) i) ^ 2 := hnorm.symm
      _ ≤ ∑ _i : Fin n, A ^ 2 := Finset.sum_le_sum (fun i _ => hsq i)
      _ = (n : ℝ) * A ^ 2 := by simp
  have hdiv : (∑ i, w i ^ 2) / (n : ℝ) ≤ A ^ 2 := by
    rw [div_le_iff₀ hn']
    linarith
  have hposA : 0 ≤ A := by
    have i : Fin n := ⟨0, hn⟩
    exact (abs_nonneg ((H *ᵥ w) i)).trans (hA i)
  have hsqrt : Real.sqrt (A ^ 2) = A := Real.sqrt_sq hposA
  rw [← hsqrt]
  exact Real.sqrt_le_sqrt hdiv

/-- Bits per weight for a 4-bit payload, fp16 per-block scale, and a stored seed index
among `S` equally likely seeds over blocks of `n` weights. -/
noncomputable def seedBits (n S : ℕ) : ℝ :=
  4 + 16 / (n : ℝ) + Real.log (S : ℝ) / ((n : ℝ) * Real.log 2)

/-- Log-base-2 helper: `log 2^k / log 2 = k`. -/
theorem log_pow_two_div_log_two (k : ℕ) :
    Real.log ((2 : ℝ) ^ k) / Real.log 2 = (k : ℝ) := by
  have hlog2 : Real.log (2 : ℝ) ≠ 0 := by
    exact (Real.log_pos (by norm_num : (1 : ℝ) < 2)).ne'
  rw [Real.log_pow]
  field_simp [hlog2]

/-- Total rate at `n = 128`, `S = 256`: 4 payload bits plus 0.125 scale bits plus
0.0625 seed bits, i.e. `67 / 16 = 4.1875` bits per weight. -/
theorem seed_bits_128_256 : seedBits 128 256 = 67 / 16 := by
  unfold seedBits
  have hlog2 : Real.log (2 : ℝ) ≠ 0 :=
    (Real.log_pos (by norm_num : (1 : ℝ) < 2)).ne'
  have hlog : Real.log (((256 : ℕ) : ℝ)) = 8 * Real.log 2 := by
    rw [show ((256 : ℕ) : ℝ) = (2 : ℝ) ^ 8 by norm_num, Real.log_pow]
    norm_num
  rw [hlog]
  field_simp [hlog2]
  norm_num

/-- Total rate at `n = 128`, `S = 4096`: 4 payload bits plus 0.125 scale bits plus
0.09375 seed bits, i.e. `135 / 32 = 4.21875` bits per weight. -/
theorem seed_bits_128_4096 : seedBits 128 4096 = 135 / 32 := by
  unfold seedBits
  have hlog2 : Real.log (2 : ℝ) ≠ 0 :=
    (Real.log_pos (by norm_num : (1 : ℝ) < 2)).ne'
  have hlog : Real.log (((4096 : ℕ) : ℝ)) = 12 * Real.log 2 := by
    rw [show ((4096 : ℕ) : ℝ) = (2 : ℝ) ^ 12 by norm_num, Real.log_pow]
    norm_num
  rw [hlog]
  field_simp [hlog2]
  norm_num

end STCQuant.SeedSelection
