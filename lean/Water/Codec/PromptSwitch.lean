import Mathlib

/-!
# When a product decodes the whole matrix

A product with `r` rows either decodes the packed matrix again for every `s` rows, or decodes it
once and writes and reads it unpacked. Per weight, `p` is the packed size and `u` the unpacked size.
These are statements about bytes moved, not about time.
-/

namespace Water.Codec

/-- Bytes per weight when the packed matrix is decoded once for every `s` rows. -/
noncomputable def stepBytes (p : ℝ) (s r : ℕ) : ℝ := (⌈(r : ℝ) / s⌉₊ : ℝ) * p

/-- Bytes per weight when the matrix is decoded once, written unpacked and read back. -/
def wholeBytes (p u : ℝ) : ℝ := p + 2 * u

/-- Past the limit used by the engine, decoding the whole matrix moves strictly fewer bytes. -/
theorem whole_lt_step_of_limit {p u : ℝ} {s r : ℕ} (hp : 0 ≤ p) (hs : 0 < s)
    (h : (s : ℝ) * (p + 2 * u) < r * p) : wholeBytes p u < stepBytes p s r := by
  have hs' : (0 : ℝ) < s := by exact_mod_cast hs
  have hceil : (r : ℝ) / s * p ≤ stepBytes p s r :=
    mul_le_mul_of_nonneg_right (Nat.le_ceil _) hp
  refine lt_of_lt_of_le ?_ hceil
  rw [wholeBytes, div_mul_eq_mul_div, lt_div_iff₀ hs']
  linarith

/-- Up to the limit, steps move less than one extra packed read more than the whole matrix. -/
theorem step_lt_whole_add_packed {p u : ℝ} {s r : ℕ} (hp : 0 < p) (hs : 0 < s)
    (h : (r : ℝ) * p ≤ s * (p + 2 * u)) : stepBytes p s r < wholeBytes p u + p := by
  have hs' : (0 : ℝ) < s := by exact_mod_cast hs
  have hceil : (⌈(r : ℝ) / s⌉₊ : ℝ) < (r : ℝ) / s + 1 := Nat.ceil_lt_add_one (by positivity)
  have hle : (r : ℝ) / s * p ≤ p + 2 * u := by
    rw [div_mul_eq_mul_div, div_le_iff₀ hs']
    linarith
  calc stepBytes p s r < ((r : ℝ) / s + 1) * p := mul_lt_mul_of_pos_right hceil hp
    _ = (r : ℝ) / s * p + p := by ring
    _ ≤ wholeBytes p u + p := by simpa [wholeBytes] using hle

end Water.Codec
