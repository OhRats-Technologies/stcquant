import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-! # Exact 3-Plane Bit-Plane Algebra for Sub-2-Bit Trellis Codes (`STC1` & `STC1.5`)

Proves the exact integer bit-plane dot-product identity for any trellis code whose
decoded symbols lie in the 4-level signed alphabet `{-L₁, -L₀, +L₀, +L₁}` (covering
both 1.0 bpw `STC1` with a single stored controller plane `U`, and 1.5 bpw 2D-coset
`STC1.5` with 3 bits per pair):

1. `stc1_weight_decomp`: for `s, a ∈ {0, 1}` (sign and magnitude bit),
   `(1 - 2s)(L₀ + (L₁ - L₀)a) = L₀ + (L₁ - L₀)a - 2L₀ s - 2(L₁ - L₀)(s * a)`.
2. `stc1_three_plane_dot`: summing over a 128-weight block reduces the exact integer
   dot product to `L₀ * sum(x)` plus **3** binary tensor-core planes (`a`, `s`, `s ∧ a`),
   compared to 7 planes in `STC2` (2.33x fewer `mma.b1` instructions).
3. `stc1_ungerboeck_coset`: under the `STC1` Ungerboeck set partition `s = y₀ ⊕ a`,
   the two transitions from any state parity `y₀ ∈ {0, 1}` land on `(+L₀, -L₁)` or
   `(-L₀, +L₁)` with exact minimum intra-coset distance `L₀ + L₁`.
-/

namespace STCQuant.STC1Bitplane

open scoped BigOperators

/-- Boolean indicator in `ℤ`: `false ↦ 0`, `true ↦ 1`. -/
def b2z (b : Bool) : ℤ := if b then 1 else 0

/-- Signed weight in `{-L₁, -L₀, +L₀, +L₁}` encoded by sign bit `s` and magnitude bit `a`. -/
def stc1Weight (L0 L1 : ℤ) (s a : Bool) : ℤ :=
  (1 - 2 * b2z s) * (L0 + (L1 - L0) * b2z a)

/-- **Exact 3-plane weight decomposition**: eliminates products of sign and magnitude into
a constant bias `L₀` plus three 0/1 bit-planes `a`, `s`, and `s && a`. -/
theorem stc1_weight_decomp (L0 L1 : ℤ) (s a : Bool) :
    stc1Weight L0 L1 s a =
      L0 + (L1 - L0) * b2z a - 2 * L0 * b2z s - 2 * (L1 - L0) * b2z (s && a) := by
  cases s <;> cases a <;> simp [stc1Weight, b2z] <;> ring

/-- **Exact 3-plane block dot-product identity**:
`∑ i, w_i * x_i = L₀ * (∑ x) + (L₁ - L₀) * ⟨a, x⟩ - 2L₀ * ⟨s, x⟩ - 2(L₁ - L₀) * ⟨s ∧ a, x⟩`. -/
theorem stc1_three_plane_dot {ι : Type*} (B : Finset ι) (L0 L1 : ℤ)
    (s a : ι → Bool) (x : ι → ℤ) :
    (∑ i ∈ B, stc1Weight L0 L1 (s i) (a i) * x i) =
      L0 * (∑ i ∈ B, x i)
      + (L1 - L0) * (∑ i ∈ B, b2z (a i) * x i)
      - 2 * L0 * (∑ i ∈ B, b2z (s i) * x i)
      - 2 * (L1 - L0) * (∑ i ∈ B, b2z (s i && a i) * x i) := by
  simp_rw [stc1_weight_decomp, Finset.mul_sum]
  rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-- **Ungerboeck coset separation for 1-bit `STC1`**:
With `s = xor y0 a`, the two outgoing branches `a = false` and `a = true` from any
state parity `y0` are separated by `|w(y0, false) - w(y0, true)| = L0 + L1`. -/
theorem stc1_ungerboeck_coset (L0 L1 : ℤ) (h0 : 0 ≤ L0) (h1 : 0 ≤ L1) (y0 : Bool) :
    |stc1Weight L0 L1 (xor y0 false) false - stc1Weight L0 L1 (xor y0 true) true| = L0 + L1 := by
  cases y0 <;> simp [stc1Weight, b2z]
  · omega
  · rw [show -L0 - L1 = -(L0 + L1) by ring, abs_neg, abs_of_nonneg (by omega)]

end STCQuant.STC1Bitplane
