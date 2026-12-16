import Mathlib

/-! Bit-plane dot product for STC2 weights.

STC2 stores each weight as a sign bit `s` and magnitude bits `a b`, with integer value
`σ * (12 + 29 a + 60 b + 26 a b)`, `σ = 1 - 2 s` (levels 12, 41, 72, 127; see
`swar_pack_4_i8` in `patches/stc2_swar_dp4a.cu`). An int8 activation is a signed
combination of its two's complement bits, weights `2^k` for `k < 7` and `-128` for `k = 7`.

The row-block dot product is then an exact integer combination of AND-popcounts
`popc (g AND x_k)` over 0/1 weight planes `g` in `{1, a, b, ab, s, sa, sb, sab}` and
activation bit planes `x_k`. A binary tensor-core `and.popc` multiply computes exactly
those counts, so no weight is ever unpacked. -/
namespace STCQuant.BitplaneDot

open Finset

/-- 0/1 value of a bit. -/
def z (b : Bool) : ℤ := if b then 1 else 0

/-- STC2 magnitude from its two bits. -/
def mag (a b : Bool) : ℤ := 12 + 29 * z a + 60 * z b + 26 * z (a && b)

theorem mag_levels : mag false false = 12 ∧ mag true false = 41 ∧
    mag false true = 72 ∧ mag true true = 127 := by decide

/-- Signed STC2 weight. -/
def weight (s a b : Bool) : ℤ := (1 - 2 * z s) * mag a b

/-- Two's complement weight of bit `k` in an int8. -/
def ω (k : Fin 8) : ℤ := if (k : ℕ) = 7 then -128 else 2 ^ (k : ℕ)

/-- Signed value of the byte `n`, in `[-128, 127]`. -/
def sbyte (n : ℕ) : ℤ := if n < 128 then n else (n : ℤ) - 256

set_option maxRecDepth 100000 in
/-- Every int8 equals the `ω`-weighted sum of its bits. -/
theorem sbyte_bits : ∀ n : Fin 256, sbyte n = ∑ k : Fin 8, ω k * z ((n : ℕ).testBit k) := by
  decide +kernel

/-- Popcount of an AND of two bit planes is the integer dot product of their 0/1 values. -/
theorem popc_and {n : ℕ} (g y : Fin n → Bool) :
    ((univ.filter fun i => g i && y i).card : ℤ) = ∑ i, z (g i) * z (y i) := by
  rw [Finset.card_filter]
  push_cast
  refine Finset.sum_congr rfl fun i _ => ?_
  cases g i <;> cases y i <;> simp [z]

/-- 0/1-plane dot with int8 activations, via activation bit planes and popcounts. -/
def planeDot {n : ℕ} (g : Fin n → Bool) (x : Fin n → Fin 256) : ℤ :=
  ∑ k : Fin 8, ω k * ((univ.filter fun i => g i && ((x i : ℕ).testBit k)).card : ℤ)

theorem planeDot_eq {n : ℕ} (g : Fin n → Bool) (x : Fin n → Fin 256) :
    planeDot g x = ∑ i, z (g i) * sbyte (x i) := by
  unfold planeDot
  simp_rw [popc_and, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [sbyte_bits (x i), Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

/-- The bit-plane identity: the exact integer row-block dot product equals eight 0/1
weight planes, each reduced over the eight activation bit planes by AND-popcount. -/
theorem bitplane_dot {n : ℕ} (s a b : Fin n → Bool) (x : Fin n → Fin 256) :
    ∑ i, weight (s i) (a i) (b i) * sbyte (x i) =
      12 * (planeDot (fun _ => true) x - 2 * planeDot s x)
      + 29 * (planeDot a x - 2 * planeDot (fun i => s i && a i) x)
      + 60 * (planeDot b x - 2 * planeDot (fun i => s i && b i) x)
      + 26 * (planeDot (fun i => a i && b i) x - 2 * planeDot (fun i => s i && (a i && b i)) x) := by
  simp only [planeDot_eq, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold weight mag
  cases s i <;> cases a i <;> cases b i <;> simp [z] <;> ring

end STCQuant.BitplaneDot
