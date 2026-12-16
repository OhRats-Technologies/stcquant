import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-! # Nonlinear Algebraic-Normal-Form (ANF) Bit-Plane Trellis Coding

Formalizes the algebraic theory of **ANF Bit-Plane Trellises**, which invert the standard
STC2 Walsh expansion (`k` linear bits -> `2^k - 1` MMA planes for `2^k` levels) by
defining the quantized weight directly as a linear combination of `P` nonlinear Boolean
polynomials `f_m : Ω → Bool` evaluated on an `L`-bit shift register window:

    Φ(s) = ∑_{m : Fin P} c_m * χ(f_m(s)),     χ(b) = if b then -1 else 1.

Main theorems:
1. `anf_plane_dot_exact`: for ANY `P` arbitrary-degree Boolean functions `f_m` on any
   window type `Ω`, the dot product `∑ i ∈ B, Φ(s i) * x i` reduces **exactly** to a
   `P`-plane binary tensor-core (`mma.b1`) sum `∑ m, c_m * ∑ i ∈ B, χ(f_m(s i)) * x i`.
2. `anf_binary_weights_injective`: with super-increasing plane weights `c_m = 2^m`, the
   signed map `(Fin P → Bool) → ℤ` is injective, generating **`2^P` distinct levels from
   `P` binary planes** (exponential level-to-plane efficiency vs `2^k - 1` planes for `2^k`
   levels in Walsh-expanded table codes like `STC2`).
3. `anf_orthogonal_mean_zero` & `anf_orthogonal_variance_exact`: if `f_0, ..., f_{P-1}`
   are balanced and pairwise Walsh-orthogonal over `Ω`, then the induced codebook `Φ` has
   exact mean `0` and exact second moment `∑ m, c_m²` (independent of degree/nonlinearity).
4. `anf_lop3_quadratic_exact`: every 4-input quadratic bent form `(a && b) ^^ (c && d) ^^ e`
   evaluates in exactly two 3-input `LOP3` (`0x6A`) instructions, proving `O(1)`
   register-only decode independent of trellis memory `L`.
5. `anf_row_stream_overhead_lt`: sharing one `b_sc`-bit row scale and `s_bits` start-state
   bits across a contiguous row of length `K` has strictly lower overhead than per-`B`-block
   scaling whenever `B * (b_sc + s_bits) < K * b_sc`.
-/

namespace STCQuant.ANFBitplaneTrellis

open scoped BigOperators
open Finset

/-- Signed Rademacher character `χ : Bool → ℝ`, mapping `false ↦ +1`, `true ↦ -1`. -/
def chi (b : Bool) : ℝ := if b then -1 else 1

/-- Integer Rademacher character `χℤ : Bool → ℤ`, mapping `false ↦ +1`, `true ↦ -1`. -/
def chiZ (b : Bool) : ℤ := if b then -1 else 1

theorem chi_sq (b : Bool) : chi b * chi b = 1 := by
  cases b <;> simp [chi]

/-- Weight lifted from `P` nonlinear Boolean planes `f_m(s)` with plane coefficients `c_m`. -/
def anfWeight {Ω : Type*} {P : ℕ} (c : Fin P → ℝ) (f : Fin P → Ω → Bool) (s : Ω) : ℝ :=
  ∑ m : Fin P, c m * chi (f m s)

/-- **Exact `P`-plane binary tensor-core reduction**:
For arbitrary-degree Boolean polynomials `f_m` evaluated on the shift-register state `s i`,
the inner product `∑ i ∈ B, anfWeight c f (s i) * x i` equals the `P`-term linear
combination of binary inner products `∑ m, c m * ∑ i ∈ B, χ(f m (s i)) * x i`. -/
theorem anf_plane_dot_exact {ι Ω : Type*} {P : ℕ} (B : Finset ι)
    (c : Fin P → ℝ) (f : Fin P → Ω → Bool) (s : ι → Ω) (x : ι → ℝ) :
    (∑ i ∈ B, anfWeight c f (s i) * x i) =
      ∑ m : Fin P, c m * (∑ i ∈ B, chi (f m (s i)) * x i) := by
  simp_rw [anfWeight, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun m _ => Finset.sum_congr rfl fun i _ => ?_
  ring

/-- Unsigned binary value of `P` Boolean planes in `ℤ`. -/
def dyadicNatSum : ∀ {P : ℕ}, (Fin P → Bool) → ℤ
  | 0, _ => 0
  | _ + 1, v => (if v 0 then 1 else 0) + 2 * dyadicNatSum (fun i => v i.succ)

/-- Binary-weighted signed sum of `P` Boolean planes in `ℤ`. -/
def dyadicSignedSum : ∀ {P : ℕ}, (Fin P → Bool) → ℤ
  | 0, _ => 0
  | _ + 1, v => chiZ (v 0) + 2 * dyadicSignedSum (fun i => v i.succ)

/-- Exact affine identity linking signed and unsigned dyadic sums:
`dyadicSignedSum v = (2^P - 1) - 2 * dyadicNatSum v`. -/
theorem dyadicSignedSum_eq_shift : ∀ {P : ℕ} (v : Fin P → Bool),
    dyadicSignedSum v = ((2 : ℤ) ^ P - 1) - 2 * dyadicNatSum v
  | 0, _ => by simp [dyadicSignedSum, dyadicNatSum]
  | P + 1, v => by
      simp only [dyadicSignedSum, dyadicNatSum, dyadicSignedSum_eq_shift (fun i : Fin P => v i.succ)]
      cases v 0 <;> simp [chiZ, pow_succ] <;> ring

private theorem dyadicNatSum_injective : ∀ {P : ℕ}, Function.Injective (@dyadicNatSum P)
  | 0, u, v, _ => by
      funext i
      exact Fin.elim0 i
  | P + 1, u, v, h => by
      simp only [dyadicNatSum] at h
      have h0 : u 0 = v 0 := by
        cases hu : u 0 <;> cases hv : v 0 <;> simp [hu, hv] at h ⊢ <;> omega
      have htail_eq : dyadicNatSum (fun i : Fin P => u i.succ) =
                      dyadicNatSum (fun i : Fin P => v i.succ) := by
        rw [h0] at h
        omega
      have htail := dyadicNatSum_injective htail_eq
      funext i
      refine Fin.cases h0 (fun j => ?_) i
      exact congrFun htail j

/-- **Exponential level capacity (`2^P` distinct levels from `P` binary planes)**:
The map `v ↦ ∑ m, 2^m * χℤ(v m)` from `Fin P → Bool` to `ℤ` is injective, so `P`
binary `mma.b1` planes generate `2^P` distinct signed levels. -/
theorem anf_binary_weights_injective {P : ℕ} : Function.Injective (@dyadicSignedSum P) := by
  intro u v h
  rw [dyadicSignedSum_eq_shift, dyadicSignedSum_eq_shift] at h
  exact dyadicNatSum_injective (by omega)

/-- **Zero mean from balanced Boolean planes**:
If every plane `f_m` is balanced (`∑ s, χ(f_m s) = 0`), then the induced codebook `Φ`
has exact sum `0` over `Ω`. -/
theorem anf_orthogonal_mean_zero {Ω : Type*} [Fintype Ω] {P : ℕ}
    (c : Fin P → ℝ) (f : Fin P → Ω → Bool)
    (hbal : ∀ m : Fin P, ∑ s : Ω, chi (f m s) = 0) :
    ∑ s : Ω, anfWeight c f s = 0 := by
  simp_rw [anfWeight]
  rw [Finset.sum_comm]
  refine Finset.sum_eq_zero fun m _ => ?_
  rw [← Finset.mul_sum, hbal m, mul_zero]

/-- **Exact second-moment / variance conservation from pairwise Walsh-orthogonal planes**:
If `∑ s, χ(f_m s) * χ(f_{m'} s) = 0` for all `m ≠ m'`, then
`∑ s : Ω, (Φ s)² = |Ω| * ∑ m, (c m)²`, so the codebook variance is exactly `∑ m, c_m²`
regardless of the algebraic degree of the polynomials `f_m`. -/
theorem anf_orthogonal_variance_exact {Ω : Type*} [Fintype Ω] {P : ℕ}
    (c : Fin P → ℝ) (f : Fin P → Ω → Bool)
    (horth : ∀ m m' : Fin P, m ≠ m' → ∑ s : Ω, chi (f m s) * chi (f m' s) = 0) :
    (∑ s : Ω, (anfWeight c f s) ^ 2) =
      (Fintype.card Ω : ℝ) * ∑ m : Fin P, (c m) ^ 2 := by
  have hexp : ∀ s : Ω, (anfWeight c f s) ^ 2 =
      ∑ m : Fin P, ∑ m' : Fin P, (c m * c m') * (chi (f m s) * chi (f m' s)) := by
    intro s
    rw [sq, anfWeight, Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun m' _ => ?_
    ring
  simp_rw [hexp]
  rw [Finset.sum_comm]
  have hinner : ∀ m : Fin P,
      (∑ s : Ω, ∑ m' : Fin P, (c m * c m') * (chi (f m s) * chi (f m' s))) =
        (Fintype.card Ω : ℝ) * (c m) ^ 2 := by
    intro m
    rw [Finset.sum_comm]
    rw [Finset.sum_eq_single m]
    · rw [← Finset.mul_sum]
      simp_rw [chi_sq, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
      ring
    · intro m' _ hne
      rw [← Finset.mul_sum, horth m m' hne.symm, mul_zero]
    · intro hm
      exact absurd (Finset.mem_univ m) hm
  simp_rw [hinner, ← Finset.mul_sum]

/-- PTX `LOP3.B32` immediate `0x6A`: `(x && y) ^^ z`. -/
def lop3_6A (x y z : Bool) : Bool := xor (x && y) z

/-- **Exact 2-instruction `LOP3` decomposition of a quadratic bent form**:
`(a && b) ^^ (c && d) ^^ e = lop3_6A c d (lop3_6A a b e)`, proving `O(1)` register-only
bit-parallel plane evaluation independent of shift-register memory `L`. -/
theorem anf_lop3_quadratic_exact (a b c d e : Bool) :
    xor (xor (a && b) (c && d)) e = lop3_6A c d (lop3_6A a b e) := by
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> rfl

/-- **Row-stream overhead dominance**:
Sharing one `b_sc`-bit row scale and `s_bits` initial-state bits across a contiguous row
of length `K` adds strictly fewer bits/weight than storing a `b_sc`-bit scale per
`B`-weight block whenever `B * (b_sc + s_bits) < K * b_sc`. -/
theorem anf_row_stream_overhead_lt (B K b_sc s_bits : ℝ)
    (hB : 0 < B) (hK : 0 < K) (hcond : B * (b_sc + s_bits) < K * b_sc) :
    (b_sc + s_bits) / K < b_sc / B := by
  rw [div_lt_div_iff₀ hK hB]
  linarith

end STCQuant.ANFBitplaneTrellis
