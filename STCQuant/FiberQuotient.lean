import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-! # Compositional Fiber-Quotient Quantization

Formalizes quantization along the fiber of a bilinear composition map
`π(W₂, W₁) = W₂ * W₁` (e.g., attention `wo_b * wo_a`, `wq_b * wq_a`, or the
linearized/empirical-feature fiber of a SwiGLU MLP `W₂ * h(x)`).

When `W₁` is quantized first to `U = Ŵ₁`, standard per-matrix quantization quantizes
`W₂` independently and pays both factor errors. Moving `W₂` along the fiber to the
orthogonal projection `W₂⋆` satisfying `W₂⋆ * U = A * P` (where `A = W₂ * W₁` and
`P` is the orthogonal projector onto `row(U)`) splits the composed operator error
Pythagoreanly and eliminates the entire component of `W₁`'s quantization error inside
`row(U)` at zero extra bits and zero runtime cost:

1. `frobSq_add_orth`: Frobenius Pythagorean theorem for matrices with `X * Yᵀ = 0`.
2. `fiber_error_pythagoras`: `‖A - B * U‖_F² = ‖A * (1 - P)‖_F² + ‖A * P - B * U‖_F²`
   whenever `P` is an orthogonal projector (`P * P = P`, `Pᵀ = P`) with `U * P = U`.
3. `fiber_lift_strict_improvement`: for `B⋆ * U = A * P`, if `(B⋆ - B) * U ≠ 0` then
   `‖A - B⋆ * U‖_F² < ‖A - B * U‖_F²`.
4. `fiber_full_rank_exact_cancel`: when `P = 1` (full column rank `U`), the first-factor
   error vanishes identically: `‖A - B̂ * U‖_F² = ‖(B⋆ - B̂) * U‖_F²`.
-/

namespace STCQuant.FiberQuotient

open scoped BigOperators
open Matrix Finset

/-- Squared Frobenius norm of a real matrix `M`. -/
def frobSq {m n : Type*} [Fintype m] [Fintype n] (M : Matrix m n ℝ) : ℝ :=
  ∑ i, ∑ j, (M i j) ^ 2

/-- Frobenius inner product `⟨X, Y⟩_F = ∑ i, ∑ j, X i j * Y i j`. -/
def frobInner {m n : Type*} [Fintype m] [Fintype n] (X Y : Matrix m n ℝ) : ℝ :=
  ∑ i, ∑ j, X i j * Y i j

theorem frobSq_nonneg {m n : Type*} [Fintype m] [Fintype n] (M : Matrix m n ℝ) :
    0 ≤ frobSq M :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem frobSq_pos_of_ne_zero {m n : Type*} [Fintype m] [Fintype n]
    (M : Matrix m n ℝ) (hM : M ≠ 0) : 0 < frobSq M := by
  have hex : ∃ i j, M i j ≠ 0 := by
    by_contra h
    push Not at h
    apply hM
    ext i j
    exact h i j
  rcases hex with ⟨i0, j0, hij⟩
  unfold frobSq
  have h1 : 0 < (M i0 j0) ^ 2 := sq_pos_of_ne_zero hij
  have hrow : 0 < ∑ j, (M i0 j) ^ 2 :=
    lt_of_lt_of_le h1 (Finset.single_le_sum (fun j _ => sq_nonneg (M i0 j)) (Finset.mem_univ j0))
  exact lt_of_lt_of_le hrow
    (Finset.single_le_sum (fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg (M i j)) (Finset.mem_univ i0))

theorem frobSq_add {m n : Type*} [Fintype m] [Fintype n] (X Y : Matrix m n ℝ) :
    frobSq (X + Y) = frobSq X + 2 * frobInner X Y + frobSq Y := by
  unfold frobSq frobInner
  have h1 : ∀ i j, ((X + Y) i j) ^ 2 = (X i j) ^ 2 + 2 * (X i j * Y i j) + (Y i j) ^ 2 := by
    intro i j; simp only [Matrix.add_apply]; ring
  simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- Frobenius inner product vanishes when `X * Yᵀ = 0` (row-wise orthogonality). -/
theorem frobInner_eq_zero_of_mul_transpose_eq_zero {m n : Type*} [Fintype m] [Fintype n]
    (X Y : Matrix m n ℝ) (h : X * Yᵀ = 0) : frobInner X Y = 0 := by
  unfold frobInner
  have hrow : ∀ i : m, ∑ j : n, X i j * Y i j = 0 := by
    intro i
    have hi := congr_fun (congr_fun h i) i
    simpa [Matrix.mul_apply, Matrix.transpose_apply] using hi
  simp [hrow]

/-- **Frobenius Pythagorean theorem**: if `X * Yᵀ = 0`, then `‖X + Y‖_F² = ‖X‖_F² + ‖Y‖_F²`. -/
theorem frobSq_add_orth {m n : Type*} [Fintype m] [Fintype n]
    (X Y : Matrix m n ℝ) (h : X * Yᵀ = 0) :
    frobSq (X + Y) = frobSq X + frobSq Y := by
  rw [frobSq_add, frobInner_eq_zero_of_mul_transpose_eq_zero X Y h]
  ring

/-- **Compositional Fiber Error Pythagoras**:
Let `P` be an orthogonal projector (`P * P = P`, `Pᵀ = P`) onto `row(U)` (so `U * P = U`).
Then for any target operator `A` and any second factor `B`, the composed error splits
orthogonally into the irreducible off-subspace component `A * (1 - P)` and the in-subspace
component `A * P - B * U`. -/
theorem fiber_error_pythagoras {m d k : Type*} [Fintype m] [Fintype d] [Fintype k]
    [DecidableEq k]
    (A : Matrix m k ℝ) (B : Matrix m d ℝ) (U : Matrix d k ℝ) (P : Matrix k k ℝ)
    (hP_idem : P * P = P) (hP_sym : Pᵀ = P) (hUP : U * P = U) :
    frobSq (A - B * U) = frobSq (A * (1 - P)) + frobSq (A * P - B * U) := by
  have hsplit : A - B * U = A * (1 - P) + (A * P - B * U) := by
    rw [Matrix.mul_sub, Matrix.mul_one]
    abel
  have horth : (A * (1 - P)) * (A * P - B * U)ᵀ = 0 := by
    have hUP' : P * Uᵀ = Uᵀ := by
      calc P * Uᵀ = Pᵀ * Uᵀ := by rw [hP_sym]
        _ = (U * P)ᵀ := (Matrix.transpose_mul U P).symm
        _ = Uᵀ := by rw [hUP]
    have h1P_P : (1 - P) * P = 0 := by
      rw [Matrix.sub_mul, Matrix.one_mul, hP_idem, sub_self]
    have h1P_Ut : (1 - P) * Uᵀ = 0 := by
      calc (1 - P) * Uᵀ = (1 - P) * (P * Uᵀ) := by rw [hUP']
        _ = ((1 - P) * P) * Uᵀ := by rw [Matrix.mul_assoc]
        _ = (0 : Matrix k k ℝ) * Uᵀ := by rw [h1P_P]
        _ = 0 := Matrix.zero_mul _
    calc
      (A * (1 - P)) * (A * P - B * U)ᵀ
          = (A * (1 - P)) * (Pᵀ * Aᵀ - Uᵀ * Bᵀ) := by
              rw [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_mul]
      _ = (A * (1 - P)) * (P * Aᵀ - Uᵀ * Bᵀ) := by rw [hP_sym]
      _ = A * ((1 - P) * P) * Aᵀ - A * ((1 - P) * Uᵀ) * Bᵀ := by
              rw [Matrix.mul_sub]
              simp only [Matrix.mul_assoc]
      _ = A * (0 : Matrix k k ℝ) * Aᵀ - A * (0 : Matrix k d ℝ) * Bᵀ := by rw [h1P_P, h1P_Ut]
      _ = 0 := by simp
  rw [hsplit]
  exact frobSq_add_orth _ _ horth

/-- **Strict superiority of the fiber-projected lift `B⋆`**:
If `B⋆ * U = A * P` (exact fiber lift onto `row(U)`), then for any uncompensated factor `B`
with `(B⋆ - B) * U ≠ 0`, `‖A - B⋆ * U‖_F² < ‖A - B * U‖_F²`. -/
theorem fiber_lift_strict_improvement {m d k : Type*} [Fintype m] [Fintype d] [Fintype k]
    [DecidableEq k]
    (A : Matrix m k ℝ) (B Bstar : Matrix m d ℝ) (U : Matrix d k ℝ) (P : Matrix k k ℝ)
    (hP_idem : P * P = P) (hP_sym : Pᵀ = P) (hUP : U * P = U)
    (hstar : Bstar * U = A * P)
    (hne : (Bstar - B) * U ≠ 0) :
    frobSq (A - Bstar * U) < frobSq (A - B * U) := by
  have h1 := fiber_error_pythagoras A Bstar U P hP_idem hP_sym hUP
  have h2 := fiber_error_pythagoras A B U P hP_idem hP_sym hUP
  have hzero : frobSq (A * P - Bstar * U) = 0 := by
    rw [hstar, sub_self]
    simp [frobSq]
  have hdiff : A * P - B * U = (Bstar - B) * U := by
    rw [← hstar, Matrix.sub_mul]
  have hpos : 0 < frobSq (A * P - B * U) := by
    rw [hdiff]
    exact frobSq_pos_of_ne_zero _ hne
  linarith

/-- **Full-rank exact first-factor cancellation**:
When `row(U) = ℝ^k` (`P = 1`), the irreducible subspace error vanishes identically and
quantizing the fiber lift `B⋆ ↦ B̂` pays ONLY the second-factor quantization error
`‖(B⋆ - B̂) * U‖_F²` — completely cancelling the quantization error of `W₁ ↦ U`. -/
theorem fiber_full_rank_exact_cancel {m d k : Type*} [Fintype m] [Fintype d] [Fintype k]
    [DecidableEq k]
    (A : Matrix m k ℝ) (Bhat Bstar : Matrix m d ℝ) (U : Matrix d k ℝ)
    (hstar : Bstar * U = A) :
    frobSq (A - Bhat * U) = frobSq ((Bstar - Bhat) * U) := by
  rw [← hstar, Matrix.sub_mul]

end STCQuant.FiberQuotient
