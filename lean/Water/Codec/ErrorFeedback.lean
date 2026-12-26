import Mathlib.LinearAlgebra.Matrix.PosDef

/-!
# Error feedback

A layer turns the weight error `e` of one output into the loss `e H eᵀ`, `H` being the second moment of its inputs. With
`H = M D Mᵀ` the loss is that of the residual `r = e M` under `D`. When `M` is unit upper triangular, a coder that moves
the target of each column by the errors of the columns before it makes `r` its own coding error.
-/

namespace Water.Codec

open Matrix

variable {K : ℕ}

/-- The loss of an error under `M D Mᵀ` is the loss of the residual `e M` under `D`. -/
theorem feedback_loss_factor (M D : Matrix (Fin K) (Fin K) ℝ) (e : Fin K → ℝ) :
    e ⬝ᵥ ((M * D * Mᵀ) *ᵥ e) = (e ᵥ* M) ⬝ᵥ (D *ᵥ (e ᵥ* M)) := by
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.mulVec_transpose]

/-- Coding column `k` with the target `x k + ∑ j < k, (x j - y j) M j k` makes its coding error the residual. -/
theorem feedback_residual_eq_coding_error (M : Matrix (Fin K) (Fin K) ℝ) (hdiag : ∀ k, M k k = 1)
    (hupper : ∀ j k, k < j → M j k = 0) (x y : Fin K → ℝ) (k : Fin K) :
    ((x - y) ᵥ* M) k = (x k + ∑ j ∈ Finset.univ.filter (· < k), (x j - y j) * M j k) - y k := by
  have hsplit : ((x - y) ᵥ* M) k
      = (∑ j ∈ Finset.univ.filter (· < k), (x j - y j) * M j k)
        + ∑ j ∈ Finset.univ.filter (fun j => ¬ j < k), (x j - y j) * M j k := by
    rw [Finset.sum_filter_add_sum_filter_not]
    rfl
  have hlast : ∑ j ∈ Finset.univ.filter (fun j => ¬ j < k), (x j - y j) * M j k = x k - y k := by
    rw [Finset.sum_eq_single k]
    · rw [hdiag, mul_one]
    · intro j hj hne
      have hk : k < j := lt_of_le_of_ne (not_lt.mp (Finset.mem_filter.mp hj).2) (Ne.symm hne)
      rw [hupper j k hk, mul_zero]
    · intro h
      exact absurd (Finset.mem_filter.mpr ⟨Finset.mem_univ k, lt_irrefl k⟩) h
  rw [hsplit, hlast]
  ring

/-- With a diagonal `D`, the whole loss is the sum of the coding errors squared, each weighted by its pivot. -/
theorem feedback_loss_eq_weighted_coding_error (M : Matrix (Fin K) (Fin K) ℝ) (d : Fin K → ℝ)
    (hdiag : ∀ k, M k k = 1) (hupper : ∀ j k, k < j → M j k = 0) (x y : Fin K → ℝ) :
    (x - y) ⬝ᵥ ((M * diagonal d * Mᵀ) *ᵥ (x - y))
      = ∑ k, d k * ((x k + ∑ j ∈ Finset.univ.filter (· < k), (x j - y j) * M j k) - y k) ^ 2 := by
  rw [feedback_loss_factor]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Matrix.mulVec_diagonal, feedback_residual_eq_coding_error M hdiag hupper x y k]
  ring

end Water.Codec
