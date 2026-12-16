import STCQuant.WaterFill

/-! What sequential error feedback (LDLQ) leaves for rate allocation.

Write the input metric as `H = L D Lᵀ` with `L` unit lower triangular and pivots `D`. With
error feedback, column `j` is read through pivot `D j` alone, so the cost at rates `b` is
`∑ D j * c * 4^(-b j)`. Three facts follow.
1. `det H = ∏ D j`, in every basis.
2. Water-filling over the pivots attains `n * det(H)^(1/n) * c * 4^(-R)`, the same value as
   transform coding in the eigenbasis: feedback plus pivot rates reaches the input-side
   optimum without a KLT.
3. At one uniform rate (one trellis rate per tensor) the excess over that optimum is
   exactly `AM(D) / GM(D)` of the pivots in the coding basis. This is the input-side
   ceiling for any per-column allocation on top of uniform-rate LDLQ. -/
namespace STCQuant.LDLQCeiling

open Matrix STCQuant.WaterFill

variable {n : ℕ}

/-- **Pivots carry the determinant**: `det (L D Lᵀ) = ∏ D j` for unit lower triangular `L`. -/
theorem det_ldl (L : Matrix (Fin n) (Fin n) ℝ) (D : Fin n → ℝ)
    (hL : L.BlockTriangular OrderDual.toDual) (hdiag : ∀ i, L i i = 1) :
    (L * diagonal D * Lᵀ).det = ∏ j, D j := by
  have h1 : L.det = 1 := by
    rw [Matrix.det_of_lowerTriangular L hL]; simp [hdiag]
  rw [det_mul, det_mul, det_transpose, h1, det_diagonal]; ring

/-- **Uniform-rate excess**: at one rate `R` for every column, uniform-rate LDLQ costs
`(AM D / GM D)` times the pivot water-filling optimum. -/
theorem uniform_excess [NeZero n] (D : Fin n → ℝ) (hD : ∀ j, 0 < D j) (c R : ℝ) :
    (∑ j, D j * c * (4 : ℝ) ^ (-R)) =
      ((n : ℝ) * GM D * c * (4 : ℝ) ^ (-R)) * ((∑ j, D j) / n / GM D) := by
  have hG := GM_pos D hD
  have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (NeZero.ne n)
  rw [← Finset.sum_mul, ← Finset.sum_mul]
  field_simp

/-- **Pivot water-filling equals the eigen-optimum**: the best feedback cost at mean rate `R`
is `n * det(H)^(1/n) * c * 4^(-R)`, a basis-free quantity. -/
theorem pivot_optimum_basis_free [NeZero n] (L : Matrix (Fin n) (Fin n) ℝ) (D : Fin n → ℝ)
    (hD : ∀ j, 0 < D j) (hL : L.BlockTriangular OrderDual.toDual) (hdiag : ∀ i, L i i = 1) :
    GM D = ((L * diagonal D * Lᵀ).det) ^ (1 / (n : ℝ)) := by
  rw [det_ldl L D hL hdiag]
  unfold GM
  rw [Fintype.card_fin]
  exact (prod_rpow D (fun j => (hD j).le) _).symm

end STCQuant.LDLQCeiling
