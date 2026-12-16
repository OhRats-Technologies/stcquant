import STCQuant.DecodeFusion
import STCQuant.PackedExecution

/-!
Algebra for folding an RMSNorm (plain or gated) into the following GEMV.

`DecodeFusion.gemv` is the row-wise matrix-vector map. A plain RMSNorm forms
`y k = r * (s k * x k)` where `r` is the data-dependent normalization scalar and
`s k = 1 + w k` is the per-coordinate weight. `gemv_norm_scale` pulls `r` out of
the dot product and folds `s` into the weight rows. `gemv_gated_norm_scale` allows
a pointwise gate factor in `s`.

The gate must be evaluated in activation space. `PackedExecution.silu_not_scale_commute`
shows that a nonlinear gate cannot be pushed through a scalar block scale; the
result below is only a per-coordinate factorization, not a code-domain morphism.
-/
namespace STCQuant.Fuse2NormGemv

open STCQuant.DecodeFusion

section NormGemv
variable {R K : Type*} [Fintype K]

/-- A scalar normalization factor commutes with a row-wise matrix-vector product. -/
theorem gemv_smul_input (W : R → K → ℝ) (x : K → ℝ) (c : ℝ) (r : R) :
    gemv W (fun k => c * x k) r = c * gemv W x r := by
  unfold gemv
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  ring

/-- A per-coordinate diagonal scale folds into the weight rows. -/
theorem gemv_diag_input (W : R → K → ℝ) (x : K → ℝ) (s : K → ℝ) (r : R) :
    gemv W (fun k => s k * x k) r = gemv (fun r k => W r k * s k) x r := by
  unfold gemv
  refine Finset.sum_congr rfl fun k _ => ?_
  ring

/-- RMSNorm scale folded into a GEMV: `r` pulls out, `s` folds into the rows. -/
theorem gemv_norm_scale (W : R → K → ℝ) (x s : K → ℝ) (r_norm : ℝ) (row : R) :
    gemv W (fun k => r_norm * (s k * x k)) row =
      r_norm * gemv (fun row k => W row k * s k) x row := by
  rw [gemv_smul_input]
  congr 1
  exact gemv_diag_input W x s row

/-- Gated RMSNorm scale folded into a GEMV. The gate factor `a k` is evaluated
pointwise on the activation first; only the resulting diagonal `s k * a k` is
folded into the weight rows and the scalar `r_norm` pulled out. -/
theorem gemv_gated_norm_scale (W : R → K → ℝ) (x s a : K → ℝ) (r_norm : ℝ) (row : R) :
    gemv W (fun k => r_norm * ((s k * a k) * x k)) row =
      r_norm * gemv (fun row k => W row k * (s k * a k)) x row :=
  gemv_norm_scale W x (fun k => s k * a k) r_norm row

/-- A stack of two blocks with independent per-row scales preserves the folded
normalization scalar, reusing `DecodeFusion.stacked_gemv`. -/
theorem stacked_gemv_norm_scale {R₁ R₂ : Type*}
    (W₁ : R₁ → K → ℝ) (W₂ : R₂ → K → ℝ) (s₁ : R₁ → ℝ) (s₂ : R₂ → ℝ)
    (x : K → ℝ) (c : ℝ) :
    (fun r => Sum.elim s₁ s₂ r * gemv (Sum.elim W₁ W₂) (fun k => c * x k) r) =
      fun r => c * (Sum.elim s₁ s₂ r * gemv (Sum.elim W₁ W₂) x r) := by
  funext r
  rw [gemv_smul_input]
  ring

/-- The nonlinear gate cannot pass through a scale; this is the exact obstacle
recorded by `PackedExecution.silu_not_scale_commute`. -/
theorem silu_does_not_commute_with_scale :
    PackedExecution.silu (2 * 1) ≠ 2 * PackedExecution.silu 1 :=
  PackedExecution.silu_not_scale_commute

end NormGemv

end STCQuant.Fuse2NormGemv
