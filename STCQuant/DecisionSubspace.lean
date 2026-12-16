import Mathlib

/-! Decision subspaces of a linear layer.

The world supplies inputs in the column span of `V` (orthonormal columns) and the
downstream decisions read outputs through the rows of `Uᵀ` (orthonormal columns
of `U`). Two weights then make identical predictions on every world input exactly
when their cores `Uᵀ W V` agree, and every core occurs. Predictive equivalence
classes of `m × n` weights are in bijection with `r × s` cores, so `r * s` numbers
are necessary and sufficient. -/
namespace STCQuant.DecisionSubspace

open Matrix

variable {m n r s : ℕ}

/-- Identical readouts on all world inputs is equality of the cores. -/
theorem predictive_equiv_iff_core (U : Matrix (Fin m) (Fin r) ℝ)
    (V : Matrix (Fin n) (Fin s) ℝ) (W W' : Matrix (Fin m) (Fin n) ℝ) :
    (∀ (z : Fin s → ℝ) (g : Fin r → ℝ),
        (U *ᵥ g) ⬝ᵥ (W *ᵥ (V *ᵥ z)) = (U *ᵥ g) ⬝ᵥ (W' *ᵥ (V *ᵥ z))) ↔
      Uᵀ * W * V = Uᵀ * W' * V := by
  have key : ∀ (A : Matrix (Fin m) (Fin n) ℝ) (z : Fin s → ℝ) (g : Fin r → ℝ),
      (U *ᵥ g) ⬝ᵥ (A *ᵥ (V *ᵥ z)) = g ⬝ᵥ ((Uᵀ * A * V) *ᵥ z) := by
    intro A z g
    conv_rhs => rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
      Matrix.vecMul_transpose]
  constructor
  · intro h
    ext i j
    have := h (Pi.single j 1) (Pi.single i 1)
    rw [key, key] at this
    simpa [Matrix.mulVec, dotProduct, Pi.single_apply] using this
  · intro h z g
    rw [key, key, h]

/-- Every core is reached: the weight `U C Vᵀ` has core `C`. -/
theorem core_surjective (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin s) ℝ)
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (C : Matrix (Fin r) (Fin s) ℝ) :
    Uᵀ * (U * C * Vᵀ) * V = C := by
  rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hU, Matrix.one_mul, Matrix.mul_assoc, hV,
    Matrix.mul_one]

/-- The stored core reconstructs a representative with the same predictions as `W`:
`U (Uᵀ W V) Vᵀ` is predictively equivalent to `W`. -/
theorem core_representative (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin s) ℝ)
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (W : Matrix (Fin m) (Fin n) ℝ) :
    Uᵀ * (U * (Uᵀ * W * V) * Vᵀ) * V = Uᵀ * W * V :=
  core_surjective U V hU hV _

/-- Bijection between predictive classes and cores: the core map is constant
exactly on classes (`predictive_equiv_iff_core`) and onto (`core_surjective`),
so it induces an equivalence from the quotient to `r × s` matrices. -/
noncomputable def classEquivCore (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin s) ℝ)
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) :
    Quotient (Setoid.ker fun W : Matrix (Fin m) (Fin n) ℝ => Uᵀ * W * V) ≃
      Matrix (Fin r) (Fin s) ℝ :=
  Setoid.quotientKerEquivOfSurjective _ fun C => ⟨U * C * Vᵀ, core_surjective U V hU hV C⟩

/-- Weight error outside the decision subspaces is free: perturbing `W` by any `E`
with zero core leaves every world readout unchanged. -/
theorem null_error_free (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin s) ℝ)
    (W E : Matrix (Fin m) (Fin n) ℝ) (hE : Uᵀ * E * V = 0) (z : Fin s → ℝ)
    (g : Fin r → ℝ) :
    (U *ᵥ g) ⬝ᵥ ((W + E) *ᵥ (V *ᵥ z)) = (U *ᵥ g) ⬝ᵥ (W *ᵥ (V *ᵥ z)) := by
  have h : Uᵀ * (W + E) * V = Uᵀ * W * V := by
    rw [Matrix.mul_add, Matrix.add_mul, hE, add_zero]
  exact (predictive_equiv_iff_core U V (W + E) W).mpr h z g

/-- Exact split of a readout error for any input `x` and readout `g`, with no rank or
orthogonality assumption: the core term, readout leakage `g - U Uᵀ g`, and input leakage
`x - V Vᵀ x`. -/
theorem readout_error_split (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin s) ℝ)
    (E : Matrix (Fin m) (Fin n) ℝ) (g : Fin m → ℝ) (x : Fin n → ℝ) :
    g ⬝ᵥ (E *ᵥ x) =
      (Uᵀ *ᵥ g) ⬝ᵥ ((Uᵀ * E * V) *ᵥ (Vᵀ *ᵥ x)) +
      (g - U *ᵥ (Uᵀ *ᵥ g)) ⬝ᵥ (E *ᵥ x) +
      (U *ᵥ (Uᵀ *ᵥ g)) ⬝ᵥ (E *ᵥ (x - V *ᵥ (Vᵀ *ᵥ x))) := by
  have core : (Uᵀ *ᵥ g) ⬝ᵥ ((Uᵀ * E * V) *ᵥ (Vᵀ *ᵥ x)) =
      (U *ᵥ (Uᵀ *ᵥ g)) ⬝ᵥ (E *ᵥ (V *ᵥ (Vᵀ *ᵥ x))) := by
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
      Matrix.vecMul_transpose]
  rw [core, Matrix.mulVec_sub, dotProduct_sub, sub_dotProduct]
  ring

/-- Error bound: the readout error is at most the core error plus the two leakages.
With zero core error only leakage remains (`null_error_free` is the leak-free case). -/
theorem readout_error_le (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin s) ℝ)
    (E : Matrix (Fin m) (Fin n) ℝ) (g : Fin m → ℝ) (x : Fin n → ℝ) :
    |g ⬝ᵥ (E *ᵥ x)| ≤
      |(Uᵀ *ᵥ g) ⬝ᵥ ((Uᵀ * E * V) *ᵥ (Vᵀ *ᵥ x))| +
      |(g - U *ᵥ (Uᵀ *ᵥ g)) ⬝ᵥ (E *ᵥ x)| +
      |(U *ᵥ (Uᵀ *ᵥ g)) ⬝ᵥ (E *ᵥ (x - V *ᵥ (Vᵀ *ᵥ x)))| := by
  rw [readout_error_split U V E g x]
  exact abs_add_three _ _ _

end STCQuant.DecisionSubspace
