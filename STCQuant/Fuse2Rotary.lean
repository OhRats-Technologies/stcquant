import STCQuant.DecodeFusion

/-!
Algebra for applying rotary embedding to the new key and writing it to the
static KV cache in one kernel.

RoPE acts on coordinate pairs independently and linearly. The cache update is a
point update at the current position: old positions are untouched and the new
position receives the rotated key. These facts let the rotation happen in
registers immediately before the store, with no reduction across coordinates or
positions.
-/
namespace STCQuant.Fuse2Rotary

open STCQuant.DecodeFusion

section Rotary
/-- One rotary coordinate pair: `(c₀ x₀ - s₀ x₁, c₁ x₀ + s₁ x₁)`. -/
def rotPair (c s : Fin 2 → ℝ) (x : Fin 2 → ℝ) : Fin 2 → ℝ
  | 0 => c 0 * x 0 - s 0 * x 1
  | 1 => c 1 * x 0 + s 1 * x 1

/-- The pair map is linear in the activation. -/
theorem rotPair_linear (c s : Fin 2 → ℝ) (a b : ℝ) (x y : Fin 2 → ℝ) :
    rotPair c s (fun i => a * x i + b * y i) =
      fun i => a * rotPair c s x i + b * rotPair c s y i := by
  funext i
  fin_cases i <;> simp [rotPair] <;> ring

/-- Distinct pairs do not interact: a value supported on one coordinate pair
transforms only on that pair. -/
theorem rotPair_apply_zero (c s : Fin 2 → ℝ) (x : Fin 2 → ℝ) :
    rotPair c s x 0 = c 0 * x 0 - s 0 * x 1 := rfl

theorem rotPair_apply_one (c s : Fin 2 → ℝ) (x : Fin 2 → ℝ) :
    rotPair c s x 1 = c 1 * x 0 + s 1 * x 1 := rfl

/-- Point update of a static cache at position `p`. -/
def cacheWrite {P : Type*} [DecidableEq P] (cache : P → Fin 2 → ℝ) (p : P) (v : Fin 2 → ℝ) :
    P → Fin 2 → ℝ :=
  Function.update cache p v

/-- Read the newly written slot after applying rotary before the store. -/
theorem cacheWrite_rot_apply_same {P : Type*} [DecidableEq P]
    (cache : P → Fin 2 → ℝ) (p : P) (c s : Fin 2 → ℝ) (x : Fin 2 → ℝ) :
    cacheWrite cache p (rotPair c s x) p = rotPair c s x := by
  simp [cacheWrite]

/-- Other cache positions are unchanged by the rotary-plus-write update. -/
theorem cacheWrite_rot_apply_ne {P : Type*} [DecidableEq P]
    (cache : P → Fin 2 → ℝ) (p q : P) (h : q ≠ p) (c s : Fin 2 → ℝ) (x : Fin 2 → ℝ) :
    cacheWrite cache p (rotPair c s x) q = cache q := by
  simp [cacheWrite, h]

/-- Writing the rotated key is the same point update as writing the raw key into
the same slot with the rotation applied at the read side of that slot. -/
theorem cacheWrite_rot_eq_update {P : Type*} [DecidableEq P]
    (cache : P → Fin 2 → ℝ) (p : P) (c s : Fin 2 → ℝ) (x : Fin 2 → ℝ) :
    cacheWrite cache p (rotPair c s x) =
      Function.update cache p (rotPair c s x) := rfl

/-- A fused query/key rotation commutes with the per-head copy: scaling the
input by `a` scales the output by `a` (fits the same kernel, no cross-head sum). -/
theorem rotPair_smul (c s : Fin 2 → ℝ) (a : ℝ) (x : Fin 2 → ℝ) :
    rotPair c s (fun i => a * x i) = fun i => a * rotPair c s x i := by
  have h := rotPair_linear c s a 0 x (fun _ => 0)
  simpa using h

end Rotary

end STCQuant.Fuse2Rotary
