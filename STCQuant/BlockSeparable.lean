import Mathlib

/-! Block-separable activations.

A block-local weight code computes a pre-activation as a sum of per-block partial
dot products, `z = ∑ k, a k`. An activation can be evaluated inside the blocks, before
the reduction, only if `f (∑ k, a k) = ∑ k, g k (a k)` for some per-block maps `g k`.
For a continuous `f` this holds exactly when `f` is affine. So every non-affine
activation (sigmoid, SiLU, softplus, exp, rsqrt) must be applied after the full
reduction: in the epilogue, after any split-K sum. -/
namespace STCQuant.BlockSeparable

/-- Two blocks: a continuous function of a sum that splits into per-block terms is affine. -/
theorem affine_of_split2 (f g₁ g₂ : ℝ → ℝ) (hf : Continuous f)
    (h : ∀ a b, f (a + b) = g₁ a + g₂ b) :
    ∀ x, f x = (f 1 - f 0) * x + f 0 := by
  have hadd : ∀ a b, f (a + b) - f 0 = (f a - f 0) + (f b - f 0) := by
    intro a b
    have h1 := h a 0
    have h2 := h 0 b
    have h3 := h 0 0
    simp only [add_zero, zero_add] at h1 h2 h3
    rw [h a b]
    linarith
  let φ : ℝ →+ ℝ :=
    { toFun := fun x => f x - f 0
      map_zero' := by simp
      map_add' := hadd }
  have hφ : Continuous φ := hf.sub continuous_const
  intro x
  have hx : φ x = x * φ 1 := by
    have := map_real_smul φ hφ x 1
    simpa [smul_eq_mul] using this
  have : f x - f 0 = x * (f 1 - f 0) := hx
  linarith

/-- The epilogue obstruction: a continuous activation that is not affine on three
equally spaced points admits no split into two per-block terms. -/
theorem not_split_of_nonaffine (f : ℝ → ℝ) (hf : Continuous f)
    (hna : f 0 + f 2 ≠ 2 * f 1) :
    ¬ ∃ g₁ g₂ : ℝ → ℝ, ∀ a b, f (a + b) = g₁ a + g₂ b := by
  rintro ⟨g₁, g₂, h⟩
  have h0 := affine_of_split2 f g₁ g₂ hf h 0
  have h2 := affine_of_split2 f g₁ g₂ hf h 2
  have h1 := affine_of_split2 f g₁ g₂ hf h 1
  apply hna
  rw [h0, h2]
  ring

/-- Any number `K ≥ 2` of blocks reduces to two: group the first block against the rest. -/
theorem affine_of_splitK {K : ℕ} (f : ℝ → ℝ) (g : Fin (K + 2) → ℝ → ℝ) (hf : Continuous f)
    (h : ∀ a : Fin (K + 2) → ℝ, f (∑ k, a k) = ∑ k, g k (a k)) :
    ∀ x, f x = (f 1 - f 0) * x + f 0 := by
  refine affine_of_split2 f (fun s => g 0 s + ∑ k : Fin (K + 1), g k.succ 0)
    (fun t => g 1 t - g 1 0) hf ?_
  intro s t
  let a : Fin (K + 2) → ℝ := Fin.cons s (Fin.cons t 0)
  have hs : ∑ k, a k = s + t := by
    simp [a, Fin.sum_univ_succ]
  have hg : ∑ k, g k (a k) = g 0 s + g 1 t + ∑ k : Fin K, g k.succ.succ 0 := by
    simp [a, Fin.sum_univ_succ, add_assoc]
  rw [← hs, h a, hg]
  simp [Fin.sum_univ_succ]
  ring

/-- The multiplicative escape: if blocks combine by product, a continuous positive
function of the sum splits exactly when it is an exponential `C * exp (λ x)`.
`exp` is the morphism `(ℝ, +) → (ℝ_{>0}, ×)`; nothing else continuous crosses. -/
theorem exp_of_split_mul (f g₁ g₂ : ℝ → ℝ) (hf : Continuous f) (hpos : ∀ x, 0 < f x)
    (hg₁ : ∀ x, 0 < g₁ x) (hg₂ : ∀ x, 0 < g₂ x)
    (h : ∀ a b, f (a + b) = g₁ a * g₂ b) :
    ∀ x, f x = f 0 * Real.exp ((Real.log (f 1) - Real.log (f 0)) * x) := by
  have hl : Continuous (fun x => Real.log (f x)) :=
    hf.log fun x => (hpos x).ne'
  have hsplit : ∀ a b, Real.log (f (a + b)) = Real.log (g₁ a) + Real.log (g₂ b) := by
    intro a b
    rw [h a b, Real.log_mul (hg₁ a).ne' (hg₂ b).ne']
  have haff := affine_of_split2 (fun x => Real.log (f x)) _ _ hl hsplit
  intro x
  have hx : Real.log (f x) = (Real.log (f 1) - Real.log (f 0)) * x + Real.log (f 0) := haff x
  rw [← Real.exp_log (hpos x), hx, Real.exp_add, Real.exp_log (hpos 0), mul_comm]

end STCQuant.BlockSeparable
