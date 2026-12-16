import Mathlib

/-! Cost of changing the reconstruction levels of a trellis code.

A trellis code with a fixed state machine reconstructs a block from a path `p` (stored bits)
as `r p`, a scale times the level of each coordinate's symbol. Changing the level table and
keeping the trellis (same set of paths) moves every reconstruction by at most the per-symbol
level change. The optimal encoder for the new table is then no worse than the old optimum
plus that displacement: `min ‖w - r' p‖ ≤ min ‖w - r p‖ + scale * δ * √n`.

The bound is a priori and path-wise; it does not use the source statistics, so measured
distortions are typically far below it. -/
namespace STCQuant.LevelChange

open Finset

variable {n : ℕ} {P : Type*}

/-- Path-wise: the new reconstruction of any path is within the displacement of the old one. -/
theorem pathwise (w r r' : EuclideanSpace ℝ (Fin n)) :
    ‖w - r'‖ ≤ ‖w - r‖ + ‖r - r'‖ := by
  have : w - r' = (w - r) + (r - r') := by abel
  rw [this]
  exact norm_add_le _ _

/-- Coordinate displacement bound: if every coordinate moves by at most `ε`, the vector moves
by at most `ε √n`. -/
theorem displacement_le (r r' : EuclideanSpace ℝ (Fin n)) (ε : ℝ) (hε : 0 ≤ ε)
    (h : ∀ i, |r i - r' i| ≤ ε) : ‖r - r'‖ ≤ ε * Real.sqrt n := by
  rw [EuclideanSpace.norm_eq]
  have hsum : ∑ i, ‖(r - r') i‖ ^ 2 ≤ ∑ _i : Fin n, ε ^ 2 := by
    refine Finset.sum_le_sum fun i _ => ?_
    have hi : ‖(r - r') i‖ = |r i - r' i| := by simp [Real.norm_eq_abs]
    rw [hi]
    have h0 := h i
    nlinarith [abs_nonneg (r i - r' i)]
  calc Real.sqrt (∑ i, ‖(r - r') i‖ ^ 2) ≤ Real.sqrt (∑ _i : Fin n, ε ^ 2) :=
        Real.sqrt_le_sqrt hsum
    _ = ε * Real.sqrt n := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
          Real.sqrt_mul (Nat.cast_nonneg n), Real.sqrt_sq hε, mul_comm]

/-- Level-change bound for optimal encoders over a finite nonempty set of paths. With levels
`L` and `L'` (symbol to value) differing by at most `δ`, reconstruction `r p i = c * L (sym p i)`,
the best new path is at most `c δ √n` worse than the best old path. -/
theorem optimal_level_change (paths : Finset P) (hP : paths.Nonempty)
    {Sym : Type*} (sym : P → Fin n → Sym) (L L' : Sym → ℝ) (c δ : ℝ) (hc : 0 ≤ c) (hδ : 0 ≤ δ)
    (hL : ∀ x, |L x - L' x| ≤ δ) (w : EuclideanSpace ℝ (Fin n)) :
    let r : P → EuclideanSpace ℝ (Fin n) := fun p => (WithLp.equiv 2 _).symm (fun i => c * L (sym p i))
    let r' : P → EuclideanSpace ℝ (Fin n) := fun p => (WithLp.equiv 2 _).symm (fun i => c * L' (sym p i))
    paths.inf' hP (fun p => ‖w - r' p‖) ≤ paths.inf' hP (fun p => ‖w - r p‖) + c * δ * Real.sqrt n := by
  intro r r'
  obtain ⟨p, hp, hmin⟩ := Finset.exists_mem_eq_inf' hP (fun p => ‖w - r p‖)
  rw [hmin]
  refine (Finset.inf'_le _ hp).trans ?_
  refine (pathwise w (r p) (r' p)).trans ?_
  gcongr
  refine displacement_le (r p) (r' p) (c * δ) (mul_nonneg hc hδ) fun i => ?_
  show |c * L (sym p i) - c * L' (sym p i)| ≤ c * δ
  rw [← mul_sub, abs_mul, abs_of_nonneg hc]
  exact mul_le_mul_of_nonneg_left (hL _) hc

end STCQuant.LevelChange
