import Mathlib

/-! Decision margins for piecewise-constant nonlinearities.

Argmax, the top-8 router and the QSA top-k are constant away from their decision
boundaries, so a weight error that moves no score across a boundary costs exactly zero.
This module states that for any finite index set without sorting (the sorted form is
`STCQuant.MarginLaw.topk_set_preserved_of_margin`), shows that the factor two is
sharp, and converts it into a per-row weight-error allowance for a linear score layer
`z = W x` through Cauchy-Schwarz. -/
namespace STCQuant.DecisionMargin

open Finset

variable {ι κ : Type*} [Fintype κ]

/-- Set preservation: if every selected score beats every unselected score by more than
`2 ε`, and each score moves by at most `ε`, every selected score still strictly beats
every unselected one. With `S` the exact top-k set this is top-k invariance; with
`S = {j}` it is argmax invariance. -/
theorem selection_preserved (z z' : ι → ℝ) (ε : ℝ) (S : Finset ι)
    (hδ : ∀ i, |z' i - z i| ≤ ε)
    (hmargin : ∀ s ∈ S, ∀ t ∉ S, 2 * ε < z s - z t) :
    ∀ s ∈ S, ∀ t ∉ S, z' t < z' s := by
  intro s hs t ht
  have h1 := abs_le.mp (hδ s)
  have h2 := abs_le.mp (hδ t)
  have := hmargin s hs t ht
  linarith [h1.1, h2.2]

/-- Argmax form. -/
theorem argmax_preserved (z z' : ι → ℝ) (ε : ℝ) (j : ι)
    (hδ : ∀ i, |z' i - z i| ≤ ε)
    (hmargin : ∀ i, i ≠ j → 2 * ε < z j - z i) :
    ∀ i, i ≠ j → z' i < z' j := by
  intro i hi
  have := selection_preserved z z' ε {j} hδ
    (fun s hs t ht => by
      rw [Finset.mem_singleton] at hs ht
      subst hs
      exact hmargin t ht) j (Finset.mem_singleton_self j) i (by simpa using hi)
  exact this

/-- Sharpness: at margin exactly `2 ε` an `ε`-bounded perturbation produces a tie, so the
strict decision is lost. Two scores suffice. -/
theorem margin_sharp (a b ε : ℝ) (hgap : a - b = 2 * ε) :
    |(a - ε) - a| ≤ |ε| ∧ |(b + ε) - b| ≤ |ε| ∧ a - ε = b + ε := by
  refine ⟨by simp, by simp, by linarith⟩

/-- Cauchy-Schwarz for one score row: the score error of row `i` under weight error `E`
is at most `ε` when `‖E i‖² ‖x‖² ≤ ε²` and `0 ≤ ε`. -/
theorem row_error_le (e x : κ → ℝ) (ε : ℝ) (hε : 0 ≤ ε)
    (hbudget : (∑ k, e k ^ 2) * (∑ k, x k ^ 2) ≤ ε ^ 2) :
    |∑ k, e k * x k| ≤ ε := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ e x
  have hsq : (∑ k, e k * x k) ^ 2 ≤ ε ^ 2 := hcs.trans hbudget
  exact abs_le_of_sq_le_sq' hsq hε |> fun h => abs_le.mpr h

/-- Weight-error allowance for a linear score layer `z = W x`. If every row of the weight
error `E` satisfies `‖E i‖² ‖x‖² ≤ ε²` and the exact scores separate `S` from its
complement by more than `2 ε`, the quantized layer `W + E` makes the same selection.
The allowance is per decision, not per weight: rows far from the boundary need no
precision beyond what keeps them on their side. -/
theorem linear_selection_preserved (W E : ι → κ → ℝ) (x : κ → ℝ) (ε : ℝ) (hε : 0 ≤ ε)
    (S : Finset ι)
    (hbudget : ∀ i, (∑ k, E i k ^ 2) * (∑ k, x k ^ 2) ≤ ε ^ 2)
    (hmargin : ∀ s ∈ S, ∀ t ∉ S, 2 * ε < (∑ k, W s k * x k) - (∑ k, W t k * x k)) :
    ∀ s ∈ S, ∀ t ∉ S, (∑ k, (W t k + E t k) * x k) < (∑ k, (W s k + E s k) * x k) := by
  refine selection_preserved (fun i => ∑ k, W i k * x k) (fun i => ∑ k, (W i k + E i k) * x k)
    ε S (fun i => ?_) hmargin
  have : (∑ k, (W i k + E i k) * x k) - (∑ k, W i k * x k) = ∑ k, E i k * x k := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  rw [this]
  exact row_error_le (E i) x ε hε (hbudget i)

end STCQuant.DecisionMargin
