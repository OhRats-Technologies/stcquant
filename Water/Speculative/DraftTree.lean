import Mathlib

/-! # Draft trees of a fixed or free size

A draft tree node is kept when it and all its ancestors are accepted, so its path acceptance never exceeds its parent's.
The `n` most probable nodes, parents first on ties, form a connected tree with the most expected kept tokens. Adding nodes
in that order raises the rate until the first node that does not pay, and no larger tree is faster.
-/

namespace Water.Speculative

/-- A set whose members all score at least as high as every non-member has
the largest total score among sets of its size. -/
theorem top_nodes_maximize_kept {α : Type*} [DecidableEq α] (p : α → ℝ)
    (S T : Finset α) (hcard : T.card = S.card)
    (htop : ∀ i ∈ S, ∀ j, j ∉ S → p j ≤ p i) :
    ∑ j ∈ T, p j ≤ ∑ i ∈ S, p i := by
  have hc : (T \ S).card = (S \ T).card := by
    have h1 := Finset.card_sdiff_add_card_inter T S
    have h2 := Finset.card_sdiff_add_card_inter S T
    rw [Finset.inter_comm S T] at h2
    omega
  have hd : ∑ j ∈ T \ S, p j ≤ ∑ i ∈ S \ T, p i := by
    let e := Finset.equivOfCardEq hc
    rw [← Finset.sum_coe_sort (T \ S) p, ← Finset.sum_coe_sort (S \ T) p,
      ← Equiv.sum_comp e (fun i : ↥(S \ T) => p i)]
    apply Finset.sum_le_sum
    intro j _
    exact htop _ (Finset.mem_sdiff.mp (e j).2).1 _ (Finset.mem_sdiff.mp j.2).2
  have h1 := Finset.sum_inter_add_sum_sdiff T S p
  have h2 := Finset.sum_inter_add_sum_sdiff S T p
  rw [Finset.inter_comm S T] at h2
  linarith

/-- A prefix `S` of an order that lists every parent before its children contains the parent of each member, so it is a
connected tree. -/
theorem prefix_is_parent_closed {α : Type*} (before : α → α → Prop) (parent : α → Option α) (S : Finset α)
    (hasymm : ∀ u v, before u v → ¬ before v u)
    (hparent : ∀ u v, parent v = some u → before u v)
    (hprefix : ∀ i ∈ S, ∀ j, j ∉ S → before i j) :
    ∀ v ∈ S, ∀ u, parent v = some u → u ∈ S := by
  intro v hv u hu
  by_contra hout
  exact hasymm u v (hparent u v hu) (hprefix v hv u hout)

/-- The first `n` nodes in order of path acceptance, parents first on ties, are a connected tree and keep at least as many
expected tokens as any other set of `n` nodes. -/
theorem best_first_tree_is_optimal {α : Type*} [DecidableEq α] (p : α → ℝ) (before : α → α → Prop)
    (parent : α → Option α) (S : Finset α)
    (hasymm : ∀ u v, before u v → ¬ before v u)
    (hscore : ∀ u v, before u v → p v ≤ p u)
    (hparent : ∀ u v, parent v = some u → before u v)
    (hprefix : ∀ i ∈ S, ∀ j, j ∉ S → before i j) :
    (∀ v ∈ S, ∀ u, parent v = some u → u ∈ S) ∧
      ∀ T : Finset α, T.card = S.card → ∑ j ∈ T, p j ≤ ∑ i ∈ S, p i :=
  ⟨prefix_is_parent_closed before parent S hasymm hparent hprefix,
    fun T hcard => top_nodes_maximize_kept p S T hcard fun i hi j hj => hscore i j (hprefix i hi j hj)⟩

/-- With nonincreasing gains and nondecreasing marginal costs, once one more
node does not pay, no larger tree has a higher rate. -/
theorem first_unprofitable_node_is_optimal (F T : ℕ → ℝ)
    (hF : ∀ n, 0 ≤ F n) (hT : ∀ n, 0 < T n)
    (hgain : ∀ n, F (n + 2) - F (n + 1) ≤ F (n + 1) - F n)
    (hcost : ∀ n, T (n + 1) - T n ≤ T (n + 2) - T (n + 1))
    (m : ℕ) (hstop : (F (m + 1) - F m) * T m ≤ F m * (T (m + 1) - T m)) :
    ∀ k, F (m + k) / T (m + k) ≤ F m / T m := by
  have hs : ∀ k, (F (m + k + 1) - F (m + k)) * T (m + k) ≤
      F (m + k) * (T (m + k + 1) - T (m + k)) := by
    intro k
    induction k with
    | zero => simpa using hstop
    | succ k ih =>
      have h1 := mul_le_mul_of_nonneg_right (hgain (m + k)) (hT (m + k + 1)).le
      have h2 := mul_le_mul_of_nonneg_left (hcost (m + k)) (hF (m + k + 1))
      change (F (m + k + 2) - F (m + k + 1)) * T (m + k + 1) ≤
        F (m + k + 1) * (T (m + k + 2) - T (m + k + 1))
      nlinarith
  intro k
  induction k with
  | zero => simp
  | succ k ih =>
    refine le_trans ?_ ih
    change F (m + k + 1) / T (m + k + 1) ≤ F (m + k) / T (m + k)
    rw [div_le_div_iff₀ (hT _) (hT _)]
    nlinarith [hs k]

end Water.Speculative
