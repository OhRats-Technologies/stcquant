import STCQuant.ANFBitplaneTrellis
import STCQuant.LinearBitplaneCode
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-! # Complexity-Domain Morphisms for Offline Encoding in F2BP

Formalizes two algebraic morphisms that reduce offline beam-encoder work without
changing the decoded bitstream format or `mma.b1` tensor-core execution:

1. `coarse_fine_split_exact`: splits a `P0 + P1`-plane code into a coarse `P0`-plane
   code and a fine `P1`-plane residual code, allowing early pruning of weak branch
   candidates before evaluating the remaining `P1` planes.
2. `coarse_fine_saves_plane_evals`: evaluating `P0` planes on all `K_all` candidates
   and `P1` planes on only `K_surv` survivors strictly reduces plane evaluations
   compared to full `P0 + P1` evaluation whenever `0 < P1` and `K_surv < K_all`.
3. `linear_branch_shift_morphism`: for any `GF(2)`-linear plane map `H`, shifting a
   state `s` and injecting branch input `b` decomposes into `H (shiftState s) + H (branchVec b)`,
   factoring state-dependent and branch-dependent plane evaluation.
-/

namespace STCQuant.OfflineQuotientMorphism

open scoped BigOperators
open Finset
open STCQuant.ANFBitplaneTrellis
open STCQuant.LinearBitplaneCode

def splitCode {P0 P1 : ℕ} (c0 : Fin P0 → ℝ) (c1 : Fin P1 → ℝ) : Fin (P0 + P1) → ℝ :=
  Fin.addCases c0 c1

def splitPlanes {Ω : Type*} {P0 P1 : ℕ} (f0 : Fin P0 → Ω → Bool) (f1 : Fin P1 → Ω → Bool) :
    Fin (P0 + P1) → Ω → Bool :=
  Fin.addCases f0 f1

/-- **Exact coarse-to-fine quotient decomposition**:
The full `(P0 + P1)`-plane weight equals the coarse weight `Φ₀(s)` plus the fine
residual weight `Φ₁(s)`. -/
theorem coarse_fine_split_exact {Ω : Type*} {P0 P1 : ℕ}
    (c0 : Fin P0 → ℝ) (f0 : Fin P0 → Ω → Bool)
    (c1 : Fin P1 → ℝ) (f1 : Fin P1 → Ω → Bool) (s : Ω) :
    anfWeight (splitCode c0 c1) (splitPlanes f0 f1) s =
      anfWeight c0 f0 s + anfWeight c1 f1 s := by
  simp only [anfWeight, splitCode, splitPlanes, Fin.sum_univ_add]
  refine congr_arg₂ (· + ·) ?_ ?_
  · refine Finset.sum_congr rfl fun i _ => ?_
    simp
  · refine Finset.sum_congr rfl fun j _ => ?_
    simp

/-- **Coarse-to-fine pruning strictly saves plane evaluations**:
Evaluating `P0` planes on all `K_all` candidates and `P1` planes on only `K_surv`
survivors performs `(P0 + P1) * K_all - P1 * (K_all - K_surv)` plane evaluations,
strictly less than `(P0 + P1) * K_all` whenever `0 < P1` and `K_surv < K_all`. -/
theorem coarse_fine_saves_plane_evals (P0 P1 K_all K_surv : ℕ)
    (hP1 : 0 < P1) (hK : K_surv < K_all) :
    P0 * K_all + P1 * K_surv < (P0 + P1) * K_all := by
  have hdiff : 0 < K_all - K_surv := Nat.sub_pos_of_lt hK
  have hprod : 0 < P1 * (K_all - K_surv) := Nat.mul_pos hP1 hdiff
  have hle : P1 * K_surv ≤ P1 * K_all := Nat.mul_le_mul_left P1 hK.le
  have hlt1 : P1 * K_surv < P1 * K_all := by
    have : P1 * K_surv + P1 * (K_all - K_surv) = P1 * K_all := by
      rw [← Nat.mul_add, Nat.add_sub_cancel' hK.le]
    omega
  have h1 : P0 * K_all + P1 * K_surv < P0 * K_all + P1 * K_all :=
    Nat.add_lt_add_left hlt1 (P0 * K_all)
  have h2 : P0 * K_all + P1 * K_all = (P0 + P1) * K_all := by ring
  omega

/-- **Additive branch-shift morphism for `GF(2)`-linear planes**:
If `stepMap` is `GF(2)`-linear and `w = stepMap s + branchVec b`, then `H w`
splits additively into `H (stepMap s) + H (branchVec b)`, separating the `M`
states from the `2^R` branches. -/
theorem linear_branch_shift_morphism {V W : Type*}
    [AddCommGroup V] [Module (ZMod 2) V]
    [AddCommGroup W] [Module (ZMod 2) W]
    (H : V →ₗ[ZMod 2] W) (stepMap : V →ₗ[ZMod 2] V) (s branchVec : V) :
    H (stepMap s + branchVec) = H (stepMap s) + H branchVec := by
  exact map_add H (stepMap s) branchVec

end STCQuant.OfflineQuotientMorphism
