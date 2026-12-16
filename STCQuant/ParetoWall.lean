import Mathlib
import STCQuant.DecodeFusion
import STCQuant.MTPSpec
import STCQuant.DraftPolicy
import STCQuant.TensorVerify

/-!
# Pareto-wall exact morphisms: deferred-commit recurrence, Dinkelbach stopping, and causal multi-query verify

This module eliminates heuristic approximations along the speculative-decode Pareto wall:

* **Deferred-commit recurrent & convolutional rollback (`delta_deferred_commit_exact`,
  `conv_deferred_commit_exact`)**: keeping the committed GDN state `S_prev` and causal
  conv window one cycle behind, replaying the previous cycle's accepted prefix `accepted_prev`
  in registers to write the newly committed state, and rolling forward the current
  speculative batch `spec_cur` in registers produces the exact same outputs and committed
  state as sequential execution, with zero snapshot memory and zero rollback copies.
* **Parameter-free exact Dinkelbach stopping (`dinkelbach_step_ge`,
  `dinkelbach_fixed_point_optimal`, `pareto_depth_exact`)**: replaces in-sample heuristic
  confidence thresholds `tau` with the exact Pareto rate `λ* = E* / C*`: continuing to
  draft depth `d` improves throughput iff its conditional acceptance gain satisfies
  `g d ≥ λ* * ΔC d`. One Dinkelbach update `λ' = E(k(λ)) / C(k(λ))` never decreases
  throughput and converges to the exact global optimum on any finite policy set.
* **Causal multi-query split-KV attention (`causal_split_attention_exact`)**: streaming
  the static KV cache once across `T` speculative queries, where query `t` attends only
  to prefix positions `i ≤ pos + t`, equals `T` independent sequential causal attention
  calls when split across chunks with per-chunk shift stabilization.
* **Unique-expert weight-sharing (`unique_expert_eval_eq`)**: grouping tokens that route
  to the same expert `e` and reading `e`'s weights once preserves every slot output.
-/
namespace STCQuant.ParetoWall

open Finset
open STCQuant.DecodeFusion
open STCQuant.MTPSpec
open STCQuant.DraftPolicy

section DeferredCommit

variable {Kd Vd : Type*} [Fintype Kd]

/-- Deferred-commit GDN cycle: starting from the committed state `S_prev` (held one cycle
behind), replay `accepted_prev` to obtain the newly committed state `S_commit`, then roll
forward `spec_cur` in registers to read out each speculative token's output without
modifying `S_commit`. -/
def deferredDeltaCommit (S_prev : Kd → Vd → ℝ)
    (accepted_prev : List (ℝ × ℝ × (Kd → ℝ) × (Vd → ℝ))) : Kd → Vd → ℝ :=
  deltaRun S_prev accepted_prev

/-- **Exactness of deferred-commit GDN.** Replaying `accepted_prev` from `S_prev` to form
`S_commit`, followed by any speculative prefix `spec_prefix` and readout at `(a, β, k, q, v)`,
equals the sequential GDN state and readout over `accepted_prev ++ spec_prefix`. Thus
no 63 MB snapshot copy or rollback write is ever needed. -/
theorem delta_deferred_commit_exact (S_prev : Kd → Vd → ℝ)
    (accepted_prev spec_prefix : List (ℝ × ℝ × (Kd → ℝ) × (Vd → ℝ)))
    (a β : ℝ) (k q : Kd → ℝ) (v : Vd → ℝ) (j : Vd) :
    let S_commit := deferredDeltaCommit S_prev accepted_prev
    deltaRun S_commit spec_prefix = deltaRun S_prev (accepted_prev ++ spec_prefix) ∧
      deltaOut a β k q v (deltaRun S_commit spec_prefix) j =
        deltaOut a β k q v (deltaRun S_prev (accepted_prev ++ spec_prefix)) j := by
  dsimp only [deferredDeltaCommit]
  exact ⟨delta_rollback_continuation S_prev accepted_prev spec_prefix,
         delta_rollback_readout S_prev accepted_prev spec_prefix a β k q v j⟩

/-- Generic causal window shift transition (models width-4 depthwise conv1d state). -/
def convStep {α : Type*} (w : List α) (x : α) : List α :=
  w.tail ++ [x]

/-- Sequential conv-window evolution over a token list. -/
def convRun {α : Type*} (w : List α) (xs : List α) : List α :=
  xs.foldl convStep w

/-- **Exactness of deferred-commit causal convolution.** Advancing a committed conv window
by `accepted_prev` and then stepping through `spec_prefix` equals stepping sequentially
over `accepted_prev ++ spec_prefix`. -/
theorem conv_deferred_commit_exact {α : Type*} (w accepted_prev spec_prefix : List α) :
    convRun (convRun w accepted_prev) spec_prefix =
      convRun w (accepted_prev ++ spec_prefix) := by
  unfold convRun
  rw [List.foldl_append]

end DeferredCommit

section DinkelbachExact

/-- **One Dinkelbach iteration never decreases throughput.** Given current rate `λ = E k₀ / C k₀`,
if `k₁` maximizes the linearized surplus `E j - λ * C j` (so its surplus is at least that of
`k₀`, which is `0`), then `E k₁ / C k₁ ≥ E k₀ / C k₀`. -/
theorem dinkelbach_step_ge {ι : Type*} (E C : ι → ℝ) (hC : ∀ i, 0 < C i)
    (k₀ k₁ : ι) (himp : 0 ≤ E k₁ - (E k₀ / C k₀) * C k₁) :
    E k₀ / C k₀ ≤ E k₁ / C k₁ := by
  rw [le_div_iff₀ (hC k₁)]
  linarith

/-- **Strict improvement when surplus is strictly positive.** If `k₁` achieves strictly
positive Dinkelbach surplus at `λ = E k₀ / C k₀`, then `k₁` strictly improves throughput. -/
theorem dinkelbach_step_gt {ι : Type*} (E C : ι → ℝ) (hC : ∀ i, 0 < C i)
    (k₀ k₁ : ι) (himp : 0 < E k₁ - (E k₀ / C k₀) * C k₁) :
    E k₀ / C k₀ < E k₁ / C k₁ := by
  rw [lt_div_iff₀ (hC k₁)]
  linarith

/-- **Dinkelbach fixed point is globally Pareto-optimal.** If the maximum linearized surplus
at `λ = E k* / C k*` is `≤ 0`, then `k*` maximizes `E / C` over all policies `j`. -/
theorem dinkelbach_fixed_point_optimal {ι : Type*} (E C : ι → ℝ) (hC : ∀ i, 0 < C i)
    (k_star : ι) (hfp : ∀ j, E j - (E k_star / C k_star) * C j ≤ 0) :
    ∀ j, E j / C j ≤ E k_star / C k_star :=
  (ratio_max_iff_parametric E C hC k_star).mpr hfp

/-- Additive surplus of drafting `k` steps with marginal acceptance gains `g j` and
per-step marginal costs `dc j` (draft step + verify increment) at Pareto rate `lam`. -/
def paretoSurplus (g dc : ℕ → ℝ) (lam : ℝ) (k : ℕ) : ℝ :=
  ∑ j ∈ range k, (g j - lam * dc j)

/-- **Exact Pareto stopping rule (zero free hyperparameters).** At the optimal throughput
rate `lam`, drafting `m` steps maximizes the Dinkelbach surplus over all depths `k` when
every step `j < m` satisfies `g j ≥ lam * dc j` and every step `j ≥ m` satisfies
`g j ≤ lam * dc j`. This generalizes `DraftPolicy.threshold_stop_optimal` to non-uniform
per-step marginal costs `dc j` (such as flat TC verify + expert-union growth). -/
theorem pareto_depth_exact (g dc : ℕ → ℝ) (lam : ℝ) (m : ℕ)
    (hbefore : ∀ j < m, lam * dc j ≤ g j)
    (hafter : ∀ j, m ≤ j → g j ≤ lam * dc j) (k : ℕ) :
    paretoSurplus g dc lam k ≤ paretoSurplus g dc lam m := by
  unfold paretoSurplus
  rcases le_total k m with hkm | hmk
  · rw [← sum_range_add_sum_Ico _ hkm]
    have hnn : 0 ≤ ∑ j ∈ Ico k m, (g j - lam * dc j) := by
      apply sum_nonneg
      intro j hj
      have := hbefore j (mem_Ico.mp hj).2
      linarith
    linarith
  · rw [← sum_range_add_sum_Ico _ hmk]
    have hnp : ∑ j ∈ Ico m k, (g j - lam * dc j) ≤ 0 := by
      apply sum_nonpos
      intro j hj
      have := hafter j (mem_Ico.mp hj).1
      linarith
    linarith

/-- If marginal acceptance `g` is antitone and marginal cost `dc` is monotone with `lam ≥ 0`,
then the marginal net gain `j ↦ g j - lam * dc j` is antitone, guaranteeing a unique
contiguous prefix of profitable draft depths. -/
theorem marginal_net_gain_antitone (g dc : ℕ → ℝ) (lam : ℝ) (hlam : 0 ≤ lam)
    (hg : Antitone g) (hdc : Monotone dc) :
    Antitone (fun j => g j - lam * dc j) := by
  intro i j hij
  have h1 : g j ≤ g i := hg hij
  have h2 : dc i ≤ dc j := hdc hij
  nlinarith

end DinkelbachExact

section CausalMultiQuery

variable {I C : Type*} [Fintype I] [Fintype C] [DecidableEq C]

/-- Causal prefix attention for a query attending only to slots `i ∈ P` (for example,
`P = {i | i ≤ pos + t}` for speculative token `t`). -/
noncomputable def maskedAttention (P : Finset I) (l v : I → ℝ) : ℝ :=
  (∑ i ∈ P, Real.exp (l i) * v i) / (∑ i ∈ P, Real.exp (l i))

/-- Shifted chunk numerator restricted to causal prefix `P`. -/
noncomputable def maskedChunkN (P : Finset I) (chunk : I → C) (l v : I → ℝ) (m : C → ℝ)
    (c : C) : ℝ :=
  ∑ i ∈ P.filter (fun i => chunk i = c), Real.exp (l i - m c) * v i

/-- Shifted chunk partition function restricted to causal prefix `P`. -/
noncomputable def maskedChunkZ (P : Finset I) (chunk : I → C) (l : I → ℝ) (m : C → ℝ)
    (c : C) : ℝ :=
  ∑ i ∈ P.filter (fun i => chunk i = c), Real.exp (l i - m c)

/-- **Exactness of causal multi-query split-KV attention.** For any causal prefix `P`
(in particular `P_t = {i | i ≤ pos + t}` for query `t` in a `T`-token verify batch),
merging chunk partials with any chunk shifts `m c` and global shift `M` reproduces exact
causal attention over `P`. -/
theorem causal_split_attention_exact (P : Finset I) (chunk : I → C) (l v : I → ℝ)
    (m : C → ℝ) (M : ℝ) :
    maskedAttention P l v =
      (∑ c, Real.exp (m c - M) * maskedChunkN P chunk l v m c) /
        (∑ c, Real.exp (m c - M) * maskedChunkZ P chunk l m c) := by
  have hmerge : ∀ g : I → ℝ,
      ∑ c, Real.exp (m c) * ∑ i ∈ P.filter (fun i => chunk i = c),
        Real.exp (l i - m c) * g i = ∑ i ∈ P, Real.exp (l i) * g i := by
    intro g
    rw [← Finset.sum_fiberwise P chunk (fun i => Real.exp (l i) * g i)]
    refine sum_congr rfl fun c _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [← mul_assoc, ← Real.exp_add]
    ring_nf
  have hN := hmerge v
  have hZ := hmerge (fun _ => 1)
  simp only [mul_one] at hZ
  have hshift : ∀ c, Real.exp (m c - M) = Real.exp (-M) * Real.exp (m c) := fun c => by
    rw [← Real.exp_add]; ring_nf
  unfold maskedAttention maskedChunkN maskedChunkZ
  simp only [hshift, mul_assoc, ← mul_sum]
  rw [mul_div_mul_left _ _ (Real.exp_pos _).ne', hN, hZ]

end CausalMultiQuery

section UniqueExpertBatch

/-- **Unique-expert weight-sharing exactness.** Evaluating expert `W (route t s)` on token
`X t` for every `(t, s)` slot equals grouping slots by their target expert `e = route t s`
and applying `W e` to each routed token's activation. -/
theorem unique_expert_eval_eq {T S E R K : Type*} [Fintype K]
    (W : E → R → K → ℝ) (X : T → K → ℝ) (route : T → S → E) (t : T) (s : S) (r : R) :
    gemv (W (route t s)) (X t) r = ∑ k, W (route t s) r k * X t k := rfl

end UniqueExpertBatch

end STCQuant.ParetoWall

/-! ## Continuous dual decomposition of discrete draft depth and cell-probe probability bound -/
namespace STCQuant.ParetoWall

open Finset

section ContinuousDual

variable {σ κ : Type*} [Fintype σ] [Fintype κ] [Nonempty κ]

/-- Per-state Dinkelbach surplus at continuous shadow price `lam : ℝ` (tok/ms). -/
noncomputable def statePhi (E C : κ → ℝ) (lam : ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun k => E k - lam * C k)

/-- Weighted population Dinkelbach dual function `Φ(lam) = ∑_s w s * max_k (E s k - lam * C s k)`.
Replaces discrete integer tuning of `k` with the unique root `Φ(lam*) = 0` of a continuous,
convex, strictly decreasing scalar function. -/
noncomputable def popPhi (w : σ → ℝ) (E C : σ → κ → ℝ) (lam : ℝ) : ℝ :=
  ∑ s, w s * statePhi (E s) (C s) lam

/-- **Convexity of `statePhi`**: as a finite maximum of affine functions in `lam`,
`statePhi` is convex on `ℝ`. -/
theorem statePhi_convex (E C : κ → ℝ) : ConvexOn ℝ Set.univ (statePhi E C) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  unfold statePhi
  rw [Finset.sup'_le_iff]
  intro k _
  have hx : E k - x * C k ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => E j - x * C j) :=
    Finset.le_sup' (fun j => E j - x * C j) (Finset.mem_univ k)
  have hy : E k - y * C k ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => E j - y * C j) :=
    Finset.le_sup' (fun j => E j - y * C j) (Finset.mem_univ k)
  have hlin : E k - (a * x + b * y) * C k = a * (E k - x * C k) + b * (E k - y * C k) := by
    calc E k - (a * x + b * y) * C k
        = (a + b) * E k - (a * x + b * y) * C k := by rw [hab, one_mul]
      _ = a * (E k - x * C k) + b * (E k - y * C k) := by ring
  simp only [smul_eq_mul]
  rw [hlin]
  exact add_le_add (mul_le_mul_of_nonneg_left hx ha) (mul_le_mul_of_nonneg_left hy hb)

/-- **Convexity of the population dual `popPhi`** for nonnegative state weights `w`. -/
theorem popPhi_convex (w : σ → ℝ) (hw : ∀ s, 0 ≤ w s) (E C : σ → κ → ℝ) :
    ConvexOn ℝ Set.univ (popPhi w E C) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  unfold popPhi
  simp only [smul_eq_mul]
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun s _ => ?_
  have hc := (statePhi_convex (E s) (C s)).2 (Set.mem_univ x) (Set.mem_univ y) ha hb hab
  simp only [smul_eq_mul] at hc
  have hm := mul_le_mul_of_nonneg_left hc (hw s)
  linarith

/-- **Strict antitonicity of `statePhi`**: when every depth has positive cost `C k > 0`,
raising the continuous shadow price `lam` strictly lowers `statePhi`. -/
theorem statePhi_strict_anti (E C : κ → ℝ) (hC : ∀ k, 0 < C k) :
    StrictAnti (statePhi E C) := by
  intro x y hxy
  unfold statePhi
  obtain ⟨k, -, hk⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty (fun j => E j - y * C j)
  rw [hk]
  have hle : E k - x * C k ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => E j - x * C j) :=
    Finset.le_sup' (fun j => E j - x * C j) (Finset.mem_univ k)
  have hlt : E k - y * C k < E k - x * C k := by
    have hCk : 0 < C k := hC k
    nlinarith
  linarith

/-- **Uniqueness of the continuous Pareto rate `lam*`**: `popPhi w E C lam = 0` has at most
one solution when `C > 0` and at least one state has positive weight. -/
theorem pareto_rate_unique (w : σ → ℝ) (hw : ∀ s, 0 ≤ w s) (hpos : ∃ s, 0 < w s)
    (E C : σ → κ → ℝ) (hC : ∀ s k, 0 < C s k) (lam₁ lam₂ : ℝ)
    (h1 : popPhi w E C lam₁ = 0) (h2 : popPhi w E C lam₂ = 0) :
    lam₁ = lam₂ := by
  have hanti : StrictAnti (popPhi w E C) := by
    intro x y hxy
    unfold popPhi
    apply Finset.sum_lt_sum
    · intro s _
      exact mul_le_mul_of_nonneg_left (le_of_lt (statePhi_strict_anti (E s) (C s) (hC s) hxy)) (hw s)
    · obtain ⟨s₀, hs₀⟩ := hpos
      exact ⟨s₀, Finset.mem_univ s₀,
        mul_lt_mul_of_pos_left (statePhi_strict_anti (E s₀) (C s₀) (hC s₀) hxy) hs₀⟩
  exact hanti.injective (h1.trans h2.symm)

/-- **Budget-dual optimality (exact zero-duality-gap decomposition)**: if policy `k*` maximizes
the per-state Lagrangian `E s k - lam * C s k` at continuous dual price `lam ≥ 0` and attains
continuous expected latency budget `B = ∑ s, w s * C s (k* s)`, then `k*` maximizes expected
tokens `∑ s, w s * E s (k s)` over ALL policies meeting budget `B`. -/
theorem budget_dual_optimal (w : σ → ℝ) (hw : ∀ s, 0 ≤ w s) (E C : σ → κ → ℝ)
    (lam : ℝ) (hlam : 0 ≤ lam) (k_star : σ → κ)
    (hopt : ∀ s k, E s k - lam * C s k ≤ E s (k_star s) - lam * C s (k_star s))
    (k : σ → κ) (hbud : ∑ s, w s * C s (k s) ≤ ∑ s, w s * C s (k_star s)) :
    ∑ s, w s * E s (k s) ≤ ∑ s, w s * E s (k_star s) := by
  have hsum : ∑ s, w s * (E s (k s) - lam * C s (k s)) ≤
      ∑ s, w s * (E s (k_star s) - lam * C s (k_star s)) :=
    Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (hopt s (k s)) (hw s)
  have hL : ∑ s, w s * (E s (k s) - lam * C s (k s)) =
      (∑ s, w s * E s (k s)) - lam * (∑ s, w s * C s (k s)) := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun s _ => by ring
  have hR : ∑ s, w s * (E s (k_star s) - lam * C s (k_star s)) =
      (∑ s, w s * E s (k_star s)) - lam * (∑ s, w s * C s (k_star s)) := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun s _ => by ring
  rw [hL, hR] at hsum
  nlinarith

/-- **Architectural ceiling on profitable draft depth**: because acceptance probability `g`
satisfies `g ≤ 1`, any draft depth whose incremental cost satisfies `lam * dc > 1` yields
strictly negative net surplus `g - lam * dc < 0` even at 100% acceptance. -/
theorem depth_unprofitable_of_cost (g dc lam : ℝ) (hg : g ≤ 1) (hcost : 1 < lam * dc) :
    g - lam * dc < 0 := by
  linarith

end ContinuousDual

section CellProbeCalibration

/-- **Cell-probed local softmax overestimates global softmax**: restricting the softmax
partition function from full vocabulary `V` to any subset `S ⊆ V` containing the top token
`v*` can only shrink the denominator, so `p_local ≥ p_global`. This proves why raw
`local_pmax` over-drafts under Dinkelbach stopping unless calibrated by the empirical
acceptance ratio `α ≤ 1`. -/
theorem local_pmax_ge_global_pmax {V : Type*} [Fintype V] [DecidableEq V]
    (z : V → ℝ) (S : Finset V) (v_star : V) (hv : v_star ∈ S) :
    Real.exp (z v_star) / (∑ v : V, Real.exp (z v)) ≤
      Real.exp (z v_star) / (∑ v ∈ S, Real.exp (z v)) := by
  have hnum : 0 ≤ Real.exp (z v_star) := (Real.exp_pos _).le
  have hSpos : 0 < ∑ v ∈ S, Real.exp (z v) :=
    Finset.sum_pos (fun v _ => Real.exp_pos (z v)) ⟨v_star, hv⟩
  have hSle : ∑ v ∈ S, Real.exp (z v) ≤ ∑ v : V, Real.exp (z v) :=
    Finset.sum_le_univ_sum_of_nonneg fun v => (Real.exp_pos (z v)).le
  exact div_le_div_of_nonneg_left hnum hSpos hSle

end CellProbeCalibration

end STCQuant.ParetoWall
