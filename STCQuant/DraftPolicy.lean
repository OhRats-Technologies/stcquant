import Mathlib

/-!
# Draft depth as a ratio maximization

A speculative cycle with policy `k` emits `E k` tokens in expectation for cost `C k > 0`.
Tokens per unit cost is `E k / C k`. Two facts govern the choice of `k`:

* Parametric form (Dinkelbach): `k` maximizes `E / C` iff, at `lam = E k / C k`, every
  option has `E j - lam * C j ≤ 0`. So the ratio problem is an additive problem with
  the price `lam` of one unit of cost.
* Threshold stopping: for an additive objective `∑_{j<k} (g j - a)`, stopping at the
  first index where the marginal gain `g j` falls below the marginal price `a` is
  optimal. With `g j` the probability that draft position `j` is accepted (a prefix
  product, hence antitone) and `a = lam * (marginal cost)`, this is the confidence
  threshold rule. A per-state threshold dominates any fixed depth.
-/

namespace STCQuant.DraftPolicy

open Finset

/-- Dinkelbach characterization of a ratio maximizer over finitely or infinitely many
options with positive cost. -/
theorem ratio_max_iff_parametric {ι : Type*} (E C : ι → ℝ) (hC : ∀ i, 0 < C i) (k : ι) :
    (∀ j, E j / C j ≤ E k / C k) ↔ ∀ j, E j - (E k / C k) * C j ≤ 0 := by
  constructor
  · intro h j
    have hj := h j
    rw [div_le_iff₀ (hC j)] at hj
    linarith
  · intro h j
    have hj := h j
    rw [div_le_iff₀ (hC j)]
    linarith

/-- Additive value of stopping after `k` draft positions with marginal gains `g` and
marginal price `a`. -/
def stopValue (g : ℕ → ℝ) (a : ℝ) (k : ℕ) : ℝ := ∑ j ∈ range k, (g j - a)

/-- Threshold stopping is optimal: if every position before `m` has gain at least `a`
and every position from `m` on has gain at most `a`, stopping at `m` maximizes the
additive value over all depths. -/
theorem threshold_stop_optimal (g : ℕ → ℝ) (a : ℝ) (m : ℕ)
    (hbefore : ∀ j < m, a ≤ g j) (hafter : ∀ j, m ≤ j → g j ≤ a) (k : ℕ) :
    stopValue g a k ≤ stopValue g a m := by
  unfold stopValue
  rcases le_total k m with hkm | hmk
  · rw [← sum_range_add_sum_Ico _ hkm]
    have : 0 ≤ ∑ j ∈ Ico k m, (g j - a) := by
      apply sum_nonneg
      intro j hj
      have := hbefore j (mem_Ico.mp hj).2
      linarith
    linarith
  · rw [← sum_range_add_sum_Ico _ hmk]
    have : ∑ j ∈ Ico m k, (g j - a) ≤ 0 := by
      apply sum_nonpos
      intro j hj
      have := hafter j (mem_Ico.mp hj).1
      linarith
    linarith

/-- Antitone gains always admit a threshold index inside any horizon `N`: the number of
positions below `N` whose gain is at least `a`. -/
theorem antitone_threshold_exists (g : ℕ → ℝ) (hg : Antitone g) (a : ℝ) (N : ℕ) :
    ∃ m ≤ N, (∀ j < m, a ≤ g j) ∧ (∀ j, m ≤ j → j < N → g j < a) := by
  classical
  by_cases h : ∃ j < N, g j < a
  · let m := Nat.find h
    have hm : m < N ∧ g m < a := Nat.find_spec h
    refine ⟨m, hm.1.le, ?_, ?_⟩
    · intro j hj
      have := Nat.find_min h hj
      push Not at this
      exact this (lt_trans hj hm.1)
    · intro j hj _
      exact lt_of_le_of_lt (hg hj) hm.2
  · push Not at h
    exact ⟨N, le_rfl, fun j hj => h j hj, fun j hj hjN => absurd hjN (not_lt.mpr hj)⟩

/-- A per-state choice of depth that is optimal in each state is at least as good, in
total, as any fixed depth used in every state. -/
theorem adaptive_ge_fixed {σ : Type*} (S : Finset σ) (F : σ → ℕ → ℝ) (kOpt : σ → ℕ)
    (hopt : ∀ s ∈ S, ∀ k, F s k ≤ F s (kOpt s)) (k0 : ℕ) :
    ∑ s ∈ S, F s k0 ≤ ∑ s ∈ S, F s (kOpt s) :=
  sum_le_sum fun s hs => hopt s hs k0

end STCQuant.DraftPolicy
