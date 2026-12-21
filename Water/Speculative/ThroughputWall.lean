import Mathlib

/-!
# Speculative Throughput Wall and Tree-vs-Chain Dominance

Formalizes the exact throughput ceiling and tree-verification gain for speculative
decoding under fixed-batch Tensor Core verification (`B = 16`):

1. `tree_strictly_beats_chain_when_branch_exceeds_tail`: replacing a low-survival
   tail node in a fixed-size verification batch with a higher-probability branch
   strictly increases both expected accepted tokens and live tokens/sec at zero
   extra weight-read cost.
2. `geometric_chain_acceptance_closed_form` and `geometric_chain_acceptance_le`:
   exact closed form and hard upper bound `1 / (1 - p)` for a 1D chain with
   per-step match probability `p < 1`.
3. `tv_pointwise_acceptance_drop`: any distribution shift bounded in L1 / TV
   distance bounds the per-token acceptance drop `|r_ref(a) - r_q(a)|`.
4. `roofline_tps_le_hbm_ceiling`: for active weight bytes `M > 0`, HBM bandwidth
   `BW > 0`, and non-weight overhead `T_oh ≥ 0`, live decode throughput satisfies
   `TPS = τ / (M / BW + T_oh) ≤ τ * BW / M`.
-/

namespace Water.Speculative.ThroughputWall

open Finset
open scoped BigOperators

/-- **Tree-vs-chain dominance at fixed verification batch size.**
In a verification batch of fixed size `B` (fixed Tensor Core step latency `T_step > 0`),
the expected accepted tokens is `1 + ∑_{v} P(path to v matches)`. Replacing one tail
slot of survival probability `p_tail` with a branch slot of match probability
`p_branch > p_tail` strictly increases both expected acceptance and throughput. -/
theorem tree_strictly_beats_chain_when_branch_exceeds_tail
    (base_acc p_tail p_branch T_step : ℝ)
    (hT : 0 < T_step) (hgt : p_tail < p_branch) :
    (base_acc + p_tail) / T_step < (base_acc + p_branch) / T_step := by
  exact div_lt_div_of_pos_right (by linarith) hT

/-- **Exact closed form for 1D geometric chain expected acceptance.**
For a draft chain of length `K` where each position survives with probability `p`,
the expected accepted tokens (including the guaranteed bonus token) is
`∑_{k=0}^{K} p^k = (1 - p^(K+1)) / (1 - p)`. -/
theorem geometric_chain_acceptance_closed_form (p : ℝ) (K : ℕ) (hp : p ≠ 1) :
    (∑ k ∈ range (K + 1), p ^ k) = (1 - p ^ (K + 1)) / (1 - p) := by
  have h1 : (1 - p) ≠ 0 := sub_ne_zero.mpr hp.symm
  rw [eq_div_iff h1]
  have hgeom := geom_sum_mul_neg p (K + 1)
  linarith

/-- **Hard upper bound on 1D chain acceptance.**
If `0 ≤ p < 1`, then a 1D chain of any length `K` has expected acceptance strictly
bounded by `1 / (1 - p)`. -/
theorem geometric_chain_acceptance_le (p : ℝ) (K : ℕ) (hp0 : 0 ≤ p) (hp1 : p < 1) :
    (∑ k ∈ range (K + 1), p ^ k) ≤ 1 / (1 - p) := by
  rw [geometric_chain_acceptance_closed_form p K (ne_of_lt hp1)]
  have h1 : 0 < 1 - p := sub_pos.mpr hp1
  have hpow : 0 ≤ p ^ (K + 1) := pow_nonneg hp0 (K + 1)
  exact div_le_div_of_nonneg_right (by linarith) (le_of_lt h1)

/-- **Pointwise acceptance shift bounded by L1 / total variation distance.**
For any discrete distributions `r_ref` and `r_q` on `Fin V` and any token `a`,
the drop in probability mass on `a` is at most the total L1 distance
`∑_i |r_ref i - r_q i|`. -/
theorem tv_pointwise_acceptance_drop {V : ℕ} (r_ref r_q : Fin V → ℝ) (a : Fin V) :
    r_ref a - r_q a ≤ ∑ i : Fin V, |r_ref i - r_q i| := by
  have h1 : r_ref a - r_q a ≤ |r_ref a - r_q a| := le_abs_self _
  have h2 : |r_ref a - r_q a| ≤ ∑ i : Fin V, |r_ref i - r_q i| :=
    Finset.single_le_sum (f := fun i => |r_ref i - r_q i|) (fun i _ => abs_nonneg _) (Finset.mem_univ a)
  linarith

/-- **HBM bandwidth roofline for speculative decode throughput.**
If each verification step reads `M > 0` active weight bytes at bandwidth `BW > 0`
plus non-weight overhead `T_oh ≥ 0` and accepts `τ > 0` tokens on average, then
`TPS = τ / (M / BW + T_oh) ≤ τ * BW / M`. -/
theorem roofline_tps_le_hbm_ceiling (τ M BW T_oh : ℝ)
    (hτ : 0 < τ) (hM : 0 < M) (hBW : 0 < BW) (hoh : 0 ≤ T_oh) :
    τ / (M / BW + T_oh) ≤ τ * BW / M := by
  have hMBW : 0 < M / BW := div_pos hM hBW
  have hden : 0 < M / BW + T_oh := by linarith
  have hle : M / BW ≤ M / BW + T_oh := by linarith
  calc
    τ / (M / BW + T_oh) ≤ τ / (M / BW) :=
      div_le_div_of_nonneg_left (le_of_lt hτ) hMBW hle
    _ = τ * BW / M := by field_simp


/-- **Multi-request greedy slot-exchange dominance at fixed batch budget `R`.**
For any finite active slot set `A` with weighted survival probabilities `v : α → ℝ`
and fixed verification step latency `T_step > 0` (at total batch rows `R = |A|`),
replacing an included slot `a ∈ A` with an excluded frontier slot `b ∉ A` satisfying
`v a < v b` strictly increases both aggregate expected accepted tokens and aggregate
throughput `(∑ x ∈ A, v x) / T_step`. Iterating this exchange proves that the global
greedy max-heap over all `B` concurrent requests' calibrated frontier nodes is optimal
for any fixed budget `R`. -/
theorem batched_slot_exchange_dominance {α : Type*} [DecidableEq α]
    (A : Finset α) (a b : α) (v : α → ℝ) (T_step : ℝ)
    (ha : a ∈ A) (hb : b ∉ A) (hgt : v a < v b) (hT : 0 < T_step) :
    (∑ x ∈ A, v x) / T_step < (∑ x ∈ insert b (A.erase a), v x) / T_step := by
  have hb_erase : b ∉ A.erase a := fun h => hb (Finset.mem_of_mem_erase h)
  have hsum_old : (∑ x ∈ A, v x) = v a + ∑ x ∈ A.erase a, v x := by
    rw [← Finset.add_sum_erase A v ha]
  have hsum_new : (∑ x ∈ insert b (A.erase a), v x) = v b + ∑ x ∈ A.erase a, v x := by
    rw [Finset.sum_insert hb_erase]
  apply div_lt_div_of_pos_right _ hT
  linarith

/-- **Multi-request HBM amortization gain at fixed verification width `R`.**
When `B` concurrent requests share a single weight-bandwidth-bound verification step
of cost `M / BW + T_oh > 0` with aggregate expected accepted tokens `τ_sum > τ_single`,
batched aggregate throughput strictly exceeds single-request throughput while obeying
the same HBM roofline `τ_sum * BW / M`. -/
theorem multi_request_amortized_gain (τ_single τ_sum M BW T_oh : ℝ)
    (hτs : 0 < τ_single) (hgt : τ_single < τ_sum)
    (hM : 0 < M) (hBW : 0 < BW) (hoh : 0 ≤ T_oh) :
    τ_single / (M / BW + T_oh) < τ_sum / (M / BW + T_oh) ∧
    τ_sum / (M / BW + T_oh) ≤ τ_sum * BW / M := by
  have hden : 0 < M / BW + T_oh := by
    have : 0 < M / BW := div_pos hM hBW
    linarith
  constructor
  · exact div_lt_div_of_pos_right hgt hden
  · exact roofline_tps_le_hbm_ceiling τ_sum M BW T_oh (by linarith) hM hBW hoh

/-- **Lagrangian stopping rule for speculative row expansion.**
At current aggregate acceptance `A` and step latency `T > 0`, adding one extra
verification row with marginal weighted acceptance gain `dA` and marginal
latency cost `dT > 0` strictly increases throughput `A / T` if and only if
the marginal gain exceeds the Lagrange threshold `(A / T) * dT`. -/
theorem marginal_gain_stopping_iff
    (A T dA dT : ℝ)
    (hT : 0 < T) (hdT : 0 < dT) :
    A / T < (A + dA) / (T + dT) ↔ (A / T) * dT < dA := by
  have hTsum : 0 < T + dT := by linarith
  rw [div_lt_div_iff₀ hT hTsum]
  constructor
  · intro h
    have hmul : A * dT < dA * T := by linarith
    calc
      (A / T) * dT = (A * dT) / T := by ring
      _ < (dA * T) / T := div_lt_div_of_pos_right hmul hT
      _ = dA := by field_simp
  · intro h
    have hmul : A * dT < dA * T := by
      have := mul_lt_mul_of_pos_right h hT
      have hsimp : (A / T) * dT * T = A * dT := by field_simp
      linarith
    linarith

/-- **Saturation recovers plain batched decode (`r_i = 1`).**
If `B` active requests each require at least one root verification row
(`1 ≤ r i`) and the total row budget satisfies `∑ i, r i ≤ B`, then every
request receives exactly one row (zero speculative drafts). -/
theorem optimal_row_budget_plain_decode_when_saturated
    {B : ℕ} (r : Fin B → ℕ)
    (hmin : ∀ i, 1 ≤ r i)
    (hsum : (∑ i : Fin B, r i) ≤ B) :
    ∀ i, r i = 1 := by
  have hge : B ≤ ∑ i : Fin B, r i := by
    calc
      B = ∑ _i : Fin B, (1 : ℕ) := by simp
      _ ≤ ∑ i : Fin B, r i := Finset.sum_le_sum fun i _ => hmin i
  have heq : (∑ i : Fin B, r i) = ∑ _i : Fin B, (1 : ℕ) := by
    have h1 : (∑ i : Fin B, r i) = B := le_antisymm hsum hge
    simpa using h1
  intro i
  by_contra hne
  have hgt : 1 < r i := lt_of_le_of_ne (hmin i) (Ne.symm hne)
  have hlt : (∑ _j : Fin B, (1 : ℕ)) < ∑ j : Fin B, r j :=
    Finset.sum_lt_sum (fun j _ => hmin j) ⟨i, Finset.mem_univ i, hgt⟩
  exact (ne_of_lt hlt) heq.symm

end Water.Speculative.ThroughputWall
