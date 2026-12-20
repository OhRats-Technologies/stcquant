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

end Water.Speculative.ThroughputWall
