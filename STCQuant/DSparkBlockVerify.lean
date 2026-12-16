import Mathlib
import STCQuant.MTPSpec

/-!
# Block-k speculative verification and amortization invariants

Concrete finite statements for a draft block of length `k = 5` verified in a
target block of length `T = 6`. The verifier scans the draft against the target
greedy continuation, accepts the maximal matching prefix, emits one correction or
bonus target token, and therefore emits between one and six tokens per cycle.

The amortization lemmas express the fixed-plus-variable cycle cost identity and
the exact accepted-token threshold for a throughput improvement. The final
section bounds unique-expert weight loads for a six-slot block.
-/
namespace STCQuant.DSparkBlockVerify

open Finset
open STCQuant.MTPSpec

section BlockVerify

variable {Token State : Type*} [DecidableEq Token]

/-- Maximum accepted draft prefix length for a draft list scanned against the
target greedy path from state `s`. -/
def acceptedLen (target : State → Token) (advance : State → Token → State) :
    List Token → State → ℕ
  | [], _ => 0
  | d :: ds, s =>
      if d = target s then
        1 + acceptedLen target advance ds (advance s (target s))
      else 0

/-- Greedy block verification is the draft-then-verify scan from `MTPSpec`. -/
def verifyBlock (target : State → Token) (advance : State → Token → State) :
    List Token → State → List Token × State :=
  verify target advance

/-- The accepted prefix length is bounded by the draft block length. -/
theorem acceptedLen_le_length (target : State → Token)
    (advance : State → Token → State) (ds : List Token) (s : State) :
    acceptedLen target advance ds s ≤ ds.length := by
  induction ds generalizing s with
  | nil => simp [acceptedLen]
  | cons d ds ih =>
    by_cases h : d = target s
    · simp only [acceptedLen, h, ite_true, List.length_cons]
      have hrec := ih (advance s (target s))
      omega
    · simp [acceptedLen, h]

/-- **Maximum accepted prefix length.** For any `n ≤ ds.length`, the first `n`
draft tokens equal the first `n` target greedy tokens iff `n ≤ acceptedLen`. -/
theorem acceptedLen_max_iff (target : State → Token)
    (advance : State → Token → State) (ds : List Token) (s : State) (n : ℕ)
    (hn : n ≤ ds.length) :
    (ds.take n = greedyTake target advance s n) ↔
      n ≤ acceptedLen target advance ds s := by
  induction ds generalizing s n with
  | nil =>
    have hn0 : n = 0 := by simpa using hn
    subst hn0
    simp [acceptedLen, greedyTake]
  | cons d ds ih =>
    cases n with
    | zero => simp [acceptedLen, greedyTake]
    | succ m =>
      have hm : m ≤ ds.length := by simpa using hn
      have hrec := ih (advance s (target s)) m hm
      by_cases h : d = target s
      · simp only [List.take_succ_cons, greedyTake, acceptedLen, h, ite_true,
          List.cons.injEq]
        rw [hrec]
        simp only [true_and]
        constructor <;> intro hmle <;> omega
      · simp [List.take_succ_cons, greedyTake, acceptedLen, h]

/-- The verifier emits exactly `acceptedLen + 1` tokens: the accepted draft
prefix plus one target token for correction or bonus. -/
theorem verifyBlock_length (target : State → Token)
    (advance : State → Token → State) (ds : List Token) (s : State) :
    (verifyBlock target advance ds s).1.length =
      acceptedLen target advance ds s + 1 := by
  induction ds generalizing s with
  | nil => simp [verifyBlock, acceptedLen, verify]
  | cons d ds ih =>
    by_cases h : d = target s
    · simp only [verifyBlock, verify, h, ite_true, acceptedLen, List.length_cons]
      have hrec : (verify target advance ds (advance s (target s))).1.length =
          acceptedLen target advance ds (advance s (target s)) + 1 := by
        simpa only [verifyBlock] using ih (advance s (target s))
      rw [hrec]
      omega
    · simp [verifyBlock, verify, h, acceptedLen]

/-- **Greedy exactness of block verification.** The emitted tokens are a
nonempty prefix of the target model's sequential greedy continuation, and the
final state is the matching greedy state. -/
theorem verifyBlock_greedy_exact (target : State → Token)
    (advance : State → Token → State) (ds : List Token) (s : State) :
    let r := verifyBlock target advance ds s
    r.1 = greedyTake target advance s r.1.length ∧
      r.2 = greedyState target advance s r.1.length ∧
      1 ≤ r.1.length := by
  have hm := verify_matches_greedy target advance ds s
  simpa [verifyBlock] using hm

/-- Emission count and greedy prefix specification together. -/
theorem verifyBlock_spec (target : State → Token)
    (advance : State → Token → State) (ds : List Token) (s : State) :
    let r := verifyBlock target advance ds s
    r.1.length = acceptedLen target advance ds s + 1 ∧
      r.1 = greedyTake target advance s r.1.length ∧
      r.2 = greedyState target advance s r.1.length ∧
      1 ≤ r.1.length := by
  have hlen := verifyBlock_length target advance ds s
  have hm := verifyBlock_greedy_exact target advance ds s
  simp only at hlen hm ⊢
  exact ⟨hlen, hm.1, hm.2.1, by omega⟩

/-- **Block-k = 5, verify block T = 6 emission bounds.** Any five-token draft
emits between one and six tokens per verification cycle. -/
theorem dspark_block_k5_emit_bounds (target : State → Token)
    (advance : State → Token → State) (ds : List Token) (hlen : ds.length = 5)
    (s : State) :
    let r := verifyBlock target advance ds s
    1 ≤ r.1.length ∧ r.1.length ≤ 6 ∧
      r.1.length = acceptedLen target advance ds s + 1 := by
  have hcount := verifyBlock_length target advance ds s
  have hle := acceptedLen_le_length target advance ds s
  have hlow : 1 ≤ (verifyBlock target advance ds s).1.length := by omega
  have hhigh : (verifyBlock target advance ds s).1.length ≤ 6 := by omega
  exact ⟨hlow, hhigh, hcount⟩

/-- For a five-token draft, full acceptance is equivalent to the draft equaling
the first five target greedy tokens. -/
theorem dspark_block_k5_full_accept_iff (target : State → Token)
    (advance : State → Token → State) (ds : List Token) (s : State)
    (hlen : ds.length = 5) :
    acceptedLen target advance ds s = 5 ↔
      ds = greedyTake target advance s 5 := by
  have hle : acceptedLen target advance ds s ≤ 5 := by
    have h := acceptedLen_le_length target advance ds s
    omega
  have hmax := acceptedLen_max_iff target advance ds s 5 (by omega)
  have htake : ds.take 5 = ds := by
    exact List.take_of_length_le (by omega)
  have heq5 : acceptedLen target advance ds s = 5 ↔
      5 ≤ acceptedLen target advance ds s := by omega
  rw [heq5, ← hmax, htake]

/-- If all five draft tokens are accepted, the cycle emits exactly six tokens
and they equal the first six tokens of sequential greedy decoding. -/
theorem dspark_block_k5_full_accept_emits_six (target : State → Token)
    (advance : State → Token → State) (ds : List Token) (s : State)
    (hfull : acceptedLen target advance ds s = 5) :
    (verifyBlock target advance ds s).1.length = 6 ∧
      (verifyBlock target advance ds s).1 =
        greedyTake target advance s 6 := by
  have hlen := verifyBlock_length target advance ds s
  have hm := verifyBlock_greedy_exact target advance ds s
  simp only at hm
  constructor
  · omega
  · rw [hm.1, hlen, hfull]

end BlockVerify

section Amortization

/-- Cost of one speculative cycle with fixed cost `fixedCost`, variable cost
`variableCost` per emitted token, and `tokens` emitted tokens. -/
noncomputable def cycleCost (fixedCost variableCost : ℝ) (tokens : ℕ) : ℝ :=
  fixedCost + variableCost * (tokens : ℝ)

/-- Average real cost per emitted token for one speculative cycle. -/
noncomputable def cycleCostPerToken (fixedCost variableCost : ℝ) (tokens : ℕ) : ℝ :=
  cycleCost fixedCost variableCost tokens / (tokens : ℝ)

/-- Total time across cycles with per-cycle emitted token counts `tokens i`. -/
noncomputable def totalTime (fixedCost variableCost : ℝ) (cycles : ℕ)
    (tokens : ℕ → ℕ) : ℝ :=
  ∑ i ∈ range cycles, cycleCost fixedCost variableCost (tokens i)

/-- Total emitted tokens across cycles. -/
def totalTokens (cycles : ℕ) (tokens : ℕ → ℕ) : ℕ :=
  ∑ i ∈ range cycles, tokens i

/-- **Amortization identity for per-token cost.** With positive emitted tokens,
the single-cycle average cost equals the variable token cost plus the fixed cost
amortized over the accepted tokens. -/
theorem cycle_cost_per_token_eq (fixedCost variableCost : ℝ) (tokens : ℕ)
    (htokens : tokens ≠ 0) :
    cycleCostPerToken fixedCost variableCost tokens =
      variableCost + fixedCost / (tokens : ℝ) := by
  unfold cycleCostPerToken cycleCost
  have ht : (tokens : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr htokens
  field_simp [ht]
  ring

/-- Speculation beats the sequential per-token cost `baseline` exactly when the
cycle cost is below `baseline * tokens`. -/
theorem cycle_improves_iff (fixedCost variableCost baseline : ℝ) (tokens : ℕ)
    (htokens : 0 < (tokens : ℝ)) :
    cycleCostPerToken fixedCost variableCost tokens < baseline ↔
      fixedCost + variableCost * (tokens : ℝ) < baseline * (tokens : ℝ) := by
  unfold cycleCostPerToken cycleCost
  rw [div_lt_iff₀ htokens]

/-- **Speedup threshold in accepted tokens.** When the variable cost per token
is below the baseline cost per token, speculation improves throughput iff the
number of emitted tokens per cycle exceeds the fixed-to-margin cost ratio
`fixedCost / (baseline - variableCost)`. -/
theorem cycle_improves_iff_tokens_gt_cost_ratio
    (fixedCost variableCost baseline : ℝ) (tokens : ℕ)
    (htokens : 0 < (tokens : ℝ)) (hgap : variableCost < baseline) :
    cycleCostPerToken fixedCost variableCost tokens < baseline ↔
      fixedCost / (baseline - variableCost) < (tokens : ℝ) := by
  rw [cycle_improves_iff fixedCost variableCost baseline tokens htokens]
  have hden : 0 < baseline - variableCost := sub_pos.mpr hgap
  rw [div_lt_iff₀ hden, mul_sub]
  constructor <;> intro h <;> linarith

/-- **No speedup without a positive margin.** If the variable token cost is at
least the sequential baseline cost and the fixed cycle cost is nonnegative, the
speculative cycle cannot improve throughput at any positive token count. -/
theorem no_improvement_if_variable_ge_baseline
    (fixedCost variableCost baseline : ℝ) (tokens : ℕ)
    (htokens : 0 < (tokens : ℝ)) (hfixed : 0 ≤ fixedCost)
    (hcost : baseline ≤ variableCost) :
    baseline ≤ cycleCostPerToken fixedCost variableCost tokens := by
  rw [cycle_cost_per_token_eq fixedCost variableCost tokens
    (Nat.ne_of_gt (by exact_mod_cast htokens : 0 < tokens))]
  have hdiv : 0 ≤ fixedCost / (tokens : ℝ) := div_nonneg hfixed htokens.le
  linarith

/-- **Exact total-time identity across cycles.** Total time equals the sum of
fixed costs plus the variable cost times the total number of emitted tokens. -/
theorem total_time_eq_fixed_plus_variable
    (fixedCost variableCost : ℝ) (cycles : ℕ) (tokens : ℕ → ℕ) :
    totalTime fixedCost variableCost cycles tokens =
      (cycles : ℝ) * fixedCost +
        variableCost * (totalTokens cycles tokens : ℝ) := by
  have hcast : (totalTokens cycles tokens : ℝ) =
      ∑ i ∈ range cycles, (tokens i : ℝ) := by
    simp [totalTokens]
  unfold totalTime cycleCost
  rw [hcast, Finset.sum_add_distrib, Finset.mul_sum]
  congr 1
  simp [Finset.card_range, nsmul_eq_mul, mul_comm]

/-- **Average time per emitted token over multiple cycles.** Dividing total time
by total emitted tokens gives the variable token cost plus the total fixed cost
amortized across all emitted tokens. -/
theorem average_time_eq_variable_plus_fixed_over_tokens
    (fixedCost variableCost : ℝ) (cycles : ℕ) (tokens : ℕ → ℕ)
    (htotal : 0 < totalTokens cycles tokens) :
    totalTime fixedCost variableCost cycles tokens /
        (totalTokens cycles tokens : ℝ) =
      variableCost +
        ((cycles : ℝ) * fixedCost) / (totalTokens cycles tokens : ℝ) := by
  rw [total_time_eq_fixed_plus_variable]
  have ht : (totalTokens cycles tokens : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr (Nat.ne_of_gt htotal)
  field_simp [ht]
  ring

/-- Uniform-cycle special case: `cycles` identical cycles each emitting `n > 0`
tokens have the same average per-token cost `variableCost + fixedCost / n`. -/
theorem uniform_cycle_average_eq (fixedCost variableCost : ℝ) (cycles n : ℕ)
    (hcycles : cycles ≠ 0) (hn : n ≠ 0) :
    (cycles : ℝ) * cycleCost fixedCost variableCost n /
        ((cycles * n : ℕ) : ℝ) =
      variableCost + fixedCost / (n : ℝ) := by
  have hcast : ((cycles * n : ℕ) : ℝ) = (cycles : ℝ) * (n : ℝ) := by
    push_cast
    rfl
  have hcyclesR : (cycles : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hcycles
  have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  rw [hcast]
  unfold cycleCost
  field_simp [hcyclesR, hnR]
  ring

end Amortization

section UniqueExperts

variable {Expert : Type*} [DecidableEq Expert]

/-- Number of distinct experts selected by the six token routes of a T = 6
verify block. -/
def uniqueExpertCount (route : Fin 6 → Expert) : ℕ :=
  (Finset.univ.image route).card

/-- Cost of a six-slot expert block when each unique expert's weights load once
(`perExpert`) and every slot pays its activation cost (`perSlot`). -/
noncomputable def sharedExpertBlockCost (perExpert perSlot : ℝ)
    (route : Fin 6 → Expert) : ℝ :=
  perExpert * (uniqueExpertCount route : ℝ) + perSlot * 6

/-- The number of unique experts in a six-slot block is at most six. -/
theorem unique_expert_count_le_six (route : Fin 6 → Expert) :
    uniqueExpertCount route ≤ 6 := by
  unfold uniqueExpertCount
  simpa using Finset.card_image_le (s := (Finset.univ : Finset (Fin 6))) (f := route)

/-- A six-slot block routes to at least one unique expert. -/
theorem unique_expert_count_pos (route : Fin 6 → Expert) :
    1 ≤ uniqueExpertCount route := by
  unfold uniqueExpertCount
  have hmem : route 0 ∈ (Finset.univ : Finset (Fin 6)).image route := by
    exact Finset.mem_image.mpr ⟨0, Finset.mem_univ 0, rfl⟩
  have hpos : 0 < ((Finset.univ : Finset (Fin 6)).image route).card :=
    Finset.card_pos.mpr ⟨route 0, hmem⟩
  omega

/-- One-to-six bound on unique expert loads for a T = 6 block. -/
theorem unique_expert_count_bounds (route : Fin 6 → Expert) :
    1 ≤ uniqueExpertCount route ∧ uniqueExpertCount route ≤ 6 :=
  ⟨unique_expert_count_pos route, unique_expert_count_le_six route⟩

/-- The unique-expert ratio of a six-slot block is at most one. -/
theorem unique_expert_sharing_ratio_le_one (route : Fin 6 → Expert) :
    (uniqueExpertCount route : ℝ) / 6 ≤ 1 := by
  rw [div_le_one (by norm_num : (0 : ℝ) < 6)]
  exact_mod_cast unique_expert_count_le_six route

/-- The per-unique-expert reuse factor of a six-slot block is at least one. -/
theorem unique_expert_reuse_factor_ge_one (route : Fin 6 → Expert) :
    1 ≤ (6 : ℝ) / (uniqueExpertCount route : ℝ) := by
  have hposNat : 0 < uniqueExpertCount route :=
    Nat.lt_of_lt_of_le (by omega : 0 < 1) (unique_expert_count_pos route)
  have hpos : (0 : ℝ) < (uniqueExpertCount route : ℝ) := by
    exact_mod_cast hposNat
  have hle : (uniqueExpertCount route : ℝ) ≤ 6 := by
    exact_mod_cast unique_expert_count_le_six route
  rw [le_div_iff₀ hpos]
  simpa using hle

/-- Exact cost decomposition: shared expert loading equals the naive six-slot
cost minus the weight-load savings from reusing duplicate experts. -/
theorem shared_expert_cost_eq_naive_sub_savings (perExpert perSlot : ℝ)
    (route : Fin 6 → Expert) :
    sharedExpertBlockCost perExpert perSlot route =
      6 * (perExpert + perSlot) -
        (6 - (uniqueExpertCount route : ℝ)) * perExpert := by
  unfold sharedExpertBlockCost
  ring

/-- With nonnegative unique-expert weight cost, duplicate-sharing savings are
nonnegative and at most five expert loads. -/
theorem shared_expert_savings_bounds (perExpert : ℝ) (route : Fin 6 → Expert)
    (hperExpert : 0 ≤ perExpert) :
    0 ≤ (6 - (uniqueExpertCount route : ℝ)) * perExpert ∧
      (6 - (uniqueExpertCount route : ℝ)) * perExpert ≤ 5 * perExpert := by
  have hle : (uniqueExpertCount route : ℝ) ≤ 6 := by
    exact_mod_cast unique_expert_count_le_six route
  have hpos : (1 : ℝ) ≤ uniqueExpertCount route := by
    exact_mod_cast unique_expert_count_pos route
  constructor <;> nlinarith

end UniqueExperts

end STCQuant.DSparkBlockVerify
