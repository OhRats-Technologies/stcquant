import STCQuant.DecodeFusion
import STCQuant.ParallelRollout

/-!
MTP self-speculation: exact greedy verification, expected tokens, the speedup
condition, and recurrent-state rollback.

`ParallelRollout.rollout` is the generic sequential transition fold; the
rollback proof specializes it to gated-delta-rule states built from
`DecodeFusion.deltaStep`. `PredictiveExecution` concerns moving a predicted
value through attention, not draft verification; the verification argument here
is independent of how the draft was produced.
-/
namespace STCQuant.MTPSpec

section GreedyVerification

variable {Token State : Type*} [DecidableEq Token]

/-- Greedy draft-then-verify. The draft proposes a list of tokens. At each
position the target's greedy token is computed; a matching draft token is
accepted and the target state advances, the first mismatch emits the target
token and stops, and an exhausted draft emits one bonus target token. -/
def verify (target : State → Token) (advance : State → Token → State) :
    List Token → State → List Token × State
  | [], s => ([target s], advance s (target s))
  | d :: ds, s =>
      let t := target s
      if d = t then
        let r := verify target advance ds (advance s t)
        (t :: r.1, r.2)
      else
        ([t], advance s t)

/-- Target greedy state after `n` greedy steps from `s`. -/
def greedyState (target : State → Token) (advance : State → Token → State)
    (s : State) : ℕ → State
  | 0 => s
  | n + 1 => greedyState target advance (advance s (target s)) n

/-- First `n` tokens of the deterministic target greedy continuation. -/
def greedyTake (target : State → Token) (advance : State → Token → State)
    (s : State) : ℕ → List Token
  | 0 => []
  | n + 1 => target s :: greedyTake target advance (advance s (target s)) n

omit [DecidableEq Token] in
/-- Folding the target advance over its own greedy prefix gives the greedy
state at the prefix length. -/
theorem fold_greedyTake (target : State → Token) (advance : State → Token → State)
    (s : State) (n : ℕ) :
    (greedyTake target advance s n).foldl advance s = greedyState target advance s n := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    simp only [greedyTake, List.foldl_cons, greedyState]
    exact ih (advance s (target s))

omit [DecidableEq Token] in
/-- Greedy prefixes concatenate when the state is advanced by the preceding
prefix. -/
theorem greedyTake_append (target : State → Token) (advance : State → Token → State)
    (s : State) (m n : ℕ) :
    greedyTake target advance s (m + n) =
      greedyTake target advance s m ++
        greedyTake target advance (greedyState target advance s m) n := by
  induction m generalizing s with
  | zero => simp only [Nat.zero_add, greedyTake, greedyState, List.nil_append]
  | succ m ih =>
    simp only [Nat.succ_add, greedyTake, List.cons_append, greedyState]
    rw [ih (advance s (target s))]

omit [DecidableEq Token] in
/-- Advancing `m + n` greedy steps is the same as advancing `n` steps from the
state after `m`. -/
theorem greedyState_add (target : State → Token) (advance : State → Token → State)
    (s : State) (m n : ℕ) :
    greedyState target advance s (m + n) =
      greedyState target advance (greedyState target advance s m) n := by
  induction m generalizing s with
  | zero => simp [greedyState]
  | succ m ih =>
    simp only [Nat.succ_add, greedyState]
    exact ih (advance s (target s))

/-- Core verification invariant: for any draft list, the emitted tokens are a
prefix of the target greedy continuation, the final state is exactly the target
state after that prefix, and at least one token is emitted. -/
theorem verify_spec (target : State → Token) (advance : State → Token → State)
    (ds : List Token) (s : State) :
    let r := verify target advance ds s
    r.1 = greedyTake target advance s r.1.length ∧
      r.2 = r.1.foldl advance s ∧
      1 ≤ r.1.length ∧ r.1.length ≤ ds.length + 1 := by
  induction ds generalizing s with
  | nil =>
    simp [verify, greedyTake]
  | cons d ds ih =>
    simp only [verify]
    by_cases h : d = target s
    · simp only [h, ite_true]
      have hih := ih (advance s (target s))
      simp only at hih
      obtain ⟨hpref, hstate, hlow, hhigh⟩ := hih
      refine ⟨?_, ?_, ?_, ?_⟩
      · change target s :: (verify target advance ds (advance s (target s))).1 =
          greedyTake target advance s ((verify target advance ds (advance s (target s))).1.length + 1)
        rw [greedyTake, ← hpref]
      · simp only [List.foldl_cons]
        rw [hstate]
      · simp only [List.length_cons]
        omega
      · simp only [List.length_cons, List.length_cons]
        omega
    · simp only [h, ite_false]
      refine ⟨rfl, rfl, ?_, ?_⟩
      · simp
      · simp

/-- Any single verify step emits a nonempty greedy prefix of the target and
leaves the target in the matching state. -/
theorem verify_matches_greedy (target : State → Token) (advance : State → Token → State)
    (draft : List Token) (s : State) :
    let r := verify target advance draft s
    r.1 = greedyTake target advance s r.1.length ∧
      r.2 = greedyState target advance s r.1.length ∧
      1 ≤ r.1.length := by
  have h := verify_spec target advance draft s
  simp only at h
  obtain ⟨hpref, hstate, hlow, _⟩ := h
  refine ⟨hpref, ?_, hlow⟩
  rw [hstate]
  conv_lhs => rw [hpref]
  exact fold_greedyTake target advance s (verify target advance draft s).1.length

/-- Repeated draft-then-verify cycles with an arbitrary draft policy. -/
def verifyCycles (target : State → Token) (advance : State → Token → State)
    (draft : State → List Token) : State → ℕ → List Token × State
  | s, 0 => ([], s)
  | s, n + 1 =>
      let r := verify target advance (draft s) s
      let rest := verifyCycles target advance draft r.2 n
      (r.1 ++ rest.1, rest.2)

omit [DecidableEq Token] in
/-- Merging two consecutive verified greedy prefixes. -/
theorem merge_prefix (target : State → Token) (advance : State → Token → State)
    (s : State) (out1 out2 : List Token) (r2 : State)
    (h1 : out1 = greedyTake target advance s out1.length)
    (h2 : r2 = out1.foldl advance s)
    (h3 : out2 = greedyTake target advance r2 out2.length) :
    out1 ++ out2 = greedyTake target advance s (out1.length + out2.length) := by
  have hfold : r2 = greedyState target advance s out1.length := by
    rw [h2]
    conv_lhs => rw [h1]
    exact fold_greedyTake target advance s out1.length
  rw [greedyTake_append]
  conv_lhs => rw [h1]
  conv_lhs =>
    enter [2]
    rw [h3, hfold]

/-- **Greedy exactness.** For any draft policy and any number of verify cycles,
the concatenated emissions are exactly the corresponding prefix of the target
model's greedy sequence, and the final target state matches that prefix. -/
theorem greedy_exact_any_draft (target : State → Token) (advance : State → Token → State)
    (draft : State → List Token) (s : State) (cycles : ℕ) :
    let r := verifyCycles target advance draft s cycles
    r.1 = greedyTake target advance s r.1.length ∧
      r.2 = greedyState target advance s r.1.length := by
  induction cycles generalizing s with
  | zero =>
    simp [verifyCycles, greedyTake, greedyState]
  | succ n ih =>
    set r := verify target advance (draft s) s
    set rest := verifyCycles target advance draft r.2 n
    change r.1 ++ rest.1 = greedyTake target advance s (r.1 ++ rest.1).length ∧
      rest.2 = greedyState target advance s (r.1 ++ rest.1).length
    have hv : r.1 = greedyTake target advance s r.1.length ∧
        r.2 = r.1.foldl advance s ∧
        1 ≤ r.1.length ∧ r.1.length ≤ (draft s).length + 1 := by
      simpa [r] using verify_spec target advance (draft s) s
    obtain ⟨hpref1, hstate1, _, _⟩ := hv
    have hfoldr : r.2 = greedyState target advance s r.1.length := by
      rw [hstate1]
      conv_lhs => rw [hpref1]
      exact fold_greedyTake target advance s r.1.length
    have hrest : rest.1 = greedyTake target advance r.2 rest.1.length ∧
        rest.2 = greedyState target advance r.2 rest.1.length := by
      simpa [rest] using ih r.2
    obtain ⟨hpref2, hstate2⟩ := hrest
    constructor
    · rw [List.length_append]
      exact merge_prefix target advance s r.1 rest.1 r.2 hpref1 hstate1 hpref2
    · rw [List.length_append, hstate2, hfoldr]
      exact (greedyState_add target advance s r.1.length rest.1.length).symm

end GreedyVerification

section ExpectedTokens

/-- Expected tokens per verify step for chained conditional acceptance
probabilities `a₁, …, a_k`. With no draft (`[]`) the target still emits one
bonus token. With first probability `a` and remaining chain `as`, the step emits
one token for certain, plus another only when the first draft is accepted. -/
def chainExpected : List ℝ → ℝ
  | [] => 1
  | a :: as => 1 + a * chainExpected as

/-- Sum of all prefix products of a list: `a₁ + a₁a₂ + … + a₁⋯a_k`. -/
def sumPrefixProducts : List ℝ → ℝ
  | [] => 0
  | a :: as => a + a * sumPrefixProducts as

/-- Closed form of `chainExpected`: `E = 1 + ∑_{j=1}^k ∏_{i≤j} a_i`. -/
theorem chain_expected_eq_sum_prefix (a : List ℝ) :
    chainExpected a = 1 + sumPrefixProducts a := by
  induction a with
  | nil => simp [chainExpected, sumPrefixProducts]
  | cons x xs ih =>
    simp only [chainExpected, sumPrefixProducts]
    rw [ih]
    ring

/-- Expected tokens are at least one when the acceptance probabilities are
nonnegative. -/
theorem one_le_chain_expected (a : List ℝ) (ha0 : ∀ x ∈ a, 0 ≤ x) :
    1 ≤ chainExpected a := by
  induction a with
  | nil => simp [chainExpected]
  | cons x xs ih =>
    have hx : 0 ≤ x := ha0 x (by simp)
    have hxs : ∀ y ∈ xs, 0 ≤ y := fun y hy => ha0 y (by simp [hy])
    have h1 : 1 ≤ chainExpected xs := ih hxs
    have hE : 0 ≤ chainExpected xs := by linarith
    simp only [chainExpected]
    nlinarith [mul_nonneg hx hE]

/-- **i.i.d. special case.** With every position having acceptance `a`, the
expected tokens are the geometric sum `1 + a + ⋯ + a^k`. -/
theorem chain_expected_iid (a : ℝ) (k : ℕ) :
    chainExpected (List.replicate k a) =
      ∑ j ∈ Finset.range (k + 1), a ^ j := by
  induction k with
  | zero => simp [chainExpected]
  | succ k ih =>
    rw [List.replicate_succ, chainExpected, ih]
    conv_rhs => rw [Finset.sum_range_succ']
    rw [Finset.mul_sum]
    simp only [pow_zero]
    rw [add_comm]
    congr 1
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [pow_succ]
    ring

/-- Geometric closed form `(1 - a^(k+1))/(1 - a)` for `a ≠ 1`. -/
theorem chain_expected_iid_eq (a : ℝ) (ha : a ≠ 1) (k : ℕ) :
    chainExpected (List.replicate k a) = (1 - a ^ (k + 1)) / (1 - a) := by
  rw [chain_expected_iid]
  have h1 : (1 - a) ≠ 0 := sub_ne_zero.mpr (Ne.symm ha)
  have hgeom : ∀ n : ℕ, ∑ j ∈ Finset.range n, a ^ j = (1 - a ^ n) / (1 - a) := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, ih, pow_succ]
      field_simp [h1]
      ring
  exact hgeom (k + 1)

/-- At `a = 1`, every draft is accepted and `E = k + 1`. -/
theorem chain_expected_iid_one (k : ℕ) :
    chainExpected (List.replicate k (1 : ℝ)) = (k : ℝ) + 1 := by
  rw [chain_expected_iid]
  simp

end ExpectedTokens

section Speedup

noncomputable section

/-- Effective milliseconds per emitted token for a speculative cycle. -/
def specMsPerToken (tDraft tVerify expected : ℝ) : ℝ :=
  (tDraft + tVerify) / expected

/-- **Speedup condition.** With positive expected tokens `E`, draft cost
`t_draft(k)` and verify cost `t_verify(k+1)`, speculation beats the baseline
`t₁` milliseconds per token exactly when
`E(k) * t₁ > t_draft(k) + t_verify(k+1)`. -/
theorem spec_wins_iff (expected t1 tDraft tVerify : ℝ) (hE : 0 < expected) :
    specMsPerToken tDraft tVerify expected < t1 ↔
      expected * t1 > tDraft + tVerify := by
  unfold specMsPerToken
  rw [div_lt_iff₀ hE]
  constructor <;> intro h <;> linarith

/-- Contrapositive form: speculation loses or ties when the cycle cost is at
least `E t₁`. -/
theorem spec_not_wins_iff (expected t1 tDraft tVerify : ℝ) (hE : 0 < expected) :
    t1 ≤ specMsPerToken tDraft tVerify expected ↔
      tDraft + tVerify ≥ expected * t1 := by
  rw [← not_lt, spec_wins_iff expected t1 tDraft tVerify hE]
  constructor <;> intro h <;> linarith

/-- The multiplicative gain in decode rate over the baseline when
speculation wins. -/
def specGain (t1 tDraft tVerify expected : ℝ) : ℝ :=
  t1 / specMsPerToken tDraft tVerify expected

theorem spec_gain_gt_one_iff (expected t1 tDraft tVerify : ℝ)
    (hE : 0 < expected) (hpos : tDraft + tVerify > 0) :
    specGain t1 tDraft tVerify expected > 1 ↔
      expected * t1 > tDraft + tVerify := by
  unfold specGain specMsPerToken
  have hm : 0 < (tDraft + tVerify) / expected := div_pos hpos hE
  rw [gt_iff_lt, lt_div_iff₀ hm]
  simp only [one_mul]
  rw [div_lt_iff₀ hE]
  constructor <;> intro h <;> linarith

end

end Speedup

section Rollback

open STCQuant.DecodeFusion

variable {Kd Vd : Type*} [Fintype Kd]

/-- One gated delta-rule update as a state transition. -/
def deltaApply (a β : ℝ) (k : Kd → ℝ) (v : Vd → ℝ) :
    (Kd → Vd → ℝ) → (Kd → Vd → ℝ) :=
  fun S => deltaStep a β k v S

/-- Sequential rollout of a list of delta-rule updates. This is
`ParallelRollout.rollout` in transition form. -/
def deltaRun (S : Kd → Vd → ℝ)
    (steps : List (ℝ × ℝ × (Kd → ℝ) × (Vd → ℝ))) : Kd → Vd → ℝ :=
  steps.foldl (fun S p => deltaApply p.1 p.2.1 p.2.2.1 p.2.2.2 S) S

theorem deltaRun_eq_rollout (S : Kd → Vd → ℝ)
    (steps : List (ℝ × ℝ × (Kd → ℝ) × (Vd → ℝ))) :
    deltaRun S steps =
      STCQuant.ParallelRollout.rollout S
        (steps.map (fun p => deltaApply p.1 p.2.1 p.2.2.1 p.2.2.2)) := by
  induction steps generalizing S with
  | nil => rfl
  | cons p ps ih =>
    simp only [deltaRun, List.foldl_cons, List.map_cons, STCQuant.ParallelRollout.rollout]
    exact ih (deltaApply p.1 p.2.1 p.2.2.1 p.2.2.2 S)

/-- Rollouts compose over concatenated step lists. -/
theorem deltaRun_append (S : Kd → Vd → ℝ)
    (l₁ l₂ : List (ℝ × ℝ × (Kd → ℝ) × (Vd → ℝ))) :
    deltaRun S (l₁ ++ l₂) = deltaRun (deltaRun S l₁) l₂ := by
  rw [deltaRun_eq_rollout, deltaRun_eq_rollout, deltaRun_eq_rollout,
    List.map_append, STCQuant.ParallelRollout.rollout_append]

/-- **Rollback correctness for a recurrent delta-rule state.** Suppose
verification speculatively applied `accepted` followed by rejected updates.
Restoring the snapshot saved after the last accepted token discards the rejected
suffix completely: any continuation `rest` from the restored snapshot reproduces
the sequential state over `accepted ++ rest`. -/
theorem delta_rollback_continuation (S : Kd → Vd → ℝ)
    (accepted rest : List (ℝ × ℝ × (Kd → ℝ) × (Vd → ℝ))) :
    deltaRun (deltaRun S accepted) rest = deltaRun S (accepted ++ rest) := by
  rw [deltaRun_append]

/-- One next-token update after restoring the snapshot equals the sequential
state over `accepted` plus that next step. -/
theorem delta_rollback_step (S : Kd → Vd → ℝ)
    (accepted : List (ℝ × ℝ × (Kd → ℝ) × (Vd → ℝ)))
    (a β : ℝ) (k : Kd → ℝ) (v : Vd → ℝ) :
    deltaApply a β k v (deltaRun S accepted) =
      deltaRun S (accepted ++ [(a, β, k, v)]) := by
  simp [deltaRun, deltaApply, List.foldl_append, List.foldl_cons]

/-- Readout after rollback plus any continuation equals the sequential readout:
the restored state has no residue from rejected speculative steps. -/
theorem delta_rollback_readout (S : Kd → Vd → ℝ)
    (accepted rest : List (ℝ × ℝ × (Kd → ℝ) × (Vd → ℝ)))
    (a β : ℝ) (k q : Kd → ℝ) (v : Vd → ℝ) (j : Vd) :
    deltaOut a β k q v (deltaRun (deltaRun S accepted) rest) j =
      deltaOut a β k q v (deltaRun S (accepted ++ rest)) j := by
  rw [delta_rollback_continuation]

/-- Every value column of the rolled-back state equals the sequential state's
matching column. -/
theorem delta_rollback_column (S : Kd → Vd → ℝ)
    (accepted rest : List (ℝ × ℝ × (Kd → ℝ) × (Vd → ℝ)))
    (j : Vd) :
    (fun i => deltaRun (deltaRun S accepted) rest i j) =
      (fun i => deltaRun S (accepted ++ rest) i j) := by
  rw [delta_rollback_continuation]

end Rollback

end STCQuant.MTPSpec
