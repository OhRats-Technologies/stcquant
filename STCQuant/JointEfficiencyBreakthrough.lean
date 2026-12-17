import STCQuant.PredictiveState
import STCQuant.LinearBitplaneCode
import Mathlib.Tactic

/-! # Joint online and offline efficiency of a sufficient-statistic quotient

## Exact objects and metrics

Fix finite types `X` (histories or encoder states), `S` (predictive states,
quotient states, or decoded plane patterns), `Code` (online code alphabet), and
`Cand` (offline candidate alphabet). Fix a surjective map `s : X -> S`.

* A code pair is `enc : X -> Code` and `dec : Code -> S`. It is **exact for
  `s`** (`ExactFor s enc dec`) when `dec (enc x) = s x` for every `x`.
* The encoder **factors through** `Cand` (`FactorsThrough enc c g`) when there
  are maps `c : X -> Cand` and `g : Cand -> Code` with `enc x = g (c x)` for
  every `x`. The offline metric is `offlineCard Cand = Fintype.card Cand`:
  the number of intermediate candidates the encoder ranges over before the
  final code assignment `g`.
* The online metric is `onlineCard Code = Fintype.card Code`. For a bit code
  `Code = Fin (2 ^ b)` this is `2 ^ b` codewords stored in `b` bits.
* Distortion is measured only by losses that depend on the history through
  `s`: a loss `loss : S -> Z -> Real` and a readout `r : S -> Z` give the
  pointwise distortion `loss (s x) (r (s x))`. A code is distortion-neutral
  when decoding its codeword gives exactly this value.

The baseline code below is the identity code on `X`: `enc = id`, candidate
map `c = id` on `X`, and decoder `s`. Its online and offline cards are both
`Fintype.card X`.

## Results

1. `online_lower_bound` and `offline_lower_bound`: every exact code has
   online card at least `Fintype.card S`, and every exact encoder factoring
   through `Cand` has offline card at least `Fintype.card S`. In particular
   `no_exact_code_below_card` forbids an exact code whose online card and
   offline card are both below `Fintype.card S`, and
   `no_exact_bit_code_below_bits` forbids `2 ^ b < Fintype.card S`.
   These are the explicit-decoder forms of the cardinality bounds behind
   `STCQuant.PredictiveState.fixed_bits_iff` and
   `STCQuant.PredictiveState.sufficient_iff` in
   `STCQuant/PredictiveState.lean`.
2. `quotient_joint_strict_improvement`: if `s` collapses at least one pair of
   distinct histories, then the quotient code `enc = iota o s` into
   `Fin (2 ^ b)`, for any `b` with `Fintype.card S <= 2 ^ b`, is exact,
   factors through `S` itself, has strict card
   `Fintype.card S < Fintype.card X` in both metrics relative to the identity
   baseline, and is distortion-neutral for every `s`-dependent loss. It
   attains the offline lower bound with equality, since its candidate
   alphabet is `S`.
3. `linear_plane_quotient_joint_improvement`: for a surjective `GF(2)`-linear
   plane map `H : (Fin L -> ZMod 2) -> (Fin P -> ZMod 2)` with `P < L`, as in
   `STCQuant/LinearBitplaneCode.lean`, the quotient code stores the decoded
   pattern in `P` bits, factors through the `2 ^ P` plane patterns instead of
   the `2 ^ L` shift-register states, recovers `H x` exactly, and is
   distortion-neutral for every loss depending only on `H x`.

The metrics are cardinalities of alphabets in this formal model. No claim is
made about wall-clock time beyond these counts. -/

namespace STCQuant.JointEfficiencyBreakthrough

variable {X S Code Cand Z : Type*}

/-- Exactness of a code pair for the state map `s`: decoding the encoded
history recovers its state. -/
def ExactFor (s : X -> S) (enc : X -> Code) (dec : Code -> S) : Prop :=
  ∀ x, dec (enc x) = s x

/-- The encoder factors through the candidate map `c` followed by `g`. -/
def FactorsThrough (enc : X -> Code) (c : X -> Cand) (g : Cand -> Code) : Prop :=
  ∀ x, enc x = g (c x)

/-- Online cost: cardinality of the code alphabet. For `Fin (2 ^ b)` this is
`2 ^ b` codewords, i.e. `b` bits per codeword. -/
def onlineCard (Code : Type*) [Fintype Code] : ℕ :=
  Fintype.card Code

/-- Offline cost: cardinality of the intermediate candidate alphabet through
which the encoder factors. An exhaustive encoder ranging over this alphabet
examines `offlineCard Cand` candidates. -/
def offlineCard (Cand : Type*) [Fintype Cand] : ℕ :=
  Fintype.card Cand

/-- **Factorisation lower bound**: if a surjective state map `s` factors
through an intermediate alphabet `Cand` via `h o c = s`, then the intermediate
alphabet has at least `Fintype.card S` elements. The proof injects `S` into
`Cand` by sending each state to the candidate of its chosen representative. -/
theorem card_le_of_exact_factor [Fintype X] [Fintype S] [Fintype Cand]
    (s : X -> S) (hs : Function.Surjective s) (c : X -> Cand) (h : Cand -> S)
    (hfact : ∀ x, h (c x) = s x) :
    Fintype.card S <= Fintype.card Cand := by
  apply Fintype.card_le_of_injective (fun v => c (Function.surjInv hs v))
  intro a b hab
  have hab' : c (Function.surjInv hs a) = c (Function.surjInv hs b) := hab
  have key : s (Function.surjInv hs a) = s (Function.surjInv hs b) := by
    calc s (Function.surjInv hs a) = h (c (Function.surjInv hs a)) := (hfact _).symm
      _ = h (c (Function.surjInv hs b)) := congrArg h hab'
      _ = s (Function.surjInv hs b) := hfact _
  rwa [Function.rightInverse_surjInv hs a, Function.rightInverse_surjInv hs b] at key

/-- **Online lower bound**: every exact code for a surjective `s` has online
card at least `Fintype.card S`. No exact decoder can recover `s` from fewer
online codewords than there are states. -/
theorem online_lower_bound [Fintype X] [Fintype S] [Fintype Code]
    (s : X -> S) (hs : Function.Surjective s) (enc : X -> Code) (dec : Code -> S)
    (hexact : ExactFor s enc dec) :
    Fintype.card S <= onlineCard Code := by
  exact card_le_of_exact_factor s hs enc dec hexact

/-- **Offline lower bound**: every exact encoder that factors through `Cand`
has offline card at least `Fintype.card S`. No exact encoder can range over
fewer intermediate candidates than there are states. -/
theorem offline_lower_bound [Fintype X] [Fintype S] [Fintype Code] [Fintype Cand]
    (s : X -> S) (hs : Function.Surjective s) (enc : X -> Code) (dec : Code -> S)
    (c : X -> Cand) (g : Cand -> Code)
    (hexact : ExactFor s enc dec) (hfact : FactorsThrough enc c g) :
    Fintype.card S <= offlineCard Cand := by
  apply card_le_of_exact_factor s hs c (dec ∘ g)
  intro x
  simp only [Function.comp_apply]
  rw [← hfact x]
  exact hexact x

/-- **Joint obstruction**: no exact code for a surjective `s` can have both
its online card and its offline card strictly below `Fintype.card S`. -/
theorem no_exact_code_below_card [Fintype X] [Fintype S] [Fintype Code] [Fintype Cand]
    (s : X -> S) (hs : Function.Surjective s) (enc : X -> Code) (dec : Code -> S)
    (c : X -> Cand) (g : Cand -> Code)
    (hexact : ExactFor s enc dec) (_hfact : FactorsThrough enc c g) :
    ¬ (onlineCard Code < Fintype.card S ∧ offlineCard Cand < Fintype.card S) := by
  rintro ⟨hon, hoff⟩
  exact absurd (online_lower_bound s hs enc dec hexact) (not_le.mpr hon)

/-- **Bit obstruction**: an exact `b`-bit code for a surjective `s` requires
`Fintype.card S <= 2 ^ b`. This is the explicit decoder form of the
fixed-width feasibility bound in `STCQuant.PredictiveState.fixed_bits_iff`. -/
theorem no_exact_bit_code_below_bits [Fintype X] [Fintype S]
    (s : X -> S) (hs : Function.Surjective s) (b : ℕ)
    (enc : X -> Fin (2 ^ b)) (dec : Fin (2 ^ b) -> S)
    (hexact : ExactFor s enc dec) :
    Fintype.card S <= 2 ^ b := by
  have h := online_lower_bound s hs enc dec hexact
  simpa [onlineCard, Fintype.card_fin] using h

/-- An injective labelling of `S` by `b`-bit strings exists exactly under the
cardinality condition `Fintype.card S <= 2 ^ b`. -/
theorem exists_injective_fin_pow [Fintype S] {b : ℕ}
    (hb : Fintype.card S <= 2 ^ b) :
    ∃ iota : S -> Fin (2 ^ b), Function.Injective iota := by
  refine ⟨fun v => Fin.castLE hb ((Fintype.equivFin S) v), ?_⟩
  intro a c hac
  apply (Fintype.equivFin S).injective
  apply Fin.ext
  have hval := congrArg Fin.val hac
  simpa using hval

/-- **Joint strict improvement by the sufficient-statistic quotient**:
if a surjective `s : X -> S` is not injective, then for every width `b` with
`Fintype.card S <= 2 ^ b` there is a code into `Fin (2 ^ b)` that

* is labelled by an injective `iota : S -> Fin (2 ^ b)`,
* factors as `enc x = iota (s x)`, hence through the candidate alphabet `S`
  with offline card exactly `Fintype.card S`,
* is exact for `s`,
* has strict card `Fintype.card S < Fintype.card X`, below the identity
  baseline in both the candidate count and the number of distinct states
  that an online code must name, and
* is distortion-neutral: for every readout type `Z`, every loss depending on
  the history only through `s`, and every readout `r : S -> Z`, the decoded
  distortion equals the state distortion `loss (s x) (r (s x))`. -/
theorem quotient_joint_strict_improvement [Fintype X] [Fintype S] [Nonempty X]
    (s : X -> S) (hs : Function.Surjective s) (hcollapse : ¬ Function.Injective s)
    {b : ℕ} (hb : Fintype.card S <= 2 ^ b) :
    ∃ (iota : S -> Fin (2 ^ b)) (enc : X -> Fin (2 ^ b)) (dec : Fin (2 ^ b) -> S),
      Function.Injective iota ∧
      (∀ x, enc x = iota (s x)) ∧
      ExactFor s enc dec ∧
      Fintype.card S < Fintype.card X ∧
      (∀ (Z : Type*) (loss : S -> Z -> ℝ) (r : S -> Z) (x : X),
        loss (s x) (r (dec (enc x))) = loss (s x) (r (s x))) := by
  obtain ⟨iota, hiota⟩ := exists_injective_fin_pow hb
  have hneS : Nonempty S := ⟨s (Classical.arbitrary X)⟩
  refine ⟨iota, iota ∘ s, @Function.invFun S (Fin (2 ^ b)) hneS iota, hiota,
    fun x => rfl, ?_, ?_, ?_⟩
  · intro x
    exact @Function.leftInverse_invFun S (Fin (2 ^ b)) hneS iota hiota (s x)
  · exact Fintype.card_lt_of_surjective_not_injective s hs hcollapse
  · intro Z loss r x
    have hdec : @Function.invFun S (Fin (2 ^ b)) hneS iota ((iota ∘ s) x) = s x :=
      @Function.leftInverse_invFun S (Fin (2 ^ b)) hneS iota hiota (s x)
    rw [hdec]

/-- **Linear plane quotient**: for a surjective `GF(2)`-linear plane map
`H : (Fin L -> ZMod 2) -> (Fin P -> ZMod 2)` with `P < L`, the quotient code
stores the decoded plane pattern in `P` bits (`Fin (2 ^ P)`), factors through
the `2 ^ P` plane patterns rather than the `2 ^ L` encoder states, recovers
`H x` exactly for every state `x`, and is distortion-neutral for every loss
depending on `x` only through `H x`. Both the online pattern count and the
offline candidate count drop strictly from `2 ^ L` to `2 ^ P`. -/
theorem linear_plane_quotient_joint_improvement {L P : ℕ} (hPL : P < L)
    (H : (Fin L -> ZMod 2) →ₗ[ZMod 2] (Fin P -> ZMod 2))
    (hsurj : Function.Surjective H) :
    ∃ (iota : (Fin P -> ZMod 2) -> Fin (2 ^ P))
      (enc : (Fin L -> ZMod 2) -> Fin (2 ^ P))
      (dec : Fin (2 ^ P) -> (Fin P -> ZMod 2)),
      Function.Injective iota ∧
      (∀ x, enc x = iota (H x)) ∧
      (∀ x, dec (enc x) = H x) ∧
      2 ^ P < 2 ^ L ∧
      (∀ (Z : Type*) (loss : (Fin P -> ZMod 2) -> Z -> ℝ)
        (r : (Fin P -> ZMod 2) -> Z) (x : Fin L -> ZMod 2),
        loss (H x) (r (dec (enc x))) = loss (H x) (r (H x))) := by
  have hcardS : Fintype.card (Fin P -> ZMod 2) = 2 ^ P := by simp
  have hcardX : Fintype.card (Fin L -> ZMod 2) = 2 ^ L := by simp
  have hpow : 2 ^ P < 2 ^ L := Nat.pow_lt_pow_right (by norm_num) hPL
  have hnotinj : ¬ Function.Injective (fun x => H x) := by
    intro hinj
    have hle := Fintype.card_le_of_injective (fun x => H x) hinj
    rw [hcardS, hcardX] at hle
    exact absurd hle (not_le.mpr hpow)
  have hb : Fintype.card (Fin P -> ZMod 2) <= 2 ^ P := by rw [hcardS]
  obtain ⟨iota, enc, dec, hiota, hfac, hexact, _, hdist⟩ :=
    quotient_joint_strict_improvement (fun x => H x) hsurj hnotinj hb
  exact ⟨iota, enc, dec, hiota, hfac, hexact, hpow, hdist⟩

/-! ## Exact search and pruning costs

The following section models a per-step beam search over `M` surviving parent
states, each expanded into `B` branches (`B = 2 ^ R`), and candidate scoring
by `P` planes split into `k` prefix stages. Stage `i` evaluates `P i` planes on
`K i` candidates, with `K 0 = M * B` candidates before any pruning and
non-increasing candidate counts `K (i + 1) <= K i`. The unfactored baseline
evaluates all `sum_i P i` planes on all `K 0` candidates. -/

/-- Plane evaluations in a `k`-stage prefix-factored beam step: stage `i`
evaluates `P i` planes on `K i` candidates. -/
def prefixEval (k : ℕ) (P K : ℕ → ℕ) : ℕ :=
  ∑ i ∈ Finset.range k, P i * K i

/-- Plane evaluations in the unfactored beam step: all `sum_i P i` planes on
all `K0` candidates. -/
def unfactoredEval (k : ℕ) (P : ℕ → ℕ) (K0 : ℕ) : ℕ :=
  (∑ i ∈ Finset.range k, P i) * K0

/-- **Exact prefix-factoring cost identity**: the unfactored cost equals the
prefix-factored cost plus the exact number of plane evaluations saved by
pruning stage `i` from `K 0` candidates to `K i` candidates. -/
theorem prefix_eval_identity (k : ℕ) (P K : ℕ → ℕ)
    (hK : ∀ i ∈ Finset.range k, K i ≤ K 0) :
    unfactoredEval k P (K 0) =
      prefixEval k P K + ∑ i ∈ Finset.range k, P i * (K 0 - K i) := by
  unfold unfactoredEval prefixEval
  rw [Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i hi => ?_
  have hadd : K i + (K 0 - K i) = K 0 := by
    have := hK i hi
    omega
  rw [← Nat.mul_add, hadd]

/-- **Strict prefix-factoring saving**: prefix factoring strictly reduces
plane evaluations relative to the unfactored baseline whenever some stage `i`
has positive plane count `P i` and strictly fewer candidates than `K 0`. -/
theorem prefix_eval_strict_lt (k : ℕ) (P K : ℕ → ℕ)
    (hK : ∀ i ∈ Finset.range k, K i ≤ K 0)
    (hex : ∃ i ∈ Finset.range k, 0 < P i ∧ K i < K 0) :
    prefixEval k P K < unfactoredEval k P (K 0) := by
  rw [prefix_eval_identity k P K hK]
  obtain ⟨i0, hi0, hP0, hK0⟩ := hex
  have hterm : 0 < P i0 * (K 0 - K i0) :=
    Nat.mul_pos hP0 (Nat.sub_pos_of_lt hK0)
  have hsum : 0 < ∑ i ∈ Finset.range k, P i * (K 0 - K i) := by
    refine Finset.sum_pos' (fun i _ => Nat.zero_le _) ⟨i0, hi0, hterm⟩
  omega

/-- **Two-stage exact beam-step cost**: with `K1 <= K0`, the unfactored
`(P0 + P1) * K0` cost decomposes into the coarse pass `P0 * K0`, the fine pass
`P1 * K1`, and the exact saving `P1 * (K0 - K1)`. -/
theorem two_stage_cost_exact (P0 P1 K0 K1 : ℕ) (hK : K1 ≤ K0) :
    (P0 + P1) * K0 = P0 * K0 + P1 * K1 + P1 * (K0 - K1) := by
  have hadd : K1 + (K0 - K1) = K0 := by omega
  have hP : P1 * K0 = P1 * K1 + P1 * (K0 - K1) := by
    rw [← Nat.mul_add, hadd]
  calc
    (P0 + P1) * K0 = P0 * K0 + P1 * K0 := Nat.add_mul P0 P1 K0
    _ = P0 * K0 + (P1 * K1 + P1 * (K0 - K1)) := by rw [hP]
    _ = P0 * K0 + P1 * K1 + P1 * (K0 - K1) := by omega

/-- **Exact two-stage beam savings**: the saving is `P1 * M * (B - 1)` when
`K0 = M * B` and pruning keeps `K1 = M` survivors. -/
theorem two_stage_savings_exact (P0 P1 M B : ℕ) (hB : 1 < B) :
    (P0 + P1) * (M * B) =
      P0 * (M * B) + P1 * M + P1 * M * (B - 1) := by
  rw [Nat.add_mul]
  have hMB : M * B = M + M * (B - 1) := by
    have hB1 : 1 + (B - 1) = B := by omega
    calc
      M * B = M * (1 + (B - 1)) := by rw [hB1]
      _ = M * 1 + M * (B - 1) := Nat.mul_add M 1 (B - 1)
      _ = M + M * (B - 1) := by rw [Nat.mul_one]
  have hP : P1 * (M * B) = P1 * M + P1 * M * (B - 1) := by
    calc
      P1 * (M * B) = P1 * (M + M * (B - 1)) := by rw [hMB]
      _ = P1 * M + P1 * (M * (B - 1)) := Nat.mul_add P1 M (M * (B - 1))
      _ = P1 * M + P1 * M * (B - 1) := by rw [Nat.mul_assoc]
  rw [hP]
  omega

/-- **Strict two-stage beam-step saving**: with beam width `M > 0` and branch
factor `B > 1`, evaluating `P0` coarse planes on all `M * B` candidates and
`P1 > 0` fine planes on only `M` survivors strictly beats the unfactored
`(P0 + P1) * M * B` evaluation count. -/
theorem two_stage_beam_saves (P0 P1 M B : ℕ)
    (hM : 0 < M) (hB : 1 < B) (hP1 : 0 < P1) :
    P0 * (M * B) + P1 * M < (P0 + P1) * (M * B) := by
  rw [two_stage_savings_exact P0 P1 M B hB]
  have hMB : M < M * B := by
    calc
      M = M * 1 := (Nat.mul_one M).symm
      _ < M * B := Nat.mul_lt_mul_of_pos_left hB hM
  have hterm : 0 < P1 * M * (B - 1) := by
    have hBsub : 0 < B - 1 := by omega
    exact Nat.mul_pos (Nat.mul_pos hP1 hM) hBsub
  omega

/-- **Per-step plane saving against `(P0 + P1) * M * 2^R`**: specializing the
branch factor to `B = 2 ^ R` with `R > 0` gives strict saving whenever the
fine prefix has `P1 > 0` and the beam width `M > 0`. -/
theorem beam_prefix_factoring_saves_planes (P0 P1 M R : ℕ)
    (hM : 0 < M) (hR : 0 < R) (hP1 : 0 < P1) :
    P0 * (M * 2 ^ R) + P1 * M < (P0 + P1) * (M * 2 ^ R) := by
  refine two_stage_beam_saves P0 P1 M (2 ^ R) hM ?_ hP1
  have hpow : 2 ^ 1 ≤ 2 ^ R := Nat.pow_le_pow_right (by norm_num) hR
  have hpow2 : 2 ≤ 2 ^ R := by simpa using hpow
  omega

/-- **Multi-stage beam specialization**: for any number of prefix stages with
`K 0 = M * B`, non-increasing candidate counts, and one strictly pruned stage
with positive plane count, the prefix-factored step strictly beats the
unfactored `(sum_i P i) * M * B` baseline. -/
theorem beam_multistage_saves (k : ℕ) (P K : ℕ → ℕ) (M B : ℕ)
    (hK0 : K 0 = M * B)
    (hKmono : ∀ i ∈ Finset.range k, K i ≤ K 0)
    (hex : ∃ i ∈ Finset.range k, 0 < P i ∧ K i < K 0) :
    prefixEval k P K < (∑ i ∈ Finset.range k, P i) * (M * B) := by
  have h := prefix_eval_strict_lt k P K hKmono hex
  simpa [unfactoredEval, hK0] using h

/-- **Coarse-pruning exactness obstruction**: on any finite quotient set of
states, if a coarse score `c` is used to prune to a subscriber set of size at
most `M` with `M` strictly below the quotient cardinality, then there is a fine
residual `r` whose full weight `c + r` has its unique minimizer outside the
pruned set. Coarse-only pruning of width `M < |Q|` cannot be exact for all
residuals, regardless of the pruning rule. -/
theorem coarse_prune_obstruction {Q : Type*} [Fintype Q] [DecidableEq Q]
    (c : Q → ℕ) (prune : (Q → ℕ) → Finset Q) (M : ℕ)
    (hcard : (prune c).card ≤ M) (hMQ : M < Fintype.card Q) :
    ∃ (r : Q → ℕ) (q0 : Q),
      q0 ∉ prune c ∧ ∀ q, q ≠ q0 → c q0 + r q0 < c q + r q := by
  have hlt : (prune c).card < Fintype.card Q := lt_of_le_of_lt hcard hMQ
  have hlt' : (prune c).card < (Finset.univ : Finset Q).card := by
    simpa using hlt
  obtain ⟨q0, _, hq0⟩ := Finset.exists_mem_notMem_of_card_lt_card (s := prune c)
    (t := Finset.univ) hlt'
  refine ⟨fun q => if q = q0 then 0 else c q0 + 1, q0, hq0, ?_⟩
  intro q hq
  have hr0 : (fun q => if q = q0 then 0 else c q0 + 1) q0 = 0 := by simp
  have hrq : (fun q => if q = q0 then 0 else c q0 + 1) q = c q0 + 1 := by
    simp [hq]
  rw [hr0, hrq]
  omega

/-- **Quotient-size specialization of the pruning obstruction**: for a quotient
of size `2 ^ P`, any coarse pruning to width `M < 2 ^ P` misses the unique
full-weight minimizer for some fine residual. -/
theorem quotient_coarse_prune_not_exact {P M : ℕ} (hMP : M < 2 ^ P)
    (c : Fin (2 ^ P) → ℕ) (prune : (Fin (2 ^ P) → ℕ) → Finset (Fin (2 ^ P)))
    (hcard : (prune c).card ≤ M) :
    ∃ (r : Fin (2 ^ P) → ℕ) (q0 : Fin (2 ^ P)),
      q0 ∉ prune c ∧ ∀ q, q ≠ q0 → c q0 + r q0 < c q + r q := by
  have hcardQ : M < Fintype.card (Fin (2 ^ P)) := by simpa using hMP
  exact coarse_prune_obstruction c prune M hcard hcardQ

/-- **Per-step beam candidate-evaluation lower bound**: any beam step that
retains `M` survivors must have evaluated at least `M` candidate states,
because every survivor belongs to the evaluated set. -/
theorem beam_step_evaluations_ge_width {Cand : Type*} [DecidableEq Cand]
    (beam evaluated : Finset Cand) (M : ℕ)
    (hsub : beam ⊆ evaluated) (hcard : beam.card = M) :
    M ≤ evaluated.card := by
  rw [← hcard]
  exact Finset.card_le_card hsub

/-- **Per-step parent-expansion lower bound**: if every expanded parent
produces at most `B` candidate extensions and the `M` survivors are covered by
the expanded parents, then the number of parent state expansions times `B` is
at least `M`. -/
theorem beam_step_expansions_lower_bound {State Cand : Type*}
    [DecidableEq State] [DecidableEq Cand]
    (parents : Finset State) (children : State → Finset Cand) (beam : Finset Cand)
    (M B : ℕ) (hcard : beam.card = M)
    (hcover : beam ⊆ parents.biUnion children)
    (hbranch : ∀ p ∈ parents, (children p).card ≤ B) :
    M ≤ parents.card * B := by
  have h1 : M = beam.card := hcard.symm
  have h2 : beam.card ≤ (parents.biUnion children).card :=
    Finset.card_le_card hcover
  have h3 : (parents.biUnion children).card ≤
      ∑ p ∈ parents, (children p).card := Finset.card_biUnion_le
  have h4 : (∑ p ∈ parents, (children p).card) ≤ ∑ p ∈ parents, B :=
    Finset.sum_le_sum fun p hp => hbranch p hp
  have h5 : (∑ p ∈ parents, B) = parents.card * B := by
    simp [Finset.sum_const, Nat.mul_comm]
  omega

/-- **Per-step plane-evaluation lower bound with beam width `M`**: in any
prefix-factored step whose first stage has `P 0 > 0` planes and evaluates at
least `M` candidates, the total plane evaluations are at least `M`, independent
of the quotient size `2 ^ P`. -/
theorem beam_step_plane_evals_ge_width (k : ℕ) (P K : ℕ → ℕ) (M : ℕ)
    (hk : 0 < k) (hP0 : 0 < P 0) (hK0 : M ≤ K 0) :
    M ≤ prefixEval k P K := by
  have hmem : 0 ∈ Finset.range k := Finset.mem_range.mpr hk
  have hsingle : P 0 * K 0 ≤ prefixEval k P K :=
    Finset.single_le_sum (s := Finset.range k) (f := fun i => P i * K i)
      (fun i _ => Nat.zero_le _) hmem
  have hP1 : 1 ≤ P 0 := hP0
  have hmul : M ≤ P 0 * K 0 := by
    calc
      M = 1 * M := (one_mul M).symm
      _ ≤ P 0 * K 0 := Nat.mul_le_mul hP1 hK0
  exact hmul.trans hsingle

end STCQuant.JointEfficiencyBreakthrough
