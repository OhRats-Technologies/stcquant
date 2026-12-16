import Mathlib
import STCQuant.WaterFill
import STCQuant.WeightMisspecification
import STCQuant.DecodeFusion

/-!
# Mixed int4/int8 row allocation

## Model hypothesis

This module does **not** assert that a compressed model's KL equals a sum of per-unit
terms.  A second-order expansion of KL around a dense reference is
`1/2 * eᵀ F e`.  It separates over row units only when the cross terms of the Fisher
matrix vanish in the chosen unit decomposition; equivalently, when the Hessian restricted
to the allowed row errors is block diagonal and every block depends on one row unit.
Under that hypothesis the surrogate loss is

`loss(choice) = ∑ u, s u * D u (b u)`,

with positive sensitivity `s u` and distortion `D u b` of unit `u` at rate `b`.  All
allocation theorems below are conditional on this surrogate and on the listed cost or
estimate assumptions.  They do not turn the surrogate into a universal theorem about
model quality.

## Binary choice

Each unit chooses `b u ∈ {4, 8}`.  `D4 u - D8 u` is the extra distortion of int4 over
int8, and `m u = s u * (D4 u - D8 u)` is the marginal surrogate loss of moving unit `u`
from int8 to int4.  With equal byte savings, the exchange argument selects the `k`
units with smallest marginal loss (`prefix_min_sum`).  With unequal positive savings
`w u`, ratio-greedy gives the fractional LP optimum (`fractional_greedy_optimal`) and
the integer greedy prefix is within the fractional fill's own marginal loss, hence within
`max u, m u`, of the LP optimum (`integer_greedy_le_lp_add_fill`,
`integer_opt_le_lp_add_max`).  If estimated sensitivities are within a factor `r` of the
true sensitivities, there is a two-sided sandwich: the chosen equal-savings allocation
has incremental loss at most `r^2` times optimal (`robust_equal_savings`), and the
continuous-rate water-filling analogue reuses `WeightMisspecification` by substitution
(`waterfill_regret_le_r_sq`).

## More than two choices

The multiple-choice knapsack LP relaxation replaces each unit's discrete choices by the
lower convex hull of its `(saved bytes, loss)` points.  `supporting_line_optimal` proves
optimality from a supporting line `m i + lam * r i k <= l i k` on each unit's hull face,
`supporting_line_support_on_hull` shows that only exposed hull-face modes can carry
positive fractional weight, and `multichoice_rounding_gap` gives the integer rounding gap
of the single fractional hull edge.  `fractional_greedy_optimal` and
`integer_opt_le_lp_add_max` apply verbatim to the globally sorted hull segments by
substitution (each segment has a byte saving and marginal loss, and hull convexity orders
a unit's segment ratios monotonically).  `multichoice_robust_loss` carries the factor
`r^2` sensitivity-misspecification bound to any finite mode set.  The same model
hypothesis (additive diagonal Fisher surrogate) is assumed throughout.

## Split execution

`row_split_gemv` shows that splitting a matrix into two contiguous row blocks and
applying each block's GEMV with its own row scales equals the original GEMV after the
inverse row permutation.  This is `DecodeFusion.stacked_gemv` with the sum type
reindexed by the output permutation.  The consumer stores only the inverse permutation
(a membership bitmask for a two-block split preserves relative order inside each block).
-/
namespace STCQuant.MixAlloc

open Finset
open STCQuant.WaterFill

/-! ## Equal byte savings: exchange argument -/

/-- In a loss-sorted index set `Fin n`, the sum of the first `k` values is no larger
than the sum over any `k`-element subset.  The proof is an exchange argument: if a
subset is not the prefix, swap a selected later element with a missing earlier one;
monotonicity of `d` cannot increase the sum. -/
theorem prefix_min_sum {n k : ℕ} (d : Fin n → ℝ) (hmono : Monotone d)
    (T : Finset (Fin n)) (hcard : T.card = k) :
    (∑ i ∈ (Finset.univ.filter fun i : Fin n => i.val < k), d i) ≤
      ∑ i ∈ T, d i := by
  classical
  set P : Finset (Fin n) := Finset.univ.filter fun i : Fin n => i.val < k
  by_cases hkn : n ≤ k
  · have hP : P = Finset.univ := by
      apply Finset.eq_univ_of_forall
      intro i
      simp [P]
      omega
    have hT : T = Finset.univ := by
      apply Finset.eq_univ_of_card
      have hle : k ≤ n := by
        have := Finset.card_le_univ T
        simpa [hcard] using this
      have hkn' : k = n := le_antisymm hle hkn
      simp [hcard, hkn']
    rw [hP, hT]
  · push Not at hkn
    have hPcard : P.card = k := by
      have hPIio : P = Finset.Iio (⟨k, hkn⟩ : Fin n) := by
        ext i
        simp [P, Fin.lt_def]
      rw [hPIio]
      simp
    -- Exchange induction on the number of missing prefix elements.
    have hmain : ∀ m : ℕ, ∀ T : Finset (Fin n),
        T.card = k → k ≤ n → (P \ T).card = m → (∑ i ∈ P, d i) ≤ ∑ i ∈ T, d i := by
      intro m
      induction m using Nat.strong_induction_on with
      | ind m ih =>
        intro T hTcard hkn' hm
        by_cases hsub : P ⊆ T
        · have hPT : P = T := by
            apply Finset.eq_of_subset_of_card_le hsub
            rw [hTcard, hPcard]
          rw [hPT]
        · have hnotsub : ∃ j ∈ P, j ∉ T := by
            by_contra hno
            apply hsub
            intro x hx
            by_contra hxT
            exact hno ⟨x, hx, hxT⟩
          obtain ⟨j, hjP, hjT⟩ := hnotsub
          have hiExists : ∃ i ∈ T, i ∉ P := by
            by_contra hno
            push Not at hno
            have hsubset : T ⊆ P := fun i hi => hno i hi
            have hle : T.card ≤ P.card := Finset.card_le_card hsubset
            have heq : T = P := Finset.eq_of_subset_of_card_le hsubset (by rw [hTcard, hPcard])
            exact hjT (heq ▸ hjP)
          obtain ⟨i, hiT, hiP⟩ := hiExists
          have hji : j < i := by
            have hj : j.val < k := by simpa [P] using hjP
            have hi : k ≤ i.val := by
              simp [P] at hiP
              omega
            exact Fin.lt_def.mpr (by omega)
          have hdj : d j ≤ d i := hmono (le_of_lt hji)
          let T' : Finset (Fin n) := insert j (T.erase i)
          have hcard' : T'.card = k := by
            have hiT' : i ∈ T := hiT
            have hnot : j ∉ T.erase i := by
              simp [Finset.mem_erase, hjT]
            rw [show T' = insert j (T.erase i) from rfl, Finset.card_insert_of_notMem hnot,
              Finset.card_erase_of_mem hiT', hTcard]
            have hpos : 0 < k := by
              by_contra hk0
              have hk0' : k = 0 := Nat.eq_zero_of_not_pos hk0
              have hTempty : T = ∅ := Finset.card_eq_zero.mp (by rw [hTcard, hk0'])
              simp [hTempty] at hiT
            omega
          have hsum' : ∑ x ∈ T', d x ≤ ∑ x ∈ T, d x := by
            have hnot : j ∉ T.erase i := by simp [Finset.mem_erase, hjT]
            rw [show T' = insert j (T.erase i) from rfl, Finset.sum_insert hnot]
            have hiT' : i ∈ T := hiT
            rw [Finset.sum_erase_eq_sub hiT']
            linarith
          have hdiff : P \ T' = (P \ T).erase j := by
            ext x
            by_cases hxj : x = j
            · subst hxj
              simp [T', hjP, hjT]
            · have hmemT' : x ∈ T' ↔ x ∈ T ∧ x ≠ i := by
                simp only [T', Finset.mem_insert, Finset.mem_erase]
                rw [or_iff_right (by simpa using hxj)]
                constructor <;> rintro ⟨h1, h2⟩ <;> exact ⟨h2, h1⟩
              constructor
              · intro hx
                rw [Finset.mem_sdiff] at hx
                refine Finset.mem_erase.mpr ⟨hxj, Finset.mem_sdiff.mpr ⟨hx.1, ?_⟩⟩
                intro hxT
                exact hx.2 ((hmemT').mpr ⟨hxT, fun hxi => hiP (hxi ▸ hx.1)⟩)
              · intro hx
                rw [Finset.mem_erase] at hx
                obtain ⟨_, hxPT⟩ := hx
                rw [Finset.mem_sdiff] at hxPT ⊢
                refine ⟨hxPT.1, ?_⟩
                intro hxT'
                exact hxPT.2 ((hmemT').mp hxT').1
          have hjmem : j ∈ P \ T := Finset.mem_sdiff.mpr ⟨hjP, hjT⟩
          have hcard_m' : (P \ T').card = (P \ T).card - 1 := by
            rw [hdiff, Finset.card_erase_of_mem hjmem]
          have hlt : (P \ T').card < m := by
            have hpos : 0 < m := by
              rw [← hm]
              exact Finset.card_pos.mpr ⟨j, hjmem⟩
            rw [hcard_m', hm]
            omega
          have hrec := ih (P \ T').card hlt T' hcard' hkn' rfl
          exact hrec.trans hsum'
    exact hmain (P \ T).card T hcard (le_of_lt hkn) rfl

/-- Equal-savings binary allocation: a set of `k` units minimizing surrogate marginal
loss is the `k` smallest `s u * (D4 u - D8 u)`.  This is the exchange argument in
`prefix_min_sum`. -/
theorem equal_savings_optimal {n k : ℕ} (m : Fin n → ℝ) (hmono : Monotone m)
    (T : Finset (Fin n)) (hcard : T.card = k) :
    let P := Finset.univ.filter fun i : Fin n => i.val < k
    ∑ i ∈ P, m i ≤ ∑ i ∈ T, m i :=
  prefix_min_sum m hmono T hcard

/-- Surrogate form of the equal-savings rule: for marginal losses
`m u = s u * (D4 u - D8 u)`, the first `k` rows in `m` order minimize the surrogate loss
among all `k`-row subsets.  This is the exact statement for equal per-row byte savings. -/
theorem equal_savings_surrogate {n k : ℕ} (s D8 D4 : Fin n → ℝ) (_hs : ∀ i, 0 < s i)
    (_hD : ∀ i, D8 i ≤ D4 i)
    (hmono : Monotone fun i => s i * (D4 i - D8 i))
    (T : Finset (Fin n)) (hcard : T.card = k) :
    let P := Finset.univ.filter fun i : Fin n => i.val < k
    (∑ i, s i * D8 i) + ∑ i ∈ P, s i * (D4 i - D8 i) ≤
      (∑ i, s i * D8 i) + ∑ i ∈ T, s i * (D4 i - D8 i) := by
  intro P
  have h := prefix_min_sum (fun i => s i * (D4 i - D8 i)) hmono T hcard
  simpa [P] using add_le_add_left h (∑ i, s i * D8 i)

/-- The exchange step in isolation: replacing a selected heavier unit by an unselected
lighter one never increases the sum. -/
theorem exchange_step {ι : Type*} [DecidableEq ι] (m : ι → ℝ) (T : Finset ι) (i j : ι)
    (hi : i ∈ T) (hj : j ∉ T) (hm : m j ≤ m i) :
    ∑ x ∈ insert j (T.erase i), m x ≤ ∑ x ∈ T, m x := by
  rw [Finset.sum_insert (by simp [Finset.mem_erase, hj])]
  rw [Finset.sum_erase_eq_sub hi]
  linarith

/-! ## Unequal costs: fractional ratio-greedy and its integer gap -/

/-- Fractional prefix allocation: fill units before `j`, fraction `f` of `j`, nothing
after `j`.  This is the greedy solution of the fractional cover LP. -/
noncomputable def fracAlloc {n : ℕ} (j : Fin n) (f : ℝ) : Fin n → ℝ :=
  fun i => if i < j then 1 else if i = j then f else 0

/-- The integer prefix through the fractional fill item. -/
noncomputable def intAlloc {n : ℕ} (j : Fin n) : Fin n → ℝ :=
  fun i => if i ≤ j then 1 else 0

/-- **Fractional ratio-greedy is LP-optimal.**  If the marginal-loss-per-saving ratios
`d i / w i` are nondecreasing in the index order and the fractional prefix `y` has
savings exactly `S`, then every feasible fractional allocation `x ∈ [0,1]^n` with
savings at least `S` has surrogate marginal cost at least that of `y`. -/
theorem fractional_greedy_optimal {n : ℕ} (w d : Fin n → ℝ)
    (hw : ∀ i, 0 < w i) (hd : ∀ i, 0 ≤ d i)
    (hratio : ∀ i j : Fin n, i ≤ j → d i * w j ≤ d j * w i)
    (j : Fin n) (f : ℝ) (_hf0 : 0 ≤ f) (_hf1 : f ≤ 1) (S : ℝ)
    (hweightY : ∑ i, w i * fracAlloc j f i = S)
    (x : Fin n → ℝ) (hx0 : ∀ i, 0 ≤ x i) (hx1 : ∀ i, x i ≤ 1)
    (hfeas : S ≤ ∑ i, w i * x i) :
    ∑ i, d i * fracAlloc j f i ≤ ∑ i, d i * x i := by
  classical
  set y : Fin n → ℝ := fracAlloc j f
  set rj : ℝ := d j / w j
  have hwj : 0 < w j := hw j
  have hminus : ∑ i, d i * (x i - y i) =
      ∑ i, (d i - rj * w i) * (x i - y i) + rj * ∑ i, w i * (x i - y i) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  have hterm : ∀ i : Fin n, 0 ≤ (d i - rj * w i) * (x i - y i) := by
    intro i
    by_cases hij : i < j
    · have hy1 : y i = 1 := by simp [y, fracAlloc, hij]
      have hxi : x i - y i ≤ 0 := by rw [hy1]; linarith [hx1 i]
      have hrle : d i * w j ≤ d j * w i := hratio i j (le_of_lt hij)
      have hcoef : d i - rj * w i ≤ 0 := by
        unfold rj
        have : d i ≤ d j * w i / w j := by
          rw [le_div_iff₀ hwj]
          simpa [mul_comm] using hrle
        have hri : d i ≤ rj * w i := by
          unfold rj
          calc d i ≤ d j * w i / w j := this
            _ = (d j / w j) * w i := by ring
        linarith
      exact mul_nonneg_of_nonpos_of_nonpos hcoef hxi
    · by_cases hieq : i = j
      · subst hieq
        simp [rj, hwj.ne']
      · have hji : j < i := lt_of_le_of_ne (le_of_not_gt hij) (Ne.symm hieq)
        have hy0 : y i = 0 := by simp [y, fracAlloc, hij, hieq]
        have hxi : 0 ≤ x i - y i := by rw [hy0]; linarith [hx0 i]
        have hrge : d j * w i ≤ d i * w j := hratio j i (le_of_lt hji)
        have hrle : rj * w i ≤ d i := by
          simp only [rj, div_mul_eq_mul_div]
          exact (div_le_iff₀ hwj).mpr hrge
        have hcoef : 0 ≤ d i - rj * w i := sub_nonneg.mpr hrle
        exact mul_nonneg hcoef hxi
  have hsum_nonneg : 0 ≤ ∑ i, (d i - rj * w i) * (x i - y i) :=
    Finset.sum_nonneg fun i _ => hterm i
  have hrj : 0 ≤ rj := div_nonneg (hd j) hwj.le
  have hdiffw : 0 ≤ ∑ i, w i * (x i - y i) := by
    have : ∑ i, w i * (x i - y i) = ∑ i, w i * x i - S := by
      rw [← hweightY, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [this]; linarith
  have hadd : ∑ i, d i * (x i - y i) ≥ 0 := by
    rw [hminus]
    exact add_nonneg hsum_nonneg (mul_nonneg hrj hdiffw)
  have hsplit : ∑ i, d i * x i = ∑ i, d i * y i + ∑ i, d i * (x i - y i) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  have hy : ∑ i, d i * y i = ∑ i, d i * fracAlloc j f i := rfl
  linarith

/-- The integer prefix through `j` has savings at least `S`. -/
theorem intAlloc_feasible {n : ℕ} (w : Fin n → ℝ) (hw : ∀ i, 0 < w i)
    (j : Fin n) (f : ℝ) (_hf0 : 0 ≤ f) (_hf1 : f ≤ 1) (S : ℝ)
    (hweightY : ∑ i, w i * fracAlloc j f i = S) :
    S ≤ ∑ i, w i * intAlloc (n := n) j i := by
  classical
  set y := fracAlloc j f
  set z := intAlloc (n := n) j
  have hzw : ∑ i, w i * z i = ∑ i, w i * y i + (1 - f) * w j := by
    have hsplit : ∀ i, w i * z i - w i * y i =
        if i = j then (1 - f) * w j else 0 := by
      intro i
      by_cases hij : i = j
      · subst hij
        simp [z, y, intAlloc, fracAlloc]
        ring
      · by_cases hlt : i < j
        · simp [z, y, intAlloc, fracAlloc, hlt, hij, le_of_lt hlt]
        · have hnot : ¬ i ≤ j := by
            intro hle
            have : i = j := le_antisymm hle (le_of_not_gt hlt)
            exact hij this
          simp [z, y, intAlloc, fracAlloc, hlt, hij, hnot]
    have hsum : ∑ i, (w i * z i - w i * y i) =
        ∑ i, (if i = j then (1 - f) * w j else 0) :=
      Finset.sum_congr rfl fun i _ => hsplit i
    have hsub := Finset.sum_sub_distrib (s := Finset.univ)
      (f := fun i => w i * z i) (g := fun i => w i * y i)
    have hdiffw : ∑ i, w i * z i - ∑ i, w i * y i = (1 - f) * w j := by
      rw [← hsub, hsum]
      simp
    linarith
  have hy : ∑ i, w i * y i = S := by simpa [y] using hweightY
  have hnonneg : 0 ≤ (1 - f) * w j := mul_nonneg (by linarith) (hw j).le
  linarith

/-- **Exact integer gap of ratio-greedy.**  The integer greedy prefix adds at most the
unused fraction `(1 - f) d j` to the fractional LP optimum.  Comparing against the
integer optimum, whose loss is no smaller than the LP optimum, gives the stated exact
one-item bound. -/
theorem integer_greedy_le_lp_add_fill {n : ℕ} (w d : Fin n → ℝ)
    (_hw : ∀ i, 0 < w i) (_hd : ∀ i, 0 ≤ d i)
    (_hratio : ∀ i j : Fin n, i ≤ j → d i * w j ≤ d j * w i)
    (j : Fin n) (f : ℝ) (_hf0 : 0 ≤ f) (_hf1 : f ≤ 1) (S : ℝ)
    (hweightY : ∑ i, w i * fracAlloc j f i = S) :
    ∑ i, d i * intAlloc (n := n) j i ≤
      ∑ i, d i * fracAlloc j f i + (1 - f) * d j := by
  classical
  set y := fracAlloc j f
  set z := intAlloc (n := n) j
  have hdiff : ∀ i, d i * z i - d i * y i =
      if i = j then (1 - f) * d j else 0 := by
    intro i
    by_cases hij : i = j
    · subst hij
      simp [z, y, intAlloc, fracAlloc]
      ring
    · by_cases hlt : i < j
      · simp [z, y, intAlloc, fracAlloc, hlt, hij, le_of_lt hlt]
      · have hnot : ¬ i ≤ j := by
          intro hle
          have : i = j := le_antisymm hle (le_of_not_gt hlt)
          exact hij this
        simp [z, y, intAlloc, fracAlloc, hlt, hij, hnot]
  have hsub := Finset.sum_sub_distrib (s := Finset.univ) (f := fun i => d i * z i)
    (g := fun i => d i * y i)
  have hsum : ∑ i, d i * z i - ∑ i, d i * y i = (1 - f) * d j := by
    rw [← hsub]
    have hdiffsum : ∑ i, (d i * z i - d i * y i) =
        ∑ i, (if i = j then (1 - f) * d j else 0) :=
      Finset.sum_congr rfl fun i _ => hdiff i
    rw [hdiffsum]
    simp
  linarith

/-- **Stated integer optimality bound.**  If `xopt` is any feasible integer allocation
(and hence a candidate in the fractional LP), then the LP optimum is at most its cost;
the greedy integer prefix is feasible and within `max d` of the LP optimum, so the true
integer optimum is at most the LP optimum plus `max_i d i`.  The sharper one-item bound
is `(1 - f) d j` from `integer_greedy_le_lp_add_fill`. -/
theorem integer_opt_le_lp_add_max {n : ℕ} (w d : Fin n → ℝ)
    (hw : ∀ i, 0 < w i) (hd : ∀ i, 0 ≤ d i)
    (hratio : ∀ i j : Fin n, i ≤ j → d i * w j ≤ d j * w i)
    (j : Fin n) (f : ℝ) (hf0 : 0 ≤ f) (hf1 : f ≤ 1) (S : ℝ)
    (hweightY : ∑ i, w i * fracAlloc j f i = S) :
    let lp : ℝ := ∑ i, d i * fracAlloc j f i
    let z : ℝ := ∑ i, d i * (intAlloc (n := n) j) i
    z - lp ≤ (1 - f) * d j ∧ z - lp ≤ (Finset.univ.sup' ⟨j, Finset.mem_univ j⟩ d) := by
  have hz := integer_greedy_le_lp_add_fill w d hw hd hratio j f hf0 hf1 S hweightY
  refine ⟨by linarith, ?_⟩
  have hdj_le : d j ≤ Finset.univ.sup' ⟨j, Finset.mem_univ j⟩ d :=
    Finset.le_sup' d (Finset.mem_univ j)
  have hone : 0 ≤ 1 - f := by linarith
  have hsup : 0 ≤ Finset.univ.sup' ⟨j, Finset.mem_univ j⟩ d :=
    le_trans (hd j) hdj_le
  calc ∑ i, d i * (intAlloc (n := n) j) i - ∑ i, d i * fracAlloc j f i
      ≤ (1 - f) * d j := by linarith
    _ ≤ (1 - f) * (Finset.univ.sup' ⟨j, Finset.mem_univ j⟩ d) :=
        mul_le_mul_of_nonneg_left hdj_le hone
    _ ≤ 1 * (Finset.univ.sup' ⟨j, Finset.mem_univ j⟩ d) :=
        mul_le_mul_of_nonneg_right (by linarith) hsup
    _ = Finset.univ.sup' ⟨j, Finset.mem_univ j⟩ d := one_mul _

/-! ## Robustness to sensitivity misspecification -/

/-- Surrogate loss for a binary int4/int8 allocation set `S` (units in `S` use int4). -/
noncomputable def surrogateLoss {ι : Type*} [Fintype ι] (s D8 D4 : ι → ℝ)
    (S : Finset ι) : ℝ :=
  (∑ i, s i * D8 i) + ∑ i ∈ S, s i * (D4 i - D8 i)

/-- **Binary misspecification bound.**  If estimated sensitivities are within a factor
`r` of the true ones (`1/r ≤ ŝ u / s u ≤ r`) and the chosen `k`-element set minimizes
estimated incremental loss, its true incremental surrogate loss is at most `r^2` times
that of any `k`-element reference set.  The full surrogate loss is bounded by
`L0 + r^2 * (L(O) - L0)`, and by `r^2 * L(O)` when the int8 baseline loss `L0 ≥ 0`.
This is the binary counterpart of `WeightMisspecification.regret_le_ratio_spread`; the
continuous version is `waterfill_regret_le_r_sq` below. -/
theorem robust_equal_savings {ι : Type*} [Fintype ι] [DecidableEq ι]
    (s shat D8 D4 : ι → ℝ) (hs : ∀ i, 0 < s i) (_hshat : ∀ i, 0 < shat i)
    (hD8 : ∀ i, 0 ≤ D8 i) (hD4 : ∀ i, D8 i ≤ D4 i)
    (r : ℝ) (hr : 0 < r) (hr1 : 1 ≤ r)
    (hlo : ∀ i, 1 / r ≤ shat i / s i) (hhi : ∀ i, shat i / s i ≤ r)
    (S O : Finset ι) (_hcard : S.card = O.card)
    (hmin : ∑ i ∈ S, shat i * (D4 i - D8 i) ≤ ∑ i ∈ O, shat i * (D4 i - D8 i)) :
    let L0 := ∑ i, s i * D8 i
    let L := surrogateLoss s D8 D4
    L S ≤ L0 + r ^ 2 * (L O - L0) ∧ L S ≤ r ^ 2 * L O := by
  classical
  set L0 : ℝ := ∑ i, s i * D8 i
  set m : ι → ℝ := fun i => s i * (D4 i - D8 i)
  set mhat : ι → ℝ := fun i => shat i * (D4 i - D8 i)
  have hm_le : ∀ i, m i ≤ r * mhat i := by
    intro i
    have hΔ : 0 ≤ D4 i - D8 i := sub_nonneg.mpr (hD4 i)
    have hsle : s i ≤ r * shat i := by
      have := (le_div_iff₀ (hs i)).mp (hlo i)
      -- 1/r ≤ shat/s => s/r ≤ shat => s ≤ r * shat
      have h1 : (1 / r) * s i ≤ shat i := by
        have := mul_le_mul_of_nonneg_right (hlo i) (hs i).le
        field_simp [(hs i).ne', hr.ne'] at this
        linarith
      have h2 : (1 / r) * s i = s i / r := by ring
      rw [h2] at h1
      have := (div_le_iff₀ hr).mp h1
      linarith
    calc m i = s i * (D4 i - D8 i) := rfl
      _ ≤ (r * shat i) * (D4 i - D8 i) := mul_le_mul_of_nonneg_right hsle hΔ
      _ = r * mhat i := by ring
  have hmhat_le : ∀ i, mhat i ≤ r * m i := by
    intro i
    have hΔ : 0 ≤ D4 i - D8 i := sub_nonneg.mpr (hD4 i)
    have hle : shat i ≤ r * s i := by
      have := (div_le_iff₀ (hs i)).mp (hhi i)
      linarith
    calc mhat i = shat i * (D4 i - D8 i) := rfl
      _ ≤ (r * s i) * (D4 i - D8 i) := mul_le_mul_of_nonneg_right hle hΔ
      _ = r * m i := by ring
  have hSle : ∑ i ∈ S, m i ≤ r * ∑ i ∈ S, mhat i := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => hm_le i
  have hSge : ∑ i ∈ S, mhat i ≤ r * ∑ i ∈ S, m i := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => hmhat_le i
  have hO : ∑ i ∈ O, mhat i ≤ r * ∑ i ∈ O, m i := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => hmhat_le i
  have hmin' : ∑ i ∈ S, mhat i ≤ ∑ i ∈ O, mhat i := hmin
  have htrue : ∑ i ∈ S, m i ≤ r ^ 2 * ∑ i ∈ O, m i := by
    calc ∑ i ∈ S, m i ≤ r * ∑ i ∈ S, mhat i := hSle
      _ ≤ r * ∑ i ∈ O, mhat i := by nlinarith [hr.le, hmin']
      _ ≤ r * (r * ∑ i ∈ O, m i) := by nlinarith [hr.le, hO]
      _ = r ^ 2 * ∑ i ∈ O, m i := by ring
  have hL : ∀ T : Finset ι, surrogateLoss s D8 D4 T = L0 + ∑ i ∈ T, m i := by
    intro T; simp [surrogateLoss, m, L0]
  have hL0_nonneg : 0 ≤ L0 := by
    apply Finset.sum_nonneg
    intro i _
    exact mul_nonneg (hs i).le (hD8 i)
  constructor
  · rw [hL S, hL O]
    nlinarith [htrue]
  · rw [hL S, hL O]
    have hr2 : 1 ≤ r ^ 2 := by nlinarith [hr1, hr]
    nlinarith [htrue, hL0_nonneg, hr2]

/-- **Reuse of `WeightMisspecification` by substitution.**  For continuous-rate
water-filling, if true sensitivities `w` and estimated sensitivities `ŵ` satisfy
`1/r ≤ w/ŵ ≤ r`, allocating for `ŵ` costs at most `r^2` times the true optimum.  This is
`misspecified_cost` composed with `regret_le_ratio_spread` at `m = 1/r`, `M = r`. -/
theorem waterfill_regret_le_r_sq {ι : Type*} [Fintype ι] [Nonempty ι]
    (w what : ι → ℝ) (hw : ∀ i, 0 < w i) (hwat : ∀ i, 0 < what i)
    (r : ℝ) (hr : 1 ≤ r)
    (hlo : ∀ i, 1 / r ≤ w i / what i) (hhi : ∀ i, w i / what i ≤ r) (R : ℝ) :
    (∑ i, w i * (GM what * (4 : ℝ) ^ (-R) / what i)) ≤
      r ^ 2 * ((Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-R)) := by
  classical
  let rho : ι → ℝ := fun i => w i / what i
  have hrpos : 0 < r := lt_of_lt_of_le (by norm_num) hr
  have hrho : ∀ i, 0 < rho i := fun i => div_pos (hw i) (hwat i)
  have hm : 0 < 1 / r := one_div_pos.mpr hrpos
  have hcost := STCQuant.WeightMisspecification.misspecified_cost w what hw hwat R
  have hreg := STCQuant.WeightMisspecification.regret_le_ratio_spread rho (1 / r) r hm
    (fun i => hlo i) (fun i => hhi i)
  have hratio : r / (1 / r) = r ^ 2 := by field_simp
  rw [hratio] at hreg
  have hbound := STCQuant.WeightMisspecification.regret_ge_one rho hrho
  -- Rewrite the misspecified cost with the exact formula and multiply the regret bond.
  have hnpos : 0 < (Fintype.card ι : ℝ) := by
    exact_mod_cast (Fintype.card_pos : 0 < Fintype.card ι)
  have hoptpos : 0 < (Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-R) := by
    have := GM_pos w hw; positivity
  have hmul : (Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-R) *
      ((∑ i, rho i) / (Fintype.card ι : ℝ) / GM rho) ≤
      (Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-R) * r ^ 2 := by
    exact mul_le_mul_of_nonneg_left hreg hoptpos.le
  -- `misspecified_cost` identifies the left side with the estimated allocation cost.
  have hcost' :
      (∑ i, w i * (GM what * (4 : ℝ) ^ (-R) / what i)) =
      ((Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-R)) *
        ((∑ i, rho i) / (Fintype.card ι : ℝ) / GM rho) := by
    simpa [rho] using hcost
  calc
    (∑ i, w i * (GM what * (4 : ℝ) ^ (-R) / what i))
        = ((Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-R)) *
            ((∑ i, rho i) / (Fintype.card ι : ℝ) / GM rho) := hcost'
    _ ≤ ((Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-R)) * r ^ 2 := hmul
    _ = r ^ 2 * ((Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-R)) := by ring

/-- Continuous-rate context: `WaterFill.waterfill_attains` gives the allocation
`b u = b + log₄(w u / GM w)`, which equals `b + (1/2) log₂(w u / GM w)`.  It attains
the water-filling wall at mean rate `b`. -/
theorem continuous_rate_attains {ι : Type*} [Fintype ι] [Nonempty ι]
    (s D : ι → ℝ) (hs : ∀ i, 0 < s i) (hD : ∀ i, 0 < D i) (b : ℝ) :
    let w : ι → ℝ := fun i => s i * D i
    let bits : ι → ℝ := fun i =>
      b + (1 / 2) * (Real.log (w i / GM w) / Real.log 2)
    (∑ i, bits i = (Fintype.card ι : ℝ) * b) ∧
      (∑ i, s i * D i * (4 : ℝ) ^ (-bits i) =
        (Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-b)) := by
  intro w bits
  have hw : ∀ i, 0 < w i := fun i => mul_pos (hs i) (hD i)
  have hbits_eq : bits = fun i => b + Real.log (w i / GM w) / Real.log 4 := by
    funext i
    simp only [bits]
    have hlog4 : Real.log 4 = 2 * Real.log 2 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
      ring
    rw [hlog4]
    have hlog2 : Real.log 2 ≠ 0 :=
      Real.log_ne_zero_of_pos_of_ne_one (by norm_num : (0 : ℝ) < 2)
        (by norm_num : (2 : ℝ) ≠ 1)
    field_simp [hlog2]
  obtain ⟨h1, h2⟩ := STCQuant.WaterFill.waterfill_attains w b hw
  constructor
  · rw [hbits_eq]; exact h1
  · rw [hbits_eq]
    simpa [w] using h2

/-! ## More than two choices: lower-hull segments and multiple-choice knapsack -/

section MultipleChoice
variable {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι] [DecidableEq κ]

/-- Savings of a fractional multiple-choice allocation `x : ι → κ → ℝ` relative to
the high-byte int8 baseline. -/
noncomputable def multiSavings (r : ι → κ → ℝ) (x : ι → κ → ℝ) : ℝ :=
  ∑ i, ∑ k, r i k * x i k

/-- Surrogate loss of a fractional multiple-choice allocation. -/
noncomputable def multiLoss (l : ι → κ → ℝ) (x : ι → κ → ℝ) : ℝ :=
  ∑ i, ∑ k, l i k * x i k

/-- Savings of a deterministic choice `a : ι → κ`. -/
noncomputable def choiceSavings (r : ι → κ → ℝ) (a : ι → κ) : ℝ :=
  ∑ i, r i (a i)

/-- Surrogate loss of a deterministic choice `a : ι → κ`. -/
noncomputable def choiceLoss (l : ι → κ → ℝ) (a : ι → κ) : ℝ :=
  ∑ i, l i (a i)

/-- **Multiple-choice LP optimality certificate.**  A fractional allocation `y` whose
support lies on a supporting line `m i + lam * r i k = l i k` (the exposed face of each
unit's lower convex hull of `(savings, loss)` points) and whose savings equal the target
`S` minimizes surrogate loss among all fractional allocations with savings at least
`S`.  This is the LP relaxation of the multiple-choice knapsack: each unit may mix its
lower-hull vertices, and only modes on the exposed lower-hull face at slope `lam` can be
used. -/
theorem supporting_line_optimal
    (r l : ι → κ → ℝ) (lam : ℝ) (hlam : 0 ≤ lam) (m : ι → ℝ) (S : ℝ)
    (hsup : ∀ i k, m i + lam * r i k ≤ l i k)
    (y : ι → κ → ℝ) (hy0 : ∀ i k, 0 ≤ y i k)
    (hy1 : ∀ i, ∑ k, y i k = 1)
    (hyS : multiSavings r y = S)
    (hy_eq : ∑ i, ∑ k, (l i k - (m i + lam * r i k)) * y i k = 0)
    (x : ι → κ → ℝ) (hx0 : ∀ i k, 0 ≤ x i k)
    (hx1 : ∀ i, ∑ k, x i k = 1)
    (hxS : S ≤ multiSavings r x) :
    multiLoss l y ≤ multiLoss l x := by
  classical
  have hdecomp : ∀ z : ι → κ → ℝ, (∀ i, ∑ k, z i k = 1) →
      multiLoss l z =
        (∑ i, m i) + lam * multiSavings r z +
          ∑ i, ∑ k, (l i k - (m i + lam * r i k)) * z i k := by
    intro z hz
    unfold multiLoss multiSavings
    have hrow : ∀ i, ∑ k, l i k * z i k =
        m i * (∑ k, z i k) + lam * (∑ k, r i k * z i k) +
          ∑ k, (l i k - (m i + lam * r i k)) * z i k := by
      intro i
      have h1 : ∑ k, l i k * z i k =
          ∑ k, (m i * z i k + lam * (r i k * z i k) +
            (l i k - (m i + lam * r i k)) * z i k) := by
        refine Finset.sum_congr rfl fun k _ => by ring
      rw [h1, Finset.sum_add_distrib, Finset.sum_add_distrib,
        ← Finset.mul_sum, ← Finset.mul_sum]
    simp_rw [hrow, hz, mul_one]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hDx_nonneg : 0 ≤ ∑ i, ∑ k, (l i k - (m i + lam * r i k)) * x i k := by
    apply Finset.sum_nonneg
    intro i _
    apply Finset.sum_nonneg
    intro k _
    exact mul_nonneg (by linarith [hsup i k]) (hx0 i k)
  have hly : multiLoss l y = (∑ i, m i) + lam * S := by
    rw [hdecomp y hy1, hyS, hy_eq]
    ring
  have hlx : multiLoss l x =
      (∑ i, m i) + lam * multiSavings r x +
        ∑ i, ∑ k, (l i k - (m i + lam * r i k)) * x i k := hdecomp x hx1
  have hlambda : lam * S ≤ lam * multiSavings r x :=
    mul_le_mul_of_nonneg_left hxS hlam
  rw [hly, hlx]
  linarith

/-- Equality modes of a supporting line are exactly the exposed lower-hull face; every
mode used with positive fractional weight has zero slack. -/
theorem supporting_line_support_on_hull
    (r l : ι → κ → ℝ) (lam : ℝ) (m : ι → ℝ)
    (hsup : ∀ i k, m i + lam * r i k ≤ l i k)
    (y : ι → κ → ℝ) (hy0 : ∀ i k, 0 ≤ y i k)
    (hy_eq : ∑ i, ∑ k, (l i k - (m i + lam * r i k)) * y i k = 0)
    (i : ι) (k : κ) (hyk : 0 < y i k) :
    l i k = m i + lam * r i k := by
  classical
  have hterm_nonneg : ∀ p ∈ (Finset.univ : Finset (ι × κ)),
      0 ≤ (l p.1 p.2 - (m p.1 + lam * r p.1 p.2)) * y p.1 p.2 := by
    intro p _
    exact mul_nonneg (by linarith [hsup p.1 p.2]) (hy0 p.1 p.2)
  have hflat : ∑ p : ι × κ, (l p.1 p.2 - (m p.1 + lam * r p.1 p.2)) * y p.1 p.2 = 0 := by
    simpa [Finset.sum_product, Fintype.sum_prod_type] using hy_eq
  have hzero := (Finset.sum_eq_zero_iff_of_nonneg hterm_nonneg).mp hflat (i, k) (by simp)
  have hnonneg : 0 ≤ l i k - (m i + lam * r i k) := by linarith [hsup i k]
  have := mul_eq_zero.mp hzero
  rcases this with h | h
  · linarith
  · exact absurd h (ne_of_gt hyk)

/-- Sum of a function weighted on two distinct modes `a`, `b`. -/
theorem sum_two_modes (f : κ → ℝ) (a b : κ) (hab : a ≠ b) (t : ℝ) :
    ∑ k, f k * (if k = a then t else if k = b then 1 - t else 0) =
      t * f a + (1 - t) * f b := by
  classical
  have hfun : (fun k => f k * (if k = a then t else if k = b then 1 - t else 0)) =
      fun k => (if k = a then t * f a else 0) + (if k = b then (1 - t) * f b else 0) := by
    funext k
    have hba : ¬ b = a := fun h => hab h.symm
    by_cases hka : k = a
    · have hkb : k ≠ b := fun h => hab (hka.symm.trans h)
      simp [hka, hkb, hab]
      ring
    · by_cases hkb : k = b
      · simp [hka, hkb, hba]
        ring
      · simp [hka, hkb]
  rw [hfun, Finset.sum_add_distrib]
  have h1 : ∑ k, (if k = a then t * f a else (0 : ℝ)) = t * f a := by
    rw [Finset.sum_ite_eq']
    simp
  have h2 : ∑ k, (if k = b then (1 - t) * f b else (0 : ℝ)) = (1 - t) * f b := by
    rw [Finset.sum_ite_eq']
    simp
  rw [h1, h2]

/-- **Multiple-choice integer rounding gap.**  At a basic LP optimum only one unit can be
fractional; if unit `j` mixes lower-hull modes `a` and `b` (with `a` having at least as
much saving), rounding the unit to `a` preserves feasibility and raises loss by at most
the hull-edge loss `l j a - l j b`.  Thus the integer optimum is at most the LP optimum
plus the largest lower-hull edge loss, the multiple-choice analogue of the one-item
integer gap.  The LP lower bound uses the supporting-line certificate on the pure-mode
allocation and the mixed support. -/
theorem multichoice_rounding_gap
    (r l : ι → κ → ℝ) (lam : ℝ) (hlam : 0 ≤ lam) (m : ι → ℝ) (S : ℝ)
    (hsup : ∀ i k, m i + lam * r i k ≤ l i k)
    (sel : ι → κ) (j : ι) (a b : κ) (t : ℝ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (hab : a ≠ b) (hr : r j b ≤ r j a)
    (hsel_eq : ∀ i k, i ≠ j → sel i = k → l i k = m i + lam * r i k)
    (ha_eq : l j a = m j + lam * r j a)
    (hb_eq : l j b = m j + lam * r j b) :
    let y : ι → κ → ℝ := fun i k =>
      if i = j then (if k = a then t else if k = b then 1 - t else 0)
      else if k = sel i then 1 else 0
    let z : ι → κ := fun i => if i = j then a else sel i
    (∀ i, ∑ k, y i k = 1) ∧
      (∀ i k, 0 ≤ y i k) ∧
      choiceSavings r z ≥ multiSavings r y ∧
      choiceLoss l z ≤ multiLoss l y + (l j a - l j b) ∧
      (∀ x : ι → κ → ℝ, (∀ i k, 0 ≤ x i k) → (∀ i, ∑ k, x i k = 1) →
        multiSavings r y ≤ multiSavings r x → multiLoss l y ≤ multiLoss l x) := by
  intro y z
  classical
  have hsplit : ∀ g : ι → ℝ, ∑ i, g i = g j + ∑ i ∈ Finset.univ.erase j, g i := by
    intro g
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
  have hy0 : ∀ i k, 0 ≤ y i k := by
    intro i k
    by_cases hij : i = j
    · rw [hij]
      unfold y
      simp only [↓reduceIte]
      by_cases hka : k = a
      · simp [hka, ht0]
      · by_cases hkb : k = b
        · have hba : ¬ b = a := fun h => hab h.symm
          simp [hka, hkb, hba]
          linarith
        · simp [hka, hkb]
    · unfold y
      simp only [hij, if_false]
      by_cases hk : k = sel i
      · simp [hk]
      · simp [hk]
  have hy1 : ∀ i, ∑ k, y i k = 1 := by
    intro i
    by_cases hij : i = j
    · rw [hij]
      have hrow : (∑ k, y j k) =
          ∑ k, (if k = a then t else if k = b then 1 - t else 0) := by
        apply Finset.sum_congr rfl
        intro k _
        simp [y]
      rw [hrow]
      have h2 : (∑ k, (if k = a then t else if k = b then 1 - t else 0)) = 1 := by
        have h := sum_two_modes (fun _ : κ => (1 : ℝ)) a b hab t
        simpa using h
      rw [h2]
    · have hrow : (∑ k, y i k) = ∑ k, (if k = sel i then (1 : ℝ) else 0) := by
        apply Finset.sum_congr rfl
        intro k _
        simp [y, hij]
      rw [hrow]
      rw [Finset.sum_ite_eq']
      simp
  have hy_sum : ∀ f : ι → κ → ℝ,
      ∑ i, ∑ k, f i k * y i k =
        (∑ i ∈ Finset.univ.erase j, f i (sel i)) +
          (t * f j a + (1 - t) * f j b) := by
    intro f
    rw [hsplit (fun i => ∑ k, f i k * y i k)]
    have hj : (∑ k, f j k * y j k) = t * f j a + (1 - t) * f j b := by
      have hrow : (∑ k, f j k * y j k) =
          ∑ k, f j k * (if k = a then t else if k = b then 1 - t else 0) := by
        apply Finset.sum_congr rfl
        intro k _
        simp [y]
      rw [hrow]
      exact sum_two_modes (fun k => f j k) a b hab t
    have ho : (∑ i ∈ Finset.univ.erase j, ∑ k, f i k * y i k) =
        ∑ i ∈ Finset.univ.erase j, f i (sel i) := by
      apply Finset.sum_congr rfl
      intro i hi
      have hij : i ≠ j := Finset.ne_of_mem_erase hi
      have hrow : (∑ k, f i k * y i k) =
          ∑ k, (if k = sel i then f i k else (0 : ℝ)) := by
        apply Finset.sum_congr rfl
        intro k _
        by_cases hk : k = sel i
        · simp [y, hij, hk]
        · simp [y, hij, hk]
      rw [hrow, Finset.sum_ite_eq']
      simp
    rw [hj, ho]
    ring
  have hz_sum : ∀ f : ι → κ → ℝ,
      ∑ i, f i (z i) =
        (∑ i ∈ Finset.univ.erase j, f i (sel i)) + f j a := by
    intro f
    rw [hsplit (fun i => f i (z i))]
    have hj : f j (z j) = f j a := by simp [z]
    have ho : (∑ i ∈ Finset.univ.erase j, f i (z i)) =
        ∑ i ∈ Finset.univ.erase j, f i (sel i) := by
      apply Finset.sum_congr rfl
      intro i hi
      have hij : i ≠ j := Finset.ne_of_mem_erase hi
      simp [z, hij]
    rw [hj, ho]
    ring
  have hsave_y : multiSavings r y =
      (∑ i ∈ Finset.univ.erase j, r i (sel i)) +
        (t * r j a + (1 - t) * r j b) := by
    simpa [multiSavings] using hy_sum r
  have hsave_z : choiceSavings r z =
      (∑ i ∈ Finset.univ.erase j, r i (sel i)) + r j a := by
    simpa [choiceSavings] using hz_sum r
  have hfeas : choiceSavings r z ≥ multiSavings r y := by
    rw [hsave_z, hsave_y]
    have hw : t * r j a + (1 - t) * r j b ≤ r j a := by
      have hdiff : 0 ≤ r j a - r j b := by linarith
      have h1 : 0 ≤ (1 - t) * (r j a - r j b) := mul_nonneg (by linarith) hdiff
      nlinarith
    linarith
  have hloss_y : multiLoss l y =
      (∑ i ∈ Finset.univ.erase j, l i (sel i)) +
        (t * l j a + (1 - t) * l j b) := by
    simpa [multiLoss] using hy_sum l
  have hloss_z : choiceLoss l z =
      (∑ i ∈ Finset.univ.erase j, l i (sel i)) + l j a := by
    simpa [choiceLoss] using hz_sum l
  have hla : l j a - l j b = lam * (r j a - r j b) := by
    rw [ha_eq, hb_eq]; ring
  have hdl_nonneg : 0 ≤ l j a - l j b := by
    rw [hla]
    exact mul_nonneg hlam (by linarith)
  have hgap : choiceLoss l z ≤ multiLoss l y + (l j a - l j b) := by
    rw [hloss_z, hloss_y]
    have h1 : (1 - t) * (l j a - l j b) ≤ 1 * (l j a - l j b) :=
      mul_le_mul_of_nonneg_right (by linarith) hdl_nonneg
    have h2 : (1 - t) * (l j a - l j b) ≤ l j a - l j b := by
      simpa using h1
    have : l j a - (t * l j a + (1 - t) * l j b) = (1 - t) * (l j a - l j b) := by ring
    linarith
  have hy_eq : ∑ i, ∑ k, (l i k - (m i + lam * r i k)) * y i k = 0 := by
    have hsum := hy_sum (fun i k => l i k - (m i + lam * r i k))
    have hother : (∑ i ∈ Finset.univ.erase j,
        (l i (sel i) - (m i + lam * r i (sel i)))) = 0 := by
      apply Finset.sum_eq_zero
      intro i hi
      have hij : i ≠ j := Finset.ne_of_mem_erase hi
      rw [hsel_eq i (sel i) hij rfl]
      ring
    have ha0 : l j a - (m j + lam * r j a) = 0 := by linarith
    have hb0 : l j b - (m j + lam * r j b) = 0 := by linarith
    rw [hsum, hother, ha0, hb0]
    ring
  have hLP := supporting_line_optimal r l lam hlam m (multiSavings r y) hsup y
    hy0 hy1 rfl hy_eq
  refine ⟨hy1, hy0, hfeas, hgap, ?_⟩
  intro x hx0 hx1 hxS
  exact hLP x hx0 hx1 hxS

/-- **Robustness carries over to any number of choices.**  Allocating by estimated
per-unit sensitivities within a factor `r` of the true sensitivities bounds the true
surrogate loss of the estimated-optimal deterministic choice by `r^2` times any
reference choice, for arbitrary finite mode sets. -/
theorem multichoice_robust_loss
    (s shat : ι → ℝ) (D : ι → κ → ℝ) (hs : ∀ i, 0 < s i)
    (hD : ∀ i k, 0 ≤ D i k) (r : ℝ) (hr : 0 < r) (hr1 : 1 ≤ r)
    (hlo : ∀ i, 1 / r ≤ shat i / s i) (hhi : ∀ i, shat i / s i ≤ r)
    (a b : ι → κ)
    (hmin : ∑ i, shat i * D i (a i) ≤ ∑ i, shat i * D i (b i)) :
    ∑ i, s i * D i (a i) ≤ r ^ 2 * ∑ i, s i * D i (b i) := by
  classical
  have hm_le : ∀ i, s i * D i (a i) ≤ r * (shat i * D i (a i)) := by
    intro i
    have hsle : s i ≤ r * shat i := by
      have h1 : (1 / r) * s i ≤ shat i := by
        calc (1 / r) * s i ≤ (shat i / s i) * s i :=
              mul_le_mul_of_nonneg_right (hlo i) (hs i).le
          _ = shat i := by field_simp [(hs i).ne']
      have h1' : s i / r ≤ shat i := by
        calc s i / r = (1 / r) * s i := by ring
          _ ≤ shat i := h1
      have h2 := (div_le_iff₀ hr).mp h1'
      simpa [mul_comm] using h2
    calc s i * D i (a i) ≤ (r * shat i) * D i (a i) :=
          mul_le_mul_of_nonneg_right hsle (hD i (a i))
      _ = r * (shat i * D i (a i)) := by ring
  have hmhat_le : ∀ i, shat i * D i (b i) ≤ r * (s i * D i (b i)) := by
    intro i
    have hle : shat i ≤ r * s i := by
      have := (div_le_iff₀ (hs i)).mp (hhi i)
      linarith
    calc shat i * D i (b i) ≤ (r * s i) * D i (b i) :=
          mul_le_mul_of_nonneg_right hle (hD i (b i))
      _ = r * (s i * D i (b i)) := by ring
  have hSle : ∑ i, s i * D i (a i) ≤
      r * ∑ i, shat i * D i (a i) := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => hm_le i
  have hB : ∑ i, shat i * D i (b i) ≤
      r * ∑ i, s i * D i (b i) := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => hmhat_le i
  calc
    ∑ i, s i * D i (a i) ≤ r * ∑ i, shat i * D i (a i) := hSle
    _ ≤ r * ∑ i, shat i * D i (b i) := by
        exact mul_le_mul_of_nonneg_left hmin hr.le
    _ ≤ r * (r * ∑ i, s i * D i (b i)) := by
        exact mul_le_mul_of_nonneg_left hB hr.le
    _ = r ^ 2 * ∑ i, s i * D i (b i) := by ring

/-- If several modes lie on a lower-hull edge, mixing them fractionally is represented
by the hull segments; `fractional_greedy_optimal` and `integer_opt_le_lp_add_max` apply
to the global list of hull segments by substitution (each segment has saving weight
`w = Δbytes` and marginal loss `d = Δloss`, and within one unit hull convexity orders
segment slopes monotonically so the prefix constraint on a unit is automatic).  This
records the reduction explicitly as a formula. -/
theorem hull_segment_cost (c0 c1 l0 l1 : ℝ) (θ : ℝ) (hc : c1 ≠ c0) :
    (1 - θ) * l0 + θ * l1 =
      l0 + ((l1 - l0) / (c1 - c0)) * ((1 - θ) * c0 + θ * c1 - c0) := by
  field_simp [sub_ne_zero.mpr hc]
  ring

end MultipleChoice

/-! ## Split-row GEMV up to output permutation -/

section RowSplit
open STCQuant.DecodeFusion

variable {R P Q K : Type*} [Fintype K]

/-- A contiguous two-block row split with output permutation `perm : R ≃ P ⊕ Q`.
The first block uses int4 rows and the second int8 rows; per-row scales are carried by
`s`.  Applying the split GEMV blockwise equals the original scaled GEMV after mapping
each block element back to its original row.  This is `stacked_gemv` reindexed by
`perm`: the sum type is the contiguous storage order and `perm.symm` is the index map. -/
theorem row_split_gemv
    (perm : R ≃ P ⊕ Q) (W : R → K → ℝ) (s : R → ℝ) (x : K → ℝ) :
    (fun r => s r * gemv W x r) =
      fun r => Sum.elim
        (fun p => s (perm.symm (Sum.inl p)) *
          gemv (fun p k => W (perm.symm (Sum.inl p)) k) x p)
        (fun q => s (perm.symm (Sum.inr q)) *
          gemv (fun q k => W (perm.symm (Sum.inr q)) k) x q)
        (perm r) := by
  funext r
  let W₁ : P → K → ℝ := fun p k => W (perm.symm (Sum.inl p)) k
  let W₂ : Q → K → ℝ := fun q k => W (perm.symm (Sum.inr q)) k
  let s₁ : P → ℝ := fun p => s (perm.symm (Sum.inl p))
  let s₂ : Q → ℝ := fun q => s (perm.symm (Sum.inr q))
  have h := congrFun (stacked_gemv W₁ W₂ s₁ s₂ x) (perm r)
  have hpt : Sum.elim s₁ s₂ (perm r) * gemv (Sum.elim W₁ W₂) x (perm r) =
      s r * gemv W x r := by
    cases hperm : perm r with
    | inl p =>
      have hp : perm.symm (Sum.inl p) = r := by
        rw [← hperm, Equiv.symm_apply_apply]
      have hse : s₁ p = s r := by simp [s₁, hp]
      have hWe : W₁ p = W r := by funext k; simp [W₁, hp]
      change s₁ p * gemv W₁ x p = s r * gemv W x r
      rw [hse]
      unfold gemv
      rw [hWe]
    | inr q =>
      have hq : perm.symm (Sum.inr q) = r := by
        rw [← hperm, Equiv.symm_apply_apply]
      have hse : s₂ q = s r := by simp [s₂, hq]
      have hWe : W₂ q = W r := by funext k; simp [W₂, hq]
      change s₂ q * gemv W₂ x q = s r * gemv W x r
      rw [hse]
      unfold gemv
      rw [hWe]
  rw [← hpt]
  simpa [s₁, W₁, s₂, W₂] using h

end RowSplit

end STCQuant.MixAlloc
