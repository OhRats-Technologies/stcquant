/-
  OPQ/DPAlloc.lean
  Exact Discrete Rate Allocation: Greedy Marginal-Gain Optimality (No DP Needed).

  Model: modes `i : Fin M` with distortion coefficients `γ i > 0`, rate quantum factor
  `ρ = 4^{-h} ∈ (0, 1)`, integer quantum counts `k i ∈ ℕ`, total budget `∑ i, k i ≤ N`,
  separable geometric distortion `D(k) = ∑ i, γ i * ρ^(k i)`. (In rate units the quantum
  is `h` bits, so `γ i * ρ^(k i) = γ i * 4^{-(h * k i)}`.)

  Main results:
    1. `swap_one_quantum_strictly_reduces`: if some mode's next-quantum gain strictly
       exceeds another mode's last-quantum gain, moving one quantum strictly reduces `D`
       (exchange argument), preserving the total quantum count.
    2. `equalized_is_optimal`: a marginal-equalized allocation (all next-quantum levels
       `γ i * ρ^(k i)` at most all last-quantum levels `γ j * ρ^(k j - 1)`) is optimal
       among all allocations within budget, via a price-band telescoping inequality.
    3. `greedySeq_marginalEqualized`: every prefix of the greedy marginal-gain process
       (award each quantum to the mode with the largest next gain) is marginal-equalized.
    4. `greedy_is_optimal` / `discrete_optimum_characterization`: greedy attains the exact
       discrete optimum; conversely every full-budget optimum is marginal-equalized.
       Hence dynamic programming is unnecessary for separable geometric allocation.
    5. Regret vs continuous water-filling: `greedy_regret_le_four_pow` bounds the discrete
       optimum by `4^h` times any continuous allocation's distortion (floor rounding),
       in particular `4^h` times the KKT optimum of `kkt_nonneg_waterfilling_optimal`;
       `quantum_pair_snapping_factor` identifies the two-mode pair-snapping factor as
       `cosh(h * ln 2)` (rate error `h/2`, not `h/4`).
-/
import Mathlib
import STCQuant.SpectralWaterFilling

namespace OPQ.DPAlloc

open Finset

/-- Separable geometric discrete distortion `∑ i, γ i * ρ^(k i)`. -/
noncomputable def discDistortion {M : ℕ} (γ : Fin M → ℝ) (ρ : ℝ) (k : Fin M → ℕ) : ℝ :=
  ∑ i, γ i * ρ ^ (k i)

/-- Marginal equalization: every mode's next-quantum level `γ i * ρ^(k i)` is at most
every allocated mode's last-quantum level `γ j * ρ^(k j - 1)`. (True marginal gains are
these levels times the common factor `1 - ρ > 0`.) -/
def MarginalEqualized {M : ℕ} (γ : Fin M → ℝ) (ρ : ℝ) (k : Fin M → ℕ) : Prop :=
  ∀ i j : Fin M, k j ≠ 0 → γ i * ρ ^ (k i) ≤ γ j * ρ ^ (k j - 1)

/-! ### Auxiliary sums over `Function.update` -/

lemma sum_update_real {M : ℕ} (f : Fin M → ℝ) (i : Fin M) (b : ℝ) :
    (∑ t, Function.update f i b t) = (∑ t, f t) - f i + b := by
  rw [Finset.sum_update_of_mem (Finset.mem_univ i), Finset.sdiff_singleton_eq_erase]
  linarith [Finset.add_sum_erase Finset.univ f (Finset.mem_univ i)]

lemma sum_update_nat {M : ℕ} (f : Fin M → ℕ) (i : Fin M) (b : ℕ) :
    (∑ t, Function.update f i b t) + f i = (∑ t, f t) + b := by
  rw [Finset.sum_update_of_mem (Finset.mem_univ i), Finset.sdiff_singleton_eq_erase]
  have := Finset.add_sum_erase Finset.univ f (Finset.mem_univ i)
  omega

/-! ### Geometric telescoping lemmas (one-sided marginal bounds) -/

/-- Upper bound on the gain of `d` extra quanta: each marginal gain is at most the
first (`γ * ρ^k * (1 - ρ)`), by geometric decay. -/
lemma geom_gain_le {γ ρ : ℝ} (hγ : 0 ≤ γ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) (k d : ℕ) :
    γ * ρ ^ k - γ * ρ ^ (k + d) ≤ (d : ℝ) * (γ * ρ ^ k * (1 - ρ)) := by
  induction d with
  | zero => simp
  | succ d ih =>
    have hstep : γ * ρ ^ (k + d) - γ * ρ ^ (k + d + 1) = γ * ρ ^ (k + d) * (1 - ρ) := by
      rw [pow_succ]; ring
    have hle : γ * ρ ^ (k + d) * (1 - ρ) ≤ γ * ρ ^ k * (1 - ρ) := by
      have hpow := pow_le_pow_of_le_one hρ0 hρ1 (Nat.le_add_right k d)
      have hmul := mul_le_mul_of_nonneg_left hpow hγ
      exact mul_le_mul_of_nonneg_right hmul (by linarith)
    calc γ * ρ ^ k - γ * ρ ^ (k + (d + 1))
        = (γ * ρ ^ k - γ * ρ ^ (k + d)) + (γ * ρ ^ (k + d) - γ * ρ ^ (k + d + 1)) := by
          rw [show k + (d + 1) = k + d + 1 by ring]; ring
      _ ≤ (d : ℝ) * (γ * ρ ^ k * (1 - ρ)) + γ * ρ ^ k * (1 - ρ) :=
          add_le_add ih ((le_of_eq hstep).trans hle)
      _ = ((d + 1 : ℕ) : ℝ) * (γ * ρ ^ k * (1 - ρ)) := by push_cast; ring

/-- Lower bound on the loss of removing `d` quanta: each marginal loss is at least the
last (`γ * ρ^(t + d - 1) * (1 - ρ)`), by geometric decay. -/
lemma geom_gain_ge {γ ρ : ℝ} (hγ : 0 ≤ γ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) (t d : ℕ) :
    (d : ℝ) * (γ * ρ ^ (t + d - 1) * (1 - ρ)) ≤ γ * ρ ^ t - γ * ρ ^ (t + d) := by
  induction d with
  | zero => simp
  | succ d ih =>
    have hexp : t + (d + 1) - 1 = t + d := by omega
    rw [hexp]
    have hstep : γ * ρ ^ (t + d) - γ * ρ ^ (t + (d + 1)) = γ * ρ ^ (t + d) * (1 - ρ) := by
      rw [show t + (d + 1) = (t + d) + 1 by ring, pow_succ]; ring
    have hle : γ * ρ ^ (t + d) * (1 - ρ) ≤ γ * ρ ^ (t + d - 1) * (1 - ρ) := by
      have hpow := pow_le_pow_of_le_one hρ0 hρ1 (m := t + d - 1) (n := t + d) (by omega)
      have hmul := mul_le_mul_of_nonneg_left hpow hγ
      exact mul_le_mul_of_nonneg_right hmul (by linarith)
    calc ((d + 1 : ℕ) : ℝ) * (γ * ρ ^ (t + d) * (1 - ρ))
        = (d : ℝ) * (γ * ρ ^ (t + d) * (1 - ρ)) + γ * ρ ^ (t + d) * (1 - ρ) := by
          push_cast; ring
      _ ≤ (d : ℝ) * (γ * ρ ^ (t + d - 1) * (1 - ρ)) + γ * ρ ^ (t + d) * (1 - ρ) :=
          add_le_add (mul_le_mul_of_nonneg_left hle (Nat.cast_nonneg d)) le_rfl
      _ ≤ (γ * ρ ^ t - γ * ρ ^ (t + d)) + (γ * ρ ^ (t + d) - γ * ρ ^ (t + (d + 1))) :=
          add_le_add ih (le_of_eq hstep.symm)
      _ = γ * ρ ^ t - γ * ρ ^ (t + (d + 1)) := by ring

/-! ### 1. Exchange argument: one-quantum swap strictly reduces distortion -/

/-- **Exchange / swap lemma**: if mode `j`'s last-quantum level is strictly below mode
`i`'s next-quantum level, moving one quantum from `j` to `i` strictly reduces distortion
and preserves the total quantum count. Hence no non-marginal-equalized allocation is
optimal at full budget. -/
theorem swap_one_quantum_strictly_reduces {M : ℕ} {γ : Fin M → ℝ} {ρ : ℝ}
    (hγ : ∀ i, 0 < γ i) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (k : Fin M → ℕ) {i j : Fin M}
    (hij : i ≠ j) (hj : k j ≠ 0)
    (h : γ j * ρ ^ (k j - 1) < γ i * ρ ^ (k i)) :
    discDistortion γ ρ (Function.update (Function.update k j (k j - 1)) i (k i + 1)) <
      discDistortion γ ρ k ∧
    (∑ t, (Function.update (Function.update k j (k j - 1)) i (k i + 1)) t) = ∑ t, k t := by
  have hkj : 0 < k j := Nat.pos_of_ne_zero hj
  have hki : (Function.update k j (k j - 1)) i = k i := Function.update_of_ne hij _ _
  -- Budget preservation.
  have hS1 := sum_update_nat k j (k j - 1)
  have hS2 := sum_update_nat (Function.update k j (k j - 1)) i (k i + 1)
  rw [hki] at hS2
  have hbudget : (∑ t, (Function.update (Function.update k j (k j - 1)) i (k i + 1)) t) =
      ∑ t, k t := by omega
  refine ⟨?_, hbudget⟩
  -- Distortion change is `(1 - ρ) * (last level of j - next level of i) < 0`.
  have hfun : (fun t => γ t * ρ ^ ((Function.update (Function.update k j (k j - 1)) i (k i + 1)) t)) =
      Function.update (Function.update (fun t => γ t * ρ ^ (k t)) j (γ j * ρ ^ (k j - 1))) i
        (γ i * ρ ^ (k i + 1)) := by
    funext t
    by_cases hti : t = i
    · subst hti
      simp
    · by_cases htj : t = j
      · subst htj
        simp [hti]
      · simp [hti, htj]
  have hD2 : discDistortion γ ρ (Function.update (Function.update k j (k j - 1)) i (k i + 1)) =
      discDistortion γ ρ k - γ j * ρ ^ (k j) + γ j * ρ ^ (k j - 1)
        - γ i * ρ ^ (k i) + γ i * ρ ^ (k i + 1) := by
    unfold discDistortion
    rw [hfun, sum_update_real, sum_update_real, Function.update_of_ne hij]
  have e1 : ρ ^ (k j) = ρ ^ (k j - 1) * ρ := by
    conv_lhs => rw [← Nat.sub_add_cancel hkj]
    rw [pow_succ]
  have e2 : ρ ^ (k i + 1) = ρ ^ (k i) * ρ := pow_succ ρ (k i)
  rw [hD2, e1, e2]
  have hlt := mul_lt_mul_of_pos_right h (sub_pos.mpr hρ1)
  nlinarith [hlt]

/-! ### 2. Marginal-equalized allocations are optimal (price-band argument) -/

/-- **Price-band optimality**: a marginal-equalized allocation minimizes distortion among
all allocations within budget. Proof: pick a price `λ` between the largest next-quantum
level and the smallest last-quantum level; each coordinate obeys
`γ ρ^{l} ≥ γ ρ^{k} + (1 - ρ) λ (k - l)`, and summing telescopes to the budget gap. -/
theorem equalized_is_optimal {M : ℕ} {γ : Fin M → ℝ} {ρ : ℝ}
    (hγ : ∀ i, 0 < γ i) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) {k : Fin M → ℕ}
    (hEq : MarginalEqualized γ ρ k) (l : Fin M → ℕ)
    (hbudget : ∑ i, l i ≤ ∑ i, k i) :
    discDistortion γ ρ k ≤ discDistortion γ ρ l := by
  by_cases hall : ∀ j, k j = 0
  · have hl0 : ∀ i, l i = 0 := by
      have hsumk : ∑ i, k i = 0 := Finset.sum_eq_zero (fun i _ => hall i)
      have hsuml : ∑ i, l i = 0 := by omega
      exact fun i => (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => Nat.zero_le (l i))).mp
        hsuml i (Finset.mem_univ i)
    have hlk : l = k := funext (fun i => by rw [hl0 i, hall i])
    rw [hlk]
  · push Not at hall
    obtain ⟨j0, hj0⟩ := hall
    haveI : Nonempty (Fin M) := ⟨j0⟩
    obtain ⟨i0, -, hi0⟩ := Finset.exists_max_image Finset.univ (fun i => γ i * ρ ^ (k i))
      Finset.univ_nonempty
    set lam := γ i0 * ρ ^ (k i0) with hlamdef
    have hlam_pos : 0 < lam := mul_pos (hγ i0) (pow_pos hρ0 _)
    have hupper : ∀ i, γ i * ρ ^ (k i) ≤ lam := fun i => hi0 i (Finset.mem_univ i)
    have hlower : ∀ j, k j ≠ 0 → lam ≤ γ j * ρ ^ (k j - 1) := fun j hj => hEq i0 j hj
    set c := lam * (1 - ρ) with hcdef
    have hc : 0 ≤ c := mul_nonneg hlam_pos.le (by linarith)
    have hmode : ∀ i, γ i * ρ ^ (k i) + c * ((k i : ℝ) - (l i : ℝ)) ≤ γ i * ρ ^ (l i) := by
      intro i
      rcases le_total (l i) (k i) with hle | hle
      · by_cases heq : l i = k i
        · rw [heq]; simp
        · obtain ⟨d, hd⟩ : ∃ d, k i = l i + d := ⟨k i - l i, by omega⟩
          have hdpos : 0 < d := by omega
          have hki : k i ≠ 0 := by omega
          have hge := geom_gain_ge (hγ i).le hρ0.le hρ1.le (l i) d
          rw [← hd] at hge
          have hcle : c ≤ γ i * ρ ^ (k i - 1) * (1 - ρ) :=
            mul_le_mul_of_nonneg_right (hlower i hki) (by linarith)
          have hmul := mul_le_mul_of_nonneg_left hcle (Nat.cast_nonneg d)
          have hcast : (k i : ℝ) - (l i : ℝ) = (d : ℝ) := by rw [hd]; push_cast; ring
          rw [hcast]
          linarith [hge, hmul]
      · obtain ⟨d, hd⟩ : ∃ d, l i = k i + d := ⟨l i - k i, by omega⟩
        have hle2 := geom_gain_le (hγ i).le hρ0.le hρ1.le (k i) d
        rw [← hd] at hle2
        have hcle : γ i * ρ ^ (k i) * (1 - ρ) ≤ c :=
          mul_le_mul_of_nonneg_right (hupper i) (by linarith)
        have hmul := mul_le_mul_of_nonneg_left hcle (Nat.cast_nonneg d)
        have hcast : (k i : ℝ) - (l i : ℝ) = -(d : ℝ) := by rw [hd]; push_cast; ring
        rw [hcast]
        linarith [hle2, hmul]
    have hsum := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => hmode i)
    rw [Finset.sum_add_distrib] at hsum
    have hcastsum : ∑ i, c * ((k i : ℝ) - (l i : ℝ)) =
        c * (((∑ i, k i : ℕ) : ℝ) - ((∑ i, l i : ℕ) : ℝ)) := by
      rw [← Finset.mul_sum]
      congr 1
      rw [Nat.cast_sum, Nat.cast_sum, Finset.sum_sub_distrib]
    rw [hcastsum] at hsum
    have hdiff : (0 : ℝ) ≤ c * (((∑ i, k i : ℕ) : ℝ) - ((∑ i, l i : ℕ) : ℝ)) :=
      mul_nonneg hc (sub_nonneg.mpr (by exact_mod_cast hbudget))
    unfold discDistortion
    linarith

/-- **Necessity**: every budget-feasible optimum is marginal-equalized (contrapositive of
the exchange lemma; the diagonal case `i = j` is impossible by geometric decay). -/
theorem optimal_is_marginal_equalized {M : ℕ} {γ : Fin M → ℝ} {ρ : ℝ}
    (hγ : ∀ i, 0 < γ i) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) {k : Fin M → ℕ} {N : ℕ}
    (hopt : ∀ l : Fin M → ℕ, ∑ i, l i ≤ N → discDistortion γ ρ k ≤ discDistortion γ ρ l)
    (hfull : ∑ i, k i ≤ N) :
    MarginalEqualized γ ρ k := by
  intro i j hj
  by_contra hnot
  push Not at hnot
  by_cases hij : i = j
  · subst hij
    have hpow := pow_le_pow_of_le_one hρ0.le hρ1.le (n := k i) (m := k i - 1) (Nat.sub_le _ _)
    have hmul := mul_le_mul_of_nonneg_left hpow (hγ i).le
    linarith
  · have hswap := swap_one_quantum_strictly_reduces hγ hρ0 hρ1 k hij hj hnot
    have hle := hopt _ (by rw [hswap.2]; exact hfull)
    linarith [hswap.1, hle]

/-! ### 3. The greedy marginal-gain process -/

/-- A mode attaining the largest next-quantum level `γ i * ρ^(k i)` (largest marginal gain,
the factor `1 - ρ` being common). -/
noncomputable def greedyMode {M : ℕ} [Nonempty (Fin M)] (γ : Fin M → ℝ) (ρ : ℝ)
    (k : Fin M → ℕ) : Fin M :=
  Classical.choose (Finset.exists_max_image Finset.univ (fun i => γ i * ρ ^ (k i))
    Finset.univ_nonempty)

lemma greedyMode_spec {M : ℕ} [Nonempty (Fin M)] (γ : Fin M → ℝ) (ρ : ℝ) (k : Fin M → ℕ)
    (a : Fin M) :
    γ a * ρ ^ (k a) ≤ γ (greedyMode γ ρ k) * ρ ^ (k (greedyMode γ ρ k)) := by
  have h := Classical.choose_spec (Finset.exists_max_image Finset.univ
    (fun i => γ i * ρ ^ (k i)) Finset.univ_nonempty)
  exact h.2 a (Finset.mem_univ a)

/-- Greedy allocation after `t` awards: start at zero and repeatedly award one quantum to
`greedyMode`. -/
noncomputable def greedySeq {M : ℕ} [Nonempty (Fin M)] (γ : Fin M → ℝ) (ρ : ℝ) :
    ℕ → (Fin M → ℕ)
  | 0 => fun _ => 0
  | t + 1 =>
      Function.update (greedySeq γ ρ t) (greedyMode γ ρ (greedySeq γ ρ t))
        (greedySeq γ ρ t (greedyMode γ ρ (greedySeq γ ρ t)) + 1)

lemma greedySeq_zero {M : ℕ} [Nonempty (Fin M)] (γ : Fin M → ℝ) (ρ : ℝ) :
    greedySeq γ ρ 0 = fun _ => 0 := rfl

lemma greedySeq_succ {M : ℕ} [Nonempty (Fin M)] (γ : Fin M → ℝ) (ρ : ℝ) (t : ℕ) :
    greedySeq γ ρ (t + 1) =
      Function.update (greedySeq γ ρ t) (greedyMode γ ρ (greedySeq γ ρ t))
        (greedySeq γ ρ t (greedyMode γ ρ (greedySeq γ ρ t)) + 1) := rfl

lemma greedySeq_sum {M : ℕ} [Nonempty (Fin M)] (γ : Fin M → ℝ) (ρ : ℝ) (t : ℕ) :
    ∑ i, greedySeq γ ρ t i = t := by
  induction t with
  | zero => simp [greedySeq_zero]
  | succ t ih =>
    rw [greedySeq_succ]
    have h := sum_update_nat (greedySeq γ ρ t) (greedyMode γ ρ (greedySeq γ ρ t))
      (greedySeq γ ρ t (greedyMode γ ρ (greedySeq γ ρ t)) + 1)
    omega

/-- **Greedy invariant**: every greedy prefix allocation is marginal-equalized. Induction:
the awarded mode's new last-quantum level dominates all next levels by the argmax choice;
other modes' equalization is inherited, using geometric decay for the awarded mode's new
next level. -/
lemma greedySeq_marginalEqualized {M : ℕ} [Nonempty (Fin M)] {γ : Fin M → ℝ} {ρ : ℝ}
    (hγ : ∀ i, 0 < γ i) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) (t : ℕ) :
    MarginalEqualized γ ρ (greedySeq γ ρ t) := by
  induction t with
  | zero =>
    intro i j hj
    rw [greedySeq_zero] at hj
    simp at hj
  | succ t ih =>
    intro a b hb
    rw [greedySeq_succ] at hb ⊢
    set i0 := greedyMode γ ρ (greedySeq γ ρ t) with hi0def
    have hmax : ∀ x, γ x * ρ ^ (greedySeq γ ρ t x) ≤
        γ i0 * ρ ^ (greedySeq γ ρ t i0) := fun x => greedyMode_spec γ ρ _ x
    have hpow_i0 : γ i0 * ρ ^ (greedySeq γ ρ t i0 + 1) ≤ γ i0 * ρ ^ (greedySeq γ ρ t i0) :=
      mul_le_mul_of_nonneg_left
        (pow_le_pow_of_le_one hρ0 hρ1 (Nat.le_succ _)) (hγ i0).le
    by_cases hb_eq : b = i0
    · subst hb_eq
      have hbb : (Function.update (greedySeq γ ρ t) i0 (greedySeq γ ρ t i0 + 1)) i0 - 1 =
          greedySeq γ ρ t i0 := by
        rw [Function.update_self]; exact Nat.add_sub_cancel _ _
      rw [hbb]
      by_cases ha_eq : a = i0
      · subst ha_eq
        rw [Function.update_self]
        exact hpow_i0
      · rw [Function.update_of_ne ha_eq]
        exact hmax a
    · have hbb : (Function.update (greedySeq γ ρ t) i0 (greedySeq γ ρ t i0 + 1)) b =
          greedySeq γ ρ t b := Function.update_of_ne hb_eq _ _
      have hb0 : greedySeq γ ρ t b ≠ 0 := by rwa [hbb] at hb
      rw [hbb]
      by_cases ha_eq : a = i0
      · subst ha_eq
        rw [Function.update_self]
        exact le_trans hpow_i0 (ih i0 b hb0)
      · rw [Function.update_of_ne ha_eq]
        exact ih a b hb0

/-! ### 4. Greedy attains the exact discrete optimum -/

/-- **Greedy optimality**: the greedy allocation after `N` awards exactly minimizes
separable geometric distortion over all allocations within budget `N`. No dynamic
programming is needed. -/
theorem greedy_is_optimal {M : ℕ} [Nonempty (Fin M)] {γ : Fin M → ℝ} {ρ : ℝ}
    (hγ : ∀ i, 0 < γ i) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (N : ℕ) (l : Fin M → ℕ)
    (hl : ∑ i, l i ≤ N) :
    discDistortion γ ρ (greedySeq γ ρ N) ≤ discDistortion γ ρ l :=
  equalized_is_optimal hγ hρ0 hρ1 (greedySeq_marginalEqualized hγ hρ0.le hρ1.le N) l
    (by rw [greedySeq_sum]; exact hl)

/-- **Discrete optimum characterization**: (i) greedy attains the optimum; (ii) greedy is
marginal-equalized; (iii) greedy spends the full budget; (iv) every feasible optimum is
marginal-equalized. Together: at full budget, optimality `↔` marginal equalization. -/
theorem discrete_optimum_characterization {M : ℕ} [Nonempty (Fin M)] {γ : Fin M → ℝ} {ρ : ℝ}
    (hγ : ∀ i, 0 < γ i) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (N : ℕ) :
    (∀ l : Fin M → ℕ, ∑ i, l i ≤ N →
      discDistortion γ ρ (greedySeq γ ρ N) ≤ discDistortion γ ρ l) ∧
    MarginalEqualized γ ρ (greedySeq γ ρ N) ∧
    (∑ i, greedySeq γ ρ N i = N) ∧
    (∀ k : Fin M → ℕ, ∑ i, k i ≤ N →
      (∀ l : Fin M → ℕ, ∑ i, l i ≤ N → discDistortion γ ρ k ≤ discDistortion γ ρ l) →
      MarginalEqualized γ ρ k) :=
  ⟨fun l hl => greedy_is_optimal hγ hρ0 hρ1 N l hl,
   greedySeq_marginalEqualized hγ hρ0.le hρ1.le N,
   greedySeq_sum γ ρ N,
   fun k hk hopt => optimal_is_marginal_equalized hγ hρ0 hρ1 hopt hk⟩

/-! ### 5. Regret vs continuous water-filling -/

lemma rpow_four_neg_mul_natCast (h : ℝ) (k : ℕ) :
    ((4 : ℝ) ^ (-h)) ^ k = (4 : ℝ) ^ (-(h * (k : ℝ))) := by
  rw [← Real.rpow_natCast ((4 : ℝ) ^ (-h)) k, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 4)]
  congr 1
  ring

/-- **Floor-rounding regret bound**: the discrete (greedy) optimum at quantum `h` costs at
most `4^h` times any continuous allocation within the same total rate, by comparing against
the coordinatewise floor of that allocation (each mode loses at most one quantum `h`). -/
theorem greedy_regret_le_four_pow {M : ℕ} [Nonempty (Fin M)] {γ : Fin M → ℝ}
    (hγ : ∀ i, 0 < γ i) {h : ℝ} (hh : 0 < h) (N : ℕ)
    {b : Fin M → ℝ} (hb : ∀ i, 0 ≤ b i) (hB : ∑ i, b i ≤ h * (N : ℝ)) :
    discDistortion γ ((4 : ℝ) ^ (-h)) (greedySeq γ ((4 : ℝ) ^ (-h)) N) ≤
      (4 : ℝ) ^ h * OPQ.SpectralWaterFilling.multiDistortion γ b := by
  have hρ0 : 0 < (4 : ℝ) ^ (-h) := Real.rpow_pos_of_pos (by norm_num) _
  have hρ1 : (4 : ℝ) ^ (-h) < 1 := by
    have hlt := Real.rpow_lt_rpow_of_exponent_lt (by norm_num : (1 : ℝ) < 4)
      (show -h < 0 by linarith)
    rwa [Real.rpow_zero] at hlt
  set ρ := (4 : ℝ) ^ (-h) with hρdef
  set l : Fin M → ℕ := fun i => ⌊b i / h⌋₊ with hldef
  have hfloor_le : ∀ i, h * (l i : ℝ) ≤ b i := by
    intro i
    have h1 : (⌊b i / h⌋₊ : ℝ) ≤ b i / h := Nat.floor_le (div_nonneg (hb i) hh.le)
    have h2 := mul_le_mul_of_nonneg_left h1 hh.le
    rwa [mul_div_cancel₀ _ hh.ne'] at h2
  have hsuml : ∑ i, l i ≤ N := by
    by_contra hnot
    push Not at hnot
    have hcast : (N : ℝ) < ∑ i, (l i : ℝ) := by
      have h3 : ((∑ i, l i : ℕ) : ℝ) = ∑ i, (l i : ℝ) := Nat.cast_sum _ _
      have h4 : (N : ℝ) < ((∑ i, l i : ℕ) : ℝ) := by exact_mod_cast hnot
      rwa [h3] at h4
    have h2 : h * (∑ i, (l i : ℝ)) ≤ ∑ i, b i := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum (fun i _ => hfloor_le i)
    have h5 := mul_lt_mul_of_pos_left hcast hh
    linarith
  have hmode : ∀ i, γ i * ρ ^ (l i) ≤ (4 : ℝ) ^ h * (γ i * (4 : ℝ) ^ (-b i)) := by
    intro i
    have hge : b i - h ≤ h * (l i : ℝ) := by
      have h1 := Nat.lt_floor_add_one (b i / h)
      have h2 := mul_lt_mul_of_pos_left h1 hh
      rw [mul_div_cancel₀ _ hh.ne'] at h2
      have hli : (l i : ℝ) = (⌊b i / h⌋₊ : ℝ) := rfl
      rw [hli]
      nlinarith [h2]
    have hexp : -(h * (l i : ℝ)) ≤ -b i + h := by linarith
    have hpow := Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 4) hexp
    have hsplit : (4 : ℝ) ^ (-b i + h) = (4 : ℝ) ^ (-b i) * (4 : ℝ) ^ h :=
      Real.rpow_add (by norm_num) _ _
    calc γ i * ρ ^ (l i) = γ i * (4 : ℝ) ^ (-(h * (l i : ℝ))) := by
          rw [show ρ ^ (l i) = (4 : ℝ) ^ (-(h * (l i : ℝ))) from rpow_four_neg_mul_natCast h (l i)]
      _ ≤ γ i * (4 : ℝ) ^ (-b i + h) := mul_le_mul_of_nonneg_left hpow (hγ i).le
      _ = (4 : ℝ) ^ h * (γ i * (4 : ℝ) ^ (-b i)) := by rw [hsplit]; ring
  have hgreedy := greedy_is_optimal hγ hρ0 hρ1 N l hsuml
  have hfloorD : discDistortion γ ρ l ≤
      (4 : ℝ) ^ h * OPQ.SpectralWaterFilling.multiDistortion γ b := by
    unfold discDistortion OPQ.SpectralWaterFilling.multiDistortion
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum (fun i _ => hmode i)
  exact le_trans hgreedy hfloorD

/-- **Regret vs the KKT continuous optimum**: specializing the floor bound to
`b*_i = max(0, (1/2) log₂(γ_i / μ))` (optimal by `kkt_nonneg_waterfilling_optimal`). -/
theorem greedy_regret_vs_continuous_optimum {M : ℕ} [Nonempty (Fin M)] {γ : Fin M → ℝ}
    (hγ : ∀ i, 0 < γ i) {h : ℝ} (hh : 0 < h) (N : ℕ) {μ : ℝ}
    (hB : ∑ i, max 0 ((1 / 2 : ℝ) * Real.logb 2 (γ i / μ)) = h * (N : ℝ)) :
    discDistortion γ ((4 : ℝ) ^ (-h)) (greedySeq γ ((4 : ℝ) ^ (-h)) N) ≤
      (4 : ℝ) ^ h * ∑ i, γ i *
        (4 : ℝ) ^ (-(max 0 ((1 / 2 : ℝ) * Real.logb 2 (γ i / μ)))) :=
  greedy_regret_le_four_pow hγ hh N (fun i => le_max_left _ _) hB.le

/-- **Pair-snapping factor**: a rate error of `η = h/2` in a two-mode equal-marginal pair
multiplies distortion by `((4^{h/2} + 4^{-h/2}) / 2) = cosh(h · ln 2)` — note `h · ln 2`,
not `h · ln 2 / 2` (that would be a rate error of `h/4`). This two-mode factor is exact
for `M = 2`, but it is NOT a universal multi-mode bound (see `RESULTS.md`). -/
theorem quantum_pair_snapping_factor (h : ℝ) :
    ((4 : ℝ) ^ (h / 2) + (4 : ℝ) ^ (-h / 2)) / 2 = Real.cosh (h * Real.log 2) := by
  have h2 : (0 : ℝ) < 2 := by norm_num
  have e1 : (4 : ℝ) ^ (h / 2) = (2 : ℝ) ^ h := by
    rw [show (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) by norm_num, ← Real.rpow_mul h2.le]
    congr 1
    ring
  have e2 : (4 : ℝ) ^ (-h / 2) = ((2 : ℝ) ^ h)⁻¹ := by
    rw [show (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) by norm_num, ← Real.rpow_mul h2.le,
      show (2 : ℝ) * (-h / 2) = -h by ring, Real.rpow_neg h2.le]
  have e3 : Real.exp (h * Real.log 2) = (2 : ℝ) ^ h := by
    rw [Real.rpow_def_of_pos h2]
    congr 1
    ring
  rw [e1, e2, Real.cosh_eq, e3, Real.exp_neg, e3]

end OPQ.DPAlloc
