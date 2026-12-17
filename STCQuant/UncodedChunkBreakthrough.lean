import STCQuant.PredictiveState
import STCQuant.LinearBitplaneCode
import Mathlib.Tactic

/-! # Exact parity-rank and coset-step tradeoff for an uncoded bit with parity planes

## Exact objects and metrics

Fix `ν : ℕ`, the number of older coded state bits. The shift-register window
has length `winLen ν = 2 * (ν + 1)`. Position `0` is the current coded input
bit and position `1` is the uncoded input bit. The remaining `ν` coded state
bits occupy even positions `2, 4, ..., 2 * ν`. Odd positions above `1` are
never tapped by an uncoded-one-bit mask family.

* A mask family is `mask : Fin P -> Fin (winLen ν) -> ZMod 2`. Plane `m` of a
  window `w : Fin (winLen ν) -> ZMod 2` is the parity plane
  `maskPlane mask w m = sum_j mask m j * w j`.
* The feasible set `UncodedMasks z mask` fixes the uncoded plane index `z`:
  odd positions above `1` are untapped, only plane `z` reads the uncoded bit
  at position `1`, and its coefficient there is nonzero.
* The online parity-rank condition is surjectivity of `maskPlane mask` from
  `(Fin (winLen ν) -> ZMod 2)` onto `(Fin P -> ZMod 2)`.
* The step metrics are the code's state count `2 ^ ν`, coded branch transitions
  `2 * 2 ^ ν`, uncoded coset minima `2 * 2 ^ ν` (one two-way minimum per coded
  transition when the uncoded plane coefficient is nonzero), and total branch
  selections `2 ^ (ν + 2)`. The full-rank rate-2 baseline with the same `ν`
  state bits has `4 * 2 ^ ν = 2 ^ (ν + 2)` branch transitions.
* Distortion is measured by the signed plane weight
  `planeWeight c mask w = sum_m c m * chi (z2b (maskPlane mask w m))`.
  Toggling the uncoded bit gives the exact two-element coset identity and
  separation.

## Results

1. `maskPlane_factors_effCoord` and `maskPlane_surjective_card_le_eff`: with
   odd positions above `1` untapped, the plane map depends only on the
   `ν + 2` effective coordinates (the uncoded bit and the `ν + 1` even
   positions). The induced effective-coordinate alphabet has size `2 ^ (ν + 2)`.
2. `uncoded_parity_rank_bound`: a surjective `P`-plane uncoded mask family
   satisfies `P ≤ ν + 2`; equivalently `2 * (P - 1) ≤ winLen ν` and at least
   `P - 2` state bits are required. A full-rank rate-2 code on the same window
   `winLen ν` can support up to `winLen ν` planes by `full_rank_plane_capacity`
   and `full_rank_capacity_attained`, so for `0 < ν` the uncoded family loses
   strict parity-rank capacity `ν + 2 < winLen ν`.
3. `uncoded_coset_separation`: toggling the uncoded bit changes only plane `z`
   output, giving weight difference
   `2 * c z * chi (z2b (maskPlane mask w z))` and separation
   `|w_untoggled - w_toggled| = 2 * |c z|`.
4. `uncoded_coset_requires_two_candidates`: when `c z ≠ 0`, the two coset
   weights are distinct and each is the unique minimum squared-error
   reconstruction at its own target, so an exact per-step search must resolve
   both uncoded coset candidates.
5. `uncoded_total_selections_eq_full_rank` and
   `uncoded_acs_strictly_less_full_rank`: at matched state bits `ν`, the uncoded
   code halves coded add-compare-select transitions (`2 * 2 ^ ν` against
   `4 * 2 ^ ν`), but the `2 * 2 ^ ν` two-way coset minima restore total branch
   selections to `4 * 2 ^ ν`, equal to the full-rank rate-2 baseline. At
   matched rank `P` with minimal window, `uncoded_window_penalty_at_rank`
   shows the uncoded window `2 * (P - 1)` is strictly longer than the full-rank
   window `P` for `P > 2`. -/

namespace STCQuant.UncodedChunkBreakthrough

open scoped BigOperators
open STCQuant.ANFBitplaneTrellis
open STCQuant.LinearBitplaneCode

/-- Window length for an uncoded-one-bit code with `ν` older coded state bits:
one current coded bit, one uncoded bit, and `ν` older coded bits in even
positions. -/
def winLen (ν : ℕ) : ℕ := 2 * (ν + 1)

/-- Position of the uncoded input bit in the shift-register window. -/
def uncodedPos (ν : ℕ) : Fin (winLen ν) :=
  ⟨1, by unfold winLen; omega⟩

/-- Effective tapped coordinates of an uncoded-one-bit mask family: the
uncoded bit at position `1` and the `ν + 1` even positions `0, 2, ..., 2 * ν`. -/
def effCoord {ν : ℕ} (w : Fin (winLen ν) -> ZMod 2) :
    ZMod 2 × (Fin (ν + 1) -> ZMod 2) :=
  (w (uncodedPos ν), fun j => w ⟨2 * j.val, by have := j.isLt; unfold winLen; omega⟩)

/-- Parity plane `m` on window `w` under binary tap mask `mask`. -/
def maskPlane {L P : ℕ} (mask : Fin P -> Fin L -> ZMod 2)
    (w : Fin L -> ZMod 2) (m : Fin P) : ZMod 2 :=
  ∑ j : Fin L, mask m j * w j

/-- An uncoded-one-bit mask family with plane `z` as the unique plane reading
the uncoded bit. -/
structure UncodedMasks {ν P : ℕ} (z : Fin P)
    (mask : Fin P -> Fin (winLen ν) -> ZMod 2) : Prop where
  /-- Odd positions above the uncoded position are never tapped. -/
  odd_untapped : ∀ (m : Fin P) (j : Fin (winLen ν)),
    1 < j.val -> j.val % 2 = 1 -> mask m j = 0
  /-- Only plane `z` reads the uncoded bit. -/
  uncoded_only_plane0 : ∀ (m : Fin P), m ≠ z -> mask m (uncodedPos ν) = 0
  /-- Plane `z` reads the uncoded bit with nonzero coefficient. -/
  uncoded_read_by_plane0 : mask z (uncodedPos ν) ≠ 0

/-- Toggle the uncoded bit at position `1` in the window. -/
def toggleUncoded {ν : ℕ} (w : Fin (winLen ν) -> ZMod 2) :
    Fin (winLen ν) -> ZMod 2 :=
  w + (Pi.single (uncodedPos ν) (1 : ZMod 2) : Fin (winLen ν) -> ZMod 2)

/-- Signed plane weight of a window under coefficients `c`. -/
noncomputable def planeWeight {L P : ℕ} (c : Fin P -> ℝ)
    (mask : Fin P -> Fin L -> ZMod 2) (w : Fin L -> ZMod 2) : ℝ :=
  ∑ m : Fin P, c m * chi (z2b (maskPlane mask w m))

/-- Toggling the uncoded bit changes the parity plane map by the tap mask at
the uncoded position. -/
theorem maskPlane_toggleUncoded {ν P : ℕ}
    (mask : Fin P -> Fin (winLen ν) -> ZMod 2)
    (w : Fin (winLen ν) -> ZMod 2) (m : Fin P) :
    maskPlane mask (toggleUncoded w) m =
      maskPlane mask w m + mask m (uncodedPos ν) := by
  unfold maskPlane toggleUncoded
  have hsplit : (∑ j : Fin (winLen ν),
        mask m j * (w + (Pi.single (uncodedPos ν) (1 : ZMod 2) :
          Fin (winLen ν) -> ZMod 2)) j)
      = (∑ j : Fin (winLen ν), mask m j * w j)
        + (∑ j : Fin (winLen ν),
          mask m j * (Pi.single (uncodedPos ν) (1 : ZMod 2) :
            Fin (winLen ν) -> ZMod 2) j) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [Pi.add_apply, mul_add]
  rw [hsplit]
  have hsingle : (∑ j : Fin (winLen ν),
        mask m j * (Pi.single (uncodedPos ν) (1 : ZMod 2) :
          Fin (winLen ν) -> ZMod 2) j)
      = mask m (uncodedPos ν) := by
    rw [Finset.sum_eq_single (uncodedPos ν)]
    · simp
    · intro j _ hj
      simp [Pi.single_eq_of_ne hj]
    · intro hmem
      exact absurd (Finset.mem_univ _) hmem
  rw [hsingle]

/-- In `ZMod 2`, a nonzero element equals one. -/
lemma zmod2_eq_one_of_ne_zero {x : ZMod 2} (hx : x ≠ 0) : x = 1 := by
  revert hx
  revert x
  decide

/-- `chi` commutes with toggling a bit by one as a sign flip. -/
lemma chi_z2b_add_one (x : ZMod 2) :
    chi (z2b (x + 1)) = -chi (z2b x) := by
  rw [chi_z2b_add]
  have h1 : chi (z2b (1 : ZMod 2)) = -1 := by simp [z2b_one, chi]
  rw [h1]
  ring

/-- The magnitude of the Rademacher character is one. -/
lemma chi_abs (b : Bool) : |chi b| = 1 := by
  cases b <;> simp [chi]

/-- **Exact uncoded coset separation**: toggling the uncoded bit leaves all
planes `m ≠ z` unchanged and flips plane `z`, so the signed weight difference
is `2 * c z * chi (z2b (maskPlane mask w z))` and its magnitude is
`2 * |c z|`. -/
theorem uncoded_coset_separation {ν P : ℕ} (z : Fin P) (c : Fin P -> ℝ)
    (mask : Fin P -> Fin (winLen ν) -> ZMod 2)
    (hm : UncodedMasks z mask) (w : Fin (winLen ν) -> ZMod 2) :
    planeWeight c mask w - planeWeight c mask (toggleUncoded w) =
        2 * c z * chi (z2b (maskPlane mask w z)) ∧
      |planeWeight c mask w - planeWeight c mask (toggleUncoded w)| =
        2 * |c z| := by
  have hzval : mask z (uncodedPos ν) = 1 :=
    zmod2_eq_one_of_ne_zero hm.uncoded_read_by_plane0
  have hdiff : planeWeight c mask w - planeWeight c mask (toggleUncoded w) =
      2 * c z * chi (z2b (maskPlane mask w z)) := by
    unfold planeWeight
    rw [← Finset.sum_sub_distrib]
    rw [Finset.sum_eq_single z]
    · have hzplane : maskPlane mask (toggleUncoded w) z =
          maskPlane mask w z + 1 := by
        rw [maskPlane_toggleUncoded, hzval]
      rw [hzplane, chi_z2b_add_one]
      ring
    · intro m _ hmz
      have hsame : maskPlane mask (toggleUncoded w) m = maskPlane mask w m := by
        rw [maskPlane_toggleUncoded, hm.uncoded_only_plane0 m hmz, add_zero]
      rw [hsame]
      ring
    · intro hmem
      exact absurd (Finset.mem_univ z) hmem
  refine ⟨hdiff, ?_⟩
  rw [hdiff, abs_mul, abs_mul, chi_abs]
  have h2 : |(2 : ℝ)| = 2 := by norm_num
  rw [h2]
  ring

/-- **Both uncoded coset weights are necessary**: when `c z ≠ 0`, the two
weights obtained by toggling the uncoded bit are distinct, and each is the
unique minimum squared-error reconstruction at its own target level. -/
theorem uncoded_coset_requires_two_candidates {ν P : ℕ} (z : Fin P)
    (c : Fin P -> ℝ) (mask : Fin P -> Fin (winLen ν) -> ZMod 2)
    (hm : UncodedMasks z mask) (hc : c z ≠ 0)
    (w : Fin (winLen ν) -> ZMod 2) :
    let a := planeWeight c mask w
    let b := planeWeight c mask (toggleUncoded w)
    a ≠ b ∧ (a - a) ^ 2 < (a - b) ^ 2 ∧ (b - b) ^ 2 < (b - a) ^ 2 := by
  intro a b
  have hsep := uncoded_coset_separation z c mask hm w
  have hchi_ne : chi (z2b (maskPlane mask w z)) ≠ 0 := by
    have h1 := chi_abs (z2b (maskPlane mask w z))
    intro h0
    rw [h0] at h1
    norm_num at h1
  have hdiff_ne : a - b ≠ 0 := by
    rw [hsep.1]
    exact mul_ne_zero (mul_ne_zero (by norm_num) hc) hchi_ne
  have hne : a ≠ b := sub_ne_zero.mp hdiff_ne
  have hpos : 0 < (a - b) ^ 2 := sq_pos_of_ne_zero hdiff_ne
  have hpos' : 0 < (b - a) ^ 2 := by
    have hsq : (b - a) ^ 2 = (a - b) ^ 2 := by ring
    rw [hsq]
    exact hpos
  refine ⟨hne, ?_, ?_⟩
  · simpa using hpos
  · simpa using hpos'

/-- **Effective-coordinate factorization**: when odd positions above `1` are
untapped, two windows with the same uncoded bit and even-position bits have
identical parity plane outputs. -/
theorem maskPlane_factors_effCoord {ν P : ℕ}
    (mask : Fin P -> Fin (winLen ν) -> ZMod 2)
    (hodd : ∀ (m : Fin P) (j : Fin (winLen ν)),
      1 < j.val -> j.val % 2 = 1 -> mask m j = 0)
    (w w' : Fin (winLen ν) -> ZMod 2)
    (heff : effCoord w = effCoord w') :
    maskPlane mask w = maskPlane mask w' := by
  funext m
  have hsum_eq : ∀ (v : Fin (winLen ν) -> ZMod 2),
      maskPlane mask v m =
        ∑ j ∈ Finset.univ.filter (fun j : Fin (winLen ν) => mask m j ≠ 0),
          mask m j * v j := by
    intro v
    unfold maskPlane
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases h : mask m j = 0 <;> simp [h]
  rw [hsum_eq w, hsum_eq w']
  apply Finset.sum_congr rfl
  intro j hj
  have hmask : mask m j ≠ 0 := (Finset.mem_filter.mp hj).2
  have hnotodd : ¬ (1 < j.val ∧ j.val % 2 = 1) := by
    intro h
    exact hmask (hodd m j h.1 h.2)
  have hwj : w j = w' j := by
    have hfirst : w (uncodedPos ν) = w' (uncodedPos ν) := congrArg Prod.fst heff
    have hsecond : (fun k : Fin (ν + 1) =>
        w ⟨2 * k.val, by have := k.isLt; unfold winLen; omega⟩) =
        (fun k : Fin (ν + 1) =>
          w' ⟨2 * k.val, by have := k.isLt; unfold winLen; omega⟩) :=
      congrArg Prod.snd heff
    by_cases hsmall : j.val ≤ 1
    · have hjval : j.val = 0 ∨ j.val = 1 := by omega
      rcases hjval with h0 | h1
      · have hk := congrFun hsecond ⟨0, by omega⟩
        have hk0 : w (⟨0, by unfold winLen; omega⟩ : Fin (winLen ν)) =
            w' (⟨0, by unfold winLen; omega⟩ : Fin (winLen ν)) := by
          simpa using hk
        have hjfin : (⟨0, by unfold winLen; omega⟩ : Fin (winLen ν)) = j := by
          apply Fin.ext
          exact h0.symm
        simpa [hjfin] using hk0
      · have hjfin : j = uncodedPos ν := by
          apply Fin.ext
          simp [uncodedPos, h1]
        rw [hjfin, hfirst]
    · have hnot : ¬ (j.val % 2 = 1) := fun h => hnotodd ⟨by omega, h⟩
      have heven : j.val % 2 = 0 := by omega
      have hkBound : j.val / 2 < ν + 1 := by
        have := j.isLt
        unfold winLen at this
        omega
      have hk := congrFun hsecond ⟨j.val / 2, hkBound⟩
      have hdouble : 2 * (j.val / 2) = j.val := by omega
      have hjfin : (⟨2 * (j.val / 2), by have := j.isLt; unfold winLen; omega⟩ :
          Fin (winLen ν)) = j := by
        apply Fin.ext
        exact hdouble
      simpa [hjfin] using hk
  rw [hwj]

/-- **Effective-alphabet cardinality bound**: a surjective mask-plane map
factors through the `ν + 2` effective coordinates, so its output alphabet has
size at most `2 ^ (ν + 2)`. -/
theorem maskPlane_surjective_card_le_eff {ν P : ℕ}
    (mask : Fin P -> Fin (winLen ν) -> ZMod 2)
    (hodd : ∀ (m : Fin P) (j : Fin (winLen ν)),
      1 < j.val -> j.val % 2 = 1 -> mask m j = 0)
    (hsurj : Function.Surjective (maskPlane mask)) :
    Fintype.card (Fin P -> ZMod 2) ≤
      Fintype.card (ZMod 2 × (Fin (ν + 1) -> ZMod 2)) := by
  have hinv : ∀ w w' : Fin (winLen ν) -> ZMod 2,
      effCoord w = effCoord w' -> maskPlane mask w = maskPlane mask w' :=
    fun w w' h => maskPlane_factors_effCoord mask hodd w w' h
  obtain ⟨d, hd⟩ :=
    (STCQuant.PredictiveState.sufficient_iff (maskPlane mask) (effCoord (ν := ν))).mpr hinv
  have hdsurj : Function.Surjective d := by
    intro y
    obtain ⟨w, hw⟩ := hsurj y
    exact ⟨Set.rangeFactorization (effCoord (ν := ν)) w, by
      rw [hd w]
      exact hw⟩
  have h1 := Fintype.card_le_of_surjective d hdsurj
  have h2 : Fintype.card (Set.range (effCoord (ν := ν))) ≤
      Fintype.card (ZMod 2 × (Fin (ν + 1) -> ZMod 2)) :=
    Fintype.card_le_of_injective
      (fun z : Set.range (effCoord (ν := ν)) => z.val) Subtype.val_injective
  exact h1.trans h2

/-- **Uncoded parity-rank bound**: a surjective `P`-plane uncoded-one-bit mask
family with `ν` coded state bits satisfies `P ≤ ν + 2`. -/
theorem uncoded_parity_rank_bound {ν P : ℕ} (z : Fin P)
    (mask : Fin P -> Fin (winLen ν) -> ZMod 2)
    (hm : UncodedMasks z mask)
    (hsurj : Function.Surjective (maskPlane mask)) :
    P ≤ ν + 2 := by
  have hcard := maskPlane_surjective_card_le_eff mask hm.odd_untapped hsurj
  have hcardW : Fintype.card (Fin P -> ZMod 2) = 2 ^ P := by simp
  have hcardEff : Fintype.card (ZMod 2 × (Fin (ν + 1) -> ZMod 2)) = 2 ^ (ν + 2) := by
    simp [Fintype.card_prod, pow_succ, Nat.mul_comm]
  rw [hcardW, hcardEff] at hcard
  by_contra hle
  have hlt : ν + 2 < P := not_le.mp hle
  have hpow := Nat.pow_lt_pow_right (by norm_num : 1 < 2) hlt
  omega

/-- **Minimum window length for an uncoded family of parity rank `P`**:
`2 * (P - 1) ≤ winLen ν`. -/
theorem uncoded_min_window_length {ν P : ℕ} (z : Fin P)
    (mask : Fin P -> Fin (winLen ν) -> ZMod 2)
    (hm : UncodedMasks z mask)
    (hsurj : Function.Surjective (maskPlane mask)) :
    2 * (P - 1) ≤ winLen ν := by
  have hP : P ≤ ν + 2 := uncoded_parity_rank_bound z mask hm hsurj
  have hle : P - 1 ≤ ν + 1 := by omega
  unfold winLen
  exact Nat.mul_le_mul_left 2 hle

/-- **Minimum state-count bound for uncoded parity rank `P`**: for `P ≥ 2`,
`2 ^ (P - 2) ≤ 2 ^ ν`. -/
theorem uncoded_state_count_lower_bound {ν P : ℕ} (z : Fin P)
    (mask : Fin P -> Fin (winLen ν) -> ZMod 2)
    (hm : UncodedMasks z mask)
    (hsurj : Function.Surjective (maskPlane mask)) (hP : 2 ≤ P) :
    2 ^ (P - 2) ≤ 2 ^ ν := by
  have hrank := uncoded_parity_rank_bound z mask hm hsurj
  have hexp : P - 2 ≤ ν := by omega
  exact Nat.pow_le_pow_right (by norm_num : 1 ≤ 2) hexp

/-- **Full-rank rate-2 capacity on a window of length `L`**: a surjective
`P`-plane map from `L` window bits needs `P ≤ L`. -/
theorem full_rank_plane_capacity {L P : ℕ}
    (H : (Fin L -> ZMod 2) -> (Fin P -> ZMod 2))
    (hsurj : Function.Surjective H) : P ≤ L := by
  have hcard : Fintype.card (Fin P -> ZMod 2) ≤ Fintype.card (Fin L -> ZMod 2) :=
    Fintype.card_le_of_surjective H hsurj
  have hcardP : Fintype.card (Fin P -> ZMod 2) = 2 ^ P := by simp
  have hcardL : Fintype.card (Fin L -> ZMod 2) = 2 ^ L := by simp
  rw [hcardP, hcardL] at hcard
  by_contra hle
  have hlt : L < P := not_le.mp hle
  have hpow := Nat.pow_lt_pow_right (by norm_num : 1 < 2) hlt
  omega

/-- Coordinate-projection masks attaining full-rank capacity `P ≤ L`. -/
def fullRankMask {L P : ℕ} : Fin P -> Fin L -> ZMod 2 :=
  fun m j => if j.val = m.val then 1 else 0

/-- **Full-rank capacity is attained**: for every `P ≤ L` there is a
surjective `P`-plane mask map on an `L`-bit window. -/
theorem full_rank_capacity_attained {L P : ℕ} (h : P ≤ L) :
    Function.Surjective (maskPlane (fullRankMask (L := L) (P := P))) := by
  intro y
  let w : Fin L -> ZMod 2 := fun j => if hj : j.val < P then y ⟨j.val, hj⟩ else 0
  refine ⟨w, ?_⟩
  funext m
  unfold maskPlane
  rw [Finset.sum_eq_single (Fin.castLE h m)]
  · simp [fullRankMask, w, m.isLt]
  · intro j _ hne
    have hneq : j.val ≠ m.val := by
      intro hv
      apply hne
      apply Fin.ext
      simpa [Fin.castLE] using hv
    simp [fullRankMask, hneq]
  · intro hmem
    exact absurd (Finset.mem_univ _) hmem

/-- Same-window full-rank capacity is attained by the coordinate-projection
mask family, with `winLen ν` planes. -/
theorem full_rank_identity_surjective {ν : ℕ} :
    Function.Surjective
      (maskPlane (fullRankMask (L := winLen ν) (P := winLen ν))) :=
  full_rank_capacity_attained (le_refl (winLen ν))

/-- **Uncoded parity-rank capacity gap on the same even window**: for `0 < ν`,
an uncoded-one-bit family on a window of length `winLen ν` has at most `ν + 2`
parity planes, strictly fewer than the `winLen ν` planes attainable by a
full-rank mask family on the same window. -/
theorem uncoded_rank_capacity_gap {ν : ℕ} (hν : 0 < ν) :
    ν + 2 < winLen ν := by
  unfold winLen
  omega

/-- Number of state configurations for `ν` older coded bits. -/
def uncodedStates (ν : ℕ) : ℕ := 2 ^ ν

/-- Number of coded branch transitions per weight: two coded input bits from
each state. -/
def uncodedCodedTransitions (ν : ℕ) : ℕ := 2 * uncodedStates ν

/-- Number of two-way uncoded coset minima per weight: one per coded
transition when the uncoded plane coefficient is nonzero. -/
def uncodedCosetMinima (ν : ℕ) : ℕ := 2 * uncodedStates ν

/-- Total branch-selection operations per weight in an exact uncoded-code
Viterbi step: coded add-compare-select transitions plus uncoded coset minima. -/
def uncodedStepSelections (ν : ℕ) : ℕ :=
  uncodedCodedTransitions ν + uncodedCosetMinima ν

/-- Number of branch transitions per weight in a full-rank rate-2 code with
`ν` state bits: four input branches from each state. -/
def fullRankR2StepTransitions (ν : ℕ) : ℕ := 4 * 2 ^ ν

/-- **Uncoded coded ACS halves the full-rank transition count** at matched
state bits `ν`. -/
theorem uncoded_acs_strictly_less_full_rank (ν : ℕ) :
    uncodedCodedTransitions ν < fullRankR2StepTransitions ν := by
  unfold uncodedCodedTransitions uncodedStates fullRankR2StepTransitions
  have hpos : 0 < 2 ^ ν := by positivity
  have hlt : 2 * 2 ^ ν < 4 * 2 ^ ν := by
    calc
      2 * 2 ^ ν = (2 : ℕ) * 2 ^ ν := rfl
      _ < (4 : ℕ) * 2 ^ ν := Nat.mul_lt_mul_of_pos_right (by norm_num) hpos
  exact hlt

/-- **Total uncoded branch selections equal the full-rank rate-2 transition
count** at matched state bits `ν`: `2 * 2 ^ ν` coded ACS plus `2 * 2 ^ ν`
coset minima equals `4 * 2 ^ ν`. -/
theorem uncoded_total_selections_eq_full_rank (ν : ℕ) :
    uncodedStepSelections ν = fullRankR2StepTransitions ν := by
  unfold uncodedStepSelections uncodedCodedTransitions uncodedCosetMinima
    uncodedStates fullRankR2StepTransitions
  ring

/-- **Uncoded window penalty at matched rank**: for `P ≥ 3`, the minimal
uncoded window `2 * (P - 1)` is strictly larger than the full-rank window `P`. -/
theorem uncoded_window_penalty_at_rank (P : ℕ) (hP : 3 ≤ P) :
    P < 2 * (P - 1) := by
  omega

/-- **Combined uncoded coset parity-rank and step-cost tradeoff**: for any
surjective `P`-plane uncoded-one-bit mask family on `ν` state bits,

* parity rank is at most `ν + 2` and window length is at least `2 * (P - 1)`,
* coded ACS is `2 * 2 ^ ν`, strictly below the full-rank `4 * 2 ^ ν`,
* total branch selections, including the two-way uncoded coset minima, equal
  the full-rank rate-2 transition count `4 * 2 ^ ν`. -/
theorem uncoded_coset_tradeoff {ν P : ℕ} (z : Fin P)
    (mask : Fin P -> Fin (winLen ν) -> ZMod 2)
    (hm : UncodedMasks z mask)
    (hsurj : Function.Surjective (maskPlane mask)) :
    P ≤ ν + 2 ∧
    2 * (P - 1) ≤ winLen ν ∧
    uncodedCodedTransitions ν < fullRankR2StepTransitions ν ∧
    uncodedStepSelections ν = fullRankR2StepTransitions ν := by
  exact ⟨uncoded_parity_rank_bound z mask hm hsurj,
    uncoded_min_window_length z mask hm hsurj,
    uncoded_acs_strictly_less_full_rank ν,
    uncoded_total_selections_eq_full_rank ν⟩

end STCQuant.UncodedChunkBreakthrough