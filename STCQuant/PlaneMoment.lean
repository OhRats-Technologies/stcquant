import Mathlib

/-! Moments of a bit-plane value are integer combinations of plane ANDs.

Let `x = ∑ k, w k * b k` with idempotent planes `b k * b k = b k` (bits in `{0, 1}`; for an
int8 activation the weights are `2^k` and `-128`). Write `andProd S b = ∏ k ∈ S, b k` for the
AND of the planes in `S`. Then
* `pow_eq_planes`: `x ^ d = ∑ S, coef w d S * andProd S b`, with coefficients `coef w d S`
  that depend on the plane weights only, not on the bits;
* `coef_card`: `coef w d S = 0` whenever `S.card > d`, so a moment of order `d` uses ANDs of
  at most `d` planes;
* `poly_eq_planes`: any polynomial of degree at most `d` in `x` has the same form;
* `support_card_le`: the number of nonzero coefficients is at most `∑ j ≤ d, choose n j`.

For a bit-plane GEMV this means a polynomial nonlinearity applied before the dot product
costs one and-popcount product per AND-term, at most `∑ j ≤ d, choose 8 j` for int8 inputs
(37 terms for `d = 2`, 93 for `d = 3`, 256 for `d = 8`). -/
namespace STCQuant.PlaneMoment

open Finset

variable {R : Type*} [CommRing R] {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- AND of the planes in `S`. -/
def andProd (S : Finset ι) (b : ι → R) : R := ∏ k ∈ S, b k

/-- Coefficients of `x ^ d` on the AND-products. -/
def coef (w : ι → R) : ℕ → Finset ι → R
  | 0, S => if S = ∅ then 1 else 0
  | d + 1, T => ∑ k, ∑ S, if insert k S = T then w k * coef w d S else 0

omit [Fintype ι] in
/-- One plane times an AND-product is the AND-product with that plane inserted. -/
theorem mul_andProd (b : ι → R) (hb : ∀ k, b k * b k = b k) (k : ι) (S : Finset ι) :
    b k * andProd S b = andProd (insert k S) b := by
  unfold andProd
  by_cases hk : k ∈ S
  · rw [insert_eq_of_mem hk, ← mul_prod_erase S b hk, ← mul_assoc, hb]
  · rw [prod_insert hk]

/-- Regrouping a sum over sets by the image set. -/
theorem sum_regroup (f : Finset ι → R) (g : Finset ι → Finset ι) (b : ι → R) :
    ∑ S, f S * andProd (g S) b = ∑ T, (∑ S, if g S = T then f S else 0) * andProd T b := by
  simp_rw [sum_mul, ite_mul, zero_mul]
  rw [sum_comm]
  refine sum_congr rfl fun S _ => ?_
  rw [sum_ite_eq]
  simp

/-- **Moments are plane-AND expansions**: `x ^ d = ∑ S, coef w d S * andProd S b`. -/
theorem pow_eq_planes (w b : ι → R) (hb : ∀ k, b k * b k = b k) (d : ℕ) :
    (∑ k, w k * b k) ^ d = ∑ S, coef w d S * andProd S b := by
  induction d with
  | zero =>
    simp [coef, andProd]
  | succ d ih =>
    rw [pow_succ', ih, sum_mul]
    have hterm : ∀ k, w k * b k * ∑ S, coef w d S * andProd S b =
        ∑ S, (w k * coef w d S) * andProd (insert k S) b := by
      intro k
      rw [mul_sum]
      refine sum_congr rfl fun S _ => ?_
      rw [← mul_andProd b hb k S]
      ring
    simp_rw [hterm, sum_regroup _ (insert _) b]
    rw [← sum_comm]
    refine sum_congr rfl fun T _ => ?_
    rw [← sum_mul]
    rfl

/-- **Degree bound**: a moment of order `d` only uses ANDs of at most `d` planes. -/
theorem coef_card (w : ι → R) (d : ℕ) (S : Finset ι) (h : d < S.card) : coef w d S = 0 := by
  induction d generalizing S with
  | zero =>
    have : S ≠ ∅ := by
      rintro rfl
      simp at h
    simp [coef, this]
  | succ d ih =>
    simp only [coef]
    refine sum_eq_zero fun k _ => sum_eq_zero fun U _ => ?_
    split_ifs with hU
    · have hcard : S.card ≤ U.card + 1 := hU ▸ card_insert_le k U
      rw [ih U (by omega), mul_zero]
    · rfl

/-- Coefficients of a polynomial `∑ i ≤ d, a i * x ^ i`. -/
def polyCoef (w : ι → R) (a : ℕ → R) (d : ℕ) (S : Finset ι) : R :=
  ∑ i ∈ range (d + 1), a i * coef w i S

/-- **Polynomial nonlinearities** of degree at most `d` are plane-AND expansions. -/
theorem poly_eq_planes (w b : ι → R) (hb : ∀ k, b k * b k = b k) (a : ℕ → R) (d : ℕ) :
    ∑ i ∈ range (d + 1), a i * (∑ k, w k * b k) ^ i =
      ∑ S, polyCoef w a d S * andProd S b := by
  simp_rw [pow_eq_planes w b hb, mul_sum, polyCoef, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun S _ => sum_congr rfl fun i _ => ?_
  ring

theorem polyCoef_card (w : ι → R) (a : ℕ → R) (d : ℕ) (S : Finset ι) (h : d < S.card) :
    polyCoef w a d S = 0 :=
  sum_eq_zero fun i hi => by
    rw [coef_card w i S (by have := mem_range.mp hi; omega), mul_zero]

/-- **Term count**: the AND-terms of a degree-`d` expansion over `n` planes number at most
`∑ j ≤ d, choose n j`. -/
theorem support_card_le [DecidableEq R] (c : Finset ι → R) (d : ℕ) (hc : ∀ S, d < S.card → c S = 0) :
    (univ.filter fun S => c S ≠ 0).card ≤
      ∑ j ∈ range (d + 1), (Fintype.card ι).choose j := by
  have hsub : (univ.filter fun S => c S ≠ 0) ⊆
      (range (d + 1)).biUnion fun j => powersetCard j (univ : Finset ι) := by
    intro S hS
    rw [mem_filter] at hS
    rw [mem_biUnion]
    refine ⟨S.card, mem_range.mpr ?_, mem_powersetCard.mpr ⟨subset_univ _, rfl⟩⟩
    by_contra h
    exact hS.2 (hc S (by omega))
  refine (card_le_card hsub).trans (card_biUnion_le.trans ?_)
  refine (sum_congr rfl fun j _ => ?_).le
  rw [card_powersetCard, card_univ]

/-- Int8 term counts for degrees 2, 3 and 8. -/
theorem int8_term_counts :
    (∑ j ∈ range 3, Nat.choose 8 j) = 37 ∧ (∑ j ∈ range 4, Nat.choose 8 j) = 93 ∧
      (∑ j ∈ range 9, Nat.choose 8 j) = 256 := by
  decide

/-! ### Arbitrary nonlinearities: Möbius coefficients

A bit pattern is the set `U` of planes that are 1; its planes are `ind U k = 1` if `k ∈ U`
else `0`. Any function `f` of the pattern (for an int8 activation, any nonlinearity of its
decoded value) equals its AND-expansion with the Möbius coefficients
`mob f S = ∑ V ⊆ S, (-1) ^ |S \ V| * f V`. -/

/-- Möbius coefficients of a set function. -/
def mob (f : Finset ι → R) (S : Finset ι) : R :=
  ∑ V ∈ S.powerset, (-1) ^ (S \ V).card * f V

/-- Bits of the pattern `U`. -/
def ind (U : Finset ι) (k : ι) : R := if k ∈ U then 1 else 0

omit [Fintype ι] in
theorem mob_insert (f : Finset ι → R) {a : ι} {S : Finset ι} (ha : a ∉ S) :
    mob f (insert a S) = mob (fun V => f (insert a V)) S - mob f S := by
  unfold mob
  rw [sum_powerset_insert ha]
  have h1 : ∀ V ∈ S.powerset, (-1 : R) ^ (insert a S \ V).card * f V =
      -((-1) ^ (S \ V).card * f V) := by
    intro V hV
    have haV : a ∉ V := fun h => ha (mem_powerset.mp hV h)
    rw [insert_sdiff_of_notMem _ haV, card_insert_of_notMem (fun h => ha (mem_sdiff.mp h).1),
      pow_succ]
    ring
  have h2 : ∀ V ∈ S.powerset, (-1 : R) ^ (insert a S \ insert a V).card * f (insert a V) =
      (-1) ^ (S \ V).card * f (insert a V) := by
    intro V _
    rw [insert_sdiff_insert, sdiff_insert_of_notMem ha]
  rw [sum_congr rfl h1, sum_congr rfl h2, sum_neg_distrib]
  ring

omit [Fintype ι] in
/-- **Möbius inversion on subsets**: summing the coefficients below `U` recovers `f U`. -/
theorem sum_mob (U : Finset ι) : ∀ f : Finset ι → R, ∑ S ∈ U.powerset, mob f S = f U := by
  induction U using Finset.induction_on with
  | empty => intro f; simp [mob]
  | @insert a U ha ih =>
    intro f
    rw [sum_powerset_insert ha, ih f]
    have : ∀ S ∈ U.powerset, mob f (insert a S) = mob (fun V => f (insert a V)) S - mob f S :=
      fun S hS => mob_insert f (fun h => ha (mem_powerset.mp hS h))
    rw [sum_congr rfl this, sum_sub_distrib, ih, ih f]
    ring

omit [Fintype ι] in
theorem andProd_ind (S U : Finset ι) : andProd S (ind U : ι → R) = if S ⊆ U then 1 else 0 := by
  unfold andProd ind
  rw [prod_boole]
  rfl

/-- **Every function of the bit planes is an exact AND-expansion**: for any `f` and any bit
pattern `U`, `f U = ∑ S, mob f S * andProd S (ind U)`. -/
theorem anf_exact (f : Finset ι → R) (U : Finset ι) :
    f U = ∑ S, mob f S * andProd S (ind U : ι → R) := by
  simp_rw [andProd_ind, mul_ite, mul_one, mul_zero]
  rw [← sum_filter, ← sum_mob U f]
  congr 1
  ext S
  simp

/-- **Int8 nonlinearities**: for plane weights `w` and any `g`, the nonlinearity of the decoded
value `g (∑ k ∈ U, w k)` is an exact AND-expansion over at most `2 ^ n` plane sets
(256 for int8). -/
theorem nonlinearity_planes (w : ι → R) (g : R → R) (U : Finset ι) :
    g (∑ k, w k * ind U k) =
      ∑ S, mob (fun V => g (∑ k ∈ V, w k)) S * andProd S (ind U : ι → R) := by
  have hx : (∑ k, w k * ind U k) = ∑ k ∈ U, w k := by
    simp [ind, mul_ite, sum_ite_mem]
  rw [hx]
  exact anf_exact (fun V => g (∑ k ∈ V, w k)) U

omit [Fintype ι] in
/-- **Uniqueness**: subset sums determine the coefficients. -/
theorem coef_unique (c c' : Finset ι → R)
    (h : ∀ U : Finset ι, ∑ S ∈ U.powerset, c S = ∑ S ∈ U.powerset, c' S) : c = c' := by
  funext U
  induction U using Finset.strongInduction with
  | H U ih =>
    have hU : U ∈ U.powerset := mem_powerset_self U
    have hrest : ∑ S ∈ U.powerset.erase U, c S = ∑ S ∈ U.powerset.erase U, c' S :=
      sum_congr rfl fun S hS => by
        have hS' := mem_erase.mp hS
        exact ih S (ssubset_of_subset_of_ne (mem_powerset.mp hS'.2) hS'.1)
    have := h U
    rw [← add_sum_erase _ _ hU, ← add_sum_erase _ _ hU, hrest] at this
    exact add_right_cancel this

omit [Fintype ι] in
/-- Any AND-expansion of `f` that holds on every bit pattern has the Möbius coefficients. -/
theorem mob_unique (f c : Finset ι → R) (h : ∀ U : Finset ι, f U = ∑ S ∈ U.powerset, c S) :
    mob f = c :=
  coef_unique _ _ fun U => by rw [sum_mob, h]

/-- **Degree of an exact expansion**: the Möbius coefficients of the `d`-th moment of the
decoded value vanish on every set of more than `d` planes. -/
theorem mob_pow_card (w : ι → R) (d : ℕ) (S : Finset ι) (hS : d < S.card) :
    mob (fun V => (∑ k ∈ V, w k) ^ d) S = 0 := by
  have hm : mob (fun V => (∑ k ∈ V, w k) ^ d) = coef w d := by
    refine mob_unique _ _ fun U => ?_
    have hb : ∀ k, (ind U k : R) * ind U k = ind U k := fun k => by
      unfold ind; split_ifs <;> simp
    have hx : (∑ k ∈ U, w k) = ∑ k, w k * ind U k := by
      simp [ind, mul_ite, sum_ite_mem]
    rw [hx, pow_eq_planes w (ind U) hb]
    simp_rw [andProd_ind, mul_ite, mul_one, mul_zero]
    rw [← sum_filter]
    congr 1
    ext T
    simp
  rw [hm]
  exact coef_card w d S hS

end STCQuant.PlaneMoment
