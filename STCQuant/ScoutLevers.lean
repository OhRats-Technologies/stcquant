import Mathlib

set_option linter.unusedSectionVars false

/-!
Scout levers for Qwen4 decode: exact invariants behind the proposed fusions and screens.

* Hyper-connection: the fused up/mixed stage is local to each output position `i`
  (`hyper_mixed_local`); inject is pointwise and its broadcast contribution to a downstream
  dot factors by group (`inject_broadcast_dot`); the grouped norm scale pulls out of a row
  dot (`dot_norm_group_split`).
* Router: softmax, its common partition, and top-8 renormalization preserve score order
  (`softmax_order_iff`, `positive_scale_topk_iff`).
* lm_head progressive planes: an unread residual in `[0, R]` bounds the remaining dot product
  by `R` times the positive/negative parts of the activation (`residual_interval`);
  a row whose upper bound is strictly below the lower bounds of `k` rows cannot be in a
  top-`k` set (`drop_not_topk`).
* Dense 6-bit: the symmetric level error inside the clip is at most half a step for any
  level count (`symQuantL_error_inside`); a 6-bit weight plus a 16-bit scale per 128 weights
  is 49/8 bits/weight (`int6r_bits_per_weight`).
-/
namespace STCQuant.ScoutLevers

open Finset

noncomputable section

section Hyper

variable {Γ I R : Type*} [Fintype Γ] [Fintype I] [Fintype R]

/-- Row dot of an up-projection row against the low-rank vector `m`. -/
def rowDot (W : R → ℝ) (m : R → ℝ) : ℝ := ∑ r, W r * m r

/-- Standard logistic sigmoid. -/
def sigmoid (x : ℝ) : ℝ := 1 / (1 + Real.exp (-x))

/-- Up-projection pre-activation for group `g` and output position `i`. -/
def hyperUp (WU : Γ → I → R → ℝ) (m : R → ℝ) (g : Γ) (i : I) : ℝ :=
  rowDot (fun r => WU g i r) m

/-- Grouped product mean after the sigmoid, for output position `i`. -/
def hyperMixed (hn : Γ → I → ℝ) (WU : Γ → I → R → ℝ) (m : R → ℝ) (G : ℝ) (i : I) : ℝ :=
  (1 / G) * ∑ g, sigmoid (hyperUp WU m g i) * hn g i

/-- **Fused up+mixed is local to one output position `i`**: changing up rows at other
positions cannot change `hyperMixed` at `i`, so a block that computes the `G` rows
`(g, i)` for a fixed `i` produces `mixed i` with no global materialization or barrier. -/
theorem hyper_mixed_local (hn : Γ → I → ℝ) (WU WU' : Γ → I → R → ℝ) (m : R → ℝ)
    (G : ℝ) (i : I) (h : ∀ g r, WU' g i r = WU g i r) :
    hyperMixed hn WU' m G i = hyperMixed hn WU m G i := by
  simp only [hyperMixed, hyperUp, rowDot, h]

/-- **Pointwise inject**: the broadcast residual injection is independent per group and
output position. -/
def hyperInject {Hs : Type*} (x : Γ → Hs → ℝ) (hs : Hs → ℝ) (w : Γ → ℝ) : Γ → Hs → ℝ :=
  fun g i => x g i + hs i * w g

/-- **Inject contribution to a downstream dot factors by group**: the broadcast term
`hs i * w g` contributes `w g` times the inner dot of the row with `hs`, so an inject
fused into the following linear or norm needs no cross-position reduction. -/
theorem inject_broadcast_dot {Hs : Type*} [Fintype Hs] (x : Γ → Hs → ℝ) (hs : Hs → ℝ)
    (w : Γ → ℝ) (W : Γ → Hs → ℝ) :
    (∑ g, ∑ i, W g i * hyperInject x hs w g i) =
      (∑ g, ∑ i, W g i * x g i) + ∑ g, w g * ∑ i, W g i * hs i := by
  simp only [hyperInject, mul_add, Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun g _ => ?_
  simp_rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => by ring

/-- **Grouped norm scale pulls out of a row dot**: writing
`hn g i = (x g i * rs g) * (1 + w g i)`, the row dot is a sum over groups of the group
scale times an inner dot of the unnormalized inputs. This is the exact invariant behind
computing group scales once per group and reusing them across all rows. -/
theorem dot_norm_group_split {n : Type*} [Fintype n] (x w : Γ → n → ℝ) (rs : Γ → ℝ)
    (W : Γ → n → ℝ) :
    (∑ g, ∑ i, W g i * ((x g i * rs g) * (1 + w g i))) =
      ∑ g, rs g * ∑ i, W g i * (x g i * (1 + w g i)) := by
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => by ring

/-- The RMS square sum of a group depends only on that group's entries, so group scales are
independent across groups. -/
theorem group_rms_independent {n : Type*} [Fintype n] (x x' : Γ → n → ℝ) (g : Γ)
    (h : ∀ i, x g i = x' g i) :
    (∑ i, (x g i) ^ 2) = ∑ i, (x' g i) ^ 2 := by
  simp only [h]

end Hyper

section Router

open scoped Real

/-- **Shifted exponentials preserve strict score order**: subtract any shift `m`, as softmax
does for range, before comparing. -/
theorem softmax_order_iff {ι : Type*} (z : ι → ℝ) (m : ℝ) (i j : ι) :
    Real.exp (z i - m) < Real.exp (z j - m) ↔ z i < z j := by
  constructor
  · intro h
    have := (Real.exp_lt_exp.mp h)
    linarith
  · intro h
    exact Real.exp_lt_exp.mpr (by linarith)

/-- **Softmax preserves top-k sets (weak order)**: comparing shifted exponentials has exactly
the same order as comparing logits, so the top-k selected set does not change. -/
theorem softmax_topk_iff {ι : Type*} (z : ι → ℝ) (m : ℝ) (S : Finset ι) :
    (∀ s ∈ S, ∀ t ∉ S, z t ≤ z s) ↔
      (∀ s ∈ S, ∀ t ∉ S, Real.exp (z t - m) ≤ Real.exp (z s - m)) := by
  constructor
  · intro h s hs t ht
    exact Real.exp_le_exp.mpr (by have := h s hs t ht; linarith)
  · intro h s hs t ht
    have := Real.exp_le_exp.mp (h s hs t ht)
    linarith

/-- **Positive renormalization preserves top-k sets**: dividing scores by a positive common
factor (the softmax partition or the top-8 sum) leaves every comparison unchanged. -/
theorem positive_scale_topk_iff {ι : Type*} (a : ι → ℝ) (c : ℝ) (hc : 0 < c) (S : Finset ι) :
    (∀ s ∈ S, ∀ t ∉ S, a t ≤ a s) ↔
      (∀ s ∈ S, ∀ t ∉ S, a t / c ≤ a s / c) := by
  constructor
  · intro h s hs t ht
    exact div_le_div_of_nonneg_right (h s hs t ht) hc.le
  · intro h s hs t ht
    have := (div_le_div_iff_of_pos_right hc).mp (h s hs t ht)
    exact this

end Router

section Planes

variable {ι : Type*} [Fintype ι]

/-- Positive part sum of an activation row. -/
def posPart (x : ι → ℝ) : ℝ := ∑ j, max (x j) 0

/-- Negative part sum of an activation row (nonpositive). -/
def negPart (x : ι → ℝ) : ℝ := ∑ j, min (x j) 0

/-- **Residual interval**: if every unread residual weight `r j` lies in `[0, R]`, then the
residual dot product lies between `R` times the negative and positive part sums of `x`. -/
theorem residual_interval (x r : ι → ℝ) (R : ℝ) (hr0 : ∀ j, 0 ≤ r j)
    (hrR : ∀ j, r j ≤ R) :
    R * negPart x ≤ ∑ j, r j * x j ∧ ∑ j, r j * x j ≤ R * posPart x := by
  constructor
  · rw [negPart, Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    rcases le_total 0 (x j) with hx | hx
    · have hmin : min (x j) 0 = 0 := min_eq_right hx
      rw [hmin, mul_zero]
      have hr : 0 ≤ r j := hr0 j
      exact mul_nonneg hr hx
    · have hmin : min (x j) 0 = x j := min_eq_left hx
      rw [hmin]; nlinarith [hrR j]
  · rw [posPart, Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    rcases le_total 0 (x j) with hx | hx
    · have hmax : max (x j) 0 = x j := max_eq_left hx
      rw [hmax]; nlinarith [hrR j]
    · have hmax : max (x j) 0 = 0 := max_eq_right hx
      rw [hmax, mul_zero]
      have hr : 0 ≤ r j := hr0 j
      exact mul_nonpos_of_nonneg_of_nonpos hr hx

/-- **Progressive plane bounds for a row**: writing the full integer weight as
`k j + r j` with residual `r` in `[0, R]` (the unread low bits in two's complement),
and a nonnegative scale `s`, the exact score lies between the known score plus `s R` times
the negative and positive part sums. -/
theorem plane_bounds (x k r : ι → ℝ) (R s : ℝ) (hs : 0 ≤ s) (hr0 : ∀ j, 0 ≤ r j)
    (hrR : ∀ j, r j ≤ R) :
    s * ((∑ j, k j * x j) + R * negPart x) ≤
        s * ∑ j, (k j + r j) * x j ∧
      s * ∑ j, (k j + r j) * x j ≤
        s * ((∑ j, k j * x j) + R * posPart x) := by
  have hsplit : (∑ j, (k j + r j) * x j) =
      (∑ j, k j * x j) + ∑ j, r j * x j := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  obtain ⟨hl, hu⟩ := residual_interval x r R hr0 hrR
  rw [hsplit]
  constructor
  · exact mul_le_mul_of_nonneg_left (by linarith) hs
  · exact mul_le_mul_of_nonneg_left (by linarith) hs

/-- **Dropping a row is sound**: if `k` rows have lower bounds strictly above the dropped
row's upper bound, then no top-k set (every member weakly beats every nonmember) can
contain the dropped row. -/
theorem drop_not_topk (z lo hi : ι → ℝ) (S : Finset ι) (j : ι)
    (hlo : ∀ s ∈ S, lo s ≤ z s) (hhi : z j ≤ hi j) (hjS : j ∉ S)
    (hsep : ∀ s ∈ S, hi j < lo s)
    (T : Finset ι) (hcard : T.card = S.card)
    (htop : ∀ t ∈ T, ∀ u ∉ T, z u ≤ z t) : j ∉ T := by
  intro hjT
  have hnot : ¬ S ⊆ T := by
    intro hsub
    have heq : S = T := Finset.eq_of_subset_of_card_le hsub (by omega)
    exact hjS (heq ▸ hjT)
  obtain ⟨s, hsS, hsT⟩ := Finset.not_subset.mp hnot
  have hle : z s ≤ z j := htop j hjT s hsT
  have hgt : hi j < lo s := hsep s hsS
  have hls : lo s ≤ z s := hlo s hsS
  linarith

end Planes

section Int6

/-- Nearest integer, ties toward `+infinity` (same definition as `Int4Clip.nearestInt`). -/
def nearestScout (x : ℝ) : ℤ := Int.floor (x + 1 / 2)

/-- Round-to-nearest is within half a step. -/
theorem abs_sub_nearestScout_le_half (x : ℝ) :
    |x - (nearestScout x : ℝ)| ≤ 1 / 2 := by
  have h1 : (nearestScout x : ℝ) ≤ x + 1 / 2 := by
    simpa [nearestScout] using Int.floor_le (x + 1 / 2)
  have h2 : x + 1 / 2 < (nearestScout x : ℝ) + 1 := by
    simp [nearestScout]
  rw [abs_le]
  constructor <;> linarith

/-- Symmetric quantizer with `L` levels per side and step `s`; saturation outside the clip. -/
def symQuantL (L s w : ℝ) : ℝ :=
  if |w| ≤ L * s then s * (nearestScout (w / s) : ℝ)
  else if 0 < w then L * s else -(L * s)

/-- **Any symmetric level error inside the clip is at most half a step** (generalizes the
int4 case `STCQuant.Int4Clip.int4_error_inside` from `L = 7` to the level count `L`). -/
theorem symQuantL_error_inside (L s w : ℝ) (hs : 0 < s) (hw : |w| ≤ L * s) :
    |w - symQuantL L s w| ≤ s / 2 := by
  rw [symQuantL, ite_eq_left hw]
  have hq := abs_sub_nearestScout_le_half (w / s)
  have hrew : w - s * (nearestScout (w / s) : ℝ) =
      s * (w / s - (nearestScout (w / s) : ℝ)) := by
    rw [mul_sub, mul_div_cancel₀ w hs.ne']
  rw [hrew, abs_mul, abs_of_pos hs]
  nlinarith [hq]

/-- **Row quantizer bound**: when the step is `A / L` for a row whose entries satisfy
`|w j| ≤ A`, every entry is inside the clip and its error is at most `A / (2 L)`. -/
theorem row_symQuantL_error_le {n : Type*} [Fintype n] (w : n → ℝ) (A L : ℝ)
    (hL : 0 < L) (hA : 0 < A) (hbound : ∀ j, |w j| ≤ A) (j : n) :
    |w j - symQuantL L (A / L) (w j)| ≤ (A / L) / 2 := by
  have hs : 0 < A / L := div_pos hA hL
  refine symQuantL_error_inside L (A / L) (w j) hs ?_
  have : L * (A / L) = A := by field_simp [hL.ne']
  rw [this]
  exact hbound j

/-- **Int6 with a 16-bit scale per 128 weights is 49/8 bits/weight** (6 + 16/128). -/
theorem int6r_bits_per_weight :
    (6 : ℝ) + 16 / 128 = 49 / 8 := by norm_num

/-- **Int6R byte fraction of int8**: 49/8 bits over 8 bits is 49/64 of the bytes. -/
theorem int6r_byte_fraction :
    ((6 : ℝ) + 16 / 128) / 8 = 49 / 64 := by norm_num

end Int6

end

end STCQuant.ScoutLevers
