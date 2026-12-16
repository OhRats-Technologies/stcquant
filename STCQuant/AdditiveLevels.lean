import Mathlib
import STCQuant.PlaneMoment
import STCQuant.BitplaneDot
import STCQuant.WalshLUT

/-! Additive four-level magnitude tables for the STC2 bit-plane dot product.

STC2 stores a magnitude from two bits `a b` as `L a b = 12 + 29 a + 60 b + 26 a b`, with
integer levels `12, 41, 72, 127`. The cross coefficient `26 = L00 - L10 - L01 + L11` is the
only term that couples the two bits. In the `(-1)`-character basis of `WalshLUT` the same
number appears as the interaction coefficient `mc3 = 26 / 4`.

This file proves:
* `zero_walsh_iff`: the `ab` Walsh coefficient vanishes exactly when the `a` increment does
  not depend on `b`, `L11 - L01 = L10 - L00` (`Additive`);
* `additive_iff_parallelogram`: equivalently the four levels satisfy `L00 + L11 = L10 + L01`;
* `and_coeff_eq_cross`: in any AND expansion `c0 + c1 a + c2 b + c3 ab` of the table the
  coefficient `c3` is forced to be `cross L` (uniqueness from `PlaneMoment.mob_unique`), so a
  non-additive table cannot be written without the `ab` term (`ab_coeff_forced`);
* `additive_dot` and `additive_dot_coeffs`: for an additive table the signed integer dot
  product of a block uses only the plane products `1, a, b, s, sa, sb`, with explicit
  coefficients, and no `ab` or `sab` plane (`BitplaneDot.planeDot_eq` by substitution).

The kernel consequence: the deployed table needs the seven weight planes
`{a, b, ab, s, sa, sb, sab}` with coefficients `{29, 60, 26, -24, -58, -120, -52}`; an
additive table needs the five planes `{a, b, s, sa, sb}` with coefficients
`{c1, c2, -2 c0, -2 c1, -2 c2}` plus the constant `c0 * sum(x)`, where `c0 = L00`,
`c1 = L10 - L00`, `c2 = L01 - L00`. Two of seven binary MMA planes are removed.

What is left to measurement: whether an additive codebook's rotated-domain NMSE stays within
a chosen factor of the unconstrained four-level Lloyd codebook on real expert weights, and
whether the two removed MMA planes reduce wall time. The integer identity below is exact;
the fp32 accumulation of the kernel and every quality number are measurements. -/
namespace STCQuant.AdditiveLevels

open Finset

/-- Cross (interaction) coefficient of a four-level magnitude table: the coefficient of the
AND term `a * b`. -/
def cross (L : Bool → Bool → ℤ) : ℤ :=
  L false false - L true false - L false true + L true true

/-- Additive form: the increment from `a` is the same in both `b` rows. -/
def Additive (L : Bool → Bool → ℤ) : Prop :=
  L true true - L false true = L true false - L false false

/-- The Walsh interaction coefficient of the table, read as a rational table, is one quarter
of the integer cross coefficient. -/
theorem mc3_eq_cross (L : Bool → Bool → ℤ) :
    STCQuant.WalshLUT.mc3 (fun a b => (L a b : ℚ)) = (cross L : ℚ) / 4 := by
  simp only [STCQuant.WalshLUT.mc3, cross]
  push_cast
  ring

/-- The Walsh coefficient vanishes exactly when the integer cross coefficient vanishes. -/
theorem mc3_eq_zero_iff (L : Bool → Bool → ℤ) :
    STCQuant.WalshLUT.mc3 (fun a b => (L a b : ℚ)) = 0 ↔ cross L = 0 := by
  rw [mc3_eq_cross]
  constructor
  · intro h
    have h' : (cross L : ℚ) = 0 := by linarith
    exact_mod_cast h'
  · intro h
    rw [h]
    norm_num

/-- **(a)** A four-level magnitude table has a zero `ab` Walsh coefficient exactly when
`L11 - L01 = L10 - L00`, that is, when the `a` increment does not depend on `b`. -/
theorem zero_walsh_iff (L : Bool → Bool → ℤ) :
    STCQuant.WalshLUT.mc3 (fun a b => (L a b : ℚ)) = 0 ↔
      L true true - L false true = L true false - L false false := by
  rw [mc3_eq_zero_iff]
  unfold cross
  constructor <;> intro h <;> omega

/-- The integer cross coefficient vanishes exactly in the additive case. -/
theorem cross_eq_zero_iff_additive (L : Bool → Bool → ℤ) :
    cross L = 0 ↔ Additive L := by
  unfold Additive cross
  constructor <;> intro h <;> omega

/-- The four levels form a parallelogram: equal sums on the two diagonals. -/
theorem additive_iff_parallelogram (L : Bool → Bool → ℤ) :
    Additive L ↔ L false false + L true true = L true false + L false true := by
  unfold Additive
  constructor <;> intro h <;> omega

/-- **AND expansion with explicit coefficients.** Every four-level table is
`L00 + c1 a + c2 b + c3 ab` with `c1 = L10 - L00`, `c2 = L01 - L00`, `c3 = cross L`. -/
theorem table_and_expansion (L : Bool → Bool → ℤ) (a b : Bool) :
    L a b = L false false + (L true false - L false false) * STCQuant.BitplaneDot.z a
      + (L false true - L false false) * STCQuant.BitplaneDot.z b
      + cross L * (STCQuant.BitplaneDot.z a * STCQuant.BitplaneDot.z b) := by
  cases a <;> cases b <;> simp [cross, STCQuant.BitplaneDot.z]
  omega

/-- Coefficients of a four-term AND expansion, indexed by the set of planes that are ANDed
together. -/
def andCoef (c0 c1 c2 c3 : ℤ) (S : Finset (Fin 2)) : ℤ :=
  if S = ∅ then c0
  else if S = {(0 : Fin 2)} then c1
  else if S = {1} then c2
  else c3

/-- Every finite subset of the two bit positions is one of the four patterns. -/
theorem finset_fin_two_cases (U : Finset (Fin 2)) :
    U = ∅ ∨ U = {(0 : Fin 2)} ∨ U = {1} ∨ U = {(0 : Fin 2), 1} := by
  by_cases h0 : (0 : Fin 2) ∈ U <;> by_cases h1 : (1 : Fin 2) ∈ U
  · right; right; right
    ext x; fin_cases x <;> simp [h0, h1]
  · right; left
    ext x; fin_cases x <;> simp [h0, h1]
  · right; right; left
    ext x; fin_cases x <;> simp [h0, h1]
  · left
    ext x; fin_cases x <;> simp [h0, h1]

/-- The table read as a set function on the two bit positions (`0` is `a`, `1` is `b`). -/
def setFn (L : Bool → Bool → ℤ) (U : Finset (Fin 2)) : ℤ :=
  L (decide ((0 : Fin 2) ∈ U)) (decide ((1 : Fin 2) ∈ U))

/-- Sum of the expansion coefficients over the patterns below the empty set. -/
theorem sum_powerset_empty (c0 c1 c2 c3 : ℤ) :
    (∑ S ∈ (∅ : Finset (Fin 2)).powerset, andCoef c0 c1 c2 c3 S) = c0 := by
  rw [show (∅ : Finset (Fin 2)).powerset = {∅} by decide]
  simp [andCoef]

/-- Sum of the expansion coefficients over the patterns below `{a}`. -/
theorem sum_powerset_zero (c0 c1 c2 c3 : ℤ) :
    (∑ S ∈ ({(0 : Fin 2)} : Finset (Fin 2)).powerset, andCoef c0 c1 c2 c3 S)
      = c0 + c1 := by
  rw [show ({(0 : Fin 2)} : Finset (Fin 2)).powerset =
      ({∅, {(0 : Fin 2)}} : Finset (Finset (Fin 2))) by decide]
  simp [andCoef]

/-- Sum of the expansion coefficients over the patterns below `{b}`. -/
theorem sum_powerset_one (c0 c1 c2 c3 : ℤ) :
    (∑ S ∈ ({(1 : Fin 2)} : Finset (Fin 2)).powerset, andCoef c0 c1 c2 c3 S)
      = c0 + c2 := by
  rw [show ({(1 : Fin 2)} : Finset (Fin 2)).powerset =
      ({∅, {1}} : Finset (Finset (Fin 2))) by decide]
  simp [andCoef]

/-- Sum of the expansion coefficients over all patterns of two bits. -/
theorem sum_powerset_pair (c0 c1 c2 c3 : ℤ) :
    (∑ S ∈ ({(0 : Fin 2), 1} : Finset (Fin 2)).powerset, andCoef c0 c1 c2 c3 S)
      = c0 + c1 + c2 + c3 := by
  rw [show ({(0 : Fin 2), 1} : Finset (Fin 2)).powerset =
      ({{}, {(0 : Fin 2)}, {1}, {(0 : Fin 2), 1}} : Finset (Finset (Fin 2))) by decide]
  rw [Finset.sum_insert (show (∅ : Finset (Fin 2)) ∉
      ({{(0 : Fin 2)}, {1}, {(0 : Fin 2), 1}} : Finset (Finset (Fin 2))) by decide)]
  rw [Finset.sum_insert (show ({(0 : Fin 2)} : Finset (Fin 2)) ∉
      ({{1}, {(0 : Fin 2), 1}} : Finset (Finset (Fin 2))) by decide)]
  rw [Finset.sum_insert (show ({1} : Finset (Fin 2)) ∉
      ({{(0 : Fin 2), 1}} : Finset (Finset (Fin 2))) by decide)]
  rw [Finset.sum_singleton]
  have hne : ({(0 : Fin 2), 1} : Finset (Fin 2)) ≠ {(0 : Fin 2)} := by decide
  simp [andCoef, hne]
  ring

/-- The top Möbius coefficient of the table is the cross coefficient. This is
`PlaneMoment.mob` by substitution, not a new definition. -/
theorem mob_setFn_full (L : Bool → Bool → ℤ) :
    STCQuant.PlaneMoment.mob (setFn L) {(0 : Fin 2), 1} = cross L := by
  have hps : ({(0 : Fin 2), 1} : Finset (Fin 2)).powerset =
      ({{}, {(0 : Fin 2)}, {1}, {(0 : Fin 2), 1}} : Finset (Finset (Fin 2))) := by
    decide
  unfold STCQuant.PlaneMoment.mob
  rw [hps]
  rw [Finset.sum_insert (show (∅ : Finset (Fin 2)) ∉
      ({{(0 : Fin 2)}, {1}, {(0 : Fin 2), 1}} : Finset (Finset (Fin 2))) by decide)]
  rw [Finset.sum_insert (show ({(0 : Fin 2)} : Finset (Fin 2)) ∉
      ({{1}, {(0 : Fin 2), 1}} : Finset (Finset (Fin 2))) by decide)]
  rw [Finset.sum_insert (show ({1} : Finset (Fin 2)) ∉
      ({{(0 : Fin 2), 1}} : Finset (Finset (Fin 2))) by decide)]
  rw [Finset.sum_singleton]
  have hdiff : ({(0 : Fin 2), 1} : Finset (Fin 2)) \ {(0 : Fin 2)} = {1} := by decide
  rw [hdiff]
  simp [setFn, cross]
  ring

/-- **Uniqueness of the `ab` coefficient.** If a table is written as
`c0 + c1 a + c2 b + c3 ab`, then `c3` is the cross coefficient. This is
`PlaneMoment.mob_unique` applied to the four patterns. -/
theorem and_coeff_eq_cross (L : Bool → Bool → ℤ) (c0 c1 c2 c3 : ℤ)
    (h : ∀ a b, L a b = c0 + c1 * STCQuant.BitplaneDot.z a
      + c2 * STCQuant.BitplaneDot.z b
      + c3 * (STCQuant.BitplaneDot.z a * STCQuant.BitplaneDot.z b)) :
    c3 = cross L := by
  have hfull : STCQuant.PlaneMoment.mob (setFn L) = andCoef c0 c1 c2 c3 := by
    refine STCQuant.PlaneMoment.mob_unique _ _ fun U => ?_
    rcases finset_fin_two_cases U with rfl | rfl | rfl | rfl
    · rw [sum_powerset_empty]
      simpa [setFn, STCQuant.BitplaneDot.z] using h false false
    · rw [sum_powerset_zero]
      simpa [setFn, STCQuant.BitplaneDot.z] using h true false
    · rw [sum_powerset_one]
      simpa [setFn, STCQuant.BitplaneDot.z] using h false true
    · rw [sum_powerset_pair]
      simpa [setFn, STCQuant.BitplaneDot.z] using h true true
  have h1 : STCQuant.PlaneMoment.mob (setFn L) {(0 : Fin 2), 1}
      = andCoef c0 c1 c2 c3 {(0 : Fin 2), 1} := by rw [hfull]
  rw [mob_setFn_full] at h1
  rw [h1]
  have hne0 : ({(0 : Fin 2), 1} : Finset (Fin 2)) ≠ ∅ := by decide
  have hne1 : ({(0 : Fin 2), 1} : Finset (Fin 2)) ≠ {(0 : Fin 2)} := by decide
  have hne2 : ({(0 : Fin 2), 1} : Finset (Fin 2)) ≠ {1} := by decide
  simp [andCoef, hne0, hne1, hne2]

/-- A table with no `ab` term in its AND expansion is additive: the `ab` coefficient is
forced to be the cross coefficient, so a non-additive table needs the `ab` plane. -/
theorem ab_coeff_forced (L : Bool → Bool → ℤ) (c0 c1 c2 : ℤ)
    (h : ∀ a b, L a b = c0 + c1 * STCQuant.BitplaneDot.z a
      + c2 * STCQuant.BitplaneDot.z b) :
    cross L = 0 := by
  have h' : ∀ a b, L a b = c0 + c1 * STCQuant.BitplaneDot.z a
      + c2 * STCQuant.BitplaneDot.z b
      + 0 * (STCQuant.BitplaneDot.z a * STCQuant.BitplaneDot.z b) := by
    intro a b
    rw [h a b]
    ring
  exact (and_coeff_eq_cross L c0 c1 c2 0 h').symm

/-- `z` of an AND is the product of the `z`s. -/
theorem z_and (u v : Bool) :
    STCQuant.BitplaneDot.z (u && v)
      = STCQuant.BitplaneDot.z u * STCQuant.BitplaneDot.z v := by
  cases u <;> cases v <;> rfl

/-- **(b) Five-plane signed dot product.** For an additive magnitude table, the signed
integer block dot product with an int8 activation is exactly the constant plane plus the
five weight planes `a, b, s, sa, sb`. No `ab` or `sab` plane appears. -/
theorem additive_dot {n : ℕ} (L : Bool → Bool → ℤ) (hL : cross L = 0)
    (s a b : Fin n → Bool) (x : Fin n → Fin 256) :
    (∑ i, (1 - 2 * STCQuant.BitplaneDot.z (s i)) * L (a i) (b i)
        * STCQuant.BitplaneDot.sbyte (x i))
      = L false false
          * (STCQuant.BitplaneDot.planeDot (fun _ => true) x
            - 2 * STCQuant.BitplaneDot.planeDot s x)
        + (L true false - L false false)
          * (STCQuant.BitplaneDot.planeDot a x
            - 2 * STCQuant.BitplaneDot.planeDot (fun i => s i && a i) x)
        + (L false true - L false false)
          * (STCQuant.BitplaneDot.planeDot b x
            - 2 * STCQuant.BitplaneDot.planeDot (fun i => s i && b i) x) := by
  have hexp : ∀ i, L (a i) (b i)
      = L false false + (L true false - L false false) * STCQuant.BitplaneDot.z (a i)
        + (L false true - L false false) * STCQuant.BitplaneDot.z (b i) := by
    intro i
    have h := table_and_expansion L (a i) (b i)
    rw [hL] at h
    simpa using h
  simp_rw [STCQuant.BitplaneDot.planeDot_eq, hexp]
  simp only [mul_sub, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [z_and, z_and]
  cases s i <;> cases a i <;> cases b i <;>
    simp [STCQuant.BitplaneDot.z] <;> ring

/-- **(b) Kernel form.** The same dot product written as six integer plane coefficients, the
form the binary-MMA kernel evaluates:
`c0 sum(x) + c1 a + c2 b - 2 c0 s - 2 c1 sa - 2 c2 sb`. -/
theorem additive_dot_coeffs {n : ℕ} (L : Bool → Bool → ℤ) (hL : cross L = 0)
    (s a b : Fin n → Bool) (x : Fin n → Fin 256) :
    (∑ i, (1 - 2 * STCQuant.BitplaneDot.z (s i)) * L (a i) (b i)
        * STCQuant.BitplaneDot.sbyte (x i))
      = L false false * STCQuant.BitplaneDot.planeDot (fun _ => true) x
        + (L true false - L false false) * STCQuant.BitplaneDot.planeDot a x
        + (L false true - L false false) * STCQuant.BitplaneDot.planeDot b x
        + (-2 * L false false) * STCQuant.BitplaneDot.planeDot s x
        + (-2 * (L true false - L false false))
          * STCQuant.BitplaneDot.planeDot (fun i => s i && a i) x
        + (-2 * (L false true - L false false))
          * STCQuant.BitplaneDot.planeDot (fun i => s i && b i) x := by
  rw [additive_dot L hL s a b x]
  ring

/-- The deployed STC2 integer level table (`stcquant/stc2_repack.py`, LUT `{12, 41, 72, 127}`;
`patches/stc2_swar_dp4a.cu`, `mag4 = 12 + 29 a + 60 b + 26 a b`). -/
def deployed : Bool → Bool → ℤ
  | false, false => 12
  | true, false => 41
  | false, true => 72
  | true, true => 127

/-- The deployed cross coefficient is `26 = 12 - 41 - 72 + 127`. -/
theorem deployed_cross : cross deployed = 26 := by decide

/-- The deployed table is not additive, so it needs the `ab` and `sab` planes. -/
theorem deployed_not_additive : ¬ Additive deployed := by
  intro h
  have h2 : cross deployed = 0 := (cross_eq_zero_iff_additive deployed).mpr h
  rw [deployed_cross] at h2
  exact absurd h2 (by decide)

/-- In any AND expansion of the deployed table the `ab` coefficient is `26`. Since it is
nonzero, the deployed table admits no three-term expansion: the `ab` and `sab` planes cannot
be dropped without changing the decoded weights. -/
theorem deployed_ab_coefficient (c0 c1 c2 c3 : ℤ)
    (h : ∀ a b, deployed a b = c0 + c1 * STCQuant.BitplaneDot.z a
      + c2 * STCQuant.BitplaneDot.z b
      + c3 * (STCQuant.BitplaneDot.z a * STCQuant.BitplaneDot.z b)) :
    c3 = 26 := by
  rw [and_coeff_eq_cross deployed c0 c1 c2 c3 h, deployed_cross]

/-- Affine changes of the level table preserve additivity. Rescaling an integer LUT to maximum
`127`, or clearing its offset to zero, does not change the plane structure: equal outer gaps
remain equal. -/
theorem affine_additive (L : Bool → Bool → ℤ) (h : Additive L) (p q : ℤ) :
    Additive (fun a b => p * L a b + q) := by
  unfold Additive at h ⊢
  calc
    p * L true true + q - (p * L false true + q)
        = p * (L true true - L false true) := by ring
    _ = p * (L true false - L false false) := by rw [h]
    _ = p * L true false + q - (p * L false false + q) := by ring

end STCQuant.AdditiveLevels
