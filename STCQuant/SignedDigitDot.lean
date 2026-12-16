import Mathlib
import STCQuant.WalshLUT
import STCQuant.BitplaneDot

/-! Signed-digit activations and XOR-popcount STC2 dot products.

A signed-digit value with `k` bits `b : Fin k → Bool` is
`sdVal b = ∑ j, 2^j * (-1)^(b j)`, using the bipolar sign `sgnB` from `WalshLUT`.
Every odd integer of magnitude below `2^k` has exactly one such representation
(`signed_digit_unique`), while every signed-digit value is odd (`sdVal_odd`), so
signed digits alone cannot represent even int8 values.

For ±1 weight planes `p, q : Fin n → Bool`, the XOR-popcount identity
`∑ i, sgnB (p i) * sgnB (q i) = n - 2 * popc (p XOR q)` is reused from
`WalshLUT.binary_dot_eq_card`.

The STC2 weight `weight s a b = (-1)^s * (12 + 29 a + 60 b + 26 a b)` has the exact
four-character expansion
`2 * weight s a b = 126 * S - 42 * SA - 73 * SB + 13 * SAB`,
where `S = (-1)^s`, `A = (-1)^a`, `B = (-1)^b` and the planes are XORs of the bits.
Combining this with signed-digit activations gives an exact integer dot product with
`4 * k` distinct XOR-popcount plane products, no activation-dependent correction term,
and only the block-independent constant `12 * n * (2^k - 1)`. The current `{0,1}`
expansion in `BitplaneDot.bitplane_dot` uses 8 weight planes (7 nonconstant mma planes
plus the constant block-sum correction) times 8 int8 bit planes. -/

namespace STCQuant.SignedDigitDot

open Finset
open STCQuant.WalshLUT

/-! ## Signed-digit values -/

/-- Signed-digit value with weights `2^j` and digits `sgnB` in `{+1, -1}`. -/
def sdVal {k : ℕ} (b : Fin k → Bool) : ℤ :=
  ∑ j : Fin k, (2 : ℤ) ^ (j : ℕ) * (sgnB (b j) : ℤ)

/-- Ordinary `k`-bit unsigned value of the same bit pattern. -/
def bitVal {k : ℕ} (b : Fin k → Bool) : ℕ :=
  ∑ j : Fin k, (if b j then 1 else 0) * 2 ^ (j : ℕ)

theorem sum_pow_two (k : ℕ) :
    ∑ j : Fin k, (2 : ℤ) ^ (j : ℕ) = (2 : ℤ) ^ k - 1 := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero, pow_zero]
    have hstep : ∑ i : Fin k, (2 : ℤ) ^ ((i.succ : Fin (k + 1)) : ℕ) =
        ∑ i : Fin k, (2 : ℤ) * (2 : ℤ) ^ (i : ℕ) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Fin.val_succ, pow_succ']
    rw [hstep, ← Finset.mul_sum, ih]
    rw [pow_succ']
    ring_nf

theorem bitVal_succ {k : ℕ} (b : Fin (k + 1) → Bool) :
    bitVal b = (if b 0 then 1 else 0) + 2 * bitVal (fun i : Fin k => b i.succ) := by
  unfold bitVal
  rw [Fin.sum_univ_succ]
  simp only [Fin.val_zero, pow_zero, mul_one]
  congr 1
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Fin.val_succ]
  ring_nf

theorem sdVal_eq_affine {k : ℕ} (b : Fin k → Bool) :
    sdVal b = (2 : ℤ) ^ k - 1 - 2 * (bitVal b : ℤ) := by
  unfold sdVal bitVal
  push_cast
  have hterm : ∀ j : Fin k,
      (2 : ℤ) ^ (j : ℕ) * (sgnB (b j) : ℤ) =
        (2 : ℤ) ^ (j : ℕ) * (1 - 2 * (if b j then (1 : ℤ) else 0)) := by
    intro j
    cases b j <;> simp [sgnB]
  simp_rw [hterm, mul_sub, mul_one, Finset.sum_sub_distrib, sum_pow_two]
  rw [Finset.mul_sum]
  ring_nf

theorem bitVal_lt {k : ℕ} (b : Fin k → Bool) : bitVal b < 2 ^ k := by
  induction k with
  | zero =>
    simp [bitVal]
  | succ k ih =>
    rw [bitVal_succ, pow_succ]
    have hb : (if b 0 then 1 else 0) ≤ 1 := by cases b 0 <;> simp
    have hih := ih (fun i : Fin k => b i.succ)
    omega

theorem bitVal_surjective : ∀ (k : ℕ) (n : ℕ), n < 2 ^ k →
    ∃ b : Fin k → Bool, bitVal b = n := by
  intro k
  induction k with
  | zero =>
    intro n hn
    have hn0 : n = 0 := by simpa using hn
    refine ⟨fun i => Fin.elim0 i, ?_⟩
    subst hn0
    simp [bitVal]
  | succ k ih =>
    intro n hn
    have hr : n / 2 < 2 ^ k := by
      rw [pow_succ] at hn
      omega
    obtain ⟨c, hc⟩ := ih (n / 2) hr
    let b : Fin (k + 1) → Bool :=
      Fin.cases (n % 2 == 1) (fun j => c j)
    refine ⟨b, ?_⟩
    rw [bitVal_succ]
    have hzero : b 0 = (n % 2 == 1) := Fin.cases_zero
    have hsucc : (fun i : Fin k => b i.succ) = c := by
      funext i
      exact Fin.cases_succ i
    rw [hzero, hsucc, hc]
    have hmod : n % 2 = 0 ∨ n % 2 = 1 := Nat.mod_two_eq_zero_or_one n
    have hdiv := Nat.div_add_mod n 2
    rcases hmod with h0 | h1
    · simp [h0]; omega
    · simp [h1]; omega

theorem bitVal_injective : ∀ {k : ℕ} (b c : Fin k → Bool),
    bitVal b = bitVal c → b = c := by
  intro k
  induction k with
  | zero =>
    intro b c _
    funext i
    exact Fin.elim0 i
  | succ k ih =>
    intro b c h
    rw [bitVal_succ b, bitVal_succ c] at h
    have hbits : b 0 = c 0 := by
      cases hb : b 0 <;> cases hc : c 0 <;> simp [hb, hc] at h ⊢ <;> omega
    rw [hbits] at h
    have htailVal : bitVal (fun i : Fin k => b i.succ) =
        bitVal (fun i : Fin k => c i.succ) := by omega
    have htail := ih _ _ htailVal
    funext i
    refine Fin.cases ?_ ?_ i
    · exact hbits
    · intro j
      exact congrFun htail j

theorem sdVal_injective {k : ℕ} : Function.Injective (@sdVal k) := by
  intro b c h
  rw [sdVal_eq_affine, sdVal_eq_affine] at h
  have hbit : bitVal b = bitVal c := by omega
  exact bitVal_injective b c hbit

theorem sdVal_odd {k : ℕ} (hk : 0 < k) (b : Fin k → Bool) : Odd (sdVal b) := by
  rw [sdVal_eq_affine]
  obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.pos_iff_ne_zero.mp hk)
  have hpow : (2 : ℤ) ^ k = 2 * (2 : ℤ) ^ m := by
    rw [hm, pow_succ']
  refine ⟨(2 : ℤ) ^ m - 1 - (bitVal b : ℤ), ?_⟩
  rw [hpow]
  ring_nf

theorem sdVal_abs_le {k : ℕ} (b : Fin k → Bool) :
    |sdVal b| ≤ (2 : ℤ) ^ k - 1 := by
  rw [sdVal_eq_affine]
  have hlt : (bitVal b : ℤ) < (2 : ℤ) ^ k := by
    exact_mod_cast bitVal_lt b
  have hnn : (0 : ℤ) ≤ (bitVal b : ℤ) := by positivity
  have hpow : (2 : ℤ) ^ k - 1 ≥ 0 := by
    have hpos : (0 : ℤ) < (2 : ℤ) ^ k := by positivity
    omega
  rw [abs_le]
  constructor <;> omega

theorem sdVal_exists {k : ℕ} {x : ℤ} (hodd : Odd x)
    (hx : |x| < (2 : ℤ) ^ k) : ∃ b : Fin k → Bool, sdVal b = x := by
  by_cases hk0 : k = 0
  · subst hk0
    obtain ⟨m, hm⟩ := hodd
    simp only [pow_zero] at hx
    rw [abs_lt] at hx
    omega
  · have hk : 0 < k := Nat.pos_of_ne_zero hk0
    obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.pos_iff_ne_zero.mp hk)
    let A : ℤ := (2 : ℤ) ^ k - 1
    have hAodd : Odd A := by
      refine ⟨(2 : ℤ) ^ m - 1, ?_⟩
      dsimp [A]
      rw [show (2 : ℤ) ^ k = 2 * (2 : ℤ) ^ m by rw [hm, pow_succ']]
      ring_nf
    obtain ⟨r, hr⟩ : Even (A - x) := hAodd.sub_odd hodd
    have hpow : (0 : ℤ) < (2 : ℤ) ^ k := by positivity
    have hx' : -((2 : ℤ) ^ k) < x ∧ x < (2 : ℤ) ^ k := abs_lt.mp hx
    have hr0 : (0 : ℤ) ≤ r := by dsimp [A] at hr; omega
    have hrlt : r < (2 : ℤ) ^ k := by dsimp [A] at hr; omega
    have hrnat : r.toNat < 2 ^ k := by
      have : (r.toNat : ℤ) = r := Int.toNat_of_nonneg hr0
      have hlt : (r.toNat : ℤ) < (2 : ℤ) ^ k := by omega
      exact_mod_cast hlt
    obtain ⟨b, hb⟩ := bitVal_surjective k r.toNat hrnat
    refine ⟨b, ?_⟩
    rw [sdVal_eq_affine, hb]
    have hto : (r.toNat : ℤ) = r := Int.toNat_of_nonneg hr0
    rw [hto]
    dsimp [A] at hr
    omega

theorem signed_digit_unique {k : ℕ} {x : ℤ} (hodd : Odd x)
    (hx : |x| < (2 : ℤ) ^ k) :
    ∃! b : Fin k → Bool, sdVal b = x := by
  obtain ⟨b, hb⟩ := sdVal_exists hodd hx
  exact ⟨b, hb, fun c hc => sdVal_injective (by rw [hc, hb])⟩

/-- Eight signed digits represent exactly the 256 odd integers in `[-255, 255]`. -/
theorem odd_int8_unique {x : ℤ} (hodd : Odd x) (hx : |x| ≤ 255) :
    ∃! b : Fin 8 → Bool, sdVal b = x := by
  apply signed_digit_unique hodd
  norm_num at hx ⊢
  omega

theorem even_not_sdVal {k : ℕ} (hk : 0 < k) (b : Fin k → Bool) : ¬ Even (sdVal b) := by
  intro he
  have ho := sdVal_odd hk b
  rw [Int.odd_iff] at ho
  rw [Int.even_iff] at he
  omega

/-! ## XOR-popcount identity -/

/-- Popcount of the XOR of two Boolean planes, as an integer. -/
def xorPopc {n : ℕ} (p q : Fin n → Bool) : ℤ :=
  ((univ.filter fun i => xor (p i) (q i)).card : ℤ)

theorem xorPopc_eq_ne_card {n : ℕ} (p q : Fin n → Bool) :
    xorPopc p q = ((univ.filter fun i => p i ≠ q i).card : ℤ) := by
  unfold xorPopc
  apply congrArg (fun s : Finset (Fin n) => (s.card : ℤ))
  apply Finset.filter_congr
  intro i _
  simp

/-- For ±1 vectors, `a dot b = n - 2 * popc (a XOR b)`. -/
theorem xor_popc_identity {n : ℕ} (p q : Fin n → Bool) :
    ∑ i, (sgnB (p i) : ℤ) * (sgnB (q i) : ℤ) = (n : ℤ) - 2 * xorPopc p q := by
  rw [xorPopc_eq_ne_card]
  exact binary_dot_eq_card n p q

/-! ## STC2 weight planes and signed-digit dot product -/

/-- Four bipolar STC2 weight planes `S, SA, SB, SAB` encoded as bit masks. -/
def wPlane : Fin 4 → Bool × Bool × Bool → Bool
  | 0, x => x.1
  | 1, x => xor x.1 x.2.1
  | 2, x => xor x.1 x.2.2
  | 3, x => xor (xor x.1 x.2.1) x.2.2

/-- Coefficients of `2 * weight` in the four bipolar planes. -/
def wCoef : Fin 4 → ℤ
  | 0 => 126
  | 1 => -42
  | 2 => -73
  | 3 => 13

/-- `2 * weight` expanded in the four bipolar planes with integer coefficients. -/
theorem two_mul_weight (s a b : Bool) :
    2 * STCQuant.BitplaneDot.weight s a b =
      ∑ r : Fin 4, wCoef r * (sgnB (wPlane r (s, a, b)) : ℤ) := by
  cases s <;> cases a <;> cases b <;>
    simp [wPlane, wCoef, STCQuant.BitplaneDot.weight, STCQuant.BitplaneDot.mag,
      STCQuant.BitplaneDot.z, sgnB, Fin.sum_univ_four]

/-- One weight character plane evaluated elementwise. -/
def wChar {n : ℕ} (r : Fin 4) (s a b : Fin n → Bool) : Fin n → Bool :=
  fun i => wPlane r (s i, a i, b i)

/-- Signed plane sum of one weight character against signed-digit activation plane `j`. -/
def pairSum {n k : ℕ} (r : Fin 4) (s a b : Fin n → Bool)
    (X : Fin n → Fin k → Bool) : ℤ :=
  ∑ j : Fin k, (2 : ℤ) ^ (j : ℕ) *
    ((n : ℤ) - 2 * xorPopc (wChar r s a b) (fun i => X i j))

/-- Signed-digit activation value per element. -/
def sdVec {n k : ℕ} (X : Fin n → Fin k → Bool) : Fin n → ℤ :=
  fun i => sdVal (X i)

/-- Integer dot product of STC2 weights with signed-digit activations. -/
def signedDigitDot {n k : ℕ} (s a b : Fin n → Bool) (X : Fin n → Fin k → Bool) : ℤ :=
  ∑ i, STCQuant.BitplaneDot.weight (s i) (a i) (b i) * sdVal (X i)

theorem signed_digit_dot_expansion {n k : ℕ} (s a b : Fin n → Bool)
    (X : Fin n → Fin k → Bool) :
    2 * signedDigitDot s a b X =
      ∑ r : Fin 4, wCoef r * pairSum r s a b X := by
  unfold signedDigitDot pairSum
  rw [Finset.mul_sum]
  have hterm : ∀ i : Fin n,
      2 * (STCQuant.BitplaneDot.weight (s i) (a i) (b i) * sdVal (X i)) =
        ∑ r : Fin 4, wCoef r * (sgnB (wChar r s a b i) : ℤ) *
          ∑ j : Fin k, (2 : ℤ) ^ (j : ℕ) * (sgnB (X i j) : ℤ) := by
    intro i
    have hw := two_mul_weight (s i) (a i) (b i)
    calc
      2 * (STCQuant.BitplaneDot.weight (s i) (a i) (b i) * sdVal (X i))
          = (2 * STCQuant.BitplaneDot.weight (s i) (a i) (b i)) * sdVal (X i) := by ring_nf
      _ = (∑ r : Fin 4, wCoef r * (sgnB (wPlane r (s i, a i, b i)) : ℤ)) * sdVal (X i) := by
            rw [← hw]
      _ = (∑ r : Fin 4, wCoef r * (sgnB (wChar r s a b i) : ℤ)) *
            ∑ j : Fin k, (2 : ℤ) ^ (j : ℕ) * (sgnB (X i j) : ℤ) := by
            rfl
      _ = ∑ r : Fin 4, wCoef r * (sgnB (wChar r s a b i) : ℤ) *
            ∑ j : Fin k, (2 : ℤ) ^ (j : ℕ) * (sgnB (X i j) : ℤ) := by
            rw [Finset.sum_mul]
  simp_rw [hterm]
  calc
    ∑ i : Fin n, ∑ r : Fin 4, wCoef r * (sgnB (wChar r s a b i) : ℤ) *
        ∑ j : Fin k, (2 : ℤ) ^ (j : ℕ) * (sgnB (X i j) : ℤ)
        = ∑ r : Fin 4, ∑ i : Fin n, wCoef r * (sgnB (wChar r s a b i) : ℤ) *
            ∑ j : Fin k, (2 : ℤ) ^ (j : ℕ) * (sgnB (X i j) : ℤ) := by
          rw [Finset.sum_comm]
    _ = ∑ r : Fin 4, ∑ j : Fin k, ∑ i : Fin n,
          wCoef r * (2 : ℤ) ^ (j : ℕ) *
            ((sgnB (wChar r s a b i) : ℤ) * (sgnB (X i j) : ℤ)) := by
          refine Finset.sum_congr rfl fun r _ => ?_
          calc
            ∑ i : Fin n, wCoef r * (sgnB (wChar r s a b i) : ℤ) *
                ∑ j : Fin k, (2 : ℤ) ^ (j : ℕ) * (sgnB (X i j) : ℤ)
              = ∑ i : Fin n, ∑ j : Fin k,
                  wCoef r * (2 : ℤ) ^ (j : ℕ) *
                    ((sgnB (wChar r s a b i) : ℤ) * (sgnB (X i j) : ℤ)) := by
                refine Finset.sum_congr rfl fun i _ => ?_
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun j _ => ?_
                ring_nf
            _ = ∑ j : Fin k, ∑ i : Fin n,
                  wCoef r * (2 : ℤ) ^ (j : ℕ) *
                    ((sgnB (wChar r s a b i) : ℤ) * (sgnB (X i j) : ℤ)) := by
                rw [Finset.sum_comm]
    _ = ∑ r : Fin 4, wCoef r * pairSum r s a b X := by
          refine Finset.sum_congr rfl fun r _ => ?_
          unfold pairSum
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          have hsum : ((n : ℤ) - 2 * xorPopc (wChar r s a b) (fun i => X i j)) =
              ∑ i : Fin n, (sgnB (wChar r s a b i) : ℤ) * (sgnB (X i j) : ℤ) :=
            (xor_popc_identity (wChar r s a b) (fun i => X i j)).symm
          rw [hsum]
          calc
            ∑ i : Fin n, wCoef r * (2 : ℤ) ^ (j : ℕ) *
                ((sgnB (wChar r s a b i) : ℤ) * (sgnB (X i j) : ℤ))
              = ∑ i : Fin n, wCoef r * ((2 : ℤ) ^ (j : ℕ) *
                  ((sgnB (wChar r s a b i) : ℤ) * (sgnB (X i j) : ℤ))) := by
                refine Finset.sum_congr rfl fun i _ => ?_
                ring_nf
            _ = wCoef r * ∑ i : Fin n, (2 : ℤ) ^ (j : ℕ) *
                  ((sgnB (wChar r s a b i) : ℤ) * (sgnB (X i j) : ℤ)) := by
                rw [Finset.mul_sum]
            _ = wCoef r * ((2 : ℤ) ^ (j : ℕ) * ∑ i : Fin n,
                  (sgnB (wChar r s a b i) : ℤ) * (sgnB (X i j) : ℤ)) := by
                congr 1
                rw [Finset.mul_sum]

/-- Explicit XOR-popcount form: no activation-dependent correction term; the only
constant term is `12 * n * (2^k - 1)`, independent of the activation data. -/
theorem signed_digit_dot_xorpopc {n k : ℕ} (s a b : Fin n → Bool)
    (X : Fin n → Fin k → Bool) :
    signedDigitDot s a b X =
      12 * (n : ℤ) * ((2 : ℤ) ^ k - 1) -
        ∑ r : Fin 4, ∑ j : Fin k,
          wCoef r * (2 : ℤ) ^ (j : ℕ) *
            xorPopc (wChar r s a b) (fun i => X i j) := by
  have hexp := signed_digit_dot_expansion s a b X
  unfold pairSum at hexp
  have hcoefsum : ∑ r : Fin 4, wCoef r = 24 := by
    simp [wCoef, Fin.sum_univ_four]
  have hsum : ∑ r : Fin 4, wCoef r *
      ∑ j : Fin k, (2 : ℤ) ^ (j : ℕ) * ((n : ℤ) - 2 * xorPopc (wChar r s a b) (fun i => X i j)) =
      ∑ r : Fin 4, ∑ j : Fin k, wCoef r * (2 : ℤ) ^ (j : ℕ) * (n : ℤ) -
        ∑ r : Fin 4, ∑ j : Fin k, wCoef r * (2 : ℤ) ^ (j : ℕ) * (2 : ℤ) *
          xorPopc (wChar r s a b) (fun i => X i j) := by
    -- expand each sum
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Finset.mul_sum]
    have hpt : ∀ j : Fin k,
        wCoef r * ((2 : ℤ) ^ (j : ℕ) * ((n : ℤ) - 2 * xorPopc (wChar r s a b) (fun i => X i j))) =
        wCoef r * (2 : ℤ) ^ (j : ℕ) * (n : ℤ) -
        wCoef r * (2 : ℤ) ^ (j : ℕ) * (2 : ℤ) *
          xorPopc (wChar r s a b) (fun i => X i j) := by
      intro j; ring_nf
    simp_rw [hpt]
    rw [Finset.sum_sub_distrib]
  -- combine into form with 12*n*(2^k-1)
  have hconst :
      ∑ r : Fin 4, ∑ j : Fin k, wCoef r * (2 : ℤ) ^ (j : ℕ) * (n : ℤ) =
        12 * (n : ℤ) * ((2 : ℤ) ^ k - 1) * 2 := by
    have hstep : ∀ r : Fin 4,
        ∑ j : Fin k, wCoef r * (2 : ℤ) ^ (j : ℕ) * (n : ℤ) =
          wCoef r * (n : ℤ) * ((2 : ℤ) ^ k - 1) := by
      intro r
      rw [← Finset.sum_mul, ← Finset.mul_sum, sum_pow_two]
      ring_nf
    simp_rw [hstep]
    rw [← Finset.sum_mul, ← Finset.sum_mul, hcoefsum]
    ring_nf
  -- substitute into head
  have hdouble : 2 * signedDigitDot s a b X =
      2 * (12 * (n : ℤ) * ((2 : ℤ) ^ k - 1)) -
        2 * (∑ r : Fin 4, ∑ j : Fin k, wCoef r * (2 : ℤ) ^ (j : ℕ) *
          xorPopc (wChar r s a b) (fun i => X i j)) := by
    calc
      2 * signedDigitDot s a b X = ∑ r : Fin 4, wCoef r * pairSum r s a b X := hexp
      _ = ∑ r : Fin 4, wCoef r *
            ∑ j : Fin k, (2 : ℤ) ^ (j : ℕ) *
              ((n : ℤ) - 2 * xorPopc (wChar r s a b) (fun i => X i j)) := rfl
      _ = (∑ r : Fin 4, ∑ j : Fin k, wCoef r * (2 : ℤ) ^ (j : ℕ) * (n : ℤ)) -
            ∑ r : Fin 4, ∑ j : Fin k, wCoef r * (2 : ℤ) ^ (j : ℕ) * (2 : ℤ) *
              xorPopc (wChar r s a b) (fun i => X i j) := hsum
      _ = 2 * (12 * (n : ℤ) * ((2 : ℤ) ^ k - 1)) -
            2 * (∑ r : Fin 4, ∑ j : Fin k, wCoef r * (2 : ℤ) ^ (j : ℕ) *
              xorPopc (wChar r s a b) (fun i => X i j)) := by
            rw [hconst]
            have hfirst : 12 * (n : ℤ) * ((2 : ℤ) ^ k - 1) * 2 =
                2 * (12 * (n : ℤ) * ((2 : ℤ) ^ k - 1)) := by ring_nf
            have hB : (∑ r : Fin 4, ∑ j : Fin k, wCoef r * (2 : ℤ) ^ (j : ℕ) *
                (2 : ℤ) * xorPopc (wChar r s a b) (fun i => X i j)) =
                2 * (∑ r : Fin 4, ∑ j : Fin k, wCoef r * (2 : ℤ) ^ (j : ℕ) *
                  xorPopc (wChar r s a b) (fun i => X i j)) := by
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun r _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun j _ => ?_
              ring_nf
            rw [hfirst, hB]
  omega

/-- Concrete kernel form for one 128-weight block and eight signed digits:
the only constant term is `391680 = 12 * 128 * 255`. -/
theorem signed_digit_dot_block_128 (s a b : Fin 128 → Bool)
    (X : Fin 128 → Fin 8 → Bool) :
    signedDigitDot s a b X =
      391680 - ∑ r : Fin 4, ∑ j : Fin 8,
        wCoef r * (2 : ℤ) ^ (j : ℕ) *
          xorPopc (wChar r s a b) (fun i => X i j) := by
  have h := signed_digit_dot_xorpopc s a b X
  norm_num at h ⊢
  exact h

/-! ## Plane counts -/

/-- The four bipolar weight planes are pointwise distinct. -/
theorem wPlane_injective : Function.Injective wPlane := by
  decide

/-- Eight `{0,1}` weight planes used by `BitplaneDot.bitplane_dot`:
`1, s, a, s a, b, s b, a b, s a b`. -/
def curPlane : Fin 8 → Bool × Bool × Bool → Bool
  | 0, _ => true
  | 1, x => x.1
  | 2, x => x.2.1
  | 3, x => x.1 && x.2.1
  | 4, x => x.2.2
  | 5, x => x.1 && x.2.2
  | 6, x => x.2.1 && x.2.2
  | 7, x => x.1 && (x.2.1 && x.2.2)

theorem curPlane_injective : Function.Injective curPlane := by
  decide

/-- New expansion: 4 weight planes times k activation planes = `4k` distinct products.
Current `bitplane_dot` expansion: 8 weight planes times 8 int8 bit planes = 64
(its kernel computes 7 nonconstant weight planes = 56 mma products plus the block
sum for the constant plane). At k = 8 the new form needs 32 products. -/
theorem plane_count_comparison :
    (univ : Finset (Fin 4 × Fin 8)).card = 32 ∧
    (univ : Finset (Fin 8 × Fin 8)).card = 64 ∧
    (univ : Finset (Fin 7 × Fin 8)).card = 56 ∧
    Fintype.card (Fin 4 × Fin 8) * 1 < Fintype.card (Fin 7 × Fin 8) := by
  decide

theorem signed_digit_plane_products (k : ℕ) :
    Fintype.card (Fin 4 × Fin k) = 4 * k := by
  simp [Fintype.card_prod]

end STCQuant.SignedDigitDot
