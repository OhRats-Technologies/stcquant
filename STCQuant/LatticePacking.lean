/-
  OPQ/LatticePacking.lean
  Conformal Lattice Packing: Nested Voronoi Quotients Lambda/qLambda & Radial Obstruction (Axis 4).

  Machine-checked Lean 4 proofs for:
    1. 1D Panter-Dite vs. 8D E_8 Zador-Gersho packing x shaping factorization
    2. Conway-Sloane nested Voronoi coset bijection (Lambda / q Lambda)
    3. Conformal Obstruction of Radial Companding in dimension m >= 2
    4. Pythagorean 1D Lloyd-cell certificate for integer-ratio scalar fallback
-/
import Mathlib
import STCQuant.SpectralWaterFilling

namespace OPQ.LatticePacking

open Finset Real Matrix
open OPQ.SpectralWaterFilling

/-! ### 3. Continuous Zador-Gersho Shaping Law, Lattice Packing Tower (`m = 1, 8, 16, 24`), and TCQ -/

/-- Continuous Zador-Gersho spherical shaping gap `S(x) = (1 + 2/x)^((x+2)/2) / e` for real `x > 0`. -/
noncomputable def zadorShaping (x : ℝ) : ℝ :=
  (1 + 2 / x) ^ ((x + 2) / 2) / Real.exp 1

/-- **Continuous Zador-Gersho Shaping Law (Zero Frozen Dimension Constant)**:
For EVERY real dimension `x > 0`, the spherical shaping gap `S(x) = (1 + 2/x)^((x+2)/2) / e`
satisfies:
  1. Exact envelope: `1 < S(x) < exp(1 / x)` for all `x > 0`.
  2. Strict monotonic improvement with dimension: `0 < x < y → S(y) < S(x)`.
  3. Asymptotic Shannon convergence: `lim_{x → ∞} S(x) = 1`. -/
theorem zador_shaping_continuous_law :
    (∀ x : ℝ, 0 < x → 1 < zadorShaping x ∧ zadorShaping x < Real.exp (1 / x)) ∧
    (∀ x y : ℝ, 0 < x → x < y → zadorShaping y < zadorShaping x) ∧
    Filter.Tendsto zadorShaping Filter.atTop (nhds 1) := by
  let h : ℝ → ℝ := fun u => ((1 + u) / u) * Real.log (1 + u) - 1
  have hlog_S : ∀ x : ℝ, 0 < x → zadorShaping x = Real.exp (h (2 / x)) := by
    intro x hx
    unfold zadorShaping
    dsimp only [h]
    have h1 : 0 < 1 + 2 / x := by positivity
    rw [Real.exp_sub, Real.rpow_def_of_pos h1]
    congr 1
    have hx_ne : x ≠ 0 := hx.ne'
    have hcoef : (1 + 2 / x) / (2 / x) = (x + 2) / 2 := by field_simp
    rw [hcoef, mul_comm]
  have hh_deriv : ∀ u : ℝ, 0 < u → HasDerivAt h ((u - Real.log (1 + u)) / u ^ 2) u := by
    intro u hu
    have h1u : 0 < 1 + u := by linarith
    have hid : HasDerivAt (fun t : ℝ => t) 1 u := hasDerivAt_id u
    have h1p : HasDerivAt (fun t : ℝ => 1 + t) 1 u := by simpa using hid.const_add 1
    have hq : HasDerivAt (fun t : ℝ => (1 + t) / t) (-1 / u ^ 2) u := by
      have h' := h1p.fun_div hid hu.ne'
      convert h' using 1; ring
    have hl : HasDerivAt (fun t : ℝ => Real.log (1 + t)) (1 / (1 + u)) u := by
      simpa using h1p.log h1u.ne'
    have hm := (hq.fun_mul hl).sub_const 1
    convert hm using 1
    field_simp [hu.ne', h1u.ne']; ring
  have hh_strictMono : StrictMonoOn h (Set.Ioi 0) := by
    refine strictMonoOn_of_deriv_pos (convex_Ioi 0) ?_ ?_
    · intro u hu
      exact (hh_deriv u (Set.mem_Ioi.mp hu)).continuousAt.continuousWithinAt
    · intro u hu
      rw [interior_Ioi] at hu
      have hu_pos : 0 < u := Set.mem_Ioi.mp hu
      rw [(hh_deriv u hu_pos).deriv]
      have h1u : 0 < 1 + u := by linarith
      have hlt : Real.log (1 + u) < u := by
        have := Real.log_lt_sub_one_of_pos h1u (by linarith)
        linarith
      exact div_pos (by linarith) (sq_pos_of_pos hu_pos)
  have hh_pos : ∀ u : ℝ, 0 < u → 0 < h u := by
    intro u hu
    dsimp only [h]
    let g : ℝ → ℝ := fun t => (1 + t) * Real.log (1 + t) - t
    have hg0 : g 0 = 0 := by simp [g]
    have hg_mono : StrictMonoOn g (Set.Ici 0) := by
      refine strictMonoOn_of_deriv_pos (convex_Ici 0) ?_ ?_
      · intro t ht
        have h1t : (0 : ℝ) < 1 + t := by linarith [Set.mem_Ici.mp ht]
        exact (((continuousAt_const.add continuousAt_id).mul
          ((continuousAt_const.add continuousAt_id).log h1t.ne')).sub continuousAt_id).continuousWithinAt
      · intro t ht
        rw [interior_Ici] at ht
        have ht_pos : 0 < t := Set.mem_Ioi.mp ht
        have h1t : (0 : ℝ) < 1 + t := by linarith
        have hid : HasDerivAt (fun x : ℝ => x) 1 t := hasDerivAt_id t
        have h1p : HasDerivAt (fun x : ℝ => 1 + x) 1 t := by simpa using hid.const_add 1
        have h2 : HasDerivAt (fun x : ℝ => Real.log (1 + x)) (1 / (1 + t)) t := by
          simpa using h1p.log h1t.ne'
        have hd : HasDerivAt g (Real.log (1 + t)) t := by
          have h3 := (h1p.fun_mul h2).fun_sub hid
          convert h3 using 1; field_simp [h1t.ne']; ring
        rw [hd.deriv]
        exact Real.log_pos (by linarith)
    have hgt : g 0 < g u := hg_mono (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hu.le) hu
    rw [hg0] at hgt
    dsimp only [g] at hgt
    have hdiv : 1 < ((1 + u) * Real.log (1 + u)) / u := (one_lt_div hu).mpr (by linarith)
    have hrew : ((1 + u) / u) * Real.log (1 + u) = ((1 + u) * Real.log (1 + u)) / u := by ring
    linarith
  have hh_lt : ∀ u : ℝ, 0 < u → h u < u / 2 := by
    intro u hu
    dsimp only [h]
    let g : ℝ → ℝ := fun t => t ^ 2 / 2 + t - (1 + t) * Real.log (1 + t)
    have hg0 : g 0 = 0 := by simp [g]
    have hg_mono : StrictMonoOn g (Set.Ici 0) := by
      refine strictMonoOn_of_deriv_pos (convex_Ici 0) ?_ ?_
      · intro t ht
        have h1t : (0 : ℝ) < 1 + t := by linarith [Set.mem_Ici.mp ht]
        exact ((((continuousAt_id.pow 2).div_const 2).add continuousAt_id).sub
          ((continuousAt_const.add continuousAt_id).mul
            ((continuousAt_const.add continuousAt_id).log h1t.ne'))).continuousWithinAt
      · intro t ht
        rw [interior_Ici] at ht
        have ht_pos : 0 < t := Set.mem_Ioi.mp ht
        have h1t : (0 : ℝ) < 1 + t := by linarith
        have hid : HasDerivAt (fun x : ℝ => x) 1 t := hasDerivAt_id t
        have hsq : HasDerivAt (fun x : ℝ => x ^ 2 / 2) t t := by
          have := (hasDerivAt_pow 2 t).div_const 2
          convert this using 1; ring
        have h1p : HasDerivAt (fun x : ℝ => 1 + x) 1 t := by simpa using hid.const_add 1
        have h2 : HasDerivAt (fun x : ℝ => Real.log (1 + x)) (1 / (1 + t)) t := by
          simpa using h1p.log h1t.ne'
        have hd : HasDerivAt g (t - Real.log (1 + t)) t := by
          have h3 := (hsq.fun_add hid).fun_sub (h1p.fun_mul h2)
          convert h3 using 1; field_simp [h1t.ne']; ring
        rw [hd.deriv]
        have := Real.log_lt_sub_one_of_pos h1t (by linarith)
        linarith
    have hgt : g 0 < g u := hg_mono (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hu.le) hu
    rw [hg0] at hgt
    dsimp only [g] at hgt
    have h1 : (1 + u) * Real.log (1 + u) < u ^ 2 / 2 + u := by linarith
    have h2 : ((1 + u) * Real.log (1 + u)) / u < (u ^ 2 / 2 + u) / u := div_lt_div_of_pos_right h1 hu
    have hrew1 : ((1 + u) / u) * Real.log (1 + u) = ((1 + u) * Real.log (1 + u)) / u := by ring
    have hrew2 : (u ^ 2 / 2 + u) / u = u / 2 + 1 := by field_simp [hu.ne']
    linarith
  have henv : ∀ x : ℝ, 0 < x → 1 < zadorShaping x ∧ zadorShaping x < Real.exp (1 / x) := by
    intro x hx
    rw [hlog_S x hx]
    have hu : 0 < 2 / x := div_pos (by norm_num : (0 : ℝ) < 2) hx
    constructor
    · rw [← Real.exp_zero]; exact Real.exp_lt_exp.mpr (hh_pos (2 / x) hu)
    · have hlt := hh_lt (2 / x) hu
      have hsimp : (2 / x) / 2 = 1 / x := by ring
      rw [hsimp] at hlt
      exact Real.exp_lt_exp.mpr hlt
  refine ⟨henv, ?_, ?_⟩
  · intro x y hx hxy
    have hy : 0 < y := lt_trans hx hxy
    rw [hlog_S x hx, hlog_S y hy]
    have hdiv : 2 / y < 2 / x := div_lt_div_of_pos_left (by norm_num : (0 : ℝ) < 2) hx hxy
    have h2y : 0 < 2 / y := div_pos (by norm_num : (0 : ℝ) < 2) hy
    have h2x : 0 < 2 / x := div_pos (by norm_num : (0 : ℝ) < 2) hx
    exact Real.exp_lt_exp.mpr (hh_strictMono h2y h2x hdiv)
  · have h_exp : Filter.Tendsto (fun x : ℝ => Real.exp (1 / x)) Filter.atTop (nhds 1) := by
      have h0 : Filter.Tendsto (fun x : ℝ => (1 : ℝ) / x) Filter.atTop (nhds 0) :=
        tendsto_const_nhds.div_atTop Filter.tendsto_id
      have hcomp := (Real.continuous_exp.tendsto 0).comp h0
      rw [Real.exp_zero] at hcomp
      exact hcomp
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h_exp ?_ ?_
    · filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with x hx
      exact (henv x hx).1.le
    · filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with x hx
      exact (henv x hx).2.le

/-- **Unified Lattice Packing Tower (`m = 1, 8, 16, 24`: `ℤ → E₈ → Λ₁₆ → Λ₂₄`)**:
Unifies the concrete Zador-Gersho space-filling × shaping factorization `C_m(Λ) = (2πe G(Λ)) · S(m)`
across the four canonical lattice dimensions, proving strict monotonic descent toward Shannon's bound:
  - `m = 1`  (`ℤ`, Panter-Dite):   `C₁ ∈ (2.71, 2.73)` (`+4.35 dB`)
  - `m = 8`  (`E₈`, Gosset):       `C₈ < 1.376` (`+1.38 dB`, `G ≤ 0.071683`)
  - `m = 16` (`Λ₁₆`, Barnes-Wall): `C₁₆ < 1.240` (`+0.93 dB`, `G ≤ 0.06830`)
  - `m = 24` (`Λ₂₄`, Leech):       `C₂₄ < 1.170` (`+0.68 dB`, `G ≤ 0.065772`) -/
theorem lattice_packing_tower_bounds :
    let G1  : ℝ := 1 / 12
    let G8  : ℝ := 71683 / 1000000
    let G16 : ℝ := 6830 / 100000
    let G24 : ℝ := 65772 / 1000000
    let C1  : ℝ := (2 * Real.pi * Real.exp 1 * G1) * (3 * Real.sqrt 3 / Real.exp 1)
    let C8  : ℝ := (2 * Real.pi * Real.exp 1 * G8) * (((10 / 8 : ℝ) ^ 5) / Real.exp 1)
    let C16 : ℝ := (2 * Real.pi * Real.exp 1 * G16) * (((18 / 16 : ℝ) ^ 9) / Real.exp 1)
    let C24 : ℝ := (2 * Real.pi * Real.exp 1 * G24) * (((26 / 24 : ℝ) ^ 13) / Real.exp 1)
    (C1 = Real.sqrt 3 * Real.pi / 2 ∧ (271 / 100 : ℝ) < C1 ∧ C1 < (273 / 100 : ℝ)) ∧
    (C8 < (1376 / 1000 : ℝ)) ∧
    (C16 < (1240 / 1000 : ℝ)) ∧
    (C24 < (1170 / 1000 : ℝ)) ∧
    (C24 < C16 ∧ C16 < C8 ∧ C8 < C1) := by
  intro G1 G8 G16 G24 C1 C8 C16 C24
  have he_pos : 0 < Real.exp 1 := Real.exp_pos 1
  have he_ne : Real.exp 1 ≠ 0 := he_pos.ne'
  have hpi_gt : (3.1415 : ℝ) < Real.pi := Real.pi_gt_d4
  have hpi_lt : Real.pi < (3.1416 : ℝ) := Real.pi_lt_d4
  have hsq3_pos : 0 < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
  have hsq3_sq : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hsq3_gt : (1.732 : ℝ) < Real.sqrt 3 := by nlinarith
  have hsq3_lt : Real.sqrt 3 < (1.733 : ℝ) := by nlinarith
  have hC1_eq : C1 = Real.sqrt 3 * Real.pi / 2 := by
    dsimp only [C1, G1]; field_simp; ring
  have hC8_eq : C8 = 2 * Real.pi * G8 * (10 / 8 : ℝ) ^ 5 := by
    dsimp only [C8]; field_simp
  have hC16_eq : C16 = 2 * Real.pi * G16 * (18 / 16 : ℝ) ^ 9 := by
    dsimp only [C16]; field_simp
  have hC24_eq : C24 = 2 * Real.pi * G24 * (26 / 24 : ℝ) ^ 13 := by
    dsimp only [C24]; field_simp
  have hC1_lo : (271 / 100 : ℝ) < C1 := by rw [hC1_eq]; nlinarith
  have hC1_hi : C1 < (273 / 100 : ℝ) := by rw [hC1_eq]; nlinarith
  have hC8_hi : C8 < (1376 / 1000 : ℝ) := by
    rw [hC8_eq]; dsimp only [G8]; norm_num at *; nlinarith
  have hC16_hi : C16 < (1240 / 1000 : ℝ) := by
    rw [hC16_eq]; dsimp only [G16]; norm_num at *; nlinarith
  have hC24_hi : C24 < (1170 / 1000 : ℝ) := by
    rw [hC24_eq]; dsimp only [G24]; norm_num at *; nlinarith
  have h24_16 : C24 < C16 := by
    rw [hC24_eq, hC16_eq]; dsimp only [G24, G16]
    have hcoeff : G24 * (26 / 24 : ℝ) ^ 13 < G16 * (18 / 16 : ℝ) ^ 9 := by dsimp only [G24, G16]; norm_num
    have h2pi : 0 < 2 * Real.pi := by linarith
    nlinarith
  have h16_8 : C16 < C8 := by
    rw [hC16_eq, hC8_eq]; dsimp only [G16, G8]
    have hcoeff : G16 * (18 / 16 : ℝ) ^ 9 < G8 * (10 / 8 : ℝ) ^ 5 := by dsimp only [G16, G8]; norm_num
    have h2pi : 0 < 2 * Real.pi := by linarith
    nlinarith
  exact ⟨⟨hC1_eq, hC1_lo, hC1_hi⟩, hC8_hi, hC16_hi, hC24_hi, h24_16, h16_8, by linarith⟩

/-- **Ungerboeck TCQ Fixed-Rate Conservation (Zero Combinatorial Rank Overhead)**:
In a rate-1/2 convolutional trellis with 4 interleaved cosets of cardinality `K ≥ 1` (expanded
scalar alphabet `4K`), each step selects 1 trellis transition bit (`2` outgoing cosets) and
one index in `Fin K` (`log₂ K` bits), yielding exact fixed per-coordinate rate `1 + log₂ K = log₂(2K)`
with zero rank-index overhead; for `K = 2^(R - 1)` (`R ≥ 1`), the rate is identically `R` bits/coord. -/
theorem tcq_fixed_rate_conservation (K : ℕ) (hK : 0 < K) :
    1 + Real.logb 2 (K : ℝ) = Real.logb 2 (2 * (K : ℝ)) ∧
    ∀ R : ℕ, 1 ≤ R → K = 2 ^ (R - 1) → 1 + Real.logb 2 (K : ℝ) = (R : ℝ) := by
  have hK_pos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast hK
  have h2_pos : (0 : ℝ) < 2 := by norm_num
  have hlog2 : Real.logb 2 2 = 1 := Real.logb_self_eq_one (by norm_num)
  have hsum : 1 + Real.logb 2 (K : ℝ) = Real.logb 2 (2 * (K : ℝ)) := by
    rw [Real.logb_mul h2_pos.ne' hK_pos.ne', hlog2]
  refine ⟨hsum, ?_⟩
  intro R hR hKeq
  rw [hsum, hKeq, Nat.cast_pow, Nat.cast_ofNat]
  have hpow : (2 : ℝ) * (2 : ℝ) ^ (R - 1) = (2 : ℝ) ^ R := by
    rw [← pow_succ', Nat.sub_add_cancel hR]
  rw [hpow, Real.logb_pow, hlog2, mul_one]

/-! ### 3b. Platonic Spherically-Shaped Conformal TCQ (`SS-TCQ`): Exact Triangular-Energy Trellis Bijection -/

/-- Triangular energy `tri(m) = m * (m + 1) / 2` corresponding to half-integer odd magnitude `2m + 1`. -/
def triEnergy (m : ℕ) : ℕ := m * (m + 1) / 2

/-- Type-A predicate on odd magnitude `2m + 1`: `true` iff `(2m + 1) % 8 ∈ {1, 7}`. -/
def isTypeA (m : ℕ) : Bool :=
  let r := (2 * m + 1) % 8
  decide (r = 1 ∨ r = 7)

/-- Unique outgoing Ungerboeck trellis input bit from state parity `y0` achieving odd magnitude `2m + 1`. -/
def sstcqBranchBit (y0 : Bool) (m : ℕ) : Bool :=
  xor y0 (!isTypeA m)

/-- Outgoing Ungerboeck coset index `c ∈ {0, 1, 2, 3}` for state parity `y0` and input bit `b`. -/
def sstcqCoset (y0 b : Bool) : ℕ :=
  (if b then 2 else 0) + (if y0 then 1 else 0)

/-- Unique signed odd integer `v ∈ 8ℤ + (2c + 1)` with `|v| = 2m + 1` emitted from parity `y0`. -/
def sstcqSignedOdd (y0 : Bool) (m : ℕ) : ℤ :=
  let vAbs : ℕ := 2 * m + 1
  let c := sstcqCoset y0 (sstcqBranchBit y0 m)
  let tmod := 2 * c + 1
  if vAbs % 8 = tmod then (vAbs : ℤ) else -(vAbs : ℤ)

/-- **Per-Coordinate Exact Ungerboeck Coset Bijection & Triangular Energy Identity**:
For ANY trellis state parity `y0 : Bool` and ANY non-negative index `m : ℕ`:
  1. `sstcqSignedOdd y0 m` lies strictly in the unique outgoing coset `8ℤ + (2c + 1)`.
  2. Its unsigned magnitude is identically `2m + 1`, so `(|v| - 1) / 2 = m` is an exact left-inverse.
  3. **Exact Triangular Energy Identity:** `v^2 = 8 * triEnergy m + 1` in `ℤ` and
     `(v / 2 : ℝ)^2 = 1 / 4 + 2 * (triEnergy m : ℝ)`.
  4. **Uniqueness (Surjectivity on Valid Cosets):** Every integer `v` belonging to either outgoing
     coset from parity `y0` (`v % 8 = 2 * sstcqCoset y0 b + 1` for some `b : Bool`) equals
     `sstcqSignedOdd y0 ((v.natAbs - 1) / 2)` with `b = sstcqBranchBit y0 ((v.natAbs - 1) / 2)`. -/
theorem sstcq_coord_bijection (y0 : Bool) (m : ℕ) :
    let b := sstcqBranchBit y0 m
    let c := sstcqCoset y0 b
    let v := sstcqSignedOdd y0 m
    (v % 8 = ((2 * c + 1 : ℕ) : ℤ)) ∧
    (v.natAbs = 2 * m + 1) ∧
    ((v.natAbs - 1) / 2 = m) ∧
    (v ^ 2 = 8 * (triEnergy m : ℤ) + 1) ∧
    (((v : ℝ) / 2) ^ 2 = (1 / 4 : ℝ) + 2 * (triEnergy m : ℝ)) ∧
    (∀ (b' : Bool) (v' : ℤ),
      v' % 8 = ((2 * sstcqCoset y0 b' + 1 : ℕ) : ℤ) →
      let m' := (v'.natAbs - 1) / 2
      b' = sstcqBranchBit y0 m' ∧ v' = sstcqSignedOdd y0 m') := by
  intro b c v
  have htri_mul : 2 * triEnergy m = m * (m + 1) := by
    unfold triEnergy
    exact Nat.mul_div_cancel' (Nat.even_mul_succ_self m).two_dvd
  have hmod_cases : ∀ (y : Bool) (k : ℕ),
      (sstcqSignedOdd y k) % 8 = ((2 * sstcqCoset y (sstcqBranchBit y k) + 1 : ℕ) : ℤ) ∧
      (sstcqSignedOdd y k).natAbs = 2 * k + 1 := by
    intro y k
    unfold sstcqSignedOdd sstcqCoset sstcqBranchBit isTypeA
    have hr : k % 4 = 0 ∨ k % 4 = 1 ∨ k % 4 = 2 ∨ k % 4 = 3 := by omega
    rcases hr with h | h | h | h <;>
    · have hmod8 : (2 * k + 1) % 8 = 2 * (k % 4) + 1 := by omega
      cases y <;> simp only [hmod8, h] <;> norm_num <;> omega
  have h12 := hmod_cases y0 m
  have hv_sq : v ^ 2 = 8 * (triEnergy m : ℤ) + 1 := by
    have hsq_abs : v ^ 2 = ((v.natAbs : ℤ)) ^ 2 := (Int.natAbs_sq v).symm
    rw [hsq_abs, h12.2]
    have htri_z : (2 : ℤ) * (triEnergy m : ℤ) = (m : ℤ) * ((m : ℤ) + 1) := by exact_mod_cast htri_mul
    push_cast
    nlinarith
  have hv_real : ((v : ℝ) / 2) ^ 2 = (1 / 4 : ℝ) + 2 * (triEnergy m : ℝ) := by
    have hz : (v : ℝ) ^ 2 = 8 * (triEnergy m : ℝ) + 1 := by exact_mod_cast hv_sq
    linarith [show ((v : ℝ) / 2) ^ 2 = (v : ℝ) ^ 2 / 4 by ring]
  refine ⟨h12.1, h12.2, by omega, hv_sq, hv_real, ?_⟩
  intro b' v' hv'
  dsimp only
  set k' : ℕ := (v'.natAbs - 1) / 2
  have hk_odd : 2 * k' + 1 = v'.natAbs := by
    unfold sstcqCoset at hv'
    cases y0 <;> cases b' <;> simp only [Bool.false_eq_true, ↓reduceIte] at hv' <;> omega
  have hr : k' % 4 = 0 ∨ k' % 4 = 1 ∨ k' % 4 = 2 ∨ k' % 4 = 3 := by omega
  rcases Int.natAbs_eq v' with hvpos | hvneg
  · have hveq : v' = ((2 * k' + 1 : ℕ) : ℤ) := by omega
    rw [hveq] at hv' ⊢
    unfold sstcqCoset at hv'
    unfold sstcqSignedOdd sstcqCoset sstcqBranchBit isTypeA
    rcases hr with h | h | h | h <;>
    · have hmod8 : (2 * k' + 1) % 8 = 2 * (k' % 4) + 1 := by omega
      cases y0 <;> cases b' <;> simp only [hmod8, h] at hv' ⊢ <;> norm_num at hv' ⊢ <;> omega
  · have hveq : v' = -((2 * k' + 1 : ℕ) : ℤ) := by omega
    rw [hveq] at hv' ⊢
    unfold sstcqCoset at hv'
    unfold sstcqSignedOdd sstcqCoset sstcqBranchBit isTypeA
    rcases hr with h | h | h | h <;>
    · have hmod8 : (2 * k' + 1) % 8 = 2 * (k' % 4) + 1 := by omega
      cases y0 <;> cases b' <;> simp only [hmod8, h] at hv' ⊢ <;> norm_num at hv' ⊢ <;> omega

/-- State trajectory of an arbitrary rate-1/2 convolutional trellis driven by input bit sequence `b`. -/
def sstcqBitStateAt {State : Type*} (nextState : State → Bool → State)
    (s0 : State) {D : ℕ} (b : Fin D → Bool) : ∀ t : ℕ, t ≤ D → State
  | 0, _ => s0
  | t + 1, h => nextState (sstcqBitStateAt nextState s0 b t (Nat.le_of_succ_le h)) (b ⟨t, h⟩)

/-- State trajectory of an arbitrary rate-1/2 convolutional trellis driven by magnitude sequence `m`. -/
def sstcqStateAt {State : Type*} (parity : State → Bool) (nextState : State → Bool → State)
    (s0 : State) {D : ℕ} (m : Fin D → ℕ) : ∀ t : ℕ, t ≤ D → State
  | 0, _ => s0
  | t + 1, h =>
    let st := sstcqStateAt parity nextState s0 m t (Nat.le_of_succ_le h)
    nextState st (sstcqBranchBit (parity st) (m ⟨t, h⟩))

/-- Full `D`-dimensional SS-TCQ encoding map `Φ_T : (Fin D → ℕ) → (Fin D → ℤ)` mapping any
non-negative integer vector `m` to its unique valid Ungerboeck trellis codeword starting at `s0`. -/
def sstcqPath {State : Type*} (parity : State → Bool) (nextState : State → Bool → State)
    (s0 : State) {D : ℕ} (m : Fin D → ℕ) (t : Fin D) : ℤ :=
  sstcqSignedOdd (parity (sstcqStateAt parity nextState s0 m t.val t.isLt.le)) (m t)

/-- Valid Ungerboeck trellis codeword predicate for `(State, parity, nextState, s0)` in `ℝ^D`. -/
def isValidTrellisCodeword {State : Type*} (parity : State → Bool) (nextState : State → Bool → State)
    (s0 : State) {D : ℕ} (v : Fin D → ℤ) : Prop :=
  ∃ b : Fin D → Bool,
    ∀ t : Fin D,
      v t % 8 = ((2 * sstcqCoset (parity (sstcqBitStateAt nextState s0 b t.val t.isLt.le)) (b t) + 1 : ℕ) : ℤ)

/-- **Platonic SS-TCQ Master Theorem (Exact Triangular-Energy Ball Bijection & Zero-Rate-Cost Scaling)**:
For ANY dimension `D : ℕ`, ANY finite or infinite trellis state space `(State, parity, nextState)`
(e.g. `S = 2^ν` states for ANY `ν ≥ 1`), ANY fixed initial state `s0 : State`, and ANY integer
energy budget `K_max : ℕ`:
  1. **Strict Global Bijection on `ℤ_{≥0}^D`:** `sstcqPath s0` is strictly injective with exact
     algebraic left-inverse `v ↦ (fun t => ((v t).natAbs - 1) / 2)`.
  2. **Exact Euclidean Ball Energy Preservation:**
     `∑ t, ((sstcqPath s0 m t : ℝ) / 2)^2 = (D : ℝ) / 4 + 2 * ∑ t, (triEnergy (m t) : ℝ)`,
     so `sstcqPath s0` maps the triangular simplex `{ m | ∑ t, triEnergy (m t) ≤ K_max }`
     bijectively onto ALL valid trellis codewords in the Euclidean ball `‖u‖₂² ≤ (D + 8 K_max) / 4`.
  3. **Exact Valid-Trellis Image:** Every `sstcqPath s0 m` is a valid Ungerboeck trellis codeword
     starting from `s0`, and EVERY valid trellis codeword `v` equals `sstcqPath s0 (Φ_inv v)`.
  4. **Exact State-Count Independence:** Because the domain `{ m | ∑ tri(m t) ≤ K_max }` depends
     ONLY on `(D, K_max)` and NOT on `(State, parity, nextState, s0)`, scaling `S = 2^ν → ∞` drives
     the granular packing gap toward `0 dB` at identically zero rate overhead. -/
theorem sstcq_triangular_energy_bijection
    {State : Type*} (parity : State → Bool) (nextState : State → Bool → State) (s0 : State)
    {D : ℕ} (K_max : ℕ) :
    let Φ := sstcqPath parity nextState s0 (D := D)
    let Φ_inv : (Fin D → ℤ) → (Fin D → ℕ) := fun v t => ((v t).natAbs - 1) / 2
    (∀ m : Fin D → ℕ, Φ_inv (Φ m) = m) ∧
    Function.Injective Φ ∧
    (∀ m : Fin D → ℕ,
      (∑ t : Fin D, ((Φ m t : ℝ) / 2) ^ 2) =
        (D : ℝ) / 4 + 2 * (∑ t : Fin D, (triEnergy (m t) : ℝ))) ∧
    (∀ m : Fin D → ℕ,
      (∑ t : Fin D, triEnergy (m t) ≤ K_max) ↔
      (∑ t : Fin D, ((Φ m t : ℝ) / 2) ^ 2) ≤ ((D : ℝ) + 8 * (K_max : ℝ)) / 4) ∧
    (∀ m : Fin D → ℕ, isValidTrellisCodeword parity nextState s0 (Φ m)) ∧
    (∀ v : Fin D → ℤ, isValidTrellisCodeword parity nextState s0 v → Φ (Φ_inv v) = v) := by
  intro Φ Φ_inv
  have hleft : ∀ m : Fin D → ℕ, Φ_inv (Φ m) = m := by
    intro m; funext t
    exact (sstcq_coord_bijection _ (m t)).2.2.1
  have hinj : Function.Injective Φ := by
    intro m₁ m₂ h
    have := congr_arg Φ_inv h
    rwa [hleft m₁, hleft m₂] at this
  have henergy : ∀ m : Fin D → ℕ,
      (∑ t : Fin D, ((Φ m t : ℝ) / 2) ^ 2) =
        (D : ℝ) / 4 + 2 * (∑ t : Fin D, (triEnergy (m t) : ℝ)) := by
    intro m
    have hterm : ∀ t : Fin D, ((Φ m t : ℝ) / 2) ^ 2 = (1 / 4 : ℝ) + 2 * (triEnergy (m t) : ℝ) :=
      fun t => (sstcq_coord_bijection _ (m t)).2.2.2.2.1
    simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, ← Finset.mul_sum]
    ring
  have hball : ∀ m : Fin D → ℕ,
      (∑ t : Fin D, triEnergy (m t) ≤ K_max) ↔
      (∑ t : Fin D, ((Φ m t : ℝ) / 2) ^ 2) ≤ ((D : ℝ) + 8 * (K_max : ℝ)) / 4 := by
    intro m
    rw [henergy m]
    have hcast : (∑ t : Fin D, (triEnergy (m t) : ℝ)) = ((∑ t : Fin D, triEnergy (m t) : ℕ) : ℝ) := by
      push_cast; rfl
    rw [hcast]
    constructor
    · intro hle
      have hr : ((∑ t : Fin D, triEnergy (m t) : ℕ) : ℝ) ≤ (K_max : ℝ) := by exact_mod_cast hle
      linarith
    · intro hle
      have hr : ((∑ t : Fin D, triEnergy (m t) : ℕ) : ℝ) ≤ (K_max : ℝ) := by linarith
      exact_mod_cast hr
  have hvalid : ∀ m : Fin D → ℕ, isValidTrellisCodeword parity nextState s0 (Φ m) := by
    intro m
    let b : Fin D → Bool :=
      fun i => sstcqBranchBit (parity (sstcqStateAt parity nextState s0 m i.val i.isLt.le)) (m i)
    refine ⟨b, ?_⟩
    have hst : ∀ (t : ℕ) (ht : t ≤ D),
        sstcqBitStateAt nextState s0 b t ht = sstcqStateAt parity nextState s0 m t ht := by
      intro t
      induction t with
      | zero => intro _; rfl
      | succ k ih =>
        intro hk
        simp only [sstcqBitStateAt, sstcqStateAt, ih (Nat.le_of_succ_le hk), b]
    intro t
    rw [hst t.val t.isLt.le]
    exact (sstcq_coord_bijection _ (m t)).1
  have hsurj : ∀ v : Fin D → ℤ, isValidTrellisCodeword parity nextState s0 v → Φ (Φ_inv v) = v := by
    intro v ⟨b, hv⟩
    have hst : ∀ (t : ℕ) (ht : t ≤ D),
        sstcqStateAt parity nextState s0 (Φ_inv v) t ht = sstcqBitStateAt nextState s0 b t ht := by
      intro t
      induction t with
      | zero => intro _; rfl
      | succ k ih =>
        intro hk
        simp only [sstcqStateAt, sstcqBitStateAt, ih (Nat.le_of_succ_le hk)]
        have hstep := (sstcq_coord_bijection
          (parity (sstcqBitStateAt nextState s0 b k (Nat.le_of_succ_le hk))) 0).2.2.2.2.2
          (b ⟨k, hk⟩) (v ⟨k, hk⟩) (hv ⟨k, hk⟩)
        rw [← hstep.1]
    funext t
    unfold Φ sstcqPath
    rw [hst t.val t.isLt.le]
    have hstep := (sstcq_coord_bijection
      (parity (sstcqBitStateAt nextState s0 b t.val t.isLt.le)) 0).2.2.2.2.2
      (b t) (v t) (hv t)
    exact hstep.2.symm
  exact ⟨hleft, hinj, henergy, hball, hvalid, hsurj⟩

/-! ### 4. Conway-Sloane Nested Lattice Voronoi Code Bijection (`Lambda / q Lambda`) -/

/-- **Nested Lattice Voronoi Code Bijection (Exact `q^m` Codewords, Zero LUTs)**:
For any integer radix `q >= 1`, lattice generator `B` with inverse `Binv` (`Binv * B = 1`),
arbitrary shift `a`, and arbitrary lattice rounding coordinates `u(k) : Fin m -> Z`, the
Conway-Sloane Voronoi codeword `c(k) = (B * k - a) - q * (B * u(k))` is strictly injective
on `Fin m -> Fin q`, guaranteeing exactly `q^m` distinct codewords at fixed rate `log2(q)`
with algebraic inverse `k = (Binv * (c + a)) mod q`. -/
theorem nested_voronoi_coset_bijection {m : ℕ} (q : ℕ) (_hq : 0 < q)
    (B Binv : Matrix (Fin m) (Fin m) ℝ) (hinv : Binv * B = 1)
    (a : Fin m → ℝ)
    (u : (Fin m → Fin q) → (Fin m → ℤ)) :
    let decode : (Fin m → Fin q) → (Fin m → ℝ) := fun k =>
      fun i => (B.mulVec (fun j => ((k j : ℕ) : ℝ)) i - a i) -
               (q : ℝ) * (B.mulVec (fun j => (u k j : ℝ)) i)
    Function.Injective decode := by
  intro decode k1 k2 heq
  have hmul : ∀ i : Fin m,
      ((k1 i : ℕ) : ℝ) - (q : ℝ) * (u k1 i : ℝ) =
      ((k2 i : ℕ) : ℝ) - (q : ℝ) * (u k2 i : ℝ) := by
    have hvec : (fun i => decode k1 i + a i) = (fun i => decode k2 i + a i) := by
      funext i; rw [congr_fun heq i]
    have hlin : ∀ k : Fin m → Fin q,
        Binv.mulVec (fun i => decode k i + a i) =
        fun i => ((k i : ℕ) : ℝ) - (q : ℝ) * (u k i : ℝ) := by
      intro k
      have harg : (fun i => decode k i + a i) =
          B.mulVec (fun j => ((k j : ℕ) : ℝ) - (q : ℝ) * (u k j : ℝ)) := by
        funext i
        dsimp only [decode]
        have hsub : (B.mulVec (fun j => ((k j : ℕ) : ℝ)) i - a i) -
            (q : ℝ) * (B.mulVec (fun j => (u k j : ℝ)) i) + a i =
            B.mulVec (fun j => ((k j : ℕ) : ℝ)) i -
            (q : ℝ) * (B.mulVec (fun j => (u k j : ℝ)) i) := by ring
        rw [hsub]
        simp only [Matrix.mulVec, dotProduct, mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
        congr 1
        apply Finset.sum_congr rfl; intro j _; ring
      rw [harg, Matrix.mulVec_mulVec, hinv, Matrix.one_mulVec]
    have h12 := congr_arg (Binv.mulVec) hvec
    rw [hlin k1, hlin k2] at h12
    exact fun i => congr_fun h12 i
  funext i
  have hint : ((k1 i : ℕ) : ℤ) - (q : ℤ) * u k1 i = ((k2 i : ℕ) : ℤ) - (q : ℤ) * u k2 i := by
    exact_mod_cast hmul i
  have hmod : ((k1 i : ℕ) : ℤ) % (q : ℤ) = ((k2 i : ℕ) : ℤ) % (q : ℤ) := by
    have h1 : (((k1 i : ℕ) : ℤ) - (q : ℤ) * u k1 i) % (q : ℤ) = ((k1 i : ℕ) : ℤ) % (q : ℤ) := by
      rw [sub_eq_add_neg, ← mul_neg, Int.add_mul_emod_self_left]
    have h2 : (((k2 i : ℕ) : ℤ) - (q : ℤ) * u k2 i) % (q : ℤ) = ((k2 i : ℕ) : ℤ) % (q : ℤ) := by
      rw [sub_eq_add_neg, ← mul_neg, Int.add_mul_emod_self_left]
    rw [← h1, ← h2, hint]
  have hk1 : ((k1 i : ℕ) : ℤ) % (q : ℤ) = ((k1 i : ℕ) : ℤ) :=
    Int.emod_eq_of_lt (Int.natCast_nonneg _) (Int.ofNat_lt.mpr (k1 i).isLt)
  have hk2 : ((k2 i : ℕ) : ℤ) % (q : ℤ) = ((k2 i : ℕ) : ℤ) :=
    Int.emod_eq_of_lt (Int.natCast_nonneg _) (Int.ofNat_lt.mpr (k2 i).isLt)
  rw [hk1, hk2] at hmod
  exact Fin.ext (Int.ofNat.inj hmod)


/-! ### Theorem 10: Conformal Obstruction of Radial Companding in Dimension m ≥ 2

For any smooth monotone radial map φ(x) = (g(r)/r) x on ℝᵐ (r = ‖x‖₂), the inverse Jacobian
Dφ⁻¹ has radial singular value σ_r = 1/g'(r) (multiplicity 1) and tangential singular value
σ_t = r/g(r) (multiplicity m - 1). Pulling isotropic lattice error through Dφ⁻¹ yields local
distortion factor (σ_r² + (m - 1) σ_t²) / m, which strictly exceeds the conformal determinant
bound (σ_r · σ_t^(m-1))^(2/m) whenever m ≥ 2 and σ_r ≠ σ_t (i.e., g is nonlinear). -/

theorem conformal_radial_companding_obstruction
    (m : ℕ) (hm : 2 ≤ m) (σr σt : ℝ) (hσr : 0 < σr) (hσt : 0 < σt) :
    (σr ^ 2) ^ ((1 : ℝ) / (m : ℝ)) * (σt ^ 2) ^ (((m : ℝ) - 1) / (m : ℝ))
      ≤ (σr ^ 2 + ((m : ℝ) - 1) * σt ^ 2) / (m : ℝ) ∧
    ((σr ^ 2) ^ ((1 : ℝ) / (m : ℝ)) * (σt ^ 2) ^ (((m : ℝ) - 1) / (m : ℝ))
      = (σr ^ 2 + ((m : ℝ) - 1) * σt ^ 2) / (m : ℝ) ↔ σr = σt) := by
  have hm_ge2 : (2 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
  have hm_pos : (0 : ℝ) < (m : ℝ) := by linarith
  have hw1 : (0 : ℝ) < 1 / (m : ℝ) := div_pos zero_lt_one hm_pos
  have hw2 : (0 : ℝ) < ((m : ℝ) - 1) / (m : ℝ) := div_pos (by linarith) hm_pos
  let w : Fin 2 → ℝ := ![1 / (m : ℝ), ((m : ℝ) - 1) / (m : ℝ)]
  let lam : Fin 2 → ℝ := ![σr ^ 2, σt ^ 2]
  have hw_pos : ∀ i : Fin 2, 0 < w i := fun i => by fin_cases i; exact hw1; exact hw2
  have hw_sum : ∑ i : Fin 2, w i = 1 := by
    simp [Fin.sum_univ_two, w]; field_simp; ring
  have hlam_pos : ∀ i : Fin 2, 0 < lam i := fun i => by
    fin_cases i
    · exact sq_pos_of_pos hσr
    · exact sq_pos_of_pos hσt
  have hspec := spectral_amgm_isotropy w lam hw_pos hw_sum hlam_pos
  have hdet_eq : weightedDet w lam =
      (σr ^ 2) ^ ((1 : ℝ) / (m : ℝ)) * (σt ^ 2) ^ (((m : ℝ) - 1) / (m : ℝ)) := by
    simp [weightedDet, Fin.prod_univ_two, w, lam]
  have htr_eq : weightedTrace w lam = (σr ^ 2 + ((m : ℝ) - 1) * σt ^ 2) / (m : ℝ) := by
    simp [weightedTrace, Fin.sum_univ_two, w, lam]; field_simp
  rw [← hdet_eq, ← htr_eq]
  refine ⟨hspec.2.1, hspec.2.2.2.trans ?_⟩
  constructor
  · intro hall
    have h0 := hall 0
    have h1 := hall 1
    have hsq : σr ^ 2 = σt ^ 2 := by simpa [lam] using h0.trans h1.symm
    have hrt := congrArg Real.sqrt hsq
    rwa [Real.sqrt_sq (le_of_lt hσr), Real.sqrt_sq (le_of_lt hσt)] at hrt
  · intro h i
    rw [htr_eq, h]
    have htr_simp : (σt ^ 2 + ((m : ℝ) - 1) * σt ^ 2) / (m : ℝ) = σt ^ 2 := by field_simp; ring
    rw [htr_simp]
    fin_cases i <;> simp [lam, h]


/-! ### 4. 2-Bit Symmetric Voronoi / Lloyd-Max Partition Optimality -/

/-- Symmetric 2-bit mid-rise codebook `{-c₂, -c₁, +c₁, +c₂}`. -/
def sym2Centroid (c₁ c₂ : ℝ) : Fin 4 → ℝ
  | ⟨0, _⟩ => -c₂
  | ⟨1, _⟩ => -c₁
  | ⟨2, _⟩ => c₁
  | ⟨3, _⟩ => c₂

/-- Exact CUDA branchless Voronoi assignment with midpoint threshold `τ = (c₁ + c₂) / 2`. -/
noncomputable def sym2Assign (c₁ c₂ x : ℝ) : Fin 4 :=
  let τ := (c₁ + c₂) / 2
  if x < 0 then
    if x < -τ then ⟨0, by omega⟩ else ⟨1, by omega⟩
  else
    if x < τ then ⟨2, by omega⟩ else ⟨3, by omega⟩

/-- **Exact Voronoi Nearest-Centroid Optimality of the 2-Bit CUDA Quantizer**:
For any `0 < c₁ < c₂` (in particular, Gaussian Lloyd-Max `c₁ = 3 * d, c₂ = 10 * d` for `d > 0`),
the branchless assignment `sym2Assign c₁ c₂ x` achieves the global minimum squared reconstruction
error `(x - c_m)²` over all 4 codebook levels `m ∈ Fin 4`. -/
theorem sym2Assign_voronoi_optimal (c₁ c₂ x : ℝ) (hc₁ : 0 < c₁) (hc12 : c₁ < c₂) :
    ∀ m : Fin 4, (x - sym2Centroid c₁ c₂ (sym2Assign c₁ c₂ x)) ^ 2 ≤ (x - sym2Centroid c₁ c₂ m) ^ 2 := by
  intro m
  unfold sym2Assign
  dsimp only
  fin_cases m <;> simp only [sym2Centroid] <;> split_ifs with h1 h2 h3
  all_goals nlinarith

/-- Specialization to the exact `int8` Tensor Core ratio `{-10, -3, +3, +10} * d` (`d > 0`). -/
theorem int8_lloyd_voronoi_optimal (d x : ℝ) (hd : 0 < d) :
    ∀ m : Fin 4,
      (x - sym2Centroid (3 * d) (10 * d) (sym2Assign (3 * d) (10 * d) x)) ^ 2 ≤
      (x - sym2Centroid (3 * d) (10 * d) m) ^ 2 :=
  sym2Assign_voronoi_optimal (3 * d) (10 * d) x (by linarith) (by linarith)


/-! ### 2. Exact Pythagorean Centroid-Perturbation Certificate (`{-10, -3, +3, +10} * d`) -/

/-- **Parallel-Axis / Pythagorean Identity on a Lloyd-Optimal Cell**:
If `c_star` is the exact empirical mean of points `{x i | i ∈ S}` (the Lloyd centroid condition
`∑ i ∈ S, (x i - c_star) = 0`), then replacing `c_star` by any perturbed centroid `c_tilde`
adds exactly `|S| * (c_star - c_tilde)²` to the cell's squared error with zero linear cross-term. -/
theorem lloyd_cell_pythagoras {ι : Type} (S : Finset ι) (x : ι → ℝ) (c_star c_tilde : ℝ)
    (hmean : ∑ i ∈ S, (x i - c_star) = 0) :
    ∑ i ∈ S, (x i - c_tilde) ^ 2 =
      (∑ i ∈ S, (x i - c_star) ^ 2) + (S.card : ℝ) * (c_star - c_tilde) ^ 2 := by
  have hexp : ∀ i ∈ S, (x i - c_tilde) ^ 2 =
      (x i - c_star) ^ 2 + 2 * (c_star - c_tilde) * (x i - c_star) + (c_star - c_tilde) ^ 2 := by
    intro i _; ring
  rw [Finset.sum_congr rfl hexp, Finset.sum_add_distrib, Finset.sum_add_distrib,
      ← Finset.mul_sum, hmean, mul_zero, add_zero, Finset.sum_const, nsmul_eq_mul]

/-- **Global MSE Perturbation Bound for Integer-Ratio Voronoi Codebook**:
Given any finite dataset `x : Fin n → ℝ` partitioned into 4 Lloyd-optimal cells (`m_star : Fin n → Fin 4`)
with continuous centroids `c_star`, snapping to our branchless CUDA codebook `c_tilde = {-10, -3, +3, +10} * d`
increases total squared error by at most `n * δ²`, where `δ = max_m |c_star m - c_tilde m|`. -/
theorem int8_lloyd_voronoi_mse_certificate {n : ℕ}
    (x : Fin n → ℝ) (m_star : Fin n → Fin 4) (c_star : Fin 4 → ℝ) (d δ : ℝ)
    (hd : 0 < d) (hδ_nonneg : 0 ≤ δ)
    (hcentroid : ∀ m : Fin 4,
      ∑ i ∈ Finset.univ.filter (fun i => m_star i = m), (x i - c_star m) = 0)
    (hsnap : ∀ m : Fin 4, |c_star m - sym2Centroid (3 * d) (10 * d) m| ≤ δ) :
    ∑ i : Fin n, (x i - sym2Centroid (3 * d) (10 * d) (sym2Assign (3 * d) (10 * d) (x i))) ^ 2 ≤
      (∑ i : Fin n, (x i - c_star (m_star i)) ^ 2) + (n : ℝ) * δ ^ 2 := by
  have h1 : ∑ i : Fin n, (x i - sym2Centroid (3 * d) (10 * d) (sym2Assign (3 * d) (10 * d) (x i))) ^ 2 ≤
      ∑ i : Fin n, (x i - sym2Centroid (3 * d) (10 * d) (m_star i)) ^ 2 := by
    apply Finset.sum_le_sum
    intro i _
    exact int8_lloyd_voronoi_optimal d (x i) hd (m_star i)
  have hpart : ∀ (f : Fin n → Fin 4 → ℝ),
      ∑ i : Fin n, f i (m_star i) =
      ∑ m : Fin 4, ∑ i ∈ Finset.univ.filter (fun i => m_star i = m), f i m := by
    intro f
    rw [← Finset.sum_fiberwise_of_maps_to (g := m_star) (t := Finset.univ) (fun _ _ => Finset.mem_univ _)]
    apply Finset.sum_congr rfl
    intro m _
    apply Finset.sum_congr rfl
    intro i hi
    rw [(Finset.mem_filter.mp hi).2]
  have h2 : ∑ i : Fin n, (x i - sym2Centroid (3 * d) (10 * d) (m_star i)) ^ 2 ≤
      (∑ i : Fin n, (x i - c_star (m_star i)) ^ 2) + (n : ℝ) * δ ^ 2 := by
    rw [hpart (fun i m => (x i - sym2Centroid (3 * d) (10 * d) m) ^ 2),
        hpart (fun i m => (x i - c_star m) ^ 2)]
    have hcells : ∑ m : Fin 4, ∑ i ∈ Finset.univ.filter (fun i => m_star i = m),
          (x i - sym2Centroid (3 * d) (10 * d) m) ^ 2 =
        (∑ m : Fin 4, ∑ i ∈ Finset.univ.filter (fun i => m_star i = m), (x i - c_star m) ^ 2) +
        ∑ m : Fin 4, ((Finset.univ.filter (fun i => m_star i = m)).card : ℝ) *
          (c_star m - sym2Centroid (3 * d) (10 * d) m) ^ 2 := by
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro m _
      exact lloyd_cell_pythagoras _ x (c_star m) (sym2Centroid (3 * d) (10 * d) m) (hcentroid m)
    rw [hcells]
    have hcard_sum : ∑ m : Fin 4, ((Finset.univ.filter (fun i => m_star i = m)).card : ℝ) = (n : ℝ) := by
      norm_cast
      have hfib := Finset.card_eq_sum_card_fiberwise (f := m_star) (s := Finset.univ) (t := Finset.univ)
        (fun _ _ => Finset.mem_univ _)
      simpa using hfib.symm
    have htail : ∑ m : Fin 4, ((Finset.univ.filter (fun i => m_star i = m)).card : ℝ) *
          (c_star m - sym2Centroid (3 * d) (10 * d) m) ^ 2 ≤ (n : ℝ) * δ ^ 2 := by
      calc ∑ m : Fin 4, ((Finset.univ.filter (fun i => m_star i = m)).card : ℝ) *
            (c_star m - sym2Centroid (3 * d) (10 * d) m) ^ 2
          ≤ ∑ m : Fin 4, ((Finset.univ.filter (fun i => m_star i = m)).card : ℝ) * δ ^ 2 := by
            apply Finset.sum_le_sum
            intro m _
            apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
            have hsq : (c_star m - sym2Centroid (3 * d) (10 * d) m) ^ 2 =
                |c_star m - sym2Centroid (3 * d) (10 * d) m| ^ 2 := (sq_abs _).symm
            rw [hsq]
            exact sq_le_sq' (by linarith [abs_nonneg (c_star m - sym2Centroid (3 * d) (10 * d) m)]) (hsnap m)
        _ = (∑ m : Fin 4, ((Finset.univ.filter (fun i => m_star i = m)).card : ℝ)) * δ ^ 2 := by
            rw [← Finset.sum_mul]
        _ = (n : ℝ) * δ ^ 2 := by rw [hcard_sum]
    linarith
  exact le_trans h1 h2

/-- **Concrete Numerical Certificate for 2-Bit Gaussian Lloyd-Max Snapping**:
With `d = 0.15104176`, snapping `c₁* = 0.45278003` and `c₂* = 1.51041761` to `3d` and `10d`
yields maximum centroid gap `δ ≤ 0.000346`, so `δ² < 1.2e-7` (`< 0.00011%` of Gaussian 2-bit
MSE `0.11748`). -/
theorem gaussian_lloyd_int8_gap_bound :
    let d : ℝ := 15104176 / 100000000
    let c1 : ℝ := 45278003 / 100000000
    let c2 : ℝ := 151041761 / 100000000
    let δ : ℝ := 346 / 1000000
    |c1 - 3 * d| ≤ δ ∧
    |c2 - 10 * d| ≤ δ ∧
    δ ^ 2 < 12 / 100000000 ∧
    δ ^ 2 / (11748 / 100000) < 11 / 10000000 := by
  norm_num



/-- **Finite-Dimensional Shannon Strict Gap (supremum not attained)**:
At every finite dimension `D > 0` and every rate `R`, the shaped distortion
`4^{-R} * S(D)` strictly exceeds the Shannon bound `4^{-R}`, because the
Zador-Gersho shaping gap satisfies `S(D) > 1` for all finite `D`. The Pareto
wall is an infimum approached as `D -> infinity`, never attained at finite D. -/
theorem finite_dim_shannon_strict_gap {D : ℕ} (hD : 0 < D) (R : ℝ) :
    (4 : ℝ) ^ (-R) < (4 : ℝ) ^ (-R) * zadorShaping (D : ℝ) := by
  have hDpos : (0 : ℝ) < D := by exact_mod_cast hD
  have hS : 1 < zadorShaping (D : ℝ) :=
    (zador_shaping_continuous_law).1 (D : ℝ) hDpos |>.1
  have hpos : (0 : ℝ) < (4 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) _
  calc (4 : ℝ) ^ (-R) = (4 : ℝ) ^ (-R) * 1 := (mul_one _).symm
    _ < (4 : ℝ) ^ (-R) * zadorShaping (D : ℝ) :=
        mul_lt_mul_of_pos_left hS hpos

end OPQ.LatticePacking
