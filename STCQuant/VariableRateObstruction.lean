import STCQuant.WaterFill

/-! # Exact Thresholds and Obstructions for Shared Rotation & Variable-Rate Block Coding

Formalizes when (1) sharing a rotation matrix and (2) allocating variable bit-rates
across blocks (with metadata overhead `h` bits/weight) can provably beat uniform coding
at the same total byte budget.

Main theorems:
1. `shared_rotation_savings`: sharing a rotation matrix of `R` bytes across `M` blocks
   saves exactly `(M - 1) * R` bytes over per-block storage, and `0` additional bytes
   when `R = 0` (seeded RHT-128).
2. `variable_rate_metadata_lower_bound`: any variable-rate allocation `b` paying
   metadata overhead `h` bits/weight at total mean rate `R_tot = (1/n) ∑ b + h` has
   distortion at least `4^h * (GM(w) / AM(w))` times the uniform distortion at `R_tot`.
3. `variable_rate_impossible_of_am_le`: if `AM(w) ≤ 4^h * GM(w)`, then NO variable-rate
   allocation (even continuous) can beat uniform rate `R_tot`.
4. `two_rate_exact_ratio`: for a two-rate discrete split `{R₁, R₁ + 1}` placing energy
   fraction `q` in the high-rate bucket (fraction `p` of blocks) with metadata `h`,
   the distortion ratio vs uniform rate `R₁ + p + h` is exactly `4^(p + h) * (1 - 3/4 * q)`.
5. `two_rate_beats_uniform_iff`: a two-rate `{R₁, R₁ + 1}` split strictly beats uniform
   rate `R₁ + p + h` if and only if `q > (4 / 3) * (1 - 4^(-(p + h)))`.
-/

namespace STCQuant.VariableRateObstruction

open Finset
open STCQuant.WaterFill

variable {ι : Type*} [Fintype ι]

/-- Arithmetic mean of block energies. -/
noncomputable def AM (w : ι → ℝ) : ℝ := (∑ v, w v) / (Fintype.card ι : ℝ)

theorem AM_pos [Nonempty ι] (w : ι → ℝ) (hw : ∀ v, 0 < w v) : 0 < AM w := by
  unfold AM
  have hsum : 0 < ∑ v, w v := Finset.sum_pos (fun v _ => hw v) Finset.univ_nonempty
  have hcard : (0 : ℝ) < (Fintype.card ι : ℝ) := by exact_mod_cast Fintype.card_pos
  exact div_pos hsum hcard

/-- **Shared rotation byte accounting**: storing one `R`-byte rotation matrix shared
across `M ≥ 1` blocks saves `(M - 1) * R` bytes compared to storing one matrix per block. -/
theorem shared_rotation_savings (M B R : ℕ) (hM : 1 ≤ M) :
    M * (B + R) = (M * B + R) + (M - 1) * R := by
  have h1 : M * R = R + (M - 1) * R := by
    cases M with
    | zero => omega
    | succ k => simp [Nat.succ_mul, add_comm]
  calc
    M * (B + R) = M * B + M * R := Nat.mul_add M B R
    _ = M * B + (R + (M - 1) * R) := by rw [h1]
    _ = (M * B + R) + (M - 1) * R := by ring

/-- **Metadata-adjusted continuous water-filling lower bound**:
Let `R_tot = (∑ b) / n + h` be the total average rate including `h` bits/weight of
rate-indicator metadata. Then the total distortion of any allocation `b` is at least
`4^h * (GM(w) / AM(w))` times the uniform-rate distortion at the same total budget `R_tot`. -/
theorem variable_rate_metadata_lower_bound [Nonempty ι]
    (w b : ι → ℝ) (h : ℝ) (hw : ∀ v, 0 < w v) :
    let n : ℝ := (Fintype.card ι : ℝ)
    let R_pay : ℝ := (∑ v, b v) / n
    let R_tot : ℝ := R_pay + h
    let D_unif : ℝ := (∑ v, w v) * (4 : ℝ) ^ (-R_tot)
    let D_var  : ℝ := ∑ v, w v * (4 : ℝ) ^ (-b v)
    (4 : ℝ) ^ h * (GM w / AM w) * D_unif ≤ D_var := by
  intro n R_pay R_tot D_unif D_var
  have hn : 0 < n := by simp only [n]; exact_mod_cast Fintype.card_pos (α := ι)
  have hsum_pos : 0 < ∑ v, w v := Finset.sum_pos (fun v _ => hw v) Finset.univ_nonempty
  have hwf : n * GM w * (4 : ℝ) ^ (-R_pay) ≤ D_var :=
    waterfill_le w b R_pay hw (by simp [R_pay, n]; field_simp; exact le_rfl)
  have h4 : (4 : ℝ) ^ h * (4 : ℝ) ^ (-R_tot) = (4 : ℝ) ^ (-R_pay) := by
    rw [← Real.rpow_add (by norm_num : (0 : ℝ) < 4)]
    congr 1
    simp [R_tot]
  have hEq : (4 : ℝ) ^ h * (GM w / AM w) * D_unif = n * GM w * (4 : ℝ) ^ (-R_pay) := by
    have hAM : AM w = (∑ v, w v) / n := rfl
    have hAM_ne : AM w ≠ 0 := (AM_pos w hw).ne'
    have hsum_ne : (∑ v, w v) ≠ 0 := hsum_pos.ne'
    calc
      (4 : ℝ) ^ h * (GM w / AM w) * D_unif
          = (GM w / ((∑ v, w v) / n)) * (∑ v, w v) * ((4 : ℝ) ^ h * (4 : ℝ) ^ (-R_tot)) := by
              simp [D_unif, hAM]; ring
      _ = (n * GM w) * (4 : ℝ) ^ (-R_pay) := by
              rw [h4]
              congr 1
              field_simp
      _ = n * GM w * (4 : ℝ) ^ (-R_pay) := by ring
  rw [hEq]
  exact hwf

/-- **Continuous obstruction**: if block energy spread `AM(w) / GM(w)` does not exceed
the metadata penalty `4^h`, then NO variable-rate allocation (even continuous) can beat
uniform coding at the same total byte budget. -/
theorem variable_rate_impossible_of_am_le [Nonempty ι]
    (w b : ι → ℝ) (h : ℝ) (hw : ∀ v, 0 < w v)
    (hspread : AM w ≤ (4 : ℝ) ^ h * GM w) :
    let n : ℝ := (Fintype.card ι : ℝ)
    let R_tot : ℝ := (∑ v, b v) / n + h
    (∑ v, w v) * (4 : ℝ) ^ (-R_tot) ≤ ∑ v, w v * (4 : ℝ) ^ (-b v) := by
  intro n R_tot
  have hlb := variable_rate_metadata_lower_bound w b h hw
  have hAM_pos : 0 < AM w := AM_pos w hw
  have hcoef : (1 : ℝ) ≤ (4 : ℝ) ^ h * (GM w / AM w) := by
    have h1 : (1 : ℝ) ≤ ((4 : ℝ) ^ h * GM w) / AM w := (one_le_div hAM_pos).mpr hspread
    simpa [mul_div_assoc] using h1
  have hD_pos : 0 ≤ (∑ v, w v) * (4 : ℝ) ^ (-R_tot) := by
    have hsum : 0 ≤ ∑ v, w v := Finset.sum_nonneg fun v _ => (hw v).le
    positivity
  calc
    (∑ v, w v) * (4 : ℝ) ^ (-R_tot)
        = 1 * ((∑ v, w v) * (4 : ℝ) ^ (-R_tot)) := (one_mul _).symm
    _ ≤ ((4 : ℝ) ^ h * (GM w / AM w)) * ((∑ v, w v) * (4 : ℝ) ^ (-R_tot)) :=
        mul_le_mul_of_nonneg_right hcoef hD_pos
    _ ≤ ∑ v, w v * (4 : ℝ) ^ (-b v) := hlb

/-- **Exact two-rate discrete distortion ratio**:
Assigning rate `R₁` to low-energy blocks (energy fraction `1 - q`) and `R₁ + 1` to
high-energy blocks (fraction `p` of blocks, energy fraction `q`) with metadata `h`
gives total distortion `(1 - 3/4 * q) * 4^(p + h)` times the uniform distortion at the
same total average rate `R_tot = R₁ + p + h`. -/
theorem two_rate_exact_ratio (W R1 p h q : ℝ) (hW : 0 < W) :
    let D_low  := W * (1 - q) * (4 : ℝ) ^ (-R1)
    let D_high := W * q * (4 : ℝ) ^ (-(R1 + 1))
    let D_unif := W * (4 : ℝ) ^ (-(R1 + p + h))
    (D_low + D_high) / D_unif = (4 : ℝ) ^ (p + h) * (1 - (3 / 4 : ℝ) * q) := by
  intro D_low D_high D_unif
  have h4pos : (0 : ℝ) < (4 : ℝ) := by norm_num
  have hD_ne : D_unif ≠ 0 := (mul_pos hW (Real.rpow_pos_of_pos h4pos _)).ne'
  have hstep : (4 : ℝ) ^ (-(R1 + 1)) = (1 / 4 : ℝ) * (4 : ℝ) ^ (-R1) := by
    have : -(R1 + 1) = (-1 : ℝ) + (-R1) := by ring
    rw [this, Real.rpow_add h4pos]
    norm_num
  have hpow : (4 : ℝ) ^ (-R1) = (4 : ℝ) ^ (p + h) * (4 : ℝ) ^ (-(R1 + p + h)) := by
    rw [← Real.rpow_add h4pos]
    congr 1; ring
  have hnum : D_low + D_high = ((4 : ℝ) ^ (p + h) * (1 - (3 / 4 : ℝ) * q)) * D_unif := by
    simp only [D_low, D_high, D_unif, hstep]
    rw [hpow]
    ring
  rw [hnum, mul_div_cancel_right₀ _ hD_ne]

/-- **Necessary and sufficient energy-concentration threshold for two-rate coding**:
A two-rate `{R₁, R₁ + 1}` split beats uniform rate `R₁ + p + h` strictly if and only if
the high-rate bucket captures energy fraction `q > (4 / 3) * (1 - 4^(-(p + h)))`. -/
theorem two_rate_beats_uniform_iff (p h q : ℝ) :
    (4 : ℝ) ^ (p + h) * (1 - (3 / 4 : ℝ) * q) < 1 ↔
      (4 / 3 : ℝ) * (1 - (4 : ℝ) ^ (-(p + h))) < q := by
  have h4pos : (0 : ℝ) < (4 : ℝ) ^ (p + h) := Real.rpow_pos_of_pos (by norm_num) _
  have hinv : (4 : ℝ) ^ (-(p + h)) = ((4 : ℝ) ^ (p + h))⁻¹ :=
    Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4) (p + h)
  rw [hinv]
  constructor
  · intro hlt
    have h1 : 1 - (3 / 4 : ℝ) * q < ((4 : ℝ) ^ (p + h))⁻¹ := by
      have hmul : (1 - (3 / 4 : ℝ) * q) * (4 : ℝ) ^ (p + h) < 1 := by
        simpa [mul_comm] using hlt
      have hdiv : 1 - (3 / 4 : ℝ) * q < 1 / (4 : ℝ) ^ (p + h) :=
        (lt_div_iff₀ h4pos).mpr hmul
      simpa [one_div] using hdiv
    linarith
  · intro hgt
    have h1 : 1 - (3 / 4 : ℝ) * q < ((4 : ℝ) ^ (p + h))⁻¹ := by linarith
    have h2 : (4 : ℝ) ^ (p + h) * (1 - (3 / 4 : ℝ) * q) <
              (4 : ℝ) ^ (p + h) * ((4 : ℝ) ^ (p + h))⁻¹ :=
      mul_lt_mul_of_pos_left h1 h4pos
    rwa [mul_inv_cancel₀ h4pos.ne'] at h2

end STCQuant.VariableRateObstruction
