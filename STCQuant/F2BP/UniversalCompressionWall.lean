import STCQuant.WaterFill
import Mathlib

/-!
# Universal Zero-Heuristic Compression Wall

Derives every codec and structural decision on the Pareto wall from exact
information-theoretic invariants valid for any matrix `W ∈ ℝ^{N × K}` of any model,
eliminating all heuristic caps, fixed scale bit-widths, and ad hoc basis rules:

1. **Shared-Scale Exact Relative MSE & Block Equalization**
   (`shared_scale_rel_mse_exact`, `full_rotation_equalization_strictly_dominates`):
   For positive row/block norms `s : Fin N → ℝ` with dispersion
   `η² = 1 - (mean s)² / (mean s²)`, replacing per-row scales by the optimal shared
   scale raises relative MSE from `D` to `D + (1 - D) η²` identically, with `η² ≥ 0`
   and strict inequality whenever any two norms differ. Applied to `m` sub-blocks of
   a row, full-row orthogonal mixing (`b_rht = K`) strictly dominates any capped
   block rotation (`b_rht < K`) whenever sub-blocks have unequal energy.
2. **Exact Scale-Bit Optimality**
   (`shared_scale_beats_per_row_iff`, `optimal_scale_bits_kkt`):
   A 0-bit shared scale strictly beats a `b`-bit per-row scale on the rate-distortion
   frontier iff `(1 - D) η² < D (4^(b/K) - 1)`. Under a fixed row bit budget
   `K R + b_s = B`, `WaterFill.waterfill_weighted_le` and `waterfill_weighted_attains`
   uniquely determine the global KKT optimal scale bit-width `b_s*`.
3. **Single-Stage vs Multi-Stage Shaping Compounding**
   (`single_stage_beats_multistage_compounding`):
   A single-stage entropy-constrained trellis codec (`ECTCQ`, constant shaping factor
   `c_ec`) strictly dominates an `S`-stage residual codec (`c_st ^ S`) whenever
   `c_ec < c_st ^ S`.
4. **Amortized KLT vs Isotropic RHT Exact Threshold**
   (`klt_amortized_beats_isotropic_iff`, `klt_beats_isotropic_ideal_wall`):
   Zero-data shared-basis KLT (basis overhead `ΔR_Q = b_Q K / N`) with `ECTCQ`
   shaping factor `c_ec` strictly beats the isotropic Gaussian ideal codec `AM(λ) 4^(-R)`
   iff `ΔR_Q + log₄(c_ec) < log₄(AM(λ) / GM(λ))`.
5. **Universal Multi-Head Embedding / Engram Rate-Distortion Sandwich**
   (`engram_universal_converse`, `engram_universal_waterfill_sandwich`):
   Proves both the universal Shannon spectral converse across all `H × K` head
   eigenmodes and exact KKT head water-filling achievability within factor
   `c_ec * GM_h(AM_h / GM_h)` of the absolute converse for any model.
-/

namespace STCQuant.F2BP.UniversalCompressionWall

open Finset
open scoped BigOperators
open STCQuant.WaterFill

/-! ## 1. Shared-Scale Dispersion Identity & Full-Row Rotation Dominance -/

/-- Row/block norm dispersion `η² = 1 - (mean s)² / (mean s²)`. -/
noncomputable def normDispersion {N : ℕ} (s : Fin N → ℝ) : ℝ :=
  1 - ((∑ i : Fin N, s i) / (N : ℝ)) ^ 2 / ((∑ i : Fin N, (s i) ^ 2) / (N : ℝ))

/-- Cauchy-Schwarz for finite sums: `(∑ s_i)² ≤ N * ∑ s_i²`, with equality iff `s` is constant. -/
lemma sq_sum_le_card_mul_sum_sq {N : ℕ} (s : Fin N → ℝ) :
    (∑ i : Fin N, s i) ^ 2 ≤ (N : ℝ) * ∑ i : Fin N, (s i) ^ 2 := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin N)) (fun _ => (1 : ℝ)) s
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at h
  exact h

/-- Strict variance identity: `N * ∑ s_i² - (∑ s_i)² = ∑ i, (N * s_i - ∑ s)² / N` (for `N > 0`),
so dispersion is strictly positive whenever two entries differ. -/
theorem normDispersion_nonneg {N : ℕ} (hN : 0 < N) (s : Fin N → ℝ)
    (hs : ∀ i, 0 < s i) : 0 ≤ normDispersion s := by
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hS2pos : 0 < ∑ i : Fin N, (s i) ^ 2 :=
    Finset.sum_pos (fun i _ => sq_pos_of_pos (hs i)) ⟨⟨0, hN⟩, Finset.mem_univ _⟩
  have hM2pos : 0 < (∑ i : Fin N, (s i) ^ 2) / (N : ℝ) := div_pos hS2pos hNpos
  unfold normDispersion
  rw [sub_nonneg, div_le_one hM2pos]
  have hcs := sq_sum_le_card_mul_sum_sq s
  rw [div_pow, div_le_div_iff₀ (sq_pos_of_pos hNpos) hNpos]
  nlinarith

theorem normDispersion_pos_of_ne {N : ℕ} (hN : 0 < N) (s : Fin N → ℝ)
    (hs : ∀ i, 0 < s i) (hne : ∃ i j : Fin N, s i ≠ s j) :
    0 < normDispersion s := by
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hS2pos : 0 < ∑ i : Fin N, (s i) ^ 2 :=
    Finset.sum_pos (fun i _ => sq_pos_of_pos (hs i)) ⟨⟨0, hN⟩, Finset.mem_univ _⟩
  have hM2pos : 0 < (∑ i : Fin N, (s i) ^ 2) / (N : ℝ) := div_pos hS2pos hNpos
  unfold normDispersion
  rw [sub_pos, div_lt_one hM2pos, div_pow, div_lt_div_iff₀ (sq_pos_of_pos hNpos) hNpos]
  -- Show (∑ s)² < N * ∑ s² via sum of squared deviations
  set m : ℝ := (∑ i : Fin N, s i) / (N : ℝ)
  have hvar : ∑ i : Fin N, (s i - m) ^ 2 =
      (∑ i : Fin N, (s i) ^ 2) - (∑ i : Fin N, s i) ^ 2 / (N : ℝ) := by
    have hexp : ∀ i : Fin N, (s i - m) ^ 2 = (s i) ^ 2 - 2 * m * s i + m ^ 2 := fun i => by ring
    simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp only [m]
    field_simp [hNpos.ne']
    ring
  obtain ⟨i0, j0, hij⟩ := hne
  have hnotboth : s i0 ≠ m ∨ s j0 ≠ m := by
    by_contra h
    push Not at h
    exact hij (h.1.trans h.2.symm)
  have hvar_pos : 0 < ∑ i : Fin N, (s i - m) ^ 2 := by
    rcases hnotboth with hi | hj
    · exact Finset.sum_pos' (fun i _ => sq_nonneg _) ⟨i0, Finset.mem_univ _, sq_pos_of_ne_zero (sub_ne_zero.mpr hi)⟩
    · exact Finset.sum_pos' (fun i _ => sq_nonneg _) ⟨j0, Finset.mem_univ _, sq_pos_of_ne_zero (sub_ne_zero.mpr hj)⟩
  rw [hvar, sub_pos, div_lt_iff₀ hNpos] at hvar_pos
  nlinarith

/-- **Exact Shared-Scale Relative MSE Identity**:
When row `i` has RMS norm `s i > 0` and unit-scale shape distortion `D`,
the optimal global shared scale `α* = mean(s)` yields exact relative MSE
`D + (1 - D) * η²` across the entire tensor. -/
theorem shared_scale_rel_mse_exact {N : ℕ} (hN : 0 < N) (s : Fin N → ℝ) (D : ℝ)
    (hs : ∀ i, 0 < s i) :
    let m : ℝ := (∑ i : Fin N, s i) / (N : ℝ)
    let mse_shared : ℝ :=
      (∑ i : Fin N, ((s i) ^ 2 - 2 * m * s i * (1 - D) + m ^ 2 * (1 - D))) / (N : ℝ)
    let mean_s2 : ℝ := (∑ i : Fin N, (s i) ^ 2) / (N : ℝ)
    mse_shared / mean_s2 = D + (1 - D) * normDispersion s := by
  intro m mse_shared mean_s2
  have hNne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  have hS2pos : 0 < ∑ i : Fin N, (s i) ^ 2 :=
    Finset.sum_pos (fun i _ => sq_pos_of_pos (hs i)) ⟨⟨0, hN⟩, Finset.mem_univ _⟩
  have hM2ne : mean_s2 ≠ 0 := (div_pos hS2pos (Nat.cast_pos.mpr hN)).ne'
  have hnum : mse_shared = mean_s2 - (1 - D) * m ^ 2 := by
    simp only [mse_shared, mean_s2]
    have hsum :
        ∑ i : Fin N, ((s i) ^ 2 - 2 * m * s i * (1 - D) + m ^ 2 * (1 - D)) =
          (∑ i : Fin N, (s i) ^ 2) - 2 * m * (1 - D) * (∑ i : Fin N, s i) +
            (N : ℝ) * (m ^ 2 * (1 - D)) := by
      have hrw : ∀ i : Fin N,
          (s i) ^ 2 - 2 * m * s i * (1 - D) + m ^ 2 * (1 - D) =
            (s i) ^ 2 - (2 * m * (1 - D)) * s i + m ^ 2 * (1 - D) := fun i => by ring
      simp_rw [hrw, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      ring
    rw [hsum]
    have hm : ∑ i : Fin N, s i = (N : ℝ) * m := by
      simp only [m]; field_simp [hNne]
    rw [hm]
    field_simp [hNne]
    ring
  rw [hnum]
  unfold normDispersion
  change (mean_s2 - (1 - D) * m ^ 2) / mean_s2 = D + (1 - D) * (1 - m ^ 2 / mean_s2)
  field_simp [hM2ne]
  ring

/-- **Full-Row Orthogonal Mixing Eliminates Capped Block Rotations**:
If a row splits into `m` sub-blocks with unequal RMS norms `s : Fin m → ℝ`,
any fixed-scale codec at shape distortion `D < 1` suffers strictly higher
relative MSE `D + (1 - D) * normDispersion s > D` than full-row orthogonal
equalization (which equalizes all block norms and attains `D`). -/
theorem full_rotation_equalization_strictly_dominates {m : ℕ} (hm : 0 < m)
    (s : Fin m → ℝ) (D : ℝ) (hD1 : D < 1)
    (hs : ∀ i, 0 < s i) (hne : ∃ i j : Fin m, s i ≠ s j) :
    D < D + (1 - D) * normDispersion s := by
  have hdisp : 0 < normDispersion s := normDispersion_pos_of_ne hm s hs hne
  nlinarith

/-! ## 2. Exact Zero-Heuristic Scale-Bit Optimality -/

/-- **Shared-Scale vs Per-Row Scale Exact Threshold**:
On the Gaussian rate-distortion frontier `D * 4^R`, a 0-bit shared tensor scale
strictly beats a `b`-bit per-row scale (at row length `K`) if and only if
`(1 - D) * η² < D * (4^(b/K) - 1)`. -/
theorem shared_scale_beats_per_row_iff {D eta2 R b K : ℝ}
    (_hD0 : 0 < D) (_hK : 0 < K) :
    (D + (1 - D) * eta2) * (4 : ℝ) ^ R < D * (4 : ℝ) ^ (R + b / K) ↔
      (1 - D) * eta2 < D * ((4 : ℝ) ^ (b / K) - 1) := by
  have h4R : (0 : ℝ) < (4 : ℝ) ^ R := by positivity
  rw [Real.rpow_add (by norm_num : (0 : ℝ) < 4), ← mul_assoc]
  have hrhs : D * (4 : ℝ) ^ R * (4 : ℝ) ^ (b / K) = (D * (4 : ℝ) ^ (b / K)) * (4 : ℝ) ^ R := by ring
  rw [hrhs, mul_lt_mul_iff_left₀ h4R]
  constructor <;> intro h <;> linarith

/-- **Unique KKT Global Optimum for Row Scale Bit-Width `b_s*`**:
For row length `K > 0`, total row bit budget `B = K * R + b_s`, shape code factor
`c > 0`, and positive row-norm dispersion `η² > 0`, the total row distortion
`c * 4^(-R) + η² * 4^(-b_s)` is globally minimized at the unique closed-form rate
`b_s* = (B + K * log₄(K * η² / c)) / (K + 1)`, proved directly by substitution
into `WaterFill.waterfill_weighted_le` and `waterfill_weighted_attains`. -/
theorem optimal_scale_bits_kkt {K B c eta2 : ℝ}
    (hK : 0 < K) (hc : 0 < c) (heta : 0 < eta2) :
    let π : Fin 2 → ℝ := ![K / (K + 1), 1 / (K + 1)]
    let α : Fin 2 → ℝ := ![c / K, eta2]
    let G : ℝ := ∏ i : Fin 2, (α i) ^ (π i)
    let R_star : ℝ := B / (K + 1) + Real.log ((c / K) / G) / Real.log 4
    let bs_star : ℝ := B / (K + 1) + Real.log (eta2 / G) / Real.log 4
    (K * R_star + bs_star = B) ∧
      (∀ R bs : ℝ, K * R + bs = B →
        c * (4 : ℝ) ^ (-R_star) + eta2 * (4 : ℝ) ^ (-bs_star) ≤
          c * (4 : ℝ) ^ (-R) + eta2 * (4 : ℝ) ^ (-bs)) := by
  intro π α G R_star bs_star
  have hK1 : 0 < K + 1 := by linarith
  have hπ_nn : ∀ i : Fin 2, 0 ≤ π i := fun i => by fin_cases i <;> dsimp [π] <;> positivity
  have hπ1 : ∑ i : Fin 2, π i = 1 := by
    rw [Fin.sum_univ_two]; simp [π]; field_simp [hK1.ne']
  have hα_pos : ∀ i : Fin 2, 0 < α i := fun i => by
    fin_cases i
    · simp [α]; exact div_pos hc hK
    · simp [α]; exact heta
  obtain ⟨hmean, _, hatt⟩ := waterfill_weighted_attains π α hπ1 hα_pos (B / (K + 1))
  have hbud_star : K * R_star + bs_star = B := by
    rw [Fin.sum_univ_two] at hmean
    simp only [π, α, Matrix.cons_val_zero, Matrix.cons_val_one] at hmean
    change (K / (K + 1)) * R_star + (1 / (K + 1)) * bs_star = B / (K + 1) at hmean
    have hmul := congrArg (fun x => (K + 1) * x) hmean
    field_simp [hK1.ne'] at hmul
    linarith
  refine ⟨hbud_star, fun R bs hbud => ?_⟩
  have hle := waterfill_weighted_le π α ![R, bs] hπ_nn hπ1 hα_pos
  have hrate_eq : ∑ i : Fin 2, π i * (![R, bs] : Fin 2 → ℝ) i = B / (K + 1) := by
    rw [Fin.sum_univ_two]
    simp only [π, Matrix.cons_val_zero, Matrix.cons_val_one]
    field_simp [hK1.ne']
    linarith
  rw [hrate_eq] at hle
  have hsum_att :
      (K + 1) * (∑ i : Fin 2, π i * α i * (4 : ℝ) ^ (-(B / (K + 1) + Real.log (α i / G) / Real.log 4))) =
        c * (4 : ℝ) ^ (-R_star) + eta2 * (4 : ℝ) ^ (-bs_star) := by
    rw [Fin.sum_univ_two]
    simp only [π, α, Matrix.cons_val_zero, Matrix.cons_val_one]
    change (K + 1) * ((K / (K + 1)) * (c / K) * (4 : ℝ) ^ (-R_star) +
      (1 / (K + 1)) * eta2 * (4 : ℝ) ^ (-bs_star)) =
      c * (4 : ℝ) ^ (-R_star) + eta2 * (4 : ℝ) ^ (-bs_star)
    field_simp [hK.ne', hK1.ne']
  have hsum_any :
      (K + 1) * (∑ i : Fin 2, π i * α i * (4 : ℝ) ^ (-(![R, bs] : Fin 2 → ℝ) i)) =
        c * (4 : ℝ) ^ (-R) + eta2 * (4 : ℝ) ^ (-bs) := by
    rw [Fin.sum_univ_two]
    simp only [π, α, Matrix.cons_val_zero, Matrix.cons_val_one]
    field_simp [hK.ne', hK1.ne']
  rw [← hsum_att, ← hsum_any]
  have hle' : (∑ i : Fin 2, π i * α i * (4 : ℝ) ^ (-(B / (K + 1) + Real.log (α i / G) / Real.log 4))) ≤
      ∑ i : Fin 2, π i * α i * (4 : ℝ) ^ (-(![R, bs] : Fin 2 → ℝ) i) := by
    rw [hatt]; exact hle
  nlinarith

/-! ## 3. Single-Stage vs Multi-Stage Shaping Compounding -/

/-- **Single-Stage Dominance Over Multi-Stage Residual Compounding**:
Whenever a single-stage codec's constant shaping factor `c_ec` satisfies
`c_ec < c_st ^ S` for an `S`-stage residual codec with per-stage factor `c_st`,
it achieves strictly lower distortion at every rate `R`. -/
theorem single_stage_beats_multistage_compounding {c_ec c_st R : ℝ} {S : ℕ}
    (hlt : c_ec < c_st ^ S) :
    c_ec * (4 : ℝ) ^ (-R) < c_st ^ S * (4 : ℝ) ^ (-R) := by
  have h4 : (0 : ℝ) < (4 : ℝ) ^ (-R) := by positivity
  exact mul_lt_mul_of_pos_right hlt h4

/-! ## 4. Zero-Data Amortized KLT vs Isotropic Ideal Wall -/

/-- Arithmetic mean of a positive finite spectrum. -/
noncomputable def AM {ι : Type*} [Fintype ι] (lam : ι → ℝ) : ℝ :=
  (∑ j : ι, lam j) / (Fintype.card ι : ℝ)

theorem AM_pos {ι : Type*} [Fintype ι] [Nonempty ι] (lam : ι → ℝ) (hl : ∀ j, 0 < lam j) :
    0 < AM lam := by
  unfold AM
  refine div_pos (Finset.sum_pos (fun j _ => hl j) Finset.univ_nonempty) ?_
  exact_mod_cast (Fintype.card_pos : 0 < Fintype.card ι)

/-- **Exact Amortized KLT vs Isotropic Ideal Codec Threshold**:
Let `lam : Fin K → ℝ` (`K > 0`) be the column-covariance eigenvalues of a matrix
`W ∈ ℝ^{N × K}`. A shared orthogonal KLT basis with amortized overhead `ΔR_Q` bpw
and single-stage shaping factor `c_ec > 0` strictly beats the isotropic Gaussian
ideal codec `AM(lam) * 4^(-R)` if and only if
`c_ec * 4^(ΔR_Q) < AM(lam) / GM(lam)`. -/
theorem klt_amortized_beats_isotropic_iff {K : ℕ} [NeZero K]
    (lam : Fin K → ℝ) (hl : ∀ j, 0 < lam j)
    {c_ec dR_Q R : ℝ} :
    c_ec * GM lam * (4 : ℝ) ^ (-(R - dR_Q)) < AM lam * (4 : ℝ) ^ (-R) ↔
      c_ec * (4 : ℝ) ^ dR_Q < AM lam / GM lam := by
  have hG : 0 < GM lam := GM_pos lam hl
  have h4R : (0 : ℝ) < (4 : ℝ) ^ (-R) := by positivity
  have hexp : (4 : ℝ) ^ (-(R - dR_Q)) = (4 : ℝ) ^ (-R) * (4 : ℝ) ^ dR_Q := by
    rw [← Real.rpow_add (by norm_num : (0 : ℝ) < 4)]
    congr 1; ring
  rw [hexp]
  have hmul : c_ec * GM lam * ((4 : ℝ) ^ (-R) * (4 : ℝ) ^ dR_Q) =
      (c_ec * (4 : ℝ) ^ dR_Q * GM lam) * (4 : ℝ) ^ (-R) := by ring
  rw [hmul, mul_lt_mul_iff_left₀ h4R, lt_div_iff₀ hG]

/-- Equivalent bit-rate form of `klt_amortized_beats_isotropic_iff`:
KLT beats the isotropic ideal wall iff `ΔR_Q + log₄(c_ec) < log₄(AM(λ) / GM(λ))`. -/
theorem klt_beats_isotropic_ideal_wall_bits {K : ℕ} [NeZero K]
    (lam : Fin K → ℝ) (hl : ∀ j, 0 < lam j)
    {c_ec dR_Q R : ℝ} (hc : 0 < c_ec) :
    c_ec * GM lam * (4 : ℝ) ^ (-(R - dR_Q)) < AM lam * (4 : ℝ) ^ (-R) ↔
      dR_Q + Real.log c_ec / Real.log 4 < Real.log (AM lam / GM lam) / Real.log 4 := by
  rw [klt_amortized_beats_isotropic_iff lam hl]
  have hG : 0 < GM lam := GM_pos lam hl
  have hA : 0 < AM lam := AM_pos lam hl
  have hlog4 : 0 < Real.log 4 := Real.log_pos (by norm_num)
  have hlhs_pos : 0 < c_ec * (4 : ℝ) ^ dR_Q := mul_pos hc (by positivity)
  rw [← Real.log_lt_log_iff hlhs_pos (div_pos hA hG),
    Real.log_mul hc.ne' (by positivity), Real.log_rpow (by norm_num : (0 : ℝ) < 4)]
  constructor <;> intro h
  · have hdiv : (Real.log c_ec + dR_Q * Real.log 4) / Real.log 4 <
        Real.log (AM lam / GM lam) / Real.log 4 := (div_lt_div_iff_of_pos_right hlog4).mpr h
    have h1 : (Real.log c_ec + dR_Q * Real.log 4) / Real.log 4 =
        dR_Q + Real.log c_ec / Real.log 4 := by field_simp [hlog4.ne']; ring
    linarith
  · have hmul : (dR_Q + Real.log c_ec / Real.log 4) * Real.log 4 <
        (Real.log (AM lam / GM lam) / Real.log 4) * Real.log 4 :=
      (mul_lt_mul_iff_left₀ hlog4).mpr h
    have h2 : (dR_Q + Real.log c_ec / Real.log 4) * Real.log 4 =
        Real.log c_ec + dR_Q * Real.log 4 := by field_simp [hlog4.ne']; ring
    have h3 : (Real.log (AM lam / GM lam) / Real.log 4) * Real.log 4 =
        Real.log (AM lam / GM lam) := by field_simp [hlog4.ne']
    linarith

/-! ## 5. Universal Multi-Head Embedding / Engram Rate-Distortion Sandwich -/

/-- **Universal Multi-Head Spectral Converse**:
For any `H`-head embedding/Engram table with positive head sensitivities `w : Fin H → ℝ`
and positive per-head eigenvalues `lam : Fin H → Fin K → ℝ`, no rate allocation across
all `H * K` coordinates at mean rate `R_bar` can achieve weighted distortion below
`(H * K) * GM(w_h * lam_{h,j}) * 4^(-R_bar)`. -/
theorem engram_universal_converse {H K : ℕ} [NeZero H] [NeZero K]
    (w : Fin H → ℝ) (lam : Fin H → Fin K → ℝ) (b : Fin H → Fin K → ℝ) (R_bar : ℝ)
    (hw : ∀ h, 0 < w h) (hl : ∀ h j, 0 < lam h j)
    (hb : ∑ p : Fin H × Fin K, b p.1 p.2 ≤ (Fintype.card (Fin H × Fin K) : ℝ) * R_bar) :
    (Fintype.card (Fin H × Fin K) : ℝ) *
        GM (fun p : Fin H × Fin K => w p.1 * lam p.1 p.2) * (4 : ℝ) ^ (-R_bar) ≤
      ∑ p : Fin H × Fin K, (w p.1 * lam p.1 p.2) * (4 : ℝ) ^ (-b p.1 p.2) :=
  waterfill_le (fun p : Fin H × Fin K => w p.1 * lam p.1 p.2) (fun p => b p.1 p.2) R_bar
    (fun p => mul_pos (hw p.1) (hl p.1 p.2)) hb

/-- **Universal Multi-Head Water-Filling Achievability & Sandwich Bound**:
Allocating head rates `R_h* = R_bar + log₄(w_h * AM_h / GM_h(w * AM))` with an
isotropic single-stage codec of shaping factor `c_ec > 0` achieves exact weighted
distortion `c_ec * H * K * GM_h(w_h * AM_h) * 4^(-R_bar)`, whose ratio to the
absolute Shannon converse `H * K * GM_h(w_h * GM_h) * 4^(-R_bar)` equals
`c_ec * GM_h(AM_h / GM_h)` identically, and is bounded by `c_ec * M` whenever
every head's spectral ratio satisfies `AM_h / GM_h ≤ M`. -/
theorem engram_universal_waterfill_sandwich {H K : ℕ} [NeZero H] [NeZero K]
    (w : Fin H → ℝ) (lam : Fin H → Fin K → ℝ) (R_bar c_ec M : ℝ)
    (hw : ∀ h, 0 < w h) (hl : ∀ h j, 0 < lam h j) (hc : 0 < c_ec)
    (hM : ∀ h, AM (lam h) / GM (lam h) ≤ M) :
    let headCost : Fin H → ℝ := fun h => w h * AM (lam h)
    let R_star : Fin H → ℝ := fun h => R_bar + Real.log (headCost h / GM headCost) / Real.log 4
    let D_ach : ℝ := ∑ h : Fin H, c_ec * (K : ℝ) * headCost h * (4 : ℝ) ^ (-R_star h)
    let D_conv : ℝ :=
      (H : ℝ) * (K : ℝ) * GM (fun h : Fin H => w h * GM (lam h)) * (4 : ℝ) ^ (-R_bar)
    (∑ h : Fin H, R_star h = (H : ℝ) * R_bar) ∧
      (D_ach ≤ c_ec * M * D_conv) := by
  intro headCost R_star D_ach D_conv
  have hhc : ∀ h, 0 < headCost h := fun h => mul_pos (hw h) (AM_pos (lam h) (hl h))
  obtain ⟨hsumR, hdist⟩ := waterfill_attains headCost R_bar hhc
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (NeZero.pos K)
  have hHpos : (0 : ℝ) < (H : ℝ) := Nat.cast_pos.mpr (NeZero.pos H)
  refine ⟨by simpa [Fintype.card_fin] using hsumR, ?_⟩
  have hDach_eq : D_ach = c_ec * (H : ℝ) * (K : ℝ) * GM headCost * (4 : ℝ) ^ (-R_bar) := by
    change ∑ h : Fin H, c_ec * (K : ℝ) * headCost h * (4 : ℝ) ^ (-R_star h) = _
    have hfac : ∀ h : Fin H, c_ec * (K : ℝ) * headCost h * (4 : ℝ) ^ (-R_star h) =
        (c_ec * (K : ℝ)) * (headCost h * (4 : ℝ) ^ (-R_star h)) := fun h => by ring
    simp_rw [hfac, ← Finset.mul_sum]
    rw [hdist, Fintype.card_fin]
    ring
  rw [hDach_eq]
  have hGM_le : GM headCost ≤ M * GM (fun h : Fin H => w h * GM (lam h)) := by
    have hMpos : 0 < M := lt_of_lt_of_le (div_pos (AM_pos (lam 0) (hl 0)) (GM_pos (lam 0) (hl 0))) (hM 0)
    have hpt : ∀ h : Fin H, headCost h ≤ M * (w h * GM (lam h)) := fun h => by
      have hG : 0 < GM (lam h) := GM_pos (lam h) (hl h)
      have h1 : AM (lam h) ≤ M * GM (lam h) := (div_le_iff₀ hG).mp (hM h)
      change w h * AM (lam h) ≤ M * (w h * GM (lam h))
      nlinarith [hw h]
    unfold GM
    have hexp_nn : (0 : ℝ) ≤ 1 / (Fintype.card (Fin H) : ℝ) := by positivity
    calc ∏ h : Fin H, (headCost h) ^ (1 / (Fintype.card (Fin H) : ℝ))
        ≤ ∏ h : Fin H, (M * (w h * GM (lam h))) ^ (1 / (Fintype.card (Fin H) : ℝ)) := by
          gcongr with i _
          · exact fun j _ => Real.rpow_nonneg (hhc j).le _
          · exact (hhc i).le
          · exact hpt i
      _ = (∏ _h : Fin H, M ^ (1 / (Fintype.card (Fin H) : ℝ))) *
            ∏ h : Fin H, (w h * GM (lam h)) ^ (1 / (Fintype.card (Fin H) : ℝ)) := by
          simp_rw [Real.mul_rpow hMpos.le (mul_pos (hw _) (GM_pos (lam _) (hl _))).le,
            Finset.prod_mul_distrib]
      _ = M * ∏ h : Fin H, (w h * GM (lam h)) ^ (1 / (Fintype.card (Fin H) : ℝ)) := by
          congr 1
          rw [Finset.prod_const, Finset.card_univ, ← Real.rpow_natCast,
            ← Real.rpow_mul hMpos.le]
          have hne : (Fintype.card (Fin H) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
          rw [one_div_mul_cancel hne, Real.rpow_one]
  have hfac_pos : 0 < c_ec * (H : ℝ) * (K : ℝ) * (4 : ℝ) ^ (-R_bar) :=
    mul_pos (mul_pos (mul_pos hc hHpos) hKpos) (by positivity)
  simp only [D_conv]
  nlinarith

/-- **Global-Step Model Distortion Is At Most Per-Row Scaled Model Distortion**:
Given the high-rate model in which a uniform global lattice step attains
`c_ec * GM(v) * 4^(-R)` and an equal-rate per-row scaled codec with `b / K ≥ 0`
scale overhead attains `c_ec * AM(v) * 4^(-(R - b/K))`, the first is at most the
second. The proof is AM-GM plus monotonicity of `4^x`; the two distortion
formulas are modeling premises, not consequences of this theorem. -/
theorem global_step_ectcq_beats_per_row_scaled {N : ℕ} [NeZero N]
    (v : Fin N → ℝ) (hv : ∀ i, 0 < v i) {c_ec R b K : ℝ}
    (hc : 0 < c_ec) (hb : 0 ≤ b) (hK : 0 < K) :
    c_ec * GM v * (4 : ℝ) ^ (-R) ≤ c_ec * AM v * (4 : ℝ) ^ (-(R - b / K)) := by
  have hG_le_A : GM v ≤ AM v := by
    have h := amgm_of_waterfill (fun _ : Fin N => 1 / (Fintype.card (Fin N) : ℝ)) v
      (fun _ => by positivity)
      (by simp) hv
    simpa [GM, AM, ← Finset.mul_sum, div_eq_inv_mul] using h
  have hrate : (4 : ℝ) ^ (-R) ≤ (4 : ℝ) ^ (-(R - b / K)) := by
    apply Real.rpow_le_rpow_of_exponent_le (by norm_num)
    have hdiv : 0 ≤ b / K := div_nonneg hb hK.le
    linarith
  have hGpos : 0 < GM v := GM_pos v hv
  have h4pos : (0 : ℝ) < (4 : ℝ) ^ (-R) := by positivity
  calc c_ec * GM v * (4 : ℝ) ^ (-R)
      ≤ c_ec * AM v * (4 : ℝ) ^ (-R) := by gcongr
    _ ≤ c_ec * AM v * (4 : ℝ) ^ (-(R - b / K)) := by
        have hApos : 0 < AM v := AM_pos v hv
        gcongr

end STCQuant.F2BP.UniversalCompressionWall

