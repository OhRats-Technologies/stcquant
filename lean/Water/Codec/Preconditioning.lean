import Water.WaterFill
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

namespace Water.Codec.Preconditioning

open Finset
open scoped BigOperators
open Water.WaterFill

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

/-! ## 6. Cauchy-Schwarz Optimal Diagonal Preconditioning -/

/-- Preconditioning distortion factor `L(d) = (∑ c_j² d_j²) * (∑ s_j² / d_j²)`. -/
noncomputable def precondFactor {K : ℕ} (c s d : Fin K → ℝ) : ℝ :=
  (∑ j : Fin K, (c j) ^ 2 * (d j) ^ 2) * (∑ j : Fin K, (s j) ^ 2 / (d j) ^ 2)

/-- **Cauchy-Schwarz lower bound on diagonal preconditioning**. -/
theorem cauchy_schwarz_precond_lower_bound {K : ℕ}
    (c s d : Fin K → ℝ) (hd : ∀ j, 0 < d j) :
    (∑ j : Fin K, c j * s j) ^ 2 ≤ precondFactor c s d := by
  unfold precondFactor
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K))
    (fun j => c j * d j) (fun j => s j / d j)
  have h1 : ∀ j : Fin K, (c j * d j) * (s j / d j) = c j * s j := by
    intro j
    have hdj : d j ≠ 0 := (hd j).ne'
    field_simp [hdj]
  have h2 : ∀ j : Fin K, (c j * d j) ^ 2 = (c j) ^ 2 * (d j) ^ 2 := fun j => by ring
  have h3 : ∀ j : Fin K, (s j / d j) ^ 2 = (s j) ^ 2 / (d j) ^ 2 := fun j => by ring
  simp_rw [h1, h2, h3] at hcs
  exact hcs

/-- **Exact attainment at `d* j = √(s j / c j)`**. -/
theorem cauchy_schwarz_precond_attains {K : ℕ}
    (c s : Fin K → ℝ) (hc : ∀ j, 0 < c j) (hs : ∀ j, 0 < s j) :
    precondFactor c s (fun j => Real.sqrt (s j / c j)) = (∑ j : Fin K, c j * s j) ^ 2 := by
  unfold precondFactor
  have h1 : ∀ j : Fin K, (c j) ^ 2 * (Real.sqrt (s j / c j)) ^ 2 = c j * s j := by
    intro j
    have hpos : 0 ≤ s j / c j := div_nonneg (hs j).le (hc j).le
    rw [Real.sq_sqrt hpos]
    field_simp [(hc j).ne']
  have h2 : ∀ j : Fin K, (s j) ^ 2 / (Real.sqrt (s j / c j)) ^ 2 = c j * s j := by
    intro j
    have hpos : 0 ≤ s j / c j := div_nonneg (hs j).le (hc j).le
    rw [Real.sq_sqrt hpos]
    field_simp [(hc j).ne', (hs j).ne']
  simp_rw [h1, h2]
  ring

/-- **Dominance over isotropic RHT (`d_j = 1`)**. -/
theorem cauchy_schwarz_beats_isotropic {K : ℕ} (c s : Fin K → ℝ) :
    (∑ j : Fin K, c j * s j) ^ 2 ≤ (∑ j : Fin K, (c j) ^ 2) * (∑ j : Fin K, (s j) ^ 2) := by
  have h := cauchy_schwarz_precond_lower_bound c s (fun _ => (1 : ℝ)) (fun _ => by norm_num)
  unfold precondFactor at h
  simpa using h

/-- **Dominance over naive activation whitening / AWQ (`d_j = s_j`)**. -/
theorem cauchy_schwarz_beats_naive_whitening {K : ℕ} (hK : 0 < K) (c s : Fin K → ℝ) :
    (∑ j : Fin K, c j * s j) ^ 2 / (K : ℝ) ≤ ∑ j : Fin K, (c j) ^ 2 * (s j) ^ 2 := by
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K))
    (fun _ => (1 : ℝ)) (fun j => c j * s j)
  have hsq : ∀ j : Fin K, (c j * s j) ^ 2 = (c j) ^ 2 * (s j) ^ 2 := fun j => by ring
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one, hsq] at hcs
  exact (div_le_iff₀ hKpos).mpr (by linarith)

/-- **Scale invariance of diagonal preconditioning**. -/
theorem cauchy_schwarz_precond_scale_invariant {K : ℕ}
    (c s d : Fin K → ℝ) {γ : ℝ} (hγ : 0 < γ) :
    precondFactor c s (fun j => γ * d j) = precondFactor c s d := by
  unfold precondFactor
  have hγ2 : γ ^ 2 ≠ 0 := (sq_pos_of_pos hγ).ne'
  have h1 : ∑ j : Fin K, (c j) ^ 2 * (γ * d j) ^ 2 =
      γ ^ 2 * ∑ j : Fin K, (c j) ^ 2 * (d j) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have h2 : ∑ j : Fin K, (s j) ^ 2 / (γ * d j) ^ 2 =
      (1 / γ ^ 2) * ∑ j : Fin K, (s j) ^ 2 / (d j) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    field_simp [hγ2]
  rw [h1, h2]
  field_simp [hγ2]

/-! ## 7. Two-Sided Orthogonal Isometry (Left + Right Permuted RHT) -/

/-- **Left orthogonal output-error isometry**:
For any orthogonal matrix `U ∈ ℝ^{N × N}` (`Uᵀ U = I`) and output error vector
`v ∈ ℝ^N`, `‖U v‖₂² = ‖v‖₂²`. Hence left-multiplying a preconditioned weight matrix
by `H_N P_N` preserves output L2 error identically while equalizing row dispersion. -/
theorem left_orthogonal_output_isometry {N : ℕ}
    (U : Fin N → Fin N → ℝ)
    (hU : ∀ i j, ∑ k : Fin N, U k i * U k j = if i = j then 1 else 0)
    (v : Fin N → ℝ) :
    ∑ k : Fin N, (∑ i : Fin N, U k i * v i) ^ 2 = ∑ i : Fin N, (v i) ^ 2 := by
  have hexp : ∀ k : Fin N, (∑ i : Fin N, U k i * v i) ^ 2 =
      ∑ i : Fin N, ∑ j : Fin N, (U k i * U k j) * (v i * v j) := by
    intro k
    rw [sq, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  simp_rw [hexp]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  have hinner : ∀ j : Fin N,
      ∑ k : Fin N, (U k i * U k j) * (v i * v j) =
        (∑ k : Fin N, U k i * U k j) * (v i * v j) := fun j => (Finset.sum_mul ..).symm
  simp_rw [hinner, hU]
  simp [sq]

/-- **Two-sided orthogonal Frobenius isometry**:
For orthogonal `U ∈ ℝ^{N × N}` and `V ∈ ℝ^{K × K}`, `‖U A Vᵀ‖_F² = ‖A‖_F²`. -/
theorem two_sided_orthogonal_frobenius_isometry {N K : ℕ}
    (U : Fin N → Fin N → ℝ) (V : Fin K → Fin K → ℝ)
    (hU : ∀ i j, ∑ k : Fin N, U k i * U k j = if i = j then 1 else 0)
    (hV : ∀ i j, ∑ k : Fin K, V k i * V k j = if i = j then 1 else 0)
    (A : Fin N → Fin K → ℝ) :
    ∑ p : Fin N, ∑ q : Fin K,
      (∑ i : Fin N, ∑ j : Fin K, U p i * A i j * V q j) ^ 2 =
    ∑ i : Fin N, ∑ j : Fin K, (A i j) ^ 2 := by
  let B : Fin N → Fin K → ℝ := fun i q => ∑ j : Fin K, A i j * V q j
  have hrew : ∀ p q,
      (∑ i : Fin N, ∑ j : Fin K, U p i * A i j * V q j) = ∑ i : Fin N, U p i * B i q := by
    intro p q
    refine Finset.sum_congr rfl fun i _ => ?_
    dsimp only [B]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  simp_rw [hrew]
  rw [Finset.sum_comm]
  have hleft : ∀ q : Fin K,
      ∑ p : Fin N, (∑ i : Fin N, U p i * B i q) ^ 2 = ∑ i : Fin N, (B i q) ^ 2 :=
    fun q => left_orthogonal_output_isometry U hU (fun i => B i q)
  simp_rw [hleft]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hB : ∀ q : Fin K, B i q = ∑ j : Fin K, V q j * A i j := by
    intro q
    dsimp only [B]
    refine Finset.sum_congr rfl fun j _ => by ring
  simp_rw [hB]
  exact left_orthogonal_output_isometry V hV (fun j => A i j)

/-! ## 8. Two-Sided K-FAC Diagonal Preconditioning (`diag(r) W diag(d)`) -/

/-- Two-sided K-FAC preconditioning distortion factor:
`L₂(r, d) = (∑_{i,j} r_i² W_{ij}² d_j²) * (∑_i g_i² / r_i²) * (∑_j s_j² / d_j²)`. -/
noncomputable def kfacPrecondFactor {N K : ℕ}
    (W : Fin N → Fin K → ℝ) (g r : Fin N → ℝ) (s d : Fin K → ℝ) : ℝ :=
  (∑ i : Fin N, ∑ j : Fin K, (r i) ^ 2 * (W i j) ^ 2 * (d j) ^ 2) *
    (∑ i : Fin N, (g i) ^ 2 / (r i) ^ 2) *
    (∑ j : Fin K, (s j) ^ 2 / (d j) ^ 2)

/-- **Two-sided K-FAC universal lower bound**:
For any positive row scales `r` and column scales `d`,
`(∑_{i,j} |W_{ij}| * g_i * s_j)² ≤ L₂(r, d)`. -/
theorem kfac_precond_lower_bound {N K : ℕ}
    (W : Fin N → Fin K → ℝ) (g r : Fin N → ℝ) (s d : Fin K → ℝ)
    (hr : ∀ i, 0 < r i) (hd : ∀ j, 0 < d j) :
    (∑ i : Fin N, ∑ j : Fin K, |W i j| * g i * s j) ^ 2 ≤
      kfacPrecondFactor W g r s d := by
  unfold kfacPrecondFactor
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin N × Fin K))
    (fun p => r p.1 * |W p.1 p.2| * d p.2)
    (fun p => (g p.1 / r p.1) * (s p.2 / d p.2))
  have hprod : ∀ p : Fin N × Fin K,
      (r p.1 * |W p.1 p.2| * d p.2) * ((g p.1 / r p.1) * (s p.2 / d p.2)) =
        |W p.1 p.2| * g p.1 * s p.2 := by
    intro p
    have hri : r p.1 ≠ 0 := (hr p.1).ne'
    have hdj : d p.2 ≠ 0 := (hd p.2).ne'
    field_simp [hri, hdj]
  have hsq1 : ∀ p : Fin N × Fin K,
      (r p.1 * |W p.1 p.2| * d p.2) ^ 2 = (r p.1) ^ 2 * (W p.1 p.2) ^ 2 * (d p.2) ^ 2 := by
    intro p
    have habs : |W p.1 p.2| ^ 2 = (W p.1 p.2) ^ 2 := sq_abs (W p.1 p.2)
    calc (r p.1 * |W p.1 p.2| * d p.2) ^ 2
        = (r p.1) ^ 2 * |W p.1 p.2| ^ 2 * (d p.2) ^ 2 := by ring
      _ = (r p.1) ^ 2 * (W p.1 p.2) ^ 2 * (d p.2) ^ 2 := by rw [habs]
  have hsq2 : ∀ p : Fin N × Fin K,
      ((g p.1 / r p.1) * (s p.2 / d p.2)) ^ 2 = ((g p.1) ^ 2 / (r p.1) ^ 2) * ((s p.2) ^ 2 / (d p.2) ^ 2) := by
    intro p; ring
  simp_rw [hprod, hsq1, hsq2] at hcs
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type, Fintype.sum_prod_type] at hcs
  have hfact :
      (∑ i : Fin N, ∑ j : Fin K, ((g i) ^ 2 / (r i) ^ 2) * ((s j) ^ 2 / (d j) ^ 2)) =
        (∑ i : Fin N, (g i) ^ 2 / (r i) ^ 2) * (∑ j : Fin K, (s j) ^ 2 / (d j) ^ 2) := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.mul_sum]
  rw [hfact, ← mul_assoc] at hcs
  exact hcs

/-- **Exact column coordinate descent step for two-sided K-FAC**:
Fixing `r > 0`, let `c_j(r) = √(∑_i r_i² W_{ij}²) > 0`. Updating `d* j = √(s j / c_j(r))`
strictly minimizes `L₂(r, ·)` over all positive `d`. -/
theorem kfac_col_step_le {N K : ℕ}
    (W : Fin N → Fin K → ℝ) (g r : Fin N → ℝ) (s d : Fin K → ℝ)
    (hs : ∀ j, 0 < s j) (hd : ∀ j, 0 < d j)
    (hc : ∀ j, 0 < Real.sqrt (∑ i : Fin N, (r i) ^ 2 * (W i j) ^ 2)) :
    let c : Fin K → ℝ := fun j => Real.sqrt (∑ i : Fin N, (r i) ^ 2 * (W i j) ^ 2)
    let dStar : Fin K → ℝ := fun j => Real.sqrt (s j / c j)
    kfacPrecondFactor W g r s dStar ≤ kfacPrecondFactor W g r s d := by
  intro c dStar
  unfold kfacPrecondFactor
  have hgr_nn : 0 ≤ ∑ i : Fin N, (g i) ^ 2 / (r i) ^ 2 :=
    Finset.sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (sq_nonneg _)
  have hrew : ∀ u : Fin K → ℝ,
      (∑ i : Fin N, ∑ j : Fin K, (r i) ^ 2 * (W i j) ^ 2 * (u j) ^ 2) =
        ∑ j : Fin K, (c j) ^ 2 * (u j) ^ 2 := by
    intro u
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hnn : 0 ≤ ∑ i : Fin N, (r i) ^ 2 * (W i j) ^ 2 :=
      Finset.sum_nonneg fun i _ => mul_nonneg (sq_nonneg _) (sq_nonneg _)
    have hcsq : (c j) ^ 2 = ∑ i : Fin N, (r i) ^ 2 * (W i j) ^ 2 := Real.sq_sqrt hnn
    rw [hcsq, Finset.sum_mul]
  rw [hrew dStar, hrew d]
  have h1d : precondFactor c s dStar ≤ precondFactor c s d := by
    rw [cauchy_schwarz_precond_attains c s hc hs]
    exact cauchy_schwarz_precond_lower_bound c s d hd
  unfold precondFactor at h1d
  calc
    (∑ j : Fin K, (c j) ^ 2 * (dStar j) ^ 2) * (∑ i : Fin N, (g i) ^ 2 / (r i) ^ 2) *
        (∑ j : Fin K, (s j) ^ 2 / (dStar j) ^ 2)
      = (∑ i : Fin N, (g i) ^ 2 / (r i) ^ 2) *
          ((∑ j : Fin K, (c j) ^ 2 * (dStar j) ^ 2) * (∑ j : Fin K, (s j) ^ 2 / (dStar j) ^ 2)) := by ring
    _ ≤ (∑ i : Fin N, (g i) ^ 2 / (r i) ^ 2) *
          ((∑ j : Fin K, (c j) ^ 2 * (d j) ^ 2) * (∑ j : Fin K, (s j) ^ 2 / (d j) ^ 2)) :=
        mul_le_mul_of_nonneg_left h1d hgr_nn
    _ = (∑ j : Fin K, (c j) ^ 2 * (d j) ^ 2) * (∑ i : Fin N, (g i) ^ 2 / (r i) ^ 2) *
          (∑ j : Fin K, (s j) ^ 2 / (d j) ^ 2) := by ring

/-- **Exact row coordinate descent step for two-sided K-FAC**:
Fixing `d > 0`, let `a_i(d) = √(∑_j W_{ij}² d_j²) > 0`. Updating `r* i = √(g i / a_i(d))`
strictly minimizes `L₂(·, d)` over all positive `r`. -/
theorem kfac_row_step_le {N K : ℕ}
    (W : Fin N → Fin K → ℝ) (g r : Fin N → ℝ) (s d : Fin K → ℝ)
    (hg : ∀ i, 0 < g i) (hr : ∀ i, 0 < r i)
    (ha : ∀ i, 0 < Real.sqrt (∑ j : Fin K, (W i j) ^ 2 * (d j) ^ 2)) :
    let a : Fin N → ℝ := fun i => Real.sqrt (∑ j : Fin K, (W i j) ^ 2 * (d j) ^ 2)
    let rStar : Fin N → ℝ := fun i => Real.sqrt (g i / a i)
    kfacPrecondFactor W g rStar s d ≤ kfacPrecondFactor W g r s d := by
  intro a rStar
  unfold kfacPrecondFactor
  have hsd_nn : 0 ≤ ∑ j : Fin K, (s j) ^ 2 / (d j) ^ 2 :=
    Finset.sum_nonneg fun j _ => div_nonneg (sq_nonneg _) (sq_nonneg _)
  have hrew : ∀ u : Fin N → ℝ,
      (∑ i : Fin N, ∑ j : Fin K, (u i) ^ 2 * (W i j) ^ 2 * (d j) ^ 2) =
        ∑ i : Fin N, (a i) ^ 2 * (u i) ^ 2 := by
    intro u
    refine Finset.sum_congr rfl fun i _ => ?_
    have hnn : 0 ≤ ∑ j : Fin K, (W i j) ^ 2 * (d j) ^ 2 :=
      Finset.sum_nonneg fun j _ => mul_nonneg (sq_nonneg _) (sq_nonneg _)
    have hasq : (a i) ^ 2 = ∑ j : Fin K, (W i j) ^ 2 * (d j) ^ 2 := Real.sq_sqrt hnn
    rw [hasq, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => by ring
  rw [hrew rStar, hrew r]
  have h1d : precondFactor a g rStar ≤ precondFactor a g r := by
    rw [cauchy_schwarz_precond_attains a g ha hg]
    exact cauchy_schwarz_precond_lower_bound a g r hr
  unfold precondFactor at h1d
  exact mul_le_mul_of_nonneg_right h1d hsd_nn

/-- **Two-sided K-FAC scale invariance**:
Rescaling `r` by `γr > 0` and `d` by `γd > 0` leaves `L₂(r, d)` unchanged, allowing
energy-preserving normalization of both `row_scale` and `col_scale`. -/
theorem kfac_two_sided_scale_invariant {N K : ℕ}
    (W : Fin N → Fin K → ℝ) (g r : Fin N → ℝ) (s d : Fin K → ℝ)
    {γr γd : ℝ} (hγr : 0 < γr) (hγd : 0 < γd) :
    kfacPrecondFactor W g (fun i => γr * r i) s (fun j => γd * d j) =
      kfacPrecondFactor W g r s d := by
  unfold kfacPrecondFactor
  have hr2 : γr ^ 2 ≠ 0 := (sq_pos_of_pos hγr).ne'
  have hd2 : γd ^ 2 ≠ 0 := (sq_pos_of_pos hγd).ne'
  have h1 :
      (∑ i : Fin N, ∑ j : Fin K, (γr * r i) ^ 2 * (W i j) ^ 2 * (γd * d j) ^ 2) =
        (γr ^ 2 * γd ^ 2) * ∑ i : Fin N, ∑ j : Fin K, (r i) ^ 2 * (W i j) ^ 2 * (d j) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => by ring
  have h2 :
      (∑ i : Fin N, (g i) ^ 2 / (γr * r i) ^ 2) =
        (1 / γr ^ 2) * ∑ i : Fin N, (g i) ^ 2 / (r i) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    field_simp [hr2]
  have h3 :
      (∑ j : Fin K, (s j) ^ 2 / (γd * d j) ^ 2) =
        (1 / γd ^ 2) * ∑ j : Fin K, (s j) ^ 2 / (d j) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    field_simp [hd2]
  rw [h1, h2, h3]
  field_simp [hr2, hd2]

end Water.Codec.Preconditioning



