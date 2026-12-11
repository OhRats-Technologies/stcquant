/-
  OPQ/PlatonicLimits.lean

  Formal Lean 4 verification of the Platonic information-theoretic limits across
  all 6 Rate-Distortion-Complexity (R-D-C) axes of OPQuant:

    - Axis 1 (Transform Incoherence): Unitary lower bound max_{i,j} |H_{ij}| >= 1/sqrt(D),
              proving FWHT-256 saturates the exact global incoherence optimum (0.00 dB gap).
    - Axis 2 (Integer Ridge Rounding): Snapping continuous (bK*, bV*) to integers (|eta| <= 1/2)
              incurs at most a 5/4 = 1.25x (0.97 dB) factor above the continuous Pareto ridge.
    - Axes 4 & 5 (Space-Filling & Entropy/Shaping): Exact Panter-Dite factorization
              sqrt(3)*pi/2 = (pi*e/6) * (3*sqrt(3)/e) with concrete numerical certificates,
              plus the exact 2-bit Shannon gap bound (< 1.88x).
    - Axis 6 (M-Dimensional Heterogeneous Reverse Water-Filling): Generalized KKT interior
              minimum over M storage units (layers, heads, tokens, K/V), proving the exact
              GM(gamma)/AM(gamma) gain over uniform quantization, with strict inequality
              whenever sensitivities are non-uniform.
-/
import Mathlib

namespace OPQ.PlatonicLimits

open Finset Real Matrix

private lemma prod_rpow_eq {ι : Type*} (s : Finset ι) (f : ι → ℝ) (p : ℝ)
    (hf : ∀ i ∈ s, 0 ≤ f i) :
    (∏ i ∈ s, f i) ^ p = ∏ i ∈ s, (f i) ^ p := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.prod_insert ha]
    have ha_nn : 0 ≤ f a := hf a (Finset.mem_insert_self a s)
    have hs_nn : 0 ≤ ∏ i ∈ s, f i :=
      Finset.prod_nonneg (fun i hi => hf i (Finset.mem_insert_of_mem hi))
    rw [Real.mul_rpow ha_nn hs_nn, ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))]

/-! ### 1. Axis 1 Platonic Limit: Unitary Incoherence Lower Bound -/

/-- **Unitary Incoherence Lower Bound**:
Every orthogonal `D × D` matrix (`Hᵀ * H = 1`, `D > 0`) has at least one entry with magnitude
`≥ 1 / √D`. Consequently, normalized Sylvester-Hadamard matrices (`|H_{ij}| = 1 / √D`)
saturate the exact global minimum incoherence (`0.00 dB` gap to the Platonic limit). -/
theorem orthogonal_incoherence_lower_bound {D : ℕ} (hD : 0 < D)
    (H : Matrix (Fin D) (Fin D) ℝ) (hH : Hᵀ * H = 1)
    (M : ℝ) (hM : ∀ i j : Fin D, |H i j| ≤ M) :
    1 / Real.sqrt (D : ℝ) ≤ M := by
  have hD_pos : (0 : ℝ) < (D : ℝ) := Nat.cast_pos.mpr hD
  let j0 : Fin D := ⟨0, hD⟩
  have hM_nonneg : 0 ≤ M := le_trans (abs_nonneg (H j0 j0)) (hM j0 j0)
  have hcol : ∑ i : Fin D, (H i j0) ^ 2 = 1 := by
    have h1 := congr_fun (congr_fun hH j0) j0
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq] at h1
    calc ∑ i : Fin D, (H i j0) ^ 2
        = ∑ i : Fin D, H i j0 * H i j0 := by
          apply Finset.sum_congr rfl; intro i _; ring
      _ = 1 := h1
  have hsum_le : ∑ i : Fin D, (H i j0) ^ 2 ≤ (D : ℝ) * M ^ 2 := by
    calc ∑ i : Fin D, (H i j0) ^ 2
        = ∑ i : Fin D, |H i j0| ^ 2 := by
          apply Finset.sum_congr rfl; intro i _; exact (sq_abs _).symm
      _ ≤ ∑ _i : Fin D, M ^ 2 := by
          apply Finset.sum_le_sum; intro i _
          exact pow_le_pow_left₀ (abs_nonneg _) (hM i j0) 2
      _ = (D : ℝ) * M ^ 2 := by simp
  have h1_le : 1 ≤ (D : ℝ) * M ^ 2 := by linarith
  have hsq_le : (1 / Real.sqrt (D : ℝ)) ^ 2 ≤ M ^ 2 := by
    rw [div_pow, one_pow, Real.sq_sqrt (le_of_lt hD_pos), div_le_iff₀ hD_pos]
    linarith
  have hsqrt_pos : 0 < Real.sqrt (D : ℝ) := Real.sqrt_pos.mpr hD_pos
  have hinv_pos : 0 < 1 / Real.sqrt (D : ℝ) := div_pos one_pos hsqrt_pos
  nlinarith

/-- Existential form: every orthogonal `D × D` matrix (`D > 0`) contains an entry `|H i j| ≥ 1 / √D`. -/
theorem orthogonal_incoherence_exists {D : ℕ} (hD : 0 < D)
    (H : Matrix (Fin D) (Fin D) ℝ) (hH : Hᵀ * H = 1) :
    ∃ i j : Fin D, 1 / Real.sqrt (D : ℝ) ≤ |H i j| := by
  by_contra h
  push Not at h
  have hD_pos : (0 : ℝ) < (D : ℝ) := Nat.cast_pos.mpr hD
  let j0 : Fin D := ⟨0, hD⟩
  have hcol : ∑ i : Fin D, (H i j0) ^ 2 = 1 := by
    have h1 := congr_fun (congr_fun hH j0) j0
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq] at h1
    calc ∑ i : Fin D, (H i j0) ^ 2
        = ∑ i : Fin D, H i j0 * H i j0 := by
          apply Finset.sum_congr rfl; intro i _; ring
      _ = 1 := h1
  have hsum_lt : ∑ i : Fin D, (H i j0) ^ 2 < ∑ _i : Fin D, (1 / Real.sqrt (D : ℝ)) ^ 2 := by
    apply Finset.sum_lt_sum_of_nonempty (Finset.univ_nonempty_iff.mpr ⟨j0⟩)
    intro i _
    rw [← sq_abs]
    exact pow_lt_pow_left₀ (h i j0) (abs_nonneg _) (by norm_num)
  have hrhs : ∑ _i : Fin D, (1 / Real.sqrt (D : ℝ)) ^ 2 = 1 := by
    simp [Real.sq_sqrt (le_of_lt hD_pos), ne_of_gt hD_pos]
  linarith

/-! ### 2. Axis 2 Integer-Rounding Worst-Case Bound -/

/-- **Integer Ridge Rounding Bound**:
Snapping the continuous optimal asymmetric split `(bK*, bV*)` to the nearest integer bit-widths
(`|η| ≤ 1/2`) increases distortion by at most the exact factor `5/4 = 1.25x` (`≤ 0.97 dB`). -/
theorem integer_ridge_rounding_penalty_bound (η : ℝ) (hη : |η| ≤ 1 / 2) :
    ((4 : ℝ) ^ (-η) + (4 : ℝ) ^ η) / 2 ≤ 5 / 4 := by
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have hlo : -(1 / 2 : ℝ) ≤ η := (abs_le.mp hη).1
  have hhi : η ≤ (1 / 2 : ℝ) := (abs_le.mp hη).2
  have ht_pos : 0 < (4 : ℝ) ^ η := Real.rpow_pos_of_pos h4pos η
  have h4_half : (4 : ℝ) ^ (1 / 2 : ℝ) = 2 := by
    rw [← Real.sqrt_eq_rpow]
    norm_num
  have h4_nhalf : (4 : ℝ) ^ (-(1 / 2 : ℝ)) = 1 / 2 := by
    rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4), h4_half]
    norm_num
  have ht_le : (4 : ℝ) ^ η ≤ 2 := by
    calc (4 : ℝ) ^ η ≤ (4 : ℝ) ^ (1 / 2 : ℝ) :=
          Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 4) hhi
      _ = 2 := h4_half
  have ht_ge : (1 / 2 : ℝ) ≤ (4 : ℝ) ^ η := by
    calc (1 / 2 : ℝ) = (4 : ℝ) ^ (-(1 / 2 : ℝ)) := h4_nhalf.symm
      _ ≤ (4 : ℝ) ^ η :=
          Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 4) hlo
  have hinv : (4 : ℝ) ^ (-η) = ((4 : ℝ) ^ η)⁻¹ := Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4) η
  rw [hinv]
  have hquad : 0 ≤ (2 - (4 : ℝ) ^ η) * ((4 : ℝ) ^ η - 1 / 2) :=
    mul_nonneg (by linarith) (by linarith)
  have hmul : 1 + (4 : ℝ) ^ η * (4 : ℝ) ^ η ≤ (5 / 2 : ℝ) * (4 : ℝ) ^ η := by nlinarith
  have hne : (4 : ℝ) ^ η ≠ 0 := ne_of_gt ht_pos
  have hdiv : (1 + (4 : ℝ) ^ η * (4 : ℝ) ^ η) / (2 * (4 : ℝ) ^ η) ≤
      ((5 / 2 : ℝ) * (4 : ℝ) ^ η) / (2 * (4 : ℝ) ^ η) :=
    div_le_div_of_nonneg_right hmul (by positivity)
  have hlhs : ((4 : ℝ) ^ η)⁻¹ / 2 + (4 : ℝ) ^ η / 2 =
      (1 + (4 : ℝ) ^ η * (4 : ℝ) ^ η) / (2 * (4 : ℝ) ^ η) := by
    field_simp
  have hrhs : ((5 / 2 : ℝ) * (4 : ℝ) ^ η) / (2 * (4 : ℝ) ^ η) = 5 / 4 := by
    field_simp
    ring
  linarith

/-! ### 3. Axes 4 & 5 Platonic Gap: Panter-Dite Space-Filling × Shaping Factorization -/

/-- **Exact Space-Filling × Shaping Factorization of Fixed-Rate Scalar Quantization**:
The asymptotic gap `√3 * π / 2` (`4.35 dB`) between fixed-rate 1D Gaussian Lloyd-Max and
Shannon's lower bound `4^(-b)` factors identically into:
  - Axis 4 (Lattice Space-Filling, `m = 1` vs. `m → ∞`): `π * e / 6 ∈ (1.42, 1.43)` (`1.53 dB`)
  - Axis 5 (Entropy / Shaping, fixed-rate vs. ECSQ):     `3 * √3 / e ∈ (1.90, 1.92)` (`2.81 dB`)
Plus the concrete `b = 2` certificate showing the combined 2-bit gap is `< 1.88x` (`2.74 dB`). -/
theorem panter_dite_factorization_and_bounds :
    let C_total : ℝ := Real.sqrt 3 * Real.pi / 2
    let C_space : ℝ := Real.pi * Real.exp 1 / 6
    let C_shape : ℝ := 3 * Real.sqrt 3 / Real.exp 1
    C_total = C_space * C_shape ∧
    (142 / 100 : ℝ) < C_space ∧ C_space < (143 / 100 : ℝ) ∧
    (190 / 100 : ℝ) < C_shape ∧ C_shape < (192 / 100 : ℝ) ∧
    (271 / 100 : ℝ) < C_total ∧ C_total < (273 / 100 : ℝ) ∧
    (11748 / 100000 : ℝ) / ((4 : ℝ) ^ (-(2 : ℝ))) < (188 / 100 : ℝ) := by
  intro C_total C_space C_shape
  have he_pos : 0 < Real.exp 1 := Real.exp_pos 1
  have he_ne : Real.exp 1 ≠ 0 := ne_of_gt he_pos
  have hpi_gt : (3.1415 : ℝ) < Real.pi := Real.pi_gt_d4
  have hpi_lt : Real.pi < (3.1416 : ℝ) := Real.pi_lt_d4
  have he_gt : (2.7182818283 : ℝ) < Real.exp 1 := Real.exp_one_gt_d9
  have he_lt : Real.exp 1 < (2.7182818286 : ℝ) := Real.exp_one_lt_d9
  have hsq3_pos : 0 < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
  have hsq3_sq : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hsq3_gt : (1.732 : ℝ) < Real.sqrt 3 := by nlinarith
  have hsq3_lt : Real.sqrt 3 < (1.733 : ℝ) := by nlinarith
  have hfact : C_total = C_space * C_shape := by
    dsimp only [C_total, C_space, C_shape]
    field_simp
    ring
  have hsp_lo : (142 / 100 : ℝ) < C_space := by dsimp only [C_space]; nlinarith
  have hsp_hi : C_space < (143 / 100 : ℝ) := by dsimp only [C_space]; nlinarith
  have hsh_lo : (190 / 100 : ℝ) < C_shape := by
    dsimp only [C_shape]; rw [lt_div_iff₀ he_pos]; nlinarith
  have hsh_hi : C_shape < (192 / 100 : ℝ) := by
    dsimp only [C_shape]; rw [div_lt_iff₀ he_pos]; nlinarith
  have htot_lo : (271 / 100 : ℝ) < C_total := by dsimp only [C_total]; nlinarith
  have htot_hi : C_total < (273 / 100 : ℝ) := by dsimp only [C_total]; nlinarith
  have h2bit : (11748 / 100000 : ℝ) / ((4 : ℝ) ^ (-(2 : ℝ))) < (188 / 100 : ℝ) := by
    have h4m2 : (4 : ℝ) ^ (-(2 : ℝ)) = 1 / 16 := by
      rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4)]
      norm_num
    rw [h4m2]
    norm_num
  exact ⟨hfact, hsp_lo, hsp_hi, hsh_lo, hsh_hi, htot_lo, htot_hi, h2bit⟩

/-! ### 4. Axis 6 Platonic Limit: M-Dimensional Heterogeneous Reverse Water-Filling -/

/-- Total coupled distortion across `M` storage units (layers, heads, tokens, K/V) with
sensitivities `γ u > 0` and bit allocations `b u`. -/
noncomputable def multiDistortion {M : ℕ} (γ b : Fin M → ℝ) : ℝ :=
  ∑ u : Fin M, γ u * (4 : ℝ) ^ (-b u)

/-- Geometric mean `(∏ u, γ u) ^ (1 / M)`. -/
noncomputable def geomMean {M : ℕ} (γ : Fin M → ℝ) : ℝ :=
  (∏ u : Fin M, γ u) ^ ((1 : ℝ) / (M : ℝ))

/-- Arithmetic mean `(∑ u, γ u) / M`. -/
noncomputable def arithMean {M : ℕ} (γ : Fin M → ℝ) : ℝ :=
  (∑ u : Fin M, γ u) / (M : ℝ)

lemma geomMean_pos {M : ℕ} (_hM : 0 < M) (γ : Fin M → ℝ) (hγ : ∀ u, 0 < γ u) :
    0 < geomMean γ := by
  unfold geomMean
  have hprod : 0 < ∏ u : Fin M, γ u := Finset.prod_pos (fun u _ => hγ u)
  exact Real.rpow_pos_of_pos hprod _

lemma arithMean_pos {M : ℕ} (hM : 0 < M) (γ : Fin M → ℝ) (hγ : ∀ u, 0 < γ u) :
    0 < arithMean γ := by
  unfold arithMean
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hne : (Finset.univ : Finset (Fin M)).Nonempty :=
    Finset.univ_nonempty_iff.mpr ⟨⟨0, hM⟩⟩
  have hsum : 0 < ∑ u : Fin M, γ u := Finset.sum_pos (fun u _ => hγ u) hne
  exact div_pos hsum hM_pos

/-- **M-Dimensional Reverse Water-Filling Lower Bound (Axis 6 Platonic Limit)**:
For any `M > 0` storage units with sensitivities `γ u > 0` and any allocation `b` with
average bit-width `(∑ u, b u) / M = b_bar`, total distortion is lower-bounded by
`M * GM(γ) * 4^(-b_bar)`. -/
theorem multidim_waterfilling_lower_bound {M : ℕ} (hM : 0 < M)
    (γ b : Fin M → ℝ) (b_bar : ℝ)
    (hγ : ∀ u, 0 < γ u)
    (havg : (∑ u : Fin M, b u) / (M : ℝ) = b_bar) :
    (M : ℝ) * geomMean γ * (4 : ℝ) ^ (-b_bar) ≤ multiDistortion γ b := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hM_ne : (M : ℝ) ≠ 0 := ne_of_gt hM_pos
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have hsum_b : ∑ u : Fin M, b u = (M : ℝ) * b_bar := by
    rwa [div_eq_iff hM_ne, mul_comm] at havg
  have hw_nn : ∀ u ∈ (Finset.univ : Finset (Fin M)), (0 : ℝ) ≤ 1 / (M : ℝ) :=
    fun _ _ => by positivity
  have hw_sum : ∑ _u ∈ (Finset.univ : Finset (Fin M)), (1 : ℝ) / (M : ℝ) = 1 := by
    simp [hM_ne]
  have hz_nn : ∀ u ∈ (Finset.univ : Finset (Fin M)), (0 : ℝ) ≤ γ u * (4 : ℝ) ^ (-b u) :=
    fun u _ => le_of_lt (mul_pos (hγ u) (Real.rpow_pos_of_pos h4pos _))
  have hamgm := Real.geom_mean_le_arith_mean_weighted Finset.univ
    (fun _ => (1 : ℝ) / (M : ℝ)) (fun u => γ u * (4 : ℝ) ^ (-b u)) hw_nn hw_sum hz_nn
  have hlhs : ∏ u : Fin M, (γ u * (4 : ℝ) ^ (-b u)) ^ ((1 : ℝ) / (M : ℝ)) =
      geomMean γ * (4 : ℝ) ^ (-b_bar) := by
    have hsplit : ∀ u : Fin M,
        (γ u * (4 : ℝ) ^ (-b u)) ^ ((1 : ℝ) / (M : ℝ)) =
        (γ u) ^ ((1 : ℝ) / (M : ℝ)) * ((4 : ℝ) ^ (-b u)) ^ ((1 : ℝ) / (M : ℝ)) := by
      intro u
      exact Real.mul_rpow (le_of_lt (hγ u)) (le_of_lt (Real.rpow_pos_of_pos h4pos _))
    simp_rw [hsplit, Finset.prod_mul_distrib]
    congr 1
    · unfold geomMean
      exact (prod_rpow_eq Finset.univ γ ((1 : ℝ) / (M : ℝ)) (fun u _ => le_of_lt (hγ u))).symm
    · have hpow : ∀ u : Fin M,
          ((4 : ℝ) ^ (-b u)) ^ ((1 : ℝ) / (M : ℝ)) = (4 : ℝ) ^ (-b u / (M : ℝ)) := by
        intro u
        rw [← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 4)]
        congr 1; ring
      simp_rw [hpow, ← Real.rpow_sum_of_pos h4pos]
      congr 1
      rw [← Finset.sum_div, Finset.sum_neg_distrib, hsum_b]
      field_simp
  have hrhs : ∑ u : Fin M, (1 : ℝ) / (M : ℝ) * (γ u * (4 : ℝ) ^ (-b u)) =
      multiDistortion γ b / (M : ℝ) := by
    unfold multiDistortion
    rw [← Finset.mul_sum]
    ring
  rw [hlhs, hrhs] at hamgm
  have hmul := mul_le_mul_of_nonneg_left hamgm (le_of_lt hM_pos)
  have hcancel : (M : ℝ) * (multiDistortion γ b / (M : ℝ)) = multiDistortion γ b := by
    field_simp
  linarith

/-- **M-Dimensional Reverse Water-Filling Achieves Exact Platonic Minimum**:
Setting `b* u = b_bar + (1/2) * log₂(γ u / GM(γ))` preserves the exact average budget `b_bar`
and attains `multiDistortion γ b* = M * GM(γ) * 4^(-b_bar)`. -/
theorem multidim_waterfilling_attains_minimum {M : ℕ} (hM : 0 < M)
    (γ : Fin M → ℝ) (b_bar : ℝ) (hγ : ∀ u, 0 < γ u) :
    let b_star : Fin M → ℝ := fun u => b_bar + (1 / 2 : ℝ) * Real.logb 2 (γ u / geomMean γ)
    (∑ u : Fin M, b_star u) / (M : ℝ) = b_bar ∧
    multiDistortion γ b_star = (M : ℝ) * geomMean γ * (4 : ℝ) ^ (-b_bar) := by
  intro b_star
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hM_ne : (M : ℝ) ≠ 0 := ne_of_gt hM_pos
  have hgm_pos : 0 < geomMean γ := geomMean_pos hM γ hγ
  have hgm_ne : geomMean γ ≠ 0 := ne_of_gt hgm_pos
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have h2ne1 : (2 : ℝ) ≠ 1 := by norm_num
  constructor
  · have hsum_log : ∑ u : Fin M, Real.logb 2 (γ u / geomMean γ) = 0 := by
      have hprod_log : Real.logb 2 (∏ u : Fin M, (γ u / geomMean γ)) =
          ∑ u : Fin M, Real.logb 2 (γ u / geomMean γ) := by
        unfold Real.logb
        rw [Real.log_prod (fun u _ => ne_of_gt (div_pos (hγ u) hgm_pos)), Finset.sum_div]
      rw [← hprod_log]
      have hprod_eq_one : ∏ u : Fin M, (γ u / geomMean γ) = 1 := by
        rw [Finset.prod_div_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
        unfold geomMean
        have hprod_pos : 0 < ∏ u : Fin M, γ u := Finset.prod_pos (fun u _ => hγ u)
        rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt hprod_pos)]
        have hexp : (1 : ℝ) / (M : ℝ) * (M : ℝ) = 1 := by field_simp
        rw [hexp, Real.rpow_one, div_self (ne_of_gt hprod_pos)]
      rw [hprod_eq_one, Real.logb_one]
    have hsum : ∑ u : Fin M, b_star u = (M : ℝ) * b_bar := by
      dsimp only [b_star]
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, hsum_log, mul_zero, add_zero,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hsum]
    field_simp
  · unfold multiDistortion
    have hterm : ∀ u : Fin M, γ u * (4 : ℝ) ^ (-b_star u) = geomMean γ * (4 : ℝ) ^ (-b_bar) := by
      intro u
      dsimp only [b_star]
      have hratio_pos : 0 < γ u / geomMean γ := div_pos (hγ u) hgm_pos
      have hexp_split : -(b_bar + (1 / 2 : ℝ) * Real.logb 2 (γ u / geomMean γ)) =
          -b_bar + (-((1 / 2 : ℝ) * Real.logb 2 (γ u / geomMean γ))) := by ring
      have h4log : (4 : ℝ) ^ ((1 / 2 : ℝ) * Real.logb 2 (γ u / geomMean γ)) = γ u / geomMean γ := by
        have h4eq : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
        rw [h4eq, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
        have h2mul : (2 : ℝ) * ((1 / 2 : ℝ) * Real.logb 2 (γ u / geomMean γ)) =
            Real.logb 2 (γ u / geomMean γ) := by ring
        rw [h2mul, Real.rpow_logb h2pos h2ne1 hratio_pos]
      have h4neg : (4 : ℝ) ^ (-((1 / 2 : ℝ) * Real.logb 2 (γ u / geomMean γ))) =
          (γ u / geomMean γ)⁻¹ := by
        rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4), h4log]
      rw [hexp_split, Real.rpow_add h4pos, h4neg]
      have hγ_ne : γ u ≠ 0 := ne_of_gt (hγ u)
      field_simp
    simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring

/-- **Exact GM/AM Gain Over Uniform Quantization Across M Units**:
Optimal heterogeneous allocation strictly reduces distortion over uniform quantization
(`b u = b_bar`) by the exact ratio `GM(γ) / AM(γ) ≤ 1`, with strict `< 1` whenever any two
units have distinct sensitivities `γ u ≠ γ v`. -/
theorem multidim_waterfilling_gm_am_ratio {M : ℕ} (hM : 0 < M)
    (γ : Fin M → ℝ) (b_bar : ℝ) (hγ : ∀ u, 0 < γ u) :
    let b_star : Fin M → ℝ := fun u => b_bar + (1 / 2 : ℝ) * Real.logb 2 (γ u / geomMean γ)
    let b_unif : Fin M → ℝ := fun _ => b_bar
    multiDistortion γ b_star = (geomMean γ / arithMean γ) * multiDistortion γ b_unif ∧
    geomMean γ / arithMean γ ≤ 1 ∧
    ((∃ u v : Fin M, γ u ≠ γ v) → geomMean γ / arithMean γ < 1) := by
  intro b_star b_unif
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hM_ne : (M : ℝ) ≠ 0 := ne_of_gt hM_pos
  have ham_pos : 0 < arithMean γ := arithMean_pos hM γ hγ
  have ham_ne : arithMean γ ≠ 0 := ne_of_gt ham_pos
  have hopt := (multidim_waterfilling_attains_minimum hM γ b_bar hγ).2
  have hunif : multiDistortion γ b_unif = (M : ℝ) * arithMean γ * (4 : ℝ) ^ (-b_bar) := by
    unfold multiDistortion arithMean b_unif
    rw [← Finset.sum_mul]
    field_simp
  have hw_nn : ∀ u ∈ (Finset.univ : Finset (Fin M)), (0 : ℝ) ≤ 1 / (M : ℝ) :=
    fun _ _ => by positivity
  have hw_sum : ∑ _u ∈ (Finset.univ : Finset (Fin M)), (1 : ℝ) / (M : ℝ) = 1 := by
    simp [hM_ne]
  have hγ_nn : ∀ u ∈ (Finset.univ : Finset (Fin M)), 0 ≤ γ u := fun u _ => le_of_lt (hγ u)
  have hgm_eq : ∏ u : Fin M, (γ u) ^ ((1 : ℝ) / (M : ℝ)) = geomMean γ := by
    unfold geomMean
    exact (prod_rpow_eq Finset.univ γ ((1 : ℝ) / (M : ℝ)) (fun u _ => le_of_lt (hγ u))).symm
  have ham_eq : ∑ u : Fin M, (1 : ℝ) / (M : ℝ) * γ u = arithMean γ := by
    unfold arithMean
    rw [← Finset.mul_sum]
    ring
  have hgm_le_am : geomMean γ ≤ arithMean γ := by
    have h := Real.geom_mean_le_arith_mean_weighted Finset.univ
      (fun _ => (1 : ℝ) / (M : ℝ)) γ hw_nn hw_sum hγ_nn
    rwa [hgm_eq, ham_eq] at h
  refine ⟨?_, (div_le_one ham_pos).mpr hgm_le_am, ?_⟩
  · rw [hopt, hunif]
    field_simp
  · intro ⟨u, v, huv⟩
    rw [div_lt_one ham_pos]
    apply lt_of_le_of_ne hgm_le_am
    intro heq
    have hiff := Real.geom_mean_eq_arith_mean_weighted_iff_of_nonneg' Finset.univ
      (fun _ => (1 : ℝ) / (M : ℝ)) γ hw_nn hw_sum hγ_nn
    rw [hgm_eq, ham_eq] at hiff
    have hall := hiff.mp heq
    have hw_pos : (0 : ℝ) < 1 / (M : ℝ) := div_pos one_pos hM_pos
    have hu := hall u (Finset.mem_univ u) (ne_of_gt hw_pos)
    have hv := hall v (Finset.mem_univ v) (ne_of_gt hw_pos)
    exact huv (hu.trans hv.symm)

end OPQ.PlatonicLimits
