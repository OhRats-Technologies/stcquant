import STCQuant.F2BP.ParameterCollapse
import Mathlib

/-! # F2BP stagewise rate, re-isotropization and optimal stage allocation

This module formalizes the theory behind dynamic zero-calibration F2BP stage
allocation and fresh-rotation residual refinement:

1. **Non-geometric residual chains** (`residualEnergy`, `residualEnergy_eq_prod`):
   residual energy after `S` stages is `E0 * prod_k rho_k` for arbitrary stage
   contractions `rho_k`, not only a single constant `rho`.
2. **Additive stage rate loss** (`residualEnergy_stageCodeFactor`,
   `residualEnergy_ideal_wall`, `residualEnergy_with_rate_penalty`): writing
   `c_k = rho_k * 4^(b_k)` for the code factor at `b_k` bits/weight, the
   distortion is `E0 * (prod c_k) * 4^(-sum b_k)`. The equivalent rate penalty
   `sum log4 c_k` is additive across passes. Fresh residual re-isotropization
   keeps `c_k` constant; fixed-basis reuse lets `c_k` grow and creates the
   observed residual plateau.
3. **Per-stage orthogonal rotation** (`orthogonalStageEnergy_eq`,
   `orthogonalStageDot_exact`): a fresh orthogonal matrix per residual stage
   preserves exact residual energy and keeps lookup-free execution exact with a
   stage-specific rotated activation.
4. **Exact discrete stage allocation** (`weighted_stage_supporting_line_optimal`,
   `stage_gain_price_band_optimal`, `stage_gain_marginal_equalized_optimal`,
   `uniform_stage_allocation_optimal`): for measured stage curves and exact
   byte costs, a supporting Lagrangian line certifies global optimality; for
   equal stage costs and concave (antitone marginal) curves, marginal
   equalization is optimal; when all units have identical curves and equal
   sensitivity, uniform allocation is globally optimal. Together these separate
   the coding-geometry problem from the zero-calibration sensitivity problem.
-/

namespace STCQuant.F2BP.StageAllocation

open Finset
open Matrix
open scoped BigOperators

/-! ## 1. Arbitrary stagewise residual chains -/

/-- Residual energy after `S` residual stages, where stage `k` contracts the
remaining residual energy by `rho k`. -/
def residualEnergy (E0 : ℝ) (rho : ℕ → ℝ) : ℕ → ℝ
  | 0 => E0
  | s + 1 => rho s * residualEnergy E0 rho s

@[simp] theorem residualEnergy_zero (E0 : ℝ) (rho : ℕ → ℝ) :
    residualEnergy E0 rho 0 = E0 := rfl

@[simp] theorem residualEnergy_succ (E0 : ℝ) (rho : ℕ → ℝ) (s : ℕ) :
    residualEnergy E0 rho (s + 1) = rho s * residualEnergy E0 rho s := rfl

/-- **Exact non-geometric residual product**: arbitrary per-stage contractions
compose by multiplication. -/
theorem residualEnergy_eq_prod (E0 : ℝ) (rho : ℕ → ℝ) (S : ℕ) :
    residualEnergy E0 rho S = E0 * ∏ k ∈ Finset.range S, rho k := by
  induction S with
  | zero => simp [residualEnergy]
  | succ S ih =>
      rw [residualEnergy_succ, ih, Finset.prod_range_succ]
      ring

/-- Stage code factor `c_k = rho_k * 4^(b_k)` relative to the ideal Gaussian
rate-distortion factor `4^(-b_k)` at `b_k` bits per weight. -/
noncomputable def stageCodeFactor (rho b : ℝ) : ℝ :=
  rho * (4 : ℝ) ^ b

/-- **Stagewise code-factor formula**: total distortion is initial energy times
the product of stage code factors times the ideal wall at the total rate. -/
theorem residualEnergy_stageCodeFactor (E0 : ℝ) (rho b : ℕ → ℝ) (S : ℕ) :
    residualEnergy E0 rho S =
      E0 * (∏ k ∈ Finset.range S, stageCodeFactor (rho k) (b k)) *
        (4 : ℝ) ^ (-(∑ k ∈ Finset.range S, b k)) := by
  rw [residualEnergy_eq_prod]
  unfold stageCodeFactor
  rw [Finset.prod_mul_distrib]
  have hpow : (∏ k ∈ Finset.range S, (4 : ℝ) ^ b k) =
      (4 : ℝ) ^ (∑ k ∈ Finset.range S, b k) := by
    rw [← Real.rpow_sum_of_pos (by norm_num : (0 : ℝ) < 4)]
  rw [hpow]
  have hcancel : (4 : ℝ) ^ (∑ k ∈ Finset.range S, b k) *
      (4 : ℝ) ^ (-(∑ k ∈ Finset.range S, b k)) = 1 := by
    rw [← Real.rpow_add (by norm_num : (0 : ℝ) < 4)]
    rw [add_neg_cancel, Real.rpow_zero]
  calc
    E0 * (∏ k ∈ Finset.range S, rho k)
        = E0 * ((∏ k ∈ Finset.range S, rho k) * 1) := by ring
    _ = E0 * ((∏ k ∈ Finset.range S, rho k) *
          ((4 : ℝ) ^ (∑ k ∈ Finset.range S, b k) *
            (4 : ℝ) ^ (-(∑ k ∈ Finset.range S, b k)))) := by rw [hcancel]
    _ = E0 * ((∏ k ∈ Finset.range S, rho k) * (4 : ℝ) ^ (∑ k ∈ Finset.range S, b k)) *
        (4 : ℝ) ^ (-(∑ k ∈ Finset.range S, b k)) := by ring

/-- **Ideal successive refinement**: when every stage has code factor one
(`rho_k = 4^(-b_k)`), staged refinement attains the direct rate-distortion wall
at the summed rate with zero stage loss. -/
theorem residualEnergy_ideal_wall (E0 : ℝ) (rho b : ℕ → ℝ) (S : ℕ)
    (hrho : ∀ k ∈ Finset.range S, rho k = (4 : ℝ) ^ (-(b k))) :
    residualEnergy E0 rho S =
      E0 * (4 : ℝ) ^ (-(∑ k ∈ Finset.range S, b k)) := by
  rw [residualEnergy_eq_prod]
  have hprod : (∏ k ∈ Finset.range S, rho k) =
      (4 : ℝ) ^ (-(∑ k ∈ Finset.range S, b k)) := by
    calc
      (∏ k ∈ Finset.range S, rho k)
          = ∏ k ∈ Finset.range S, (4 : ℝ) ^ (-(b k)) := by
              exact Finset.prod_congr rfl hrho
      _ = (4 : ℝ) ^ (∑ k ∈ Finset.range S, -(b k)) := by
              rw [Real.rpow_sum_of_pos (by norm_num : (0 : ℝ) < 4)]
      _ = (4 : ℝ) ^ (-(∑ k ∈ Finset.range S, b k)) := by
              congr 1
              simp only [Finset.sum_neg_distrib]
  rw [hprod]

/-- **Additive code-factor rate penalty**: with positive stage code factors,
the same distortion is the ideal wall at the total rate minus the summed
per-stage penalties `log_4 c_k`. A constant suboptimal code factor pays a
linear penalty in the number of passes; a worsening fixed-basis factor pays an
increasing sequential penalty. -/
theorem residualEnergy_with_rate_penalty (E0 : ℝ) (rho b : ℕ → ℝ) (S : ℕ)
    (hpos : ∀ k ∈ Finset.range S, 0 < stageCodeFactor (rho k) (b k)) :
    residualEnergy E0 rho S =
      E0 * (4 : ℝ) ^ (-( (∑ k ∈ Finset.range S, b k) -
        ∑ k ∈ Finset.range S,
          Real.logb 4 (stageCodeFactor (rho k) (b k)) )) := by
  rw [residualEnergy_stageCodeFactor]
  have hprod : (∏ k ∈ Finset.range S, stageCodeFactor (rho k) (b k)) =
      (4 : ℝ) ^ (∑ k ∈ Finset.range S,
        Real.logb 4 (stageCodeFactor (rho k) (b k))) := by
    rw [Real.rpow_sum_of_pos (by norm_num : (0 : ℝ) < 4)]
    refine Finset.prod_congr rfl ?_
    intro k hk
    exact (Real.rpow_logb (by norm_num : (0 : ℝ) < 4)
      (by norm_num : (4 : ℝ) ≠ 1) (hpos k hk)).symm
  rw [hprod]
  have hexp : (∑ k ∈ Finset.range S,
        Real.logb 4 (stageCodeFactor (rho k) (b k))) +
      -(∑ k ∈ Finset.range S, b k) =
      -((∑ k ∈ Finset.range S, b k) -
        ∑ k ∈ Finset.range S,
          Real.logb 4 (stageCodeFactor (rho k) (b k))) := by
    ring
  calc
    E0 * (4 : ℝ) ^ (∑ k ∈ Finset.range S,
        Real.logb 4 (stageCodeFactor (rho k) (b k))) *
        (4 : ℝ) ^ (-(∑ k ∈ Finset.range S, b k))
        = E0 * ((4 : ℝ) ^ (∑ k ∈ Finset.range S,
            Real.logb 4 (stageCodeFactor (rho k) (b k))) *
              (4 : ℝ) ^ (-(∑ k ∈ Finset.range S, b k))) := by ring
    _ = E0 * (4 : ℝ) ^ (
        (∑ k ∈ Finset.range S,
          Real.logb 4 (stageCodeFactor (rho k) (b k))) +
        -(∑ k ∈ Finset.range S, b k)) := by
          rw [Real.rpow_add (by norm_num : (0 : ℝ) < 4)]
    _ = E0 * (4 : ℝ) ^ (-((∑ k ∈ Finset.range S, b k) -
        ∑ k ∈ Finset.range S,
          Real.logb 4 (stageCodeFactor (rho k) (b k)))) := by rw [hexp]

/-- **Linear rate penalty of a constant per-stage code factor**: when every
stage has the same code factor `c > 0`, the distortion equals the ideal wall at
total rate minus exactly `S * log_4 c` bits/weight. This is the exact additive
per-pass penalty of successive refinement with a non-ideal codebook. -/
theorem common_code_factor_rate_penalty (E0 : ℝ) (rho b : ℕ → ℝ) (S : ℕ)
    (c : ℝ) (hc : 0 < c)
    (hfactor : ∀ k ∈ Finset.range S, stageCodeFactor (rho k) (b k) = c) :
    residualEnergy E0 rho S =
      E0 * (4 : ℝ) ^ (-((∑ k ∈ Finset.range S, b k) -
        (S : ℝ) * Real.logb 4 c)) := by
  have hpos : ∀ k ∈ Finset.range S, 0 < stageCodeFactor (rho k) (b k) := by
    intro k hk
    rw [hfactor k hk]
    exact hc
  have hsum_log : (∑ k ∈ Finset.range S,
        Real.logb 4 (stageCodeFactor (rho k) (b k))) =
      (S : ℝ) * Real.logb 4 c := by
    rw [Finset.sum_congr rfl (fun k hk => by rw [hfactor k hk])]
    simp [Finset.sum_const, nsmul_eq_mul]
  rw [residualEnergy_with_rate_penalty E0 rho b S hpos, hsum_log]

/-- **Re-isotropization dominance**: at the same bits per weight, replacing a
worse per-stage code factor `c_same` by a better fresh-rotation factor
`c_fresh` strictly reduces total residual energy at every positive stage count. -/
theorem reisotropization_strictly_improves (E0 c_same c_fresh : ℝ)
    (b : ℕ → ℝ) (rho_same rho_fresh : ℕ → ℝ) (S : ℕ)
    (hE0 : 0 < E0) (hS : 0 < S)
    (_hc_same : 0 < c_same) (hc_fresh : 0 < c_fresh) (hlt : c_fresh < c_same)
    (h_same : ∀ k ∈ Finset.range S,
      stageCodeFactor (rho_same k) (b k) = c_same)
    (h_fresh : ∀ k ∈ Finset.range S,
      stageCodeFactor (rho_fresh k) (b k) = c_fresh) :
    residualEnergy E0 rho_fresh S < residualEnergy E0 rho_same S := by
  rw [residualEnergy_stageCodeFactor E0 rho_fresh b S,
    residualEnergy_stageCodeFactor E0 rho_same b S]
  have hprod_f : (∏ k ∈ Finset.range S, stageCodeFactor (rho_fresh k) (b k)) =
      c_fresh ^ S := by
    rw [Finset.prod_congr rfl h_fresh, Finset.prod_const, Finset.card_range]
  have hprod_s : (∏ k ∈ Finset.range S, stageCodeFactor (rho_same k) (b k)) =
      c_same ^ S := by
    rw [Finset.prod_congr rfl h_same, Finset.prod_const, Finset.card_range]
  rw [hprod_f, hprod_s]
  have hpow : c_fresh ^ S < c_same ^ S :=
    pow_lt_pow_left₀ hlt (le_of_lt hc_fresh) (Nat.pos_iff_ne_zero.mp hS)
  have hpos4 : 0 < (4 : ℝ) ^ (-(∑ k ∈ Finset.range S, b k)) :=
    Real.rpow_pos_of_pos (by norm_num : (0 : ℝ) < 4) _
  have h1 : E0 * c_fresh ^ S < E0 * c_same ^ S :=
    mul_lt_mul_of_pos_left hpow hE0
  exact mul_lt_mul_of_pos_right h1 hpos4

/-! ## 2. Per-stage orthogonal rotations -/

/-- Right-inverse consequence of a square orthogonal matrix. -/
lemma transpose_mul_eq_one_of_mul_transpose_eq_one {n : Type*}
    [Fintype n] [DecidableEq n] (Q : Matrix n n ℝ) (hQ : Qᵀ * Q = 1) :
    Q * Qᵀ = 1 := by
  exact mul_eq_one_comm.mpr hQ

/-- Orthogonal transformation preserves squared Euclidean norm. -/
lemma normSq_mulVec_orthogonal {n : Type*} [Fintype n] [DecidableEq n]
    (Q : Matrix n n ℝ) (hQ : Qᵀ * Q = 1) (x : n → ℝ) :
    dotProduct (Matrix.mulVec Q x) (Matrix.mulVec Q x) =
      dotProduct x x := by
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose,
    Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec]

/-- The inverse orthogonal transformation preserves squared Euclidean norm. -/
lemma normSq_mulVec_transpose_orthogonal {n : Type*} [Fintype n] [DecidableEq n]
    (Q : Matrix n n ℝ) (hQ : Qᵀ * Q = 1) (x : n → ℝ) :
    dotProduct (Matrix.mulVec Qᵀ x) (Matrix.mulVec Qᵀ x) =
      dotProduct x x := by
  have hQrev : (Qᵀ)ᵀ * Qᵀ = 1 := by
    rw [Matrix.transpose_transpose]
    exact transpose_mul_eq_one_of_mul_transpose_eq_one Q hQ
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose,
    Matrix.mulVec_mulVec, hQrev, Matrix.one_mulVec]

/-- Inner-product pullback for a rotated residual reconstruction:
`⟨Qᵀ u, x⟩ = ⟨u, Q x⟩`. -/
lemma dotProduct_mulVec_transpose_eq {n : Type*} [Fintype n] [DecidableEq n]
    (Q : Matrix n n ℝ) (u x : n → ℝ) :
    dotProduct (Matrix.mulVec Qᵀ u) x =
      dotProduct u (Matrix.mulVec Q x) := by
  calc
    dotProduct (Matrix.mulVec Qᵀ u) x = dotProduct x (Matrix.mulVec Qᵀ u) :=
      dotProduct_comm _ _
    _ = dotProduct u (Matrix.mulVec Q x) :=
      Matrix.dotProduct_transpose_mulVec Q x u

/-- **Per-stage residual energy is the rotated-domain encoding error**: if
the encoder rotates the residual by `Q`, quantizes it to `u`, and the decoder
subtracts `Qᵀ u` in the original basis, the new residual energy equals the
rotated-domain reconstruction error energy. -/
theorem orthogonalStageEnergy_eq {n : Type*} [Fintype n] [DecidableEq n]
    (Q : Matrix n n ℝ) (hQ : Qᵀ * Q = 1) (r u : n → ℝ) :
    dotProduct (r - Matrix.mulVec Qᵀ u) (r - Matrix.mulVec Qᵀ u) =
      dotProduct (Matrix.mulVec Q r - u) (Matrix.mulVec Q r - u) := by
  set a : n → ℝ := Matrix.mulVec Qᵀ u
  set b : n → ℝ := Matrix.mulVec Q r
  have hnr : dotProduct b b = dotProduct r r :=
    normSq_mulVec_orthogonal Q hQ r
  have hnu : dotProduct a a = dotProduct u u :=
    normSq_mulVec_transpose_orthogonal Q hQ u
  have hcross : dotProduct r a = dotProduct b u := by
    dsimp [a, b]
    rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
  have hleft : dotProduct (r - a) (r - a) =
      dotProduct r r - 2 * dotProduct r a +
        dotProduct a a := by
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm a r]
    ring
  have hright : dotProduct (b - u) (b - u) =
      dotProduct b b - 2 * dotProduct b u +
        dotProduct u u := by
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm u b]
    ring
  rw [hleft, hright, hnr, hnu, hcross]

/-- **Exact multi-stage rotated decode**: a sum of stage reconstructions
`Q_sᵀ u_s`, each in its own orthogonal basis, equals the sum of rotated-basis
dot products evaluated on stage-specific rotated activations `Q_s x`. -/
theorem orthogonalStageDot_exact {n : Type*} [Fintype n] [DecidableEq n] {S : ℕ}
    (Q : Fin S → Matrix n n ℝ) (_hQ : ∀ s, (Q s)ᵀ * Q s = 1)
    (u : Fin S → n → ℝ) (x : n → ℝ) :
    dotProduct (∑ s : Fin S, Matrix.mulVec (Q s)ᵀ (u s)) x =
      ∑ s : Fin S, dotProduct (u s) (Matrix.mulVec (Q s) x) := by
  classical
  calc
    dotProduct (∑ s : Fin S, Matrix.mulVec (Q s)ᵀ (u s)) x
        = ∑ s : Fin S, dotProduct (Matrix.mulVec (Q s)ᵀ (u s)) x := by
          simpa using (sum_dotProduct (Finset.univ : Finset (Fin S))
            (fun s => Matrix.mulVec (Q s)ᵀ (u s)) x)
    _ = ∑ s : Fin S, dotProduct (u s) (Matrix.mulVec (Q s) x) := by
          refine Finset.sum_congr rfl ?_
          intro s _
          exact dotProduct_mulVec_transpose_eq (Q s) (u s) x

/-! ## 3. Exact zero-calibration stage allocation -/

/-- **Lagrangian supporting-line certificate for dynamic stage allocation**:
if every unit's chosen option minimizes `D_i(k) + mu * B_i(k)` at price
`mu >= 0`, then the chosen assignment is globally optimal among all
assignments using at most the same bytes. No distribution or calibration
assumption is needed beyond the supplied loss and byte tables. -/
theorem stage_supporting_line_optimal {ι κ : Type*} [Fintype ι] [Fintype κ]
    (D B : ι → κ → ℝ) (mu : ℝ) (hmu : 0 ≤ mu) (s0 : ι → κ)
    (hsup : ∀ i k, D i (s0 i) + mu * B i (s0 i) ≤ D i k + mu * B i k)
    (s : ι → κ) (hbudget : ∑ i, B i (s i) ≤ ∑ i, B i (s0 i)) :
    ∑ i, D i (s0 i) ≤ ∑ i, D i (s i) := by
  have hsum := Finset.sum_le_sum
    (fun i (_ : i ∈ Finset.univ) => hsup i (s i))
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib,
    ← Finset.mul_sum, ← Finset.mul_sum] at hsum
  have hmuB : mu * ∑ i, B i (s i) ≤ mu * ∑ i, B i (s0 i) :=
    mul_le_mul_of_nonneg_left hbudget hmu
  linarith

/-- Budget-exact version of the supporting-line certificate. -/
theorem stage_supporting_line_optimal_of_budget {ι κ : Type*}
    [Fintype ι] [Fintype κ]
    (D B : ι → κ → ℝ) (mu Budget : ℝ) (hmu : 0 ≤ mu) (s0 : ι → κ)
    (hsup : ∀ i k, D i (s0 i) + mu * B i (s0 i) ≤ D i k + mu * B i k)
    (hB0 : ∑ i, B i (s0 i) = Budget)
    (s : ι → κ) (hs : ∑ i, B i (s i) ≤ Budget) :
    ∑ i, D i (s0 i) ≤ ∑ i, D i (s i) := by
  apply stage_supporting_line_optimal D B mu hmu s0 hsup s
  linarith

/-- Weighted sensitivity version: unit `i` contributes `gamma_i * E_i(s)`.
This is the exact discrete optimization used after a zero-calibration
sensitivity weight `gamma_i` has been chosen. -/
theorem weighted_stage_supporting_line_optimal {ι κ : Type*}
    [Fintype ι] [Fintype κ]
    (gamma : ι → ℝ) (E B : ι → κ → ℝ) (mu : ℝ) (hmu : 0 ≤ mu)
    (s0 : ι → κ)
    (hsup : ∀ i k, gamma i * E i (s0 i) + mu * B i (s0 i) ≤
      gamma i * E i k + mu * B i k)
    (s : ι → κ) (hbudget : ∑ i, B i (s i) ≤ ∑ i, B i (s0 i)) :
    ∑ i, gamma i * E i (s0 i) ≤ ∑ i, gamma i * E i (s i) :=
  stage_supporting_line_optimal (fun i k => gamma i * E i k) B mu hmu s0 hsup s hbudget

/-- Total gain from choosing `s i` stages with marginal gains `delta i k`. -/
noncomputable def stageGain {ι : Type*} [Fintype ι]
    (delta : ι → ℕ → ℝ) (s : ι → ℕ) : ℝ :=
  ∑ i : ι, ∑ k ∈ Finset.range (s i), delta i k

/-- Prefix-sum shift: the difference between two prefix sums is the shifted tail
sum on the gap interval. -/
private lemma sum_range_sub_eq_shift (f : ℕ → ℝ) (m d : ℕ) :
    (∑ k ∈ Finset.range (m + d), f k) - (∑ k ∈ Finset.range m, f k) =
      ∑ k ∈ Finset.range d, f (m + k) := by
  induction d with
  | zero => simp
  | succ d ih =>
      have hstep : (∑ k ∈ Finset.range (m + (d + 1)), f k) -
            (∑ k ∈ Finset.range m, f k) =
          ((∑ k ∈ Finset.range (m + d), f k) -
            (∑ k ∈ Finset.range m, f k)) + f (m + d) := by
        rw [Nat.add_succ, Finset.sum_range_succ]
        ring
      rw [hstep, ih]
      rw [Finset.sum_range_succ]

/-- A single unit's prefix gain difference is at least its stage-count
difference times the separating price when its marginal gains straddle that
price: next marginal at most `lambda`, last selected marginal at least `lambda`. -/
private lemma unitGain_diff_ge_price (f : ℕ → ℝ) (s0 s : ℕ) (lambda : ℝ)
    (hanti : ∀ k l, k ≤ l → f l ≤ f k)
    (hupper : f s0 ≤ lambda)
    (hlower : 0 < s0 → lambda ≤ f (s0 - 1)) :
    ((s0 : ℝ) - (s : ℝ)) * lambda ≤
      (∑ k ∈ Finset.range s0, f k) - (∑ k ∈ Finset.range s, f k) := by
  rcases le_total s s0 with hle | hle
  · -- s <= s0: each missing increment has marginal at least lambda
    have hshift : (∑ k ∈ Finset.range s0, f k) - (∑ k ∈ Finset.range s, f k) =
        ∑ k ∈ Finset.range (s0 - s), f (s + k) := by
      calc
        (∑ k ∈ Finset.range s0, f k) - (∑ k ∈ Finset.range s, f k)
            = (∑ k ∈ Finset.range (s + (s0 - s)), f k) -
                (∑ k ∈ Finset.range s, f k) := by
                  rw [show s + (s0 - s) = s0 by omega]
        _ = ∑ k ∈ Finset.range (s0 - s), f (s + k) :=
              sum_range_sub_eq_shift f s (s0 - s)
    have hterm : ∀ k ∈ Finset.range (s0 - s), lambda ≤ f (s + k) := by
      intro k hk
      have hklt : k < s0 - s := Finset.mem_range.mp hk
      have hs0pos : 0 < s0 := by omega
      have hk_le : s + k ≤ s0 - 1 := by omega
      exact le_trans (hlower hs0pos) (hanti (s + k) (s0 - 1) hk_le)
    have hsum_bound : (∑ k ∈ Finset.range (s0 - s), lambda) ≤
        ∑ k ∈ Finset.range (s0 - s), f (s + k) :=
      Finset.sum_le_sum hterm
    have hcast : (s0 : ℝ) - (s : ℝ) = ((s0 - s : ℕ) : ℝ) := by
      exact (Nat.cast_sub hle).symm
    rw [hshift, hcast]
    simpa [Finset.sum_const, nsmul_eq_mul] using hsum_bound
  · -- s0 <= s: each extra increment has marginal at most lambda
    have hshift_extra : (∑ k ∈ Finset.range s, f k) -
          (∑ k ∈ Finset.range s0, f k) =
        ∑ k ∈ Finset.range (s - s0), f (s0 + k) := by
      calc
        (∑ k ∈ Finset.range s, f k) - (∑ k ∈ Finset.range s0, f k)
            = (∑ k ∈ Finset.range (s0 + (s - s0)), f k) -
                (∑ k ∈ Finset.range s0, f k) := by
                  rw [show s0 + (s - s0) = s by omega]
        _ = ∑ k ∈ Finset.range (s - s0), f (s0 + k) :=
              sum_range_sub_eq_shift f s0 (s - s0)
    have hshift : (∑ k ∈ Finset.range s0, f k) - (∑ k ∈ Finset.range s, f k) =
        - ∑ k ∈ Finset.range (s - s0), f (s0 + k) := by
      linarith [hshift_extra]
    have hterm : ∀ k ∈ Finset.range (s - s0), f (s0 + k) ≤ lambda := by
      intro k hk
      have hanti_k : f (s0 + k) ≤ f s0 := hanti s0 (s0 + k) (Nat.le_add_right s0 k)
      exact le_trans hanti_k hupper
    have hsum_bound : (∑ k ∈ Finset.range (s - s0), f (s0 + k)) ≤
        ∑ k ∈ Finset.range (s - s0), lambda :=
      Finset.sum_le_sum hterm
    have hcast : (s0 : ℝ) - (s : ℝ) = -((s - s0 : ℕ) : ℝ) := by
      have hcs : (s : ℝ) = (s0 : ℝ) + ((s - s0 : ℕ) : ℝ) := by
        rw [← Nat.cast_add, Nat.add_sub_of_le hle]
      rw [hcs]
      ring
    have hconst : (∑ k ∈ Finset.range (s - s0), lambda) =
        ((s - s0 : ℕ) : ℝ) * lambda := by
      simp [Finset.sum_const, nsmul_eq_mul]
    have hsum_bound' : (∑ k ∈ Finset.range (s - s0), f (s0 + k)) ≤
        ((s - s0 : ℕ) : ℝ) * lambda := by
      simpa [hconst] using hsum_bound
    rw [hshift, hcast]
    linarith [hsum_bound']

/-- **Price-band optimality for concave equal-cost stage curves**: if there is
a price `lambda >= 0` with every next-stage marginal at most `lambda` and every
last-selected marginal at least `lambda`, then the selected allocation maximizes
total gain among all allocations with no more total stages. This is the exact
optimality certificate for heterogeneous measured F2BP stage curves with equal
per-stage byte cost. -/
theorem stage_gain_price_band_optimal {ι : Type*} [Fintype ι]
    (delta : ι → ℕ → ℝ) (s0 : ι → ℕ) (lambda : ℝ) (hlambda : 0 ≤ lambda)
    (hanti : ∀ i k l, k ≤ l → delta i l ≤ delta i k)
    (hupper : ∀ i, delta i (s0 i) ≤ lambda)
    (hlower : ∀ i, 0 < s0 i → lambda ≤ delta i (s0 i - 1))
    (s : ι → ℕ) (hbudget : ∑ i, s i ≤ ∑ i, s0 i) :
    stageGain delta s0 ≥ stageGain delta s := by
  have hpoint : ∀ i, ((s0 i : ℝ) - (s i : ℝ)) * lambda ≤
      (∑ k ∈ Finset.range (s0 i), delta i k) -
        (∑ k ∈ Finset.range (s i), delta i k) := by
    intro i
    exact unitGain_diff_ge_price (delta i) (s0 i) (s i) lambda
      (hanti i) (hupper i) (hlower i)
  have hsum : ((∑ i, (s0 i : ℝ)) - (∑ i, (s i : ℝ))) * lambda ≤
      (∑ i, ∑ k ∈ Finset.range (s0 i), delta i k) -
        (∑ i, ∑ k ∈ Finset.range (s i), delta i k) := by
    calc
      ((∑ i, (s0 i : ℝ)) - (∑ i, (s i : ℝ))) * lambda
          = ∑ i, (((s0 i : ℝ) - (s i : ℝ)) * lambda) := by
              rw [sub_mul, Finset.sum_mul, Finset.sum_mul,
                ← Finset.sum_sub_distrib]
              exact Finset.sum_congr rfl (fun i _ => by ring)
      _ ≤ ∑ i, ((∑ k ∈ Finset.range (s0 i), delta i k) -
            (∑ k ∈ Finset.range (s i), delta i k)) :=
              Finset.sum_le_sum (fun i _ => hpoint i)
      _ = (∑ i, ∑ k ∈ Finset.range (s0 i), delta i k) -
            (∑ i, ∑ k ∈ Finset.range (s i), delta i k) := by
              rw [Finset.sum_sub_distrib]
  have hcast_sum : ((∑ i, (s0 i : ℝ)) - (∑ i, (s i : ℝ))) =
      ((∑ i, s0 i : ℕ) : ℝ) - ((∑ i, s i : ℕ) : ℝ) := by
    rw [← Nat.cast_sum, ← Nat.cast_sum]
  have hdiff_nonneg : (0 : ℝ) ≤ ((∑ i, s0 i : ℕ) : ℝ) - ((∑ i, s i : ℕ) : ℝ) := by
    rw [← Nat.cast_sub hbudget]
    exact Nat.cast_nonneg _
  have hmul_nonneg : (0 : ℝ) ≤
      (((∑ i, s0 i : ℕ) : ℝ) - ((∑ i, s i : ℕ) : ℝ)) * lambda :=
    mul_nonneg hdiff_nonneg hlambda
  rw [hcast_sum] at hsum
  unfold stageGain
  linarith

/-- Marginal equalization of a stage allocation: every unit's next-stage
marginal gain is at most every selected unit's last-stage marginal gain. -/
def StageMarginalEqualized {ι : Type*} [Fintype ι]
    (delta : ι → ℕ → ℝ) (s : ι → ℕ) : Prop :=
  ∀ i j, 0 < s j → delta i (s i) ≤ delta j (s j - 1)

/-- **Exact optimality of marginal-equalized stage allocation**: for
nonnegative antitone marginal gains, any allocation satisfying
`StageMarginalEqualized` is globally optimal among allocations with no larger
total stage count. This generalizes discrete geometric greedy allocation to
arbitrary measured F2BP stage curves. -/
theorem stage_gain_marginal_equalized_optimal {ι : Type*} [Fintype ι]
    [Nonempty ι]
    (delta : ι → ℕ → ℝ) (s0 : ι → ℕ)
    (hnonneg : ∀ i k, 0 ≤ delta i k)
    (hanti : ∀ i k l, k ≤ l → delta i l ≤ delta i k)
    (hEq : StageMarginalEqualized delta s0)
    (s : ι → ℕ) (hbudget : ∑ i, s i ≤ ∑ i, s0 i) :
    stageGain delta s0 ≥ stageGain delta s := by
  classical
  let lambda : ℝ :=
    Finset.univ.sup' Finset.univ_nonempty (fun i => delta i (s0 i))
  have hlambda_nonneg : 0 ≤ lambda := by
    let i0 : ι := Classical.choice (inferInstance : Nonempty ι)
    have hle : delta i0 (s0 i0) ≤ lambda :=
      Finset.le_sup' (s := (Finset.univ : Finset ι))
        (f := fun i => delta i (s0 i)) (Finset.mem_univ i0)
    exact le_trans (hnonneg i0 (s0 i0)) hle
  have hupper : ∀ i, delta i (s0 i) ≤ lambda := by
    intro i
    exact Finset.le_sup' (s := (Finset.univ : Finset ι))
      (f := fun j => delta j (s0 j)) (Finset.mem_univ i)
  have hlower : ∀ i, 0 < s0 i → lambda ≤ delta i (s0 i - 1) := by
    intro i hi
    exact Finset.sup'_le (s := (Finset.univ : Finset ι)) (H := Finset.univ_nonempty)
      (f := fun j => delta j (s0 j))
      (fun j _ => hEq j i hi)
  exact stage_gain_price_band_optimal delta s0 lambda hlambda_nonneg
    hanti hupper hlower s hbudget

/-- **Uniform-allocation optimality under symmetry**: if every unit has the
same antitone nonnegative marginal curve and equal sensitivity and byte cost,
uniform stage allocation is globally optimal among all allocations using no
more total stages. Dynamic allocation can only improve when curves or
sensitivities actually differ. -/
theorem uniform_stage_allocation_optimal {ι : Type*} [Fintype ι] [Nonempty ι]
    (f : ℕ → ℝ) (q : ℕ)
    (hnonneg : ∀ k, 0 ≤ f k)
    (hanti : ∀ k l, k ≤ l → f l ≤ f k)
    (s : ι → ℕ)
    (hbudget : (∑ i : ι, s i) ≤ (∑ _ : ι, q)) :
    stageGain (fun _ : ι => f) (fun _ : ι => q) ≥
      stageGain (fun _ : ι => f) s := by
  refine stage_gain_marginal_equalized_optimal (fun _ : ι => f) (fun _ : ι => q)
    (fun _ k => hnonneg k) (fun _ k l hkl => hanti k l hkl) ?_ s hbudget
  intro i j hj
  have hqpos : 0 < q := hj
  have hle : q - 1 ≤ q := Nat.sub_le q 1
  exact hanti (q - 1) q hle

end STCQuant.F2BP.StageAllocation
