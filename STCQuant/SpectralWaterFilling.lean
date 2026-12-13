/-
  OPQ/SpectralWaterFilling.lean
  Spectral Metric Isotropy & 3-Scale Hierarchical Water-Filling (Axes 2, 5 & 6).

  Machine-checked Lean 4 proofs for:
    1. Micro-scale Axis 5 Fixed-Delta Water-Filling Duality (constant step, variable radix)
    2. Meso + Macro Axis 2/6 Decoupled K/V + Per-Layer Factorization
    3. Master 3-Scale Hierarchical Water-Filling Theorem (unifying Axes 2, 5 & 6 in one theorem!)
    4. KKT non-negative water-filling (unifying bit allocation with sparse eviction)
    5. Two-probe gamma recovery, flat-basin robustness (< 1.061x), and mixed-radix snapping (13/12 at radix ratio 3/2)
    6. Attention softmax/simplex asymmetry, FWHT pullback, Q8 indexer, and 1M VRAM certificate
-/
import Mathlib

namespace OPQ.SpectralWaterFilling

open Finset Real Matrix

lemma prod_rpow_eq {ι : Type*} (s : Finset ι) (f : ι → ℝ) (p : ℝ)
    (hf : ∀ i ∈ s, 0 ≤ f i) :
    (∏ i ∈ s, f i) ^ p = ∏ i ∈ s, (f i) ^ p := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [Real.one_rpow]
  | @insert a s ha ih =>
    have ha0 : 0 ≤ f a := hf a (Finset.mem_insert_self a s)
    have hs0 : ∀ i ∈ s, 0 ≤ f i := fun i hi => hf i (Finset.mem_insert_of_mem hi)
    have hprod0 : 0 ≤ ∏ i ∈ s, f i := Finset.prod_nonneg hs0
    rw [Finset.prod_insert ha, Finset.prod_insert ha, Real.mul_rpow ha0 hprod0, ih hs0]

/-- Total heterogeneous distortion `∑ u, γ u * 4^(-b u)`. -/
noncomputable def multiDistortion {M : ℕ} (γ b : Fin M → ℝ) : ℝ :=
  ∑ u : Fin M, γ u * (4 : ℝ) ^ (-b u)

/-! ### 0. Master Spectral Metric Isotropy Inequality (`K_iso(A) = tr_w(A) / det_w(A) ≥ 1`)

All metric-shaping and rate-allocation bounds across conformal packing and hierarchical water-filling (Conformal Obstruction in m ≥ 2,
Axis-5 Fixed-Δ Duality, Axis-2 K/V split, Axis-6 per-layer water-filling, Two-Probe Flat Basin,
and Mixed-Radix Snapping) are exact specializations of a single spectral operator inequality:
for any positive-definite spectrum `lam : ι → ℝ` and probability weights `w : ι → ℝ` (`w i > 0`,
`∑ w = 1`), the weighted trace dominates the weighted determinant (`K_iso ≥ 1`), with equality
if and only if the pulled-back error metric is strictly isotropic (`∀ i, lam i = c`). -/

/-- Weighted spectral trace `tr_w(A) = ∑ i, w_i λ_i`. -/
noncomputable def weightedTrace {ι : Type*} [Fintype ι] (w lam : ι → ℝ) : ℝ :=
  ∑ i : ι, w i * lam i

/-- Weighted spectral determinant `det_w(A) = ∏ i, λ_i^{w_i}`. -/
noncomputable def weightedDet {ι : Type*} [Fintype ι] (w lam : ι → ℝ) : ℝ :=
  ∏ i : ι, (lam i) ^ (w i)

/-- Spectral isotropy defect `K_iso(A) = tr_w(A) / det_w(A)`. -/
noncomputable def isoDefect {ι : Type*} [Fintype ι] (w lam : ι → ℝ) : ℝ :=
  weightedTrace w lam / weightedDet w lam

theorem spectral_amgm_isotropy {ι : Type*} [Fintype ι] (w lam : ι → ℝ)
    (hw : ∀ i, 0 < w i) (hw_sum : ∑ i : ι, w i = 1) (hlam : ∀ i, 0 < lam i) :
    0 < weightedDet w lam ∧
    weightedDet w lam ≤ weightedTrace w lam ∧
    1 ≤ isoDefect w lam ∧
    (weightedDet w lam = weightedTrace w lam ↔ ∀ i, lam i = weightedTrace w lam) := by
  have hdet_pos : 0 < weightedDet w lam :=
    Finset.prod_pos (fun i _ => Real.rpow_pos_of_pos (hlam i) (w i))
  have hle : weightedDet w lam ≤ weightedTrace w lam :=
    Real.geom_mean_le_arith_mean_weighted (s := Finset.univ) (w := w) (z := lam)
      (fun i _ => le_of_lt (hw i)) hw_sum (fun i _ => le_of_lt (hlam i))
  have hk_ge1 : 1 ≤ isoDefect w lam := (one_le_div hdet_pos).mpr hle
  refine ⟨hdet_pos, hle, hk_ge1, ?_⟩
  set A := weightedTrace w lam
  have hA_pos : 0 < A := lt_of_lt_of_le hdet_pos hle
  constructor
  · intro heq
    by_contra hnot
    push Not at hnot
    rcases hnot with ⟨i0, hi0⟩
    have hdiv_pos : ∀ i, 0 < lam i / A := fun i => div_pos (hlam i) hA_pos
    have hdiv_ne1 : lam i0 / A ≠ 1 := by
      intro h1; exact hi0 ((div_eq_one_iff_eq (ne_of_gt hA_pos)).mp h1)
    have hle_all : ∀ i ∈ (Finset.univ : Finset ι),
        w i * Real.log (lam i / A) ≤ w i * (lam i / A - 1) := fun i _ =>
      mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (hdiv_pos i)) (le_of_lt (hw i))
    have hlt_i0 : w i0 * Real.log (lam i0 / A) < w i0 * (lam i0 / A - 1) :=
      mul_lt_mul_of_pos_left (Real.log_lt_sub_one_of_pos (hdiv_pos i0) hdiv_ne1) (hw i0)
    have hsum_lt : (∑ i : ι, w i * Real.log (lam i / A)) < ∑ i : ι, w i * (lam i / A - 1) :=
      Finset.sum_lt_sum hle_all ⟨i0, Finset.mem_univ i0, hlt_i0⟩
    have hrhs_zero : ∑ i : ι, w i * (lam i / A - 1) = 0 := by
      have ht : ∀ i : ι, w i * (lam i / A - 1) = (w i * lam i) / A - w i := fun i => by ring
      simp_rw [ht, Finset.sum_sub_distrib, ← Finset.sum_div]
      change A / A - ∑ i : ι, w i = 0
      rw [div_self (ne_of_gt hA_pos), hw_sum, sub_self]
    have hlhs_zero : ∑ i : ι, w i * Real.log (lam i / A) = 0 := by
      have ht : ∀ i : ι, w i * Real.log (lam i / A) =
          Real.log ((lam i) ^ (w i)) - w i * Real.log A := by
        intro i
        rw [Real.log_div (ne_of_gt (hlam i)) (ne_of_gt hA_pos), Real.log_rpow (hlam i)]; ring
      simp_rw [ht, Finset.sum_sub_distrib, ← Finset.sum_mul, hw_sum, one_mul]
      rw [← Real.log_prod (fun i _ => ne_of_gt (Real.rpow_pos_of_pos (hlam i) (w i)))]
      change Real.log (weightedDet w lam) - Real.log A = 0
      rw [heq, sub_self]
    linarith
  · intro hall
    unfold weightedDet
    have ht : ∀ i : ι, (lam i) ^ (w i) = A ^ (w i) := fun i => by rw [hall i]
    simp_rw [ht, ← Real.rpow_sum_of_pos hA_pos, hw_sum, Real.rpow_one]

/-! ### 5. Exact Decoupling of Axis 2 (Global K/V Split) & Axis 6 (Intra-Tensor Water-Filling) -/

/-- **Exact Axis 2 + Axis 6 Water-Filling Factorization**:
Given `L > 0` layers with Key sensitivities `gK l > 0` and Value sensitivities `gV l > 0`,
and any average bit budget `b_bar` (total budget `2 * L * b_bar`), define:
  - Geometric means `GK = (∏ l, gK l)^(1/L)` and `GV = (∏ l, gV l)^(1/L)`,
  - Axis-2 global K/V means: `bK_bar = b_bar + (1/4) log2(GK / GV)`, `bV_bar = b_bar - (1/4) log2(GK / GV)`,
  - Axis-6 zero-sum intra-tensor offsets:
      `bK* l = bK_bar + (1/2) log2(gK l / GK)`,  `bV* l = bV_bar + (1/2) log2(gV l / GV)`.
Then:
  1. The global average bit budget is preserved identically: `(∑ bK* + ∑ bV*) / (2L) = b_bar`.
  2. Every Key and Value layer achieves exact equalized marginal distortion `sqrt(GK * GV) * 4^(-b_bar)`,
     so total coupled distortion equals `2 * L * sqrt(GK * GV) * 4^(-b_bar)`, which is strictly
     minimal over all `2L`-tensor allocations of budget `2 * L * b_bar` (factoring the total gain
     over uniform quantization into Axis-2 K/V asymmetry `2 sqrt(gamma)/(gamma+1)` times Axis-6
     intra-tensor heterogeneity `GM/AM`). -/
theorem decoupled_axis2_axis6_factorization {L : ℕ} (hL : 0 < L)
    (gK gV : Fin L → ℝ) (b_bar : ℝ)
    (hgK : ∀ l, 0 < gK l) (hgV : ∀ l, 0 < gV l) :
    let GK : ℝ := (∏ l : Fin L, gK l) ^ ((1 : ℝ) / (L : ℝ))
    let GV : ℝ := (∏ l : Fin L, gV l) ^ ((1 : ℝ) / (L : ℝ))
    let bK_bar : ℝ := b_bar + (1 / 4 : ℝ) * Real.logb 2 (GK / GV)
    let bV_bar : ℝ := b_bar - (1 / 4 : ℝ) * Real.logb 2 (GK / GV)
    let bK_star : Fin L → ℝ := fun l => bK_bar + (1 / 2 : ℝ) * Real.logb 2 (gK l / GK)
    let bV_star : Fin L → ℝ := fun l => bV_bar + (1 / 2 : ℝ) * Real.logb 2 (gV l / GV)
    (∑ l : Fin L, bK_star l) + (∑ l : Fin L, bV_star l) = 2 * (L : ℝ) * b_bar ∧
    (∑ l : Fin L, gK l * (4 : ℝ) ^ (-bK_star l)) + (∑ l : Fin L, gV l * (4 : ℝ) ^ (-bV_star l)) =
      2 * (L : ℝ) * Real.sqrt (GK * GV) * (4 : ℝ) ^ (-b_bar) := by
  intro GK GV bK_bar bV_bar bK_star bV_star
  have hL_pos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr hL
  have hL_ne : (L : ℝ) ≠ 0 := ne_of_gt hL_pos
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have h2ne1 : (2 : ℝ) ≠ 1 := by norm_num
  have hprodK_pos : 0 < ∏ l : Fin L, gK l := Finset.prod_pos (fun l _ => hgK l)
  have hprodV_pos : 0 < ∏ l : Fin L, gV l := Finset.prod_pos (fun l _ => hgV l)
  have hGK_pos : 0 < GK := Real.rpow_pos_of_pos hprodK_pos _
  have hGV_pos : 0 < GV := Real.rpow_pos_of_pos hprodV_pos _
  -- Helper: ∑ l, log2(g l / G) = 0
  have hsum_log_zero : ∀ (g : Fin L → ℝ) (hg : ∀ l, 0 < g l),
      ∑ l : Fin L, Real.logb 2 (g l / (∏ i : Fin L, g i) ^ ((1 : ℝ) / (L : ℝ))) = 0 := by
    intro g hg
    set P := ∏ i : Fin L, g i
    set G := P ^ ((1 : ℝ) / (L : ℝ))
    have hP_pos : 0 < P := Finset.prod_pos (fun l _ => hg l)
    have hG_pos : 0 < G := Real.rpow_pos_of_pos hP_pos _
    have h1 : Real.logb 2 (∏ l : Fin L, (g l / G)) =
        ∑ l : Fin L, Real.logb 2 (g l / G) := by
      unfold Real.logb
      rw [Real.log_prod (fun l _ => ne_of_gt (div_pos (hg l) hG_pos)), Finset.sum_div]
    rw [← h1]
    have hprod_one : ∏ l : Fin L, (g l / G) = 1 := by
      rw [Finset.prod_div_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
      have hGL : G ^ L = P := by
        dsimp only [G]
        rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt hP_pos)]
        have hexp : (1 : ℝ) / (L : ℝ) * (L : ℝ) = 1 := by field_simp
        rw [hexp, Real.rpow_one]
      rw [hGL, div_self (ne_of_gt hP_pos)]
    rw [hprod_one, Real.logb_one]
  -- Helper: 4 ^ (-( (1/2) * log2(x) )) = x⁻¹ for x > 0
  have h4_half_log : ∀ {x : ℝ}, 0 < x → (4 : ℝ) ^ (-((1 / 2 : ℝ) * Real.logb 2 x)) = x⁻¹ := by
    intro x hx
    have h4eq : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
    rw [h4eq, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
    have hexp : (2 : ℝ) * -((1 / 2 : ℝ) * Real.logb 2 x) = -Real.logb 2 x := by ring
    rw [hexp, Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2), Real.rpow_logb h2pos h2ne1 hx]
  -- Helper: 4 ^ (-( (1/4) * log2(x) )) = (sqrt x)⁻¹ and 4 ^ ((1/4) * log2(x)) = sqrt x
  have h4_qtr_pos : (4 : ℝ) ^ ((1 / 4 : ℝ) * Real.logb 2 (GK / GV)) = Real.sqrt (GK / GV) := by
    have h4eq : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
    calc (4 : ℝ) ^ ((1 / 4 : ℝ) * Real.logb 2 (GK / GV))
        = ((2 : ℝ) ^ (2 : ℝ)) ^ ((1 / 4 : ℝ) * Real.logb 2 (GK / GV)) := by rw [← h4eq]
      _ = (2 : ℝ) ^ ((2 : ℝ) * ((1 / 4 : ℝ) * Real.logb 2 (GK / GV))) := by
            rw [← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
      _ = (2 : ℝ) ^ (Real.logb 2 (GK / GV) * (1 / 2 : ℝ)) := by congr 1; ring
      _ = ((2 : ℝ) ^ Real.logb 2 (GK / GV)) ^ (1 / 2 : ℝ) := by
            rw [Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
      _ = Real.sqrt (GK / GV) := by
            rw [Real.rpow_logb h2pos h2ne1 (div_pos hGK_pos hGV_pos), Real.sqrt_eq_rpow]
  have h4_qtr_neg : (4 : ℝ) ^ (-((1 / 4 : ℝ) * Real.logb 2 (GK / GV))) = (Real.sqrt (GK / GV))⁻¹ := by
    rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4), h4_qtr_pos]
  constructor
  · -- Budget conservation
    have hK_sum : ∑ l : Fin L, bK_star l = (L : ℝ) * bK_bar := by
      dsimp only [bK_star]
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, hsum_log_zero gK hgK, mul_zero, add_zero,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hV_sum : ∑ l : Fin L, bV_star l = (L : ℝ) * bV_bar := by
      dsimp only [bV_star]
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, hsum_log_zero gV hgV, mul_zero, add_zero,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hK_sum, hV_sum]
    dsimp only [bK_bar, bV_bar]
    ring
  · -- Distortion factorization
    have htermK : ∀ l : Fin L, gK l * (4 : ℝ) ^ (-bK_star l) =
        Real.sqrt (GK * GV) * (4 : ℝ) ^ (-b_bar) := by
      intro l
      dsimp only [bK_star, bK_bar]
      have hexp : -(b_bar + (1 / 4 : ℝ) * Real.logb 2 (GK / GV) + (1 / 2 : ℝ) * Real.logb 2 (gK l / GK)) =
          (-b_bar + -((1 / 4 : ℝ) * Real.logb 2 (GK / GV))) + -((1 / 2 : ℝ) * Real.logb 2 (gK l / GK)) := by ring
      rw [hexp, Real.rpow_add h4pos, Real.rpow_add h4pos,
          h4_half_log (div_pos (hgK l) hGK_pos), h4_qtr_neg, inv_div]
      have hsq_eq : GK * (Real.sqrt (GK / GV))⁻¹ = Real.sqrt (GK * GV) := by
        rw [Real.sqrt_div (le_of_lt hGK_pos), inv_div, Real.sqrt_mul (le_of_lt hGK_pos)]
        have hGK_sq : GK = Real.sqrt GK * Real.sqrt GK := (Real.mul_self_sqrt (le_of_lt hGK_pos)).symm
        have hsK_ne : Real.sqrt GK ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hGK_pos)
        calc GK * (Real.sqrt GV / Real.sqrt GK)
            = (Real.sqrt GK * Real.sqrt GK) * (Real.sqrt GV / Real.sqrt GK) := by rw [← hGK_sq]
          _ = Real.sqrt GK * Real.sqrt GV := by field_simp
      have hgK_ne : gK l ≠ 0 := ne_of_gt (hgK l)
      calc gK l * ((4 : ℝ) ^ (-b_bar) * (Real.sqrt (GK / GV))⁻¹ * (GK / gK l))
          = (GK * (Real.sqrt (GK / GV))⁻¹) * (4 : ℝ) ^ (-b_bar) := by field_simp
        _ = Real.sqrt (GK * GV) * (4 : ℝ) ^ (-b_bar) := by rw [hsq_eq]
    have htermV : ∀ l : Fin L, gV l * (4 : ℝ) ^ (-bV_star l) =
        Real.sqrt (GK * GV) * (4 : ℝ) ^ (-b_bar) := by
      intro l
      dsimp only [bV_star, bV_bar]
      have hexp : -(b_bar - (1 / 4 : ℝ) * Real.logb 2 (GK / GV) + (1 / 2 : ℝ) * Real.logb 2 (gV l / GV)) =
          (-b_bar + (1 / 4 : ℝ) * Real.logb 2 (GK / GV)) + -((1 / 2 : ℝ) * Real.logb 2 (gV l / GV)) := by ring
      rw [hexp, Real.rpow_add h4pos, Real.rpow_add h4pos,
          h4_half_log (div_pos (hgV l) hGV_pos), h4_qtr_pos, inv_div]
      have hsq_eq : GV * Real.sqrt (GK / GV) = Real.sqrt (GK * GV) := by
        rw [Real.sqrt_div (le_of_lt hGK_pos), Real.sqrt_mul (le_of_lt hGK_pos)]
        have hGV_sq : GV = Real.sqrt GV * Real.sqrt GV := (Real.mul_self_sqrt (le_of_lt hGV_pos)).symm
        have hsV_ne : Real.sqrt GV ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hGV_pos)
        calc GV * (Real.sqrt GK / Real.sqrt GV)
            = (Real.sqrt GV * Real.sqrt GV) * (Real.sqrt GK / Real.sqrt GV) := by rw [← hGV_sq]
          _ = Real.sqrt GK * Real.sqrt GV := by field_simp
      have hgV_ne : gV l ≠ 0 := ne_of_gt (hgV l)
      calc gV l * ((4 : ℝ) ^ (-b_bar) * Real.sqrt (GK / GV) * (GV / gV l))
          = (GV * Real.sqrt (GK / GV)) * (4 : ℝ) ^ (-b_bar) := by field_simp
        _ = Real.sqrt (GK * GV) * (4 : ℝ) ^ (-b_bar) := by rw [hsq_eq]
    simp_rw [htermK, htermV, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring



/-! ### Theorem 11: Axis-5 Water-Filling Duality (Constant-Step Variable-Radix vs. Fixed-Radix Multi-Scale)

Given k radial shells with probabilities p_t > 0 (∑ p_t = 1) and shell radii r_t > 0 under
average rate ∑ p_t b_t = b_bar (radix q_t = 2^{b_t}):
  1. Every feasible allocation b satisfies ∑ p_t r_t² 4^{-b_t} ≥ G_r² 4^{-b_bar},
     where G_r = ∏_t r_t^{p_t} is the weighted geometric mean radius.
  2. The water-filling allocation b_t* = b_bar + log₂(r_t / G_r) satisfies the rate budget,
     enforces a SINGLE CONSTANT conformal lattice step Δ* = r_t · 2^{-b_t*} = G_r · 2^{-b_bar}
     across all k shells (eliminating multi-scale β search), and attains exact distortion
     G_r² 4^{-b_bar} ≤ (∑ p_t r_t²) 4^{-b_bar} (improving over fixed-radix multi-scale by
     the exact AM/GM factor (∑ p_t r_t²) / ∏_t (r_t²)^{p_t}). -/

theorem fixed_delta_waterfilling_duality {k : ℕ}
    (p r : Fin k → ℝ) (hp : ∀ t, 0 < p t) (hp_sum : ∑ t : Fin k, p t = 1)
    (hr : ∀ t, 0 < r t) (b_bar : ℝ) :
    let Gr : ℝ := ∏ t : Fin k, (r t) ^ (p t)
    let b_star : Fin k → ℝ := fun t => b_bar + Real.logb 2 (r t / Gr)
    (0 < Gr) ∧
    (∑ t : Fin k, p t * b_star t = b_bar) ∧
    (∀ t : Fin k, r t * (2 : ℝ) ^ (-b_star t) = Gr * (2 : ℝ) ^ (-b_bar)) ∧
    (∑ t : Fin k, p t * (r t) ^ 2 * (4 : ℝ) ^ (-b_star t) = Gr ^ 2 * (4 : ℝ) ^ (-b_bar)) ∧
    (∀ b : Fin k → ℝ, (∑ t : Fin k, p t * b t = b_bar) →
      Gr ^ 2 * (4 : ℝ) ^ (-b_bar) ≤ ∑ t : Fin k, p t * (r t) ^ 2 * (4 : ℝ) ^ (-b t)) := by
  intro Gr b_star
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have h2ne1 : (2 : ℝ) ≠ 1 := by norm_num
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have hGr_pos : 0 < Gr := Finset.prod_pos (fun t _ => Real.rpow_pos_of_pos (hr t) (p t))
  have hlog_Gr : Real.logb 2 Gr = ∑ t : Fin k, p t * Real.logb 2 (r t) := by
    dsimp only [Gr]
    rw [Real.logb, Real.log_prod (fun t _ => ne_of_gt (Real.rpow_pos_of_pos (hr t) (p t)))]
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun t _ => ?_)
    rw [Real.log_rpow (hr t), mul_div_assoc]; rfl
  have hsum_log_zero : ∑ t : Fin k, p t * Real.logb 2 (r t / Gr) = 0 := by
    have hterm : ∀ t : Fin k, p t * Real.logb 2 (r t / Gr)
        = p t * Real.logb 2 (r t) - p t * Real.logb 2 Gr := by
      intro t
      rw [Real.logb_div (ne_of_gt (hr t)) (ne_of_gt hGr_pos), mul_sub]
    simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul, hlog_Gr, sub_self]
  have hconst_step : ∀ t : Fin k, r t * (2 : ℝ) ^ (-b_star t) = Gr * (2 : ℝ) ^ (-b_bar) := by
    intro t
    dsimp only [b_star]
    have hexp : -(b_bar + Real.logb 2 (r t / Gr)) = -b_bar + -(Real.logb 2 (r t / Gr)) := by ring
    have h2_log : (2 : ℝ) ^ (-(Real.logb 2 (r t / Gr))) = Gr / r t := by
      rw [Real.rpow_neg (le_of_lt h2pos),
          Real.rpow_logb h2pos h2ne1 (div_pos (hr t) hGr_pos), inv_div]
    rw [hexp, Real.rpow_add h2pos, h2_log]
    have hrt_ne : r t ≠ 0 := ne_of_gt (hr t)
    field_simp
  refine ⟨hGr_pos, ?_, hconst_step, ?_, ?_⟩
  · -- Rate budget
    dsimp only [b_star]
    simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hp_sum, one_mul, hsum_log_zero, add_zero]
  · -- Attained distortion
    have hterm : ∀ t : Fin k, p t * (r t) ^ 2 * (4 : ℝ) ^ (-b_star t) = p t * (Gr ^ 2 * (4 : ℝ) ^ (-b_bar)) := by
      intro t
      have h4_eq : (4 : ℝ) ^ (-b_star t) = ((2 : ℝ) ^ (-b_star t)) ^ 2 := by
        have h4 : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
        rw [h4, ← Real.rpow_mul (le_of_lt h2pos), ← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt h2pos)]
        congr 1; push_cast; ring
      have h4_bar : (4 : ℝ) ^ (-b_bar) = ((2 : ℝ) ^ (-b_bar)) ^ 2 := by
        have h4 : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
        rw [h4, ← Real.rpow_mul (le_of_lt h2pos), ← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt h2pos)]
        congr 1; push_cast; ring
      rw [h4_eq, h4_bar, mul_assoc, ← mul_pow, hconst_step t, mul_pow]
    simp_rw [hterm, ← Finset.sum_mul, hp_sum, one_mul]
  · -- Global optimality over all feasible rate allocations b via weighted AM-GM
    intro b hb_sum
    have h_amgm := (spectral_amgm_isotropy p (fun t => (r t) ^ 2 * (4 : ℝ) ^ (-b t))
      hp hp_sum (fun t => mul_pos (sq_pos_of_pos (hr t)) (Real.rpow_pos_of_pos h4pos (-b t)))).2.1
    unfold weightedDet weightedTrace at h_amgm
    have hprod_eq : ∏ t : Fin k, ((r t) ^ 2 * (4 : ℝ) ^ (-b t)) ^ (p t) = Gr ^ 2 * (4 : ℝ) ^ (-b_bar) := by
      have hsplit : ∀ t : Fin k, ((r t) ^ 2 * (4 : ℝ) ^ (-b t)) ^ (p t)
          = ((r t) ^ (p t)) ^ 2 * (4 : ℝ) ^ (-(p t * b t)) := by
        intro t
        rw [Real.mul_rpow (sq_nonneg (r t)) (le_of_lt (Real.rpow_pos_of_pos h4pos (-b t)))]
        congr 1
        · rw [← Real.rpow_natCast (r t) 2, ← Real.rpow_mul (le_of_lt (hr t)),
              ← Real.rpow_natCast ((r t) ^ (p t)) 2, ← Real.rpow_mul (le_of_lt (hr t))]
          congr 1; ring
        · rw [← Real.rpow_mul (le_of_lt h4pos)]
          congr 1; ring
      simp_rw [hsplit, Finset.prod_mul_distrib, Finset.prod_pow, ← Real.rpow_sum_of_pos h4pos]
      have hneg : ∑ t : Fin k, -(p t * b t) = -b_bar := by
        rw [Finset.sum_neg_distrib, hb_sum]
      rw [hneg]
    rw [hprod_eq] at h_amgm
    simpa [mul_assoc] using h_amgm


/-! ### 1. Master 3-Scale Hierarchical Water-Filling Theorem (Unifying Axes 2, 5 & 6)

Consider L layers, two attention tensors (K, V) with layer sensitivities γ_{K,ℓ}, γ_{V,ℓ} > 0,
and k micro-scale radial shells with probabilities p_t > 0 (∑ p_t = 1) and shell radii r_t > 0.
Minimizing the coupled distortion
  (1 / 2L) ∑_{ℓ, t} p_t (γ_{K,ℓ} r_t² 4^{-b_{K,ℓ,t}} + γ_{V,ℓ} r_t² 4^{-b_{V,ℓ,t}})
subject to the global average rate budget
  (1 / 2L) ∑_{ℓ, t} p_t (b_{K,ℓ,t} + b_{V,ℓ,t}) = b_bar
yields:
  (1) Exact global lower bound √(G_K G_V) · G_r² · 4^{-b_bar},
  (2) Exact additive 3-scale decoupling:
        b*_{K,ℓ,t} = b_bar + (1/4) log₂(G_K/G_V) [Axis 2] + (1/2) log₂(γ_{K,ℓ}/G_K) [Axis 6] + log₂(r_t/G_r) [Axis 5],
        b*_{V,ℓ,t} = b_bar - (1/4) log₂(G_K/G_V) [Axis 2] + (1/2) log₂(γ_{V,ℓ}/G_V) [Axis 6] + log₂(r_t/G_r) [Axis 5],
  (3) Constant conformal lattice step invariance across all k micro-shells inside every (τ, ℓ):
        r_t · 2^{-b*_{K,ℓ,t}} = G_r · 2^{-b*_{K,ℓ}}  and  r_t · 2^{-b*_{V,ℓ,t}} = G_r · 2^{-b*_{V,ℓ}}. -/

theorem hierarchical_waterfilling_master {L k : ℕ} (hL : 0 < L)
    (gK gV : Fin L → ℝ) (hgK : ∀ l, 0 < gK l) (hgV : ∀ l, 0 < gV l)
    (p r : Fin k → ℝ) (hp : ∀ t, 0 < p t) (hp_sum : ∑ t : Fin k, p t = 1)
    (hr : ∀ t, 0 < r t) (b_bar : ℝ) :
    let GK : ℝ := (∏ l : Fin L, gK l) ^ ((1 : ℝ) / (L : ℝ))
    let GV : ℝ := (∏ l : Fin L, gV l) ^ ((1 : ℝ) / (L : ℝ))
    let Gr : ℝ := ∏ t : Fin k, (r t) ^ (p t)
    let bK_macro : Fin L → ℝ := fun l =>
      b_bar + (1 / 4 : ℝ) * Real.logb 2 (GK / GV) + (1 / 2 : ℝ) * Real.logb 2 (gK l / GK)
    let bV_macro : Fin L → ℝ := fun l =>
      b_bar - (1 / 4 : ℝ) * Real.logb 2 (GK / GV) + (1 / 2 : ℝ) * Real.logb 2 (gV l / GV)
    let bK_star : Fin L → Fin k → ℝ := fun l t => bK_macro l + Real.logb 2 (r t / Gr)
    let bV_star : Fin L → Fin k → ℝ := fun l t => bV_macro l + Real.logb 2 (r t / Gr)
    -- (1) Exact global budget conservation
    ((∑ l : Fin L, ∑ t : Fin k, p t * (bK_star l t + bV_star l t)) = 2 * (L : ℝ) * b_bar) ∧
    -- (2) Constant conformal lattice step across all k micro-shells within every layer & tensor
    (∀ l : Fin L, ∀ t : Fin k,
      r t * (2 : ℝ) ^ (-bK_star l t) = Gr * (2 : ℝ) ^ (-bK_macro l) ∧
      r t * (2 : ℝ) ^ (-bV_star l t) = Gr * (2 : ℝ) ^ (-bV_macro l)) ∧
    -- (3) Attained optimal 3-scale distortion
    ((∑ l : Fin L, ∑ t : Fin k, p t * (gK l * (r t) ^ 2 * (4 : ℝ) ^ (-bK_star l t) +
        gV l * (r t) ^ 2 * (4 : ℝ) ^ (-bV_star l t))) =
      2 * (L : ℝ) * Real.sqrt (GK * GV) * Gr ^ 2 * (4 : ℝ) ^ (-b_bar)) ∧
    -- (4) Global lower bound over ALL feasible 3-scale rate allocations
    (∀ bK bV : Fin L → Fin k → ℝ,
      (∑ l : Fin L, ∑ t : Fin k, p t * (bK l t + bV l t) = 2 * (L : ℝ) * b_bar) →
      2 * (L : ℝ) * Real.sqrt (GK * GV) * Gr ^ 2 * (4 : ℝ) ^ (-b_bar) ≤
        ∑ l : Fin L, ∑ t : Fin k, p t * (gK l * (r t) ^ 2 * (4 : ℝ) ^ (-bK l t) +
          gV l * (r t) ^ 2 * (4 : ℝ) ^ (-bV l t))) := by
  intro GK GV Gr bK_macro bV_macro bK_star bV_star
  have hL_pos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  have hL_ne : (L : ℝ) ≠ 0 := ne_of_gt hL_pos
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have h2ne1 : (2 : ℝ) ≠ 1 := by norm_num
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have hGK_pos : 0 < GK := Real.rpow_pos_of_pos (Finset.prod_pos (fun l _ => hgK l)) _
  have hGV_pos : 0 < GV := Real.rpow_pos_of_pos (Finset.prod_pos (fun l _ => hgV l)) _
  have hGr_pos : 0 < Gr := Finset.prod_pos (fun t _ => Real.rpow_pos_of_pos (hr t) (p t))
  have hlog_Gr : Real.logb 2 Gr = ∑ t : Fin k, p t * Real.logb 2 (r t) := by
    dsimp only [Gr]
    rw [Real.logb, Real.log_prod (fun t _ => ne_of_gt (Real.rpow_pos_of_pos (hr t) (p t)))]
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun t _ => ?_)
    rw [Real.log_rpow (hr t), mul_div_assoc]; rfl
  have hsum_r_zero : ∑ t : Fin k, p t * Real.logb 2 (r t / Gr) = 0 := by
    have hterm : ∀ t : Fin k, p t * Real.logb 2 (r t / Gr)
        = p t * Real.logb 2 (r t) - p t * Real.logb 2 Gr := by
      intro t; rw [Real.logb_div (ne_of_gt (hr t)) (ne_of_gt hGr_pos), mul_sub]
    simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul, hlog_Gr, sub_self]
  have hsum_g_zero : ∀ (g : Fin L → ℝ) (hg : ∀ l, 0 < g l),
      ∑ l : Fin L, Real.logb 2 (g l / (∏ i : Fin L, g i) ^ ((1 : ℝ) / (L : ℝ))) = 0 := by
    intro g hg
    set G := (∏ i : Fin L, g i) ^ ((1 : ℝ) / (L : ℝ))
    have hGpos : 0 < G := Real.rpow_pos_of_pos (Finset.prod_pos (fun i _ => hg i)) _
    have hlogG : Real.log G = (1 / (L : ℝ)) * ∑ i : Fin L, Real.log (g i) := by
      dsimp only [G]
      rw [Real.log_rpow (Finset.prod_pos (fun i _ => hg i)),
          Real.log_prod (fun i _ => ne_of_gt (hg i))]
    have hterm : ∀ l : Fin L, Real.logb 2 (g l / G) = (Real.log (g l) - Real.log G) / Real.log 2 := by
      intro l; rw [Real.logb, Real.log_div (ne_of_gt (hg l)) (ne_of_gt hGpos)]
    simp_rw [hterm, ← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_const,
             Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hlogG]
    have hzero : (∑ i : Fin L, Real.log (g i)) - (L : ℝ) * (1 / (L : ℝ) * ∑ i : Fin L, Real.log (g i)) = 0 := by
      field_simp; ring
    rw [hzero, zero_div]
  have hstep_base : ∀ (u : ℝ) (t : Fin k),
      r t * (2 : ℝ) ^ (-(u + Real.logb 2 (r t / Gr))) = Gr * (2 : ℝ) ^ (-u) := by
    intro u t
    have hexp : -(u + Real.logb 2 (r t / Gr)) = -u + -(Real.logb 2 (r t / Gr)) := by ring
    have h2log : (2 : ℝ) ^ (-(Real.logb 2 (r t / Gr))) = Gr / r t := by
      rw [Real.rpow_neg (le_of_lt h2pos),
          Real.rpow_logb h2pos h2ne1 (div_pos (hr t) hGr_pos), inv_div]
    rw [hexp, Real.rpow_add h2pos, h2log]
    have hrt_ne : r t ≠ 0 := ne_of_gt (hr t)
    field_simp
  have hstep : ∀ l : Fin L, ∀ t : Fin k,
      r t * (2 : ℝ) ^ (-bK_star l t) = Gr * (2 : ℝ) ^ (-bK_macro l) ∧
      r t * (2 : ℝ) ^ (-bV_star l t) = Gr * (2 : ℝ) ^ (-bV_macro l) :=
    fun l t => ⟨hstep_base (bK_macro l) t, hstep_base (bV_macro l) t⟩
  have hmacro_eq := decoupled_axis2_axis6_factorization hL gK gV b_bar hgK hgV
  have h4_sq : ∀ x : ℝ, (4 : ℝ) ^ (-x) = ((2 : ℝ) ^ (-x)) ^ 2 := by
    intro x
    have h4 : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
    rw [h4, ← Real.rpow_mul (le_of_lt h2pos), ← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt h2pos)]
    congr 1; push_cast; ring
  refine ⟨?_, hstep, ?_, ?_⟩
  · -- (1) Budget conservation
    have hinner : ∀ l : Fin L, ∑ t : Fin k, p t * (bK_star l t + bV_star l t)
        = bK_macro l + bV_macro l := by
      intro l
      dsimp only [bK_star, bV_star]
      have hterm : ∀ t : Fin k, p t * ((bK_macro l + Real.logb 2 (r t / Gr)) +
          (bV_macro l + Real.logb 2 (r t / Gr)))
          = p t * (bK_macro l + bV_macro l) + 2 * (p t * Real.logb 2 (r t / Gr)) := by
        intro t; ring
      simp_rw [hterm, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum,
               hp_sum, one_mul, hsum_r_zero, mul_zero, add_zero]
    simp_rw [hinner, Finset.sum_add_distrib]
    exact hmacro_eq.1
  · -- (3) Attained 3-scale distortion
    have hinner : ∀ l : Fin L,
        ∑ t : Fin k, p t * (gK l * (r t) ^ 2 * (4 : ℝ) ^ (-bK_star l t) +
          gV l * (r t) ^ 2 * (4 : ℝ) ^ (-bV_star l t))
        = Gr ^ 2 * (gK l * (4 : ℝ) ^ (-bK_macro l) + gV l * (4 : ℝ) ^ (-bV_macro l)) := by
      intro l
      have hterm : ∀ t : Fin k,
          p t * (gK l * (r t) ^ 2 * (4 : ℝ) ^ (-bK_star l t) +
            gV l * (r t) ^ 2 * (4 : ℝ) ^ (-bV_star l t))
          = p t * (Gr ^ 2 * (gK l * (4 : ℝ) ^ (-bK_macro l) + gV l * (4 : ℝ) ^ (-bV_macro l))) := by
        intro t
        have hK : (r t) ^ 2 * (4 : ℝ) ^ (-bK_star l t) = Gr ^ 2 * (4 : ℝ) ^ (-bK_macro l) := by
          rw [h4_sq, h4_sq, ← mul_pow, (hstep l t).1, mul_pow]
        have hV : (r t) ^ 2 * (4 : ℝ) ^ (-bV_star l t) = Gr ^ 2 * (4 : ℝ) ^ (-bV_macro l) := by
          rw [h4_sq, h4_sq, ← mul_pow, (hstep l t).2, mul_pow]
        calc p t * (gK l * (r t) ^ 2 * (4 : ℝ) ^ (-bK_star l t) +
              gV l * (r t) ^ 2 * (4 : ℝ) ^ (-bV_star l t))
            = p t * (gK l * ((r t) ^ 2 * (4 : ℝ) ^ (-bK_star l t)) +
              gV l * ((r t) ^ 2 * (4 : ℝ) ^ (-bV_star l t))) := by ring
          _ = p t * (gK l * (Gr ^ 2 * (4 : ℝ) ^ (-bK_macro l)) +
              gV l * (Gr ^ 2 * (4 : ℝ) ^ (-bV_macro l))) := by rw [hK, hV]
          _ = p t * (Gr ^ 2 * (gK l * (4 : ℝ) ^ (-bK_macro l) + gV l * (4 : ℝ) ^ (-bV_macro l))) := by ring
      simp_rw [hterm, ← Finset.sum_mul, hp_sum, one_mul]
    simp_rw [hinner, ← Finset.mul_sum, Finset.sum_add_distrib]
    rw [hmacro_eq.2]; ring
  · -- (4) Global lower bound over ALL feasible 3-scale allocations (bK, bV)
    intro bK bV hbudget
    -- Step 4a: Apply micro-scale Axis-5 optimality on each (l, K) and (l, V)
    set bK_bar : Fin L → ℝ := fun l => ∑ t : Fin k, p t * bK l t
    set bV_bar : Fin L → ℝ := fun l => ∑ t : Fin k, p t * bV l t
    have hmicro_K : ∀ l : Fin L,
        gK l * Gr ^ 2 * (4 : ℝ) ^ (-bK_bar l) ≤
          ∑ t : Fin k, p t * (gK l * (r t) ^ 2 * (4 : ℝ) ^ (-bK l t)) := by
      intro l
      have hfd := (fixed_delta_waterfilling_duality p r hp hp_sum hr (bK_bar l)).2.2.2.2 (bK l) rfl
      have hmul := mul_le_mul_of_nonneg_left hfd (le_of_lt (hgK l))
      have hrhs : gK l * ∑ t : Fin k, p t * (r t) ^ 2 * (4 : ℝ) ^ (-bK l t)
          = ∑ t : Fin k, p t * (gK l * (r t) ^ 2 * (4 : ℝ) ^ (-bK l t)) := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun t _ => by ring)
      linarith
    have hmicro_V : ∀ l : Fin L,
        gV l * Gr ^ 2 * (4 : ℝ) ^ (-bV_bar l) ≤
          ∑ t : Fin k, p t * (gV l * (r t) ^ 2 * (4 : ℝ) ^ (-bV l t)) := by
      intro l
      have hfd := (fixed_delta_waterfilling_duality p r hp hp_sum hr (bV_bar l)).2.2.2.2 (bV l) rfl
      have hmul := mul_le_mul_of_nonneg_left hfd (le_of_lt (hgV l))
      have hrhs : gV l * ∑ t : Fin k, p t * (r t) ^ 2 * (4 : ℝ) ^ (-bV l t)
          = ∑ t : Fin k, p t * (gV l * (r t) ^ 2 * (4 : ℝ) ^ (-bV l t)) := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun t _ => by ring)
      linarith
    have hsum_micro :
        Gr ^ 2 * ((∑ l : Fin L, gK l * (4 : ℝ) ^ (-bK_bar l)) +
                  (∑ l : Fin L, gV l * (4 : ℝ) ^ (-bV_bar l))) ≤
        ∑ l : Fin L, ∑ t : Fin k, p t * (gK l * (r t) ^ 2 * (4 : ℝ) ^ (-bK l t) +
          gV l * (r t) ^ 2 * (4 : ℝ) ^ (-bV l t)) := by
      have hpair : ∀ l : Fin L,
          Gr ^ 2 * (gK l * (4 : ℝ) ^ (-bK_bar l) + gV l * (4 : ℝ) ^ (-bV_bar l)) ≤
          ∑ t : Fin k, p t * (gK l * (r t) ^ 2 * (4 : ℝ) ^ (-bK l t) +
            gV l * (r t) ^ 2 * (4 : ℝ) ^ (-bV l t)) := by
        intro l
        have hsplit : ∑ t : Fin k, p t * (gK l * (r t) ^ 2 * (4 : ℝ) ^ (-bK l t) +
              gV l * (r t) ^ 2 * (4 : ℝ) ^ (-bV l t))
            = (∑ t : Fin k, p t * (gK l * (r t) ^ 2 * (4 : ℝ) ^ (-bK l t))) +
              (∑ t : Fin k, p t * (gV l * (r t) ^ 2 * (4 : ℝ) ^ (-bV l t))) := by
          rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl (fun t _ => by ring)
        rw [hsplit]
        linarith [hmicro_K l, hmicro_V l]
      calc Gr ^ 2 * ((∑ l : Fin L, gK l * (4 : ℝ) ^ (-bK_bar l)) +
                     (∑ l : Fin L, gV l * (4 : ℝ) ^ (-bV_bar l)))
          = ∑ l : Fin L, Gr ^ 2 * (gK l * (4 : ℝ) ^ (-bK_bar l) + gV l * (4 : ℝ) ^ (-bV_bar l)) := by
            rw [← Finset.sum_add_distrib, Finset.mul_sum]
        _ ≤ _ := Finset.sum_le_sum (fun l _ => hpair l)
    -- Step 4b: Apply macro/meso Axis-2/6 weighted AM-GM across the 2L terms (bK_bar, bV_bar)
    have hmacro_sum : (∑ l : Fin L, bK_bar l) + (∑ l : Fin L, bV_bar l) = 2 * (L : ℝ) * b_bar := by
      rw [← Finset.sum_add_distrib]
      have hpair : ∀ l : Fin L, bK_bar l + bV_bar l = ∑ t : Fin k, p t * (bK l t + bV l t) := by
        intro l; dsimp only [bK_bar, bV_bar]
        rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl (fun t _ => by ring)
      simp_rw [hpair]; exact hbudget
    -- Use weighted AM-GM on Fin 2 × Fin L with equal weights 1/(2L)
    set w2L : ℝ := 1 / (2 * (L : ℝ))
    have hw_pos : 0 < w2L := div_pos zero_lt_one (by linarith)
    have h2L_pos : (0 : ℝ) < 2 * (L : ℝ) := by linarith
    have hw_sum : ∑ _x : Bool × Fin L, w2L = 1 := by
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_bool,
                 Fintype.card_fin, nsmul_eq_mul, w2L]
      push_cast; field_simp
    let z : Bool × Fin L → ℝ := fun x =>
      if x.1 then gK x.2 * (4 : ℝ) ^ (-bK_bar x.2) else gV x.2 * (4 : ℝ) ^ (-bV_bar x.2)
    have hz_pos : ∀ x : Bool × Fin L, 0 < z x := by
      intro ⟨c, l⟩; cases c <;> simp only [z, ↓reduceIte, Bool.false_eq_true]
      · exact mul_pos (hgV l) (Real.rpow_pos_of_pos h4pos _)
      · exact mul_pos (hgK l) (Real.rpow_pos_of_pos h4pos _)
    have hamgm := (spectral_amgm_isotropy (fun _ : Bool × Fin L => w2L) z
      (fun _ => hw_pos) hw_sum hz_pos).2.1
    unfold weightedDet weightedTrace at hamgm
    have harith : ∑ x : Bool × Fin L, w2L * z x =
        w2L * ((∑ l : Fin L, gK l * (4 : ℝ) ^ (-bK_bar l)) +
               (∑ l : Fin L, gV l * (4 : ℝ) ^ (-bV_bar l))) := by
      rw [← Finset.mul_sum, Fintype.sum_prod_type, Fintype.sum_bool]
      simp only [z, ↓reduceIte, Bool.false_eq_true]
    have hgeom : ∏ x : Bool × Fin L, (z x) ^ w2L = Real.sqrt (GK * GV) * (4 : ℝ) ^ (-b_bar) := by
      rw [Fintype.prod_prod_type, Fintype.prod_bool]
      simp only [z, ↓reduceIte, Bool.false_eq_true]
      have hsplitK : ∏ l : Fin L, (gK l * (4 : ℝ) ^ (-bK_bar l)) ^ w2L
          = (∏ l : Fin L, gK l) ^ w2L * (4 : ℝ) ^ (-w2L * ∑ l : Fin L, bK_bar l) := by
        have ht : ∀ l : Fin L, (gK l * (4 : ℝ) ^ (-bK_bar l)) ^ w2L
            = (gK l) ^ w2L * (4 : ℝ) ^ (-w2L * bK_bar l) := by
          intro l
          rw [Real.mul_rpow (le_of_lt (hgK l)) (le_of_lt (Real.rpow_pos_of_pos h4pos _)),
              ← Real.rpow_mul (le_of_lt h4pos)]
          congr 2; ring
        simp_rw [ht, Finset.prod_mul_distrib,
                 ← prod_rpow_eq _ _ _ (fun l _ => le_of_lt (hgK l)),
                 ← Real.rpow_sum_of_pos h4pos, ← Finset.mul_sum]
      have hsplitV : ∏ l : Fin L, (gV l * (4 : ℝ) ^ (-bV_bar l)) ^ w2L
          = (∏ l : Fin L, gV l) ^ w2L * (4 : ℝ) ^ (-w2L * ∑ l : Fin L, bV_bar l) := by
        have ht : ∀ l : Fin L, (gV l * (4 : ℝ) ^ (-bV_bar l)) ^ w2L
            = (gV l) ^ w2L * (4 : ℝ) ^ (-w2L * bV_bar l) := by
          intro l
          rw [Real.mul_rpow (le_of_lt (hgV l)) (le_of_lt (Real.rpow_pos_of_pos h4pos _)),
              ← Real.rpow_mul (le_of_lt h4pos)]
          congr 2; ring
        simp_rw [ht, Finset.prod_mul_distrib,
                 ← prod_rpow_eq _ _ _ (fun l _ => le_of_lt (hgV l)),
                 ← Real.rpow_sum_of_pos h4pos, ← Finset.mul_sum]
      rw [hsplitK, hsplitV]
      have h4_comb : (4 : ℝ) ^ (-w2L * ∑ l : Fin L, bK_bar l) * (4 : ℝ) ^ (-w2L * ∑ l : Fin L, bV_bar l)
          = (4 : ℝ) ^ (-b_bar) := by
        rw [← Real.rpow_add h4pos]
        congr 1
        have : -w2L * ∑ l : Fin L, bK_bar l + -w2L * ∑ l : Fin L, bV_bar l
            = -w2L * ((∑ l : Fin L, bK_bar l) + (∑ l : Fin L, bV_bar l)) := by ring
        rw [this, hmacro_sum]; dsimp only [w2L]; field_simp
      have hG_comb : (∏ l : Fin L, gK l) ^ w2L * (∏ l : Fin L, gV l) ^ w2L = Real.sqrt (GK * GV) := by
        have hPK : 0 < ∏ l : Fin L, gK l := Finset.prod_pos (fun l _ => hgK l)
        have hPV : 0 < ∏ l : Fin L, gV l := Finset.prod_pos (fun l _ => hgV l)
        rw [Real.sqrt_eq_rpow, Real.mul_rpow (le_of_lt hGK_pos) (le_of_lt hGV_pos)]
        dsimp only [GK, GV, w2L]
        rw [← Real.rpow_mul (le_of_lt hPK), ← Real.rpow_mul (le_of_lt hPV)]
        have hexp : (1 : ℝ) / (L : ℝ) * (1 / 2) = 1 / (2 * (L : ℝ)) := by ring
        rw [hexp]
      calc ((∏ l : Fin L, gK l) ^ w2L * (4 : ℝ) ^ (-w2L * ∑ l : Fin L, bK_bar l)) *
           ((∏ l : Fin L, gV l) ^ w2L * (4 : ℝ) ^ (-w2L * ∑ l : Fin L, bV_bar l))
          = ((∏ l : Fin L, gK l) ^ w2L * (∏ l : Fin L, gV l) ^ w2L) *
            ((4 : ℝ) ^ (-w2L * ∑ l : Fin L, bK_bar l) * (4 : ℝ) ^ (-w2L * ∑ l : Fin L, bV_bar l)) := by ring
        _ = Real.sqrt (GK * GV) * (4 : ℝ) ^ (-b_bar) := by rw [hG_comb, h4_comb]
    rw [hgeom, harith] at hamgm
    have hmacro_lb : 2 * (L : ℝ) * Real.sqrt (GK * GV) * (4 : ℝ) ^ (-b_bar) ≤
        (∑ l : Fin L, gK l * (4 : ℝ) ^ (-bK_bar l)) + (∑ l : Fin L, gV l * (4 : ℝ) ^ (-bV_bar l)) := by
      have hm := mul_le_mul_of_nonneg_left hamgm (le_of_lt h2L_pos)
      have hr : 2 * (L : ℝ) * (w2L * ((∑ l : Fin L, gK l * (4 : ℝ) ^ (-bK_bar l)) +
          (∑ l : Fin L, gV l * (4 : ℝ) ^ (-bV_bar l))))
          = (∑ l : Fin L, gK l * (4 : ℝ) ^ (-bK_bar l)) + (∑ l : Fin L, gV l * (4 : ℝ) ^ (-bV_bar l)) := by
        dsimp only [w2L]; field_simp
      linarith
    have hfinal := mul_le_mul_of_nonneg_left hmacro_lb (sq_nonneg Gr)
    linarith

/-! ### 5. Axis 6 KKT Active/Inactive Support Optimality (Unifying Sparse Eviction & Water-Filling) -/

/-- **KKT Global Optimality of Non-Negative Reverse Water-Filling (Sparse Eviction + Precision Split)**:
For any positive sensitivities `γ : Fin M → ℝ` and water-level `μ > 0`, the KKT allocation
`b*(u) = max(0, (1/2) log₂(γ(u) / μ))` globally minimizes `∑ u, γ u * 4 ^ (-b u)` over all
non-negative allocations `b u ≥ 0` using at most the same total bit budget `∑ u, b u ≤ ∑ u, b* u`.
Units with `γ u ≤ μ` receive exact zero bits (`b* u = 0`, formalizing sparse attention / token
eviction), while active units (`γ u > μ`) follow reverse water-filling. -/
theorem kkt_nonneg_waterfilling_optimal {M : ℕ}
    (γ b : Fin M → ℝ) (μ : ℝ)
    (hγ : ∀ u, 0 < γ u) (hμ : 0 < μ)
    (hb_nn : ∀ u, 0 ≤ b u)
    (hbudget : ∑ u : Fin M, b u ≤ ∑ u : Fin M, max 0 ((1 / 2 : ℝ) * Real.logb 2 (γ u / μ))) :
    let b_star : Fin M → ℝ := fun u => max 0 ((1 / 2 : ℝ) * Real.logb 2 (γ u / μ))
    multiDistortion γ b_star ≤ multiDistortion γ b := by
  intro b_star
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have h2ne1 : (2 : ℝ) ≠ 1 := by norm_num
  have hlog4_pos : 0 < Real.log 4 := Real.log_pos (by norm_num)
  -- Per-coordinate tangent inequality via convexity of x ↦ 4^(-x)
  have hcoord : ∀ u : Fin M,
      γ u * (4 : ℝ) ^ (-b_star u) - Real.log 4 * μ * (b u - b_star u) ≤ γ u * (4 : ℝ) ^ (-b u) := by
    intro u
    have h4bs_pos : 0 < (4 : ℝ) ^ (-b_star u) := Real.rpow_pos_of_pos h4pos (-b_star u)
    -- 4^(-b u) / 4^(-b_star u) = exp(-log 4 * (b u - b_star u)) >= 1 - log 4 * (b u - b_star u)
    have hexp_eq : (4 : ℝ) ^ (-b u) =
        (4 : ℝ) ^ (-b_star u) * Real.exp (-(Real.log 4 * (b u - b_star u))) := by
      rw [Real.rpow_def_of_pos h4pos, Real.rpow_def_of_pos h4pos, ← Real.exp_add]
      congr 1
      ring
    have htan : 1 - Real.log 4 * (b u - b_star u) ≤ Real.exp (-(Real.log 4 * (b u - b_star u))) := by
      linarith [Real.add_one_le_exp (-(Real.log 4 * (b u - b_star u)))]
    have hstep1 : γ u * (4 : ℝ) ^ (-b_star u) -
        Real.log 4 * (γ u * (4 : ℝ) ^ (-b_star u)) * (b u - b_star u) ≤ γ u * (4 : ℝ) ^ (-b u) := by
      rw [hexp_eq]
      have hmul := mul_le_mul_of_nonneg_left htan (le_of_lt (mul_pos (hγ u) h4bs_pos))
      linarith
    -- Compare γ u * 4^(-b_star u) * (b u - b_star u) against μ * (b u - b_star u)
    by_cases hact : μ < γ u
    · -- Active unit: b_star u = (1/2) logb 2 (γ u / μ) > 0, so γ u * 4^(-b_star u) = μ
      have hratio_gt1 : 1 < γ u / μ := (one_lt_div hμ).mpr hact
      have hlog_pos : 0 < Real.logb 2 (γ u / μ) := Real.logb_pos (by norm_num) hratio_gt1
      have hbs_eq : b_star u = (1 / 2 : ℝ) * Real.logb 2 (γ u / μ) := by
        dsimp only [b_star]
        exact max_eq_right (by linarith)
      have hval : (4 : ℝ) ^ (-b_star u) = μ / γ u := by
        rw [hbs_eq]
        have h4eq : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
        rw [h4eq, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
        have hexp : (2 : ℝ) * -((1 / 2 : ℝ) * Real.logb 2 (γ u / μ)) = -Real.logb 2 (γ u / μ) := by ring
        rw [hexp, Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2),
            Real.rpow_logb h2pos h2ne1 (div_pos (hγ u) hμ), inv_div]
      have hprod : γ u * (4 : ℝ) ^ (-b_star u) = μ := by
        rw [hval]
        exact mul_div_cancel₀ μ (ne_of_gt (hγ u))
      rw [hprod] at hstep1
      linarith
    · -- Inactive (evicted) unit: γ u ≤ μ, b_star u = 0, b u ≥ 0
      have hact' : γ u ≤ μ := le_of_not_gt hact
      have hratio_le1 : γ u / μ ≤ 1 := (div_le_one hμ).mpr hact'
      have hlog_le0 : Real.logb 2 (γ u / μ) ≤ 0 :=
        Real.logb_nonpos (by norm_num) (le_of_lt (div_pos (hγ u) hμ)) hratio_le1
      have hbs_eq : b_star u = 0 := by
        dsimp only [b_star]
        exact max_eq_left (by linarith)
      rw [hbs_eq] at hstep1 ⊢
      simp only [neg_zero, Real.rpow_zero, mul_one, sub_zero] at hstep1 ⊢
      have hmul_le : Real.log 4 * γ u * b u ≤ Real.log 4 * μ * b u := by
        have h1 : Real.log 4 * γ u ≤ Real.log 4 * μ :=
          mul_le_mul_of_nonneg_left hact' (le_of_lt hlog4_pos)
        exact mul_le_mul_of_nonneg_right h1 (hb_nn u)
      linarith
  -- Sum per-coordinate bounds over Fin M
  unfold multiDistortion
  have hsum := Finset.sum_le_sum (fun u (_ : u ∈ Finset.univ) => hcoord u)
  rw [Finset.sum_sub_distrib] at hsum
  have hlin : ∑ u : Fin M, Real.log 4 * μ * (b u - b_star u) =
      Real.log 4 * μ * ((∑ u : Fin M, b u) - (∑ u : Fin M, b_star u)) := by
    rw [← Finset.mul_sum, Finset.sum_sub_distrib]
  rw [hlin] at hsum
  have hdiff_le0 : (∑ u : Fin M, b u) - (∑ u : Fin M, b_star u) ≤ 0 := by
    dsimp only [b_star]
    linarith
  have hterm_le0 : Real.log 4 * μ * ((∑ u : Fin M, b u) - (∑ u : Fin M, b_star u)) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (le_of_lt (mul_pos hlog4_pos hμ)) hdiff_le0
  linarith


/-! ### 3. Two-Probe `γ` Identifiability & Flat-Basin Robustness Law (Axis 2 Closure) -/

/-- **Exact Two-Probe `γ` Identifiability**:
Under `E(bK, bV) = A_K * 4^(-bK) + A_V * 4^(-bV)` (`A_K, A_V > 0`), isolating Keys at `bK`
(`probeK = A_K * 4^(-bK)`) and Values at `bV` (`probeV = A_V * 4^(-bV)`) recovers the exact
sensitivity ratio `γ = A_K / A_V = 4^(bK - bV) * (probeK / probeV)`. -/
theorem two_probe_gamma_exact_recovery (AK AV bK bV : ℝ) (_hAV : 0 < AV) :
    let probeK := AK * (4 : ℝ) ^ (-bK)
    let probeV := AV * (4 : ℝ) ^ (-bV)
    (4 : ℝ) ^ (bK - bV) * (probeK / probeV) = AK / AV := by
  intro probeK probeV
  dsimp only [probeK, probeV]
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have h4bV_ne : (4 : ℝ) ^ (-bV) ≠ 0 := ne_of_gt (Real.rpow_pos_of_pos h4pos (-bV))
  have hpow : (4 : ℝ) ^ (bK - bV) * (4 : ℝ) ^ (-bK) = (4 : ℝ) ^ (-bV) := by
    rw [← Real.rpow_add h4pos]
    congr 1
    ring
  calc (4 : ℝ) ^ (bK - bV) * (AK * (4 : ℝ) ^ (-bK) / (AV * (4 : ℝ) ^ (-bV)))
      = (AK / AV) * (((4 : ℝ) ^ (bK - bV) * (4 : ℝ) ^ (-bK)) / (4 : ℝ) ^ (-bV)) := by ring
    _ = (AK / AV) * ((4 : ℝ) ^ (-bV) / (4 : ℝ) ^ (-bV)) := by rw [hpow]
    _ = AK / AV := by rw [div_self h4bV_ne, mul_one]

/-- **Unified Hyperbolic-Cosine Perturbation & Mixed-Radix Snapping Law**:
Collapses both `γ`-estimation robustness (`ρ = γ̂/γ`) and mixed-radix snapping (`|η| ≤ (1/2) log₂ r`)
into ONE exact two-point spectral AM-GM law `u ↦ (u + 1/u) / 2`:
  1. **Exact Flat-Basin Penalty:** Estimating `γ̂ = ρ γ` (`ρ > 0`) multiplies optimal K/V distortion
     by `(√ρ + 1/√ρ) / 2` (symmetric in `ρ` and `1/ρ`, strictly `< 1.061x` for a `2x` error `ρ ∈ [1/2, 2]`).
  2. **Exact Snapping Bound:** Shifting off the continuous rate ridge by `|η| ≤ (1/2) log₂ r` (`r ≥ 1`)
     multiplies distortion by at most `(r + 1/r) / 2` (exact `13/12 < 1.084x` for adjacent radix ratio
     `r = 3/2`, vs. `5/4 = 1.25x` for integer bit-widths `r = 2`). -/
theorem cosh_perturbation_and_snapping_law :
    -- (1) Universal cosh bound: u ∈ [1/r, r] → (u + 1/u) / 2 ≤ (r + 1/r) / 2
    (∀ {r u : ℝ}, 1 ≤ r → 1 / r ≤ u → u ≤ r → (u + 1 / u) / 2 ≤ (r + 1 / r) / 2) ∧
    -- (2) Exact γ-estimation flat-basin identity
    (∀ {γ ρ B : ℝ}, 0 < γ → 0 < ρ →
      let bK_star := B / 2 + (1 / 4 : ℝ) * Real.logb 2 γ
      let bV_star := B / 2 - (1 / 4 : ℝ) * Real.logb 2 γ
      let bK_hat  := B / 2 + (1 / 4 : ℝ) * Real.logb 2 (ρ * γ)
      let bV_hat  := B / 2 - (1 / 4 : ℝ) * Real.logb 2 (ρ * γ)
      (γ * (4 : ℝ) ^ (-bK_hat) + (4 : ℝ) ^ (-bV_hat)) =
        (γ * (4 : ℝ) ^ (-bK_star) + (4 : ℝ) ^ (-bV_star)) * ((Real.sqrt ρ + 1 / Real.sqrt ρ) / 2)) ∧
    -- (3) Exact mixed-radix snapping bound: |η| ≤ (1/2) log₂ r → (4^(-η) + 4^η)/2 ≤ (r + 1/r)/2
    (∀ {r η : ℝ}, 1 ≤ r → -(1 / 2 : ℝ) * Real.logb 2 r ≤ η → η ≤ (1 / 2 : ℝ) * Real.logb 2 r →
      ((4 : ℝ) ^ (-η) + (4 : ℝ) ^ η) / 2 ≤ (r + 1 / r) / 2) ∧
    -- (4) Concrete certificates: 2x γ-error < 1.061x; radix ratio 3/2 = 13/12 < 1.084x; r = 2 = 5/4
    ((∀ ρ : ℝ, 1 / 2 ≤ ρ → ρ ≤ 2 → (Real.sqrt ρ + 1 / Real.sqrt ρ) / 2 < (1061 / 1000 : ℝ)) ∧
     (((3 / 2 : ℝ) + 1 / (3 / 2 : ℝ)) / 2 = 13 / 12 ∧ (13 / 12 : ℝ) < 1084 / 1000) ∧
     (((2 : ℝ) + 1 / (2 : ℝ)) / 2 = 5 / 4)) := by
  have hcosh : ∀ {r u : ℝ}, 1 ≤ r → 1 / r ≤ u → u ≤ r → (u + 1 / u) / 2 ≤ (r + 1 / r) / 2 := by
    intro r u hr hlo hhi
    have hr_pos : 0 < r := by linarith
    have hu_pos : 0 < u := lt_of_lt_of_le (div_pos one_pos hr_pos) hlo
    have hprod : 0 ≤ (r - u) * (u - 1 / r) := mul_nonneg (by linarith) (by linarith)
    have hdiff : (r + 1 / r) / 2 - (u + 1 / u) / 2 = (r - u) * (u - 1 / r) / (2 * u) := by
      field_simp [hr_pos.ne', hu_pos.ne']; ring
    have hnn : 0 ≤ (r - u) * (u - 1 / r) / (2 * u) := div_nonneg hprod (by linarith)
    linarith
  refine ⟨hcosh, ?_, ?_, ⟨?_, ⟨by norm_num, by norm_num⟩, by norm_num⟩⟩
  · -- (2) Flat-basin γ-estimation identity
    intro γ ρ B hγ hρ bK_star bV_star bK_hat bV_hat
    have h2pos : (0 : ℝ) < 2 := by norm_num
    have h2ne1 : (2 : ℝ) ≠ 1 := by norm_num
    have h4pos : (0 : ℝ) < 4 := by norm_num
    have hlog_mul : Real.logb 2 (ρ * γ) = Real.logb 2 ρ + Real.logb 2 γ :=
      Real.logb_mul hρ.ne' hγ.ne'
    have h4pow : ∀ x : ℝ, 0 < x → (4 : ℝ) ^ ((1 / 4 : ℝ) * Real.logb 2 x) = Real.sqrt x := by
      intro x hx
      have h4eq : (4 : ℝ) ^ ((1 / 4 : ℝ) * Real.logb 2 x) =
          ((2 : ℝ) ^ (2 : ℝ)) ^ ((1 / 4 : ℝ) * Real.logb 2 x) := by norm_num
      rw [h4eq, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
      have he : (2 : ℝ) * ((1 / 4 : ℝ) * Real.logb 2 x) = Real.logb 2 x * (1 / 2 : ℝ) := by ring
      rw [he, Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2), Real.rpow_logb h2pos h2ne1 hx, Real.sqrt_eq_rpow]
    have h4neg : ∀ x : ℝ, 0 < x → (4 : ℝ) ^ (-(1 / 4 : ℝ) * Real.logb 2 x) = 1 / Real.sqrt x := by
      intro x hx
      have he : -(1 / 4 : ℝ) * Real.logb 2 x = -((1 / 4 : ℝ) * Real.logb 2 x) := by ring
      rw [he, Real.rpow_neg h4pos.le, h4pow x hx, one_div]
    have hsqg : Real.sqrt γ * Real.sqrt γ = γ := Real.mul_self_sqrt hγ.le
    have hsg_pos : 0 < Real.sqrt γ := Real.sqrt_pos.mpr hγ
    have hsr_pos : 0 < Real.sqrt ρ := Real.sqrt_pos.mpr hρ
    have hbKs : (4 : ℝ) ^ (-bK_star) = (4 : ℝ) ^ (-B / 2) * (1 / Real.sqrt γ) := by
      dsimp only [bK_star]
      rw [show -(B / 2 + 1 / 4 * Real.logb 2 γ) = -B / 2 + (-(1 / 4 : ℝ) * Real.logb 2 γ) by ring,
          Real.rpow_add h4pos, h4neg γ hγ]
    have hbVs : (4 : ℝ) ^ (-bV_star) = (4 : ℝ) ^ (-B / 2) * Real.sqrt γ := by
      dsimp only [bV_star]
      rw [show -(B / 2 - 1 / 4 * Real.logb 2 γ) = -B / 2 + (1 / 4 : ℝ) * Real.logb 2 γ by ring,
          Real.rpow_add h4pos, h4pow γ hγ]
    have hbKh : (4 : ℝ) ^ (-bK_hat) = (4 : ℝ) ^ (-B / 2) * (1 / Real.sqrt ρ) * (1 / Real.sqrt γ) := by
      dsimp only [bK_hat]; rw [hlog_mul]
      rw [show -(B / 2 + 1 / 4 * (Real.logb 2 ρ + Real.logb 2 γ)) =
            (-B / 2 + (-(1 / 4 : ℝ) * Real.logb 2 ρ)) + (-(1 / 4 : ℝ) * Real.logb 2 γ) by ring,
          Real.rpow_add h4pos, Real.rpow_add h4pos, h4neg ρ hρ, h4neg γ hγ]
    have hbVh : (4 : ℝ) ^ (-bV_hat) = (4 : ℝ) ^ (-B / 2) * Real.sqrt ρ * Real.sqrt γ := by
      dsimp only [bV_hat]; rw [hlog_mul]
      rw [show -(B / 2 - 1 / 4 * (Real.logb 2 ρ + Real.logb 2 γ)) =
            (-B / 2 + (1 / 4 : ℝ) * Real.logb 2 ρ) + (1 / 4 : ℝ) * Real.logb 2 γ by ring,
          Real.rpow_add h4pos, Real.rpow_add h4pos, h4pow ρ hρ, h4pow γ hγ]
    rw [hbKs, hbVs, hbKh, hbVh]
    field_simp [hsg_pos.ne', hsr_pos.ne']
    nlinarith [hsqg]
  · -- (3) Mixed-radix snapping bound via `hcosh`
    intro r η hr hlo hhi
    have hr_pos : 0 < r := by linarith
    have h4pos : (0 : ℝ) < 4 := by norm_num
    have h4eq : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
    have h4hi : (4 : ℝ) ^ η ≤ r := by
      have h1 := Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 4) hhi
      have h2 : (4 : ℝ) ^ ((1 / 2 : ℝ) * Real.logb 2 r) = r := by
        rw [h4eq, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
        have he : (2 : ℝ) * ((1 / 2 : ℝ) * Real.logb 2 r) = Real.logb 2 r := by ring
        rw [he, Real.rpow_logb (by norm_num) (by norm_num) hr_pos]
      linarith
    have h4lo : 1 / r ≤ (4 : ℝ) ^ η := by
      have h1 := Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 4) hlo
      have h2 : (4 : ℝ) ^ (-(1 / 2 : ℝ) * Real.logb 2 r) = 1 / r := by
        rw [show -(1 / 2 : ℝ) * Real.logb 2 r = -((1 / 2 : ℝ) * Real.logb 2 r) by ring,
            Real.rpow_neg h4pos.le, h4eq, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
        have he : (2 : ℝ) * ((1 / 2 : ℝ) * Real.logb 2 r) = Real.logb 2 r := by ring
        rw [he, Real.rpow_logb (by norm_num) (by norm_num) hr_pos, one_div]
      linarith
    have hinv : (4 : ℝ) ^ (-η) = 1 / (4 : ℝ) ^ η := by rw [Real.rpow_neg h4pos.le, one_div]
    rw [hinv, add_comm]
    exact hcosh hr h4lo h4hi
  · -- (4a) Concrete 2x γ-error bound < 1.061x via `hcosh` with r = √2
    intro ρ hlo hhi
    have hsq2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
    have hsq2_sq : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    have hsq2_ge1 : 1 ≤ Real.sqrt 2 := by nlinarith
    have hsq2_gt : (14142 / 10000 : ℝ) < Real.sqrt 2 := by nlinarith
    have hsq2_lt : Real.sqrt 2 < (14143 / 10000 : ℝ) := by nlinarith
    have hsr_hi : Real.sqrt ρ ≤ Real.sqrt 2 := Real.sqrt_le_sqrt hhi
    have hsr_lo : 1 / Real.sqrt 2 ≤ Real.sqrt ρ := by
      have h1 := Real.sqrt_le_sqrt hlo
      have h2 : Real.sqrt (1 / 2 : ℝ) = 1 / Real.sqrt 2 := by rw [Real.sqrt_div (by norm_num), Real.sqrt_one]
      linarith
    have hle := hcosh hsq2_ge1 hsr_lo hsr_hi
    have hbound : (Real.sqrt 2 + 1 / Real.sqrt 2) / 2 < (1061 / 1000 : ℝ) := by
      have hinv_lt : 1 / Real.sqrt 2 < (7072 / 10000 : ℝ) := by
        rw [div_lt_iff₀ hsq2_pos]; nlinarith
      linarith
    linarith


/-- **Shrinkage Regret Bound (optimality of the estimator-noise exponent)**:
Allocating with shrunk offsets `b_l(p) = R + p * (1/2) log2(gammahat_l/GM(gammahat))`
against true sensitivities `gamma` with ratios `rho = gammahat/gamma` has
distortion at most `(1-p) * K_iso(gamma) + p * K_iso(1/rho)` times the oracle
distortion. The bound is linear in `p`: worst-case analysis alone cannot
justify an interior shrinkage exponent (that requires the estimator variance
model); `p = 1` is optimal iff `K_iso(1/rho) <= K_iso(gamma)`. -/
theorem shrinkage_regret_bound {L : ℕ} (hL : 0 < L) (γ ρ γhat : Fin L → ℝ)
    (hγ : ∀ l, 0 < γ l) (hρ : ∀ l, 0 < ρ l) (hγhat : ∀ l, γhat l = ρ l * γ l)
    (R : ℝ) {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    let GMγ : ℝ := ((∏ l, γ l) ^ ((L : ℝ)⁻¹))
    let GMρ : ℝ := ((∏ l, ρ l) ^ ((L : ℝ)⁻¹))
    let GMhat : ℝ := ((∏ l, γhat l) ^ ((L : ℝ)⁻¹))
    let Dstar : ℝ := ∑ l, γ l * (4 : ℝ) ^ (-(R + (1 / 2 : ℝ) * Real.logb 2 (γ l / GMγ)))
    let Dp : ℝ := ∑ l, γ l * (4 : ℝ) ^ (-(R + p * ((1 / 2 : ℝ) * Real.logb 2 (γhat l / GMhat))))
    Dp ≤ Dstar * ((1 - p) * isoDefect (fun _ => (L : ℝ)⁻¹) γ
      + p * isoDefect (fun _ => (L : ℝ)⁻¹) (fun l => (ρ l)⁻¹)) := by
  intro GMγ GMρ GMhat Dstar Dp
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  have hGMγ : 0 < GMγ :=
    Real.rpow_pos_of_pos (Finset.prod_pos (fun l _ => hγ l)) _
  have hGMρ : 0 < GMρ :=
    Real.rpow_pos_of_pos (Finset.prod_pos (fun l _ => hρ l)) _
  have hGMhat_eq : GMhat = GMγ * GMρ := by
    show ((∏ l, γhat l) ^ ((L : ℝ)⁻¹))
      = ((∏ l, γ l) ^ ((L : ℝ)⁻¹)) * ((∏ l, ρ l) ^ ((L : ℝ)⁻¹))
    rw [← Real.mul_rpow (Finset.prod_nonneg (fun l _ => (hγ l).le))
      (Finset.prod_nonneg (fun l _ => (hρ l).le)), ← Finset.prod_mul_distrib]
    congr 1
    apply Finset.prod_congr rfl
    intro l _
    rw [hγhat l]
    ring
  have hGMhat : 0 < GMhat := hGMhat_eq.symm ▸ mul_pos hGMγ hGMρ
  have h4half : ∀ x : ℝ, 0 < x → (4 : ℝ) ^ ((1 / 2 : ℝ) * Real.logb 2 x) = x := by
    intro x hx
    have h4eq : (4 : ℝ) = ((2 : ℝ) ^ (2 : ℝ)) := by norm_num
    rw [h4eq, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
    have he : (2 : ℝ) * ((1 / 2 : ℝ) * Real.logb 2 x) = Real.logb 2 x := by ring
    rw [he, Real.rpow_logb (by norm_num) (by norm_num) hx]
  have hterm_star : ∀ l, γ l * (4 : ℝ) ^ (-(R + (1 / 2 : ℝ) * Real.logb 2 (γ l / GMγ)))
      = GMγ * (4 : ℝ) ^ (-R) := by
    intro l
    have hx : (0 : ℝ) < γ l / GMγ := div_pos (hγ l) hGMγ
    have hinvγ : γ l * (γ l / GMγ)⁻¹ = GMγ := by
      field_simp [(hγ l).ne']
    calc γ l * (4 : ℝ) ^ (-(R + (1 / 2 : ℝ) * Real.logb 2 (γ l / GMγ)))
        = γ l * ((4 : ℝ) ^ (-R) * (γ l / GMγ)⁻¹) := by
          rw [show -(R + (1 / 2 : ℝ) * Real.logb 2 (γ l / GMγ))
              = -R + (-((1 / 2 : ℝ) * Real.logb 2 (γ l / GMγ))) by ring,
            Real.rpow_add (by norm_num : (0 : ℝ) < 4),
            Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4) ((1 / 2 : ℝ) * Real.logb 2 (γ l / GMγ)),
            h4half _ hx]
      _ = GMγ * (4 : ℝ) ^ (-R) := by
          have e : γ l * ((4 : ℝ) ^ (-R) * (γ l / GMγ)⁻¹)
              = (γ l * (γ l / GMγ)⁻¹) * (4 : ℝ) ^ (-R) := by ring
          rw [e, hinvγ]
  have hDstar : Dstar = (L : ℝ) * (GMγ * (4 : ℝ) ^ (-R)) := by
    show (∑ l, γ l * (4 : ℝ) ^ (-(R + (1 / 2 : ℝ) * Real.logb 2 (γ l / GMγ))))
      = (L : ℝ) * (GMγ * (4 : ℝ) ^ (-R))
    simp only [hterm_star, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hterm_p : ∀ l, γ l * (4 : ℝ) ^ (-(R + p * ((1 / 2 : ℝ) * Real.logb 2 (γhat l / GMhat))))
      = (GMγ * (4 : ℝ) ^ (-R)) * ((γ l / GMγ) ^ (1 - p) * (GMρ / ρ l) ^ p) := by
    intro l
    have ha : (0 : ℝ) < γ l / GMγ := div_pos (hγ l) hGMγ
    have hb : (0 : ℝ) < ρ l / GMρ := div_pos (hρ l) hGMρ
    have hx : (0 : ℝ) < γhat l / GMhat :=
      div_pos (by rw [hγhat l]; exact mul_pos (hρ l) (hγ l)) hGMhat
    have hxeq : γhat l / GMhat = (γ l / GMγ) * (ρ l / GMρ) := by
      rw [hGMhat_eq, hγhat l]
      field_simp
    have e1 : γ l * (γ l / GMγ) ^ (-p) = GMγ * (γ l / GMγ) ^ (1 - p) := by
      have hγGM : GMγ * (γ l / GMγ) = γ l := by
        rw [mul_comm]
        exact div_mul_cancel₀ _ hGMγ.ne'
      calc γ l * (γ l / GMγ) ^ (-p) = (GMγ * (γ l / GMγ)) * (γ l / GMγ) ^ (-p) := by
            rw [hγGM]
        _ = GMγ * ((γ l / GMγ) ^ (1 : ℝ) * (γ l / GMγ) ^ (-p)) := by
            rw [Real.rpow_one]; ring
        _ = GMγ * (γ l / GMγ) ^ (1 - p) := by
            rw [← Real.rpow_add ha, show (1 : ℝ) + (-p) = 1 - p by ring]
    have e2 : (ρ l / GMρ) ^ (-p) = (GMρ / ρ l) ^ p := by
      rw [Real.rpow_neg hb.le, ← Real.inv_rpow hb.le, inv_div]
    calc γ l * (4 : ℝ) ^ (-(R + p * ((1 / 2 : ℝ) * Real.logb 2 (γhat l / GMhat))))
        = γ l * ((4 : ℝ) ^ (-R)
            * (((γ l / GMγ) * (ρ l / GMρ)) ^ (-p))) := by
          rw [hxeq, show -(R + p * ((1 / 2 : ℝ) * Real.logb 2 ((γ l / GMγ) * (ρ l / GMρ))))
              = -R + ((1 / 2 : ℝ) * Real.logb 2 ((γ l / GMγ) * (ρ l / GMρ))) * (-p) by ring,
            Real.rpow_add (by norm_num : (0 : ℝ) < 4),
            Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 4), h4half _ (mul_pos ha hb)]
      _ = (GMγ * (4 : ℝ) ^ (-R)) * ((γ l / GMγ) ^ (1 - p) * (GMρ / ρ l) ^ p) := by
          rw [Real.mul_rpow ha.le hb.le, e2]
          have e3 : γ l * ((4 : ℝ) ^ (-R) * ((γ l / GMγ) ^ (-p) * (GMρ / ρ l) ^ p))
              = (γ l * (γ l / GMγ) ^ (-p)) * ((4 : ℝ) ^ (-R) * (GMρ / ρ l) ^ p) := by ring
          rw [e3, e1]
          ring
  have hDp : Dp = (GMγ * (4 : ℝ) ^ (-R))
      * ∑ l, (γ l / GMγ) ^ (1 - p) * (GMρ / ρ l) ^ p := by
    show (∑ l, γ l * (4 : ℝ) ^ (-(R + p * ((1 / 2 : ℝ) * Real.logb 2 (γhat l / GMhat)))))
      = (GMγ * (4 : ℝ) ^ (-R)) * ∑ l, (γ l / GMγ) ^ (1 - p) * (GMρ / ρ l) ^ p
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro l _
    exact hterm_p l
  set w : Fin L → ℝ := fun _ => (L : ℝ)⁻¹ with hw_def
  have hw : ∀ i, 0 < w i := fun _ => inv_pos.mpr hLpos
  have hw_sum : ∑ i : Fin L, w i = 1 := by
    simp [hw_def, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_inv_cancel₀ hLpos.ne']
  have hKγ : isoDefect w γ = ((∑ l, γ l) / (L : ℝ)) / GMγ := by
    unfold isoDefect weightedTrace weightedDet
    have htr : (∑ i, w i * γ i) = (∑ l, γ l) / (L : ℝ) := by
      rw [← Finset.mul_sum, div_eq_mul_inv, mul_comm]
    have hdet : (∏ i, (γ i) ^ (w i)) = GMγ := by
      simp only [hw_def]
      rw [← prod_rpow_eq Finset.univ γ ((L : ℝ)⁻¹) (fun i _ => (hγ i).le)]
    rw [htr, hdet]
  have hKρ : isoDefect w (fun l => (ρ l)⁻¹)
      = ((∑ l, (ρ l)⁻¹) / (L : ℝ)) * GMρ := by
    unfold isoDefect weightedTrace weightedDet
    have htr : (∑ i, w i * (ρ i)⁻¹) = (∑ l, (ρ l)⁻¹) / (L : ℝ) := by
      rw [← Finset.mul_sum, div_eq_mul_inv, mul_comm]
    have hdet : (∏ i, ((ρ i)⁻¹) ^ (w i)) = (GMρ)⁻¹ := by
      simp only [hw_def]
      rw [← prod_rpow_eq Finset.univ (fun i => (ρ i)⁻¹) ((L : ℝ)⁻¹)
        (fun i _ => inv_nonneg.mpr (hρ i).le), Finset.prod_inv_distrib,
        Real.inv_rpow (Finset.prod_nonneg (fun i _ => (hρ i).le))]
    rw [htr, hdet]
    field_simp
  have hsumγ : (∑ l, γ l / GMγ) = (L : ℝ) * isoDefect w γ := by
    rw [hKγ]
    have e1 : (∑ l, γ l / GMγ) = (∑ l, γ l) / GMγ := (Finset.sum_div Finset.univ γ GMγ).symm
    rw [e1]
    field_simp
  have hsumρ : (∑ l, GMρ / ρ l) = (L : ℝ) * isoDefect w (fun l => (ρ l)⁻¹) := by
    rw [hKρ]
    have e1 : (∑ l, GMρ / ρ l) = GMρ * ∑ l, (ρ l)⁻¹ := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro l _
      rw [div_eq_mul_inv]
    rw [e1]
    field_simp
  have hsum_bound : (∑ l, (γ l / GMγ) ^ (1 - p) * (GMρ / ρ l) ^ p)
      ≤ (1 - p) * ((L : ℝ) * isoDefect w γ) + p * ((L : ℝ) * isoDefect w (fun l => (ρ l)⁻¹)) := by
    rw [← hsumγ, ← hsumρ, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro l _
    have h := Real.geom_mean_le_arith_mean2_weighted (w₁ := 1 - p) (w₂ := p)
      (p₁ := γ l / GMγ) (p₂ := GMρ / ρ l)
      (by linarith) hp0 (div_pos (hγ l) hGMγ).le
      (div_pos hGMρ (hρ l)).le (by ring)
    exact h
  calc Dp = (GMγ * (4 : ℝ) ^ (-R))
        * ∑ l, (γ l / GMγ) ^ (1 - p) * (GMρ / ρ l) ^ p := hDp
    _ ≤ (GMγ * (4 : ℝ) ^ (-R))
        * ((1 - p) * ((L : ℝ) * isoDefect w γ)
          + p * ((L : ℝ) * isoDefect w (fun l => (ρ l)⁻¹))) :=
        mul_le_mul_of_nonneg_left hsum_bound
          (mul_nonneg hGMγ.le (Real.rpow_nonneg (by norm_num) _))
    _ = Dstar * ((1 - p) * isoDefect w γ + p * isoDefect w (fun l => (ρ l)⁻¹)) := by
        rw [hDstar]
        ring

/-! ### 1. Key Softmax Perturbation Bounds & Extreme-Value Bit-Width Lower Bound -/

/-- Softmax weight on a finite index set `Fin N`. -/
noncomputable def softmaxW {N : ℕ} (s : Fin N → ℝ) (i : Fin N) : ℝ :=
  Real.exp (s i) / ∑ j : Fin N, Real.exp (s j)

lemma softmaxW_pos {N : ℕ} [NeZero N] (s : Fin N → ℝ) (i : Fin N) :
    0 < softmaxW s i := by
  unfold softmaxW
  apply div_pos (Real.exp_pos _)
  exact Finset.sum_pos (fun j _ => Real.exp_pos (s j)) Finset.univ_nonempty

lemma softmaxW_nonneg {N : ℕ} (s : Fin N → ℝ) (i : Fin N) :
    0 ≤ softmaxW s i := by
  unfold softmaxW
  apply div_nonneg (le_of_lt (Real.exp_pos _))
  exact Finset.sum_nonneg (fun j _ => le_of_lt (Real.exp_pos (s j)))

lemma softmaxW_sum_one {N : ℕ} [NeZero N] (s : Fin N → ℝ) :
    ∑ i : Fin N, softmaxW s i = 1 := by
  unfold softmaxW
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (Finset.sum_pos (fun j _ => Real.exp_pos (s j)) Finset.univ_nonempty))

/-- **Exact Multiplicative Softmax Sensitivity to Key Logit Perturbation**:
If key quantization perturbs logits `s` to `s + δ` with `lo ≤ δ j ≤ hi` for all `j`,
then every attention weight satisfies
  `exp (-(hi - lo)) * softmaxW s i ≤ softmaxW (s + δ) i ≤ exp (hi - lo) * softmaxW s i`. -/
theorem softmax_multiplicative_bound {N : ℕ} [NeZero N]
    (s δ : Fin N → ℝ) (lo hi : ℝ)
    (hlo : ∀ j, lo ≤ δ j) (hhi : ∀ j, δ j ≤ hi) (i : Fin N) :
    Real.exp (-(hi - lo)) * softmaxW s i ≤ softmaxW (fun j => s j + δ j) i ∧
    softmaxW (fun j => s j + δ j) i ≤ Real.exp (hi - lo) * softmaxW s i := by
  have hZ : 0 < ∑ j : Fin N, Real.exp (s j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  have hZ' : 0 < ∑ j : Fin N, Real.exp (s j + δ j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  have hZ_le : ∑ j : Fin N, Real.exp (s j + δ j) ≤ Real.exp hi * ∑ j : Fin N, Real.exp (s j) := by
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro j _
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [hhi j])
  have hZ_ge : Real.exp lo * ∑ j : Fin N, Real.exp (s j) ≤ ∑ j : Fin N, Real.exp (s j + δ j) := by
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro j _
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [hlo j])
  unfold softmaxW
  constructor
  · -- Lower bound
    have hnum : Real.exp lo * Real.exp (s i) ≤ Real.exp (s i + δ i) := by
      rw [← Real.exp_add]
      exact Real.exp_le_exp.mpr (by linarith [hlo i])
    have hdiv1 : Real.exp lo * Real.exp (s i) / (Real.exp hi * ∑ j : Fin N, Real.exp (s j)) ≤
        Real.exp (s i + δ i) / ∑ j : Fin N, Real.exp (s j + δ j) := by
      apply div_le_div₀ (by positivity) hnum hZ' hZ_le
    have hrew : Real.exp (-(hi - lo)) * (Real.exp (s i) / ∑ j : Fin N, Real.exp (s j)) =
        Real.exp lo * Real.exp (s i) / (Real.exp hi * ∑ j : Fin N, Real.exp (s j)) := by
      have hexp : Real.exp (-(hi - lo)) = Real.exp lo / Real.exp hi := by
        rw [← Real.exp_sub]; ring_nf
      rw [hexp]
      field_simp
    linarith
  · -- Upper bound
    have hnum : Real.exp (s i + δ i) ≤ Real.exp hi * Real.exp (s i) := by
      rw [← Real.exp_add]
      exact Real.exp_le_exp.mpr (by linarith [hhi i])
    have hdiv2 : Real.exp (s i + δ i) / ∑ j : Fin N, Real.exp (s j + δ j) ≤
        Real.exp hi * Real.exp (s i) / (Real.exp lo * ∑ j : Fin N, Real.exp (s j)) := by
      apply div_le_div₀ (by positivity) hnum (by positivity) hZ_ge
    have hrew : Real.exp (hi - lo) * (Real.exp (s i) / ∑ j : Fin N, Real.exp (s j)) =
        Real.exp hi * Real.exp (s i) / (Real.exp lo * ∑ j : Fin N, Real.exp (s j)) := by
      rw [Real.exp_sub]
      field_simp
    linarith

/-! ### 2. Value Convexity Contraction & N-Independence -/

/-- **Per-Coordinate Value Convexity Bound (Zero N-Dependence)**:
For any simplex attention weights `α` (`α i ≥ 0`, `∑ α i = 1`), if every token's value
error is bounded by `|v̂ i - v i| ≤ ε_V`, then the attention output error is bounded by `ε_V`
regardless of context length `N`. -/
theorem value_coord_convex_bound {N : ℕ}
    (α v v_hat : Fin N → ℝ) (ε_V : ℝ)
    (hα_nonneg : ∀ i, 0 ≤ α i) (hα_sum : ∑ i : Fin N, α i = 1)
    (herr : ∀ i, |v_hat i - v i| ≤ ε_V) :
    |∑ i : Fin N, α i * v_hat i - ∑ i : Fin N, α i * v i| ≤ ε_V := by
  have hdiff : ∑ i : Fin N, α i * v_hat i - ∑ i : Fin N, α i * v i =
      ∑ i : Fin N, α i * (v_hat i - v i) := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hdiff]
  calc |∑ i : Fin N, α i * (v_hat i - v i)|
      ≤ ∑ i : Fin N, |α i * (v_hat i - v i)| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i : Fin N, α i * |v_hat i - v i| := by
        apply Finset.sum_congr rfl
        intro i _
        rw [abs_mul, abs_of_nonneg (hα_nonneg i)]
    _ ≤ ∑ i : Fin N, α i * ε_V := by
        apply Finset.sum_le_sum
        intro i _
        exact mul_le_mul_of_nonneg_left (herr i) (hα_nonneg i)
    _ = (∑ i : Fin N, α i) * ε_V := by rw [← Finset.sum_mul]
    _ = ε_V := by rw [hα_sum, one_mul]

/-- **Jensen `ℓ₂²` Contraction for Convex Combinations (Scalar Form)**:
`(∑ i, α i * e i)² ≤ ∑ i, α i * (e i)²` for any probability distribution `α`. -/
theorem simplex_sq_jensen {N : ℕ}
    (α e : Fin N → ℝ)
    (hα_nonneg : ∀ i, 0 ≤ α i) (hα_sum : ∑ i : Fin N, α i = 1) :
    (∑ i : Fin N, α i * e i) ^ 2 ≤ ∑ i : Fin N, α i * (e i) ^ 2 := by
  -- Proof via weighted Cauchy-Schwarz: (∑ √α_i * (√α_i e_i))² ≤ (∑ α_i)(∑ α_i e_i²)
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun i : Fin N => Real.sqrt (α i))
    (fun i : Fin N => Real.sqrt (α i) * e i)
  have hlhs : ∑ i : Fin N, Real.sqrt (α i) * (Real.sqrt (α i) * e i) = ∑ i : Fin N, α i * e i := by
    apply Finset.sum_congr rfl
    intro i _
    rw [← mul_assoc, Real.mul_self_sqrt (hα_nonneg i)]
  have hrhs1 : ∑ i : Fin N, (Real.sqrt (α i)) ^ 2 = 1 := by
    have : ∑ i : Fin N, (Real.sqrt (α i)) ^ 2 = ∑ i : Fin N, α i := by
      apply Finset.sum_congr rfl
      intro i _
      exact Real.sq_sqrt (hα_nonneg i)
    rw [this, hα_sum]
  have hrhs2 : ∑ i : Fin N, (Real.sqrt (α i) * e i) ^ 2 = ∑ i : Fin N, α i * (e i) ^ 2 := by
    apply Finset.sum_congr rfl
    intro i _
    rw [mul_pow, Real.sq_sqrt (hα_nonneg i)]
  rw [hlhs, hrhs1, hrhs2, one_mul] at hcs
  exact hcs

/-- **Euclidean `ℓ₂²` Value Error Contraction (Zero N-Dependence)**:
If every token's value vector quantization error satisfies `∑_d (v̂ i d - v i d)² ≤ ε_V²`,
then the attention output's squared Euclidean error is at most `ε_V²` for ANY context length `N`. -/
theorem value_l2_sq_convex_bound {N D : ℕ}
    (α : Fin N → ℝ) (v v_hat : Fin N → Fin D → ℝ) (ε_V_sq : ℝ)
    (hα_nonneg : ∀ i, 0 ≤ α i) (hα_sum : ∑ i : Fin N, α i = 1)
    (herr : ∀ i, ∑ d : Fin D, (v_hat i d - v i d) ^ 2 ≤ ε_V_sq) :
    ∑ d : Fin D, (∑ i : Fin N, α i * v_hat i d - ∑ i : Fin N, α i * v i d) ^ 2 ≤ ε_V_sq := by
  have h1 : ∀ d : Fin D,
      (∑ i : Fin N, α i * v_hat i d - ∑ i : Fin N, α i * v i d) ^ 2 ≤
        ∑ i : Fin N, α i * (v_hat i d - v i d) ^ 2 := by
    intro d
    have hdiff : ∑ i : Fin N, α i * v_hat i d - ∑ i : Fin N, α i * v i d =
        ∑ i : Fin N, α i * (v_hat i d - v i d) := by
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hdiff]
    exact simplex_sq_jensen α (fun i => v_hat i d - v i d) hα_nonneg hα_sum
  calc ∑ d : Fin D, (∑ i : Fin N, α i * v_hat i d - ∑ i : Fin N, α i * v i d) ^ 2
      ≤ ∑ d : Fin D, ∑ i : Fin N, α i * (v_hat i d - v i d) ^ 2 :=
        Finset.sum_le_sum (fun d _ => h1 d)
    _ = ∑ i : Fin N, ∑ d : Fin D, α i * (v_hat i d - v i d) ^ 2 := Finset.sum_comm
    _ = ∑ i : Fin N, α i * (∑ d : Fin D, (v_hat i d - v i d) ^ 2) := by
        apply Finset.sum_congr rfl; intro i _; rw [← Finset.mul_sum]
    _ ≤ ∑ i : Fin N, α i * ε_V_sq := by
        apply Finset.sum_le_sum; intro i _
        exact mul_le_mul_of_nonneg_left (herr i) (hα_nonneg i)
    _ = (∑ i : Fin N, α i) * ε_V_sq := by rw [← Finset.sum_mul]
    _ = ε_V_sq := by rw [hα_sum, one_mul]

/-- **Coupled Key-Value Attention Error Decomposition**:
Separates total output drift into (1) Key-driven `ℓ₁` weight error times value magnitude
and (2) Value-driven convex quantization error. -/
theorem coupled_kv_error_decomposition {N : ℕ}
    (α α_hat v v_hat : Fin N → ℝ)
    (hα_hat_nonneg : ∀ i, 0 ≤ α_hat i) :
    |∑ i : Fin N, α_hat i * v_hat i - ∑ i : Fin N, α i * v i| ≤
      (∑ i : Fin N, |α_hat i - α i| * |v i|) +
      (∑ i : Fin N, α_hat i * |v_hat i - v i|) := by
  have hsplit : ∑ i : Fin N, α_hat i * v_hat i - ∑ i : Fin N, α i * v i =
      (∑ i : Fin N, (α_hat i - α i) * v i) + (∑ i : Fin N, α_hat i * (v_hat i - v i)) := by
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hsplit]
  have htri := abs_add_le (∑ i : Fin N, (α_hat i - α i) * v i) (∑ i : Fin N, α_hat i * (v_hat i - v i))
  have hb1 : |∑ i : Fin N, (α_hat i - α i) * v i| ≤ ∑ i : Fin N, |α_hat i - α i| * |v i| := by
    calc |∑ i : Fin N, (α_hat i - α i) * v i|
        ≤ ∑ i : Fin N, |(α_hat i - α i) * v i| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ i : Fin N, |α_hat i - α i| * |v i| := by
          apply Finset.sum_congr rfl; intro i _; rw [abs_mul]
  have hb2 : |∑ i : Fin N, α_hat i * (v_hat i - v i)| ≤ ∑ i : Fin N, α_hat i * |v_hat i - v i| := by
    calc |∑ i : Fin N, α_hat i * (v_hat i - v i)|
        ≤ ∑ i : Fin N, |α_hat i * (v_hat i - v i)| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ i : Fin N, α_hat i * |v_hat i - v i| := by
          apply Finset.sum_congr rfl; intro i _; rw [abs_mul, abs_of_nonneg (hα_hat_nonneg i)]
  linarith

/-! ### 3. Orthonormal FWHT-256 Invariance & Head-RMS Conservation -/

/-- **Orthonormal Transform Inner-Product & Norm Invariance**:
Any matrix `H : Matrix (Fin D) (Fin D) ℝ` with `Hᵀ * H = 1` (such as normalized FWHT-256)
preserves all inner products `⟨Hq, Hk⟩ = ⟨q, k⟩` and Euclidean norms `‖Hv‖₂² = ‖v‖₂²`. -/
theorem orthonormal_dot_and_norm_invariance {D : ℕ}
    (H : Matrix (Fin D) (Fin D) ℝ) (hH : Hᵀ * H = 1)
    (q k v : Fin D → ℝ) :
    dotProduct (H *ᵥ q) (H *ᵥ k) = dotProduct q k ∧
    dotProduct (H *ᵥ v) (H *ᵥ v) = dotProduct v v := by
  have hdot : ∀ a b : Fin D → ℝ, dotProduct (H *ᵥ a) (H *ᵥ b) = dotProduct a b := by
    intro a b
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hH, Matrix.one_mulVec]
  exact ⟨hdot q k, hdot v v⟩

/-- **Exact Linear Pullback of Rotated Value Quantization Error**:
If `Hᵀ * H = 1` and `H * H = 1` (symmetric orthogonal involution like FWHT-256), then rotating
the attention output back by `H` recovers the exact unrotated attention output plus `H` applied
to the convex combination of value errors, with identical `ℓ₂²` norm. -/
theorem fwht_value_error_pullback {N D : ℕ}
    (H : Matrix (Fin D) (Fin D) ℝ) (hH_orth : Hᵀ * H = 1) (hH_inv : H * H = 1)
    (α : Fin N → ℝ) (v e : Fin N → Fin D → ℝ) :
    let o_exact : Fin D → ℝ := fun d => ∑ i : Fin N, α i * v i d
    let o_rot_hat : Fin D → ℝ := fun d => ∑ i : Fin N, α i * ((H *ᵥ v i) d + e i d)
    let err_rot : Fin D → ℝ := fun d => ∑ i : Fin N, α i * e i d
    (H *ᵥ o_rot_hat) - o_exact = H *ᵥ err_rot ∧
    dotProduct ((H *ᵥ o_rot_hat) - o_exact) ((H *ᵥ o_rot_hat) - o_exact) =
      dotProduct err_rot err_rot := by
  intro o_exact o_rot_hat err_rot
  have hlin : H *ᵥ o_rot_hat = o_exact + H *ᵥ err_rot := by
    ext d
    change ∑ j : Fin D, H d j * o_rot_hat j = o_exact d + ∑ j : Fin D, H d j * err_rot j
    dsimp only [o_rot_hat, o_exact, err_rot]
    have h1 : ∑ j : Fin D, H d j * ∑ i : Fin N, α i * ((H *ᵥ v i) j + e i j) =
        ∑ i : Fin N, α i * (∑ j : Fin D, H d j * (H *ᵥ v i) j) +
        ∑ j : Fin D, H d j * ∑ i : Fin N, α i * e i j := by
      have hexp : ∀ j : Fin D,
          H d j * ∑ i : Fin N, α i * ((H *ᵥ v i) j + e i j) =
          (∑ i : Fin N, α i * (H d j * (H *ᵥ v i) j)) + H d j * ∑ i : Fin N, α i * e i j := by
        intro j
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro i _
        ring
      simp_rw [hexp]
      rw [Finset.sum_add_distrib, Finset.sum_comm]
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      rw [← Finset.mul_sum]
    rw [h1]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    have hHH : ∑ j : Fin D, H d j * (H *ᵥ v i) j = v i d := by
      change (H *ᵥ (H *ᵥ v i)) d = v i d
      rw [Matrix.mulVec_mulVec, hH_inv, Matrix.one_mulVec]
    rw [hHH]
  have hsub : (H *ᵥ o_rot_hat) - o_exact = H *ᵥ err_rot := by
    rw [hlin, add_sub_cancel_left]
  refine ⟨hsub, ?_⟩
  rw [hsub]
  exact (orthonormal_dot_and_norm_invariance H hH_orth err_rot err_rot err_rot).2


/-! ### 5. Per-Row Q8 Indexer 1-Lipschitz ReLU Bound & Top-k Margin Preservation -/

/-- QSA 4-head ReLU indexer score for a single pooled block key `y : Fin D → ℝ`. -/
def idxBlockScore {H D : ℕ} (q : Fin H → Fin D → ℝ) (y : Fin D → ℝ) : ℝ :=
  ∑ h : Fin H, max 0 (∑ d : Fin D, q h d * y d)

lemma max_zero_lipschitz (a b : ℝ) : |max 0 a - max 0 b| ≤ |a - b| := by
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b
  · rw [max_eq_right ha, max_eq_right hb]
  · push Not at hb
    rw [max_eq_right ha, max_eq_left (le_of_lt hb), sub_zero, abs_of_nonneg ha,
        abs_of_nonneg (by linarith)]
    linarith
  · push Not at ha
    rw [max_eq_left (le_of_lt ha), max_eq_right hb, zero_sub, abs_neg, abs_of_nonneg hb,
        abs_of_neg (by linarith : a - b < 0)]
    linarith
  · push Not at ha hb
    rw [max_eq_left (le_of_lt ha), max_eq_left (le_of_lt hb), sub_self, abs_zero]
    exact abs_nonneg _

/-- **Per-Row Q8 Indexer Score Perturbation Bound**:
If per-row INT8 quantization approximates pooled key `y` by `ŷ` with per-coordinate error
`|y d - ŷ d| ≤ s / 2` (where `s = ‖y‖_∞ / 127`), then the 4-head ReLU block score error is
strictly bounded by `(s / 2) * ∑_h ∑_d |q h d|`. -/
theorem idx_q8_score_error_bound {H D : ℕ}
    (q : Fin H → Fin D → ℝ) (y y_hat : Fin D → ℝ) (s : ℝ)
    (herr : ∀ d, |y d - y_hat d| ≤ s / 2) :
    |idxBlockScore q y - idxBlockScore q y_hat| ≤
      (s / 2) * ∑ h : Fin H, ∑ d : Fin D, |q h d| := by
  unfold idxBlockScore
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  calc |∑ h : Fin H, (max 0 (∑ d : Fin D, q h d * y d) - max 0 (∑ d : Fin D, q h d * y_hat d))|
      ≤ ∑ h : Fin H, |max 0 (∑ d : Fin D, q h d * y d) - max 0 (∑ d : Fin D, q h d * y_hat d)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ h : Fin H, |∑ d : Fin D, q h d * y d - ∑ d : Fin D, q h d * y_hat d| :=
        Finset.sum_le_sum (fun h _ => max_zero_lipschitz _ _)
    _ ≤ ∑ h : Fin H, (s / 2) * ∑ d : Fin D, |q h d| := by
        apply Finset.sum_le_sum
        intro h _
        rw [← Finset.sum_sub_distrib, Finset.mul_sum]
        calc |∑ d : Fin D, (q h d * y d - q h d * y_hat d)|
            ≤ ∑ d : Fin D, |q h d * y d - q h d * y_hat d| := Finset.abs_sum_le_sum_abs _ _
          _ = ∑ d : Fin D, |q h d| * |y d - y_hat d| := by
              apply Finset.sum_congr rfl; intro d _
              rw [← mul_sub, abs_mul]
          _ ≤ ∑ d : Fin D, (s / 2) * |q h d| := by
              apply Finset.sum_le_sum; intro d _
              rw [mul_comm (s / 2)]
              exact mul_le_mul_of_nonneg_left (herr d) (abs_nonneg _)

/-- **Exact Top-k Ranking Preservation Under Q8 Indexer Quantization**:
If needle block `y*` beats competitor block `y` by more than `2 * ε`, and both blocks have
score perturbation at most `ε`, then `idxBlockScore q ŷ* > idxBlockScore q ŷ`. -/
theorem idx_q8_preserves_ranking {H D : ℕ}
    (q : Fin H → Fin D → ℝ) (y_star y_star_hat y y_hat : Fin D → ℝ) (ε : ℝ)
    (h1 : |idxBlockScore q y_star - idxBlockScore q y_star_hat| ≤ ε)
    (h2 : |idxBlockScore q y - idxBlockScore q y_hat| ≤ ε)
    (hmargin : 2 * ε < idxBlockScore q y_star - idxBlockScore q y) :
    idxBlockScore q y_hat < idxBlockScore q y_star_hat := by
  have ha := (abs_le.mp h1).2
  have hb := (abs_le.mp h2).1
  linarith

/-! ### 6. Exact 1M-Token VRAM Byte Accounting Certificate (Qwen4-35B-A3B) -/

/-- Exact QSA KV + indexer byte count at `N = 1,048,576`, `L = 10`, `H_kv = 2`, `R = 4`. -/
def qsaBytes1M (kBytesPerHead vBytesPerHead idxBytesPerBlock : ℕ) : ℕ :=
  let L := 10
  let N := 1048576
  let H_kv := 2
  let blocks := N / 4
  L * (N * H_kv * (kBytesPerHead + vBytesPerHead) + blocks * idxBytesPerBlock)

/-- **Exact 1M-Token Memory Savings Certificate**:
1. Original `q4_0` KV (`144 + 144 B/head`) + FP32 indexer (`512 B/block`) = `7,381,975,040` bytes (`6.875 GiB`).
2. `AKVQ-1M` (`144 B` K4 + `68 B` V2-Voronoi + `132 B` Q8-scaled indexer) = `4,791,992,320` bytes (`4.463 GiB`).
3. Strictly saves `2,589,982,720` bytes (`> 2.41 GiB`), bringing total QSA state including shared
   FP32 RoPE (`268,435,456` bytes) + page tables (`< 16 MiB`) strictly below the `4.80 GiB`
   in-VRAM ceiling with all `10,240` experts and MTP active on a 24 GB RTX 3090. -/
theorem akvq_1m_memory_certificate :
    qsaBytes1M 144 144 512 = 7381975040 ∧
    qsaBytes1M 144 68 132 = 4791992320 ∧
    qsaBytes1M 144 144 512 - qsaBytes1M 144 68 132 = 2589982720 ∧
    qsaBytes1M 144 68 132 + 268435456 + 16777216 < 5153960755 := by
  unfold qsaBytes1M
  norm_num





/-! ### 7. Exact All-Rate Reverse Water-Filling Pareto Manifold `θ ↦ (R(θ), D(θ))` -/

/-- **Exact All-Rate Reverse Water-Filling Pareto Surface (Zero High-Rate Approximation)**:
For ANY positive spectrum `lam : Fin M → ℝ` (`lam i > 0`) and ANY continuous water level `θ > 0`,
define the exact Shannon Gaussian reverse water-filling allocation:
  `d*(θ)_i = min(lam i, θ)`  (exact error covariance eigenvalue — isotropic `θ` on active support),
  `r*(θ)_i = (1/2) log₂(lam i / d*(θ)_i)`  (exact rate in bits, zero on pruned modes `lam i ≤ θ`).
Then:
  1. **Feasibility & Active/Pruned Dichotomy:** `0 < d*(θ)_i ≤ lam i`, `0 ≤ r*(θ)_i`;
     `lam i ≤ θ → d*(θ)_i = lam i ∧ r*(θ)_i = 0`; `θ < lam i → d*(θ)_i = θ ∧ 0 < r*(θ)_i`.
  2. **Global Optimality Across ALL Rates:** For EVERY feasible distortion vector `d : Fin M → ℝ`
     with `0 < d i ≤ lam i` satisfying the rate budget `∑ i, (1/2) log₂(lam i / d i) ≤ ∑ i, r*(θ)_i`,
       `∑ i, d*(θ)_i ≤ ∑ i, d i`,
     with equality if and only if `∀ i, d i = d*(θ)_i`.
  3. **Continuous Pareto Wall Monotonicity:** As the water level increases (`0 < θ₁ ≤ θ₂`),
     total distortion increases (`D(θ₁) ≤ D(θ₂)`) while total rate decreases (`R(θ₂) ≤ R(θ₁)`). -/
theorem exact_all_rate_reverse_waterfilling {M : ℕ}
    (lam : Fin M → ℝ) (hlam : ∀ i, 0 < lam i) (θ : ℝ) (hθ : 0 < θ) :
    let dStar : ℝ → Fin M → ℝ := fun t i => min (lam i) t
    let rStar : ℝ → Fin M → ℝ := fun t i => (1 / 2 : ℝ) * Real.logb 2 (lam i / dStar t i)
    -- (1) Feasibility & mode dichotomy
    (∀ i, 0 < dStar θ i ∧ dStar θ i ≤ lam i ∧ 0 ≤ rStar θ i) ∧
    (∀ i, lam i ≤ θ → dStar θ i = lam i ∧ rStar θ i = 0) ∧
    (∀ i, θ < lam i → dStar θ i = θ ∧ 0 < rStar θ i) ∧
    -- (2) Exact global optimality & uniqueness across ALL rates (zero high-rate assumption)
    (∀ d : Fin M → ℝ,
      (∀ i, 0 < d i ∧ d i ≤ lam i) →
      (∑ i : Fin M, (1 / 2 : ℝ) * Real.logb 2 (lam i / d i)) ≤ ∑ i : Fin M, rStar θ i →
      (∑ i : Fin M, dStar θ i) ≤ ∑ i : Fin M, d i ∧
      ((∑ i : Fin M, dStar θ i) = ∑ i : Fin M, d i ↔ ∀ i, d i = dStar θ i)) ∧
    -- (3) Monotonicity along the continuous Pareto surface θ ↦ (R(θ), D(θ))
    (∀ θ₁ θ₂ : ℝ, 0 < θ₁ → θ₁ ≤ θ₂ →
      (∑ i : Fin M, dStar θ₁ i) ≤ (∑ i : Fin M, dStar θ₂ i) ∧
      (∑ i : Fin M, rStar θ₂ i) ≤ (∑ i : Fin M, rStar θ₁ i)) := by
  intro dStar rStar
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hd_pos : ∀ t : ℝ, 0 < t → ∀ i, 0 < dStar t i := fun t ht i => lt_min (hlam i) ht
  have hd_le : ∀ t : ℝ, ∀ i, dStar t i ≤ lam i := fun t i => min_le_left (lam i) t
  have hr_nonneg : ∀ t : ℝ, 0 < t → ∀ i, 0 ≤ rStar t i := by
    intro t ht i
    dsimp only [rStar, Real.logb]
    have hge1 : 1 ≤ lam i / dStar t i := (one_le_div (hd_pos t ht i)).mpr (hd_le t i)
    exact mul_nonneg (by norm_num) (div_nonneg (Real.log_nonneg hge1) hlog2_pos.le)
  -- Key pointwise Lagrangian inequality: θ * log(d i / dStar θ i) ≤ d i - dStar θ i
  -- with equality iff d i = dStar θ i.
  have hpt : ∀ (d : Fin M → ℝ), (∀ i, 0 < d i ∧ d i ≤ lam i) → ∀ i,
      θ * Real.log (d i / dStar θ i) ≤ d i - dStar θ i ∧
      (θ * Real.log (d i / dStar θ i) = d i - dStar θ i ↔ d i = dStar θ i) := by
    intro d hd i
    have hdi_pos : 0 < d i := (hd i).1
    have hdi_le : d i ≤ lam i := (hd i).2
    have hds_pos : 0 < dStar θ i := hd_pos θ hθ i
    have hrat_pos : 0 < d i / dStar θ i := div_pos hdi_pos hds_pos
    have hlog_le : Real.log (d i / dStar θ i) ≤ d i / dStar θ i - 1 :=
      Real.log_le_sub_one_of_pos hrat_pos
    by_cases hcase : lam i ≤ θ
    · have hds_eq : dStar θ i = lam i := min_eq_left hcase
      have hrat_le1 : d i / dStar θ i ≤ 1 := by
        rw [hds_eq]; exact (div_le_one (hlam i)).mpr hdi_le
      have hsub_nonpos : d i / dStar θ i - 1 ≤ 0 := by linarith
      have hstep1 : θ * Real.log (d i / dStar θ i) ≤ θ * (d i / dStar θ i - 1) :=
        mul_le_mul_of_nonneg_left hlog_le hθ.le
      have hstep2 : θ * (d i / dStar θ i - 1) ≤ dStar θ i * (d i / dStar θ i - 1) := by
        have hle_ds : dStar θ i ≤ θ := by rw [hds_eq]; exact hcase
        nlinarith
      have hstep3 : dStar θ i * (d i / dStar θ i - 1) = d i - dStar θ i := by
        field_simp [hds_pos.ne']
      refine ⟨by linarith, ?_⟩
      constructor
      · intro heq
        have hlog_eq : Real.log (d i / dStar θ i) = d i / dStar θ i - 1 := by
          have : θ * Real.log (d i / dStar θ i) = θ * (d i / dStar θ i - 1) := by linarith
          exact mul_left_cancel₀ hθ.ne' this
        have hrat1 : d i / dStar θ i = 1 := by
          by_contra hne
          have hstrict := Real.log_lt_sub_one_of_pos hrat_pos hne
          linarith
        exact (div_eq_one_iff_eq hds_pos.ne').mp hrat1
      · intro heq; rw [heq, div_self hds_pos.ne', Real.log_one, mul_zero, sub_self]
    · push Not at hcase
      have hds_eq : dStar θ i = θ := min_eq_right hcase.le
      have hstep : θ * Real.log (d i / dStar θ i) ≤ θ * (d i / dStar θ i - 1) :=
        mul_le_mul_of_nonneg_left hlog_le hθ.le
      have hstep3 : θ * (d i / dStar θ i - 1) = d i - dStar θ i := by
        rw [hds_eq]; field_simp [hθ.ne']
      refine ⟨by linarith, ?_⟩
      constructor
      · intro heq
        have hlog_eq : Real.log (d i / dStar θ i) = d i / dStar θ i - 1 := by
          have : θ * Real.log (d i / dStar θ i) = θ * (d i / dStar θ i - 1) := by linarith
          exact mul_left_cancel₀ hθ.ne' this
        have hrat1 : d i / dStar θ i = 1 := by
          by_contra hne
          have hstrict := Real.log_lt_sub_one_of_pos hrat_pos hne
          linarith
        exact (div_eq_one_iff_eq hds_pos.ne').mp hrat1
      · intro heq; rw [heq, div_self hds_pos.ne', Real.log_one, mul_zero, sub_self]
  refine ⟨fun i => ⟨hd_pos θ hθ i, hd_le θ i, hr_nonneg θ hθ i⟩, ?_, ?_, ?_, ?_⟩
  · -- (1a) Pruned mode
    intro i hle
    have hds : dStar θ i = lam i := min_eq_left hle
    refine ⟨hds, ?_⟩
    dsimp only [rStar]; rw [hds, div_self (hlam i).ne', Real.logb_one, mul_zero]
  · -- (1b) Active mode
    intro i hlt
    have hds : dStar θ i = θ := min_eq_right hlt.le
    refine ⟨hds, ?_⟩
    dsimp only [rStar, Real.logb]; rw [hds]
    have hgt1 : 1 < lam i / θ := (one_lt_div hθ).mpr hlt
    exact mul_pos (by norm_num) (div_pos (Real.log_pos hgt1) hlog2_pos)
  · -- (2) Global optimality & uniqueness
    intro d hd hrate
    have hlog_nonneg : 0 ≤ ∑ i : Fin M, Real.log (d i / dStar θ i) := by
      have hdiff_rate :
          (∑ i : Fin M, rStar θ i) - (∑ i : Fin M, (1 / 2 : ℝ) * Real.logb 2 (lam i / d i)) =
          (∑ i : Fin M, Real.log (d i / dStar θ i)) / (2 * Real.log 2) := by
        rw [← Finset.sum_sub_distrib, Finset.sum_div]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        dsimp only [rStar, Real.logb]
        have hdi_pos : 0 < d i := (hd i).1
        have hds_pos : 0 < dStar θ i := hd_pos θ hθ i
        rw [Real.log_div (hlam i).ne' hds_pos.ne', Real.log_div (hlam i).ne' hdi_pos.ne',
            Real.log_div hdi_pos.ne' hds_pos.ne']
        field_simp [hlog2_pos.ne']; ring
      have hnn : 0 ≤ (∑ i : Fin M, Real.log (d i / dStar θ i)) / (2 * Real.log 2) := by linarith
      exact (div_nonneg_iff.mp hnn).elim (fun h => h.1) (fun h => by linarith)
    have hsum_le : ∑ i : Fin M, θ * Real.log (d i / dStar θ i) ≤ ∑ i : Fin M, (d i - dStar θ i) :=
      Finset.sum_le_sum (fun i _ => (hpt d hd i).1)
    have hmul_nn : 0 ≤ ∑ i : Fin M, θ * Real.log (d i / dStar θ i) := by
      rw [← Finset.mul_sum]; exact mul_nonneg hθ.le hlog_nonneg
    rw [Finset.sum_sub_distrib] at hsum_le
    refine ⟨by linarith, ?_⟩
    constructor
    · intro heq
      have hsum_eq : ∑ i : Fin M, (d i - dStar θ i - θ * Real.log (d i / dStar θ i)) = 0 := by
        rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib]
        linarith
      have hnonneg_each : ∀ i ∈ (Finset.univ : Finset (Fin M)),
          0 ≤ d i - dStar θ i - θ * Real.log (d i / dStar θ i) := fun i _ => by linarith [(hpt d hd i).1]
      have hzero_each := (Finset.sum_eq_zero_iff_of_nonneg hnonneg_each).mp hsum_eq
      intro i
      have hi := hzero_each i (Finset.mem_univ i)
      exact (hpt d hd i).2.mp (by linarith)
    · intro hall; exact Finset.sum_congr rfl (fun i _ => (hall i).symm)
  · -- (3) Monotonicity in θ
    intro θ₁ θ₂ hθ₁ h12
    have hθ₂ : 0 < θ₂ := lt_of_lt_of_le hθ₁ h12
    constructor
    · exact Finset.sum_le_sum (fun i _ => min_le_min_left (lam i) h12)
    · refine Finset.sum_le_sum (fun i _ => ?_)
      dsimp only [rStar, Real.logb]
      have hd1_pos : 0 < dStar θ₁ i := hd_pos θ₁ hθ₁ i
      have hd2_pos : 0 < dStar θ₂ i := hd_pos θ₂ hθ₂ i
      have hd_le12 : dStar θ₁ i ≤ dStar θ₂ i := min_le_min_left (lam i) h12
      have hdiv_le : lam i / dStar θ₂ i ≤ lam i / dStar θ₁ i :=
        div_le_div_of_nonneg_left (hlam i).le hd1_pos hd_le12
      have hlog_le : Real.log (lam i / dStar θ₂ i) ≤ Real.log (lam i / dStar θ₁ i) :=
        Real.log_le_log (div_pos (hlam i) hd2_pos) hdiv_le
      exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hlog_le hlog2_pos.le) (by norm_num)


end OPQ.SpectralWaterFilling
