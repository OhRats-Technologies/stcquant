/-
  STCQuant/EnergyFlowMorphisms.lean
  Formal unification of the three orthogonal energy-flow morphisms on the STCQuant Pareto wall:
    1. Morphism A (Spatial / Intra-Vector): Two-Tier Sparse-to-Sphere Water-Filling
       - Exact weighted AM-GM lower bound and attainment
       - Rate-invariant strict dominance iff compaction gain exceeds mask tax 4^{R_mask}
       - Isotropic impossibility (Dead End #14: eta = 1 - rho => compaction gain = 1)
    2. Morphism B (Temporal / Inter-Token): 4-Token Haar Orthogonal Bijection
       - Exact energy conservation and 4-band water-filling gain
    3. Morphism C (Metric / Weight-Hessian): Zero-Storage Composite Butterfly Mixer
       - Exact orthogonality Q_butterfly^T * Q_butterfly = 1 for arbitrary composite n = r * B
    4. Unified Multi-Axis Pareto Wall Factorization
       - Multiplicative separation of codebook, spatial, temporal, and metric gains
    5. Global Self-Auto-Compression KL-Scaling Frontier
       - Parameter-weighted reverse water-filling lower bound and attainment
       - Minimum bitwidth law for target KL divergence and domain-shift certificate
       - Analytic bottleneck rate gap under equal per-tensor residual sensitivity
-/
import Mathlib
import STCQuant.SpectralWaterFilling

namespace STCQuant.EnergyFlowMorphisms

open Matrix Finset Real
open OPQ.SpectralWaterFilling

/-! ### 1. Morphism A: Two-Tier Sparse-to-Sphere Water-Filling -/

/-- Energy-flow compaction factor `((1 - η) / ρ)^ρ * (η / (1 - ρ))^(1 - ρ)` for active
coordinate fraction `ρ ∈ (0, 1)` and tail energy fraction `η ∈ (0, 1)`. -/
noncomputable def compactionFactor (ρ η : ℝ) : ℝ :=
  ((1 - η) / ρ) ^ ρ * (η / (1 - ρ)) ^ (1 - ρ)

/-- The compaction factor is strictly positive on `(0, 1) × (0, 1)`. -/
theorem compactionFactor_pos {ρ η : ℝ} (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hη0 : 0 < η) (hη1 : η < 1) : 0 < compactionFactor ρ η := by
  unfold compactionFactor
  exact mul_pos
    (Real.rpow_pos_of_pos (div_pos (sub_pos.mpr hη1) hρ0) _)
    (Real.rpow_pos_of_pos (div_pos hη0 (sub_pos.mpr hρ1)) _)

/-- **Two-tier water-filling lower bound**: for any active fraction `ρ ∈ (0, 1)`, tail energy
`η ∈ (0, 1)`, and any rate split `(b₁, b₂)` satisfying `ρ b₁ + (1 - ρ) b₂ = R - R_mask`,
the two-sphere distortion is bounded below by `compactionFactor ρ η * 4^{-(R - R_mask)}`. -/
theorem twoTier_waterfilling_lower_bound {ρ η R R_mask b₁ b₂ : ℝ}
    (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (hη0 : 0 < η) (hη1 : η < 1)
    (hbud : ρ * b₁ + (1 - ρ) * b₂ = R - R_mask) :
    compactionFactor ρ η * (4 : ℝ) ^ (-(R - R_mask)) ≤
      (1 - η) * (4 : ℝ) ^ (-b₁) + η * (4 : ℝ) ^ (-b₂) := by
  have h1ρ : 0 < 1 - ρ := sub_pos.mpr hρ1
  have h1η : 0 < 1 - η := sub_pos.mpr hη1
  have h4 : (0 : ℝ) < 4 := by norm_num
  have h1 : 0 ≤ (1 - η) / ρ * (4 : ℝ) ^ (-b₁) :=
    (mul_pos (div_pos h1η hρ0) (Real.rpow_pos_of_pos h4 _)).le
  have h2 : 0 ≤ η / (1 - ρ) * (4 : ℝ) ^ (-b₂) :=
    (mul_pos (div_pos hη0 h1ρ) (Real.rpow_pos_of_pos h4 _)).le
  have hamgm := Real.geom_mean_le_arith_mean2_weighted hρ0.le h1ρ.le h1 h2 (by ring)
  have hmul1 : ρ * ((1 - η) / ρ * (4 : ℝ) ^ (-b₁)) = (1 - η) * (4 : ℝ) ^ (-b₁) := by
    field_simp
  have hmul2 : (1 - ρ) * (η / (1 - ρ) * (4 : ℝ) ^ (-b₂)) = η * (4 : ℝ) ^ (-b₂) := by
    field_simp
  rw [hmul1, hmul2] at hamgm
  refine le_of_eq_of_le ?_ hamgm
  unfold compactionFactor
  rw [Real.mul_rpow (div_pos h1η hρ0).le (Real.rpow_pos_of_pos h4 _).le,
      Real.mul_rpow (div_pos hη0 h1ρ).le (Real.rpow_pos_of_pos h4 _).le,
      ← Real.rpow_mul h4.le, ← Real.rpow_mul h4.le]
  have hpow :
      (4 : ℝ) ^ (-b₁ * ρ) * (4 : ℝ) ^ (-b₂ * (1 - ρ)) = (4 : ℝ) ^ (-(R - R_mask)) := by
    rw [← Real.rpow_add h4]
    congr 1
    linarith
  calc ((1 - η) / ρ) ^ ρ * (η / (1 - ρ)) ^ (1 - ρ) * (4 : ℝ) ^ (-(R - R_mask))
      = ((1 - η) / ρ) ^ ρ * (η / (1 - ρ)) ^ (1 - ρ) *
          ((4 : ℝ) ^ (-b₁ * ρ) * (4 : ℝ) ^ (-b₂ * (1 - ρ))) := by rw [hpow]
    _ = ((1 - η) / ρ) ^ ρ * (4 : ℝ) ^ (-b₁ * ρ) *
          ((η / (1 - ρ)) ^ (1 - ρ) * (4 : ℝ) ^ (-b₂ * (1 - ρ))) := by ring

/-- **Two-tier water-filling attainment**: the closed-form reverse water-filling rates
`b₁*, b₂*` satisfy the exact rate budget and attain `compactionFactor ρ η * 4^{-(R - R_mask)}`. -/
theorem twoTier_waterfilling_attains {ρ η R R_mask : ℝ}
    (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (hη0 : 0 < η) (hη1 : η < 1) :
    let v₁ := (1 - η) / ρ
    let v₂ := η / (1 - ρ)
    let δ := (Real.log (v₁ / v₂)) / (Real.log 4)
    let b₂ := (R - R_mask) - ρ * δ
    let b₁ := b₂ + δ
    ρ * b₁ + (1 - ρ) * b₂ = R - R_mask ∧
      (1 - η) * (4 : ℝ) ^ (-b₁) + η * (4 : ℝ) ^ (-b₂) =
        compactionFactor ρ η * (4 : ℝ) ^ (-(R - R_mask)) := by
  intro v₁ v₂ δ b₂ b₁
  have h1ρ : 0 < 1 - ρ := sub_pos.mpr hρ1
  have h1η : 0 < 1 - η := sub_pos.mpr hη1
  have hv₁ : 0 < v₁ := div_pos h1η hρ0
  have hv₂ : 0 < v₂ := div_pos hη0 h1ρ
  have h4 : (0 : ℝ) < 4 := by norm_num
  have hlog4 : Real.log 4 ≠ 0 := (Real.log_pos (by norm_num : (1 : ℝ) < 4)).ne'
  constructor
  · dsimp only [b₁, b₂]; ring
  · have h4δ : (4 : ℝ) ^ δ = v₁ / v₂ := by
      dsimp only [δ]
      rw [Real.rpow_def_of_pos h4]
      have harg : Real.log 4 * (Real.log (v₁ / v₂) / Real.log 4) = Real.log (v₁ / v₂) := by
        field_simp
      rw [harg, Real.exp_log (div_pos hv₁ hv₂)]
    have h4ρδ : (4 : ℝ) ^ (ρ * δ) = (v₁ / v₂) ^ ρ := by
      rw [mul_comm, Real.rpow_mul h4.le, h4δ]
    have h4negδ : (4 : ℝ) ^ (-δ) = v₂ / v₁ := by
      rw [Real.rpow_neg h4.le, h4δ, inv_div]
    have h4neg1 : (4 : ℝ) ^ (-b₁) = (4 : ℝ) ^ (-(R - R_mask)) * ((v₁ / v₂) ^ ρ * (v₂ / v₁)) := by
      have hsplit : -b₁ = -(R - R_mask) + (ρ * δ + (-δ)) := by dsimp only [b₁, b₂]; ring
      rw [hsplit, Real.rpow_add h4, Real.rpow_add h4, h4ρδ, h4negδ]
    have h4neg2 : (4 : ℝ) ^ (-b₂) = (4 : ℝ) ^ (-(R - R_mask)) * (v₁ / v₂) ^ ρ := by
      have hsplit : -b₂ = -(R - R_mask) + ρ * δ := by dsimp only [b₂]; ring
      rw [hsplit, Real.rpow_add h4, h4ρδ]
    rw [h4neg1, h4neg2]
    have hcf : compactionFactor ρ η = v₂ * (v₁ / v₂) ^ ρ := by
      unfold compactionFactor
      change v₁ ^ ρ * v₂ ^ (1 - ρ) = v₂ * (v₁ / v₂) ^ ρ
      rw [Real.div_rpow hv₁.le hv₂.le, Real.rpow_sub hv₂, Real.rpow_one]
      field_simp
    rw [hcf]
    have hterm1 : (1 - η) * ((v₁ / v₂) ^ ρ * (v₂ / v₁)) = ρ * v₂ * (v₁ / v₂) ^ ρ := by
      dsimp only [v₁]; field_simp
    have hterm2 : η * (v₁ / v₂) ^ ρ = (1 - ρ) * v₂ * (v₁ / v₂) ^ ρ := by
      dsimp only [v₂]; field_simp
    calc (1 - η) * ((4 : ℝ) ^ (-(R - R_mask)) * ((v₁ / v₂) ^ ρ * (v₂ / v₁))) +
            η * ((4 : ℝ) ^ (-(R - R_mask)) * (v₁ / v₂) ^ ρ)
        = (4 : ℝ) ^ (-(R - R_mask)) *
            ((1 - η) * ((v₁ / v₂) ^ ρ * (v₂ / v₁)) + η * (v₁ / v₂) ^ ρ) := by ring
      _ = (4 : ℝ) ^ (-(R - R_mask)) *
            (ρ * v₂ * (v₁ / v₂) ^ ρ + (1 - ρ) * v₂ * (v₁ / v₂) ^ ρ) := by rw [hterm1, hterm2]
      _ = v₂ * (v₁ / v₂) ^ ρ * (4 : ℝ) ^ (-(R - R_mask)) := by ring

/-- **Rate-invariant strict dominance criterion**: optimal two-tier sparse-to-sphere distortion
strictly beats the dense wall `4^{-R}` if and only if `compactionFactor ρ η * 4^{R_mask} < 1`.
Crucially, this threshold is completely independent of the total bit budget `R`. -/
theorem twoTier_strict_dominance_iff {ρ η R R_mask : ℝ} :
    compactionFactor ρ η * (4 : ℝ) ^ (-(R - R_mask)) < (4 : ℝ) ^ (-R) ↔
      compactionFactor ρ η * (4 : ℝ) ^ R_mask < 1 := by
  have h4 : (0 : ℝ) < 4 := by norm_num
  have hpos : (0 : ℝ) < (4 : ℝ) ^ (-R) := Real.rpow_pos_of_pos h4 _
  have hsplit : (4 : ℝ) ^ (-(R - R_mask)) = (4 : ℝ) ^ R_mask * (4 : ℝ) ^ (-R) := by
    rw [← Real.rpow_add h4]; congr 1; ring
  rw [hsplit, ← mul_assoc]
  constructor
  · intro h
    exact (mul_lt_iff_lt_one_left hpos).mp h
  · intro h
    calc compactionFactor ρ η * (4 : ℝ) ^ R_mask * (4 : ℝ) ^ (-R)
        < 1 * (4 : ℝ) ^ (-R) := mul_lt_mul_of_pos_right h hpos
      _ = (4 : ℝ) ^ (-R) := one_mul _

/-- **Isotropic obstruction (Dead End #14)**: when a source is energy-isotropic (`η = 1 - ρ`),
the compaction factor equals `1`, so any positive support-mask tax `R_mask > 0` makes two-tier
coding strictly worse than dense coding. -/
theorem twoTier_isotropic_no_gain {ρ R R_mask : ℝ}
    (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (hmask : 0 < R_mask) :
    (4 : ℝ) ^ (-R) < compactionFactor ρ (1 - ρ) * (4 : ℝ) ^ (-(R - R_mask)) := by
  have hcf : compactionFactor ρ (1 - ρ) = 1 := by
    unfold compactionFactor
    have h1 : (1 - (1 - ρ)) / ρ = 1 := by field_simp; ring
    have h2 : (1 - ρ) / (1 - ρ) = 1 := div_self (sub_pos.mpr hρ1).ne'
    rw [h1, h2, Real.one_rpow, Real.one_rpow, mul_one]
  rw [hcf, one_mul]
  exact Real.rpow_lt_rpow_of_exponent_lt (by norm_num : (1 : ℝ) < 4) (by linarith)

/-! ### 2. Morphism B: 4-Token Haar Orthogonal Bijection -/

/-- Exact 4-token orthonormal Haar wavelet transform on a block of 4 scalar coordinates. -/
noncomputable def haar4 (x : Fin 4 → ℝ) : Fin 4 → ℝ
  | 0 => (x 0 + x 1 + x 2 + x 3) / 2
  | 1 => (x 0 + x 1 - x 2 - x 3) / 2
  | 2 => (x 0 - x 1) / Real.sqrt 2
  | 3 => (x 2 - x 3) / Real.sqrt 2

/-- **4-token Haar energy conservation**: `haar4` is an exact isometry on `ℝ⁴`. -/
theorem haar4_energy_conservation (x : Fin 4 → ℝ) :
    ∑ i : Fin 4, (haar4 x i) ^ 2 = ∑ i : Fin 4, (x i) ^ 2 := by
  simp only [Fin.sum_univ_four, haar4]
  have hsq : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  rw [div_pow, div_pow, div_pow, div_pow, hsq]
  ring

/-- **4-token Haar inner-product invariance**: `haar4` preserves dot products identically. -/
theorem haar4_dot_invariance (x y : Fin 4 → ℝ) :
    ∑ i : Fin 4, haar4 x i * haar4 y i = ∑ i : Fin 4, x i * y i := by
  simp only [Fin.sum_univ_four, haar4]
  have hsq : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have h2 : ((x 0 - x 1) / Real.sqrt 2) * ((y 0 - y 1) / Real.sqrt 2) =
      (x 0 - x 1) * (y 0 - y 1) / 2 := by
    rw [div_mul_div_comm, hsq]
  have h3 : ((x 2 - x 3) / Real.sqrt 2) * ((y 2 - y 3) / Real.sqrt 2) =
      (x 2 - x 3) * (y 2 - y 3) / 2 := by
    rw [div_mul_div_comm, hsq]
  rw [h2, h3]
  ring

/-! ### 3. Morphism C: Zero-Storage Composite Butterfly Orthogonal Mixer -/

/-- **Composite butterfly orthogonality**: for any orthogonal block transform `U` (`Uᵀ U = 1`)
and any orthogonal permutation `P` (`Pᵀ P = 1`), the two-stage butterfly `Q = U * P * U` is
strictly orthogonal (`Qᵀ Q = 1`). This certifies `Q_butterfly = (I_r ⊗ H_B) Π_stride (I_r ⊗ H_B)`
for arbitrary composite hidden dimensions `n = r · B` (e.g., `2560 = 5 · 512`, `9728 = 19 · 512`)
with zero stored rotation matrices. -/
theorem composite_butterfly_orthogonal {n : Type*} [Fintype n] [DecidableEq n]
    (U P : Matrix n n ℝ) (hU : Uᵀ * U = 1) (hP : Pᵀ * P = 1) :
    (U * P * U)ᵀ * (U * P * U) = 1 := by
  calc (U * P * U)ᵀ * (U * P * U)
      = Uᵀ * Pᵀ * Uᵀ * (U * P * U) := by simp [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = Uᵀ * Pᵀ * (Uᵀ * U) * P * U := by simp [Matrix.mul_assoc]
    _ = Uᵀ * (Pᵀ * P) * U := by rw [hU]; simp [Matrix.mul_assoc]
    _ = Uᵀ * U := by rw [hP]; simp
    _ = 1 := hU

/-- **Composite butterfly norm preservation**: `(U * P * U)` preserves squared Euclidean norm. -/
theorem composite_butterfly_norm_pres {n : Type*} [Fintype n] [DecidableEq n]
    (U P : Matrix n n ℝ) (hU : Uᵀ * U = 1) (hP : Pᵀ * P = 1) (x : n → ℝ) :
    dotProduct ((U * P * U).mulVec x) ((U * P * U).mulVec x) = dotProduct x x := by
  have hQ := composite_butterfly_orthogonal U P hU hP
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec]

/-! ### 4. Unified Multi-Axis Pareto Wall Factorization -/

/-- **Unified multi-axis Pareto wall**: codebook defect `c_code`, spatial compaction gain
`G_sp`, temporal Haar gain `G_tmp`, and metric whitening gain `G_met` act on orthogonal axes
of the same rate-distortion wall `4^{-R}`. Their combined distortion factorizes multiplicatively,
and activating any axis with `G > 1` strictly lowers total distortion. -/
theorem unified_pareto_wall_monotone {c_code R G_sp G_tmp G_met : ℝ}
    (hc : 0 < c_code) (hsp : 1 ≤ G_sp) (htmp : 1 ≤ G_tmp) (hmet : 1 ≤ G_met) :
    c_code * (4 : ℝ) ^ (-R) / (G_sp * G_tmp * G_met) ≤ c_code * (4 : ℝ) ^ (-R) := by
  have hnum : 0 < c_code * (4 : ℝ) ^ (-R) :=
    mul_pos hc (Real.rpow_pos_of_pos (by norm_num : (0 : ℝ) < 4) _)
  have hden : 1 ≤ G_sp * G_tmp * G_met := by
    have h12 : 1 ≤ G_sp * G_tmp := one_le_mul_of_one_le_of_one_le hsp htmp
    exact one_le_mul_of_one_le_of_one_le h12 hmet
  exact div_le_self hnum.le hden

/-- Strict improvement whenever at least one orthogonal morphism achieves gain `> 1`. -/
theorem unified_pareto_wall_strict {c_code R G_sp G_tmp G_met : ℝ}
    (hc : 0 < c_code) (hstrict : 1 < G_sp * G_tmp * G_met) :
    c_code * (4 : ℝ) ^ (-R) / (G_sp * G_tmp * G_met) < c_code * (4 : ℝ) ^ (-R) := by
  have hnum : 0 < c_code * (4 : ℝ) ^ (-R) :=
    mul_pos hc (Real.rpow_pos_of_pos (by norm_num : (0 : ℝ) < 4) _)
  have hden0 : 0 < G_sp * G_tmp * G_met := lt_trans zero_lt_one hstrict
  rw [div_lt_iff₀ hden0]
  exact lt_mul_of_one_lt_right hnum hstrict

/-! ### 5. Global Self-Auto-Compression KL-Scaling Frontier -/

/-- **Global KL-scaling frontier lower bound**: for a finite index set `ι` of tensors with
positive parameter counts `N i > 0` (`N_tot = ∑ j, N j > 0`), positive per-parameter curvatures
`α i > 0`, codebook constant `c > 0`, and any rate allocation `R : ι → ℝ` with parameter-weighted
average `∑ i, (N i / N_tot) * R i = R_bar`, the parameter-weighted total KL distortion is bounded
below by `c * GM_N(α) * 4^{-R_bar}`. -/
theorem global_kl_frontier_lower_bound {ι : Type*} [Fintype ι]
    (N α R : ι → ℝ) (c R_bar : ℝ)
    (hN : ∀ i, 0 < N i) (hNtot : 0 < ∑ j : ι, N j) (hα : ∀ i, 0 < α i) (hc : 0 < c)
    (hbud : ∑ i : ι, (N i / (∑ j : ι, N j)) * R i = R_bar) :
    c * (∏ i : ι, (α i) ^ (N i / (∑ j : ι, N j))) * (4 : ℝ) ^ (-R_bar) ≤
      ∑ i : ι, (N i / (∑ j : ι, N j)) * c * α i * (4 : ℝ) ^ (-R i) := by
  set N_tot := ∑ j : ι, N j
  set w : ι → ℝ := fun i => N i / N_tot
  have hw_pos : ∀ i, 0 < w i := fun i => div_pos (hN i) hNtot
  have hw_sum : ∑ i : ι, w i = 1 := by
    simp only [w, ← Finset.sum_div]
    exact div_self hNtot.ne'
  have h4 : (0 : ℝ) < 4 := by norm_num
  set z : ι → ℝ := fun i => c * α i * (4 : ℝ) ^ (-R i)
  have hz_pos : ∀ i, 0 < z i := fun i =>
    mul_pos (mul_pos hc (hα i)) (Real.rpow_pos_of_pos h4 _)
  have hamgm := Real.geom_mean_le_arith_mean_weighted (s := Finset.univ) (w := w) (z := z)
    (fun i _ => (hw_pos i).le) hw_sum (fun i _ => (hz_pos i).le)
  have hrhs : ∑ i : ι, w i * z i = ∑ i : ι, w i * c * α i * (4 : ℝ) ^ (-R i) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [z]
    ring
  rw [hrhs] at hamgm
  refine le_of_eq_of_le ?_ hamgm
  have hprod_split :
      ∏ i : ι, (z i) ^ (w i) =
        (∏ i : ι, c ^ (w i)) * (∏ i : ι, (α i) ^ (w i)) *
          (∏ i : ι, ((4 : ℝ) ^ (-R i)) ^ (w i)) := by
    have hterm : ∀ i : ι,
        (z i) ^ (w i) = c ^ (w i) * (α i) ^ (w i) * ((4 : ℝ) ^ (-R i)) ^ (w i) := by
      intro i
      simp only [z]
      rw [Real.mul_rpow (mul_pos hc (hα i)).le (Real.rpow_pos_of_pos h4 _).le,
          Real.mul_rpow hc.le (hα i).le]
    simp_rw [hterm, Finset.prod_mul_distrib]
  have hc_prod : ∏ i : ι, c ^ (w i) = c := by
    rw [← Real.rpow_sum_of_pos hc, hw_sum, Real.rpow_one]
  have h4_prod : ∏ i : ι, ((4 : ℝ) ^ (-R i)) ^ (w i) = (4 : ℝ) ^ (-R_bar) := by
    have hterm : ∀ i : ι, ((4 : ℝ) ^ (-R i)) ^ (w i) = (4 : ℝ) ^ (-(w i * R i)) := by
      intro i
      rw [← Real.rpow_mul h4.le]
      congr 1
      ring
    simp_rw [hterm]
    rw [← Real.rpow_sum_of_pos h4, Finset.sum_neg_distrib, hbud]
  rw [hprod_split, hc_prod, h4_prod]

/-- **Global KL-scaling frontier attainment**: the closed-form reverse water-filling rates
`R_i* = R_bar + log(α_i / GM) / log 4` satisfy the exact parameter-weighted bit budget and
attain `c * GM_N(α) * 4^{-R_bar}` with equality. -/
theorem global_kl_frontier_attains {ι : Type*} [Fintype ι]
    (N α : ι → ℝ) (c R_bar : ℝ)
    (hN : ∀ i, 0 < N i) (hNtot : 0 < ∑ j : ι, N j) (hα : ∀ i, 0 < α i) :
    let N_tot := ∑ j : ι, N j
    let GM := ∏ i : ι, (α i) ^ (N i / N_tot)
    let R_star : ι → ℝ := fun i => R_bar + (Real.log (α i / GM)) / (Real.log 4)
    (∑ i : ι, (N i / N_tot) * R_star i = R_bar) ∧
      (∑ i : ι, (N i / N_tot) * c * α i * (4 : ℝ) ^ (-R_star i) =
        c * GM * (4 : ℝ) ^ (-R_bar)) := by
  intro N_tot GM R_star
  set w : ι → ℝ := fun i => N i / N_tot
  have hw_sum : ∑ i : ι, w i = 1 := by
    simp only [w, ← Finset.sum_div]
    exact div_self hNtot.ne'
  have hGM_pos : 0 < GM :=
    Finset.prod_pos fun i _ => Real.rpow_pos_of_pos (hα i) _
  have h4 : (0 : ℝ) < 4 := by norm_num
  have hlog4 : Real.log 4 ≠ 0 := (Real.log_pos (by norm_num : (1 : ℝ) < 4)).ne'
  constructor
  · have hlog_sum : ∑ i : ι, w i * Real.log (α i / GM) = 0 := by
      have hterm : ∀ i : ι, w i * Real.log (α i / GM) =
          Real.log ((α i) ^ (w i)) - w i * Real.log GM := by
        intro i
        rw [Real.log_div (hα i).ne' hGM_pos.ne', Real.log_rpow (hα i)]
        ring
      simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul, hw_sum, one_mul]
      rw [← Real.log_prod (fun i _ => (Real.rpow_pos_of_pos (hα i) (w i)).ne')]
      exact sub_self (Real.log GM)
    have hsplit : ∀ i : ι, w i * R_star i =
        w i * R_bar + (w i * Real.log (α i / GM)) / Real.log 4 := by
      intro i
      simp only [R_star]
      ring
    change ∑ i : ι, w i * R_star i = R_bar
    simp_rw [hsplit, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_div,
             hw_sum, one_mul, hlog_sum, zero_div, add_zero]
  · have hterm : ∀ i : ι,
        w i * c * α i * (4 : ℝ) ^ (-R_star i) = w i * (c * GM * (4 : ℝ) ^ (-R_bar)) := by
      intro i
      have h4_delta : (4 : ℝ) ^ ((Real.log (α i / GM)) / (Real.log 4)) = α i / GM := by
        rw [Real.rpow_def_of_pos h4]
        have harg : Real.log 4 * (Real.log (α i / GM) / Real.log 4) = Real.log (α i / GM) := by
          field_simp
        rw [harg, Real.exp_log (div_pos (hα i) hGM_pos)]
      have h4_neg_delta : (4 : ℝ) ^ (-((Real.log (α i / GM)) / (Real.log 4))) = GM / α i := by
        rw [Real.rpow_neg h4.le, h4_delta, inv_div]
      have h4_neg : (4 : ℝ) ^ (-R_star i) = (4 : ℝ) ^ (-R_bar) * (GM / α i) := by
        have hneg : -R_star i = -R_bar + -((Real.log (α i / GM)) / (Real.log 4)) := by
          simp only [R_star]; ring
        rw [hneg, Real.rpow_add h4, h4_neg_delta]
      rw [h4_neg]
      have hαne : α i ≠ 0 := (hα i).ne'
      field_simp
    change ∑ i : ι, w i * c * α i * (4 : ℝ) ^ (-R_star i) = c * GM * (4 : ℝ) ^ (-R_bar)
    simp_rw [hterm, ← Finset.sum_mul, hw_sum, one_mul]

/-- **Minimum bitwidth law for a target KL divergence**: for any curvature constant `κ > 0`,
target KL `ε > 0`, and average rate `R_bar`, the scaling wall `κ * 4^{-R_bar} ≤ ε` holds
if and only if `R_bar ≥ log(κ / ε) / log 4 = (1/2) log₂(κ / ε)`. -/
theorem minimum_rate_for_kl_target {κ ε R_bar : ℝ} (hκ : 0 < κ) (hε : 0 < ε) :
    κ * (4 : ℝ) ^ (-R_bar) ≤ ε ↔ (Real.log (κ / ε)) / (Real.log 4) ≤ R_bar := by
  have h4 : (0 : ℝ) < 4 := by norm_num
  have h4pos : (0 : ℝ) < (4 : ℝ) ^ R_bar := Real.rpow_pos_of_pos h4 _
  have hlog4 : 0 < Real.log 4 := Real.log_pos (by norm_num : (1 : ℝ) < 4)
  rw [Real.rpow_neg h4.le, ← div_eq_mul_inv, div_le_iff₀ h4pos]
  rw [← div_le_iff₀' hε]
  rw [← Real.log_le_log_iff (div_pos hκ hε) h4pos, Real.log_rpow h4]
  exact div_le_iff₀ hlog4 |>.symm

/-- **Domain-shift KL rate certificate**: if downstream distribution `q` satisfies the
curvature-shift bound `KL_q ≤ ρ * (κ * 4^{-R_bar})` with `ρ > 0`, then any average rate
`R_bar ≥ log(ρ * κ / ε) / log 4` guarantees `KL_q ≤ ε`. -/
theorem domain_shift_kl_bound {κ ρ ε R_bar KL_q : ℝ}
    (hκ : 0 < κ) (hρ : 0 < ρ) (hε : 0 < ε)
    (hshift : KL_q ≤ ρ * (κ * (4 : ℝ) ^ (-R_bar)))
    (hrate : (Real.log (ρ * κ / ε)) / (Real.log 4) ≤ R_bar) :
    KL_q ≤ ε := by
  have hwall : (ρ * κ) * (4 : ℝ) ^ (-R_bar) ≤ ε :=
    (minimum_rate_for_kl_target (mul_pos hρ hκ) hε).mpr hrate
  linarith

/-- **Analytic bottleneck rate gap**: under equal per-tensor residual sensitivity
(`α_i * N_i = α_j * N_j`, i.e., `α_i = α_0 / N_i`), the optimal water-filling rate gap between
tensor `i` and tensor `j` equals `log(N_j / N_i) / log 4 = (1/2) log₂(N_j / N_i)` with zero data,
explaining from first principles why smaller bottleneck projections (`k_proj`, `v_proj`) receive
strictly more bits than large MLP projections (`gate_proj`, `up_proj`). -/
theorem analytic_bottleneck_rate_gap {N_i N_j α_i α_j GM R_bar : ℝ}
    (hNi : 0 < N_i) (hNj : 0 < N_j) (hαi : 0 < α_i) (hαj : 0 < α_j) (hGM : 0 < GM)
    (heq : α_i * N_i = α_j * N_j) :
    (R_bar + (Real.log (α_i / GM)) / (Real.log 4)) -
      (R_bar + (Real.log (α_j / GM)) / (Real.log 4)) =
      (Real.log (N_j / N_i)) / (Real.log 4) := by
  have hratio : α_i / α_j = N_j / N_i := by
    rw [div_eq_div_iff hαj.ne' hNi.ne']
    linarith
  have hsub :
      (R_bar + (Real.log (α_i / GM)) / (Real.log 4)) -
        (R_bar + (Real.log (α_j / GM)) / (Real.log 4)) =
        (Real.log (α_i / GM) - Real.log (α_j / GM)) / (Real.log 4) := by
    ring
  rw [hsub, ← Real.log_div (div_pos hαi hGM).ne' (div_pos hαj hGM).ne']
  have hcancel : (α_i / GM) / (α_j / GM) = α_i / α_j := by
    have hGMne : GM ≠ 0 := hGM.ne'
    field_simp
  rw [hcancel, hratio]

/-! ### 6. Hardware-Math Morphisms: Exact 4-Plane Walsh Factorization & Residual-Stream Absorption -/

/-- Bipolar sign map `false ↦ +1`, `true ↦ -1`. -/
def boolSign (b : Bool) : ℝ := if b then -1 else 1

/-- XOR of booleans multiplies their bipolar signs: `boolSign (a ^^ b) = boolSign a * boolSign b`. -/
lemma boolSign_xor (a b : Bool) : boolSign (xor a b) = boolSign a * boolSign b := by
  cases a <;> cases b <;> norm_num [boolSign]

/-- 4-level magnitude lookup indexed by `(bit0, bit1) : Bool × Bool`. -/
def mag4 (m₀ m₁ m₂ m₃ : ℝ) (a b : Bool) : ℝ :=
  match a, b with
  | false, false => m₀
  | true,  false => m₁
  | false, true  => m₂
  | true,  true  => m₃

/-- **Exact 4-level Walsh-Hadamard expansion**: any 4-level codebook `(m₀, m₁, m₂, m₃)`
expands identically over the 4 bipolar Walsh characters `(1, a, b, a ⊕ b)`. -/
theorem walsh_4level_exact (m₀ m₁ m₂ m₃ : ℝ) (a b : Bool) :
    let c₀ := (m₀ + m₁ + m₂ + m₃) / 4
    let c₁ := (m₀ - m₁ + m₂ - m₃) / 4
    let c₂ := (m₀ + m₁ - m₂ - m₃) / 4
    let c₃ := (m₀ - m₁ - m₂ + m₃) / 4
    mag4 m₀ m₁ m₂ m₃ a b =
      c₀ + c₁ * boolSign a + c₂ * boolSign b + c₃ * boolSign (xor a b) := by
  cases a <;> cases b <;> simp [mag4, boolSign] <;> ring

/-- **Exact 4-plane Walsh inner-product factorization**: any signed 2-bit trellis-coded dot
product `∑ t, boolSign (s t) * mag4(a t, b t) * x t` factorizes identically into 4 pure
1-bit binary sign-plane dot products (`s`, `s ⊕ a`, `s ⊕ b`, `s ⊕ a ⊕ b`), certifying
multiplication-free Walsh-LUT GEMV (`STC2-Walsh`). -/
theorem walsh_signed_dot_factorization {ι : Type*} [Fintype ι]
    (m₀ m₁ m₂ m₃ : ℝ) (s a b : ι → Bool) (x : ι → ℝ) :
    let c₀ := (m₀ + m₁ + m₂ + m₃) / 4
    let c₁ := (m₀ - m₁ + m₂ - m₃) / 4
    let c₂ := (m₀ + m₁ - m₂ - m₃) / 4
    let c₃ := (m₀ - m₁ - m₂ + m₃) / 4
    (∑ t : ι, boolSign (s t) * mag4 m₀ m₁ m₂ m₃ (a t) (b t) * x t) =
      c₀ * (∑ t : ι, boolSign (s t) * x t) +
      c₁ * (∑ t : ι, boolSign (xor (s t) (a t)) * x t) +
      c₂ * (∑ t : ι, boolSign (xor (s t) (b t)) * x t) +
      c₃ * (∑ t : ι, boolSign (xor (xor (s t) (a t)) (b t)) * x t) := by
  intro c₀ c₁ c₂ c₃
  have hterm : ∀ t : ι,
      boolSign (s t) * mag4 m₀ m₁ m₂ m₃ (a t) (b t) * x t =
        c₀ * (boolSign (s t) * x t) +
        c₁ * (boolSign (xor (s t) (a t)) * x t) +
        c₂ * (boolSign (xor (s t) (b t)) * x t) +
        c₃ * (boolSign (xor (xor (s t) (a t)) (b t)) * x t) := by
    intro t
    rw [walsh_4level_exact m₀ m₁ m₂ m₃ (a t) (b t)]
    simp only [boolSign_xor]
    ring
  simp_rw [hterm, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- **Residual-stream RMSNorm orthogonal commutation**: for any orthogonal matrix `Q`
(`Qᵀ * Q = 1`) and any scalar `ε > 0`, unscaled RMSNorm commutes identically with `Q.mulVec`,
certifying zero-loss offline absorption of `Q_butterfly` into the residual stream (eliminating
online rotations on `q/k/v/o/gate/up`). -/
theorem rmsnorm_orthogonal_commute {n : Type*} [Fintype n] [DecidableEq n]
    (Q : Matrix n n ℝ) (hQ : Qᵀ * Q = 1) (x : n → ℝ) (d ε : ℝ) :
    let rms (v : n → ℝ) : ℝ := (Real.sqrt (dotProduct v v / d + ε))⁻¹
    rms (Q.mulVec x) • (Q.mulVec x) = Q.mulVec (rms x • x) := by
  intro rms
  have hnorm : dotProduct (Q.mulVec x) (Q.mulVec x) = dotProduct x x := by
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec]
  have hrms : rms (Q.mulVec x) = rms x := by
    dsimp only [rms]; rw [hnorm]
  rw [hrms, Matrix.mulVec_smul]

/-! ### 7. Recursive Self-Auto-Compression Contraction Bound -/

/-- Helper identity: `sqrt(4^{-R}) = 2^{-R}` for any real rate `R`. -/
lemma sqrt_four_rpow_neg (R : ℝ) : Real.sqrt ((4 : ℝ) ^ (-R)) = (2 : ℝ) ^ (-R) := by
  have h2 : (0 : ℝ) < 2 := by norm_num
  have h4eq : (4 : ℝ) ^ (-R) = ((2 : ℝ) ^ (-R)) ^ 2 := by
    rw [← Real.rpow_natCast ((2 : ℝ) ^ (-R)) 2, ← Real.rpow_mul h2.le]
    have h4 : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
    rw [h4, ← Real.rpow_mul h2.le]
    congr 1
    ring
  rw [h4eq, Real.sqrt_sq (Real.rpow_pos_of_pos h2 _).le]

/-- **Recursive self-auto-compression contraction bound**: if a model compresses in two
recursive stages `θ → θ₁ → θ₂` at rates `R₁, R₂` obeying the KL-scaling wall
`KL₁ ≤ κ * 4^{-R₁}`, `KL₂ ≤ ρ * κ * 4^{-R₂}`, and the Riemannian/Hellinger triangle
inequality `sqrt(KL_tot) ≤ sqrt(KL₁) + sqrt(KL₂)`, then
`sqrt(KL_tot) ≤ sqrt(κ) * (2^{-R₁} + sqrt(ρ) * 2^{-R₂})` and
`KL_tot ≤ κ * (2^{-R₁} + sqrt(ρ) * 2^{-R₂})²`. -/
theorem recursive_self_compression_bound {κ ρ R₁ R₂ KL₁ KL₂ KL_tot : ℝ}
    (hκ : 0 < κ) (hρ : 0 < ρ) (hKLtot_nn : 0 ≤ KL_tot)
    (h1 : KL₁ ≤ κ * (4 : ℝ) ^ (-R₁))
    (h2 : KL₂ ≤ ρ * (κ * (4 : ℝ) ^ (-R₂)))
    (htri : Real.sqrt KL_tot ≤ Real.sqrt KL₁ + Real.sqrt KL₂) :
    Real.sqrt KL_tot ≤ Real.sqrt κ * ((2 : ℝ) ^ (-R₁) + Real.sqrt ρ * (2 : ℝ) ^ (-R₂)) ∧
      KL_tot ≤ κ * ((2 : ℝ) ^ (-R₁) + Real.sqrt ρ * (2 : ℝ) ^ (-R₂)) ^ 2 := by
  have h4pos1 : 0 ≤ (4 : ℝ) ^ (-R₁) := (Real.rpow_pos_of_pos (by norm_num : (0 : ℝ) < 4) _).le
  have h4pos2 : 0 ≤ (4 : ℝ) ^ (-R₂) := (Real.rpow_pos_of_pos (by norm_num : (0 : ℝ) < 4) _).le
  have hs1 : Real.sqrt KL₁ ≤ Real.sqrt κ * (2 : ℝ) ^ (-R₁) := by
    calc Real.sqrt KL₁ ≤ Real.sqrt (κ * (4 : ℝ) ^ (-R₁)) := Real.sqrt_le_sqrt h1
      _ = Real.sqrt κ * Real.sqrt ((4 : ℝ) ^ (-R₁)) := Real.sqrt_mul hκ.le _
      _ = Real.sqrt κ * (2 : ℝ) ^ (-R₁) := by rw [sqrt_four_rpow_neg]
  have hs2 : Real.sqrt KL₂ ≤ Real.sqrt κ * (Real.sqrt ρ * (2 : ℝ) ^ (-R₂)) := by
    calc Real.sqrt KL₂ ≤ Real.sqrt (ρ * (κ * (4 : ℝ) ^ (-R₂))) := Real.sqrt_le_sqrt h2
      _ = Real.sqrt ρ * Real.sqrt (κ * (4 : ℝ) ^ (-R₂)) := Real.sqrt_mul hρ.le _
      _ = Real.sqrt ρ * (Real.sqrt κ * Real.sqrt ((4 : ℝ) ^ (-R₂))) := by rw [Real.sqrt_mul hκ.le _]
      _ = Real.sqrt κ * (Real.sqrt ρ * (2 : ℝ) ^ (-R₂)) := by rw [sqrt_four_rpow_neg]; ring
  have hsqrt : Real.sqrt KL_tot ≤ Real.sqrt κ * ((2 : ℝ) ^ (-R₁) + Real.sqrt ρ * (2 : ℝ) ^ (-R₂)) := by
    linarith
  refine ⟨hsqrt, ?_⟩
  have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg KL_tot) hsqrt 2
  rw [Real.sq_sqrt hKLtot_nn, mul_pow, Real.sq_sqrt hκ.le] at hsq
  exact hsq

/-- **Exact fixed-point preservation**: when the first stage is already exact (`KL₁ = 0`),
the recursive bound collapses to the single-stage wall `KL_tot ≤ ρ * κ * 4^{-R₂}`. -/
theorem recursive_self_compression_fixed_point {κ ρ R₂ KL₂ KL_tot : ℝ}
    (hκ : 0 < κ) (hρ : 0 < ρ) (hKLtot_nn : 0 ≤ KL_tot)
    (h2 : KL₂ ≤ ρ * (κ * (4 : ℝ) ^ (-R₂)))
    (htri : Real.sqrt KL_tot ≤ Real.sqrt 0 + Real.sqrt KL₂) :
    KL_tot ≤ ρ * (κ * (4 : ℝ) ^ (-R₂)) := by
  rw [Real.sqrt_zero, zero_add] at htri
  have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg KL_tot) htri 2
  rw [Real.sq_sqrt hKLtot_nn] at hsq
  have hKL2_le : Real.sqrt KL₂ ^ 2 ≤ ρ * (κ * (4 : ℝ) ^ (-R₂)) := by
    by_cases hnn : 0 ≤ KL₂
    · rw [Real.sq_sqrt hnn]; exact h2
    · push_neg at hnn
      rw [Real.sqrt_eq_zero_of_nonpos hnn.le]
      have hrhs : 0 ≤ ρ * (κ * (4 : ℝ) ^ (-R₂)) :=
        mul_nonneg hρ.le (mul_nonneg hκ.le (Real.rpow_pos_of_pos (by norm_num : (0 : ℝ) < 4) _).le)
      linarith
  exact hsq.trans hKL2_le

/-! ### 8. Tiled Packed GEMM: Batched Walsh Correctness, Split-K Additivity,
    Orthogonal Staging, and Traffic Pareto Dominance -/

/-- **Row-batched Walsh GEMM correctness**: one packed weight set `(s, a, b)` serves
every activation row `r` identically. For each row, the signed trellis dot product
`∑ t, boolSign (s t) * mag4 (a t, b t) * X r t` equals the same 4-plane factorization
as the batch-1 GEMV (`walsh_signed_dot_factorization`) applied to that row. Hence a
batched kernel that loads each packed word once and applies it to `S` activation
rows (row-batched Walsh LUT, or a packed-tile GEMM in warp-per-row form) computes
exactly the per-row quantized GEMM, with the 4 Walsh coefficients applied once per
row (4 scalar multiplies per row, independent of `K`). -/
theorem walsh_batched_gemm_eq {ι σ : Type*} [Fintype ι]
    (m₀ m₁ m₂ m₃ : ℝ) (s a b : ι → Bool) (X : σ → ι → ℝ) (r : σ) :
    let c₀ := (m₀ + m₁ + m₂ + m₃) / 4
    let c₁ := (m₀ - m₁ + m₂ - m₃) / 4
    let c₂ := (m₀ + m₁ - m₂ - m₃) / 4
    let c₃ := (m₀ - m₁ - m₂ + m₃) / 4
    (∑ t : ι, boolSign (s t) * mag4 m₀ m₁ m₂ m₃ (a t) (b t) * X r t) =
      c₀ * (∑ t : ι, boolSign (s t) * X r t) +
      c₁ * (∑ t : ι, boolSign (xor (s t) (a t)) * X r t) +
      c₂ * (∑ t : ι, boolSign (xor (s t) (b t)) * X r t) +
      c₃ * (∑ t : ι, boolSign (xor (xor (s t) (a t)) (b t)) * X r t) :=
  walsh_signed_dot_factorization m₀ m₁ m₂ m₃ s a b (X r)

/-- **Split-K additivity (tiled GEMM core)**: a dot product over any index set splits
exactly over a subset and its complement. Iterating this binary split over a partition
of the `K` axis certifies that tiled/split-K kernels, which accumulate partial dots
over `K`-tiles and add them, compute the identical full quantized GEMM as a single
monolithic pass, for every tile partition. -/
theorem dot_sum_split {ι : Type*} [Fintype ι] [DecidableEq ι]
    (x w : ι → ℝ) (s : Finset ι) :
    (∑ t ∈ s, x t * w t) + (∑ t ∈ sᶜ, x t * w t) = ∑ t, x t * w t :=
  Finset.sum_add_sum_compl s _

/-- **General orthogonal dot invariance**: any orthogonal transform `G` (`Gᵀ * G = 1`)
preserves dot products identically. Instantiated at the block-128 RHT, this certifies
that computing the activation-side RHT inside kernel staging (fused transform) yields
the identical dot product as a separate transform pass: `<Tx, Tw> = <x, w>` depends
only on orthogonality, not on where the transform is evaluated. -/
theorem orthogonal_dot_invariance {n : Type*} [Fintype n] [DecidableEq n]
    (G : Matrix n n ℝ) (hG : Gᵀ * G = 1) (x y : n → ℝ) :
    dotProduct (G.mulVec x) (G.mulVec y) = dotProduct x y := by
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hG,
    Matrix.one_mulVec]

/-- **Residual gauge absorption (input side)**: for orthogonal gauge `G`, a linear map
`W` acting on the original-basis activation `x` equals the absorbed map `W * Gᵀ`
acting on the gauged activation `G x`, identically. This certifies eliminating online
input transforms by storing the residual stream in the gauged basis (e.g. composite
$Q_{butterfly}$ composed with block-128 RHT, identical for all residual-input
projections within a layer). -/
theorem gauge_absorb_input {n : Type*} [Fintype n] [DecidableEq n]
    (G W : Matrix n n ℝ) (hG : Gᵀ * G = 1) (x : n → ℝ) :
    (W * Gᵀ).mulVec (G.mulVec x) = W.mulVec x := by
  calc (W * Gᵀ).mulVec (G.mulVec x)
      = ((W * Gᵀ) * G).mulVec x := by rw [Matrix.mulVec_mulVec]
    _ = (W * (Gᵀ * G)).mulVec x := by rw [Matrix.mul_assoc]
    _ = W.mulVec x := by rw [hG, Matrix.mul_one]

/-- **Orthogonal composition**: the composite of two orthogonal transforms is
orthogonal. Instantiated at `G = RHT128 ∘ Q_butterfly`, this certifies the composite
residual gauge is itself a lossless orthogonal basis change. -/
theorem orthogonal_comp {n : Type*} [Fintype n] [DecidableEq n]
    (G₁ G₂ : Matrix n n ℝ) (h₁ : G₁ᵀ * G₁ = 1) (h₂ : G₂ᵀ * G₂ = 1) :
    (G₂ * G₁)ᵀ * (G₂ * G₁) = 1 := by
  calc (G₂ * G₁)ᵀ * (G₂ * G₁)
      = G₁ᵀ * (G₂ᵀ * G₂) * G₁ := by simp only [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = G₁ᵀ * G₁ := by rw [h₂]; simp
    _ = 1 := h₁

/-- **Packed prefill traffic dominance (streaming model)**: per weight, the packed
STC2 format costs `36/128` bytes (32 B of 2-bit magnitudes + 4 B header per 128
weights), FP16 costs `2` bytes, and the materialize-then-GEMM path costs `4 + 4`
bytes (FP32 write plus FP32 read). For any positive matrix shape `M × K`, packed
streaming traffic is strictly below FP16 streaming traffic, which is strictly below
materialize-then-GEMM traffic. Combined with `walsh_batched_gemm_eq` and
`dot_sum_split` (identical quantized outputs), the tiled packed GEMM Pareto-dominates
the dequantize-then-GEMM path in HBM traffic at every shape, and the inequality is
independent of the row count `S` because packed weights are read once and reused
across rows inside the tile. -/
theorem packed_traffic_dominance {M K : ℝ} (hM : 0 < M) (hK : 0 < K) :
    (36 / 128) * M * K < 2 * M * K ∧ 2 * M * K < (4 + 4) * M * K := by
  have hMK : 0 < M * K := mul_pos hM hK
  refine ⟨?_, ?_⟩
  · have h := mul_lt_mul_of_pos_right (show (36 / 128 : ℝ) < 2 by norm_num) hMK
    have e : (36 / 128 : ℝ) * M * K = (36 / 128) * (M * K) := by ring
    have e' : (2 : ℝ) * M * K = 2 * (M * K) := by ring
    rw [e, e']; exact h
  · have h := mul_lt_mul_of_pos_right (show (2 : ℝ) < 8 by norm_num) hMK
    have e : (2 : ℝ) * M * K = 2 * (M * K) := by ring
    have e' : ((4 + 4 : ℝ)) * M * K = 8 * (M * K) := by ring
    rw [e, e']; exact h

/-- **Weight-reuse traffic dominance**: reading packed weights once and reusing them
across `S > 1` activation rows (tiled form) moves strictly fewer bytes than an
untiled loop that re-reads the packed weights for every row. -/
theorem weight_reuse_traffic_dominance {M K S : ℝ} (hM : 0 < M) (hK : 0 < K)
    (hS : 1 < S) :
    (36 / 128) * M * K < S * ((36 / 128) * M * K) := by
  have hP : 0 < (36 / 128 : ℝ) * M * K := by
    apply mul_pos _ hK
    exact mul_pos (by norm_num) hM
  calc (36 / 128) * M * K = 1 * ((36 / 128) * M * K) := by ring
    _ < S * ((36 / 128) * M * K) := mul_lt_mul_of_pos_right hS hP

/-! ### 9. Self-Distilled Speculative Decoding: Expected Tokens, Optimal Draft
    Depth, and Acceptance From the KL Wall -/

/-- **Expected tokens per speculative cycle (geometric form)**: with per-token
acceptance probability `α ≠ 1` and draft depth `k`, the expected number of tokens
emitted per verify cycle (accepted draft tokens plus the bonus/corrected token,
whose probability mass sums to the geometric series) is
`∑ i ∈ range (k+1), α^i = (1 - α^(k+1)) / (1 - α)`. -/
theorem spec_expected_tokens_eq {α : ℝ} (hα : α ≠ 1) (k : ℕ) :
    (∑ i ∈ Finset.range (k + 1), α ^ i) = (1 - α ^ (k + 1)) / (1 - α) := by
  rw [geom_sum_eq hα]
  have h1 : (1 - α) ≠ 0 := sub_ne_zero_of_ne (Ne.symm hα)
  have h2 : (α - 1) ≠ 0 := sub_ne_zero_of_ne hα
  field_simp
  ring

/-- **Expected tokens are monotone in acceptance**: improving the draft acceptance
probability (at any fixed depth) never decreases expected tokens per cycle. -/
theorem spec_expected_mono {α β : ℝ} (hα : 0 ≤ α) (hαβ : α ≤ β) (k : ℕ) :
    (∑ i ∈ Finset.range (k + 1), α ^ i) ≤ ∑ i ∈ Finset.range (k + 1), β ^ i :=
  Finset.sum_le_sum fun i _ => pow_le_pow_left₀ hα hαβ i

/-- **Expected tokens bounds**: for `α ∈ [0, 1]`, each cycle emits at least the
bonus/corrected token (`E ≥ 1`) and at most all `k` draft tokens plus the bonus
(`E ≤ k + 1`). In particular speedup over non-speculative decoding is at most
`k + 1` before accounting for draft cost (no free lunch past the depth bound). -/
theorem spec_expected_bounds {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (k : ℕ) :
    1 ≤ (∑ i ∈ Finset.range (k + 1), α ^ i) ∧
      (∑ i ∈ Finset.range (k + 1), α ^ i) ≤ (k : ℝ) + 1 := by
  refine ⟨?_, ?_⟩
  · have hmem : (0 : ℕ) ∈ Finset.range (k + 1) := Finset.mem_range.mpr (Nat.succ_pos k)
    have h := Finset.single_le_sum (f := fun i => α ^ i)
      (fun i _ => pow_nonneg hα0 i) hmem
    simpa using h
  · have hle : (∑ i ∈ Finset.range (k + 1), α ^ i)
        ≤ ∑ _i ∈ Finset.range (k + 1), (1 : ℝ) :=
      Finset.sum_le_sum fun i _ => pow_le_one₀ hα0 hα1
    rw [Finset.sum_const, Finset.card_range] at hle
    simpa using hle

/-- **Speculative speedup is monotone in acceptance**: at fixed draft depth `k` and
per-token draft cost `c ≥ 0` (in units of one target step), the expected speedup
`E(α, k) / (k·c + 1)` is nondecreasing in the acceptance probability `α`. -/
theorem spec_speedup_mono {α β : ℝ} (hα : 0 ≤ α) (hαβ : α ≤ β) (k : ℕ) {c : ℝ}
    (hc : 0 ≤ c) :
    (∑ i ∈ Finset.range (k + 1), α ^ i) / ((k : ℝ) * c + 1) ≤
      (∑ i ∈ Finset.range (k + 1), β ^ i) / ((k : ℝ) * c + 1) := by
  have hpos : (0 : ℝ) < (k : ℝ) * c + 1 := by
    have hnn : 0 ≤ (k : ℝ) * c := mul_nonneg (Nat.cast_nonneg k) hc
    linarith
  calc (∑ i ∈ Finset.range (k + 1), α ^ i) / ((k : ℝ) * c + 1)
      = (∑ i ∈ Finset.range (k + 1), α ^ i) * ((k : ℝ) * c + 1)⁻¹ := by
        rw [div_eq_mul_inv]
    _ ≤ (∑ i ∈ Finset.range (k + 1), β ^ i) * ((k : ℝ) * c + 1)⁻¹ :=
        mul_le_mul_of_nonneg_right (spec_expected_mono hα hαβ k) (inv_nonneg.mpr hpos.le)
    _ = (∑ i ∈ Finset.range (k + 1), β ^ i) / ((k : ℝ) * c + 1) := by
        rw [div_eq_mul_inv]

/-- **Optimal draft depth exists**: for any acceptance `α`, per-token draft cost `c`,
and maximum permitted depth `K`, some depth `k ≤ K` maximizes expected speedup
`E(α, k) / (k·c + 1)` over all permitted depths. The optimal speculative
configuration is therefore attained by finite search; no unbounded-depth limit is
required. -/
theorem spec_optimal_depth_exists (α c : ℝ) (K : ℕ) :
    ∃ k ≤ K, ∀ j ≤ K,
      (∑ i ∈ Finset.range (j + 1), α ^ i) / ((j : ℝ) * c + 1) ≤
        (∑ i ∈ Finset.range (k + 1), α ^ i) / ((k : ℝ) * c + 1) := by
  obtain ⟨b, hb, hmax⟩ := Finset.exists_max_image (Finset.range (K + 1))
    (fun j => (∑ i ∈ Finset.range (j + 1), α ^ i) / ((j : ℝ) * c + 1))
    ⟨0, Finset.mem_range.mpr (Nat.succ_pos K)⟩
  refine ⟨b, Nat.lt_succ_iff.mp (Finset.mem_range.mp hb), ?_⟩
  intro j hj
  exact hmax j (Finset.mem_range.mpr (Nat.lt_succ_iff.mpr hj))

/-- **Acceptance lower bound from the KL wall (conditional)**: given the explicit
hypotheses (i) the first-order acceptance law `1 - α ≤ c₁·√KL` (the measured
`1 - Top1 ≈ c₁·√KL` scaling, stated here as a hypothesis, not proved), and
(ii) the KL frontier wall `KL ≤ κ·4^{-R}` (`global_kl_frontier_lower_bound` side),
the acceptance of a draft compressed to average rate `R` satisfies
`α ≥ 1 - c₁·√κ·2^{-R}`. Hence the draft operating point (rate, acceptance, and via
`spec_expected_tokens_eq` the expected speedup) is determined a priori by the
model curvatures `(κ, c₁)` and the hardware cost ratio, with zero external
calibration data: the draft is the same model self-compressed, `x ∼ p_θ`. -/
theorem spec_acceptance_of_kl {α c₁ κ R KL : ℝ}
    (hc₁ : 0 ≤ c₁) (hκ : 0 < κ) (hKLnn : 0 ≤ KL)
    (hlaw : 1 - α ≤ c₁ * Real.sqrt KL)
    (hwall : KL ≤ κ * (4 : ℝ) ^ (-R)) :
    1 - c₁ * Real.sqrt κ * (2 : ℝ) ^ (-R) ≤ α := by
  have hsqrt : Real.sqrt KL ≤ Real.sqrt κ * (2 : ℝ) ^ (-R) := by
    calc Real.sqrt KL ≤ Real.sqrt (κ * (4 : ℝ) ^ (-R)) := Real.sqrt_le_sqrt hwall
      _ = Real.sqrt κ * Real.sqrt ((4 : ℝ) ^ (-R)) := Real.sqrt_mul hκ.le _
      _ = Real.sqrt κ * (2 : ℝ) ^ (-R) := by rw [sqrt_four_rpow_neg]
  have hmul := mul_le_mul_of_nonneg_left hsqrt hc₁
  have e : c₁ * (Real.sqrt κ * (2 : ℝ) ^ (-R)) = c₁ * Real.sqrt κ * (2 : ℝ) ^ (-R) := by
    ring
  rw [e] at hmul
  linarith

/-! ### 10. Mixed-Bit Allocation: 1-Bit Sign Stage + Residual vs Direct Coding -/

/-- Per-coordinate identity for the 1-bit sign code: with `s = boolSign (x < 0)`,
`(x - α·s)² = (|x| - α)²` exactly (the signed error depends only on `|x|`). -/
lemma onebit_term_eq (x α : ℝ) :
    (x - α * boolSign (decide (x < 0))) ^ 2 = (|x| - α) ^ 2 := by
  by_cases h : x < 0
  · have hs : boolSign (decide (x < 0)) = -1 := by simp [h, boolSign]
    rw [hs, abs_of_neg h]; ring
  · have hs : boolSign (decide (x < 0)) = 1 := by simp [h, boolSign]
    rw [hs, abs_of_nonneg (not_lt.mp h)]; ring

/-- **1-bit sign-code distortion expansion**: coding each coordinate by
`α·boolSign(xᵢ)` (one bit per coordinate plus a shared scale `α`) incurs squared
error `‖x‖² - 2α·∑|xᵢ| + d·α²`, where `d` is the dimension. -/
theorem onebit_sign_distortion_expand {ι : Type*} [Fintype ι] (x : ι → ℝ) (α : ℝ) :
    (∑ i, (x i - α * boolSign (decide (x i < 0))) ^ 2) =
      (∑ i, (x i) ^ 2) - 2 * α * (∑ i, |x i|) + (Fintype.card ι : ℝ) * α ^ 2 := by
  have hterm : ∀ i : ι, (x i - α * boolSign (decide (x i < 0))) ^ 2 =
      (x i) ^ 2 - 2 * α * |x i| + α ^ 2 := by
    intro i
    rw [onebit_term_eq]
    have hsq : |x i| ^ 2 = (x i) ^ 2 := sq_abs _
    linear_combination hsq
  simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum,
    Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-- **Optimal 1-bit sign scale**: the distortion-optimal shared scale is
`α* = (∑|xᵢ|)/d`, with distortion `‖x‖² - (∑|xᵢ|)²/d`. The relative distortion
factor of the optimal 1-bit stage is therefore
`δ₁(x) = 1 - (∑|xᵢ|)² / (d·‖x‖²)` (for isotropic Gaussian `x`, classicaly
`δ₁ = 1 - 2/π ≈ 0.363`; that expectation is cited, not formalized here). -/
theorem onebit_sign_optimal {ι : Type*} [Fintype ι] (x : ι → ℝ) (α : ℝ)
    (hd : (0 : ℝ) < Fintype.card ι) :
    (∑ i, (x i - ((∑ j, |x j|) / (Fintype.card ι : ℝ)) *
      boolSign (decide (x i < 0))) ^ 2) ≤
      ∑ i, (x i - α * boolSign (decide (x i < 0))) ^ 2 := by
  rw [onebit_sign_distortion_expand, onebit_sign_distortion_expand]
  have hdne : (Fintype.card ι : ℝ) ≠ 0 := hd.ne'
  have hstar : (Fintype.card ι : ℝ) * ((∑ j, |x j|) / (Fintype.card ι : ℝ)) = ∑ j, |x j| :=
    mul_div_cancel₀ _ hdne
  have hdiff : (0 : ℝ) ≤ (Fintype.card ι : ℝ) *
      (α - (∑ j, |x j|) / (Fintype.card ι : ℝ)) ^ 2 :=
    mul_nonneg hd.le (sq_nonneg _)
  have hexp : (Fintype.card ι : ℝ) * (α - (∑ j, |x j|) / (Fintype.card ι : ℝ)) ^ 2 =
      (Fintype.card ι : ℝ) * α ^ 2 - 2 * α * (∑ j, |x j|) +
        (∑ j, |x j|) ^ 2 / (Fintype.card ι : ℝ) := by
    field_simp
    nlinarith [hstar]
  have e2 : (Fintype.card ι : ℝ) * ((∑ j, |x j|) / (Fintype.card ι : ℝ)) ^ 2 =
      (∑ j, |x j|) ^ 2 / (Fintype.card ι : ℝ) := by
    field_simp
  have e3 : 2 * ((∑ j, |x j|) / (Fintype.card ι : ℝ)) * (∑ j, |x j|) =
      2 * ((∑ j, |x j|) ^ 2 / (Fintype.card ι : ℝ)) := by
    field_simp
  rw [e2, e3]
  linarith [hdiff, hexp]

/-- **Successive-refinement invariance (ideal codes)**: when the first stage is
itself rate-distortion ideal (`δ₁ = 4^{-R₁}`) and the residual code factor equals
the direct code factor, two-stage residual coding at total rate `R₁ + R₂` achieves
exactly the direct distortion. Any residual advantage must therefore come from
code-factor differences (`δ₁·4^{R₁}` vs the direct factor), quantified next. -/
theorem successive_refinement_eq {σ2 c R₁ R₂ : ℝ} :
    (4 : ℝ) ^ (-R₁) * c * (4 : ℝ) ^ (-R₂) * σ2 = c * (4 : ℝ) ^ (-(R₁ + R₂)) * σ2 := by
  have hsplit : (4 : ℝ) ^ (-(R₁ + R₂)) = (4 : ℝ) ^ (-R₁) * (4 : ℝ) ^ (-R₂) := by
    rw [← Real.rpow_add (by norm_num : (0 : ℝ) < 4)]; congr 1; ring
  rw [hsplit]; ring

/-- **Residual-vs-direct dominance criterion (exact)**: two-stage coding with
first-stage distortion factor `δ₁` at rate `R₁` and a residual code of factor
`c₂` at rate `R₂` beats direct coding with factor `c_dir` at total rate
`R₁ + R₂` (same signal energy `σ2 > 0`) iff `δ₁ · c₂ · 4^{R₁} < c_dir`.
Instantiated at the optimal 1-bit sign stage (`R₁ = 1`, Gaussian factor
`δ₁ = 1 - 2/π`), residual coding wins iff `c_dir / c₂ > 4·δ₁ ≈ 1.45`: with
near-Shannon direct codes (`c_dir ≈ c₂ ≈ 1.02` for spherical trellis codes)
direct coding strictly dominates; residual coding wins only when the first
stage is cheaper than 1 bit/coordinate (e.g. sparse support, Morphism A) or
the direct code factor at the operating rate is large. -/
theorem residual_vs_direct_iff {σ2 c_dir c₂ δ₁ R₁ R₂ : ℝ} (hσ : 0 < σ2) :
    δ₁ * c₂ * (4 : ℝ) ^ (-R₂) * σ2 < c_dir * (4 : ℝ) ^ (-(R₁ + R₂)) * σ2 ↔
      δ₁ * c₂ * (4 : ℝ) ^ (R₁) < c_dir := by
  have hsplit : (4 : ℝ) ^ (-(R₁ + R₂)) = (4 : ℝ) ^ (-R₁) * (4 : ℝ) ^ (-R₂) := by
    rw [← Real.rpow_add (by norm_num : (0 : ℝ) < 4)]; congr 1; ring
  have hA : (0 : ℝ) < (4 : ℝ) ^ (-R₂) * σ2 :=
    mul_pos (Real.rpow_pos_of_pos (by norm_num) _) hσ
  have eL : δ₁ * c₂ * (4 : ℝ) ^ (-R₂) * σ2 = (δ₁ * c₂) * ((4 : ℝ) ^ (-R₂) * σ2) := by ring
  have eR : c_dir * ((4 : ℝ) ^ (-R₁) * (4 : ℝ) ^ (-R₂)) * σ2 =
      (c_dir * (4 : ℝ) ^ (-R₁)) * ((4 : ℝ) ^ (-R₂) * σ2) := by ring
  rw [hsplit, eL, eR]
  have hB : (0 : ℝ) < (4 : ℝ) ^ (R₁) := Real.rpow_pos_of_pos (by norm_num) _
  have hB' : (0 : ℝ) < (4 : ℝ) ^ (-R₁) := Real.rpow_pos_of_pos (by norm_num) _
  have e1 : (c_dir * (4 : ℝ) ^ (-R₁)) * (4 : ℝ) ^ (R₁) = c_dir := by
    calc (c_dir * (4 : ℝ) ^ (-R₁)) * (4 : ℝ) ^ (R₁)
        = c_dir * ((4 : ℝ) ^ (-R₁) * (4 : ℝ) ^ (R₁)) := by ring
      _ = c_dir * (4 : ℝ) ^ (-R₁ + R₁) := by rw [← Real.rpow_add (by norm_num : (0 : ℝ) < 4)]
      _ = c_dir := by simp
  have e2 : (δ₁ * c₂ * (4 : ℝ) ^ (R₁)) * (4 : ℝ) ^ (-R₁) = δ₁ * c₂ := by
    calc (δ₁ * c₂ * (4 : ℝ) ^ (R₁)) * (4 : ℝ) ^ (-R₁)
        = (δ₁ * c₂) * ((4 : ℝ) ^ (R₁) * (4 : ℝ) ^ (-R₁)) := by ring
      _ = (δ₁ * c₂) * (4 : ℝ) ^ (R₁ + -R₁) := by rw [← Real.rpow_add (by norm_num : (0 : ℝ) < 4)]
      _ = δ₁ * c₂ := by simp
  constructor
  · intro h
    have hlt : δ₁ * c₂ < c_dir * (4 : ℝ) ^ (-R₁) := by
      by_contra hc
      push_neg at hc
      have hle := mul_le_mul_of_nonneg_right hc hA.le
      linarith
    have h2 := mul_lt_mul_of_pos_right hlt hB
    rwa [e1] at h2
  · intro h
    have hlt : δ₁ * c₂ < c_dir * (4 : ℝ) ^ (-R₁) := by
      have h2 := mul_lt_mul_of_pos_right h hB'
      rwa [e2] at h2
    exact mul_lt_mul_of_pos_right hlt hA

/-- **1-bit-stage residual criterion (combined)**: with the optimal 1-bit sign
stage on a specific vector `x` (relative factor
`δ₁(x) = 1 - (∑|xᵢ|)²/(d·‖x‖²)` from `onebit_sign_optimal`), residual coding at
residual rate `R₂` beats direct coding at total rate `1 + R₂` iff
`δ₁(x) · c₂ · 4 < c_dir`. -/
theorem onebit_residual_vs_direct {ι : Type*} [Fintype ι] (x : ι → ℝ)
    (hx : 0 < ∑ i, (x i) ^ 2) {c_dir c₂ R₂ : ℝ} :
    (1 - (∑ i, |x i|) ^ 2 / ((Fintype.card ι : ℝ) * (∑ i, (x i) ^ 2))) * c₂ *
        (4 : ℝ) ^ (-R₂) * (∑ i, (x i) ^ 2) <
      c_dir * (4 : ℝ) ^ (-(1 + R₂)) * (∑ i, (x i) ^ 2) ↔
    (1 - (∑ i, |x i|) ^ 2 / ((Fintype.card ι : ℝ) * (∑ i, (x i) ^ 2))) * c₂ * 4 < c_dir := by
  have h := residual_vs_direct_iff (σ2 := ∑ i, (x i) ^ 2)
    (c_dir := c_dir) (c₂ := c₂)
    (δ₁ := 1 - (∑ i, |x i|) ^ 2 / ((Fintype.card ι : ℝ) * (∑ i, (x i) ^ 2)))
    (R₁ := 1) (R₂ := R₂) hx
  simpa using h

/-! ### 11. Zero-LDS SWAR Bit-Spread & No-Carry 4-Byte Negation (`patches/stc2_swar_dp4a.cu`) -/

/-- Exact 4-bit SWAR bit-spread into byte lanes 0..3 using magic multiplier `0x00204081`. -/
def swarSpread4 (v : UInt32) : UInt32 :=
  (v * 0x00204081) &&& 0x01010101

/-- Exact zero-LDS SWAR 4-byte signed INT8 packing of STC2 magnitudes `{12, 41, 72, 127}`
from 4-bit bit-planes `(a4, b4, s4)` for Ampere `__dp4a`. -/
def swarPack4Stc2 (a4 b4 s4 : UInt32) : UInt32 :=
  let a_b := swarSpread4 a4
  let b_b := swarSpread4 b4
  let s_b := swarSpread4 s4
  let mag4 := 0x0C0C0C0C + a_b * 29 + b_b * 60 + (a_b &&& b_b) * 26
  let xor4 := s_b * 0xFF
  (mag4 ^^^ xor4) + s_b

/-- Reference single-lane signed INT8 byte for STC2 code `(a, b, s)`. -/
def stc2LaneByte (a b s : Bool) : UInt32 :=
  let m : UInt32 := match a, b with
    | false, false => 12
    | true,  false => 41
    | false, true  => 72
    | true,  true  => 127
  if s then (256 - m) &&& 0xFF else m

/-- **SWAR 4-bit spread exactness**: for all 16 4-bit nibbles `v` and all 4 byte lanes `j`,
byte `j` of `(v * 0x00204081) &&& 0x01010101` equals bit `j` of `v` with zero carry bleed. -/
theorem swar_spread4_exact :
    ∀ v : Fin 16, ∀ j : Fin 4,
      ((swarSpread4 v.val.toUInt32 >>> (j.val.toUInt32 * 8)) &&& 0xFF) =
        ((v.val.toUInt32 >>> j.val.toUInt32) &&& 1) := by
  decide

/-- **SWAR 4-byte STC2 pack and no-carry negation exactness**: across all `16 × 16 × 16 = 4096`
4-weight plane triples `(a4, b4, s4)` and all 4 byte lanes `j`, `swarPack4Stc2` produces the
exact 8-bit two's-complement signed magnitude `±{12, 41, 72, 127}` in every byte lane with
zero cross-byte carry bleed and zero shared-memory LUT lookups. -/
theorem swar_pack4_stc2_exact :
    ∀ a4 : Fin 16, ∀ b4 : Fin 16, ∀ s4 : Fin 16, ∀ j : Fin 4,
      ((swarPack4Stc2 a4.val.toUInt32 b4.val.toUInt32 s4.val.toUInt32 >>> (j.val.toUInt32 * 8)) &&& 0xFF) =
        stc2LaneByte
          (((a4.val.toUInt32 >>> j.val.toUInt32) &&& 1) == 1)
          (((b4.val.toUInt32 >>> j.val.toUInt32) &&& 1) == 1)
          (((s4.val.toUInt32 >>> j.val.toUInt32) &&& 1) == 1) := by
  decide

/-! ### 12. MoE Routing-Weighted & Zipf-Engram KKT Water-Filling -/

/-- **MoE shared-vs-routed KKT water-filling gap**: for a shared tensor (active probability `1`,
curvature density `α_s > 0`) and a routed expert `e` (active routing probability `p_e > 0`,
conditional curvature density `α_e > 0`, expected curvature density `p_e * α_e`), the optimal
KKT bitwidth gap splits additively into the routing sparsity bonus `log(1 / p_e) / log 4`
(`+2.50` bits for `8/256 = 1/32` routing) plus the base curvature ratio `log(α_s / α_e) / log 4`. -/
theorem moe_routing_waterfilling_gap {α_s α_e p_e GM R_bar : ℝ}
    (hαs : 0 < α_s) (hαe : 0 < α_e) (hpe : 0 < p_e) (hGM : 0 < GM) :
    (R_bar + (Real.log (α_s / GM)) / (Real.log 4)) -
      (R_bar + (Real.log ((p_e * α_e) / GM)) / (Real.log 4)) =
      (Real.log (1 / p_e)) / (Real.log 4) + (Real.log (α_s / α_e)) / (Real.log 4) := by
  have hsub :
      (R_bar + (Real.log (α_s / GM)) / (Real.log 4)) -
        (R_bar + (Real.log ((p_e * α_e) / GM)) / (Real.log 4)) =
        (Real.log (α_s / GM) - Real.log ((p_e * α_e) / GM)) / (Real.log 4) := by
    ring
  rw [hsub, ← Real.log_div (div_pos hαs hGM).ne' (div_pos (mul_pos hpe hαe) hGM).ne']
  have hcancel : (α_s / GM) / ((p_e * α_e) / GM) = (1 / p_e) * (α_s / α_e) := by
    have hGMne : GM ≠ 0 := hGM.ne'
    have hpene : p_e ≠ 0 := hpe.ne'
    have hαene : α_e ≠ 0 := hαe.ne'
    field_simp
  rw [hcancel, Real.log_mul (div_pos one_pos hpe).ne' (div_pos hαs hαe).ne']
  ring

/-- **MoE intra-layer hot-vs-cold expert bitwidth gap**: for two routed experts with equal
conditional curvature density `α > 0` and routing probabilities `p_1, p_2 > 0`, the exact
optimal KKT bitwidth gap equals `log(p_1 / p_2) / log 4 = (1/2) log₂(p_1 / p_2)`. -/
theorem moe_hot_cold_expert_gap {α p_1 p_2 GM R_bar : ℝ}
    (hα : 0 < α) (hp1 : 0 < p_1) (hp2 : 0 < p_2) (hGM : 0 < GM) :
    (R_bar + (Real.log ((p_1 * α) / GM)) / (Real.log 4)) -
      (R_bar + (Real.log ((p_2 * α) / GM)) / (Real.log 4)) =
      (Real.log (p_1 / p_2)) / (Real.log 4) := by
  have hsub :
      (R_bar + (Real.log ((p_1 * α) / GM)) / (Real.log 4)) -
        (R_bar + (Real.log ((p_2 * α) / GM)) / (Real.log 4)) =
        (Real.log ((p_1 * α) / GM) - Real.log ((p_2 * α) / GM)) / (Real.log 4) := by
    ring
  rw [hsub, ← Real.log_div (div_pos (mul_pos hp1 hα) hGM).ne' (div_pos (mul_pos hp2 hα) hGM).ne']
  have hcancel : ((p_1 * α) / GM) / ((p_2 * α) / GM) = p_1 / p_2 := by
    have hGMne : GM ≠ 0 := hGM.ne'
    have hαne : α ≠ 0 := hα.ne'
    have hp2ne : p_2 ≠ 0 := hp2.ne'
    field_simp
  rw [hcancel]

/-- **Zipf-frequency Engram water-filling optimality**: for a uniform-width vocabulary table of
`V = |ι| > 0` equal-energy rows (`σ² > 0`) accessed with token probabilities `p : ι → ℝ`
(`p v > 0`, `∑ p v = 1`), any rate allocation `R : ι → ℝ` with average rate `(1/V) ∑ R v ≤ R_bar`
satisfies the universal lower bound `∑ p v * c * σ² * 4^{-R v} ≥ c * σ² * (V * GM(p)) * 4^{-R_bar}`,
and the Zipf allocation `R*(v) = R_bar + log(p v / GM(p)) / log 4` attains this bound exactly,
cutting expected Engram distortion by `AM(p) / GM(p) = 1 / (V * GM(p))` vs. uniform coding. -/
theorem engram_zipf_waterfilling_optimal {ι : Type*} [Fintype ι] [Nonempty ι]
    (p R : ι → ℝ) (c σ2 R_bar : ℝ)
    (hp : ∀ v, 0 < p v) (hc : 0 < c) (hσ : 0 < σ2)
    (hbudget : (∑ v : ι, (1 / (Fintype.card ι : ℝ)) * R v) ≤ R_bar) :
    let V : ℝ := (Fintype.card ι : ℝ)
    let GM_p := ∏ v : ι, (p v) ^ (1 / V)
    let R_star : ι → ℝ := fun v => R_bar + (Real.log (p v / GM_p)) / (Real.log 4)
    (c * σ2 * (V * GM_p) * (4 : ℝ) ^ (-R_bar) ≤ ∑ v : ι, p v * c * σ2 * (4 : ℝ) ^ (-R v)) ∧
      ((∑ v : ι, (1 / V) * R_star v = R_bar) ∧
        (∑ v : ι, p v * c * σ2 * (4 : ℝ) ^ (-R_star v) =
          c * σ2 * (V * GM_p) * (4 : ℝ) ^ (-R_bar))) := by
  intro V GM_p R_star
  have hV : 0 < V := Nat.cast_pos.mpr Fintype.card_pos
  have hVne : V ≠ 0 := hV.ne'
  have hN : ∀ _v : ι, (0 : ℝ) < 1 := fun _ => one_pos
  have hNtot_eq : (∑ _v : ι, (1 : ℝ)) = V := by
    simp [V]
  have hNtot : 0 < ∑ _v : ι, (1 : ℝ) := by rwa [hNtot_eq]
  set α : ι → ℝ := fun v => V * p v * σ2
  have hα : ∀ v, 0 < α v := fun v => mul_pos (mul_pos hV (hp v)) hσ
  have hGM_eq : (∏ v : ι, (α v) ^ ((1 : ℝ) / (∑ _u : ι, (1 : ℝ)))) = V * σ2 * GM_p := by
    simp_rw [hNtot_eq, α]
    have hsplit : ∀ v : ι, (V * p v * σ2) ^ (1 / V) = (V * σ2) ^ (1 / V) * (p v) ^ (1 / V) := by
      intro v
      have hcomm : V * p v * σ2 = (V * σ2) * p v := by ring
      rw [hcomm, Real.mul_rpow (mul_pos hV hσ).le (hp v).le]
    simp_rw [hsplit, Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ]
    have hpow : ((V * σ2) ^ (1 / V)) ^ Fintype.card ι = V * σ2 := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (mul_pos hV hσ).le]
      have hmul : (1 / V) * (Fintype.card ι : ℝ) = 1 := by
        change (1 / V) * V = 1
        exact one_div_mul_cancel hVne
      rw [hmul, Real.rpow_one]
    rw [hpow]
  have hterm_eq : ∀ f : ι → ℝ,
      (∑ v : ι, ((1 : ℝ) / (∑ _u : ι, (1 : ℝ))) * c * α v * (4 : ℝ) ^ (-f v)) =
        ∑ v : ι, p v * c * σ2 * (4 : ℝ) ^ (-f v) := by
    intro f
    apply Finset.sum_congr rfl
    intro v _
    simp only [hNtot_eq, α]
    field_simp
  have hR_star_eq : ∀ v : ι,
      R_bar + (Real.log (α v / (∏ u : ι, (α u) ^ ((1 : ℝ) / (∑ _w : ι, (1 : ℝ)))))) / (Real.log 4) =
        R_star v := by
    intro v
    rw [hGM_eq]
    have hratio : α v / (V * σ2 * GM_p) = p v / GM_p := by
      simp only [α]
      have hσne : σ2 ≠ 0 := hσ.ne'
      have hGMne : GM_p ≠ 0 :=
        (Finset.prod_pos fun u _ => Real.rpow_pos_of_pos (hp u) _).ne'
      field_simp
    rw [hratio]
  set R_act : ℝ := ∑ v : ι, (1 / V) * R v
  have hbud_eq : (∑ v : ι, ((1 : ℝ) / (∑ _u : ι, (1 : ℝ))) * R v) = R_act := by
    simp [R_act, hNtot_eq]
  have hlb_act := global_kl_frontier_lower_bound (fun _ => (1 : ℝ)) α R c R_act
    hN hNtot hα hc hbud_eq
  have hpow_mono : (4 : ℝ) ^ (-R_bar) ≤ (4 : ℝ) ^ (-R_act) :=
    Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 4) (neg_le_neg hbudget)
  have hGM_pos : 0 < GM_p :=
    Finset.prod_pos fun u _ => Real.rpow_pos_of_pos (hp u) _
  have hcoeff_pos : 0 < c * (V * σ2 * GM_p) :=
    mul_pos hc (mul_pos (mul_pos hV hσ) hGM_pos)
  have hlb : c * (V * σ2 * GM_p) * (4 : ℝ) ^ (-R_bar) ≤
      ∑ v : ι, ((1 : ℝ) / (∑ _u : ι, (1 : ℝ))) * c * α v * (4 : ℝ) ^ (-R v) := by
    rw [hGM_eq] at hlb_act
    exact le_trans (mul_le_mul_of_nonneg_left hpow_mono hcoeff_pos.le) hlb_act
  have hatt := global_kl_frontier_attains (fun _ => (1 : ℝ)) α c R_bar hN hNtot hα
  refine ⟨?_, ?_, ?_⟩
  · rw [hterm_eq R] at hlb
    linarith
  · have h1 := hatt.1
    simp_rw [hR_star_eq, hNtot_eq] at h1
    exact h1
  · have h2 := hatt.2
    simp_rw [hR_star_eq] at h2
    rw [hGM_eq, hterm_eq R_star] at h2
    linarith

/-! ### 13. Feedforward `nu=4` Trellis SIMD Identity & 3-Plane STC2 Walsh Collapse (`patches/stc2_cpu_ssse3.cpp`) -/

/-- **Exact 3-plane STC2 Walsh collapse**: for uniform half-integer STC2 magnitudes
`(0.5, 1.5, 2.5, 3.5)`, the 4th Walsh coefficient `c₃ = (0.5 - 1.5 - 2.5 + 3.5) / 4`
vanishes identically, collapsing 4-plane Walsh-LUT GEMV to 3 binary sign planes
`2·s - (1/2)·(s ⊕ a) - (s ⊕ b)` with 25% fewer `pshufb` lookups. -/
theorem stc2_walsh_3plane_exact (s a b : Bool) :
    boolSign s * mag4 (1/2) (3/2) (5/2) (7/2) a b =
      2 * boolSign s - (1/2) * boolSign (xor s a) - boolSign (xor s b) := by
  cases s <;> cases a <;> cases b <;> norm_num [boolSign, mag4]

/-- 4-bit reversal used once at pack time to align `s0` with `prev_tau` in `patches/stc2_cpu_ssse3.cpp`. -/
def bitrev4U32 (s0 : UInt32) : UInt32 :=
  ((s0 &&& 1) <<< 3) ||| ((s0 &&& 2) <<< 1) ||| ((s0 &&& 4) >>> 1) ||| ((s0 &&& 8) >>> 3)

/-- Single serial bit-step of the feedforward example, not the (11,7) feedback decoder:
returns `(next_state, y_bit)`. -/
def nu4Step (s tk : UInt32) : UInt32 × UInt32 :=
  let reg := (s <<< 1) ||| (tk &&& (1 : UInt32))
  let yk := (reg &&& (1 : UInt32)) ^^^ ((reg >>> 1) &&& (1 : UInt32)) ^^^ ((reg >>> 4) &&& (1 : UInt32))
  (reg &&& (0x0F : UInt32), yk)

/-- 8-step serial shift-register rollout of the feedforward example (`A = 0x13`). -/
def nu4SerialByte (s0 tau8 : UInt32) : UInt32 :=
  let (s1, y0) := nu4Step s0 (tau8 >>> 0)
  let (s2, y1) := nu4Step s1 (tau8 >>> 1)
  let (s3, y2) := nu4Step s2 (tau8 >>> 2)
  let (s4, y3) := nu4Step s3 (tau8 >>> 3)
  let (s5, y4) := nu4Step s4 (tau8 >>> 4)
  let (s6, y5) := nu4Step s5 (tau8 >>> 5)
  let (s7, y6) := nu4Step s6 (tau8 >>> 6)
  let (_,  y7) := nu4Step s7 (tau8 >>> 7)
  y0 ||| (y1 <<< 1) ||| (y2 <<< 2) ||| (y3 <<< 3) |||
    (y4 <<< 4) ||| (y5 <<< 5) ||| (y6 <<< 6) ||| (y7 <<< 7)

/-- 6-instruction pure-SSSE3 feedforward `nu=4` byte decode (`patches/stc2_cpu_ssse3.cpp`):
`ym8 = tau8 ⊕ ((tau8 << 1) | (prev >> 7)) ⊕ ((tau8 << 4) | (prev >> 4))` where `prev = bitrev4(s0) << 4`. -/
def nu4FeedforwardByte (s0 tau8 : UInt32) : UInt32 :=
  let prev := bitrev4U32 s0 <<< 4
  let sh1 := ((tau8 <<< 1) &&& (0xFE : UInt32)) ||| ((prev >>> 7) &&& (0x01 : UInt32))
  let sh4 := ((tau8 <<< 4) &&& (0xF0 : UInt32)) ||| ((prev >>> 4) &&& (0x0F : UInt32))
  (tau8 ^^^ sh1 ^^^ sh4) &&& (0xFF : UInt32)

set_option maxHeartbeats 1200000 in
/-- **Feedforward `nu=4` trellis SIMD exactness**: across all `16 × 256 = 4096` pairs `(s0, tau8)`
(indexed as `tau8 = 16 * hi + lo`), the zero-table 6-instruction feedforward formula `nu4FeedforwardByte`
produces the bit-exact same 8-bit sign parity mask as the serial `nu=4` shift-register trellis `nu4SerialByte`. -/
theorem nu4_feedforward_byte_exact :
    ∀ s0 : Fin 16, ∀ hi : Fin 16, ∀ lo : Fin 16,
      let tau8 : UInt32 := (hi.val * 16 + lo.val).toUInt32
      nu4FeedforwardByte s0.val.toUInt32 tau8 =
        nu4SerialByte s0.val.toUInt32 tau8 := by
  decide

end STCQuant.EnergyFlowMorphisms
