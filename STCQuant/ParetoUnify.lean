/-
  OPQ/ParetoUnify.lean
  One parameter space and one defect-factorisation statement assembling the
  continuous Pareto variables proved in the synced modules:

    * `theta > 0`   water level        (`BandSSTCQ.waterAvgRateOf`, band surface)
    * `mu >= 0`     bias trade-off     (`ConformalSymmetry.joint_pareto_wall`)
    * `t in [0,1]`  architecture mixture (`BandSSTCQ.mixedDistortion` segment)
    * `b > 0`       scale block        (`BandSSTCQ.packedKVBpe` spectrum)
    * mode partitions `Fin B x Fin K x Fin L` (`BandSSTCQ.three_mode_*`)

  What is proved here, and what is only assembled:

  NEW (small, elementary):
    * the abstract telescoping defect factorisation for a chain
      `0 < W <= A <= C` (resp. `W <= A <= B <= C`): each ratio defect is `>= 1`
      and the total equals the wall iff every defect equals `1`
      (`defect_factorization_two`, `defect_factorization_three`);
    * the wall-tightness criterion: the conformal optimum equals the wall
      `W(R,mu)` iff the code is Shannon-tight, `alpha = 1 - 4^{-R}`
      (`conformalOptValue_eq_paretoWall_iff`), by cancelling denominators;
    * hence the conformal equality case: joint objective `= W(R,mu)` iff
      Shannon-tight AND `s = s*(mu)` (`conformal_defect_factorization`);
    * the three-mode all-defects-one criterion, by squeezing
      `geoFine <= geoMid <= geoCoarse <= meanAll`
      (`three_mode_defect_factorization`);
    * connectedness of the product parameter space, the exact interval
      ranges of its complexity and packed-rate coordinates, and IVT
      attainment of intermediate distortions along the water level
      (`paretoParamSpace_connected`, `pareto_complexity_range`,
      `pareto_rate_range`, `paretoDistortion_attains_between`).

  ASSEMBLY (no new inequality): the conformal instantiation of the telescope
  (`joint_pareto_wall` + `optimal_scale_rational`), the metric gain defects
  (`gain_factorization` + `isotropy_factor_ge_one`), the shrinkage factor
  `>= 1` (`spectral_amgm_isotropy`), and the headline conjunction
  `pareto_unified`, whose conjuncts are exactly the component theorems.

  NOT proved anywhere in this file (and not asserted):
    * No packing factor `pack(nu)` and no rate law in a state count `nu` is
      defined or proved. The library contains the finite tower bounds
      `lattice_packing_tower_bounds` (dimensions 1, 8, 16, 24 only) and the
      bijection `sstcq_triangular_energy_bijection`, whose conclusion is a
      bijection/energy statement, not a distortion-vs-`nu` law.
    * The shaped Shannon value `4^{-R} * S(D)` is strictly above `4^{-R}` at
      every finite `D` and tends to it only as `D -> infinity`
      (`shannon_wall_infimum`, from `finite_dim_shannon_strict_gap`); the
      shaping wall is an infimum, never attained at finite dimension. This
      is distinct from the conformal wall `W(R,mu)`, whose equality case is
      characterised above but whose tightness hypothesis `alpha = 1 - 4^{-R}`
      is not proved to be realised by any code at a prescribed rate.
    * No inequality compares the (unnormalised) band-surface distortion with
      the (normalised) conformal wall `W(R,mu)`; the two normalisations are
      different objects. The abstract telescope takes the ordering
      `W <= A <= C` as a hypothesis, instantiated only inside the conformal
      normalisation (and, separately, inside the three-mode normalisation).
    * `mu` does not enter the band/mixed distortion, and `theta` does not
      enter the conformal objective except through the free rate slot `R`
      of `W(R,mu)`. There is no proved coupling between the `mu` coordinate
      and the `(theta, t, b)` coordinates beyond that shared slot.
-/
import STCQuant.BandSSTCQ
import STCQuant.ConformalSymmetry
import STCQuant.MetricTransformCoding

namespace OPQ.ParetoUnify

open Finset Real Matrix
open OPQ.BandSSTCQ OPQ.ConformalSymmetry OPQ.LatticePacking
open OPQ.MetricTransformCoding OPQ.SpectralWaterFilling

/-! ### The wall form `W(R, mu)` (from `joint_pareto_wall`) -/

/-- **Joint Pareto Wall** `W(R, mu) = 4^{-R} (1 + mu) / (1 + mu - mu * 4^{-R})`:
the lower-bound form of `ConformalSymmetry.joint_pareto_wall`. At `mu = 0`
it is the Shannon value `4^{-R}`; as `mu -> infinity` it tends to the
unbiased wall `1 / (4^R - 1)` (`joint_pareto_wall_tendsto`). -/
noncomputable def paretoWall (R mu : ℝ) : ℝ :=
  (4 : ℝ) ^ (-R) * (1 + mu) / (1 + mu - mu * (4 : ℝ) ^ (-R))

theorem paretoWall_mu_zero (R : ℝ) : paretoWall R 0 = (4 : ℝ) ^ (-R) := by
  simp [paretoWall]

theorem paretoWall_pos {R mu : ℝ} (hmu : 0 ≤ mu) (hq : (4 : ℝ) ^ (-R) ≤ 1) :
    0 < paretoWall R mu := by
  have hqpos : (0 : ℝ) < (4 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) _
  have hle : mu * (4 : ℝ) ^ (-R) ≤ mu * 1 := mul_le_mul_of_nonneg_left hq hmu
  have hden : (0 : ℝ) < 1 + mu - mu * (4 : ℝ) ^ (-R) := by linarith
  unfold paretoWall
  exact div_pos (mul_pos hqpos (by linarith)) hden

/-- The wall dominates the Shannon value at the same rate, for `mu >= 0`
and `4^{-R} <= 1`: the factor `(1+mu)/(1+mu-mu*4^{-R})` is `>= 1`. -/
theorem paretoWall_ge_shannon {R mu : ℝ} (hmu : 0 ≤ mu) (hq : (4 : ℝ) ^ (-R) ≤ 1) :
    (4 : ℝ) ^ (-R) ≤ paretoWall R mu := by
  have hqpos : (0 : ℝ) < (4 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) _
  have hle : mu * (4 : ℝ) ^ (-R) ≤ mu * 1 := mul_le_mul_of_nonneg_left hq hmu
  have hden : (0 : ℝ) < 1 + mu - mu * (4 : ℝ) ^ (-R) := by linarith
  have hfactor : 1 ≤ (1 + mu) / (1 + mu - mu * (4 : ℝ) ^ (-R)) :=
    (one_le_div hden).mpr (by
      have hnn := mul_nonneg hmu hqpos.le
      linarith)
  calc (4 : ℝ) ^ (-R) = (4 : ℝ) ^ (-R) * 1 := (mul_one _).symm
    _ ≤ (4 : ℝ) ^ (-R) * ((1 + mu) / (1 + mu - mu * (4 : ℝ) ^ (-R))) :=
        mul_le_mul_of_nonneg_left hfactor hqpos.le
    _ = paretoWall R mu := by unfold paretoWall; ring

/-- Re-export of `joint_pareto_wall_tendsto` for the named wall form. -/
theorem paretoWall_tendsto {R : ℝ} (hR : (4 : ℝ) ^ (-R) < 1) :
    Filter.Tendsto (fun mu : ℝ => paretoWall R mu) Filter.atTop
      (nhds (1 / ((4 : ℝ) ^ R - 1))) := by
  simpa [paretoWall] using joint_pareto_wall_tendsto hR

/-! ### Abstract telescoping defect factorisation (NEW) -/

theorem eq_one_and_eq_one_of_mul_eq_one {a b : ℝ} (ha : 1 ≤ a) (hb : 1 ≤ b)
    (h : a * b = 1) : a = 1 ∧ b = 1 := by
  have h1 : a ≤ a * b := le_mul_of_one_le_right (by linarith) hb
  have h2 : b ≤ a * b := le_mul_of_one_le_left (by linarith) ha
  constructor <;> linarith

/-- **Abstract Defect Factorisation (two defects)**: for `0 < W <= A <= C`,
`C = W * (A/W) * (C/A)`, both factors are `>= 1`, and `C = W` iff both
factors equal `1`. The ordering `W <= A <= C` is a hypothesis; this lemma
is pure algebra and asserts no distortion inequality by itself. -/
theorem defect_factorization_two {W A C : ℝ} (hW : 0 < W) (hWA : W ≤ A)
    (hAC : A ≤ C) :
    C = W * (A / W) * (C / A) ∧ 1 ≤ A / W ∧ 1 ≤ C / A ∧
    (C = W ↔ A / W = 1 ∧ C / A = 1) := by
  have hA : 0 < A := lt_of_lt_of_le hW hWA
  have hf1 : 1 ≤ A / W := (one_le_div hW).mpr hWA
  have hf2 : 1 ≤ C / A := (one_le_div hA).mpr hAC
  have hfact : C = W * (A / W) * (C / A) := by
    field_simp
  refine ⟨hfact, hf1, hf2, ?_⟩
  constructor
  · intro hCW
    have hprod : (A / W) * (C / A) = 1 := by
      apply mul_left_cancel₀ hW.ne'
      show W * ((A / W) * (C / A)) = W * 1
      rw [mul_one]
      have e : W * ((A / W) * (C / A)) = C := by field_simp
      rw [e, hCW]
    exact eq_one_and_eq_one_of_mul_eq_one hf1 hf2 hprod
  · rintro ⟨h1, h2⟩
    rw [hfact, h1, h2, mul_one, mul_one]

/-- **Abstract Defect Factorisation (three defects)**: for
`0 < W <= A <= B <= C`, `C = W * (A/W) * (B/A) * (C/B)`, each factor is
`>= 1`, and `C = W` iff all three factors equal `1`. -/
theorem defect_factorization_three {W A B C : ℝ} (hW : 0 < W) (hWA : W ≤ A)
    (hAB : A ≤ B) (hBC : B ≤ C) :
    C = W * (A / W) * (B / A) * (C / B) ∧ 1 ≤ A / W ∧ 1 ≤ B / A ∧ 1 ≤ C / B ∧
    (C = W ↔ A / W = 1 ∧ B / A = 1 ∧ C / B = 1) := by
  have hA : 0 < A := lt_of_lt_of_le hW hWA
  have hB : 0 < B := lt_of_lt_of_le hA hAB
  have hf1 : 1 ≤ A / W := (one_le_div hW).mpr hWA
  have hf2 : 1 ≤ B / A := (one_le_div hA).mpr hAB
  have hf3 : 1 ≤ C / B := (one_le_div hB).mpr hBC
  have hfact : C = W * (A / W) * (B / A) * (C / B) := by
    field_simp
  refine ⟨hfact, hf1, hf2, hf3, ?_⟩
  constructor
  · intro hCW
    have hprod : (A / W) * (B / A) * (C / B) = 1 := by
      apply mul_left_cancel₀ hW.ne'
      show W * ((A / W) * (B / A) * (C / B)) = W * 1
      rw [mul_one]
      have e : W * ((A / W) * (B / A) * (C / B)) = C := by
        field_simp
      rw [e, hCW]
    have hf12 : 1 ≤ (A / W) * (B / A) := by
      calc (1 : ℝ) = 1 * 1 := (mul_one 1).symm
        _ ≤ (A / W) * (B / A) :=
            mul_le_mul hf1 hf2 zero_le_one (by linarith)
    obtain ⟨h12, h3⟩ := eq_one_and_eq_one_of_mul_eq_one hf12 hf3 hprod
    obtain ⟨h1, h2⟩ := eq_one_and_eq_one_of_mul_eq_one hf1 hf2 h12
    exact ⟨h1, h2, h3⟩
  · rintro ⟨h1, h2, h3⟩
    rw [hfact, h1, h2, h3, mul_one, mul_one, mul_one]

/-! ### Conformal instantiation: wall defect × scale defect (NEW equality case) -/

/-- Joint conformal objective `J_mu(s) = NMSE(s) + mu * Bias(s)^2`. -/
noncomputable def conformalJoint {D : ℕ} (y c : Fin D → ℝ) (mu s : ℝ) : ℝ :=
  normMSE y c s + mu * (relSelfBias y c s) ^ 2

/-- Rational optimal scale `s*(mu)` of `optimal_scale_rational`. -/
noncomputable def optScale {D : ℕ} (y c : Fin D → ℝ) (mu : ℝ) : ℝ :=
  dotProduct y c * (1 + mu) / (normSq c + mu * (dotProduct y c) ^ 2 / normSq y)

/-- Joint objective at the optimal scale, `J*(mu) = J_mu(s*(mu))`. -/
noncomputable def conformalOptValue {D : ℕ} (y c : Fin D → ℝ) (mu : ℝ) : ℝ :=
  conformalJoint y c mu (optScale y c mu)

lemma cosSqAlign_nonneg_of {D : ℕ} (y c : Fin D → ℝ) : 0 ≤ cosSqAlign y c := by
  unfold cosSqAlign
  exact div_nonneg (sq_nonneg _) (mul_nonneg (normSq_nonneg y) (normSq_nonneg c))

theorem conformalOptValue_eq {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (hdot : 0 < dotProduct y c)
    (mu : ℝ) (hmu : 0 ≤ mu) :
    conformalOptValue y c mu
      = (1 - cosSqAlign y c) * (1 + mu) / (1 + mu * cosSqAlign y c) := by
  unfold conformalOptValue conformalJoint optScale
  exact joint_optimal_value y c hc hy hdot mu hmu

theorem conformalOptValue_pos {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (hdot : 0 < dotProduct y c)
    (mu : ℝ) (hmu : 0 ≤ mu) (R : ℝ)
    (hshannon : (4 : ℝ) ^ (-R) ≤ 1 - cosSqAlign y c) :
    0 < conformalOptValue y c mu := by
  have hqpos : (0 : ℝ) < (4 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) _
  have hα0 := cosSqAlign_nonneg_of y c
  have hden : (0 : ℝ) < 1 + mu * cosSqAlign y c :=
    by positivity
  rw [conformalOptValue_eq y c hc hy hdot mu hmu]
  exact div_pos (mul_pos (by linarith) (by linarith)) hden

/-- Wall `<=` conformal optimum: first conjunct of `joint_pareto_wall`. -/
theorem paretoWall_le_conformalOptValue {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (hdot : 0 < dotProduct y c)
    (mu : ℝ) (hmu : 0 ≤ mu) (R : ℝ)
    (hshannon : (4 : ℝ) ^ (-R) ≤ 1 - cosSqAlign y c) :
    paretoWall R mu ≤ conformalOptValue y c mu := by
  have h := (joint_pareto_wall y c hc hy hdot mu hmu R hshannon).1
  unfold paretoWall conformalOptValue conformalJoint optScale
  exact h

/-- Conformal optimum `<=` objective at any scale: `joint_pareto_wall`.2. -/
theorem conformalOptValue_le_conformalJoint {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (hdot : 0 < dotProduct y c)
    (mu : ℝ) (hmu : 0 ≤ mu) (R : ℝ)
    (hshannon : (4 : ℝ) ^ (-R) ≤ 1 - cosSqAlign y c) (s : ℝ) :
    conformalOptValue y c mu ≤ conformalJoint y c mu s := by
  have h := (joint_pareto_wall y c hc hy hdot mu hmu R hshannon).2 s
  unfold conformalOptValue conformalJoint optScale
  exact h

/-- **Wall Tightness Criterion (NEW)**: `J*(mu) = W(R,mu)` iff the code is
Shannon-tight, `alpha = 1 - 4^{-R}`. Cross-multiplying the two explicit
forms, the difference of the numerators is `(1+mu)^2 * (1 - alpha - 4^{-R})`. -/
theorem conformalOptValue_eq_paretoWall_iff {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (hdot : 0 < dotProduct y c)
    (mu : ℝ) (hmu : 0 ≤ mu) (R : ℝ)
    (hshannon : (4 : ℝ) ^ (-R) ≤ 1 - cosSqAlign y c) :
    conformalOptValue y c mu = paretoWall R mu
      ↔ cosSqAlign y c = 1 - (4 : ℝ) ^ (-R) := by
  have hα0 := cosSqAlign_nonneg_of y c
  have hq1 : (4 : ℝ) ^ (-R) ≤ 1 := by linarith
  have hd1 : (0 : ℝ) < 1 + mu * cosSqAlign y c := by
    have := mul_nonneg hmu hα0
    linarith
  have hd2 : (0 : ℝ) < 1 + mu - mu * (4 : ℝ) ^ (-R) := by
    have hle : mu * (4 : ℝ) ^ (-R) ≤ mu * 1 := mul_le_mul_of_nonneg_left hq1 hmu
    linarith
  rw [conformalOptValue_eq y c hc hy hdot mu hmu]
  unfold paretoWall
  rw [div_eq_div_iff hd1.ne' hd2.ne']
  have e : (1 - cosSqAlign y c) * (1 + mu) * (1 + mu - mu * (4 : ℝ) ^ (-R))
      - (4 : ℝ) ^ (-R) * (1 + mu) * (1 + mu * cosSqAlign y c)
      = (1 + mu) ^ 2 * (1 - cosSqAlign y c - (4 : ℝ) ^ (-R)) := by ring
  have hsq : (0 : ℝ) < (1 + mu) ^ 2 := by positivity
  constructor
  · intro h
    have h0 : (1 + mu) ^ 2 * (1 - cosSqAlign y c - (4 : ℝ) ^ (-R)) = 0 := by
      linarith [e, h]
    rcases mul_eq_zero.mp h0 with hsq0 | hlin
    · exact absurd hsq0 hsq.ne'
    · linarith
  · intro hαeq
    have h0 : (1 + mu) ^ 2 * (1 - cosSqAlign y c - (4 : ℝ) ^ (-R)) = 0 := by
      rw [hαeq]
      ring
    linarith [e, h0]

/-- **Conformal Defect Factorisation (unified wall × rate × scale)**:
for every scale `s`, rate `R` satisfying the Shannon hypothesis at `(y,c)`,
and trade-off `mu >= 0`,
`J_mu(s) = W(R,mu) * f_rate * f_scale` with
`f_rate = J*(mu)/W(R,mu) >= 1` and `f_scale = J_mu(s)/J*(mu) >= 1`, and
`J_mu(s) = W(R,mu)` iff the code is Shannon-tight (`alpha = 1 - 4^{-R}`)
and the scale is optimal (`s = s*(mu)`). The two ordering inputs are
`joint_pareto_wall` (both conjuncts); the equality case is new. -/
theorem conformal_defect_factorization {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (hdot : 0 < dotProduct y c)
    (mu : ℝ) (hmu : 0 ≤ mu) (R : ℝ)
    (hshannon : (4 : ℝ) ^ (-R) ≤ 1 - cosSqAlign y c) (s : ℝ) :
    conformalJoint y c mu s
      = paretoWall R mu * (conformalOptValue y c mu / paretoWall R mu)
        * (conformalJoint y c mu s / conformalOptValue y c mu)
    ∧ 1 ≤ conformalOptValue y c mu / paretoWall R mu
    ∧ 1 ≤ conformalJoint y c mu s / conformalOptValue y c mu
    ∧ (conformalJoint y c mu s = paretoWall R mu
        ↔ cosSqAlign y c = 1 - (4 : ℝ) ^ (-R) ∧ s = optScale y c mu) := by
  have hα0 := cosSqAlign_nonneg_of y c
  have hq1 : (4 : ℝ) ^ (-R) ≤ 1 := by linarith
  have hW : 0 < paretoWall R mu := paretoWall_pos hmu hq1
  have hA : 0 < conformalOptValue y c mu :=
    conformalOptValue_pos y c hc hy hdot mu hmu R hshannon
  have hWA := paretoWall_le_conformalOptValue y c hc hy hdot mu hmu R hshannon
  have hAC := conformalOptValue_le_conformalJoint y c hc hy hdot mu hmu R hshannon s
  obtain ⟨hfact, hf1, hf2, heq⟩ := defect_factorization_two hW hWA hAC
  have htight := conformalOptValue_eq_paretoWall_iff y c hc hy hdot mu hmu R hshannon
  have hscale : conformalJoint y c mu s = conformalOptValue y c mu
      ↔ s = optScale y c mu := by
    unfold conformalJoint conformalOptValue optScale
    exact (optimal_scale_rational y c hc hy hdot mu hmu).2.1 s
  refine ⟨hfact, hf1, hf2, ?_⟩
  constructor
  · intro hCW
    obtain ⟨h1, h2⟩ := heq.mp hCW
    exact ⟨htight.mp ((div_eq_one_iff_eq hW.ne').mp h1),
      hscale.mp ((div_eq_one_iff_eq hA.ne').mp h2)⟩
  · rintro ⟨hαeq, hseq⟩
    apply heq.mpr
    exact ⟨(div_eq_one_iff_eq hW.ne').mpr (htight.mpr hαeq),
      (div_eq_one_iff_eq hA.ne').mpr (hscale.mpr hseq)⟩

/-! ### Three-mode instantiation (NEW all-defects-one criterion) -/

lemma geoFineOf_pos_of {B K L : ℕ} {lam : Fin B → Fin K → Fin L → ℝ}
    (hlam : ∀ b k l, 0 < lam b k l) : 0 < geoFineOf lam := by
  unfold geoFineOf
  exact Real.rpow_pos_of_pos
    (Finset.prod_pos (fun b _ => Finset.prod_pos (fun k _ =>
      Finset.prod_pos (fun l _ => hlam b k l)))) _

/-- **Three-Mode Defect Factorisation (lifted)**: `meanAll` is `geoFine`
times the three mode defects `(geoMid/geoFine) * (geoCoarse/geoMid) *
(meanAll/geoCoarse)`, each `>= 1` by `geoFine_le_geoMid`,
`geoMid_le_geoCoarse`, `geoCoarse_le_meanAll`; all defects equal `1` iff
the spectrum is constant across all three modes (squeeze through the
chain plus `geoFine_eq_meanAll_iff`). -/
theorem three_mode_defect_factorization {B K L : ℕ} (hB : 0 < B) (hK : 0 < K)
    (hL : 0 < L) {lam : Fin B → Fin K → Fin L → ℝ} (hlam : ∀ b k l, 0 < lam b k l) :
    meanAllOf lam = geoFineOf lam * (geoMidOf lam / geoFineOf lam)
        * (geoCoarseOf lam / geoMidOf lam) * (meanAllOf lam / geoCoarseOf lam)
    ∧ 1 ≤ geoMidOf lam / geoFineOf lam
    ∧ 1 ≤ geoCoarseOf lam / geoMidOf lam
    ∧ 1 ≤ meanAllOf lam / geoCoarseOf lam
    ∧ (meanAllOf lam = geoFineOf lam ↔ ∀ b k l, lam b k l = meanAllOf lam)
    ∧ ((geoMidOf lam / geoFineOf lam = 1 ∧ geoCoarseOf lam / geoMidOf lam = 1
        ∧ meanAllOf lam / geoCoarseOf lam = 1)
      ↔ ∀ b k l, lam b k l = meanAllOf lam) := by
  have h1 : geoFineOf lam ≤ geoMidOf lam := geoFine_le_geoMid hB hK hL hlam
  have h2 : geoMidOf lam ≤ geoCoarseOf lam := geoMid_le_geoCoarse hB hK hL hlam
  have h3 : geoCoarseOf lam ≤ meanAllOf lam := geoCoarse_le_meanAll hB hK hL hlam
  have hf : 0 < geoFineOf lam := geoFineOf_pos_of hlam
  obtain ⟨hfact, hf1, hf2, hf3, heq⟩ := defect_factorization_three hf h1 h2 h3
  have hconst : geoFineOf lam = meanAllOf lam
      ↔ ∀ b k l, lam b k l = meanAllOf lam :=
    geoFine_eq_meanAll_iff hB hK hL hlam
  have hmean : meanAllOf lam = geoFineOf lam ↔ ∀ b k l, lam b k l = meanAllOf lam :=
    eq_comm.trans hconst
  refine ⟨hfact, hf1, hf2, hf3, hmean, ?_⟩
  exact heq.symm.trans hmean

/-! ### Metric gain and shrinkage defects (assembly) -/

/-- **Metric Gain Defects**: the flat/optimum distortion ratio is exactly
`K(Sigma) * K(M)` (`gain_factorization`), each isotropy factor is `>= 1`
(`isotropy_factor_ge_one`), and the ratio is `1` iff both factors are `1`. -/
theorem metric_gain_defects {n : Type*} [Fintype n] [DecidableEq n]
    {Sig M : Matrix n n ℝ} (hS : Sig.PosDef) (hM : M.PosDef)
    (hn : 0 < Fintype.card n) (R : ℝ) :
    ((Fintype.card n : ℝ) * ((Sig.trace / Fintype.card n) * (M.trace / Fintype.card n)) *
        (4 : ℝ) ^ (-R)) /
      ((Fintype.card n : ℝ) * (Sig.det * M.det) ^ ((Fintype.card n : ℝ)⁻¹) * (4 : ℝ) ^ (-R)) =
      isotropyFactor Sig * isotropyFactor M
    ∧ 1 ≤ isotropyFactor Sig ∧ 1 ≤ isotropyFactor M
    ∧ (((Fintype.card n : ℝ) * ((Sig.trace / Fintype.card n) * (M.trace / Fintype.card n)) *
        (4 : ℝ) ^ (-R)) /
      ((Fintype.card n : ℝ) * (Sig.det * M.det) ^ ((Fintype.card n : ℝ)⁻¹) * (4 : ℝ) ^ (-R)) = 1
      ↔ isotropyFactor Sig = 1 ∧ isotropyFactor M = 1) := by
  have hg := gain_factorization hS hM hn R
  have hs := isotropy_factor_ge_one hS hn
  have hm := isotropy_factor_ge_one hM hn
  refine ⟨hg, hs, hm, ?_⟩
  constructor
  · intro h
    exact eq_one_and_eq_one_of_mul_eq_one hs hm (hg.symm.trans h)
  · rintro ⟨h1, h2⟩
    rw [hg, h1, h2, mul_one]

/-- **Shrinkage Regret Factor `>= 1`**: the convex factor in
`shrinkage_regret_bound`, `(1-p) K_iso(gamma) + p K_iso(1/rho)`, is `>= 1`
for `p in [0,1]`, since each `K_iso >= 1` by `spectral_amgm_isotropy`.
This is an inequality-side defect only: `shrinkage_regret_bound` is a
bound `D_p <= D* * factor`, not an exact factorisation. -/
theorem shrinkage_factor_ge_one {L : ℕ} (hL : 0 < L) (γ ρ : Fin L → ℝ)
    (hγ : ∀ l, 0 < γ l) (hρ : ∀ l, 0 < ρ l) {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    1 ≤ (1 - p) * isoDefect (fun _ => (L : ℝ)⁻¹) γ
      + p * isoDefect (fun _ => (L : ℝ)⁻¹) (fun l => (ρ l)⁻¹) := by
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  have hw : ∀ _i : Fin L, (0 : ℝ) < (L : ℝ)⁻¹ := fun _ => inv_pos.mpr hLpos
  have hw_sum : ∑ _i : Fin L, (L : ℝ)⁻¹ = 1 := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_inv_cancel₀ hLpos.ne']
  have hKγ : 1 ≤ isoDefect (fun _ => (L : ℝ)⁻¹) γ :=
    (spectral_amgm_isotropy _ γ hw hw_sum hγ).2.2.1
  have hKρ : 1 ≤ isoDefect (fun _ => (L : ℝ)⁻¹) (fun l => (ρ l)⁻¹) :=
    (spectral_amgm_isotropy _ _ hw hw_sum (fun l => inv_pos.mpr (hρ l))).2.2.1
  have h1 := mul_le_mul_of_nonneg_left hKγ (sub_nonneg.mpr hp1)
  have h2 := mul_le_mul_of_nonneg_left hKρ hp0
  simp only [mul_one] at h1 h2
  linarith

/-! ### One connected parameter space and its objective map -/

/-- **Unified Parameter Space**: `(theta, mu, t, b)` with `theta > 0`
(water level), `mu >= 0` (bias trade-off), `t in [0,1]` (architecture
mixture), `b > 0` (scale block). Mode partitions `(B, K, L, m)` are
discrete environment data of the objective maps below, not coordinates
of this continuous space. -/
def paretoParamSpace : Set (ℝ × ℝ × ℝ × ℝ) :=
  {p | 0 < p.1 ∧ 0 ≤ p.2.1 ∧ p.2.2.1 ∈ Set.Icc (0 : ℝ) 1 ∧ 0 < p.2.2.2}

/-- The parameter space is connected: it is a product of connected sets
`Ioi 0 × Ici 0 × Icc 0 1 × Ioi 0`. -/
theorem paretoParamSpace_connected : IsConnected paretoParamSpace := by
  have hspace : paretoParamSpace
      = Set.Ioi 0 ×ˢ (Set.Ici 0 ×ˢ (Set.Icc 0 1 ×ˢ Set.Ioi 0)) := by
    ext p
    simp [paretoParamSpace, and_assoc]
  rw [hspace]
  exact isConnected_Ioi.prod
    (isConnected_Ici.prod ((isConnected_Icc (by norm_num)).prod isConnected_Ioi))

/-- Water-filling average rate at the `theta` coordinate. -/
noncomputable def paretoWaterRate {B m : ℕ} (lam : Fin B → Fin m → ℝ)
    (p : ℝ × ℝ × ℝ × ℝ) : ℝ :=
  waterAvgRateOf lam p.1

/-- Actual packed KV rate at the block coordinate (`packedKVBpe`). -/
noncomputable def paretoRate (p : ℝ × ℝ × ℝ × ℝ) : ℝ :=
  packedKVBpe p.2.2.2

/-- Mixed distortion: `(1-t)` flat face plus `t` band face at water level
`theta`. The `mu` and `b` coordinates do not enter; see file header. -/
noncomputable def paretoDistortion {B m : ℕ} (lam : Fin B → Fin m → ℝ)
    (p : ℝ × ℝ × ℝ × ℝ) : ℝ :=
  (1 - p.2.2.1) * flatSurfaceDistortion lam p.1
    + p.2.2.1 * bandSurfaceDistortion lam p.1

/-- Mixed complexity: `(1-t) * C0 + t * C1`. -/
noncomputable def paretoComplexity (C0 C1 : ℝ) (p : ℝ × ℝ × ℝ × ℝ) : ℝ :=
  (1 - p.2.2.1) * C0 + p.2.2.1 * C1

/-- Objective map into (rate, distortion, complexity). Coordinatewise
assembly: rate depends only on `b`, distortion only on `(theta, t)`,
complexity only on `t`, water rate only on `theta`. -/
noncomputable def paretoObjective {B m : ℕ} (lam : Fin B → Fin m → ℝ)
    (C0 C1 : ℝ) (p : ℝ × ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (paretoRate p, paretoDistortion lam p, paretoComplexity C0 C1 p)

theorem paretoDistortion_face_zero {B m : ℕ} (lam : Fin B → Fin m → ℝ)
    (theta mu b : ℝ) :
    paretoDistortion lam (theta, mu, 0, b) = flatSurfaceDistortion lam theta := by
  simp [paretoDistortion]

theorem paretoDistortion_face_one {B m : ℕ} (lam : Fin B → Fin m → ℝ)
    (theta mu b : ℝ) :
    paretoDistortion lam (theta, mu, 1, b) = bandSurfaceDistortion lam theta := by
  simp [paretoDistortion]

/-- Between the faces: if the band face is `<=` the flat face at `theta`,
every mixture distortion lies between them. -/
theorem paretoDistortion_between {B m : ℕ} (lam : Fin B → Fin m → ℝ)
    (theta mu t b : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1)
    (hle : bandSurfaceDistortion lam theta ≤ flatSurfaceDistortion lam theta) :
    bandSurfaceDistortion lam theta ≤ paretoDistortion lam (theta, mu, t, b)
    ∧ paretoDistortion lam (theta, mu, t, b) ≤ flatSurfaceDistortion lam theta := by
  have ht0 : 0 ≤ t := ht.1
  have ht1 : t ≤ 1 := ht.2
  have hdiff : 0 ≤ flatSurfaceDistortion lam theta - bandSurfaceDistortion lam theta :=
    sub_nonneg.mpr hle
  have e1 : paretoDistortion lam (theta, mu, t, b) - bandSurfaceDistortion lam theta
      = (1 - t) * (flatSurfaceDistortion lam theta - bandSurfaceDistortion lam theta) := by
    show (1 - t) * flatSurfaceDistortion lam theta
        + t * bandSurfaceDistortion lam theta - bandSurfaceDistortion lam theta
      = (1 - t) * (flatSurfaceDistortion lam theta - bandSurfaceDistortion lam theta)
    ring
  have e2 : flatSurfaceDistortion lam theta - paretoDistortion lam (theta, mu, t, b)
      = t * (flatSurfaceDistortion lam theta - bandSurfaceDistortion lam theta) := by
    show flatSurfaceDistortion lam theta
        - ((1 - t) * flatSurfaceDistortion lam theta
          + t * bandSurfaceDistortion lam theta)
      = t * (flatSurfaceDistortion lam theta - bandSurfaceDistortion lam theta)
    ring
  constructor
  · have := mul_nonneg (sub_nonneg.mpr ht1) hdiff
    linarith [e1, this]
  · have := mul_nonneg ht0 hdiff
    linarith [e2, this]

/-- Monotonicity in the water level: both faces are nondecreasing in
`theta` (`band_surface_mono`), hence so is every mixture. -/
theorem paretoDistortion_mono_theta {B m : ℕ} (hB : 0 < B) (hm : 0 < m)
    {lam : Fin B → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j)
    (mu t b : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) {theta1 theta2 : ℝ}
    (hθ1 : 0 < theta1) (h12 : theta1 ≤ theta2) :
    paretoDistortion lam (theta1, mu, t, b)
      ≤ paretoDistortion lam (theta2, mu, t, b) := by
  obtain ⟨hband, hflat⟩ := band_surface_mono hB hm hlam hθ1 h12
  have ht0 : 0 ≤ t := ht.1
  have h1t : 0 ≤ 1 - t := sub_nonneg.mpr ht.2
  show (1 - t) * flatSurfaceDistortion lam theta1
      + t * bandSurfaceDistortion lam theta1
    ≤ (1 - t) * flatSurfaceDistortion lam theta2
      + t * bandSurfaceDistortion lam theta2
  exact add_le_add (mul_le_mul_of_nonneg_left hflat h1t)
    (mul_le_mul_of_nonneg_left hband ht0)

/-- Continuity in the water level at every `theta0 > 0`
(`band_surface_continuous` on both faces). -/
theorem paretoDistortion_continuousAt_theta {B m : ℕ}
    {lam : Fin B → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j)
    {theta0 : ℝ} (hθ0 : 0 < theta0) (mu t b : ℝ) :
    ContinuousAt (fun theta => paretoDistortion lam (theta, mu, t, b)) theta0 := by
  obtain ⟨hband, hflat⟩ := band_surface_continuous hlam hθ0
  show ContinuousAt (fun theta => (1 - t) * flatSurfaceDistortion lam theta
    + t * bandSurfaceDistortion lam theta) theta0
  exact (continuousAt_const.mul hflat).add (continuousAt_const.mul hband)

/-- **IVT Attainment along the Water Level (NEW application)**: every
distortion value between the values at `theta1 <= theta2` is attained at
some intermediate water level, with `(mu, t, b)` fixed. This is
`intermediate_value_Icc` applied to `paretoDistortion_continuousAt_theta`;
no analogue of this attainment statement is in the synced modules. -/
theorem paretoDistortion_attains_between {B m : ℕ}
    {lam : Fin B → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j)
    {theta1 theta2 : ℝ} (hθ1 : 0 < theta1) (h12 : theta1 ≤ theta2)
    (mu t b Dd : ℝ)
    (hD1 : paretoDistortion lam (theta1, mu, t, b) ≤ Dd)
    (hD2 : Dd ≤ paretoDistortion lam (theta2, mu, t, b)) :
    ∃ theta ∈ Set.Icc theta1 theta2, paretoDistortion lam (theta, mu, t, b) = Dd := by
  have hcont : ContinuousOn (fun theta => paretoDistortion lam (theta, mu, t, b))
      (Set.Icc theta1 theta2) := by
    intro theta htheta
    have hpos : 0 < theta := lt_of_lt_of_le hθ1 htheta.1
    exact (paretoDistortion_continuousAt_theta hlam hpos mu t b).continuousWithinAt
  have hmem : Dd ∈ Set.Icc (paretoDistortion lam (theta1, mu, t, b))
      (paretoDistortion lam (theta2, mu, t, b)) := ⟨hD1, hD2⟩
  obtain ⟨theta, htheta, htheta_eq⟩ :=
    intermediate_value_Icc h12 hcont hmem
  exact ⟨theta, htheta, htheta_eq⟩

/-- Every water level occurs as the `theta` coordinate of a parameter
(and hence its water-filling average rate occurs). -/
theorem paretoWaterRate_attains {B m : ℕ} (lam : Fin B → Fin m → ℝ)
    {theta : ℝ} (htheta : 0 < theta) :
    ∃ p ∈ paretoParamSpace, paretoWaterRate lam p = waterAvgRateOf lam theta :=
  ⟨(theta, 0, 0, 1), ⟨htheta, le_refl 0, ⟨le_refl 0, zero_le_one⟩, one_pos⟩, rfl⟩

/-- **Complexity Projection Is the Full Interval**: the image of the
parameter space under `paretoComplexity` is exactly `Icc C0 C1`
(for `C0 <= C1`). Inclusion `<=` is convexity in `t`; attainment is
`mixed_attains_complexity` at `(1, 0, t, 1)`. -/
theorem pareto_complexity_range {C0 C1 : ℝ} (hC : C0 ≤ C1) :
    paretoComplexity C0 C1 '' paretoParamSpace = Set.Icc C0 C1 := by
  apply Set.Subset.antisymm
  · rintro y ⟨p, hp, rfl⟩
    have ht : p.2.2.1 ∈ Set.Icc (0 : ℝ) 1 := hp.2.2.1
    have e1 : paretoComplexity C0 C1 p - C0 = p.2.2.1 * (C1 - C0) := by
      unfold paretoComplexity
      ring
    have e2 : C1 - paretoComplexity C0 C1 p = (1 - p.2.2.1) * (C1 - C0) := by
      unfold paretoComplexity
      ring
    have hdiff : 0 ≤ C1 - C0 := sub_nonneg.mpr hC
    constructor
    · have := mul_nonneg ht.1 hdiff
      linarith [e1, this]
    · have := mul_nonneg (sub_nonneg.mpr ht.2) hdiff
      linarith [e2, this]
  · intro y hy
    obtain ⟨t, ht0, ht1, ht_eq⟩ :=
      mixed_attains_complexity (C0 := C0) (C1 := C1) (C := y) hy.1 hy.2
    exact ⟨(1, 0, t, 1),
      ⟨one_pos, le_refl 0, ⟨ht0, ht1⟩, one_pos⟩, ht_eq⟩

/-- **Packed-Rate Projection Is `(49/16, infinity)`**: the image of the
parameter space under `paretoRate` is exactly `Ioi (49/16)`. Inclusion
`<=` is `packedKVBpe_lower_bound` (the endpoint `49/16` is a limit as
`b -> infinity`, `packedKVBpe_tendsto`, never attained); attainment is
`packedKVBpe_surjectiveOn` at `(1, 0, 0, b)`. -/
theorem pareto_rate_range :
    paretoRate '' paretoParamSpace = Set.Ioi (49 / 16 : ℝ) := by
  apply Set.Subset.antisymm
  · rintro y ⟨p, hp, rfl⟩
    exact packedKVBpe_lower_bound hp.2.2.2
  · intro y hy
    obtain ⟨b, hb, hby⟩ := packedKVBpe_surjectiveOn y hy
    exact ⟨(1, 0, 0, b), ⟨one_pos, le_refl 0, ⟨le_refl 0, zero_le_one⟩, hb⟩, hby⟩

/-! ### The Shannon shaping wall is an infimum, not attained at finite `D` -/

/-- For every rate `R`: the shaped value `4^{-R} * S(D)` strictly exceeds
the Shannon value `4^{-R}` at every finite dimension `D > 0`
(`finite_dim_shannon_strict_gap`), and `4^{-R} * S(x) -> 4^{-R}` as the
(real) dimension `x -> infinity` (`zador_shaping_continuous_law`). -/
theorem shannon_wall_infimum (R : ℝ) :
    (∀ {D : ℕ}, 0 < D → (4 : ℝ) ^ (-R) < (4 : ℝ) ^ (-R) * zadorShaping (D : ℝ))
    ∧ Filter.Tendsto (fun x : ℝ => (4 : ℝ) ^ (-R) * zadorShaping x)
        Filter.atTop (nhds ((4 : ℝ) ^ (-R))) := by
  refine ⟨fun hD => finite_dim_shannon_strict_gap hD R, ?_⟩
  simpa using (zador_shaping_continuous_law).2.2.const_mul ((4 : ℝ) ^ (-R))

/-! ### Headline assembly -/

/-- **Unified Pareto Statement (assembly)**: one connected parameter
space; its complexity projection is the full interval `[C0, C1]` with
endpoints the `t = 0` / `t = 1` architecture faces; its packed-rate
projection is `(49/16, infinity)`; every positive water level occurs;
and every intermediate distortion along the water level is attained.
Every conjunct is proved in the component theorems above; this theorem
adds no new analytic content beyond collecting them (see RESULTS.md). -/
theorem pareto_unified {B m : ℕ} (hB : 0 < B) (hm : 0 < m)
    {lam : Fin B → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j)
    {C0 C1 : ℝ} (hC : C0 ≤ C1) :
    IsConnected paretoParamSpace
    ∧ paretoComplexity C0 C1 '' paretoParamSpace = Set.Icc C0 C1
    ∧ paretoRate '' paretoParamSpace = Set.Ioi (49 / 16 : ℝ)
    ∧ (∀ {theta : ℝ}, 0 < theta →
        ∃ p ∈ paretoParamSpace, paretoWaterRate lam p = waterAvgRateOf lam theta)
    ∧ (∀ (theta1 theta2 mu t b Dd : ℝ), 0 < theta1 → theta1 ≤ theta2 →
        paretoDistortion lam (theta1, mu, t, b) ≤ Dd →
        Dd ≤ paretoDistortion lam (theta2, mu, t, b) →
        ∃ theta ∈ Set.Icc theta1 theta2,
          paretoDistortion lam (theta, mu, t, b) = Dd)
    ∧ (∀ (theta mu b : ℝ),
        paretoDistortion lam (theta, mu, 0, b) = flatSurfaceDistortion lam theta
        ∧ paretoDistortion lam (theta, mu, 1, b) = bandSurfaceDistortion lam theta) := by
  refine ⟨paretoParamSpace_connected, pareto_complexity_range hC,
    pareto_rate_range, fun htheta => paretoWaterRate_attains lam htheta,
    fun theta1 theta2 mu t b Dd hθ1 h12 hD1 hD2 =>
      paretoDistortion_attains_between hlam hθ1 h12 mu t b Dd hD1 hD2,
    fun theta mu b => ⟨paretoDistortion_face_zero lam theta mu b,
      paretoDistortion_face_one lam theta mu b⟩⟩

end OPQ.ParetoUnify
