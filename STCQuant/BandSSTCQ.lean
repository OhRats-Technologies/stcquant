/-
  OPQ/BandSSTCQ.lean
  LUT-elimination invariance & band-composed SS-TCQ strict dominance.

  Dead-end analysis (checked against the proved bounds in this library):
  1. LUT elimination alone cannot beat SS-TCQ: reparameterising a codebook by an
     injective morphism with the same image preserves cardinality (rate) and the
     nearest-codeword distortion exactly (`lut_elimination_invariance` below).
     It is a zero-cost transfer, never a strict improvement.
  2. Lattice inner codes cannot beat SS-TCQ either: the proved tower bounds give
     `C_8(E8) < 1.376` and `C_24 < 1.170`, while SS-TCQ at D=128 measures factors
     1.050--1.132 above Shannon. The E8-product-plus-ball bound
     `2*pi*e*G(E8)*S(128) = 1.234` is strictly worse. Dead end.
  3. More trellis states cannot beat SS-TCQ asymptotically: the master theorem
     `sstcq_triangular_energy_bijection` already sends the packing gap to 0 as
     the state count grows, at zero rate overhead.

  Breakthrough that survives: compose the morphisms SS-TCQ leaves uncomposed.
  SS-TCQ (flat) = full-head rotation + uniform-rate ball trellis. The composed
  scheme = intra-band rotation (trace/means preserved per band) + SS-TCQ per
  band at water-filled band rates `R_b*` (from `band_isotropic_factorization`)
  + LUT-free trellis-morphism decoding per band. Its allocation factor versus
  flat SS-TCQ is exactly `K_between = mu_all / G_band`, at identical total rate.
  The only penalty is shaping at band width `m` instead of full width `D = B*m`:
  `zadorShaping m` in place of `zadorShaping D`. Hence strict dominance holds
  iff `K_between > S(m)/S(D)`; the clean sufficient condition proved here is
  `exp(1/m) <= K_between`, using `1 < S(x) < exp(1/x)` (`zador_shaping_continuous_law`).
  For D=256, m=64 the exact threshold is S(64)/S(256) = 1.0116.

  Scope note: the distortion expressions compared here are the allocation-times-
  shaping factors `(B*m) * mu_all * 4^{-R} * S(D)` (flat) versus
  `(B*m) * G_band * 4^{-R} * S(m)` (band). A common trellis packing factor is
  not modelled; the empirical finite-state packing gaps must be re-measured
  per band width before claiming a measured dB figure.
-/
import STCQuant.LatticePacking
import STCQuant.MetricTransformCoding

namespace OPQ.BandSSTCQ

open Finset Real
open OPQ.SpectralWaterFilling OPQ.LatticePacking

/-- **LUT-Elimination Invariance (image invariance of rate and distortion)**:
Replacing a lookup-table codebook by any injective arithmetic morphism `Phi`
whose image is the same finite codebook preserves the codeword count (hence the
rate `log2 |C|`) and the nearest-codeword distortion for every input, because
both depend only on the codebook as a set. This is a zero-cost transfer of any
bound proved for the LUT codebook to the LUT-free morphism decoder; by itself
it is never a strict improvement. -/
theorem lut_elimination_invariance {α ι : Type*} [Fintype α] [Fintype ι] [DecidableEq (ι → ℝ)]
    (Φ : α → ι → ℝ) (hΦ : Function.Injective Φ) (x : ι → ℝ) :
    (Finset.image Φ Finset.univ).card = Fintype.card α ∧
    ((∃ c ∈ Finset.image Φ Finset.univ, ∀ c' ∈ Finset.image Φ Finset.univ,
        (∑ i, (x i - c i) ^ 2) ≤ ∑ i, (x i - c' i) ^ 2)
      ↔ ∃ a, ∀ a', (∑ i, (x i - Φ a i) ^ 2) ≤ ∑ i, (x i - Φ a' i) ^ 2) := by
  classical
  refine ⟨?_, ?_⟩
  · rw [Finset.card_image_of_injective _ hΦ, Finset.card_univ]
  · constructor
    · intro h
      rcases h with ⟨c, hc, hmin⟩
      rw [Finset.mem_image] at hc
      rcases hc with ⟨a, _, rfl⟩
      exact ⟨a, fun a' => hmin (Φ a') (Finset.mem_image_of_mem Φ (Finset.mem_univ a'))⟩
    · intro h
      rcases h with ⟨a, hmin⟩
      exact ⟨Φ a, Finset.mem_image_of_mem Φ (Finset.mem_univ a), fun c' hc' => by
        rw [Finset.mem_image] at hc'
        rcases hc' with ⟨a', _, rfl⟩
        exact hmin a'⟩

/-- **Strict Between-Band Factor Criterion**: for positive band means `mu`, the
between-band isotropy factor `K_between = AM(mu)/GM(mu)` exceeds 1 if and only
if the band means are not all equal. This is the equality case of
`spectral_amgm_isotropy` at uniform weights. -/
theorem between_factor_gt_one_iff {B : ℕ} (hB : 0 < B) (mu : Fin B → ℝ)
    (hmu : ∀ b, 0 < mu b) :
    1 < ((∑ b, mu b) / (B : ℝ)) / ((∏ b, mu b) ^ ((B : ℝ)⁻¹))
      ↔ ¬ ∀ b, mu b = (∑ b, mu b) / (B : ℝ) := by
  have hBpos : (0 : ℝ) < B := by exact_mod_cast hB
  set w : Fin B → ℝ := fun _ => (B : ℝ)⁻¹ with hw_def
  have hw : ∀ i, 0 < w i := fun _ => inv_pos.mpr hBpos
  have hw_sum : ∑ i : Fin B, w i = 1 := by
    simp [hw_def, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_inv_cancel₀ hBpos.ne']
  have hspec := spectral_amgm_isotropy w mu hw hw_sum hmu
  have htr : weightedTrace w mu = (∑ b, mu b) / (B : ℝ) := by
    unfold weightedTrace
    rw [← Finset.mul_sum, div_eq_mul_inv, mul_comm]
  have hdet : weightedDet w mu = (∏ b, mu b) ^ ((B : ℝ)⁻¹) := by
    unfold weightedDet
    simp only [hw_def]
    rw [← prod_rpow_eq Finset.univ mu ((B : ℝ)⁻¹) (fun i _ => (hmu i).le)]
  rw [htr, hdet] at hspec
  obtain ⟨hdet_pos, hle, _, heq⟩ := hspec
  constructor
  · intro hgt hall
    have hlt : ((∏ b, mu b) ^ ((B : ℝ)⁻¹)) < (∑ b, mu b) / (B : ℝ) :=
      (one_lt_div hdet_pos).mp hgt
    have heq2 : ((∏ b, mu b) ^ ((B : ℝ)⁻¹)) = (∑ b, mu b) / (B : ℝ) := heq.mpr hall
    exact absurd heq2 (ne_of_lt hlt)
  · intro hnot
    have hne : ((∏ b, mu b) ^ ((B : ℝ)⁻¹)) ≠ (∑ b, mu b) / (B : ℝ) := by
      intro heq'
      exact hnot (heq.mp heq')
    have hlt : ((∏ b, mu b) ^ ((B : ℝ)⁻¹)) < (∑ b, mu b) / (B : ℝ) :=
      lt_of_le_of_ne hle hne
    exact (one_lt_div hdet_pos).mpr hlt

/-- **Band-Composed SS-TCQ Strict Dominance (the breakthrough)**:
Composing intra-band rotation, per-band SS-TCQ at the water-filled band rates
`R_b* = R + (1/2) log2(mu_b / G_band)`, and LUT-free trellis-morphism decoding
strictly dominates flat uniform-rate SS-TCQ at identical total rate, whenever
the between-band factor clears the band-shaping penalty, witnessed here by the
sufficient condition `exp(1/m) * G_band <= mu_all`. The distortion comparison is
`(B*m) * G_band * 4^{-R} * S(m) < (B*m) * mu_all * 4^{-R} * S(B*m)`, and the rate
conservation `sum_b m * R_b* = B * m * R` is inherited from
`band_isotropic_factorization`. -/
theorem band_sstcq_strict_dominance {B m : ℕ} (hB : 0 < B) (hm : 0 < m)
    (lam : Fin B → Fin m → ℝ) (hlam : ∀ b j, 0 < lam b j) (R : ℝ)
    (hK : Real.exp (1 / (m : ℝ)) *
        ((∏ b, ((∑ j, lam b j) / (m : ℝ))) ^ ((B : ℝ)⁻¹))
      ≤ (∑ b, ((∑ j, lam b j) / (m : ℝ))) / (B : ℝ)) :
    let mu : Fin B → ℝ := fun b => (∑ j, lam b j) / (m : ℝ)
    let G : ℝ := ((∏ b, mu b) ^ ((B : ℝ)⁻¹))
    let Am : ℝ := (∑ b, mu b) / (B : ℝ)
    let Rstar : Fin B → ℝ := fun b => R + (1 / 2 : ℝ) * Real.logb 2 (mu b / G)
    (B : ℝ) * (m : ℝ) * G * (4 : ℝ) ^ (-R) * zadorShaping (m : ℝ)
      < (B : ℝ) * (m : ℝ) * Am * (4 : ℝ) ^ (-R) * zadorShaping ((B : ℝ) * (m : ℝ))
    ∧ (∑ b, (m : ℝ) * Rstar b) = (B : ℝ) * (m : ℝ) * R := by
  intro mu G Am Rstar
  have hBpos : (0 : ℝ) < B := by exact_mod_cast hB
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hmu : ∀ b, 0 < mu b := by
    intro b
    apply div_pos _ hmpos
    exact Finset.sum_pos (fun j _ => hlam b j)
      (Finset.univ_nonempty_iff.mpr ⟨⟨0, hm⟩⟩)
  have hprod_pos : 0 < ∏ b, mu b := Finset.prod_pos (fun b _ => hmu b)
  have hG : 0 < G := Real.rpow_pos_of_pos hprod_pos _
  have hAm : 0 < Am := by
    apply div_pos _ hBpos
    exact Finset.sum_pos (fun b _ => hmu b)
      (Finset.univ_nonempty_iff.mpr ⟨⟨0, hB⟩⟩)
  have hz := (zador_shaping_continuous_law).1
  have hmS : zadorShaping (m : ℝ) < Real.exp (1 / (m : ℝ)) := (hz (m : ℝ) hmpos).2
  have hDS : 1 < zadorShaping ((B : ℝ) * (m : ℝ)) :=
    (hz ((B : ℝ) * (m : ℝ)) (mul_pos hBpos hmpos)).1
  have hchain : G * zadorShaping (m : ℝ) < Am * zadorShaping ((B : ℝ) * (m : ℝ)) := by
    have h1 : G * zadorShaping (m : ℝ) < G * Real.exp (1 / (m : ℝ)) :=
      mul_lt_mul_of_pos_left hmS hG
    have h2 : G * Real.exp (1 / (m : ℝ)) ≤ Am := by
      rw [mul_comm]
      exact hK
    have h3 : Am < Am * zadorShaping ((B : ℝ) * (m : ℝ)) := by
      have := mul_lt_mul_of_pos_left hDS hAm
      rwa [mul_one] at this
    linarith
  have hP : (0 : ℝ) < (B : ℝ) * (m : ℝ) * (4 : ℝ) ^ (-R) := by
    apply mul_pos (mul_pos hBpos hmpos)
    exact Real.rpow_pos_of_pos (by norm_num) _
  have hdist : (B : ℝ) * (m : ℝ) * G * (4 : ℝ) ^ (-R) * zadorShaping (m : ℝ)
      < (B : ℝ) * (m : ℝ) * Am * (4 : ℝ) ^ (-R) * zadorShaping ((B : ℝ) * (m : ℝ)) := by
    have e1 : (B : ℝ) * (m : ℝ) * G * (4 : ℝ) ^ (-R) * zadorShaping (m : ℝ)
        = ((B : ℝ) * (m : ℝ) * (4 : ℝ) ^ (-R)) * (G * zadorShaping (m : ℝ)) := by ring
    have e2 : (B : ℝ) * (m : ℝ) * Am * (4 : ℝ) ^ (-R) * zadorShaping ((B : ℝ) * (m : ℝ))
        = ((B : ℝ) * (m : ℝ) * (4 : ℝ) ^ (-R)) * (Am * zadorShaping ((B : ℝ) * (m : ℝ))) := by ring
    rw [e1, e2]
    exact mul_lt_mul_of_pos_left hchain hP
  have hband := OPQ.MetricTransformCoding.band_isotropic_factorization hB hm lam hlam R
  obtain ⟨_, _, _, hrate, _, _⟩ := hband
  refine ⟨hdist, ?_⟩
  rw [← Finset.mul_sum, hrate]
  ring

/-! ### Continuous Pareto Surface: band composition along the water level `theta` -/

/-- Within-band arithmetic mean of the spectrum. -/
noncomputable def bandMeanOf {B m : ℕ} (lam : Fin B → Fin m → ℝ) (b : Fin B) : ℝ :=
  (∑ j, lam b j) / (m : ℝ)

/-- Between-band geometric mean of the band means (`G_band`). -/
noncomputable def bandGeoOf {B m : ℕ} (lam : Fin B → Fin m → ℝ) : ℝ :=
  ((∏ b, bandMeanOf lam b) ^ ((B : ℝ)⁻¹))

/-- Global arithmetic mean of the band means (`mu_all`). -/
noncomputable def globalMeanOf {B m : ℕ} (lam : Fin B → Fin m → ℝ) : ℝ :=
  (∑ b, bandMeanOf lam b) / (B : ℝ)

/-- Water-filling rate of one mode at water level `theta`. -/
noncomputable def waterRateOf {B m : ℕ} (lam : Fin B → Fin m → ℝ) (theta : ℝ)
    (b : Fin B) (j : Fin m) : ℝ :=
  (1 / 2 : ℝ) * Real.logb 2 (lam b j / min (lam b j) theta)

/-- Average per-coordinate water-filling rate at level `theta`. -/
noncomputable def waterAvgRateOf {B m : ℕ} (lam : Fin B → Fin m → ℝ) (theta : ℝ) : ℝ :=
  (∑ b, ∑ j, waterRateOf lam theta b j) / ((B : ℝ) * (m : ℝ))

/-- Flat (uniform-rate, full-width) SS-TCQ distortion on the surface at level `theta`. -/
noncomputable def flatSurfaceDistortion {B m : ℕ} (lam : Fin B → Fin m → ℝ) (theta : ℝ) : ℝ :=
  (B : ℝ) * (m : ℝ) * globalMeanOf lam * (4 : ℝ) ^ (-waterAvgRateOf lam theta)
    * zadorShaping ((B : ℝ) * (m : ℝ))

/-- Band-composed SS-TCQ distortion on the surface at level `theta` (same average rate). -/
noncomputable def bandSurfaceDistortion {B m : ℕ} (lam : Fin B → Fin m → ℝ) (theta : ℝ) : ℝ :=
  (B : ℝ) * (m : ℝ) * bandGeoOf lam * (4 : ℝ) ^ (-waterAvgRateOf lam theta)
    * zadorShaping (m : ℝ)

/-- Water-filled band rate at average rate `R`. -/
noncomputable def bandRateOf {B m : ℕ} (lam : Fin B → Fin m → ℝ) (R : ℝ) (b : Fin B) : ℝ :=
  R + (1 / 2 : ℝ) * Real.logb 2 (bandMeanOf lam b / bandGeoOf lam)

private lemma bandMeanOf_pos {B m : ℕ} (hm : 0 < m) {lam : Fin B → Fin m → ℝ}
    (hlam : ∀ b j, 0 < lam b j) (b : Fin B) : 0 < bandMeanOf lam b := by
  unfold bandMeanOf
  apply div_pos _ (by exact_mod_cast hm)
  exact Finset.sum_pos (fun j _ => hlam b j) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hm⟩⟩)

private lemma bandGeoOf_pos {B m : ℕ} (hB : 0 < B) (hm : 0 < m) {lam : Fin B → Fin m → ℝ}
    (hlam : ∀ b j, 0 < lam b j) : 0 < bandGeoOf lam :=
  Real.rpow_pos_of_pos (Finset.prod_pos (fun b _ => bandMeanOf_pos hm hlam b)) _

private lemma globalMeanOf_pos {B m : ℕ} (hB : 0 < B) (hm : 0 < m) {lam : Fin B → Fin m → ℝ}
    (hlam : ∀ b j, 0 < lam b j) : 0 < globalMeanOf lam := by
  unfold globalMeanOf
  apply div_pos _ (by exact_mod_cast hB)
  exact Finset.sum_pos (fun b _ => bandMeanOf_pos hm hlam b)
    (Finset.univ_nonempty_iff.mpr ⟨⟨0, hB⟩⟩)

/-- **Surface Dominance (non-strict, exact threshold)**: at every water level
`theta`, band-composed SS-TCQ distortion is at most flat SS-TCQ distortion at
the same average water-filling rate, iff `G_band * S(m) <= mu_all * S(B*m)`. -/
theorem band_surface_le {B m : ℕ} (hB : 0 < B) (hm : 0 < m)
    {lam : Fin B → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j) (theta : ℝ)
    (hthresh : bandGeoOf lam * zadorShaping (m : ℝ)
      ≤ globalMeanOf lam * zadorShaping ((B : ℝ) * (m : ℝ))) :
    bandSurfaceDistortion lam theta ≤ flatSurfaceDistortion lam theta := by
  have hP : (0 : ℝ) ≤ (B : ℝ) * (m : ℝ) * (4 : ℝ) ^ (-waterAvgRateOf lam theta) := by
    apply mul_nonneg (mul_nonneg (by exact_mod_cast hB.le) (by exact_mod_cast hm.le))
    exact Real.rpow_nonneg (by norm_num) _
  have e1 : bandSurfaceDistortion lam theta
      = ((B : ℝ) * (m : ℝ) * (4 : ℝ) ^ (-waterAvgRateOf lam theta))
        * (bandGeoOf lam * zadorShaping (m : ℝ)) := by
    unfold bandSurfaceDistortion; ring
  have e2 : flatSurfaceDistortion lam theta
      = ((B : ℝ) * (m : ℝ) * (4 : ℝ) ^ (-waterAvgRateOf lam theta))
        * (globalMeanOf lam * zadorShaping ((B : ℝ) * (m : ℝ))) := by
    unfold flatSurfaceDistortion; ring
  rw [e1, e2]
  exact mul_le_mul_of_nonneg_left hthresh hP

/-- **Surface Strict Dominance + Rate Conservation along the whole surface**:
under the sufficient threshold `exp(1/m) * G_band <= mu_all`, for every water
level `theta > 0` the band surface lies strictly below the flat surface at the
same average rate, and the band rates conserve the total rate
`sum_b m * R_b* = B * m * Rbar(theta)`. -/
theorem band_surface_strict {B m : ℕ} (hB : 0 < B) (hm : 0 < m)
    {lam : Fin B → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j)
    (hK : Real.exp (1 / (m : ℝ)) * bandGeoOf lam ≤ globalMeanOf lam)
    (theta : ℝ) (htheta : 0 < theta) :
    bandSurfaceDistortion lam theta < flatSurfaceDistortion lam theta ∧
    (∑ b, (m : ℝ) * bandRateOf lam (waterAvgRateOf lam theta) b)
      = (B : ℝ) * (m : ℝ) * waterAvgRateOf lam theta := by
  have hK' : Real.exp (1 / (m : ℝ)) *
        ((∏ b, ((∑ j, lam b j) / (m : ℝ))) ^ ((B : ℝ)⁻¹))
      ≤ (∑ b, ((∑ j, lam b j) / (m : ℝ))) / (B : ℝ) := hK
  have h := band_sstcq_strict_dominance hB hm lam hlam (waterAvgRateOf lam theta) hK'
  obtain ⟨hdist, hrate⟩ := h
  refine ⟨?_, ?_⟩
  · simpa [bandSurfaceDistortion, flatSurfaceDistortion, bandGeoOf, globalMeanOf,
      bandMeanOf] using hdist
  · simpa [bandRateOf, bandGeoOf, bandMeanOf] using hrate

/-- **Endpoint collapse (B = 1)**: with a single band, the band surface coincides
with the flat surface at every water level. -/
theorem band_surface_eq_of_single {m : ℕ} (hm : 0 < m)
    {lam : Fin 1 → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j) (theta : ℝ) :
    bandSurfaceDistortion lam theta = flatSurfaceDistortion lam theta := by
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hmu : bandMeanOf lam 0 = globalMeanOf lam := by
    simp [bandMeanOf, globalMeanOf]
  have hgeo : bandGeoOf lam = globalMeanOf lam := by
    unfold bandGeoOf
    rw [Fin.prod_univ_one, hmu]
    simp
  unfold bandSurfaceDistortion flatSurfaceDistortion
  rw [hgeo]
  simp

/-- **Isotropic endpoint**: if every band mean equals the global mean, the
allocation factor is 1 (`G_band = mu_all`); only the shaping penalty remains. -/
theorem band_geo_eq_of_isotropic {B m : ℕ} (hB : 0 < B) (hm : 0 < m)
    {lam : Fin B → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j)
    (hiso : ∀ b, bandMeanOf lam b = globalMeanOf lam) :
    bandGeoOf lam = globalMeanOf lam := by
  have hAm : 0 < globalMeanOf lam := globalMeanOf_pos hB hm hlam
  have hBpos : (0 : ℝ) < B := by exact_mod_cast hB
  unfold bandGeoOf
  rw [Finset.prod_congr rfl (fun b _ => hiso b), Finset.prod_const, Finset.card_univ,
    Fintype.card_fin, ← Real.rpow_natCast _ B, ← Real.rpow_mul hAm.le]
  rw [mul_inv_cancel₀ hBpos.ne', Real.rpow_one]

private lemma waterAvgRateOf_antitone {B m : ℕ} (hB : 0 < B) (hm : 0 < m)
    {lam : Fin B → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j)
    {t1 t2 : ℝ} (ht1 : 0 < t1) (h12 : t1 ≤ t2) :
    waterAvgRateOf lam t2 ≤ waterAvgRateOf lam t1 := by
  have hBpos : (0 : ℝ) < B := by exact_mod_cast hB
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  apply div_le_div_of_nonneg_right _ (mul_pos hBpos hmpos).le
  apply Finset.sum_le_sum
  intro b _
  apply Finset.sum_le_sum
  intro j _
  have hmin_pos : (0 : ℝ) < min (lam b j) t1 := lt_min (hlam b j) ht1
  have hmin_mono : min (lam b j) t1 ≤ min (lam b j) t2 := min_le_min le_rfl h12
  have hratio : lam b j / min (lam b j) t2 ≤ lam b j / min (lam b j) t1 :=
    div_le_div_of_nonneg_left (hlam b j).le hmin_pos hmin_mono
  unfold waterRateOf
  have hpos2 : (0 : ℝ) < lam b j / min (lam b j) t2 :=
    div_pos (hlam b j) (lt_min (hlam b j) (lt_of_lt_of_le ht1 h12))
  exact mul_le_mul_of_nonneg_left
    (Real.logb_le_logb_of_le (by norm_num) hpos2 hratio) (by norm_num)

private lemma pow4_neg_water_le_of_mono {B m : ℕ} (hB : 0 < B) (hm : 0 < m)
    {lam : Fin B → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j)
    {t1 t2 : ℝ} (ht1 : 0 < t1) (h12 : t1 ≤ t2) :
    (4 : ℝ) ^ (-waterAvgRateOf lam t1) ≤ (4 : ℝ) ^ (-waterAvgRateOf lam t2) := by
  apply Real.rpow_le_rpow_of_exponent_le (by norm_num)
  have := waterAvgRateOf_antitone hB hm hlam ht1 h12
  linarith

/-- **Surface Monotonicity**: both surface distortion curves are nondecreasing
in the water level (equivalently, nonincreasing in average rate), along the
whole continuous surface. -/
theorem band_surface_mono {B m : ℕ} (hB : 0 < B) (hm : 0 < m)
    {lam : Fin B → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j)
    {t1 t2 : ℝ} (ht1 : 0 < t1) (h12 : t1 ≤ t2) :
    bandSurfaceDistortion lam t1 ≤ bandSurfaceDistortion lam t2 ∧
    flatSurfaceDistortion lam t1 ≤ flatSurfaceDistortion lam t2 := by
  have hBpos : (0 : ℝ) < B := by exact_mod_cast hB
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hpow := pow4_neg_water_le_of_mono hB hm hlam ht1 h12
  have hz := (zador_shaping_continuous_law).1
  have hSm : (0 : ℝ) < zadorShaping (m : ℝ) := lt_trans one_pos (hz (m : ℝ) hmpos).1
  have hSD : (0 : ℝ) < zadorShaping ((B : ℝ) * (m : ℝ)) :=
    lt_trans one_pos (hz ((B : ℝ) * (m : ℝ)) (mul_pos hBpos hmpos)).1
  constructor
  · unfold bandSurfaceDistortion
    apply mul_le_mul_of_nonneg_right _ hSm.le
    apply mul_le_mul_of_nonneg_left hpow
    exact mul_nonneg (mul_nonneg hBpos.le hmpos.le) (bandGeoOf_pos hB hm hlam).le
  · unfold flatSurfaceDistortion
    apply mul_le_mul_of_nonneg_right _ hSD.le
    apply mul_le_mul_of_nonneg_left hpow
    exact mul_nonneg (mul_nonneg hBpos.le hmpos.le) (globalMeanOf_pos hB hm hlam).le

private lemma continuousAt_sum_of {ι α : Type*} [TopologicalSpace α] (s : Finset ι)
    (f : ι → α → ℝ) (a : α)
    (hf : ∀ i ∈ s, ContinuousAt (f i) a) :
    ContinuousAt (fun x => ∑ i ∈ s, f i x) a := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (continuousAt_const (x := a))
  | insert y s hy ih =>
    have hfun : (fun x => ∑ i ∈ insert y s, f i x) = fun x => f y x + ∑ i ∈ s, f i x :=
      funext fun x => Finset.sum_insert hy
    rw [hfun]
    exact (hf y (Finset.mem_insert_self y s)).add
      (ih (fun i hi => hf i (Finset.mem_insert_of_mem hi)))

private lemma waterAvgRateOf_continuousAt {B m : ℕ}
    {lam : Fin B → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j)
    {t0 : ℝ} (ht0 : 0 < t0) :
    ContinuousAt (fun t => waterAvgRateOf lam t) t0 := by
  unfold waterAvgRateOf
  apply ContinuousAt.div_const
  apply continuousAt_sum_of
  intro b _
  apply continuousAt_sum_of
  intro j _
  have hmin : ContinuousAt (fun t => min (lam b j) t) t0 :=
    continuousAt_const.min continuousAt_id
  have hminpos : min (lam b j) t0 ≠ 0 := ne_of_gt (lt_min (hlam b j) ht0)
  have hratio : ContinuousAt (fun t => lam b j / min (lam b j) t) t0 :=
    continuousAt_const.div hmin hminpos
  have hratio_ne : lam b j / min (lam b j) t0 ≠ 0 :=
    div_ne_zero (hlam b j).ne' hminpos
  exact continuousAt_const.mul (hratio.logb hratio_ne)

/-- **Surface Continuity**: both distortion curves are continuous at every
positive water level, i.e. the Pareto surface is a genuine continuous
representation with no jumps between operating points. -/
theorem band_surface_continuous {B m : ℕ}
    {lam : Fin B → Fin m → ℝ} (hlam : ∀ b j, 0 < lam b j)
    {t0 : ℝ} (ht0 : 0 < t0) :
    ContinuousAt (fun t => bandSurfaceDistortion lam t) t0 ∧
    ContinuousAt (fun t => flatSurfaceDistortion lam t) t0 := by
  have havg := waterAvgRateOf_continuousAt hlam ht0
  have hpow : ContinuousAt (fun t => (4 : ℝ) ^ (-waterAvgRateOf lam t)) t0 := by
    apply ContinuousAt.rpow continuousAt_const (havg.neg)
    exact Or.inl (by norm_num)
  constructor
  · unfold bandSurfaceDistortion
    exact ((continuousAt_const.mul hpow).mul continuousAt_const)
  · unfold flatSurfaceDistortion
    exact ((continuousAt_const.mul hpow).mul continuousAt_const)

/-- **Band Allocation from the Hierarchical Master (unification)**:
The band rate conservation, attained distortion, and global optimality of
`band_isotropic_factorization` (parts 3a, 3b, 4) are the `gK = gV = mu`,
`r_t = 1`, uniform-`p` specialization of `hierarchical_waterfilling_master`.
Proved here directly from the master theorem; the AM/GM factorization parts
1–2 remain the separate spectral-isotropy content. -/
theorem band_allocation_of_hierarchical {B m : ℕ} (hB : 0 < B) (hm : 0 < m)
    (μ : Fin B → ℝ) (hμ : ∀ b, 0 < μ b) (R : ℝ) :
    let G : ℝ := ((∏ b, μ b) ^ ((B : ℝ)⁻¹))
    (∑ b, (R + (1 / 2 : ℝ) * Real.logb 2 (μ b / G)) = (B : ℝ) * R) ∧
    (∑ b, μ b * (4 : ℝ) ^ (-(R + (1 / 2 : ℝ) * Real.logb 2 (μ b / G)))
      = (B : ℝ) * G * (4 : ℝ) ^ (-R)) ∧
    (∀ Rb : Fin B → ℝ, (∑ b, Rb b) = (B : ℝ) * R →
      (B : ℝ) * G * (4 : ℝ) ^ (-R) ≤ ∑ b, μ b * (4 : ℝ) ^ (-Rb b)) := by
  intro G
  have hBpos : (0 : ℝ) < B := by exact_mod_cast hB
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hGpos : 0 < G :=
    Real.rpow_pos_of_pos (Finset.prod_pos (fun b _ => hμ b)) _
  have hp : ∀ _t : Fin m, (0 : ℝ) < (m : ℝ)⁻¹ := fun _ => inv_pos.mpr hmpos
  have hp_sum : ∑ _t : Fin m, (m : ℝ)⁻¹ = 1 := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_inv_cancel₀ hmpos.ne']
  have hmaster := hierarchical_waterfilling_master hB μ μ hμ hμ
    (fun _ => (m : ℝ)⁻¹) (fun _ => 1) hp hp_sum (fun _ => one_pos) R
  obtain ⟨hbudget, -, hdist, hopt⟩ := hmaster
  have hGKne : ((∏ i, μ i) ^ ((B : ℝ)⁻¹)) ≠ 0 :=
    ne_of_gt (Real.rpow_pos_of_pos (Finset.prod_pos (fun b _ => hμ b)) _)
  have hsqrt : Real.sqrt (((∏ i, μ i) ^ ((B : ℝ)⁻¹)) * ((∏ i, μ i) ^ ((B : ℝ)⁻¹)))
      = ((∏ i, μ i) ^ ((B : ℝ)⁻¹)) :=
    Real.sqrt_mul_self (Real.rpow_pos_of_pos (Finset.prod_pos (fun b _ => hμ b)) _).le
  simp only [one_div, Real.one_rpow, Finset.prod_const_one, one_pow, inv_one,
    div_self hGKne, Real.logb_one, add_zero] at hbudget hdist hopt
  refine ⟨?_, ?_, ?_⟩
  · simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      ← mul_assoc, mul_inv_cancel₀ hmpos.ne', one_mul, mul_zero, sub_zero, add_zero,
      Finset.sum_add_distrib] at hbudget
    show (∑ b, (R + (1 / 2 : ℝ) * Real.logb 2 (μ b / ((∏ i, μ i) ^ ((B : ℝ)⁻¹)))))
      = (B : ℝ) * R
    simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    linarith [hbudget]
  · simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      ← mul_assoc, mul_inv_cancel₀ hmpos.ne', one_mul, mul_zero, sub_zero, add_zero,
      mul_one, hsqrt, Finset.sum_add_distrib] at hdist
    show (∑ b, μ b * (4 : ℝ) ^ (-(R + (1 / 2 : ℝ)
        * Real.logb 2 (μ b / ((∏ i, μ i) ^ ((B : ℝ)⁻¹))))))
      = (B : ℝ) * ((∏ i, μ i) ^ ((B : ℝ)⁻¹)) * (4 : ℝ) ^ (-R)
    linarith [hdist]
  · intro Rb hRb
    have hh := hopt (fun l _ => Rb l) (fun l _ => Rb l) (by
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        ← mul_assoc, mul_inv_cancel₀ hmpos.ne', one_mul, Finset.sum_add_distrib]
      linarith [hRb])
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      ← mul_assoc, mul_inv_cancel₀ hmpos.ne', one_mul, mul_one, hsqrt,
      Finset.sum_add_distrib] at hh
    show (B : ℝ) * ((∏ i, μ i) ^ ((B : ℝ)⁻¹)) * (4 : ℝ) ^ (-R)
      ≤ ∑ b, μ b * (4 : ℝ) ^ (-Rb b)
    linarith [hh]

/-- **OPQ K4/V2 packed rate as a continuous spectrum in the K scale block size**:
`packedKVBpe b` is the actual packed bits/element (16-bit scale per block of
`b` K elements at 4 bits/element, averaged with V2-Voronoi at 17/8 bpe). It is
a continuous strictly antitone function of the real block size `b > 0` with
range `(49/16, ∞)` and limit `49/16` as `b -> infinity` (e.g. the inherited
block 32 gives 53/16, block 256 gives 99/32, by evaluation, not by theorem). -/
noncomputable def packedKVBpe (b : ℝ) : ℝ :=
  ((4 + 16 / b) + 17 / 8) / 2

theorem packedKVBpe_eq (b : ℝ) (hb : b ≠ 0) :
    packedKVBpe b = 49 / 16 + 8 / b := by
  unfold packedKVBpe
  field_simp
  ring

theorem packedKVBpe_lower_bound {b : ℝ} (hb : 0 < b) :
    49 / 16 < packedKVBpe b := by
  rw [packedKVBpe_eq b hb.ne']
  have : (0 : ℝ) < 8 / b := by positivity
  linarith

theorem packedKVBpe_strictAnti {b₁ b₂ : ℝ} (hb₁ : 0 < b₁) (h12 : b₁ < b₂) :
    packedKVBpe b₂ < packedKVBpe b₁ := by
  rw [packedKVBpe_eq b₂ (ne_of_gt (lt_trans hb₁ h12)), packedKVBpe_eq b₁ hb₁.ne']
  have h1 : (1 : ℝ) / b₂ < 1 / b₁ := one_div_lt_one_div_of_lt hb₁ h12
  have h2 := mul_lt_mul_of_pos_left h1 (show (0 : ℝ) < 8 by norm_num)
  have e1 : (8 : ℝ) * (1 / b₂) = 8 / b₂ := by rw [mul_one_div]
  have e2 : (8 : ℝ) * (1 / b₁) = 8 / b₁ := by rw [mul_one_div]
  rw [e1, e2] at h2
  linarith

theorem packedKVBpe_tendsto :
    Filter.Tendsto packedKVBpe Filter.atTop (nhds (49 / 16)) := by
  have h : Filter.Tendsto (fun b : ℝ => (49 : ℝ) / 16 + 8 / b) Filter.atTop
      (nhds (49 / 16)) := by
    have hinv : Filter.Tendsto (fun b : ℝ => (8 : ℝ) / b) Filter.atTop (nhds 0) := by
      simpa [div_eq_mul_inv] using
        (tendsto_inv_atTop_zero.const_mul (8 : ℝ))
    simpa using tendsto_const_nhds.add hinv
  apply Filter.Tendsto.congr' _ h
  filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with b hb
  exact (packedKVBpe_eq b hb.ne').symm

theorem packedKVBpe_surjectiveOn :
    ∀ y : ℝ, 49 / 16 < y → ∃ b : ℝ, 0 < b ∧ packedKVBpe b = y := by
  intro y hy
  refine ⟨8 / (y - 49 / 16), by positivity, ?_⟩
  have hz : (y - 49 / 16) ≠ 0 := by
    have : (0 : ℝ) < y - 49 / 16 := by linarith
    exact ne_of_gt this
  rw [packedKVBpe_eq _ (by positivity : (8 / (y - 49 / 16)) ≠ 0)]
  field_simp
  ring

theorem packedKVBpe_continuousOn :
    ContinuousOn packedKVBpe (Set.Ioi 0) := by
  have hcont : ContinuousOn (fun b : ℝ => (49 : ℝ) / 16 + 8 / b) (Set.Ioi 0) :=
    continuousOn_const.add
      (continuousOn_const.div continuousOn_id (fun b hb => ne_of_gt hb))
  apply hcont.congr
  intro b hb
  exact packedKVBpe_eq b (ne_of_gt hb)

/-! ### Token-mode refinement flow: continuous decoupling of fixed vs variable rate

Tokens are grouped into blocks of `K` tokens. Allocating one rate per block
(directory access) interpolates between fully variable per-token rates
(`K = 1`, geometric-mean distortion factor) and one fixed rate for all tokens
(`B = 1`, arithmetic-mean factor). Refinement (splitting blocks) never worsens
the allocation factor: -/

/-- **Token Refinement Monotonicity**: splitting each of `B` token blocks into
`K` sub-tokens/groups never increases the allocation distortion factor:
the geometric mean over the fine spectrum is at most the geometric mean of the
coarse block means, `G_fine <= G_coarse`, by AM-GM inside every coarse block.
Endpoints: `K` arbitrary with `B = 1` gives `G_coarse = mu_all` (fixed rate);
refining blocks toward single tokens drives the factor toward `G_all`
(fully variable rate). -/
theorem token_refinement_mono {B K : ℕ} (hB : 0 < B) (hK : 0 < K)
    (lam : Fin B → Fin K → ℝ) (hlam : ∀ b j, 0 < lam b j) :
    ((∏ b, ∏ j, lam b j) ^ ((1 : ℝ) / ((B : ℝ) * (K : ℝ))))
      ≤ ((∏ b, ((∑ j, lam b j) / (K : ℝ))) ^ ((B : ℝ)⁻¹)) := by
  have hBpos : (0 : ℝ) < B := by exact_mod_cast hB
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK
  have hgm : ∀ b, ((∏ j, lam b j) ^ ((K : ℝ)⁻¹)) ≤ (∑ j, lam b j) / (K : ℝ) := by
    intro b
    set w : Fin K → ℝ := fun _ => (K : ℝ)⁻¹ with hw_def
    have hw : ∀ i, 0 < w i := fun _ => inv_pos.mpr hKpos
    have hw_sum : ∑ i : Fin K, w i = 1 := by
      simp [hw_def, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
        mul_inv_cancel₀ hKpos.ne']
    have hspec := (spectral_amgm_isotropy w (lam b) hw hw_sum (fun j => hlam b j)).2.1
    have htr : weightedTrace w (lam b) = (∑ j, lam b j) / (K : ℝ) := by
      unfold weightedTrace
      rw [← Finset.mul_sum, div_eq_mul_inv, mul_comm]
    have hdet : weightedDet w (lam b) = ((∏ j, lam b j) ^ ((K : ℝ)⁻¹)) := by
      unfold weightedDet
      simp only [hw_def]
      rw [← prod_rpow_eq Finset.univ (lam b) ((K : ℝ)⁻¹) (fun i _ => (hlam b i).le)]
    rw [htr, hdet] at hspec
    exact hspec
  have hprod : (∏ b, ∏ j, lam b j) ^ ((K : ℝ)⁻¹)
      ≤ ∏ b, ((∑ j, lam b j) / (K : ℝ)) := by
    rw [prod_rpow_eq Finset.univ (fun b => ∏ j, lam b j) ((K : ℝ)⁻¹)
      (fun b _ => Finset.prod_nonneg (fun j _ => (hlam b j).le))]
    exact Finset.prod_le_prod₀
      (fun b _ => Real.rpow_nonneg (Finset.prod_nonneg (fun j _ => (hlam b j).le)) _)
      (fun b _ => hgm b)
  have hnn : (0 : ℝ) ≤ ∏ b, ∏ j, lam b j :=
    Finset.prod_nonneg (fun b _ => Finset.prod_nonneg (fun j _ => (hlam b j).le))
  have hraise := Real.rpow_le_rpow (Real.rpow_nonneg hnn _) hprod
    (inv_nonneg.mpr hBpos.le)
  have hexp : ((K : ℝ)⁻¹) * ((B : ℝ)⁻¹) = 1 / ((B : ℝ) * (K : ℝ)) := by
    rw [one_div, mul_inv_rev, mul_comm]
  rw [← Real.rpow_mul hnn, hexp] at hraise
  exact hraise

/-- **Token Directory Disjointness (O(1) array-directory access)**:
With a prefix directory `P` over token blocks of `S` tokens (block `b` uses
`w b` bytes per token slot), the byte offset of token `(b, j)` is
`P b + j * w b`: block by integer division, prefix by one array lookup, slot by
one multiply-add. Successive token slots are disjoint and ordered: the slot
for `(b1, j1)` ends before the slot for any later token `(b2, j2)` begins.
No search is needed for token-indexed access; a compressed directory would
replace the array lookup by binary search over the same monotone `P`. -/
theorem token_block_offset_disjoint {B S : ℕ} (w : Fin B → ℕ) (hw : ∀ b, 0 < w b)
    (P : Fin B → ℕ)
    (hP : ∀ b, P b = ∑ b' ∈ Finset.univ.filter (fun b' => b' < b), S * w b')
    {b₁ b₂ : Fin B} {j₁ j₂ : Fin S}
    (hord : b₁ < b₂ ∨ (b₁ = b₂ ∧ j₁ < j₂)) :
    (P b₁ + j₁.val * w b₁) + w b₁ ≤ P b₂ + j₂.val * w b₂ := by
  classical
  rcases hord with hb | ⟨rfl, hj⟩
  · -- different blocks: P b₂ ≥ P b₁ + S * w b₁
    have hsub : insert b₁ (Finset.univ.filter (fun b' => b' < b₁))
        ⊆ Finset.univ.filter (fun b' => b' < b₂) := by
      intro x hx
      simp only [Finset.mem_insert, Finset.mem_filter, Finset.mem_univ, true_and] at hx ⊢
      rcases hx with rfl | hx
      · exact hb
      · exact lt_trans hx hb
    have hnotmem : b₁ ∉ Finset.univ.filter (fun b' => b' < b₁) := by
      simp
    have hsum : (∑ b' ∈ Finset.univ.filter (fun b' => b' < b₁), S * w b') + S * w b₁
        ≤ ∑ b' ∈ Finset.univ.filter (fun b' => b' < b₂), S * w b' := by
      have h : (∑ b' ∈ insert b₁ (Finset.univ.filter (fun b' => b' < b₁)), S * w b')
          ≤ ∑ b' ∈ Finset.univ.filter (fun b' => b' < b₂), S * w b' :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub (fun x _ _ => Nat.zero_le _)
      rwa [Finset.sum_insert hnotmem, Nat.add_comm] at h
    have hj1 : (j₁.val + 1) * w b₁ ≤ S * w b₁ :=
      Nat.mul_le_mul_right _ j₁.isLt
    have hP1 : P b₁ + S * w b₁ ≤ P b₂ := by
      rw [hP b₁, hP b₂]
      exact hsum
    have e1 : P b₁ + j₁.val * w b₁ + w b₁ = P b₁ + (j₁.val + 1) * w b₁ := by ring
    omega
  · -- same block: slot order inside the block
    have hjv : j₁.val < j₂.val := hj
    have hmul : (j₁.val + 1) * w b₁ ≤ j₂.val * w b₁ :=
      Nat.mul_le_mul_right _ hjv
    have e1 : P b₁ + j₁.val * w b₁ + w b₁ = P b₁ + (j₁.val + 1) * w b₁ := by ring
    omega

/-! ### Three-mode unified factorization (platonic limit chain)

Spectrum `lam : Fin B -> Fin K -> Fin L -> ℝ` over three modes. Grouping by
`B` (coarse), by `(B,K)` (mid), or not at all (fine) gives geometric-mean
factors `G_B >= G_{BK} >= G_all` below the global mean `mu_all`, with
`mu_all / G_all` telescoping into the three mode-wise isotropy defects. -/

noncomputable def modeMeanBKOf {B K L : ℕ} (lam : Fin B → Fin K → Fin L → ℝ)
    (b : Fin B) (k : Fin K) : ℝ :=
  (∑ l, lam b k l) / (L : ℝ)

noncomputable def modeMeanBOf {B K L : ℕ} (lam : Fin B → Fin K → Fin L → ℝ) (b : Fin B) : ℝ :=
  (∑ k, ∑ l, lam b k l) / ((K : ℝ) * (L : ℝ))

noncomputable def geoFineOf {B K L : ℕ} (lam : Fin B → Fin K → Fin L → ℝ) : ℝ :=
  ((∏ b, ∏ k, ∏ l, lam b k l) ^ ((1 : ℝ) / ((B : ℝ) * (K : ℝ) * (L : ℝ))))

noncomputable def geoMidOf {B K L : ℕ} (lam : Fin B → Fin K → Fin L → ℝ) : ℝ :=
  ((∏ b, ∏ k, modeMeanBKOf lam b k) ^ ((1 : ℝ) / ((B : ℝ) * (K : ℝ))))

noncomputable def geoCoarseOf {B K L : ℕ} (lam : Fin B → Fin K → Fin L → ℝ) : ℝ :=
  ((∏ b, modeMeanBOf lam b) ^ ((B : ℝ)⁻¹))

noncomputable def meanAllOf {B K L : ℕ} (lam : Fin B → Fin K → Fin L → ℝ) : ℝ :=
  (∑ b, ∑ k, ∑ l, lam b k l) / ((B : ℝ) * (K : ℝ) * (L : ℝ))

private lemma modeMeanBKOf_pos {B K L : ℕ} (hL : 0 < L) {lam : Fin B → Fin K → Fin L → ℝ}
    (hlam : ∀ b k l, 0 < lam b k l) (b : Fin B) (k : Fin K) :
    0 < modeMeanBKOf lam b k := by
  unfold modeMeanBKOf
  exact div_pos (Finset.sum_pos (fun l _ => hlam b k l)
    (Finset.univ_nonempty_iff.mpr ⟨⟨0, hL⟩⟩)) (by exact_mod_cast hL)

private lemma modeMeanBOf_pos {B K L : ℕ} (hK : 0 < K) (hL : 0 < L)
    {lam : Fin B → Fin K → Fin L → ℝ} (hlam : ∀ b k l, 0 < lam b k l) (b : Fin B) :
    0 < modeMeanBOf lam b := by
  unfold modeMeanBOf
  apply div_pos _ (mul_pos (by exact_mod_cast hK) (by exact_mod_cast hL))
  exact Finset.sum_pos (fun k _ => Finset.sum_pos (fun l _ => hlam b k l)
    (Finset.univ_nonempty_iff.mpr ⟨⟨0, hL⟩⟩)) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hK⟩⟩)

private lemma threeProd_pos {B K L : ℕ} {lam : Fin B → Fin K → Fin L → ℝ}
    (hlam : ∀ b k l, 0 < lam b k l) :
    (0 : ℝ) < ∏ b, ∏ k, ∏ l, lam b k l :=
  Finset.prod_pos (fun b _ => Finset.prod_pos (fun k _ =>
    Finset.prod_pos (fun l _ => hlam b k l)))

private lemma geoFineOf_pos {B K L : ℕ} {lam : Fin B → Fin K → Fin L → ℝ}
    (hlam : ∀ b k l, 0 < lam b k l) : 0 < geoFineOf lam :=
  Real.rpow_pos_of_pos (threeProd_pos hlam) _

private lemma geoMidOf_pos {B K L : ℕ} (hL : 0 < L) {lam : Fin B → Fin K → Fin L → ℝ}
    (hlam : ∀ b k l, 0 < lam b k l) : 0 < geoMidOf lam :=
  Real.rpow_pos_of_pos (Finset.prod_pos (fun b _ => Finset.prod_pos
    (fun k _ => modeMeanBKOf_pos hL hlam b k))) _

private lemma geoCoarseOf_pos {B K L : ℕ} (hK : 0 < K) (hL : 0 < L)
    {lam : Fin B → Fin K → Fin L → ℝ} (hlam : ∀ b k l, 0 < lam b k l) :
    0 < geoCoarseOf lam :=
  Real.rpow_pos_of_pos (Finset.prod_pos (fun b _ => modeMeanBOf_pos hK hL hlam b)) _

private lemma meanAllOf_pos {B K L : ℕ} (hB : 0 < B) (hK : 0 < K) (hL : 0 < L)
    {lam : Fin B → Fin K → Fin L → ℝ} (hlam : ∀ b k l, 0 < lam b k l) :
    0 < meanAllOf lam := by
  unfold meanAllOf
  apply div_pos _ (by positivity)
  exact Finset.sum_pos (fun b _ => Finset.sum_pos (fun k _ =>
    Finset.sum_pos (fun l _ => hlam b k l) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hL⟩⟩))
    (Finset.univ_nonempty_iff.mpr ⟨⟨0, hK⟩⟩)) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hB⟩⟩)

/-- **Three-Mode Chain, fine ≤ mid**: geometric mean over all `B*K*L` modes is
at most the geometric mean of `(B,K)` band means, by AM-GM inside every
`(b,k)` fibre. -/
theorem geoFine_le_geoMid {B K L : ℕ} (hB : 0 < B) (hK : 0 < K) (hL : 0 < L)
    {lam : Fin B → Fin K → Fin L → ℝ} (hlam : ∀ b k l, 0 < lam b k l) :
    geoFineOf lam ≤ geoMidOf lam := by
  have hBpos : (0 : ℝ) < B := by exact_mod_cast hB
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  have hgm : ∀ b k, ((∏ l, lam b k l) ^ ((L : ℝ)⁻¹)) ≤ modeMeanBKOf lam b k := by
    intro b k
    set w : Fin L → ℝ := fun _ => (L : ℝ)⁻¹ with hw_def
    have hw : ∀ i, 0 < w i := fun _ => inv_pos.mpr hLpos
    have hw_sum : ∑ i : Fin L, w i = 1 := by
      simp [hw_def, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
        mul_inv_cancel₀ hLpos.ne']
    have hspec := (spectral_amgm_isotropy w (lam b k) hw hw_sum (fun l => hlam b k l)).2.1
    have htr : weightedTrace w (lam b k) = modeMeanBKOf lam b k := by
      unfold weightedTrace modeMeanBKOf
      rw [← Finset.mul_sum, div_eq_mul_inv, mul_comm]
    have hdet : weightedDet w (lam b k) = ((∏ l, lam b k l) ^ ((L : ℝ)⁻¹)) := by
      unfold weightedDet
      simp only [hw_def]
      rw [← prod_rpow_eq Finset.univ (lam b k) ((L : ℝ)⁻¹) (fun l _ => (hlam b k l).le)]
    rw [htr, hdet] at hspec
    exact hspec
  have hprod : (∏ b, ∏ k, ∏ l, lam b k l) ^ ((L : ℝ)⁻¹)
      ≤ ∏ b, ∏ k, modeMeanBKOf lam b k := by
    have e1 : ((∏ b, ∏ k, ∏ l, lam b k l) ^ ((L : ℝ)⁻¹))
        = ∏ b, ∏ k, ((∏ l, lam b k l) ^ ((L : ℝ)⁻¹)) := by
      rw [prod_rpow_eq Finset.univ (fun b => ∏ k, ∏ l, lam b k l) ((L : ℝ)⁻¹)
        (fun b _ => Finset.prod_nonneg (fun k _ => Finset.prod_nonneg
          (fun l _ => (hlam b k l).le)))]
      apply Finset.prod_congr rfl
      intro b _
      rw [prod_rpow_eq Finset.univ (fun k => ∏ l, lam b k l) ((L : ℝ)⁻¹)
        (fun k _ => Finset.prod_nonneg (fun l _ => (hlam b k l).le))]
    rw [e1]
    exact Finset.prod_le_prod₀
      (fun b _ => Finset.prod_nonneg (fun k _ =>
        Real.rpow_nonneg (Finset.prod_nonneg (fun l _ => (hlam b k l).le)) _))
      (fun b _ => Finset.prod_le_prod₀
        (fun k _ => Real.rpow_nonneg (Finset.prod_nonneg (fun l _ => (hlam b k l).le)) _)
        (fun k _ => hgm b k))
  have hnn : (0 : ℝ) ≤ ∏ b, ∏ k, ∏ l, lam b k l := (threeProd_pos hlam).le
  have hexp : (0 : ℝ) ≤ 1 / ((B : ℝ) * (K : ℝ)) :=
    div_nonneg zero_le_one (mul_pos hBpos hKpos).le
  have hraise := Real.rpow_le_rpow (Real.rpow_nonneg hnn _) hprod hexp
  have hexp2 : ((L : ℝ)⁻¹) * (1 / ((B : ℝ) * (K : ℝ))) = 1 / ((B : ℝ) * (K : ℝ) * (L : ℝ)) := by
    rw [one_div, one_div, mul_inv_rev, mul_inv_rev]
    ring_nf
  rw [← Real.rpow_mul hnn, hexp2] at hraise
  exact hraise

/-- **Three-Mode Chain, mid ≤ coarse**: geometric mean of `(B,K)` band means is
at most the geometric mean of `B` coarse band means, by AM-GM over `K` in
every coarse block. -/
theorem geoMid_le_geoCoarse {B K L : ℕ} (hB : 0 < B) (hK : 0 < K) (hL : 0 < L)
    {lam : Fin B → Fin K → Fin L → ℝ} (hlam : ∀ b k l, 0 < lam b k l) :
    geoMidOf lam ≤ geoCoarseOf lam := by
  have hBpos : (0 : ℝ) < B := by exact_mod_cast hB
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  have hmean_eq : ∀ b : Fin B, (∑ k, modeMeanBKOf lam b k) / (K : ℝ) = modeMeanBOf lam b := by
    intro b
    unfold modeMeanBKOf modeMeanBOf
    rw [← Finset.sum_div, div_div]
    congr 1
    ring
  have hgm : ∀ b, ((∏ k, modeMeanBKOf lam b k) ^ ((K : ℝ)⁻¹)) ≤ modeMeanBOf lam b := by
    intro b
    set w : Fin K → ℝ := fun _ => (K : ℝ)⁻¹ with hw_def
    have hw : ∀ i, 0 < w i := fun _ => inv_pos.mpr hKpos
    have hw_sum : ∑ i : Fin K, w i = 1 := by
      simp [hw_def, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
        mul_inv_cancel₀ hKpos.ne']
    have hspec := (spectral_amgm_isotropy w (modeMeanBKOf lam b) hw hw_sum
      (fun k => modeMeanBKOf_pos hL hlam b k)).2.1
    have htr : weightedTrace w (modeMeanBKOf lam b) = modeMeanBOf lam b := by
      unfold weightedTrace
      rw [← Finset.mul_sum, mul_comm, ← div_eq_mul_inv, hmean_eq b]
    have hdet : weightedDet w (modeMeanBKOf lam b)
        = ((∏ k, modeMeanBKOf lam b k) ^ ((K : ℝ)⁻¹)) := by
      unfold weightedDet
      simp only [hw_def]
      rw [← prod_rpow_eq Finset.univ (modeMeanBKOf lam b) ((K : ℝ)⁻¹)
        (fun k _ => (modeMeanBKOf_pos hL hlam b k).le)]
    rw [htr, hdet] at hspec
    exact hspec
  have hprod : (∏ b, ∏ k, modeMeanBKOf lam b k) ^ ((K : ℝ)⁻¹)
      ≤ ∏ b, modeMeanBOf lam b := by
    rw [prod_rpow_eq Finset.univ (fun b => ∏ k, modeMeanBKOf lam b k) ((K : ℝ)⁻¹)
      (fun b _ => Finset.prod_nonneg (fun k _ => (modeMeanBKOf_pos hL hlam b k).le))]
    exact Finset.prod_le_prod₀
      (fun b _ => Real.rpow_nonneg (Finset.prod_nonneg
        (fun k _ => (modeMeanBKOf_pos hL hlam b k).le)) _)
      (fun b _ => hgm b)
  have hnn : (0 : ℝ) ≤ ∏ b, ∏ k, modeMeanBKOf lam b k :=
    Finset.prod_nonneg (fun b _ => Finset.prod_nonneg
      (fun k _ => (modeMeanBKOf_pos hL hlam b k).le))
  have hraise := Real.rpow_le_rpow (Real.rpow_nonneg hnn _) hprod
    (inv_nonneg.mpr hBpos.le)
  have hexp : ((K : ℝ)⁻¹) * ((B : ℝ)⁻¹) = 1 / ((B : ℝ) * (K : ℝ)) := by
    rw [one_div, mul_inv_rev, mul_comm]
  rw [← Real.rpow_mul hnn, hexp] at hraise
  exact hraise

/-- **Three-Mode Chain, coarse ≤ global mean**: geometric mean of coarse band
means is at most the global arithmetic mean. -/
theorem geoCoarse_le_meanAll {B K L : ℕ} (hB : 0 < B) (hK : 0 < K) (hL : 0 < L)
    {lam : Fin B → Fin K → Fin L → ℝ} (hlam : ∀ b k l, 0 < lam b k l) :
    geoCoarseOf lam ≤ meanAllOf lam := by
  have hBpos : (0 : ℝ) < B := by exact_mod_cast hB
  have hmean_eq : (∑ b, modeMeanBOf lam b) / (B : ℝ) = meanAllOf lam := by
    unfold modeMeanBOf meanAllOf
    rw [← Finset.sum_div, div_div]
    congr 1
    ring
  set w : Fin B → ℝ := fun _ => (B : ℝ)⁻¹ with hw_def
  have hw : ∀ i, 0 < w i := fun _ => inv_pos.mpr hBpos
  have hw_sum : ∑ i : Fin B, w i = 1 := by
    simp [hw_def, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_inv_cancel₀ hBpos.ne']
  have hspec := (spectral_amgm_isotropy w (modeMeanBOf lam) hw hw_sum
    (fun b => modeMeanBOf_pos hK hL hlam b)).2.1
  have htr : weightedTrace w (modeMeanBOf lam) = meanAllOf lam := by
    unfold weightedTrace
    rw [← Finset.mul_sum, mul_comm, ← div_eq_mul_inv, hmean_eq]
  have hdet : weightedDet w (modeMeanBOf lam) = geoCoarseOf lam := by
    unfold weightedDet geoCoarseOf
    simp only [hw_def]
    rw [← prod_rpow_eq Finset.univ (modeMeanBOf lam) ((B : ℝ)⁻¹)
      (fun b _ => (modeMeanBOf_pos hK hL hlam b).le)]
  rw [htr, hdet] at hspec
  exact hspec

/-- **Three-Mode Telescoping Factorisation**: the total isotropy defect
`mu_all / G_all` factors into the three mode defects, each `>= 1` by the chain
`G_all <= G_{BK} <= G_B <= mu_all`. -/
theorem three_mode_factorization {B K L : ℕ} (hB : 0 < B) (hK : 0 < K) (hL : 0 < L)
    {lam : Fin B → Fin K → Fin L → ℝ} (hlam : ∀ b k l, 0 < lam b k l) :
    meanAllOf lam / geoFineOf lam
      = (meanAllOf lam / geoCoarseOf lam) * (geoCoarseOf lam / geoMidOf lam)
        * (geoMidOf lam / geoFineOf lam)
    ∧ 1 ≤ meanAllOf lam / geoCoarseOf lam
    ∧ 1 ≤ geoCoarseOf lam / geoMidOf lam
    ∧ 1 ≤ geoMidOf lam / geoFineOf lam := by
  have h1 : geoFineOf lam ≤ geoMidOf lam := geoFine_le_geoMid hB hK hL hlam
  have h2 : geoMidOf lam ≤ geoCoarseOf lam := geoMid_le_geoCoarse hB hK hL hlam
  have h3 : geoCoarseOf lam ≤ meanAllOf lam := geoCoarse_le_meanAll hB hK hL hlam
  refine ⟨?_, (one_le_div (geoCoarseOf_pos hK hL hlam)).mpr h3,
    (one_le_div (geoMidOf_pos hL hlam)).mpr h2,
    (one_le_div (geoFineOf_pos hlam)).mpr h1⟩
  field_simp [(geoFineOf_pos hlam).ne', (geoMidOf_pos hL hlam).ne',
    (geoCoarseOf_pos hK hL hlam).ne']

/-- **Three-Mode Total Collapse Criterion**: `G_all = mu_all` iff the spectrum
is constant across all three modes. Immediate from the equality case of
`spectral_amgm_isotropy` over the product index type. -/
theorem geoFine_eq_meanAll_iff {B K L : ℕ} (hB : 0 < B) (hK : 0 < K) (hL : 0 < L)
    {lam : Fin B → Fin K → Fin L → ℝ} (hlam : ∀ b k l, 0 < lam b k l) :
    geoFineOf lam = meanAllOf lam ↔ ∀ b k l, lam b k l = meanAllOf lam := by
  classical
  have hcardpos : (0 : ℝ) < ((B * K * L : ℕ) : ℝ) := by
    exact_mod_cast Nat.mul_pos (Nat.mul_pos hB hK) hL
  set w : Fin B × Fin K × Fin L → ℝ := fun _ => ((B * K * L : ℕ) : ℝ)⁻¹ with hw_def
  have hw : ∀ i, 0 < w i := fun _ => inv_pos.mpr hcardpos
  have hw_sum : ∑ i : Fin B × Fin K × Fin L, w i = 1 := by
    simp only [hw_def, Finset.sum_const, Finset.card_univ, Fintype.card_prod,
      Fintype.card_fin, nsmul_eq_mul]
    push_cast
    field_simp [(show (B : ℝ) ≠ 0 by exact_mod_cast hB.ne'),
      (show (K : ℝ) ≠ 0 by exact_mod_cast hK.ne'),
      (show (L : ℝ) ≠ 0 by exact_mod_cast hL.ne')]
  have hspec := spectral_amgm_isotropy w (fun x : Fin B × Fin K × Fin L => lam x.1 x.2.1 x.2.2)
    hw hw_sum (fun x => hlam x.1 x.2.1 x.2.2)
  have htr : weightedTrace w (fun x : Fin B × Fin K × Fin L => lam x.1 x.2.1 x.2.2)
      = meanAllOf lam := by
    unfold weightedTrace meanAllOf
    rw [← Finset.mul_sum]
    simp only [Fintype.sum_prod_type]
    push_cast
    rw [div_eq_mul_inv, mul_comm]
  have hdet : weightedDet w (fun x : Fin B × Fin K × Fin L => lam x.1 x.2.1 x.2.2)
      = geoFineOf lam := by
    unfold weightedDet geoFineOf
    simp only [hw_def]
    rw [← prod_rpow_eq Finset.univ _ (((B * K * L : ℕ) : ℝ)⁻¹)
      (fun x _ => (hlam x.1 x.2.1 x.2.2).le)]
    simp only [Fintype.prod_prod_type]
    push_cast
    rw [one_div]
  rw [htr, hdet] at hspec
  obtain ⟨-, -, -, heq⟩ := hspec
  constructor
  · intro h b k l
    have hdt : geoFineOf lam = meanAllOf lam := h
    have hall := heq.mp hdt
    exact hall (b, k, l)
  · intro hall
    have hdt : geoFineOf lam = meanAllOf lam := by
      apply heq.mpr
      rintro ⟨b, k, l⟩
      exact hall b k l
    exact hdt

private lemma continuousAt_prod_of {ι α : Type*} [TopologicalSpace α] (s : Finset ι)
    (f : ι → α → ℝ) (a : α)
    (hf : ∀ i ∈ s, ContinuousAt (f i) a) :
    ContinuousAt (fun x => ∏ i ∈ s, f i x) a := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (continuousAt_const (x := a))
  | insert y s hy ih =>
    have hfun : (fun x => ∏ i ∈ insert y s, f i x) = fun x => f y x * ∏ i ∈ s, f i x :=
      funext fun x => Finset.prod_insert hy
    rw [hfun]
    exact (hf y (Finset.mem_insert_self y s)).mul
      (ih (fun i hi => hf i (Finset.mem_insert_of_mem hi)))

private lemma continuousAt_eval3 {B K L : ℕ} (lam0 : Fin B → Fin K → Fin L → ℝ)
    (b : Fin B) (k : Fin K) (l : Fin L) :
    ContinuousAt (fun lam : Fin B → Fin K → Fin L → ℝ => lam b k l) lam0 :=
  ((continuous_apply l).comp ((continuous_apply k).comp (continuous_apply b))).continuousAt

private lemma continuousAt_modeMeanBKOf {B K L : ℕ} (lam0 : Fin B → Fin K → Fin L → ℝ)
    (b : Fin B) (k : Fin K) :
    ContinuousAt (fun lam => modeMeanBKOf lam b k) lam0 := by
  unfold modeMeanBKOf
  apply ContinuousAt.div_const
  exact continuousAt_sum_of Finset.univ (fun l lam => lam b k l) lam0
    (fun l _ => continuousAt_eval3 lam0 b k l)

private lemma continuousAt_modeMeanBOf {B K L : ℕ} (lam0 : Fin B → Fin K → Fin L → ℝ)
    (b : Fin B) :
    ContinuousAt (fun lam => modeMeanBOf lam b) lam0 := by
  unfold modeMeanBOf
  apply ContinuousAt.div_const
  exact continuousAt_sum_of Finset.univ _ _ (fun k _ =>
    continuousAt_sum_of Finset.univ _ _ (fun l _ =>
      continuousAt_eval3 lam0 b k l))

private lemma geoFineOf_continuousAt {B K L : ℕ}
    {lam0 : Fin B → Fin K → Fin L → ℝ} (h0 : ∀ b k l, 0 < lam0 b k l) :
    ContinuousAt (fun lam => geoFineOf lam) lam0 := by
  have hprod3 : ContinuousAt (fun lam : Fin B → Fin K → Fin L → ℝ => ∏ b, ∏ k, ∏ l, lam b k l)
      lam0 :=
    continuousAt_prod_of Finset.univ _ _ (fun b _ => continuousAt_prod_of Finset.univ _ _
      (fun k _ => continuousAt_prod_of Finset.univ _ _ (fun l _ =>
        continuousAt_eval3 lam0 b k l)))
  show ContinuousAt (fun lam : Fin B → Fin K → Fin L → ℝ =>
    ((∏ b, ∏ k, ∏ l, lam b k l) ^ ((1 : ℝ) / ((B : ℝ) * (K : ℝ) * (L : ℝ))))) lam0
  apply ContinuousAt.rpow_const
  · exact hprod3
  · exact Or.inl (threeProd_pos h0).ne'

private lemma geoMidOf_continuousAt {B K L : ℕ} (hL : 0 < L)
    {lam0 : Fin B → Fin K → Fin L → ℝ} (h0 : ∀ b k l, 0 < lam0 b k l) :
    ContinuousAt (fun lam => geoMidOf lam) lam0 := by
  have hprodMid : ContinuousAt (fun lam : Fin B → Fin K → Fin L → ℝ =>
      ∏ b, ∏ k, modeMeanBKOf lam b k) lam0 :=
    continuousAt_prod_of Finset.univ _ _ (fun b _ =>
      continuousAt_prod_of Finset.univ _ _ (fun k _ =>
        continuousAt_modeMeanBKOf lam0 b k))
  show ContinuousAt (fun lam : Fin B → Fin K → Fin L → ℝ =>
    ((∏ b, ∏ k, modeMeanBKOf lam b k) ^ ((1 : ℝ) / ((B : ℝ) * (K : ℝ))))) lam0
  apply ContinuousAt.rpow_const
  · exact hprodMid
  · exact Or.inl (Finset.prod_pos (fun b _ => Finset.prod_pos
      (fun k _ => modeMeanBKOf_pos hL h0 b k))).ne'

private lemma geoCoarseOf_continuousAt {B K L : ℕ} (hK : 0 < K) (hL : 0 < L)
    {lam0 : Fin B → Fin K → Fin L → ℝ} (h0 : ∀ b k l, 0 < lam0 b k l) :
    ContinuousAt (fun lam => geoCoarseOf lam) lam0 := by
  have hprodCoarse : ContinuousAt (fun lam : Fin B → Fin K → Fin L → ℝ =>
      ∏ b, modeMeanBOf lam b) lam0 :=
    continuousAt_prod_of Finset.univ _ _ (fun b _ => continuousAt_modeMeanBOf lam0 b)
  show ContinuousAt (fun lam : Fin B → Fin K → Fin L → ℝ =>
    ((∏ b, modeMeanBOf lam b) ^ ((B : ℝ)⁻¹))) lam0
  apply ContinuousAt.rpow_const
  · exact hprodCoarse
  · exact Or.inl (Finset.prod_pos (fun b _ => modeMeanBOf_pos hK hL h0 b)).ne'

private lemma meanAllOf_continuousAt {B K L : ℕ} (lam0 : Fin B → Fin K → Fin L → ℝ) :
    ContinuousAt (fun lam => meanAllOf lam) lam0 := by
  have hsum3 : ContinuousAt (fun lam : Fin B → Fin K → Fin L → ℝ =>
      ∑ b, ∑ k, ∑ l, lam b k l) lam0 :=
    continuousAt_sum_of Finset.univ _ _ (fun b _ =>
      continuousAt_sum_of Finset.univ _ _ (fun k _ =>
        continuousAt_sum_of Finset.univ _ _ (fun l _ =>
          continuousAt_eval3 lam0 b k l)))
  show ContinuousAt (fun lam : Fin B → Fin K → Fin L → ℝ =>
    (∑ b, ∑ k, ∑ l, lam b k l) / ((B : ℝ) * (K : ℝ) * (L : ℝ))) lam0
  apply ContinuousAt.div_const
  exact hsum3

/-- **Three-Mode Continuity**: every geometric-mean factor and the global mean
are continuous in the spectrum at every positive spectrum, so the three-mode
factorisation varies continuously with no jumps between operating points. -/
theorem three_mode_geo_continuous {B K L : ℕ} (hK : 0 < K) (hL : 0 < L)
    {lam0 : Fin B → Fin K → Fin L → ℝ} (h0 : ∀ b k l, 0 < lam0 b k l) :
    ContinuousAt (fun lam => geoFineOf lam) lam0 ∧
    ContinuousAt (fun lam => geoMidOf lam) lam0 ∧
    ContinuousAt (fun lam => geoCoarseOf lam) lam0 ∧
    ContinuousAt (fun lam => meanAllOf lam) lam0 :=
  ⟨geoFineOf_continuousAt h0, geoMidOf_continuousAt hL h0,
    geoCoarseOf_continuousAt hK hL h0, meanAllOf_continuousAt lam0⟩

/-! ### Continuous Pareto segment between the two architectures

The algebraic (scalar/E8-coset) and trellis architectures are the endpoints
`t = 0` and `t = 1` of one continuous family: per-coordinate (equivalently
per-band) mixture with trellis fraction `t`. At fixed rate `R` the mixed
distortion is affine in `t`, hence continuous; complexity is affine in `t`
likewise, and every intermediate complexity is attained (explicit `t`, no
search). The band/water-filling allocation of the mixture fraction across
bands lies on or below this segment by `band_isotropic_factorization`. -/

noncomputable def mixedDistortion (D0 D1 : ℝ → ℝ) (t R : ℝ) : ℝ :=
  (1 - t) * D0 R + t * D1 R

theorem mixedDistortion_endpoints (D0 D1 : ℝ → ℝ) (R : ℝ) :
    mixedDistortion D0 D1 0 R = D0 R ∧ mixedDistortion D0 D1 1 R = D1 R := by
  simp [mixedDistortion]

theorem mixedDistortion_continuous (D0 D1 : ℝ → ℝ) (R : ℝ) :
    Continuous (fun t => mixedDistortion D0 D1 t R) := by
  unfold mixedDistortion
  fun_prop

theorem mixedDistortion_mono_t {D0 D1 : ℝ → ℝ} (hdom : ∀ R, D1 R ≤ D0 R)
    (R : ℝ) {t₁ t₂ : ℝ} (h12 : t₁ ≤ t₂) :
    mixedDistortion D0 D1 t₂ R ≤ mixedDistortion D0 D1 t₁ R := by
  have hdiff : (0 : ℝ) ≤ (t₂ - t₁) * (D0 R - D1 R) :=
    mul_nonneg (by linarith) (by linarith [hdom R])
  have e : mixedDistortion D0 D1 t₁ R - mixedDistortion D0 D1 t₂ R
      = (t₂ - t₁) * (D0 R - D1 R) := by
    unfold mixedDistortion
    ring
  linarith [hdiff]

/-- **Complexity attainment on the segment**: every complexity value between
the endpoints is attained at an explicit mixture fraction `t`. -/
theorem mixed_attains_complexity {C0 C1 C : ℝ} (h0 : C0 ≤ C) (h1 : C ≤ C1) :
    ∃ t : ℝ, 0 ≤ t ∧ t ≤ 1 ∧ (1 - t) * C0 + t * C1 = C := by
  by_cases hC : C0 = C1
  · refine ⟨0, le_refl 0, by norm_num, ?_⟩
    rw [← hC] at h1 ⊢
    simp [h1, le_antisymm h1 h0]
  · have hlt : C0 < C1 := lt_of_le_of_ne (le_trans h0 h1) hC
    refine ⟨(C - C0) / (C1 - C0), ?_, ?_, ?_⟩
    · exact div_nonneg (by linarith) (by linarith)
    · rw [div_le_one (by linarith)]
      linarith
    · field_simp
      ring

/-- **Endpoint ordering numeric**: for dimension at least 8, the trellis
shaping-bound factor `exp(1/D)` is at most the E8 tower factor 1.376, so at
every rate the trellis-end distortion bound dominates the algebraic-end
bound, and every mixture lies between them. -/
theorem exp_one_div_le_e8_tower {D : ℕ} (hD : 8 ≤ D) :
    Real.exp (1 / (D : ℝ)) ≤ 1376 / 1000 := by
  have hDpos : (0 : ℝ) < D := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hD)
  have h1 : (1 : ℝ) / (D : ℝ) ≤ 1 / 8 := by
    apply one_div_le_one_div_of_le (by norm_num)
    exact_mod_cast hD
  have h2 : Real.exp (1 / (D : ℝ)) ≤ Real.exp (1 / 8) := Real.exp_le_exp.mpr h1
  apply le_trans h2
  by_contra hcon
  push_neg at hcon
  have hpow : (1376 / 1000 : ℝ) ^ 8 < (Real.exp (1 / 8)) ^ 8 :=
    pow_lt_pow_left₀ hcon (by norm_num) (by norm_num)
  rw [← Real.exp_nat_mul] at hpow
  have e8 : ((8 : ℕ) : ℝ) * (1 / 8) = 1 := by norm_num
  rw [e8] at hpow
  have hnum : (2.72 : ℝ) < (1376 / 1000 : ℝ) ^ 8 := by norm_num
  have he : Real.exp 1 < 2.72 := by
    have h := Real.exp_one_lt_d9
    norm_num at h ⊢
    linarith [h]
  linarith [hpow, hnum, he]

theorem pareto_segment_endpoints_ordered {D : ℕ} (hD : 8 ≤ D) (R : ℝ) :
    Real.exp (1 / (D : ℝ)) * (4 : ℝ) ^ (-R)
      ≤ (1376 / 1000 : ℝ) * (4 : ℝ) ^ (-R) :=
  mul_le_mul_of_nonneg_right (exp_one_div_le_e8_tower hD)
    (Real.rpow_nonneg (by norm_num) _)

end OPQ.BandSSTCQ
