/-
  OPQ/MetricTransformCoding.lean
  Metric-aware transform coding: the optimal invertible transform under a task metric.

  Setting. A source with covariance `Σ ≻ 0` is transformed by an invertible `A`, each transformed
  coordinate `i` is quantized at rate `bᵢ` (high-rate distortion `sᵢ 4^{-bᵢ}`, `sᵢ = (A Σ Aᵀ)ᵢᵢ`),
  and the error is measured in a task metric `M ≻ 0`, so coordinate `i` carries weight
  `wᵢ = (A⁻ᵀ M A⁻¹)ᵢᵢ`. The task distortion is `Σᵢ wᵢ sᵢ 4^{-bᵢ}` with `Σᵢ bᵢ = n R`.

  Results (all machine-checked below):
    1. `hadamard_det_le_prod_diag`: Hadamard's inequality `det P ≤ ∏ Pᵢᵢ` for `P ≻ 0`.
    2. `allocation_lower_bound`: `n (∏ cᵢ)^{1/n} 4^{-R} ≤ Σ cᵢ 4^{-bᵢ}` (high-rate bit allocation).
    3. `metric_transform_coding_lower_bound`: for EVERY invertible `A` and EVERY rate split,
       distortion `≥ n (det Σ · det M)^{1/n} 4^{-R}`.
    4. `metric_whitening_transform` + `metric_whitening_attains`: `A = Vᵀ Lᵀ` (with `M = L Lᵀ`,
       `V` the eigenvectors of `Lᵀ Σ L`) makes both matrices diagonal and attains the bound.
    5. `gain_factorization`: versus an equal-rate transform with flat diagonals (random rotation),
       the optimal gain is exactly `K(Σ) · K(M)`, the product of the two spectral-flatness factors,
       each `≥ 1` (`isotropy_factor_ge_one`), independent of how `Σ` and `M` are aligned.
    6. `metric_blind_penalty`: diagonalizing `Σ` alone (KLT) loses exactly the Hadamard ratio of
       `M` in the KLT basis, `∏ (Uᵀ M U)ᵢᵢ / det M ≥ 1`.
-/
import Mathlib
import STCQuant.SpectralWaterFilling

namespace OPQ.MetricTransformCoding

open Matrix Finset Real
open OPQ.SpectralWaterFilling

variable {n : Type*} [Fintype n] [DecidableEq n]

omit [DecidableEq n] in
/-- Product AM-GM derived directly from `OPQ.SpectralWaterFilling.spectral_amgm_isotropy`
(uniform weights `w_i = 1 / n`), eliminating duplicated AM-GM proofs across modules. -/
private lemma prod_le_mean_pow (z : n → ℝ) (hz : ∀ i, 0 < z i) :
    ∏ i, z i ≤ ((∑ i, z i) / Fintype.card n) ^ Fintype.card n := by
  rcases Nat.eq_zero_or_pos (Fintype.card n) with h0 | hpos
  · have : IsEmpty n := Fintype.card_eq_zero_iff.mp h0
    simp
  · have hk : (0 : ℝ) < Fintype.card n := by exact_mod_cast hpos
    let w : n → ℝ := fun _ => (Fintype.card n : ℝ)⁻¹
    have hw : ∀ i, 0 < w i := fun _ => inv_pos.mpr hk
    have hw_sum : ∑ i : n, w i = 1 := by
      simp [w, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_inv_cancel₀ hk.ne']
    have hspec := (spectral_amgm_isotropy w z hw hw_sum hz).2.1
    unfold weightedDet weightedTrace at hspec
    have hdet_eq : ∏ i : n, z i ^ w i = (∏ i : n, z i) ^ ((Fintype.card n : ℝ)⁻¹) :=
      Real.finsetProd_rpow Finset.univ z (fun i _ => (hz i).le) _
    have htr_eq : ∑ i : n, w i * z i = (∑ i : n, z i) / Fintype.card n := by
      dsimp only [w]; rw [← Finset.mul_sum, inv_mul_eq_div]
    rw [hdet_eq, htr_eq] at hspec
    have hP : 0 ≤ ∏ i, z i := Finset.prod_nonneg (fun i _ => (hz i).le)
    have h2 := pow_le_pow_left₀ (Real.rpow_nonneg hP _) hspec (Fintype.card n)
    rwa [Real.rpow_inv_natCast_pow hP hpos.ne'] at h2

/-- **Hadamard's inequality**: for a positive definite real matrix, `det P ≤ ∏ Pᵢᵢ`. -/
theorem hadamard_det_le_prod_diag {P : Matrix n n ℝ} (hP : P.PosDef) :
    P.det ≤ ∏ i, P i i := by
  set d : n → ℝ := fun i => (Real.sqrt (P i i))⁻¹ with hd
  have hdpos : ∀ i, 0 < d i := fun i => inv_pos.mpr (Real.sqrt_pos.mpr hP.diag_pos)
  have hdiag : ∀ i, d i ^ 2 * P i i = 1 := by
    intro i
    have hp : 0 < P i i := hP.diag_pos
    simp only [hd, inv_pow, Real.sq_sqrt hp.le]
    field_simp
  have hinj : Function.Injective (diagonal d).vecMul := by
    intro x y h
    funext i
    have := congr_fun h i
    simp only [vecMul_diagonal] at this
    exact mul_right_cancel₀ (hdpos i).ne' this
  have hQpd : (diagonal d * P * diagonal d).PosDef := by
    have := hP.mul_mul_conjTranspose_same hinj
    simpa [diagonal_conjTranspose] using this
  set Q := diagonal d * P * diagonal d with hQ
  have hQii : ∀ i, Q i i = 1 := by
    intro i
    rw [hQ, mul_diagonal, diagonal_mul]
    calc d i * P i i * d i = d i ^ 2 * P i i := by ring
      _ = 1 := hdiag i
  have htrQ : Q.trace = Fintype.card n := by
    simp [Matrix.trace, hQii]
  have hdetQ : Q.det = (∏ i, d i) ^ 2 * P.det := by
    rw [hQ, det_mul, det_mul, det_diagonal]; ring
  have hH := hQpd.1
  have hdet : Q.det = ∏ i, hH.eigenvalues i := by simpa using hH.det_eq_prod_eigenvalues
  have htr : Q.trace = ∑ i, hH.eigenvalues i := by simpa using hH.trace_eq_sum_eigenvalues
  have hev : ∀ i, 0 < hH.eigenvalues i := fun i => hQpd.eigenvalues_pos i
  have hamgm := prod_le_mean_pow _ hev
  rw [← hdet, ← htr, htrQ] at hamgm
  have h1 : Q.det ≤ 1 := by
    refine hamgm.trans ?_
    by_cases hk : Fintype.card n = 0
    · simp [hk]
    · have hk' : (Fintype.card n : ℝ) ≠ 0 := by exact_mod_cast hk
      rw [div_self hk', one_pow]
  have hprodd : (∏ i, d i) ^ 2 * ∏ i, P i i = 1 := by
    rw [← Finset.prod_pow, ← Finset.prod_mul_distrib]
    exact Finset.prod_eq_one (fun i _ => hdiag i)
  have hpos : 0 < (∏ i, d i) ^ 2 := pow_pos (Finset.prod_pos (fun i _ => hdpos i)) 2
  have key : (∏ i, d i) ^ 2 * P.det ≤ (∏ i, d i) ^ 2 * ∏ i, P i i := by
    rw [← hdetQ, hprodd]; exact h1
  exact le_of_mul_le_mul_left key hpos

omit [DecidableEq n] in
/-- **High-rate bit allocation bound**: for positive coefficients `cᵢ` and any rates with
`Σ bᵢ = n R`, `n (∏ cᵢ)^{1/n} 4^{-R} ≤ Σ cᵢ 4^{-bᵢ}`. -/
theorem allocation_lower_bound (c : n → ℝ) (hc : ∀ i, 0 < c i) (b : n → ℝ) (R : ℝ)
    (hb : ∑ i, b i = Fintype.card n * R) (hn : 0 < Fintype.card n) :
    (Fintype.card n : ℝ) * (∏ i, c i) ^ ((Fintype.card n : ℝ)⁻¹) * (4 : ℝ) ^ (-R) ≤
      ∑ i, c i * (4 : ℝ) ^ (-b i) := by
  have hk : (0 : ℝ) < Fintype.card n := by exact_mod_cast hn
  have h4 : (0 : ℝ) < 4 := by norm_num
  have h := Real.geom_mean_le_arith_mean Finset.univ (fun _ => (1 : ℝ))
    (fun i => c i * (4 : ℝ) ^ (-b i)) (fun _ _ => zero_le_one) (by simpa using hk)
    (fun i _ => (mul_pos (hc i) (Real.rpow_pos_of_pos h4 _)).le)
  simp only [Real.rpow_one, one_mul, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
    mul_one] at h
  rw [Finset.prod_mul_distrib, ← Real.rpow_sum_of_pos h4] at h
  have hsum : ∑ i, -b i = -((Fintype.card n : ℝ) * R) := by
    rw [Finset.sum_neg_distrib, hb]
  rw [hsum, Real.mul_rpow (Finset.prod_nonneg (fun i _ => (hc i).le))
    (Real.rpow_nonneg h4.le _), ← Real.rpow_mul h4.le] at h
  have hexp : -((Fintype.card n : ℝ) * R) * (Fintype.card n : ℝ)⁻¹ = -R := by
    field_simp
  rw [hexp, le_div_iff₀ hk] at h
  linarith

/-- Diagonal products of the transformed covariance and transformed metric dominate
`det Σ · det M`, for every invertible transform. -/
theorem prod_diag_ge_det {Sig M A Ainv : Matrix n n ℝ} (hS : Sig.PosDef) (hM : M.PosDef)
    (hA : A * Ainv = 1) :
    Sig.det * M.det ≤ ∏ i, (Ainvᵀ * M * Ainv) i i * (A * Sig * Aᵀ) i i := by
  have hvec : Function.Injective A.vecMul := by
    intro x y h
    have := congr_arg (fun v => v ᵥ* Ainv) h
    simpa [vecMul_vecMul, hA] using this
  have hmul : Function.Injective Ainv.mulVec := by
    intro x y h
    have := congr_arg (fun v => A *ᵥ v) h
    simpa [mulVec_mulVec, hA] using this
  have hS' : (A * Sig * Aᵀ).PosDef := by
    simpa [conjTranspose_eq_transpose_of_trivial] using hS.mul_mul_conjTranspose_same hvec
  have hM' : (Ainvᵀ * M * Ainv).PosDef := by
    simpa [conjTranspose_eq_transpose_of_trivial] using hM.conjTranspose_mul_mul_same hmul
  have hdetA : A.det * Ainv.det = 1 := by rw [← det_mul, hA, det_one]
  have e1 : (A * Sig * Aᵀ).det = A.det ^ 2 * Sig.det := by
    rw [det_mul, det_mul, det_transpose]; ring
  have e2 : (Ainvᵀ * M * Ainv).det = Ainv.det ^ 2 * M.det := by
    rw [det_mul, det_mul, det_transpose]; ring
  have hprod : (Ainvᵀ * M * Ainv).det * (A * Sig * Aᵀ).det = Sig.det * M.det := by
    rw [e1, e2]
    calc Ainv.det ^ 2 * M.det * (A.det ^ 2 * Sig.det)
        = (A.det * Ainv.det) ^ 2 * (Sig.det * M.det) := by ring
      _ = Sig.det * M.det := by rw [hdetA]; ring
  rw [Finset.prod_mul_distrib, ← hprod]
  exact mul_le_mul (hadamard_det_le_prod_diag hM') (hadamard_det_le_prod_diag hS')
    (hS'.det_pos).le (Finset.prod_nonneg (fun i _ => (hM'.diag_pos).le))

/-- **Metric-aware transform coding lower bound**: for every invertible transform `A` and every
rate split with `Σ bᵢ = n R`, the task distortion is at least `n (det Σ · det M)^{1/n} 4^{-R}`. -/
theorem metric_transform_coding_lower_bound {Sig M A Ainv : Matrix n n ℝ}
    (hS : Sig.PosDef) (hM : M.PosDef) (hA : A * Ainv = 1) (b : n → ℝ) (R : ℝ)
    (hb : ∑ i, b i = Fintype.card n * R) (hn : 0 < Fintype.card n) :
    (Fintype.card n : ℝ) * (Sig.det * M.det) ^ ((Fintype.card n : ℝ)⁻¹) * (4 : ℝ) ^ (-R) ≤
      ∑ i, (Ainvᵀ * M * Ainv) i i * (A * Sig * Aᵀ) i i * (4 : ℝ) ^ (-b i) := by
  have hvec : Function.Injective A.vecMul := by
    intro x y h
    have := congr_arg (fun v => v ᵥ* Ainv) h
    simpa [vecMul_vecMul, hA] using this
  have hmul : Function.Injective Ainv.mulVec := by
    intro x y h
    have := congr_arg (fun v => A *ᵥ v) h
    simpa [mulVec_mulVec, hA] using this
  have hS' : (A * Sig * Aᵀ).PosDef := by
    simpa [conjTranspose_eq_transpose_of_trivial] using hS.mul_mul_conjTranspose_same hvec
  have hM' : (Ainvᵀ * M * Ainv).PosDef := by
    simpa [conjTranspose_eq_transpose_of_trivial] using hM.conjTranspose_mul_mul_same hmul
  have hc : ∀ i, 0 < (Ainvᵀ * M * Ainv) i i * (A * Sig * Aᵀ) i i :=
    fun i => mul_pos hM'.diag_pos hS'.diag_pos
  have hlow := allocation_lower_bound _ hc b R hb hn
  have hk : (0 : ℝ) < Fintype.card n := by exact_mod_cast hn
  have hmono : (Sig.det * M.det) ^ ((Fintype.card n : ℝ)⁻¹) ≤
      (∏ i, (Ainvᵀ * M * Ainv) i i * (A * Sig * Aᵀ) i i) ^ ((Fintype.card n : ℝ)⁻¹) :=
    Real.rpow_le_rpow (mul_pos hS.det_pos hM.det_pos).le (prod_diag_ge_det hS hM hA)
      (inv_nonneg.mpr hk.le)
  have h4 : (0 : ℝ) < (4 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) _
  calc (Fintype.card n : ℝ) * (Sig.det * M.det) ^ ((Fintype.card n : ℝ)⁻¹) * (4 : ℝ) ^ (-R)
      ≤ (Fintype.card n : ℝ) * (∏ i, (Ainvᵀ * M * Ainv) i i * (A * Sig * Aᵀ) i i) ^
          ((Fintype.card n : ℝ)⁻¹) * (4 : ℝ) ^ (-R) := by gcongr
    _ ≤ _ := hlow

/-- **Achievability (algebra)**: with `M = L Lᵀ` (`Linv * L = 1`) and an orthogonal `V`
diagonalizing `Lᵀ Σ L`, the transform `A = Vᵀ Lᵀ` with inverse `A⁻¹ = Linvᵀ V` makes the
transformed covariance diagonal and the transformed metric the identity. -/
theorem metric_whitening_transform {Sig M L Linv V : Matrix n n ℝ} (lam : n → ℝ)
    (hML : M = L * Lᵀ) (hL : Linv * L = 1) (hV : Vᵀ * V = 1)
    (hdiag : Vᵀ * (Lᵀ * Sig * L) * V = diagonal lam) :
    (Vᵀ * Lᵀ) * (Linvᵀ * V) = 1 ∧
    (Vᵀ * Lᵀ) * Sig * (Vᵀ * Lᵀ)ᵀ = diagonal lam ∧
    (Linvᵀ * V)ᵀ * M * (Linvᵀ * V) = 1 := by
  have hLt : Lᵀ * Linvᵀ = 1 := by rw [← transpose_mul, hL, transpose_one]
  refine ⟨?_, ?_, ?_⟩
  · calc (Vᵀ * Lᵀ) * (Linvᵀ * V) = Vᵀ * (Lᵀ * Linvᵀ) * V := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hLt, Matrix.mul_one, hV]
  · rw [← hdiag, transpose_mul, transpose_transpose, transpose_transpose]
    simp only [Matrix.mul_assoc]
  · rw [hML, transpose_mul, transpose_transpose]
    calc Vᵀ * Linv * (L * Lᵀ) * (Linvᵀ * V)
        = Vᵀ * (Linv * L) * (Lᵀ * Linvᵀ) * V := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hL, hLt, Matrix.mul_one, Matrix.mul_one, hV]

/-- **Achievability (tightness)**: for the metric-whitening transform the diagonal product equals
`det Σ · det M`, so the lower bound of `metric_transform_coding_lower_bound` is attained (with the
classical equal-distortion rate split). -/
theorem metric_whitening_attains {Sig M L Linv V : Matrix n n ℝ} (lam : n → ℝ)
    (hML : M = L * Lᵀ) (hL : Linv * L = 1) (hV : Vᵀ * V = 1)
    (hdiag : Vᵀ * (Lᵀ * Sig * L) * V = diagonal lam) :
    ∏ i, ((Linvᵀ * V)ᵀ * M * (Linvᵀ * V)) i i * ((Vᵀ * Lᵀ) * Sig * (Vᵀ * Lᵀ)ᵀ) i i =
      Sig.det * M.det := by
  obtain ⟨-, h2, h3⟩ := metric_whitening_transform lam hML hL hV hdiag
  rw [h2, h3]
  simp only [one_apply_eq, diagonal_apply_eq, one_mul]
  have hVdet : V.det ^ 2 = 1 := by
    have := congr_arg det hV
    rw [det_mul, det_transpose, det_one] at this
    nlinarith [this]
  have hdl : (diagonal lam).det = L.det ^ 2 * Sig.det := by
    rw [← hdiag, det_mul, det_mul, det_transpose, det_mul, det_mul, det_transpose]
    calc V.det * (L.det * Sig.det * L.det) * V.det
        = V.det ^ 2 * (L.det ^ 2 * Sig.det) := by ring
      _ = L.det ^ 2 * Sig.det := by rw [hVdet, one_mul]
  have hMdet : M.det = L.det ^ 2 := by rw [hML, det_mul, det_transpose]; ring
  rw [← det_diagonal, hdl, hMdet]; ring

/-- Spectral-flatness (isotropy) factor `K(P) = (tr P / n) / (det P)^{1/n}`. -/
noncomputable def isotropyFactor (P : Matrix n n ℝ) : ℝ :=
  (P.trace / Fintype.card n) / P.det ^ ((Fintype.card n : ℝ)⁻¹)

/-- `K(P) ≥ 1` for positive definite `P`, with the AM-GM inequality on eigenvalues. -/
theorem isotropy_factor_ge_one {P : Matrix n n ℝ} (hP : P.PosDef) (hn : 0 < Fintype.card n) :
    1 ≤ isotropyFactor P := by
  have hH := hP.1
  have hk : (0 : ℝ) < Fintype.card n := by exact_mod_cast hn
  have hdet : P.det = ∏ i, hH.eigenvalues i := by simpa using hH.det_eq_prod_eigenvalues
  have htr : P.trace = ∑ i, hH.eigenvalues i := by simpa using hH.trace_eq_sum_eigenvalues
  have hev : ∀ i, 0 < hH.eigenvalues i := fun i => hP.eigenvalues_pos i
  have hamgm := prod_le_mean_pow _ hev
  rw [← hdet, ← htr] at hamgm
  have hdpos : 0 < P.det := hP.det_pos
  have hmean : 0 ≤ P.trace / Fintype.card n := by
    rw [htr]; exact div_nonneg (Finset.sum_nonneg (fun i _ => (hev i).le)) hk.le
  have hroot : P.det ^ ((Fintype.card n : ℝ)⁻¹) ≤ P.trace / Fintype.card n := by
    have := Real.rpow_le_rpow hdpos.le hamgm (inv_nonneg.mpr hk.le)
    rwa [Real.pow_rpow_inv_natCast hmean hn.ne'] at this
  unfold isotropyFactor
  rw [le_div_iff₀ (Real.rpow_pos_of_pos hdpos _), one_mul]
  exact hroot

/-- **Gain factorization**: an equal-rate transform whose transformed covariance and metric have
flat diagonals (`tr Σ / n`, `tr M / n`; e.g. a random rotation) has distortion
`n (tr Σ / n)(tr M / n) 4^{-R}`, and its ratio to the optimum `n (det Σ det M)^{1/n} 4^{-R}` is
exactly `K(Σ) · K(M)`. -/
theorem gain_factorization {Sig M : Matrix n n ℝ} (hS : Sig.PosDef) (hM : M.PosDef)
    (hn : 0 < Fintype.card n) (R : ℝ) :
    ((Fintype.card n : ℝ) * ((Sig.trace / Fintype.card n) * (M.trace / Fintype.card n)) *
        (4 : ℝ) ^ (-R)) /
      ((Fintype.card n : ℝ) * (Sig.det * M.det) ^ ((Fintype.card n : ℝ)⁻¹) * (4 : ℝ) ^ (-R)) =
      isotropyFactor Sig * isotropyFactor M := by
  have hk : (0 : ℝ) < Fintype.card n := by exact_mod_cast hn
  have h4 : (0 : ℝ) < (4 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) _
  have hSd := Real.rpow_pos_of_pos hS.det_pos ((Fintype.card n : ℝ)⁻¹)
  have hMd := Real.rpow_pos_of_pos hM.det_pos ((Fintype.card n : ℝ)⁻¹)
  unfold isotropyFactor
  rw [Real.mul_rpow hS.det_pos.le hM.det_pos.le]
  field_simp

private lemma det_orthogonal_conj {Sig : Matrix n n ℝ} {A : Matrix n n ℝ}
    (hA : Aᵀ * A = 1) : (A * Sig * Aᵀ).det = Sig.det := by
  have hdetA : A.det * A.det = 1 := by
    have h := congrArg Matrix.det hA
    simpa [Matrix.det_mul, Matrix.det_transpose] using h
  rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose]
  calc A.det * Sig.det * A.det = (A.det * A.det) * Sig.det := by ring
    _ = Sig.det := by rw [hdetA, one_mul]

/-- **Transform Diag-Ge-Det Bound (Hadamard defect of any orthogonal transform)**:
for every orthogonal `A`, the geometric mean of the transformed diagonal
`A Σ Aᵀ` is at least the determinant root `(det Σ)^{1/n}` — the KLT/whitening
floor. Equality holds if `A Σ Aᵀ` is diagonal (next theorem). For Haar on
token blocks this ratio is the measured defect (median 1.012 at block 4,
1.048 at block 16 on Qwen3 KV), so Haar is within a few percent of the linear
transform optimum while needing no estimated basis. -/
theorem transform_diag_ge_det_root {Sig : Matrix n n ℝ} (hS : Sig.PosDef)
    {A : Matrix n n ℝ} (hA : Aᵀ * A = 1) :
    Sig.det ^ ((Fintype.card n : ℝ)⁻¹)
      ≤ (∏ i, (A * Sig * Aᵀ) i i) ^ ((Fintype.card n : ℝ)⁻¹) := by
  have hAA : A * Aᵀ = 1 := mul_eq_one_comm.mp hA
  have hinj : Function.Injective A.vecMul := by
    intro x y h
    have h2 := congrArg (fun v => v ᵥ* Aᵀ) h
    simp only [Matrix.vecMul_vecMul, hAA, Matrix.vecMul_one] at h2
    exact h2
  have hP2 : (A * Sig * Aᵀ).PosDef := by
    have hconj : Aᴴ = Aᵀ := by
      ext i j
      simp [Matrix.conjTranspose]
    rw [← hconj]
    exact hS.mul_mul_conjTranspose_same hinj
  have hHad := hadamard_det_le_prod_diag hP2
  rw [det_orthogonal_conj hA] at hHad
  exact Real.rpow_le_rpow hS.det_pos.le hHad
    (inv_nonneg.mpr (Nat.cast_nonneg _))

/-- **Diagonalised Transform Attains the Floor**: if the orthogonal transform
diagonalises `Σ` (as KLT/whitening does, cf. `metric_whitening_attains`), the
diagonal geometric mean equals the determinant root exactly. -/
theorem transform_diag_eq_det_root_of_diagonal {Sig : Matrix n n ℝ}
    {A : Matrix n n ℝ} (hA : Aᵀ * A = 1)
    (hdiag : A * Sig * Aᵀ = Matrix.diagonal (fun i => (A * Sig * Aᵀ) i i)) :
    (∏ i, (A * Sig * Aᵀ) i i) ^ ((Fintype.card n : ℝ)⁻¹)
      = Sig.det ^ ((Fintype.card n : ℝ)⁻¹) := by
  have hdet : (∏ i, (A * Sig * Aᵀ) i i) = Sig.det := by
    rw [← det_orthogonal_conj hA, hdiag, Matrix.det_diagonal]
    apply Finset.prod_congr rfl
    intro i _
    rw [Matrix.diagonal_apply_eq]
  rw [hdet]

/-- **Pareto Wall Gauge Invariance (removing the transform from the problem)**:
the wall `n (det Σ · det M)^{1/n} 4^{-R}` is unchanged by simultaneously
conjugating both factors with any orthogonal transform. The wall depends on
the spectrum only through determinants; the transform is gauge freedom. -/
theorem pareto_wall_orthogonal_invariant {Sig M : Matrix n n ℝ}
    {A : Matrix n n ℝ} (hA : Aᵀ * A = 1) (R : ℝ) :
    (Fintype.card n : ℝ)
        * ((A * Sig * Aᵀ).det * (A * M * Aᵀ).det) ^ ((Fintype.card n : ℝ)⁻¹)
        * (4 : ℝ) ^ (-R)
      = (Fintype.card n : ℝ) * (Sig.det * M.det) ^ ((Fintype.card n : ℝ)⁻¹)
        * (4 : ℝ) ^ (-R) := by
  rw [det_orthogonal_conj hA, det_orthogonal_conj hA]

/-- **Scalar-Class Defect Factorisation**: scalar (separable) coding under
transform `A` attains `n (∏ c_i)^{1/n} 4^{-R}` with
`c_i = (A⁻ᵀ M A⁻¹)_{ii} (A Σ Aᵀ)_{ii}`, and this exceeds the wall by exactly
the Hadamard defect `(∏ c_i)^{1/n} / (det Σ det M)^{1/n} ≥ 1`. For a
rotation-invariant vector quantiser the wall itself is the distortion (up to
shaping/packing factors independent of `A` by gauge invariance above), so the
transform defect is a scalar-class-only factor. Equality in the defect holds
when both transformed matrices are diagonal (e.g. whitening). -/
theorem scalar_allocation_attains_diagGM {Sig M A Ainv : Matrix n n ℝ}
    (hS : Sig.PosDef) (hM : M.PosDef) (hA : A * Ainv = 1) (R : ℝ)
    (hn : 0 < Fintype.card n) :
    ∃ b : n → ℝ, (∑ i, b i) = (Fintype.card n : ℝ) * R ∧
      (∑ i, (Ainvᵀ * M * Ainv) i i * (A * Sig * Aᵀ) i i * (4 : ℝ) ^ (-b i))
        = (Fintype.card n : ℝ)
          * (∏ i, (Ainvᵀ * M * Ainv) i i * (A * Sig * Aᵀ) i i)
            ^ ((Fintype.card n : ℝ)⁻¹) * (4 : ℝ) ^ (-R)
      ∧ (Fintype.card n : ℝ) * (Sig.det * M.det) ^ ((Fintype.card n : ℝ)⁻¹)
          * (4 : ℝ) ^ (-R)
        ≤ (Fintype.card n : ℝ)
          * (∏ i, (Ainvᵀ * M * Ainv) i i * (A * Sig * Aᵀ) i i)
            ^ ((Fintype.card n : ℝ)⁻¹) * (4 : ℝ) ^ (-R) := by
  classical
  have hk : (0 : ℝ) < Fintype.card n := by exact_mod_cast hn
  have hvec : Function.Injective A.vecMul := by
    intro x y h
    have := congr_arg (fun v => v ᵥ* Ainv) h
    simpa [vecMul_vecMul, hA] using this
  have hmul : Function.Injective Ainv.mulVec := by
    intro x y h
    have := congr_arg (fun v => A *ᵥ v) h
    simpa [mulVec_mulVec, hA] using this
  have hS' : (A * Sig * Aᵀ).PosDef := by
    simpa [conjTranspose_eq_transpose_of_trivial] using hS.mul_mul_conjTranspose_same hvec
  have hM' : (Ainvᵀ * M * Ainv).PosDef := by
    simpa [conjTranspose_eq_transpose_of_trivial] using hM.conjTranspose_mul_mul_same hmul
  set c : n → ℝ := fun i => (Ainvᵀ * M * Ainv) i i * (A * Sig * Aᵀ) i i with hc_def
  have hc : ∀ i, 0 < c i := fun i => mul_pos hM'.diag_pos hS'.diag_pos
  set G : ℝ := ((∏ i, c i) ^ ((Fintype.card n : ℝ)⁻¹)) with hG_def
  have hG : 0 < G :=
    Real.rpow_pos_of_pos (Finset.prod_pos (fun i _ => hc i)) _
  have hGn : G ^ Fintype.card n = ∏ i, c i := by
    rw [hG_def, Real.rpow_inv_natCast_pow (Finset.prod_nonneg (fun i _ => (hc i).le)) hn.ne']
  have h4half : ∀ x : ℝ, 0 < x → (4 : ℝ) ^ ((1 / 2 : ℝ) * Real.logb 2 x) = x := by
    intro x hx
    have h4eq : (4 : ℝ) = ((2 : ℝ) ^ (2 : ℝ)) := by norm_num
    rw [h4eq, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
    have he : (2 : ℝ) * ((1 / 2 : ℝ) * Real.logb 2 x) = Real.logb 2 x := by ring
    rw [he, Real.rpow_logb (by norm_num) (by norm_num) hx]
  refine ⟨fun i => R + (1 / 2 : ℝ) * Real.logb 2 (c i / G), ?_, ?_, ?_⟩
  · have hsum : (∑ i, Real.logb 2 (c i / G)) = 0 := by
      have hprod : (∏ i, c i / G) = 1 := by
        rw [Finset.prod_div_distrib, Finset.prod_const, Finset.card_univ, ← hGn]
        exact div_self (pow_ne_zero _ hG.ne')
      have hlp : Real.logb 2 (∏ i, c i / G) = ∑ i, Real.logb 2 (c i / G) :=
        Real.logb_prod Finset.univ (fun i => c i / G)
          (fun i _ => (div_pos (hc i) hG).ne')
      rw [hprod, Real.logb_one] at hlp
      exact hlp.symm
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      ← Finset.mul_sum, hsum, mul_zero, add_zero]
  · have hterm : ∀ i, c i * (4 : ℝ) ^ (-(R + (1 / 2 : ℝ) * Real.logb 2 (c i / G)))
        = G * (4 : ℝ) ^ (-R) := by
      intro i
      have hx : (0 : ℝ) < c i / G := div_pos (hc i) hG
      have hinv : c i * (c i / G)⁻¹ = G := by
        field_simp [(hc i).ne', hG.ne']
      calc c i * (4 : ℝ) ^ (-(R + (1 / 2 : ℝ) * Real.logb 2 (c i / G)))
          = (c i * (c i / G)⁻¹) * (4 : ℝ) ^ (-R) := by
            rw [show -(R + (1 / 2 : ℝ) * Real.logb 2 (c i / G))
                = -R + (-((1 / 2 : ℝ) * Real.logb 2 (c i / G))) by ring,
              Real.rpow_add (by norm_num : (0 : ℝ) < 4),
              Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4)
                ((1 / 2 : ℝ) * Real.logb 2 (c i / G)), h4half _ hx]
            ring
        _ = G * (4 : ℝ) ^ (-R) := by rw [hinv]
    show (∑ i, c i * (4 : ℝ) ^ (-(R + (1 / 2 : ℝ) * Real.logb 2 (c i / G))))
      = (Fintype.card n : ℝ) * (∏ i, c i) ^ ((Fintype.card n : ℝ)⁻¹) * (4 : ℝ) ^ (-R)
    rw [Finset.sum_congr rfl (fun i _ => hterm i), Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul, hG_def]
    ring
  · have hrpow : (Sig.det * M.det) ^ ((Fintype.card n : ℝ)⁻¹)
        ≤ (∏ i, c i) ^ ((Fintype.card n : ℝ)⁻¹) :=
      Real.rpow_le_rpow (mul_pos hS.det_pos hM.det_pos).le
        (prod_diag_ge_det hS hM hA) (inv_nonneg.mpr hk.le)
    have h4nn : (0 : ℝ) ≤ (4 : ℝ) ^ (-R) := Real.rpow_nonneg (by norm_num) _
    calc (Fintype.card n : ℝ) * (Sig.det * M.det) ^ ((Fintype.card n : ℝ)⁻¹)
          * (4 : ℝ) ^ (-R)
        ≤ (Fintype.card n : ℝ) * (∏ i, c i) ^ ((Fintype.card n : ℝ)⁻¹)
          * (4 : ℝ) ^ (-R) := by
          apply mul_le_mul_of_nonneg_right _ h4nn
          exact mul_le_mul_of_nonneg_left hrpow hk.le
      _ = (Fintype.card n : ℝ)
          * (∏ i, (Ainvᵀ * M * Ainv) i i * (A * Sig * Aᵀ) i i)
            ^ ((Fintype.card n : ℝ)⁻¹) * (4 : ℝ) ^ (-R) := rfl

omit [DecidableEq n] in
/-- Equal-rate baseline with flat diagonals: the distortion sum evaluates to
`n (tr Σ / n)(tr M / n) 4^{-R}`. -/
theorem flat_baseline_distortion (s w : n → ℝ) (ts tw R : ℝ)
    (hs : ∀ i, s i = ts) (hw : ∀ i, w i = tw) :
    ∑ i, w i * s i * (4 : ℝ) ^ (-R) = (Fintype.card n : ℝ) * (ts * tw) * (4 : ℝ) ^ (-R) := by
  simp only [hs, hw, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; ring

/-- **Metric-blind penalty**: if an orthogonal `U` diagonalizes `Σ` (KLT), the diagonal product
equals `det Σ · ∏ (Uᵀ M U)ᵢᵢ ≥ det Σ · det M`; the loss versus the metric-aware transform is the
Hadamard ratio `∏ (Uᵀ M U)ᵢᵢ / det M ≥ 1`, which vanishes iff `Uᵀ M U` is diagonal. -/
theorem metric_blind_penalty {Sig M U : Matrix n n ℝ} (lam : n → ℝ) (hS : Sig.PosDef) (hM : M.PosDef)
    (hU : Uᵀ * U = 1) (hdiag : Uᵀ * Sig * U = diagonal lam) :
    ∏ i, (Uᵀ * M * U) i i * lam i = Sig.det * ∏ i, (Uᵀ * M * U) i i ∧
    Sig.det * M.det ≤ Sig.det * ∏ i, (Uᵀ * M * U) i i ∧
    M.det ≤ ∏ i, (Uᵀ * M * U) i i := by
  have hUdet : U.det ^ 2 = 1 := by
    have := congr_arg det hU
    rw [det_mul, det_transpose, det_one] at this
    nlinarith [this]
  have hlam : ∏ i, lam i = Sig.det := by
    rw [← det_diagonal, ← hdiag, det_mul, det_mul, det_transpose]
    calc U.det * Sig.det * U.det = U.det ^ 2 * Sig.det := by ring
      _ = Sig.det := by rw [hUdet, one_mul]
  have hUinj : Function.Injective U.mulVec := by
    intro x y h
    have := congr_arg (fun v => Uᵀ *ᵥ v) h
    simpa [mulVec_mulVec, hU] using this
  have hM' : (Uᵀ * M * U).PosDef := by
    simpa [conjTranspose_eq_transpose_of_trivial] using hM.conjTranspose_mul_mul_same hUinj
  have hdetM' : (Uᵀ * M * U).det = M.det := by
    rw [det_mul, det_mul, det_transpose]
    calc U.det * M.det * U.det = U.det ^ 2 * M.det := by ring
      _ = M.det := by rw [hUdet, one_mul]
  have hhad : M.det ≤ ∏ i, (Uᵀ * M * U) i i := by
    rw [← hdetM']; exact hadamard_det_le_prod_diag hM'
  refine ⟨?_, ?_, hhad⟩
  · rw [Finset.prod_mul_distrib, hlam]; ring
  · exact mul_le_mul_of_nonneg_left hhad hS.det_pos.le



/-! ### Band-Isotropic Metric Water-Filling & Second-Order Softmax Attention KL Metric -/

/-- **Between-Band × Within-Band Spectral Isotropy Factorization & Optimal Band Allocation**:
Partition `B * m` positive eigenvalues `lam : Fin B → Fin m → ℝ` into `B > 0` bands of width
`m > 0`. Let:
  - `μ_b = (∑_j lam b j) / m` (within-band arithmetic mean, equalized by intra-band RHT),
  - `G_b = (∏_j lam b j)^{1/m}` (within-band geometric mean),
  - `μ_all = (∑_b μ_b) / B` (global arithmetic mean, flat full-head RHT),
  - `G_all = (∏_b G_b)^{1/B}` (global geometric mean, unconstrained KLT/whitening limit),
  - `G_band = (∏_b μ_b)^{1/B}` (between-band geometric mean).
Then:
  1. Exact factorization: `μ_all / G_all = (μ_all / G_band) * ∏_b (μ_b / G_b)^{1/B}`.
  2. Both factors are `≥ 1`: `1 ≤ μ_all / G_band` (`K_between`) and `1 ≤ ∏_b (μ_b / G_b)^{1/B}` (`K_within`).
  3. Optimal band-isotropic rate allocation `R_b* = R + (1/2) log₂(μ_b / G_band)` satisfies the
     global rate budget `∑_b R_b* = B * R`, attains distortion `(B * m) * G_band * 4^{-R}`,
     strictly dominates full-head flat RHT by `K_between`, and is globally minimal over all
     band-uniform rate allocations `{R_b}` with `∑_b R_b = B * R`. -/
theorem band_isotropic_factorization {B m : ℕ} (hB : 0 < B) (hm : 0 < m)
    (lam : Fin B → Fin m → ℝ) (hlam : ∀ b j, 0 < lam b j) (R : ℝ) :
    let μ_b : Fin B → ℝ := fun b => (∑ j : Fin m, lam b j) / (m : ℝ)
    let G_b : Fin B → ℝ := fun b => (∏ j : Fin m, lam b j) ^ ((m : ℝ)⁻¹)
    let μ_all : ℝ := (∑ b : Fin B, μ_b b) / (B : ℝ)
    let G_all : ℝ := (∏ b : Fin B, G_b b) ^ ((B : ℝ)⁻¹)
    let G_band : ℝ := (∏ b : Fin B, μ_b b) ^ ((B : ℝ)⁻¹)
    let R_star : Fin B → ℝ := fun b => R + (1 / 2 : ℝ) * Real.logb 2 (μ_b b / G_band)
    -- (1) Exact factorization K_total = K_between * K_within
    (μ_all / G_all = (μ_all / G_band) * (∏ b : Fin B, (μ_b b / G_b b) ^ ((B : ℝ)⁻¹))) ∧
    -- (2) Both K_between ≥ 1 and K_within ≥ 1
    (1 ≤ μ_all / G_band) ∧
    (1 ≤ ∏ b : Fin B, (μ_b b / G_b b) ^ ((B : ℝ)⁻¹)) ∧
    -- (3) Rate conservation & attained band-isotropic distortion
    (∑ b : Fin B, R_star b = (B : ℝ) * R) ∧
    ((∑ b : Fin B, (m : ℝ) * μ_b b * (4 : ℝ) ^ (-R_star b)) = (B : ℝ) * (m : ℝ) * G_band * (4 : ℝ) ^ (-R)) ∧
    -- (4) Global optimality over all feasible band-uniform rate allocations
    (∀ R_b : Fin B → ℝ, (∑ b : Fin B, R_b b = (B : ℝ) * R) →
      (B : ℝ) * (m : ℝ) * G_band * (4 : ℝ) ^ (-R) ≤ ∑ b : Fin B, (m : ℝ) * μ_b b * (4 : ℝ) ^ (-R_b b)) := by
  intro μ_b G_b μ_all G_all G_band R_star
  have hB_pos : (0 : ℝ) < (B : ℝ) := by exact_mod_cast hB
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have h2ne1 : (2 : ℝ) ≠ 1 := by norm_num
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have hμb_pos : ∀ b, 0 < μ_b b := fun b =>
    div_pos (Finset.sum_pos (fun j _ => hlam b j) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hm⟩⟩)) hm_pos
  have hGb_pos : ∀ b, 0 < G_b b := fun b =>
    Real.rpow_pos_of_pos (Finset.prod_pos (fun j _ => hlam b j)) _
  have hμall_pos : 0 < μ_all :=
    div_pos (Finset.sum_pos (fun b _ => hμb_pos b) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hB⟩⟩)) hB_pos
  have hGall_pos : 0 < G_all :=
    Real.rpow_pos_of_pos (Finset.prod_pos (fun b _ => hGb_pos b)) _
  have hGband_pos : 0 < G_band :=
    Real.rpow_pos_of_pos (Finset.prod_pos (fun b _ => hμb_pos b)) _

  have hwithin_ge : ∀ b : Fin B, G_b b ≤ μ_b b := by
    intro b
    have ham := prod_le_mean_pow (lam b) (fun j => hlam b j)
    simp only [Fintype.card_fin] at ham
    have hprod_pos : 0 < ∏ j : Fin m, lam b j := Finset.prod_pos (fun j _ => hlam b j)
    have hpow := Real.rpow_le_rpow hprod_pos.le ham (inv_nonneg.mpr hm_pos.le)
    rwa [Real.pow_rpow_inv_natCast (hμb_pos b).le hm.ne'] at hpow
  have hbetween_ge : G_band ≤ μ_all := by
    have ham := prod_le_mean_pow μ_b (fun b => hμb_pos b)
    simp only [Fintype.card_fin] at ham
    have hprod_pos : 0 < ∏ b : Fin B, μ_b b := Finset.prod_pos (fun b _ => hμb_pos b)
    have hpow := Real.rpow_le_rpow hprod_pos.le ham (inv_nonneg.mpr hB_pos.le)
    rwa [Real.pow_rpow_inv_natCast hμall_pos.le hB.ne'] at hpow
  have hKwithin_eq : ∏ b : Fin B, (μ_b b / G_b b) ^ ((B : ℝ)⁻¹) = G_band / G_all := by
    have hstep1 : (∏ b : Fin B, (μ_b b / G_b b)) ^ ((B : ℝ)⁻¹) =
        ∏ b : Fin B, (μ_b b / G_b b) ^ ((B : ℝ)⁻¹) :=
      prod_rpow_eq Finset.univ (fun b => μ_b b / G_b b) ((B : ℝ)⁻¹)
        (fun b _ => (div_pos (hμb_pos b) (hGb_pos b)).le)
    rw [← hstep1, Finset.prod_div_distrib]
    dsimp only [G_band, G_all]
    exact Real.div_rpow (Finset.prod_nonneg (fun b _ => (hμb_pos b).le))
                        (Finset.prod_nonneg (fun b _ => (hGb_pos b).le)) _
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- (1) Exact factorization
    rw [hKwithin_eq]
    have hGband_ne : G_band ≠ 0 := hGband_pos.ne'
    have hGall_ne : G_all ≠ 0 := hGall_pos.ne'
    field_simp
  · -- (2a) K_between ≥ 1
    exact (one_le_div hGband_pos).mpr hbetween_ge
  · -- (2b) K_within ≥ 1
    rw [hKwithin_eq]
    have hprod_le : ∏ b : Fin B, G_b b ≤ ∏ b : Fin B, μ_b b := by
      have hgen : ∀ s : Finset (Fin B), ∏ b ∈ s, G_b b ≤ ∏ b ∈ s, μ_b b := by
        intro s; classical
        induction s using Finset.induction_on with
        | empty => simp
        | @insert a s ha ih =>
          rw [Finset.prod_insert ha, Finset.prod_insert ha]
          exact mul_le_mul (hwithin_ge a) ih (Finset.prod_nonneg (fun b _ => (hGb_pos b).le)) (hμb_pos a).le
      exact hgen Finset.univ
    have hG_le : G_all ≤ G_band :=
      Real.rpow_le_rpow (Finset.prod_nonneg (fun b _ => (hGb_pos b).le)) hprod_le (inv_nonneg.mpr hB_pos.le)
    exact (one_le_div hGall_pos).mpr hG_le
  · -- (3a) Rate conservation
    have hsum_log : ∑ b : Fin B, Real.logb 2 (μ_b b / G_band) = 0 := by
      have h1 : Real.logb 2 (∏ b : Fin B, (μ_b b / G_band)) = ∑ b : Fin B, Real.logb 2 (μ_b b / G_band) := by
        unfold Real.logb
        rw [Real.log_prod (fun b _ => (div_pos (hμb_pos b) hGband_pos).ne'), Finset.sum_div]
      rw [← h1]
      have hprod1 : ∏ b : Fin B, (μ_b b / G_band) = 1 := by
        rw [Finset.prod_div_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
        have hGB_pow : G_band ^ B = ∏ b : Fin B, μ_b b := by
          dsimp only [G_band]
          exact Real.rpow_inv_natCast_pow (Finset.prod_nonneg (fun b _ => (hμb_pos b).le)) hB.ne'
        rw [hGB_pow, div_self (Finset.prod_pos (fun b _ => hμb_pos b)).ne']
      rw [hprod1, Real.logb_one]
    dsimp only [R_star]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, hsum_log, mul_zero, add_zero,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  · -- (3b) Attained band-isotropic distortion
    have hterm : ∀ b : Fin B, (m : ℝ) * μ_b b * (4 : ℝ) ^ (-R_star b) = (m : ℝ) * G_band * (4 : ℝ) ^ (-R) := by
      intro b; dsimp only [R_star]
      have hexp : -(R + (1 / 2 : ℝ) * Real.logb 2 (μ_b b / G_band)) =
          -R + -((1 / 2 : ℝ) * Real.logb 2 (μ_b b / G_band)) := by ring
      have h4log : (4 : ℝ) ^ (-((1 / 2 : ℝ) * Real.logb 2 (μ_b b / G_band))) = G_band / μ_b b := by
        have h4eq : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
        rw [h4eq, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
        have he : (2 : ℝ) * -((1 / 2 : ℝ) * Real.logb 2 (μ_b b / G_band)) =
            -Real.logb 2 (μ_b b / G_band) := by ring
        rw [he, Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2),
            Real.rpow_logb h2pos h2ne1 (div_pos (hμb_pos b) hGband_pos), inv_div]
      rw [hexp, Real.rpow_add h4pos, h4log]
      have hμ_ne : μ_b b ≠ 0 := (hμb_pos b).ne'
      field_simp
    simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
  · -- (4) Global optimality over all feasible band-uniform allocations
    intro R_b hsum
    have hlb := allocation_lower_bound μ_b hμb_pos R_b R (by simpa [Fintype.card_fin] using hsum) (by simpa [Fintype.card_fin] using hB)
    simp only [Fintype.card_fin] at hlb
    have hmul := mul_le_mul_of_nonneg_left hlb hm_pos.le
    have hlhs : (m : ℝ) * ((B : ℝ) * G_band * (4 : ℝ) ^ (-R)) = (B : ℝ) * (m : ℝ) * G_band * (4 : ℝ) ^ (-R) := by ring
    have hrhs : (m : ℝ) * ∑ b : Fin B, μ_b b * (4 : ℝ) ^ (-R_b b) =
        ∑ b : Fin B, (m : ℝ) * μ_b b * (4 : ℝ) ^ (-R_b b) := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun b _ => by ring)
    linarith

/-- **Intra-Band Orthogonal Metric & Trace Invariance**:
Inside a whitened band where the task metric is `I_m` and the covariance is `S`, applying any
orthogonal intra-band rotation `Q` (`Qᵀ * Q = 1` and `Q * Qᵀ = 1`, e.g. 2-stage RHT inside a
band of width `m = 32` or `64`):
  1. Preserves the whitened task metric identically (`Q * 1 * Qᵀ = 1`), injecting zero metric distortion.
  2. Preserves the total band spectral energy identically (`tr(Q S Qᵀ) = tr S`). -/
theorem intra_band_orthogonal_metric_invariance {m : ℕ}
    (Q S : Matrix (Fin m) (Fin m) ℝ) (hQ : Q * Qᵀ = 1) (hQt : Qᵀ * Q = 1) :
    Q * (1 : Matrix (Fin m) (Fin m) ℝ) * Qᵀ = 1 ∧
    (Q * S * Qᵀ).trace = S.trace := by
  constructor
  · rw [Matrix.mul_one, hQ]
  · rw [Matrix.trace_mul_cycle, hQt, Matrix.one_mul]

/-- **Exact Second-Order Softmax Attention KL Quadratic Form & Token-Weighted Fisher Identity**:
For any attention probability distribution `p : Fin T → ℝ` (`p s ≥ 0`, `∑ s, p s = 1`) and any
Key score perturbation `δ : Fin T → ℝ` (with `δ s = ⟨q, e_s⟩ / √d`), let
  `f(t) = log (∑ s, p s * exp (t * δ s)) - t * (∑ s, p s * δ s)`
be the exact KL divergence `KL(p ‖ softmax(z + t δ))`. Then:
  1. **Exact Shift Invariance:** For every constant `c`, `f_{δ + c}(t) = f_δ(t)` (softmax gauge symmetry).
  2. **Zero-Value & Stationary Point:** `f(0) = 0` and `f'(0) = 0`.
  3. **Exact Second Derivative (Attention Variance):** `f''(0) = ∑ s, p s * δ s ^ 2 - (∑ s, p s * δ s) ^ 2`.
  4. **Exact Token-Decoupled Fisher Form & Sink Exemption:** The variance splits identically into
     diagonal attention-weight terms `∑ s, p s * (1 - p s) * δ s ^ 2` minus off-diagonal cross
     terms `∑ s, ∑ r ∈ univ.erase s, p s * p r * δ s * δ r`, and the sum of token weights across
     all keys equals the query collision weight `∑ s, p s * (1 - p s) = 1 - ∑ s, p s ^ 2`.
     Zeroing `δ s` on any exempt subset `S ⊆ Fin T` removes `∑ s ∈ S, p s * (1 - p s) * δ s ^ 2`
     from the diagonal quadratic form identically. -/
theorem softmax_kl_second_order_fisher {T : ℕ}
    (p δ : Fin T → ℝ) (hp : ∀ s, 0 ≤ p s) (hp_sum : ∑ s : Fin T, p s = 1) :
    let Z : ℝ → ℝ := fun t => ∑ s : Fin T, p s * Real.exp (t * δ s)
    let f : ℝ → ℝ := fun t => Real.log (Z t) - t * (∑ s : Fin T, p s * δ s)
    let f' : ℝ → ℝ := fun t =>
      (∑ s : Fin T, p s * δ s * Real.exp (t * δ s)) / Z t - (∑ s : Fin T, p s * δ s)
    let varP : ℝ := (∑ s : Fin T, p s * δ s ^ 2) - (∑ s : Fin T, p s * δ s) ^ 2
    -- (1) Exact shift invariance for every constant c and t
    (∀ c t : ℝ,
      Real.log (∑ s : Fin T, p s * Real.exp (t * (δ s + c))) - t * (∑ s : Fin T, p s * (δ s + c)) = f t) ∧
    -- (2) f(0) = 0, HasDerivAt f (f' t) t everywhere, f'(0) = 0, and HasDerivAt f' varP 0
    (f 0 = 0) ∧
    (∀ t : ℝ, HasDerivAt f (f' t) t) ∧
    (f' 0 = 0) ∧
    (HasDerivAt f' varP 0) ∧
    -- (3) Exact token-weighted Fisher diagonal + cross-term decomposition & query collision weight
    (varP = (∑ s : Fin T, p s * (1 - p s) * δ s ^ 2) -
            (∑ s : Fin T, ∑ r ∈ Finset.univ.erase s, p s * p r * δ s * δ r)) ∧
    ((∑ s : Fin T, p s * (1 - p s)) = 1 - ∑ s : Fin T, p s ^ 2) ∧
    -- (4) Exact saving from exempting any subset S of tokens (e.g. attention sinks)
    (∀ S : Finset (Fin T),
      (∑ s : Fin T, p s * (1 - p s) * (if s ∈ S then (0 : ℝ) else δ s) ^ 2) =
      (∑ s : Fin T, p s * (1 - p s) * δ s ^ 2) - (∑ s ∈ S, p s * (1 - p s) * δ s ^ 2)) := by
  intro Z f f' varP
  have hZ_pos : ∀ t : ℝ, 0 < Z t := by
    intro t; dsimp only [Z]
    have hmin_pos : 0 < ∑ s : Fin T, p s := by linarith
    obtain ⟨s0, -, hs0⟩ : ∃ s0 ∈ (Finset.univ : Finset (Fin T)), 0 < p s0 := by
      by_contra hall
      push Not at hall
      have hle0 : ∑ s : Fin T, p s ≤ 0 := Finset.sum_nonpos (fun s _ => hall s (Finset.mem_univ s))
      linarith
    exact Finset.sum_pos' (fun s _ => mul_nonneg (hp s) (Real.exp_pos _).le)
      ⟨s0, Finset.mem_univ s0, mul_pos hs0 (Real.exp_pos _)⟩
  have hZ0 : Z 0 = 1 := by
    dsimp only [Z]; simp [hp_sum]
  have hZ_deriv : ∀ t : ℝ, HasDerivAt Z (∑ s : Fin T, p s * δ s * Real.exp (t * δ s)) t := by
    intro t
    have hterm : ∀ s ∈ (Finset.univ : Finset (Fin T)),
        HasDerivAt (fun x => p s * Real.exp (x * δ s)) (p s * δ s * Real.exp (t * δ s)) t := by
      intro s _
      have h1 : HasDerivAt (fun x => x * δ s) (δ s) t := by
        simpa using (hasDerivAt_id t).mul_const (δ s)
      have h2 : HasDerivAt (fun x => Real.exp (x * δ s)) (Real.exp (t * δ s) * δ s) t := h1.exp
      have h3 := h2.const_mul (p s)
      convert h3 using 1; ring
    exact HasDerivAt.fun_sum hterm
  have hZ1_deriv : HasDerivAt (fun t => ∑ s : Fin T, p s * δ s * Real.exp (t * δ s))
      (∑ s : Fin T, p s * δ s ^ 2) 0 := by
    have hterm : ∀ s ∈ (Finset.univ : Finset (Fin T)),
        HasDerivAt (fun x => p s * δ s * Real.exp (x * δ s)) (p s * δ s ^ 2) 0 := by
      intro s _
      have h1 : HasDerivAt (fun x => x * δ s) (δ s) 0 := by
        simpa using (hasDerivAt_id (0 : ℝ)).mul_const (δ s)
      have h2 : HasDerivAt (fun x => Real.exp (x * δ s)) (Real.exp (0 * δ s) * δ s) 0 := h1.exp
      have h3 := h2.const_mul (p s * δ s)
      convert h3 using 1; simp; ring
    exact HasDerivAt.fun_sum hterm
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- (1) Shift invariance
    intro c t; dsimp only [f, Z]
    have h1 : ∑ s : Fin T, p s * Real.exp (t * (δ s + c)) =
        Real.exp (t * c) * ∑ s : Fin T, p s * Real.exp (t * δ s) := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun s _ => ?_)
      rw [mul_add, Real.exp_add]; ring
    have h2 : ∑ s : Fin T, p s * (δ s + c) = (∑ s : Fin T, p s * δ s) + c := by
      have ht : ∀ s : Fin T, p s * (δ s + c) = p s * δ s + p s * c := fun s => by ring
      simp_rw [ht, Finset.sum_add_distrib, ← Finset.sum_mul, hp_sum, one_mul]
    rw [h1, h2, Real.log_mul (Real.exp_pos _).ne' (hZ_pos t).ne', Real.log_exp]; ring
  · -- (2a) f(0) = 0
    dsimp only [f]; rw [hZ0, Real.log_one, zero_mul, sub_zero]
  · -- (2b) HasDerivAt f (f' t) t
    intro t
    have hlog : HasDerivAt (fun x => Real.log (Z x))
        ((∑ s : Fin T, p s * δ s * Real.exp (t * δ s)) / Z t) t :=
      (hZ_deriv t).log (hZ_pos t).ne'
    have hlin : HasDerivAt (fun x => x * ∑ s : Fin T, p s * δ s) (∑ s : Fin T, p s * δ s) t := by
      simpa using (hasDerivAt_id t).mul_const (∑ s : Fin T, p s * δ s)
    exact hlog.sub hlin
  · -- (2c) f'(0) = 0
    dsimp only [f']; rw [hZ0]; simp
  · -- (2d) HasDerivAt f' varP 0
    have hq := hZ1_deriv.div (hZ_deriv 0) (by rw [hZ0]; exact one_ne_zero)
    have hsub := hq.sub_const (∑ s : Fin T, p s * δ s)
    convert hsub using 1
    dsimp only [varP]; rw [hZ0]; simp; ring
  · -- (3a) Diagonal + off-diagonal Fisher decomposition
    dsimp only [varP]
    have hsq : (∑ s : Fin T, p s * δ s) ^ 2 =
        (∑ s : Fin T, p s ^ 2 * δ s ^ 2) +
        (∑ s : Fin T, ∑ r ∈ Finset.univ.erase s, p s * p r * δ s * δ r) := by
      rw [sq, Finset.sum_mul]
      have hrow : ∀ s : Fin T, (p s * δ s) * (∑ r : Fin T, p r * δ r) =
          p s ^ 2 * δ s ^ 2 + ∑ r ∈ Finset.univ.erase s, p s * p r * δ s * δ r := by
        intro s
        rw [Finset.mul_sum, ← Finset.add_sum_erase _ _ (Finset.mem_univ s)]
        congr 1
        · ring
        · refine Finset.sum_congr rfl (fun r _ => by ring)
      simp_rw [hrow, Finset.sum_add_distrib]
    have hdiag : (∑ s : Fin T, p s * (1 - p s) * δ s ^ 2) =
        (∑ s : Fin T, p s * δ s ^ 2) - (∑ s : Fin T, p s ^ 2 * δ s ^ 2) := by
      rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl (fun s _ => by ring)
    rw [hsq, hdiag]; ring
  · -- (3b) Query collision weight ∑ p_s (1 - p_s) = 1 - ∑ p_s^2
    have ht : ∀ s : Fin T, p s * (1 - p s) = p s - p s ^ 2 := fun s => by ring
    simp_rw [ht, Finset.sum_sub_distrib, hp_sum]
  · -- (4) Exact exempt-set (sink) reduction
    intro S
    have hsplit := Finset.sum_sdiff (Finset.subset_univ S)
      (f := fun s : Fin T => p s * (1 - p s) * δ s ^ 2)
    have hlhs : (∑ s : Fin T, p s * (1 - p s) * (if s ∈ S then (0 : ℝ) else δ s) ^ 2) =
        ∑ s ∈ Finset.univ \ S, p s * (1 - p s) * δ s ^ 2 := by
      rw [← Finset.sum_sdiff (Finset.subset_univ S)
            (f := fun s : Fin T => p s * (1 - p s) * (if s ∈ S then (0 : ℝ) else δ s) ^ 2)]
      have hzero : ∑ s ∈ S, p s * (1 - p s) * (if s ∈ S then (0 : ℝ) else δ s) ^ 2 = 0 :=
        Finset.sum_eq_zero (fun s hs => by simp [hs])
      have hkeep : ∑ s ∈ Finset.univ \ S, p s * (1 - p s) * (if s ∈ S then (0 : ℝ) else δ s) ^ 2 =
          ∑ s ∈ Finset.univ \ S, p s * (1 - p s) * δ s ^ 2 :=
        Finset.sum_congr rfl (fun s hs => by simp [(Finset.mem_sdiff.mp hs).2])
      rw [hzero, add_zero, hkeep]
    rw [hlhs]; linarith

/-! ### Discrete updates under a diagonal quadratic loss model -/

/-- The model cost of any candidate update is its weighted squared distance
    from the continuous step, minus a path-independent improvement budget. -/
theorem update_energy_identity {ι : Type*} [Fintype ι] (g h δ : ι → ℝ)
    (hh : ∀ i, 0 < h i) :
    2 * (∑ i, (g i * δ i + h i * δ i ^ 2 / 2)) =
      (∑ i, h i * (δ i + g i / h i) ^ 2) - ∑ i, g i ^ 2 / h i := by
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hi := (hh i).ne'
  field_simp
  ring

/-- A sufficient descent test, including for approximate path searches.
    The quadratic must upper-bound the actual loss change at this candidate. -/
theorem update_descent_certificate {ι : Type*} [Fintype ι] (g h δ : ι → ℝ)
    (hh : ∀ i, 0 < h i) (change : ℝ)
    (hupper : change ≤ ∑ i, (g i * δ i + h i * δ i ^ 2 / 2))
    (hpath : (∑ i, h i * (δ i + g i / h i) ^ 2) < ∑ i, g i ^ 2 / h i) :
    change < 0 := by
  linarith [update_energy_identity g h δ hh]

/-- Translate additive path-search regret into loss regret. The error bound
    only needs to hold at the chosen path and its comparator. -/
theorem update_path_regret {C : Type*} (loss model : C → ℝ) (chosen comparator : C)
    (ε η : ℝ) (hchosen : loss chosen ≤ model chosen + ε)
    (hcomp : model comparator ≤ loss comparator + ε)
    (hsearch : model chosen ≤ model comparator + η) :
    loss chosen - loss comparator ≤ 2 * ε + η := by
  linarith

/-- A fixed trellis shape and a single predictor of a future feature solve the
    same weighted projection problem. In the latter case center the observations
    first; summing the reductions over target coordinates gives the gate score. -/
theorem predictive_projection_gain {ι : Type*} [Fintype ι] (x y h : ι → ℝ)
    (hx : 0 < ∑ i, h i * x i ^ 2) (a : ℝ) :
    let A := ∑ i, h i * x i ^ 2
    let B := ∑ i, h i * x i * y i
    (∑ i, h i * (y i - a * x i) ^ 2) =
      (∑ i, h i * y i ^ 2) - B ^ 2 / A + A * (a - B / A) ^ 2 := by
  intro A B
  have hA : A ≠ 0 := hx.ne'
  calc
    _ = (∑ i, h i * y i ^ 2) - 2 * a * B + a ^ 2 * A := by
      unfold A B
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    _ = _ := by field_simp; ring

end OPQ.MetricTransformCoding
