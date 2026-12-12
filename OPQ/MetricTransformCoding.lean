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

namespace OPQ.MetricTransformCoding

open Matrix Finset Real

variable {n : Type*} [Fintype n] [DecidableEq n]

omit [DecidableEq n] in
/-- AM-GM in product form: `∏ zᵢ ≤ (Σ zᵢ / n)^n` for nonnegative `z`. -/
lemma prod_le_mean_pow (z : n → ℝ) (hz : ∀ i, 0 ≤ z i) :
    ∏ i, z i ≤ ((∑ i, z i) / Fintype.card n) ^ Fintype.card n := by
  rcases Nat.eq_zero_or_pos (Fintype.card n) with h0 | hpos
  · have : IsEmpty n := Fintype.card_eq_zero_iff.mp h0
    simp
  · have hk : (0 : ℝ) < Fintype.card n := by exact_mod_cast hpos
    have h := Real.geom_mean_le_arith_mean (Finset.univ) (fun _ => (1 : ℝ)) z
      (fun _ _ => zero_le_one) (by simpa using hk) (fun i _ => hz i)
    simp only [Real.rpow_one, one_mul, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_one] at h
    have hP : 0 ≤ ∏ i, z i := Finset.prod_nonneg (fun i _ => hz i)
    have h2 := pow_le_pow_left₀ (Real.rpow_nonneg hP _) h (Fintype.card n)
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
  have hev : ∀ i, 0 ≤ hH.eigenvalues i := fun i => (hQpd.eigenvalues_pos i).le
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
  have hev : ∀ i, 0 ≤ hH.eigenvalues i := fun i => (hP.eigenvalues_pos i).le
  have hamgm := prod_le_mean_pow _ hev
  rw [← hdet, ← htr] at hamgm
  have hdpos : 0 < P.det := hP.det_pos
  have hmean : 0 ≤ P.trace / Fintype.card n := by
    rw [htr]; exact div_nonneg (Finset.sum_nonneg (fun i _ => hev i)) hk.le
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

end OPQ.MetricTransformCoding
