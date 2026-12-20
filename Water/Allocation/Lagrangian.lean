import Mathlib

/-!
# One-Multiplier Allocation Wall

Every structural decision of the compression wall (per-unit rate, pruning,
lossless promotion, KLT versus RHT) is a choice of one operating point per unit.
This file proves that a single Lagrange multiplier `μ` decides all of them
optimally, with no thresholds, grids or rounding rules.

1. `lagrangian_choice_optimal` (Everett): if every unit independently minimizes
   `d + μ r` over its own operating set, no other choice with total rate at most
   the same total rate has lower total weighted distortion. The operating sets
   are arbitrary, so a zero point (pruning), a zero-distortion point (lossless)
   and several transforms are covered by the same statement.
2. `lagrangian_rate_antitone`: the total rate of the per-unit minimizers is
   antitone in `μ`, so bisection on `μ` reaches any budget on the lower convex
   hull of the achievable total-rate set.
3. `independent_noise_fisher_diag` and `blockwise_noise_fisher_sum`: under the
   second-order expansion `KL ≈ (1/2) δᵀ F δ` with the Fisher matrix `F`, codec
   errors that are independent across weights reach the expected loss only
   through the Fisher diagonal. With equal error variance inside each unit,
   the loss is `∑_u v_u · tr(F_uu)`, so each unit has one sensitivity weight
   `tr(F_uu)`, and an isotropic noise probe restricted to the unit measures it.
-/

namespace Water.Allocation.Lagrangian

open Finset
open scoped BigOperators

/-- **Everett optimality of per-unit Lagrangian choice.**
`d i o` is the weighted distortion and `r i o` the rate of operating point `o`
of unit `i`. If `c` minimizes `d + μ r` unit by unit with `μ ≥ 0`, then any
choice `c'` using no more total rate has at least the total distortion of `c`. -/
theorem lagrangian_choice_optimal {ι : Type*} [Fintype ι] {O : ι → Type*}
    (d r : ∀ i, O i → ℝ) (μ : ℝ) (hμ : 0 ≤ μ) (c : ∀ i, O i)
    (hc : ∀ i (o : O i), d i (c i) + μ * r i (c i) ≤ d i o + μ * r i o)
    (c' : ∀ i, O i) (hr : ∑ i, r i (c' i) ≤ ∑ i, r i (c i)) :
    ∑ i, d i (c i) ≤ ∑ i, d i (c' i) := by
  have h := Finset.sum_le_sum (fun i (_ : i ∈ (Finset.univ : Finset ι)) => hc i (c' i))
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum] at h
  have hm := mul_le_mul_of_nonneg_left hr hμ
  linarith

/-- **Total rate of the per-unit minimizers is antitone in the multiplier.**
For `μ₁ < μ₂`, minimizers `c₁` at `μ₁` and `c₂` at `μ₂` satisfy
`∑ r(c₂) ≤ ∑ r(c₁)`. This justifies bisection on `μ` against a byte budget. -/
theorem lagrangian_rate_antitone {ι : Type*} [Fintype ι] {O : ι → Type*}
    (d r : ∀ i, O i → ℝ) {μ₁ μ₂ : ℝ} (h12 : μ₁ < μ₂) (c₁ c₂ : ∀ i, O i)
    (hc₁ : ∀ i (o : O i), d i (c₁ i) + μ₁ * r i (c₁ i) ≤ d i o + μ₁ * r i o)
    (hc₂ : ∀ i (o : O i), d i (c₂ i) + μ₂ * r i (c₂ i) ≤ d i o + μ₂ * r i o) :
    ∑ i, r i (c₂ i) ≤ ∑ i, r i (c₁ i) := by
  have h1 := Finset.sum_le_sum (fun i (_ : i ∈ (Finset.univ : Finset ι)) => hc₁ i (c₂ i))
  have h2 := Finset.sum_le_sum (fun i (_ : i ∈ (Finset.univ : Finset ι)) => hc₂ i (c₁ i))
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum] at h1 h2
  set D1 := ∑ i, d i (c₁ i)
  set D2 := ∑ i, d i (c₂ i)
  set R1 := ∑ i, r i (c₁ i)
  set R2 := ∑ i, r i (c₂ i)
  have key : (μ₂ - μ₁) * (R2 - R1) ≤ 0 := by nlinarith
  by_contra hlt
  push Not at hlt
  nlinarith [mul_pos (sub_pos.mpr h12) (sub_pos.mpr hlt)]

/-- **Independent per-weight errors see only the Fisher diagonal.**
For error covariance `diagonal v`, the quadratic form `∑ᵢⱼ Fᵢⱼ Cᵢⱼ` equals
`∑ᵢ Fᵢᵢ vᵢ`; off-diagonal Fisher entries do not contribute. -/
theorem independent_noise_fisher_diag {n : Type*} [Fintype n] [DecidableEq n]
    (F : Matrix n n ℝ) (v : n → ℝ) :
    ∑ i, ∑ j, F i j * Matrix.diagonal v i j = ∑ i, F i i * v i := by
  refine Finset.sum_congr rfl (fun i _ => ?_)
  simp [Matrix.diagonal_apply, mul_ite]

/-- **Unit-constant error variance factors through unit Fisher traces.**
If every weight `i` in unit `u i` has error variance `vu (u i)`, the expected
second-order loss is `∑_u vu u · ∑_{i ∈ u} Fᵢᵢ`. An isotropic probe with
variance `p` on unit `u` alone returns `p · ∑_{i ∈ u} Fᵢᵢ`, the unit's weight. -/
theorem blockwise_noise_fisher_sum {n U : Type*} [Fintype n] [DecidableEq n]
    [Fintype U] [DecidableEq U]
    (F : Matrix n n ℝ) (u : n → U) (vu : U → ℝ) :
    ∑ i, F i i * vu (u i) =
      ∑ k : U, vu k * ∑ i ∈ Finset.univ.filter (fun i => u i = k), F i i := by
  rw [← Finset.sum_fiberwise Finset.univ u (fun i => F i i * vu (u i))]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i hi => ?_)
  rw [(Finset.mem_filter.mp hi).2]
  ring

/-- **Isotropic probe on one unit measures its Fisher trace.** -/
theorem unit_probe_measures_trace {n U : Type*} [Fintype n] [DecidableEq n]
    [Fintype U] [DecidableEq U]
    (F : Matrix n n ℝ) (u : n → U) (k : U) (p : ℝ) :
    ∑ i, F i i * (if u i = k then p else 0) =
      p * ∑ i ∈ Finset.univ.filter (fun i => u i = k), F i i := by
  rw [Finset.sum_filter, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  split_ifs <;> ring


/-! ## Route-flip loss: concave in distortion, minimized by tangent steps

With top-k routing the expected loss is not a quadratic form in the weight error.
A flip at a router costs first order in the router-input error standard deviation,
`A * sqrt(s0^2 + sum_u G_u D_u)`, which is concave in the unit distortions `D_u`.
For a loss that is majorized by its tangent at the current operating point, one
Lagrangian step on the tangent (linear, hence separable) never increases the loss. -/

/-- **Tangent majorization of the square root.** For `y₀ > 0` and `y ≥ 0`,
`√y ≤ √y₀ + (y - y₀) / (2 √y₀)`. -/
theorem sqrt_le_tangent {y y₀ : ℝ} (hy : 0 ≤ y) (hy₀ : 0 < y₀) :
    Real.sqrt y ≤ Real.sqrt y₀ + (y - y₀) / (2 * Real.sqrt y₀) := by
  have hb : 0 < Real.sqrt y₀ := Real.sqrt_pos.mpr hy₀
  have ha2 : Real.sqrt y ^ 2 = y := Real.sq_sqrt hy
  have hb2 : Real.sqrt y₀ ^ 2 = y₀ := Real.sq_sqrt hy₀.le
  rw [← sub_nonneg]
  have key : Real.sqrt y₀ + (y - y₀) / (2 * Real.sqrt y₀) - Real.sqrt y =
      (Real.sqrt y - Real.sqrt y₀) ^ 2 / (2 * Real.sqrt y₀) := by
    field_simp
    nlinarith [ha2, hb2]
  rw [key]
  positivity

/-- **Majorize-minimize step.** If `f` is majorized at `x₀` by its tangent
`f x₀ + ∑ g_i (x_i - x₀_i)` on a feasible set `S` containing `x₀`, and `x₁ ∈ S`
minimizes the tangent's linear part over `S`, then `f x₁ ≤ f x₀`. -/
theorem tangent_step_descends {ι : Type*} [Fintype ι] (f : (ι → ℝ) → ℝ) (g x₀ x₁ : ι → ℝ)
    (S : Set (ι → ℝ)) (h₀ : x₀ ∈ S) (h₁ : x₁ ∈ S)
    (hmaj : ∀ x ∈ S, f x ≤ f x₀ + ∑ i, g i * (x i - x₀ i))
    (hmin : ∀ x ∈ S, ∑ i, g i * x₁ i ≤ ∑ i, g i * x i) :
    f x₁ ≤ f x₀ := by
  have h := hmaj x₁ h₁
  have hm := hmin x₀ h₀
  have hsplit : ∑ i, g i * (x₁ i - x₀ i) = ∑ i, g i * x₁ i - ∑ i, g i * x₀ i := by
    rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl (fun i _ => by ring)
  linarith

/-! ## Probit-Margin Route-Flip Law

For a router margin `m ≥ 0` between the `k`-th and `(k+1)`-th experts and
accumulated Gaussian margin-error variance `S > 0`, the exact flip probability
is `Φ(-m / √S) = 1/2 - (1/√(2π)) ∫_0^{m/√S} exp(-u²/2) du`.
- At an exact BF16 tie (`m = 0`), `probitFlip 0 S = 1/2` for every `S > 0`
  (`probit_tie_discontinuity_half`), explaining the zero-noise BF16 routing floor.
- Its exact variance derivative is `m / (2√(2π) S √S) exp(-m²/(2S))`, strictly
  positive for `m > 0, S > 0` (`hasDerivAt_probitFlip`, `probitFlipDeriv_pos`).
- Its second derivative has sign `m² - 3S`, so `probitFlip m` is concave on
  `[m²/3, ∞)` and majorized by its tangent there (`probitFlip_le_tangent`).
- Consequently, one MM tangent step with effective per-unit sensitivities
  `w_eff u = w_u + ∑_L c_L * probitFlipDeriv(m_L, S_L(D₀)) * G_{u,L}`
  monotonically decreases the coupled Probit-Margin loss (`probit_mm_step_descends`). -/

/-- Exact standard normal upper tail `Φ(-z) = 1/2 - (1/√(2π)) ∫_0^z exp(-u²/2) du`. -/
noncomputable def stdNormalTail (z : ℝ) : ℝ :=
  1 / 2 - (1 / Real.sqrt (2 * Real.pi)) * ∫ u in (0 : ℝ)..z, Real.exp (-u ^ 2 / 2)

/-- Exact Gaussian route-flip probability `Φ(-m / √S)` for margin `m` and variance `S`. -/
noncomputable def probitFlip (m S : ℝ) : ℝ :=
  stdNormalTail (m / Real.sqrt S)

/-- Exact derivative `d/dS Φ(-m / √S) = m / (2√(2π) S √S) * exp(-m² / (2S))`. -/
noncomputable def probitFlipDeriv (m S : ℝ) : ℝ :=
  m / (2 * Real.sqrt (2 * Real.pi) * S * Real.sqrt S) * Real.exp (-m ^ 2 / (2 * S))

/-- **BF16 tie discontinuity:** when `m = 0` (tied 8th and 9th experts),
any positive noise variance `S > 0` gives flip probability exactly `1/2`. -/
theorem probit_tie_discontinuity_half {S : ℝ} : probitFlip 0 S = 1 / 2 := by
  simp [probitFlip, stdNormalTail]

/-- **Positivity of the Probit-Margin sensitivity derivative** for `m > 0, S > 0`. -/
theorem probitFlipDeriv_pos {m S : ℝ} (hm : 0 < m) (hS : 0 < S) :
    0 < probitFlipDeriv m S := by
  unfold probitFlipDeriv
  have hpi : 0 < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.mpr (by positivity)
  have hsq : 0 < Real.sqrt S := Real.sqrt_pos.mpr hS
  positivity

/-- **Exact derivative of `stdNormalTail`.** -/
theorem hasDerivAt_stdNormalTail (z : ℝ) :
    HasDerivAt stdNormalTail (-(1 / Real.sqrt (2 * Real.pi)) * Real.exp (-z ^ 2 / 2)) z := by
  have hcont : Continuous (fun u : ℝ => Real.exp (-u ^ 2 / 2)) := by fun_prop
  have hint : HasDerivAt (fun x => ∫ u in (0 : ℝ)..x, Real.exp (-u ^ 2 / 2))
      (Real.exp (-z ^ 2 / 2)) z :=
    intervalIntegral.integral_hasDerivAt_right (hcont.intervalIntegrable 0 z)
      (hcont.stronglyMeasurableAtFilter _ _) hcont.continuousAt
  have hmul := hint.const_mul (1 / Real.sqrt (2 * Real.pi))
  have hsub := (hasDerivAt_const z (1 / 2 : ℝ)).sub hmul
  have hfn : ((fun _ : ℝ => (1 / 2 : ℝ)) - fun y => 1 / Real.sqrt (2 * Real.pi) * ∫ u in (0 : ℝ)..y, Real.exp (-u ^ 2 / 2)) = stdNormalTail := by
    ext x; rfl
  rw [hfn] at hsub
  convert hsub using 1
  ring

/-- **Exact variance derivative of `probitFlip m`** on `S > 0`. -/
theorem hasDerivAt_probitFlip {m S : ℝ} (hS : 0 < S) :
    HasDerivAt (probitFlip m) (probitFlipDeriv m S) S := by
  have hsq_pos : 0 < Real.sqrt S := Real.sqrt_pos.mpr hS
  have hsq_ne : Real.sqrt S ≠ 0 := hsq_pos.ne'
  have hsq_deriv : HasDerivAt Real.sqrt (1 / (2 * Real.sqrt S)) S :=
    Real.hasDerivAt_sqrt hS.ne'
  have hinv_deriv : HasDerivAt (fun x => (Real.sqrt x)⁻¹)
      (-(1 / (2 * Real.sqrt S)) / (Real.sqrt S) ^ 2) S :=
    hsq_deriv.inv hsq_ne
  have hz_deriv : HasDerivAt (fun x => m / Real.sqrt x)
      (m * (-(1 / (2 * Real.sqrt S)) / (Real.sqrt S) ^ 2)) S := by
    simpa [div_eq_mul_inv] using hinv_deriv.const_mul m
  have hcomp := (hasDerivAt_stdNormalTail (m / Real.sqrt S)).comp S hz_deriv
  have hfn : (stdNormalTail ∘ fun x => m / Real.sqrt x) = probitFlip m := by ext x; rfl
  rw [hfn] at hcomp
  convert hcomp using 1
  unfold probitFlipDeriv
  have hsq2 : (Real.sqrt S) ^ 2 = S := Real.sq_sqrt hS.le
  have hexp_eq : -(m / Real.sqrt S) ^ 2 / 2 = -m ^ 2 / (2 * S) := by
    rw [div_pow, hsq2]
    field_simp [hS.ne']
  rw [hexp_eq, hsq2]
  have hpi_ne : Real.sqrt (2 * Real.pi) ≠ 0 := (Real.sqrt_pos.mpr (by positivity)).ne'
  field_simp [hS.ne', hsq_ne, hpi_ne]

/-- **Exact second derivative of `probitFlip m`** on `S > 0`:
`d/dS probitFlipDeriv m S = (m / (4√(2π) S³ √S)) * (m² - 3S) * exp(-m²/(2S))`,
which is `≤ 0` whenever `m ≥ 0` and `m² ≤ 3S`. -/
theorem hasDerivAt_probitFlipDeriv {m S : ℝ} (hS : 0 < S) :
    HasDerivAt (probitFlipDeriv m)
      (m * (m ^ 2 - 3 * S) / (4 * Real.sqrt (2 * Real.pi) * S ^ 3 * Real.sqrt S) *
        Real.exp (-m ^ 2 / (2 * S))) S := by
  have hsq_pos : 0 < Real.sqrt S := Real.sqrt_pos.mpr hS
  have hsq_ne : Real.sqrt S ≠ 0 := hsq_pos.ne'
  have hsq2 : (Real.sqrt S) ^ 2 = S := Real.sq_sqrt hS.le
  have hpi_ne : Real.sqrt (2 * Real.pi) ≠ 0 := (Real.sqrt_pos.mpr (by positivity)).ne'
  -- Differentiate f1(x) = x * sqrt(x), then invert, then multiply by exp(-m^2 / (2x))
  have hf1 : HasDerivAt (fun x => x * Real.sqrt x) (1 * Real.sqrt S + S * (1 / (2 * Real.sqrt S))) S :=
    (hasDerivAt_id S).mul (Real.hasDerivAt_sqrt hS.ne')
  have hf1_ne : S * Real.sqrt S ≠ 0 := mul_ne_zero hS.ne' hsq_ne
  have hf1_inv : HasDerivAt (fun x => (x * Real.sqrt x)⁻¹)
      (-(1 * Real.sqrt S + S * (1 / (2 * Real.sqrt S))) / (S * Real.sqrt S) ^ 2) S :=
    hf1.inv hf1_ne
  have hexp_arg : HasDerivAt (fun x => -m ^ 2 / (2 * x))
      (-m ^ 2 * (-(1 : ℝ) / S ^ 2) / 2) S := by
    have hinv : HasDerivAt (fun x : ℝ => x⁻¹) (-(1 : ℝ) / S ^ 2) S := by
      convert (hasDerivAt_inv hS.ne') using 1; ring
    have h1 := (hinv.const_mul (-m ^ 2)).div_const 2
    convert h1 using 1
    ext x; ring
  have hf2 : HasDerivAt (fun x => Real.exp (-m ^ 2 / (2 * x)))
      (Real.exp (-m ^ 2 / (2 * S)) * (-m ^ 2 * (-(1 : ℝ) / S ^ 2) / 2)) S :=
    hexp_arg.exp
  have hprod := (hf1_inv.mul hf2).const_mul (m / (2 * Real.sqrt (2 * Real.pi)))
  have hfn_eq : (fun x => m / (2 * Real.sqrt (2 * Real.pi)) * ((x * Real.sqrt x)⁻¹ * Real.exp (-m ^ 2 / (2 * x)))) =
      probitFlipDeriv m := by
    ext x; unfold probitFlipDeriv; ring
  dsimp only [Pi.mul_apply] at hprod
  rw [hfn_eq] at hprod
  convert hprod using 1
  field_simp [hS.ne', hsq_ne, hpi_ne]
  rw [hsq2]; ring

/-- **Antitonicity of `probitFlipDeriv m` on `[m²/3, ∞)` (for `m > 0`).** -/
theorem probitFlipDeriv_antitoneOn {m : ℝ} (hm : 0 < m) :
    AntitoneOn (probitFlipDeriv m) (Set.Ici (m ^ 2 / 3)) := by
  have hpos : ∀ x ∈ Set.Ici (m ^ 2 / 3), 0 < x := fun x hx => by
    have hm2 : 0 < m ^ 2 / 3 := by positivity
    exact lt_of_lt_of_le hm2 hx
  refine antitoneOn_of_deriv_nonpos (convex_Ici (m ^ 2 / 3)) ?_ ?_ ?_
  · exact fun x hx => (hasDerivAt_probitFlipDeriv (hpos x hx)).continuousAt.continuousWithinAt
  · exact fun x hx => (hasDerivAt_probitFlipDeriv (hpos x (interior_subset hx))).differentiableAt.differentiableWithinAt
  · intro x hx
    have hx_mem : m ^ 2 / 3 ≤ x := interior_subset hx
    have hx_pos : 0 < x := hpos x hx_mem
    rw [(hasDerivAt_probitFlipDeriv hx_pos).deriv]
    have hnum : m * (m ^ 2 - 3 * x) ≤ 0 := by nlinarith
    have hden : 0 < 4 * Real.sqrt (2 * Real.pi) * x ^ 3 * Real.sqrt x := by
      have hpi : 0 < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.mpr (by positivity)
      have hsq : 0 < Real.sqrt x := Real.sqrt_pos.mpr hx_pos
      positivity
    have hexp : 0 < Real.exp (-m ^ 2 / (2 * x)) := Real.exp_pos _
    exact mul_nonpos_of_nonpos_of_nonneg (div_nonpos_of_nonpos_of_nonneg hnum hden.le) hexp.le

/-- **Tangent majorization of `probitFlip m` on `[m²/3, ∞)`:**
for `m > 0` and `S, S₀ ≥ m²/3`,
`probitFlip m S ≤ probitFlip m S₀ + probitFlipDeriv m S₀ * (S - S₀)`. -/
theorem probitFlip_le_tangent {m S S₀ : ℝ} (hm : 0 < m)
    (hS : m ^ 2 / 3 ≤ S) (hS₀ : m ^ 2 / 3 ≤ S₀) :
    probitFlip m S ≤ probitFlip m S₀ + probitFlipDeriv m S₀ * (S - S₀) := by
  have hant := probitFlipDeriv_antitoneOn hm
  have hpos_of : ∀ x, m ^ 2 / 3 ≤ x → 0 < x := fun x hx => lt_of_lt_of_le (by positivity) hx
  rcases lt_trichotomy S S₀ with hlt | rfl | hgt
  · have hcont : ContinuousOn (probitFlip m) (Set.Icc S S₀) := fun x hx =>
      (hasDerivAt_probitFlip (hpos_of x (le_trans hS hx.1))).continuousAt.continuousWithinAt
    have hdiff : ∀ x ∈ Set.Ioo S S₀, HasDerivAt (probitFlip m) (probitFlipDeriv m x) x := fun x hx =>
      hasDerivAt_probitFlip (hpos_of x (le_trans hS hx.1.le))
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope (probitFlip m) (probitFlipDeriv m) hlt hcont hdiff
    have hc_le : probitFlipDeriv m S₀ ≤ probitFlipDeriv m c :=
      hant (le_trans hS hc.1.le) hS₀ hc.2.le
    have hdiff_eq : probitFlip m S₀ - probitFlip m S = probitFlipDeriv m c * (S₀ - S) := by
      have hne : S₀ - S ≠ 0 := sub_ne_zero.mpr hlt.ne'
      rw [hslope]; field_simp [hne]
    nlinarith
  · simp
  · have hcont : ContinuousOn (probitFlip m) (Set.Icc S₀ S) := fun x hx =>
      (hasDerivAt_probitFlip (hpos_of x (le_trans hS₀ hx.1))).continuousAt.continuousWithinAt
    have hdiff : ∀ x ∈ Set.Ioo S₀ S, HasDerivAt (probitFlip m) (probitFlipDeriv m x) x := fun x hx =>
      hasDerivAt_probitFlip (hpos_of x (le_trans hS₀ hx.1.le))
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope (probitFlip m) (probitFlipDeriv m) hgt hcont hdiff
    have hc_le : probitFlipDeriv m c ≤ probitFlipDeriv m S₀ :=
      hant hS₀ (le_trans hS₀ hc.1.le) hc.1.le
    have hdiff_eq : probitFlip m S - probitFlip m S₀ = probitFlipDeriv m c * (S - S₀) := by
      have hne : S - S₀ ≠ 0 := sub_ne_zero.mpr hgt.ne'
      rw [hslope]; field_simp [hne]
    nlinarith

/-- **Probit-Margin MM Descent Theorem:**
For the coupled loss `L(D) = ∑_u w_u D_u + ∑_j a_j probitFlip m_j (s0_j + ∑_u G_{u,j} D_u)`
with `a_j ≥ 0, m_j > 0`, if every term stays in the concave regime `S_j(D) ≥ m_j²/3` on
a feasible set `F` containing `D₀`, then minimizing the linearized effective sensitivity
`w_eff u = w_u + ∑_j a_j probitFlipDeriv m_j (S_j(D₀)) G_{u,j}` over `F` guarantees
`L(D₁) ≤ L(D₀)`. -/
theorem probit_mm_step_descends {U J : Type*} [Fintype U] [Fintype J]
    (w : U → ℝ) (a m s0 : J → ℝ) (G : U → J → ℝ)
    (F : Set (U → ℝ)) (D₀ D₁ : U → ℝ)
    (ha : ∀ j, 0 ≤ a j) (hm : ∀ j, 0 < m j)
    (h₀ : D₀ ∈ F) (h₁ : D₁ ∈ F)
    (hreg : ∀ D ∈ F, ∀ j, (m j) ^ 2 / 3 ≤ s0 j + ∑ u, G u j * D u)
    (hmin : ∀ D ∈ F,
      ∑ u, (w u + ∑ j, a j * probitFlipDeriv (m j) (s0 j + ∑ v, G v j * D₀ v) * G u j) * D₁ u ≤
      ∑ u, (w u + ∑ j, a j * probitFlipDeriv (m j) (s0 j + ∑ v, G v j * D₀ v) * G u j) * D u) :
    (∑ u, w u * D₁ u + ∑ j, a j * probitFlip (m j) (s0 j + ∑ u, G u j * D₁ u)) ≤
      (∑ u, w u * D₀ u + ∑ j, a j * probitFlip (m j) (s0 j + ∑ u, G u j * D₀ u)) := by
  let S : (U → ℝ) → J → ℝ := fun D j => s0 j + ∑ u, G u j * D u
  let L : (U → ℝ) → ℝ := fun D => ∑ u, w u * D u + ∑ j, a j * probitFlip (m j) (S D j)
  let g : U → ℝ := fun u => w u + ∑ j, a j * probitFlipDeriv (m j) (S D₀ j) * G u j
  refine tangent_step_descends L g D₀ D₁ F h₀ h₁ ?_ hmin
  intro D hD
  have hterm : ∀ j, a j * probitFlip (m j) (S D j) ≤
      a j * (probitFlip (m j) (S D₀ j) + probitFlipDeriv (m j) (S D₀ j) * (S D j - S D₀ j)) :=
    fun j => mul_le_mul_of_nonneg_left (probitFlip_le_tangent (hm j) (hreg D hD j) (hreg D₀ h₀ j)) (ha j)
  have hsum := Finset.sum_le_sum (fun j (_ : j ∈ (Finset.univ : Finset J)) => hterm j)
  have hSdiff : ∀ j, S D j - S D₀ j = ∑ u, G u j * (D u - D₀ u) := fun j => by
    simp only [S]
    rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun u _ => by ring
  have hswap : ∑ j, a j * (probitFlipDeriv (m j) (S D₀ j) * (S D j - S D₀ j)) =
      ∑ u, (∑ j, a j * probitFlipDeriv (m j) (S D₀ j) * G u j) * (D u - D₀ u) := by
    simp_rw [hSdiff, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hlin : ∑ u, g u * (D u - D₀ u) =
      (∑ u, w u * D u - ∑ u, w u * D₀ u) +
        ∑ u, (∑ j, a j * probitFlipDeriv (m j) (S D₀ j) * G u j) * (D u - D₀ u) := by
    simp only [g]
    have hexp : ∀ u, (w u + ∑ j, a j * probitFlipDeriv (m j) (S D₀ j) * G u j) * (D u - D₀ u) =
        (w u * D u - w u * D₀ u) + (∑ j, a j * probitFlipDeriv (m j) (S D₀ j) * G u j) * (D u - D₀ u) :=
      fun u => by ring
    simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  have hdist : ∑ j, a j * (probitFlip (m j) (S D₀ j) + probitFlipDeriv (m j) (S D₀ j) * (S D j - S D₀ j)) =
      (∑ j, a j * probitFlip (m j) (S D₀ j)) + ∑ j, a j * (probitFlipDeriv (m j) (S D₀ j) * (S D j - S D₀ j)) := by
    simp_rw [mul_add, Finset.sum_add_distrib]
  simp only [L]
  linarith

/-- **O(1)-pass Rademacher-Score Fisher Trace Unbiasedness**:
For any finite family of per-token score gradients `g : Fin T → ι → ℝ`,
averaging `‖∑ t, z t • g t‖₂²` over all `2 ^ T` Rademacher sign vectors
`z : Fin T → Bool` (`true ↦ +1`, `false ↦ -1`) recovers the exact Fisher trace
`∑ t, ‖g t‖₂²` identically. Hence one backward pass on `∑ t, z_t log p(y_t | x_{<t})`
produces an unbiased Fisher-trace estimate for every tensor simultaneously. -/
theorem rademacher_score_fisher_trace_unbiased {T : ℕ} {ι : Type*} [Fintype ι]
    (g : Fin T → ι → ℝ) :
    (∑ z : Fin T → Bool, ∑ i : ι, (∑ t : Fin T, (if z t then (1 : ℝ) else -1) * g t i) ^ 2) /
      (2 : ℝ) ^ T =
    ∑ t : Fin T, ∑ i : ι, (g t i) ^ 2 := by
  let s : Bool → ℝ := fun b => if b then 1 else -1
  have hs_sq : ∀ b : Bool, s b * s b = 1 := by
    intro b; cases b <;> simp [s]
  have hs_not : ∀ b : Bool, s (!b) = -s b := by
    intro b; cases b <;> simp [s]
  have hcross : ∀ (t₁ t₂ : Fin T),
      ∑ z : Fin T → Bool, s (z t₁) * s (z t₂) = if t₁ = t₂ then (2 : ℝ) ^ T else 0 := by
    intro t₁ t₂
    by_cases h : t₁ = t₂
    · subst h
      simp_rw [hs_sq, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool,
        Fintype.card_fin, nsmul_eq_mul, mul_one, Nat.cast_pow, Nat.cast_ofNat]
      simp
    · rw [if_neg h]
      let flip : (Fin T → Bool) → (Fin T → Bool) := fun z => Function.update z t₁ (!z t₁)
      have hflip_inv : Function.Involutive flip := by
        intro z
        ext t
        by_cases ht : t = t₁
        · subst ht; simp [flip]
        · simp [flip, ht]
      have hsum_eq : ∑ z : Fin T → Bool, s (z t₁) * s (z t₂) =
          ∑ z : Fin T → Bool, s (flip z t₁) * s (flip z t₂) :=
        (Fintype.sum_equiv hflip_inv.toPerm _ _ (fun _ => rfl)).symm
      have hneg : ∀ z : Fin T → Bool,
          s (flip z t₁) * s (flip z t₂) = -(s (z t₁) * s (z t₂)) := by
        intro z
        have hne : t₂ ≠ t₁ := Ne.symm h
        simp [flip, hne, hs_not]
      simp_rw [hneg, Finset.sum_neg_distrib] at hsum_eq
      linarith
  have hper_i : ∀ i : ι,
      ∑ z : Fin T → Bool, (∑ t : Fin T, s (z t) * g t i) ^ 2 =
        (2 : ℝ) ^ T * ∑ t : Fin T, (g t i) ^ 2 := by
    intro i
    have hexp : ∀ z : Fin T → Bool,
        (∑ t : Fin T, s (z t) * g t i) ^ 2 =
          ∑ t₁ : Fin T, ∑ t₂ : Fin T, (s (z t₁) * s (z t₂)) * (g t₁ i * g t₂ i) := by
      intro z
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun t₁ _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun t₂ _ => ?_
      ring
    simp_rw [hexp]
    rw [Finset.sum_comm]
    have hstep : ∀ t₁ : Fin T,
        ∑ z : Fin T → Bool, ∑ t₂ : Fin T, (s (z t₁) * s (z t₂)) * (g t₁ i * g t₂ i) =
          (2 : ℝ) ^ T * (g t₁ i) ^ 2 := by
      intro t₁
      rw [Finset.sum_comm]
      have hinner : ∀ t₂ : Fin T,
          ∑ z : Fin T → Bool, (s (z t₁) * s (z t₂)) * (g t₁ i * g t₂ i) =
            (∑ z : Fin T → Bool, s (z t₁) * s (z t₂)) * (g t₁ i * g t₂ i) :=
        fun t₂ => (Finset.sum_mul ..).symm
      simp_rw [hinner, hcross]
      simp [sq]
    simp_rw [hstep, ← Finset.mul_sum]
  have h2pos : (2 : ℝ) ^ T ≠ 0 := pow_ne_zero T (by norm_num)
  rw [Finset.sum_comm]
  change (∑ i : ι, ∑ z : Fin T → Bool, (∑ t : Fin T, s (z t) * g t i) ^ 2) / (2 : ℝ) ^ T = _
  simp_rw [hper_i, ← Finset.mul_sum]
  rw [mul_div_cancel_left₀ _ h2pos, Finset.sum_comm]

end Water.Allocation.Lagrangian


