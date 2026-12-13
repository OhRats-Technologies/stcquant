/-
  OPQ/Shrinkage.lean
  Optimal shrinkage exponent for Fisher water-filling under noisy sensitivity estimates.

  Model. True centred log2-sensitivities `u l = x l - xbar` (so `gamma l = G * 2^(u l)`,
  `G` the geometric mean), estimates `xhat l = x l + eta l` with `eta l = ±eps`.
  The shrunk allocation is `b l = bbar + (p/2)(xhat l - xhatbar)`; the oracle is `p = 1`
  on true `x`.  Relative to oracle distortion `G * 4^(-bbar)` per coordinate, coordinate
  `l` under pattern `sigma` contributes `exp (log 2 * ((1-p) u l - p v l))` where
  `v l = eta l - etabar` is the centred noise.  `expectedRatioPatterns` averages this
  over all `2^L` sign patterns `sigma : Fin L -> Bool` and over coordinates.

  Results proved here (complete proofs, no gaps):
    1. `convexOn_expectedRatioPatterns`: the expected distortion ratio is convex in `p`
       (a positive constant times a finite sum of exponentials of affine functions).
    2. `expectedRatioPatterns_eq_expectedRatio`: exact finite-support factorization
          E[R(p)] = cosh(p*eps*log2*(1-1/L)) * cosh(p*eps*log2/L)^(L-1)
                    * (1/L) * sum_l 2^((1-p) u l).
    3. L=2 specialization, derivative law, existence/uniqueness/interiority of the exact
       minimizer `p*`, its first-order equation, and antitonicity in `eps` (Stage 2/3).
    4. The quadratic (Wiener) surrogate `(1-p)^2 sigma^2 + p^2 tau^2`, whose exact
       minimizer is `p = sigma^2/(sigma^2+tau^2)` (second-order Taylor law of `log E[R]`).

  The `log E[R(p)]` second-order expansion is
    (log 2)^2/2 * [ (1-p)^2 sigma^2 + p^2 eps^2 (1-1/L) ] + O(4th order),
  with `sigma^2 = (1/L) sum u_l^2`; hence the Wiener exponent with
  `tau^2 = eps^2 (1-1/L) = E[v_l^2]`.  The exact cosh minimizer solves a transcendental
  equation (proved for L=2 below) and agrees with Wiener to second order; it is NOT
  exactly `sigma^2/(sigma^2+eps^2)` for the exponential distortion objective.
-/
import Mathlib
import STCQuant.SpectralWaterFilling

namespace OPQ.Shrinkage

open Finset Real Set

/-- Sign attached to a Boolean pattern coordinate: `+1` for `true`, `-1` for `false`. -/
noncomputable def signVal {L : ℕ} (σ : Fin L → Bool) (l : Fin L) : ℝ :=
  if σ l then 1 else -1

/-- Centred noise `eta l - etabar = eps * (s l - (sum_j s j)/L)`. -/
noncomputable def centredNoise {L : ℕ} (eps : ℝ) (σ : Fin L → Bool) (l : Fin L) : ℝ :=
  eps * (signVal σ l - (∑ j : Fin L, signVal σ j) / (L : ℝ))

/-- Signal factor `A(t) = (1/L) sum_l 2^(t * u l)`, written with `exp`. -/
noncomputable def signalFactor {L : ℕ} (u : Fin L → ℝ) (t : ℝ) : ℝ :=
  (∑ l : Fin L, Real.exp (Real.log 2 * t * u l)) / (L : ℝ)

/-- Centred-noise factor `cosh(a(1-1/L)) * cosh(a/L)^(L-1)`, `a = p*eps*log 2`. -/
noncomputable def noiseFactor (L : ℕ) (eps p : ℝ) : ℝ :=
  Real.cosh (p * eps * Real.log 2 * (1 - 1 / (L : ℝ))) *
    (Real.cosh (p * eps * Real.log 2 / (L : ℝ))) ^ (L - 1)

/-- Expected distortion ratio in factored (cosh) form. -/
noncomputable def expectedRatio {L : ℕ} (u : Fin L → ℝ) (eps p : ℝ) : ℝ :=
  noiseFactor L eps p * signalFactor u (1 - p)

/-- Distortion ratio for one sign pattern, averaged over coordinates. -/
noncomputable def patternRatio {L : ℕ} (u : Fin L → ℝ) (eps : ℝ)
    (σ : Fin L → Bool) (p : ℝ) : ℝ :=
  (∑ l : Fin L, Real.exp (Real.log 2 * ((1 - p) * u l - p * centredNoise eps σ l))) / (L : ℝ)

/-- Uniform average over all `2^L` sign patterns of `patternRatio`. -/
noncomputable def expectedRatioPatterns {L : ℕ} (u : Fin L → ℝ) (eps p : ℝ) : ℝ :=
  (∑ σ : Fin L → Bool, patternRatio u eps σ p) / ((2 : ℝ) ^ L)

/-- Centred signal variance `sigma^2 = (1/L) sum_l (u l)^2` (for centred `u`). -/
noncomputable def signalVar {L : ℕ} (u : Fin L → ℝ) : ℝ :=
  (∑ l : Fin L, (u l) ^ 2) / (L : ℝ)

/-! ### Convexity of exponentials of affine functions, and finite sums -/

lemma convexOn_exp_affine (a b : ℝ) :
    ConvexOn ℝ univ (fun p : ℝ => Real.exp (a * p + b)) := by
  refine ⟨convex_univ, fun x _ y _ α β hα hβ hαβ => ?_⟩
  have harg : a * (α • x + β • y) + b = α • (a * x + b) + β • (a * y + b) := by
    simp only [smul_eq_mul]; linear_combination -b * hαβ
  dsimp only; rw [harg]
  exact strictConvexOn_exp.convexOn.2 (mem_univ _) (mem_univ _) hα hβ hαβ

lemma strictConvexOn_exp_affine {a : ℝ} (ha : a ≠ 0) (b : ℝ) :
    StrictConvexOn ℝ univ (fun p : ℝ => Real.exp (a * p + b)) := by
  refine ⟨convex_univ, fun x _ y _ hxy α β hα hβ hαβ => ?_⟩
  have harg : a * (α • x + β • y) + b = α • (a * x + b) + β • (a * y + b) := by
    simp only [smul_eq_mul]; linear_combination -b * hαβ
  have hne : a * x + b ≠ a * y + b := fun h => hxy (mul_left_cancel₀ ha (by linarith))
  dsimp only; rw [harg]
  exact strictConvexOn_exp.2 (mem_univ _) (mem_univ _) hne hα hβ hαβ

/-- Distributing a constant multiple and a convex combination over a finite sum. -/
lemma const_mul_sum_convex_combo {ι : Type*} [Fintype ι] (c α β : ℝ) (e f : ι → ℝ) :
    c * (∑ i : ι, (α • e i + β • f i)) =
      α • (c * ∑ i : ι, e i) + β • (c * ∑ i : ι, f i) := by
  simp only [smul_eq_mul, Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

lemma convexOn_const_mul_sum_exp_affine {ι : Type*} [Fintype ι] (a b : ι → ℝ)
    {c : ℝ} (hc : 0 ≤ c) :
    ConvexOn ℝ univ (fun p : ℝ => c * ∑ i : ι, Real.exp (a i * p + b i)) := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ α β hα hβ hαβ
  have hterm : ∀ i : ι, Real.exp (a i * (α • x + β • y) + b i) ≤
      α • Real.exp (a i * x + b i) + β • Real.exp (a i * y + b i) :=
    fun i => (convexOn_exp_affine (a i) (b i)).2 (mem_univ _) (mem_univ _) hα hβ hαβ
  calc c * ∑ i : ι, Real.exp (a i * (α • x + β • y) + b i)
      ≤ c * ∑ i : ι, (α • Real.exp (a i * x + b i) + β • Real.exp (a i * y + b i)) :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hterm i) hc
    _ = α • (c * ∑ i : ι, Real.exp (a i * x + b i)) +
          β • (c * ∑ i : ι, Real.exp (a i * y + b i)) :=
        const_mul_sum_convex_combo c α β _ _

lemma strictConvexOn_const_mul_sum_exp_affine {ι : Type*} [Fintype ι] (a b : ι → ℝ)
    {c : ℝ} (hc : 0 < c) (i0 : ι) (hi0 : a i0 ≠ 0) :
    StrictConvexOn ℝ univ (fun p : ℝ => c * ∑ i : ι, Real.exp (a i * p + b i)) := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ hxy α β hα hβ hαβ
  have hterm : ∀ i : ι, Real.exp (a i * (α • x + β • y) + b i) ≤
      α • Real.exp (a i * x + b i) + β • Real.exp (a i * y + b i) :=
    fun i => (convexOn_exp_affine (a i) (b i)).2 (mem_univ _) (mem_univ _) hα.le hβ.le hαβ
  have hstrict : Real.exp (a i0 * (α • x + β • y) + b i0) <
      α • Real.exp (a i0 * x + b i0) + β • Real.exp (a i0 * y + b i0) :=
    (strictConvexOn_exp_affine hi0 (b i0)).2 (mem_univ _) (mem_univ _) hxy hα hβ hαβ
  have hsumlt : (∑ i : ι, Real.exp (a i * (α • x + β • y) + b i)) <
      ∑ i : ι, (α • Real.exp (a i * x + b i) + β • Real.exp (a i * y + b i)) :=
    Finset.sum_lt_sum (fun i _ => hterm i) ⟨i0, mem_univ i0, hstrict⟩
  calc c * ∑ i : ι, Real.exp (a i * (α • x + β • y) + b i)
      < c * ∑ i : ι, (α • Real.exp (a i * x + b i) + β • Real.exp (a i * y + b i)) :=
        mul_lt_mul_of_pos_left hsumlt hc
    _ = α • (c * ∑ i : ι, Real.exp (a i * x + b i)) +
          β • (c * ∑ i : ι, Real.exp (a i * y + b i)) :=
        const_mul_sum_convex_combo c α β _ _

/-! ### The pattern expectation as a sum of exponentials of affine functions -/

lemma expectedRatioPatterns_eq_sum_exp_affine {L : ℕ} (_hL : 0 < L) (u : Fin L → ℝ) (eps : ℝ) :
    expectedRatioPatterns u eps =
      fun p : ℝ => (1 / ((L : ℝ) * (2 : ℝ) ^ L)) *
        ∑ q : (Fin L → Bool) × Fin L,
          Real.exp ((Real.log 2 * (-u q.2 - centredNoise eps q.1 q.2)) * p +
            Real.log 2 * u q.2) := by
  funext p
  show expectedRatioPatterns u eps p =
    (1 / ((L : ℝ) * (2 : ℝ) ^ L)) *
      ∑ q : (Fin L → Bool) × Fin L,
        Real.exp ((Real.log 2 * (-u q.2 - centredNoise eps q.1 q.2)) * p +
          Real.log 2 * u q.2)
  have hterm : ∀ (σ : Fin L → Bool) (l : Fin L),
      Real.exp (Real.log 2 * ((1 - p) * u l - p * centredNoise eps σ l)) =
        Real.exp ((Real.log 2 * (-u l - centredNoise eps σ l)) * p + Real.log 2 * u l) := by
    intro σ l
    congr 1
    ring
  have hsum : (∑ σ : Fin L → Bool, ∑ l : Fin L,
        Real.exp (Real.log 2 * ((1 - p) * u l - p * centredNoise eps σ l))) =
      ∑ σ : Fin L → Bool, ∑ l : Fin L,
        Real.exp ((Real.log 2 * (-u l - centredNoise eps σ l)) * p + Real.log 2 * u l) :=
    Finset.sum_congr rfl fun σ _ => Finset.sum_congr rfl fun l _ => hterm σ l
  have hprod : (∑ σ : Fin L → Bool, ∑ l : Fin L,
        Real.exp ((Real.log 2 * (-u l - centredNoise eps σ l)) * p + Real.log 2 * u l)) =
      ∑ q : (Fin L → Bool) × Fin L,
        Real.exp ((Real.log 2 * (-u q.2 - centredNoise eps q.1 q.2)) * p +
          Real.log 2 * u q.2) :=
    (Fintype.sum_prod_type (fun q : (Fin L → Bool) × Fin L =>
      Real.exp ((Real.log 2 * (-u q.2 - centredNoise eps q.1 q.2)) * p +
        Real.log 2 * u q.2))).symm
  unfold expectedRatioPatterns patternRatio
  rw [← Finset.sum_div, div_div, hsum, hprod, one_div_mul_eq_div]

theorem convexOn_expectedRatioPatterns {L : ℕ} (hL : 0 < L) (u : Fin L → ℝ) (eps : ℝ) :
    ConvexOn ℝ univ (expectedRatioPatterns u eps) := by
  rw [expectedRatioPatterns_eq_sum_exp_affine hL u eps]
  exact convexOn_const_mul_sum_exp_affine _ _
    (by positivity : (0:ℝ) ≤ 1 / ((L : ℝ) * (2 : ℝ) ^ L))

theorem strictConvexOn_expectedRatioPatterns_of_slope_ne_zero {L : ℕ} (hL : 0 < L)
    (u : Fin L → ℝ) (eps : ℝ) (q0 : (Fin L → Bool) × Fin L)
    (hq0 : Real.log 2 * (-u q0.2 - centredNoise eps q0.1 q0.2) ≠ 0) :
    StrictConvexOn ℝ univ (expectedRatioPatterns u eps) := by
  rw [expectedRatioPatterns_eq_sum_exp_affine hL u eps]
  exact strictConvexOn_const_mul_sum_exp_affine _ _
    (by positivity : (0:ℝ) < 1 / ((L : ℝ) * (2 : ℝ) ^ L)) q0 hq0

/-! ### Exact factorization over the `2^L` sign patterns (general L) -/

/-- Coefficient of `s j` in `-(p log 2) * centredNoise` expanded over coordinates:
`a/L` for `j ≠ l` and `a/L - a` for `j = l`, where `a = p*eps*log 2`. -/
noncomputable def noiseCoeff (L : ℕ) (eps p : ℝ) (l j : Fin L) : ℝ :=
  (p * eps * Real.log 2) / (L : ℝ) - (if j = l then p * eps * Real.log 2 else 0)

lemma sum_noiseCoeff_mul_signVal {L : ℕ} (eps p : ℝ) (σ : Fin L → Bool) (l : Fin L) :
    (∑ j : Fin L, noiseCoeff L eps p l j * signVal σ j) =
      -(p * Real.log 2) * centredNoise eps σ l := by
  unfold noiseCoeff centredNoise
  simp_rw [sub_mul, Finset.sum_sub_distrib]
  have h2 : (∑ j : Fin L, (if j = l then p * eps * Real.log 2 else 0) * signVal σ j) =
      (p * eps * Real.log 2) * signVal σ l := by
    have ht : ∀ j : Fin L, (if j = l then p * eps * Real.log 2 else 0) * signVal σ j =
        if j = l then (p * eps * Real.log 2) * signVal σ j else 0 := by
      intro j; split_ifs <;> simp_all
    simp_rw [ht]
    rw [Finset.sum_ite_eq' Finset.univ l (fun j => (p * eps * Real.log 2) * signVal σ j)]
    simp
  rw [h2, ← Finset.mul_sum]
  ring

lemma sum_bool_exp_sign (c : ℝ) :
    (∑ b : Bool, Real.exp (c * (if b then (1 : ℝ) else -1))) = 2 * Real.cosh c := by
  rw [Fintype.sum_bool]
  simp only [Bool.false_eq_true, ite_true, ite_false]
  have h1 : c * (-1 : ℝ) = -c := by ring
  have h2 : c * (1 : ℝ) = c := by ring
  rw [h1, h2, Real.cosh_eq]
  ring

lemma noise_sum_eq {L : ℕ} (hL : 0 < L) (eps p : ℝ) (l : Fin L) :
    (∑ σ : Fin L → Bool, Real.exp (-(p * Real.log 2) * centredNoise eps σ l)) =
      ((2 : ℝ) ^ L) * noiseFactor L eps p := by
  have hexp : ∀ σ : Fin L → Bool,
      Real.exp (-(p * Real.log 2) * centredNoise eps σ l) =
        ∏ j : Fin L, Real.exp (noiseCoeff L eps p l j * (if σ j then (1 : ℝ) else -1)) := by
    intro σ
    rw [← Real.exp_sum]
    congr 1
    exact (sum_noiseCoeff_mul_signVal eps p σ l).symm
  calc (∑ σ : Fin L → Bool, Real.exp (-(p * Real.log 2) * centredNoise eps σ l))
      = ∑ σ : Fin L → Bool, ∏ j : Fin L,
          Real.exp (noiseCoeff L eps p l j * (if σ j then (1 : ℝ) else -1)) :=
        Finset.sum_congr rfl fun σ _ => hexp σ
    _ = ∏ j : Fin L, ∑ b : Bool,
          Real.exp (noiseCoeff L eps p l j * (if b then (1 : ℝ) else -1)) :=
        (Fintype.prod_sum (fun (j : Fin L) (b : Bool) =>
          Real.exp (noiseCoeff L eps p l j * (if b then (1 : ℝ) else -1)))).symm
    _ = ∏ j : Fin L, (2 * Real.cosh (noiseCoeff L eps p l j)) :=
        Finset.prod_congr rfl fun j _ => sum_bool_exp_sign _
    _ = (2 * Real.cosh (p * eps * Real.log 2 * (1 - 1 / (L : ℝ)))) *
          (2 * Real.cosh (p * eps * Real.log 2 / (L : ℝ))) ^ (L - 1) := by
        rw [← Finset.mul_prod_erase Finset.univ
          (fun j : Fin L => 2 * Real.cosh (noiseCoeff L eps p l j)) (Finset.mem_univ l)]
        have hll : noiseCoeff L eps p l l =
            -(p * eps * Real.log 2 * (1 - 1 / (L : ℝ))) := by
          unfold noiseCoeff
          simp only [↓reduceIte]
          have hLne : (L : ℝ) ≠ 0 := by exact_mod_cast hL.ne'
          field_simp
          ring
        have herase : (∏ j ∈ Finset.univ.erase l,
            2 * Real.cosh (noiseCoeff L eps p l j)) =
            (2 * Real.cosh (p * eps * Real.log 2 / (L : ℝ))) ^ (L - 1) := by
          have hcoeff : ∀ j ∈ Finset.univ.erase l,
              noiseCoeff L eps p l j = p * eps * Real.log 2 / (L : ℝ) := by
            intro j hj
            have hjl : j ≠ l := (Finset.mem_erase.mp hj).1
            unfold noiseCoeff
            simp only [hjl, ↓reduceIte]
            simp
          have hprod : (∏ j ∈ Finset.univ.erase l,
                2 * Real.cosh (noiseCoeff L eps p l j)) =
              ∏ _j ∈ Finset.univ.erase l,
                (2 * Real.cosh (p * eps * Real.log 2 / (L : ℝ))) :=
            Finset.prod_congr rfl fun j hj => by rw [hcoeff j hj]
          rw [hprod, Finset.prod_const, Finset.card_erase_of_mem (Finset.mem_univ l),
            Finset.card_univ, Fintype.card_fin]
        rw [hll, Real.cosh_neg, herase]
    _ = ((2 : ℝ) ^ L) * noiseFactor L eps p := by
        unfold noiseFactor
        have h2L : ((2 : ℝ) ^ L) = 2 * (2 : ℝ) ^ (L - 1) := by
          conv_lhs => rw [← Nat.sub_add_cancel hL]
          rw [pow_succ]
          ring
        rw [h2L]
        ring

/-- **Exact finite-support factorization (general L)**:
`E[R(p)] = cosh(p*eps*log2*(1-1/L)) * cosh(p*eps*log2/L)^(L-1) * A(1-p)`,
where `A(t) = (1/L) sum_l 2^(t*u l)`. -/
theorem expectedRatioPatterns_eq_expectedRatio {L : ℕ} (hL : 0 < L)
    (u : Fin L → ℝ) (eps p : ℝ) :
    expectedRatioPatterns u eps p = expectedRatio u eps p := by
  have hLne : (L : ℝ) ≠ 0 := by exact_mod_cast hL.ne'
  have h2ne : ((2 : ℝ) ^ L) ≠ 0 := pow_ne_zero _ (by norm_num)
  unfold expectedRatioPatterns patternRatio expectedRatio signalFactor
  rw [← Finset.sum_div, div_div, Finset.sum_comm]
  have hterm : ∀ (σ : Fin L → Bool) (l : Fin L),
      Real.exp (Real.log 2 * ((1 - p) * u l - p * centredNoise eps σ l)) =
        Real.exp (Real.log 2 * (1 - p) * u l) *
          Real.exp (-(p * Real.log 2) * centredNoise eps σ l) := by
    intro σ l
    rw [← Real.exp_add]
    congr 1
    ring
  simp_rw [hterm, ← Finset.mul_sum, noise_sum_eq hL eps p]
  rw [div_eq_iff (mul_ne_zero hLne h2ne)]
  have hsum : (∑ l : Fin L, Real.exp (Real.log 2 * (1 - p) * u l) *
        (((2 : ℝ) ^ L) * noiseFactor L eps p)) =
      (((2 : ℝ) ^ L) * noiseFactor L eps p) *
        (∑ l : Fin L, Real.exp (Real.log 2 * (1 - p) * u l)) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by ring
  rw [hsum]
  field_simp [hLne]

lemma expectedRatio_pos {L : ℕ} (hL : 0 < L) (u : Fin L → ℝ) (eps p : ℝ) :
    0 < expectedRatio u eps p := by
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  unfold expectedRatio noiseFactor signalFactor
  apply mul_pos
  · exact mul_pos (Real.cosh_pos _) (pow_pos (Real.cosh_pos _) _)
  · exact div_pos (Finset.sum_pos (fun l _ => Real.exp_pos _)
      (Finset.univ_nonempty_iff.mpr ⟨⟨0, hL⟩⟩)) hLpos

lemma signalFactor_zero {L : ℕ} (hL : 0 < L) (u : Fin L → ℝ) :
    signalFactor u 0 = 1 := by
  unfold signalFactor
  have hLne : (L : ℝ) ≠ 0 := by exact_mod_cast hL.ne'
  simp [hLne]

lemma noiseFactor_one_le {L : ℕ} (eps p : ℝ) : 1 ≤ noiseFactor L eps p := by
  unfold noiseFactor
  have h1 : (1 : ℝ) ≤ Real.cosh (p * eps * Real.log 2 * (1 - 1 / (L : ℝ))) :=
    Real.one_le_cosh _
  have h2 : (1 : ℝ) ≤ Real.cosh (p * eps * Real.log 2 / (L : ℝ)) := Real.one_le_cosh _
  calc (1 : ℝ) = 1 * 1 ^ (L - 1) := by simp
    _ ≤ Real.cosh (p * eps * Real.log 2 * (1 - 1 / (L : ℝ))) *
          (Real.cosh (p * eps * Real.log 2 / (L : ℝ))) ^ (L - 1) :=
        mul_le_mul h1 (pow_le_pow_left₀ zero_le_one h2 _) (by simp) (Real.cosh_pos _).le

/-- At `p = 1` the expected ratio is exactly the noise factor (signal factor `A(0)=1`). -/
lemma expectedRatio_at_one {L : ℕ} (hL : 0 < L) (u : Fin L → ℝ) (eps : ℝ) :
    expectedRatio u eps 1 = noiseFactor L eps 1 := by
  unfold expectedRatio
  rw [show (1 : ℝ) - 1 = 0 by ring, signalFactor_zero hL u, mul_one]

lemma noiseFactor_nonneg {L : ℕ} (eps p : ℝ) : 0 ≤ noiseFactor L eps p := by
  unfold noiseFactor
  positivity

/-- Monotonicity of `cosh (e * C)` in `e ≥ 0` for a fixed nonnegative constant `C`. -/
lemma cosh_mul_mono_eps {C e1 e2 : ℝ} (hC : 0 ≤ C) (h1 : 0 ≤ e1) (h12 : e1 ≤ e2) :
    Real.cosh (e1 * C) ≤ Real.cosh (e2 * C) := by
  rw [Real.cosh_le_cosh, abs_of_nonneg (mul_nonneg h1 hC),
    abs_of_nonneg (mul_nonneg (le_trans h1 h12) hC)]
  exact mul_le_mul_of_nonneg_right h12 hC

/-- The noise factor at `p=1` is nondecreasing in `eps` on `[0,∞)` (for `L ≥ 1`). -/
lemma noiseFactor_at_one_mono_eps {L : ℕ} (hL : 0 < L) {e1 e2 : ℝ}
    (h1 : 0 ≤ e1) (h12 : e1 ≤ e2) :
    noiseFactor L e1 1 ≤ noiseFactor L e2 1 := by
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  have hL1 : (1 : ℝ) ≤ (L : ℝ) := by exact_mod_cast hL
  have hlog2 : (0 : ℝ) ≤ Real.log 2 := (Real.log_pos (by norm_num)).le
  have hC1 : (0 : ℝ) ≤ Real.log 2 * (1 - 1 / (L : ℝ)) := by
    apply mul_nonneg hlog2
    have hle : (1 : ℝ) / (L : ℝ) ≤ 1 := by
      rw [div_le_one hLpos]; exact hL1
    linarith
  have hC2 : (0 : ℝ) ≤ Real.log 2 / (L : ℝ) := div_nonneg hlog2 hLpos.le
  have step1 : Real.cosh (e1 * (Real.log 2 * (1 - 1 / (L : ℝ)))) ≤
      Real.cosh (e2 * (Real.log 2 * (1 - 1 / (L : ℝ)))) :=
    cosh_mul_mono_eps hC1 h1 h12
  have step2 : Real.cosh (e1 * (Real.log 2 / (L : ℝ))) ≤
      Real.cosh (e2 * (Real.log 2 / (L : ℝ))) :=
    cosh_mul_mono_eps hC2 h1 h12
  unfold noiseFactor
  have e1' : (1 : ℝ) * e1 * Real.log 2 * (1 - 1 / (L : ℝ)) =
      e1 * (Real.log 2 * (1 - 1 / (L : ℝ))) := by ring
  have e2' : (1 : ℝ) * e2 * Real.log 2 * (1 - 1 / (L : ℝ)) =
      e2 * (Real.log 2 * (1 - 1 / (L : ℝ))) := by ring
  have e1'' : (1 : ℝ) * e1 * Real.log 2 / (L : ℝ) = e1 * (Real.log 2 / (L : ℝ)) := by ring
  have e2'' : (1 : ℝ) * e2 * Real.log 2 / (L : ℝ) = e2 * (Real.log 2 / (L : ℝ)) := by ring
  rw [e1', e2', e1'', e2'']
  exact mul_le_mul step1 (pow_le_pow_left₀ (Real.cosh_pos _).le step2 _)
    (pow_nonneg (Real.cosh_pos _).le _) (Real.cosh_pos _).le

/-! ### The `L = 2` specialization -/

lemma signalFactor_fin2 (d t : ℝ) :
    signalFactor ![d, -d] t = Real.cosh (Real.log 2 * t * d) := by
  unfold signalFactor
  rw [Fin.sum_univ_two]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
  have hneg : Real.log 2 * t * -d = -(Real.log 2 * t * d) := by ring
  rw [hneg, Real.cosh_eq]
  push_cast
  ring

lemma noiseFactor_fin2 (eps p : ℝ) :
    noiseFactor 2 eps p = (Real.cosh (p * eps * Real.log 2 / 2)) ^ 2 := by
  unfold noiseFactor
  norm_num only [Nat.cast_ofNat]
  have harg : p * eps * Real.log 2 * (1 / 2 : ℝ) = p * eps * Real.log 2 / 2 := by ring
  rw [harg, pow_one, pow_two]

/-- The exact `L=2` expected ratio: `cosh((1-p) log2*d) * cosh(p*eps*log2/2)^2`. -/
noncomputable def fin2Ratio (d eps p : ℝ) : ℝ :=
  Real.cosh ((1 - p) * (Real.log 2 * d)) * (Real.cosh (p * (eps * Real.log 2 / 2))) ^ 2

lemma expectedRatio_fin2 (d eps p : ℝ) :
    expectedRatio ![d, -d] eps p = fin2Ratio d eps p := by
  unfold expectedRatio fin2Ratio
  rw [noiseFactor_fin2, signalFactor_fin2]
  have e1 : Real.log 2 * (1 - p) * d = (1 - p) * (Real.log 2 * d) := by ring
  have e2 : p * eps * Real.log 2 / 2 = p * (eps * Real.log 2 / 2) := by ring
  rw [e1, e2]
  ring

lemma expectedRatioPatterns_fin2 (d eps p : ℝ) :
    expectedRatioPatterns ![d, -d] eps p = fin2Ratio d eps p :=
  (expectedRatioPatterns_eq_expectedRatio (by norm_num) _ _ _).trans
    (expectedRatio_fin2 d eps p)

/-! ### `tanh` facts needed for the first-order condition -/

lemma tanh_strictMono : StrictMono Real.tanh := by
  have htanh_eq : Real.tanh = fun x : ℝ => Real.sinh x / Real.cosh x :=
    funext fun x => Real.tanh_eq_sinh_div_cosh x
  apply strictMono_of_deriv_pos
  intro x
  have hd : HasDerivAt (fun y : ℝ => Real.sinh y / Real.cosh y)
      ((Real.cosh x * Real.cosh x - Real.sinh x * Real.sinh x) / Real.cosh x ^ 2) x :=
    (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) (Real.cosh_pos x).ne'
  rw [htanh_eq, hd.deriv]
  have hnum : Real.cosh x * Real.cosh x - Real.sinh x * Real.sinh x = 1 := by
    rw [← pow_two (Real.cosh x), ← pow_two (Real.sinh x)]
    exact Real.cosh_sq_sub_sinh_sq x
  rw [hnum]
  positivity

lemma tanh_pos_of_pos {x : ℝ} (hx : 0 < x) : 0 < Real.tanh x := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_pos (Real.sinh_pos_iff.mpr hx) (Real.cosh_pos x)

lemma tanh_nonneg_of_nonneg {x : ℝ} (hx : 0 ≤ x) : 0 ≤ Real.tanh x := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_nonneg (Real.sinh_nonneg_iff.mpr hx) (Real.cosh_pos x).le

lemma tanh_neg_of_neg {x : ℝ} (hx : x < 0) : Real.tanh x < 0 := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_neg_of_neg_of_pos (Real.sinh_neg_iff.mpr hx) (Real.cosh_pos x)

lemma tanh_lt_one (x : ℝ) : Real.tanh x < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, div_lt_one (Real.cosh_pos x), Real.sinh_eq, Real.cosh_eq]
  have h := Real.exp_pos (-x)
  linarith

lemma abs_tanh_le_one (x : ℝ) : |Real.tanh x| ≤ 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, abs_div, abs_of_pos (Real.cosh_pos x)]
  rw [div_le_one (Real.cosh_pos x)]
  rcases le_total x 0 with hx | hx
  · have h1 : Real.sinh x ≤ 0 := Real.sinh_nonpos_iff.mpr hx
    rw [abs_of_nonpos h1]
    rw [Real.sinh_eq, Real.cosh_eq]
    have h := Real.exp_pos x
    linarith
  · rw [abs_of_nonneg (Real.sinh_nonneg_iff.mpr hx), Real.sinh_eq, Real.cosh_eq]
    have h := Real.exp_pos (-x)
    linarith

lemma continuous_tanh : Continuous Real.tanh := by
  have htanh_eq : Real.tanh = fun x : ℝ => Real.sinh x / Real.cosh x :=
    funext fun x => Real.tanh_eq_sinh_div_cosh x
  rw [htanh_eq]
  exact Real.continuous_sinh.div Real.continuous_cosh (fun x => (Real.cosh_pos x).ne')

/-! ### Derivative and exact minimizer for `L = 2` -/

/-- Divided log-derivative for `L=2` (derivative of `log fin2Ratio` divided by `log 2`). -/
noncomputable def fin2LogDerivDiv (d eps p : ℝ) : ℝ :=
  eps * Real.tanh (p * (eps * Real.log 2 / 2)) - d * Real.tanh ((1 - p) * (Real.log 2 * d))

lemma hasDerivAt_fin2Ratio (d eps p : ℝ) :
    HasDerivAt (fun q : ℝ => fin2Ratio d eps q)
      (fin2Ratio d eps p * (Real.log 2 * fin2LogDerivDiv d eps p)) p := by
  have hinner1 : HasDerivAt (fun q : ℝ => (1 - q) * (Real.log 2 * d))
      (-(Real.log 2 * d)) p := by
    have h := ((hasDerivAt_id p).const_sub (1 : ℝ)).mul_const (Real.log 2 * d)
    simpa using h
  have h1 := hinner1.cosh
  have hinner2 : HasDerivAt (fun q : ℝ => q * (eps * Real.log 2 / 2))
      (eps * Real.log 2 / 2) p := by
    simpa using (hasDerivAt_id p).mul_const (eps * Real.log 2 / 2)
  have h2 := (hinner2.cosh).pow 2
  have hprod := h1.mul h2
  convert hprod using 1
  · funext q
    rfl
  · unfold fin2Ratio fin2LogDerivDiv
    simp only [Real.tanh_eq_sinh_div_cosh, Pi.pow_apply]
    have hc1 : Real.cosh ((1 - p) * (Real.log 2 * d)) ≠ 0 :=
      (Real.cosh_pos _).ne'
    have hc2 : Real.cosh (p * (eps * Real.log 2 / 2)) ≠ 0 :=
      (Real.cosh_pos _).ne'
    field_simp [hc1, hc2]
    ring

/-- The signal term `d * tanh((1-p) log2 d)` is strictly decreasing in `p` (for `d ≠ 0`). -/
lemma signal_term_strictAnti {d : ℝ} (hd : d ≠ 0) {x y : ℝ} (hxy : x < y) :
    d * Real.tanh ((1 - y) * (Real.log 2 * d)) < d * Real.tanh ((1 - x) * (Real.log 2 * d)) := by
  have hlog2 : (0 : ℝ) < Real.log 2 := Real.log_pos (by norm_num)
  rcases lt_or_gt_of_ne hd with hdneg | hdpos
  · have hA : Real.log 2 * d < 0 := mul_neg_of_pos_of_neg hlog2 hdneg
    have harg : (1 - x) * (Real.log 2 * d) < (1 - y) * (Real.log 2 * d) :=
      mul_lt_mul_of_neg_right (by linarith : (1 : ℝ) - y < 1 - x) hA
    exact mul_lt_mul_of_neg_left (tanh_strictMono harg) hdneg
  · have hA : (0 : ℝ) < Real.log 2 * d := mul_pos hlog2 hdpos
    have harg : (1 - y) * (Real.log 2 * d) < (1 - x) * (Real.log 2 * d) :=
      mul_lt_mul_of_pos_right (by linarith : (1 : ℝ) - y < 1 - x) hA
    exact mul_lt_mul_of_pos_left (tanh_strictMono harg) hdpos

/-- The divided log-derivative is strictly increasing in `p` (for `d ≠ 0`, `eps > 0`). -/
lemma fin2LogDerivDiv_strictMono {d eps : ℝ} (hd : d ≠ 0) (heps : 0 < eps) :
    StrictMono (fin2LogDerivDiv d eps) := by
  intro x y hxy
  have hlog2 : (0 : ℝ) < Real.log 2 := Real.log_pos (by norm_num)
  have hB : (0 : ℝ) < eps * Real.log 2 / 2 := by positivity
  have ht1 : eps * Real.tanh (x * (eps * Real.log 2 / 2)) <
      eps * Real.tanh (y * (eps * Real.log 2 / 2)) :=
    mul_lt_mul_of_pos_left
      (tanh_strictMono (mul_lt_mul_of_pos_right hxy hB)) heps
  have ht2 := signal_term_strictAnti hd hxy
  unfold fin2LogDerivDiv
  linarith

lemma fin2LogDerivDiv_zero_neg {d eps : ℝ} (hd : d ≠ 0) :
    fin2LogDerivDiv d eps 0 < 0 := by
  have hlog2 : (0 : ℝ) < Real.log 2 := Real.log_pos (by norm_num)
  have hpos : 0 < d * Real.tanh (Real.log 2 * d) := by
    rcases lt_or_gt_of_ne hd with hdneg | hdpos
    · exact mul_pos_of_neg_of_neg hdneg
        (tanh_neg_of_neg (mul_neg_of_pos_of_neg hlog2 hdneg))
    · exact mul_pos hdpos (tanh_pos_of_pos (mul_pos hlog2 hdpos))
  unfold fin2LogDerivDiv
  simp only [zero_mul, Real.tanh_zero, mul_zero, sub_zero, zero_sub]
  have harg : (1 : ℝ) * (Real.log 2 * d) = Real.log 2 * d := by ring
  rw [harg]
  linarith

lemma fin2LogDerivDiv_one_pos {d eps : ℝ} (heps : 0 < eps) :
    0 < fin2LogDerivDiv d eps 1 := by
  have hlog2 : (0 : ℝ) < Real.log 2 := Real.log_pos (by norm_num)
  have hB : (0 : ℝ) < eps * Real.log 2 / 2 := by positivity
  unfold fin2LogDerivDiv
  simp only [sub_self, zero_mul, Real.tanh_zero, mul_zero, sub_zero, one_mul]
  exact mul_pos heps (tanh_pos_of_pos hB)

lemma convexOn_fin2Ratio (d eps : ℝ) :
    ConvexOn ℝ univ (fun p : ℝ => fin2Ratio d eps p) := by
  have h := convexOn_expectedRatioPatterns (L := 2) (by norm_num) ![d, -d] eps
  have hfun : expectedRatioPatterns ![d, -d] eps = fun p : ℝ => fin2Ratio d eps p :=
    funext fun p => expectedRatioPatterns_fin2 d eps p
  rwa [hfun] at h

/-- **Exact L=2 minimizer**: for `d ≠ 0` and `eps > 0` there is a unique interior
minimizer `p* ∈ (0,1)` of `fin2Ratio`, characterized by
`eps * tanh(p* * eps * log2/2) = d * tanh((1-p*) * log2 * d)`. -/
theorem existsUnique_fin2_minimizer {d eps : ℝ} (hd : d ≠ 0) (heps : 0 < eps) :
    ∃! pStar : ℝ, pStar ∈ Set.Ioo (0 : ℝ) 1 ∧ fin2LogDerivDiv d eps pStar = 0 ∧
      ∀ p : ℝ, fin2Ratio d eps pStar ≤ fin2Ratio d eps p := by
  have hcont : Continuous (fin2LogDerivDiv d eps) := by
    unfold fin2LogDerivDiv
    exact (continuous_const.mul
      (continuous_tanh.comp (continuous_id.mul continuous_const))).sub
      (continuous_const.mul
        (continuous_tanh.comp ((continuous_const.sub continuous_id).mul
          continuous_const)))
  have hg0 : fin2LogDerivDiv d eps 0 < 0 := fin2LogDerivDiv_zero_neg hd
  have hg1 : 0 < fin2LogDerivDiv d eps 1 := fin2LogDerivDiv_one_pos heps
  have hmem : (0 : ℝ) ∈ Set.Icc (fin2LogDerivDiv d eps 0) (fin2LogDerivDiv d eps 1) :=
    ⟨hg0.le, hg1.le⟩
  obtain ⟨pStar, hpIcc, hproot⟩ :=
    intermediate_value_Icc (zero_le_one : (0 : ℝ) ≤ 1) hcont.continuousOn hmem
  have hp0 : pStar ≠ 0 := by
    intro h
    rw [h] at hproot
    linarith
  have hp1 : pStar ≠ 1 := by
    intro h
    rw [h] at hproot
    linarith
  have hpIoo : pStar ∈ Set.Ioo (0 : ℝ) 1 :=
    ⟨lt_of_le_of_ne hpIcc.1 (Ne.symm hp0), lt_of_le_of_ne hpIcc.2 hp1⟩
  have hderiv0 : HasDerivAt (fun q : ℝ => fin2Ratio d eps q) 0 pStar := by
    have h := hasDerivAt_fin2Ratio d eps pStar
    rw [hproot] at h
    simpa using h
  have hmin : ∀ p : ℝ, fin2Ratio d eps pStar ≤ fin2Ratio d eps p := by
    intro p
    have hconv := convexOn_fin2Ratio d eps
    rcases lt_trichotomy p pStar with hlt | heq | hgt
    · have hs := hconv.slope_le_of_hasDerivAt (mem_univ p) (mem_univ pStar) hlt hderiv0
      exact (slope_nonpos_iff_of_le hlt.le).mp hs
    · rw [heq]
    · have hs := hconv.le_slope_of_hasDerivAt (mem_univ pStar) (mem_univ p) hgt hderiv0
      exact (slope_nonneg_iff_of_le hgt.le).mp hs
  refine ⟨pStar, ⟨hpIoo, hproot, hmin⟩, ?_⟩
  intro q hq
  exact (fin2LogDerivDiv_strictMono hd heps).injective (hq.2.1.trans hproot.symm)

/-- The exact L=2 minimizer (as a pattern expectation) is interior, unique, and global. -/
theorem existsUnique_fin2_expectedRatioPatterns_minimizer {d eps : ℝ}
    (hd : d ≠ 0) (heps : 0 < eps) :
    ∃! pStar : ℝ, pStar ∈ Set.Ioo (0 : ℝ) 1 ∧
      ∀ p : ℝ, expectedRatioPatterns ![d, -d] eps pStar ≤
        expectedRatioPatterns ![d, -d] eps p := by
  obtain ⟨pStar, hp, huniq⟩ := existsUnique_fin2_minimizer hd heps
  refine ⟨pStar, ⟨hp.1, fun p => by
    rw [expectedRatioPatterns_fin2, expectedRatioPatterns_fin2]
    exact hp.2.2 p⟩, ?_⟩
  intro q hq
  apply huniq
  refine ⟨hq.1, ?_, fun p => ?_⟩
  · -- the equation for q follows from Fermat; instead reuse uniqueness via the root:
    -- q is a global minimizer of fin2Ratio, hence its derivative vanishes
    have hderivq : HasDerivAt (fun r : ℝ => fin2Ratio d eps r)
        (fin2Ratio d eps q * (Real.log 2 * fin2LogDerivDiv d eps q)) q :=
      hasDerivAt_fin2Ratio d eps q
    have hlocmin : IsLocalMin (fun r : ℝ => fin2Ratio d eps r) q := by
      apply Filter.Eventually.of_forall
      intro r
      have hqr : fin2Ratio d eps q ≤ fin2Ratio d eps r := by
        have := hq.2 r
        rwa [expectedRatioPatterns_fin2, expectedRatioPatterns_fin2] at this
      exact hqr
    have hder0 := hlocmin.hasDerivAt_eq_zero hderivq
    have hpos : (0 : ℝ) < fin2Ratio d eps q := by
      unfold fin2Ratio
      positivity
    have hlog2 : (0 : ℝ) < Real.log 2 := Real.log_pos (by norm_num)
    have : Real.log 2 * fin2LogDerivDiv d eps q = 0 := by
      rcases mul_eq_zero.mp hder0 with h | h
      · exact absurd h (ne_of_gt hpos)
      · exact h
    exact (mul_eq_zero.mp this).resolve_left (ne_of_gt hlog2)
  · have := hq.2 p
    rwa [expectedRatioPatterns_fin2, expectedRatioPatterns_fin2] at this

/-- **Antitonicity in eps (exact L=2)**: larger noise gives a smaller optimal exponent. -/
lemma fin2_root_antitone_eps {d e1 e2 p1 p2 : ℝ} (hd : d ≠ 0)
    (he1 : 0 < e1) (h12 : e1 ≤ e2)
    (hp1 : p1 ∈ Set.Ioo (0 : ℝ) 1) (_hp2 : p2 ∈ Set.Ioo (0 : ℝ) 1)
    (hr1 : fin2LogDerivDiv d e1 p1 = 0) (hr2 : fin2LogDerivDiv d e2 p2 = 0) :
    p2 ≤ p1 := by
  by_contra hcon
  push Not at hcon
  have he2 : (0 : ℝ) < e2 := lt_of_lt_of_le he1 h12
  have hlog2 : (0 : ℝ) < Real.log 2 := Real.log_pos (by norm_num)
  unfold fin2LogDerivDiv at hr1 hr2
  have eq1 : e1 * Real.tanh (p1 * (e1 * Real.log 2 / 2)) =
      d * Real.tanh ((1 - p1) * (Real.log 2 * d)) := by linarith [sub_eq_zero.mp hr1]
  have eq2 : e2 * Real.tanh (p2 * (e2 * Real.log 2 / 2)) =
      d * Real.tanh ((1 - p2) * (Real.log 2 * d)) := by linarith [sub_eq_zero.mp hr2]
  have hargle : p1 * (e1 * Real.log 2 / 2) ≤ p1 * (e2 * Real.log 2 / 2) := by
    apply mul_le_mul_of_nonneg_left _ hp1.1.le
    have hmul : e1 * Real.log 2 ≤ e2 * Real.log 2 :=
      mul_le_mul_of_nonneg_right h12 hlog2.le
    linarith
  have ht1nn : (0 : ℝ) ≤ Real.tanh (p1 * (e1 * Real.log 2 / 2)) :=
    tanh_nonneg_of_nonneg (mul_nonneg hp1.1.le
      (div_nonneg (mul_nonneg he1.le hlog2.le) (by norm_num)))
  have hT1 : e1 * Real.tanh (p1 * (e1 * Real.log 2 / 2)) ≤
      e2 * Real.tanh (p1 * (e2 * Real.log 2 / 2)) :=
    mul_le_mul h12 (tanh_strictMono.monotone hargle) ht1nn he2.le
  have hB2 : (0 : ℝ) < e2 * Real.log 2 / 2 := div_pos (mul_pos he2 hlog2) (by norm_num)
  have hT2 : e2 * Real.tanh (p1 * (e2 * Real.log 2 / 2)) <
      e2 * Real.tanh (p2 * (e2 * Real.log 2 / 2)) :=
    mul_lt_mul_of_pos_left
      (tanh_strictMono (mul_lt_mul_of_pos_right hcon hB2)) he2
  have hD := signal_term_strictAnti hd hcon
  linarith

/-! ### Limiting cases for the exact objective -/

lemma noiseFactor_zero_eps (L : ℕ) (p : ℝ) : noiseFactor L 0 p = 1 := by
  unfold noiseFactor
  simp

lemma signalFactor_ge_one_of_sum_zero {L : ℕ} (hL : 0 < L) {u : Fin L → ℝ}
    (hu : ∑ l : Fin L, u l = 0) (t : ℝ) :
    1 ≤ signalFactor u t := by
  have hLne : (L : ℝ) ≠ 0 := by exact_mod_cast hL.ne'
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  have hw_sum : (∑ _i : Fin L, (1 : ℝ) / (L : ℝ)) = 1 := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have h := strictConvexOn_exp.convexOn.map_sum_le
    (t := (Finset.univ : Finset (Fin L))) (w := fun _ : Fin L => (1 : ℝ) / (L : ℝ))
    (p := fun l : Fin L => Real.log 2 * t * u l)
    (fun i _ => by positivity) hw_sum (fun i _ => Set.mem_univ _)
  have hsum0 : (∑ i : Fin L, ((1 : ℝ) / (L : ℝ)) • (Real.log 2 * t * u i)) = 0 := by
    have h2 : (∑ i : Fin L, Real.log 2 * t * u i) = 0 := by
      rw [← Finset.mul_sum, hu]
      simp
    have h1 : (∑ i : Fin L, ((1 : ℝ) / (L : ℝ)) • (Real.log 2 * t * u i)) =
        ((1 : ℝ) / (L : ℝ)) * (∑ i : Fin L, Real.log 2 * t * u i) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by rw [smul_eq_mul]
    rw [h1, h2]
    simp
  have hrhs : (∑ i : Fin L, ((1 : ℝ) / (L : ℝ)) • Real.exp (Real.log 2 * t * u i)) =
      signalFactor u t := by
    unfold signalFactor
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun i _ => by rw [smul_eq_mul, one_div_mul_eq_div]
  rw [hsum0, Real.exp_zero, hrhs] at h
  exact h

/-- **Centre case `eps = 0` (general L)**: the oracle exponent `p = 1` is a global
minimizer of the expected ratio (value `1`), for centred signals. -/
theorem expectedRatioPatterns_eps_zero_min {L : ℕ} (hL : 0 < L) {u : Fin L → ℝ}
    (hu : ∑ l : Fin L, u l = 0) (p : ℝ) :
    expectedRatioPatterns u 0 1 ≤ expectedRatioPatterns u 0 p := by
  rw [expectedRatioPatterns_eq_expectedRatio hL, expectedRatioPatterns_eq_expectedRatio hL]
  unfold expectedRatio
  rw [noiseFactor_zero_eps, noiseFactor_zero_eps, (show (1 : ℝ) - 1 = 0 by ring),
    signalFactor_zero hL u, one_mul, one_mul]
  exact signalFactor_ge_one_of_sum_zero hL hu (1 - p)

/-- **Centre case `eps = 0` (L=2, uniqueness)**: `p = 1` is the unique minimizer. -/
theorem fin2_eps_zero_unique_minimizer {d : ℝ} (hd : d ≠ 0) :
    ∀ p : ℝ, fin2Ratio d 0 1 ≤ fin2Ratio d 0 p ∧
      (fin2Ratio d 0 p = fin2Ratio d 0 1 → p = 1) := by
  have hlog2 : (0 : ℝ) < Real.log 2 := Real.log_pos (by norm_num)
  have hAge : Real.log 2 * d ≠ 0 := mul_ne_zero hlog2.ne' hd
  have h0 : ∀ q : ℝ, fin2Ratio d 0 q = Real.cosh ((1 - q) * (Real.log 2 * d)) := by
    intro q
    simp [fin2Ratio]
  intro p
  rw [h0 p, h0 1]
  constructor
  · have e : (1 : ℝ) - 1 = 0 := by ring
    rw [e]
    simp only [zero_mul, Real.cosh_zero]
    exact Real.one_le_cosh _
  · intro h
    simp only [sub_self, zero_mul, Real.cosh_zero] at h
    have hzero : (1 - p) * (Real.log 2 * d) = 0 := by
      by_contra hne
      have hlt := Real.one_lt_cosh.mpr hne
      linarith
    rcases mul_eq_zero.mp hzero with h1 | h2
    · linarith
    · exact absurd h2 hAge

/-- **Large-eps exact L=2 bound**: any root `p` of the first-order equation with
`eps ≥ 1` and `|d| < eps * tanh(δ log2/2)` satisfies `p < δ` (so `p*(eps) → 0`). -/
lemma fin2_root_lt_of_large_eps {d eps p δ : ℝ} (_hd : d ≠ 0) (_hδ : 0 < δ)
    (hp : 0 < p) (hr : fin2LogDerivDiv d eps p = 0) (heps : 1 ≤ eps)
    (hlarge : |d| < eps * Real.tanh (δ * (Real.log 2 / 2))) :
    p < δ := by
  by_contra hge
  push Not at hge
  have hlog2 : (0 : ℝ) < Real.log 2 := Real.log_pos (by norm_num)
  unfold fin2LogDerivDiv at hr
  have eq : eps * Real.tanh (p * (eps * Real.log 2 / 2)) =
      d * Real.tanh ((1 - p) * (Real.log 2 * d)) := by linarith [sub_eq_zero.mp hr]
  have hRHS : d * Real.tanh ((1 - p) * (Real.log 2 * d)) ≤ |d| := by
    calc d * Real.tanh ((1 - p) * (Real.log 2 * d))
        ≤ |d * Real.tanh ((1 - p) * (Real.log 2 * d))| := le_abs_self _
      _ = |d| * |Real.tanh ((1 - p) * (Real.log 2 * d))| := abs_mul _ _
      _ ≤ |d| * 1 := mul_le_mul_of_nonneg_left (abs_tanh_le_one _) (abs_nonneg d)
      _ = |d| := mul_one _
  have hpe : δ ≤ p * eps := by
    have h := mul_le_mul hge heps (by norm_num : (0 : ℝ) ≤ 1) hp.le
    simpa using h
  have harg : δ * (Real.log 2 / 2) ≤ p * (eps * Real.log 2 / 2) := by
    have hmul := mul_le_mul_of_nonneg_right hpe (div_nonneg hlog2.le (by norm_num : (0:ℝ) ≤ 2))
    linarith
  have hLHS : eps * Real.tanh (δ * (Real.log 2 / 2)) ≤
      eps * Real.tanh (p * (eps * Real.log 2 / 2)) :=
    mul_le_mul_of_nonneg_left (tanh_strictMono.monotone harg) (by linarith)
  linarith

/-! ### Centred-noise second moment over the sign cube -/

/-- Flip the sign at one coordinate: an involution of the pattern cube. -/
noncomputable def flipAtEquiv {L : ℕ} (l : Fin L) : (Fin L → Bool) ≃ (Fin L → Bool) where
  toFun σ := Function.update σ l (!(σ l))
  invFun σ := Function.update σ l (!(σ l))
  left_inv σ := by
    funext k
    by_cases hk : k = l <;> simp [hk]
  right_inv σ := by
    funext k
    by_cases hk : k = l <;> simp [hk]

lemma signVal_sq {L : ℕ} (σ : Fin L → Bool) (l : Fin L) : (signVal σ l) ^ 2 = 1 := by
  unfold signVal
  split_ifs <;> simp

lemma signVal_flipAt_self {L : ℕ} (l : Fin L) (σ : Fin L → Bool) :
    signVal (flipAtEquiv l σ) l = -signVal σ l := by
  cases hb : σ l <;> simp [signVal, hb, flipAtEquiv, Function.update_self]

lemma signVal_flipAt_ne {L : ℕ} {l j : Fin L} (h : j ≠ l) (σ : Fin L → Bool) :
    signVal (flipAtEquiv l σ) j = signVal σ j := by
  simp [signVal, flipAtEquiv, Function.update_of_ne h]

lemma sum_signVal_mul_of_ne {L : ℕ} {l j : Fin L} (h : j ≠ l) :
    (∑ σ : Fin L → Bool, signVal σ l * signVal σ j) = 0 := by
  have hsum := Equiv.sum_comp (flipAtEquiv l)
    (fun σ : Fin L → Bool => signVal σ l * signVal σ j)
  have hneg : ∀ σ : Fin L → Bool,
      signVal (flipAtEquiv l σ) l * signVal (flipAtEquiv l σ) j =
        -(signVal σ l * signVal σ j) := by
    intro σ
    rw [signVal_flipAt_self, signVal_flipAt_ne h]
    ring
  simp_rw [hneg, Finset.sum_neg_distrib] at hsum
  linarith

lemma sum_signVal_mul {L : ℕ} (i j : Fin L) :
    (∑ σ : Fin L → Bool, signVal σ i * signVal σ j) =
      if i = j then ((2 : ℝ) ^ L) else 0 := by
  by_cases h : i = j
  · subst h
    simp only [↓reduceIte]
    have h1 : ∀ σ : Fin L → Bool, signVal σ i * signVal σ i = 1 := by
      intro σ
      rw [← pow_two]
      exact signVal_sq σ i
    simp_rw [h1]
    simp
  · simp only [h, ↓reduceIte]
    exact sum_signVal_mul_of_ne (Ne.symm h)

lemma sum_sq_sum_signVal {L : ℕ} :
    (∑ σ : Fin L → Bool, (∑ j : Fin L, signVal σ j) ^ 2) = (L : ℝ) * (2 : ℝ) ^ L := by
  have hexp : ∀ σ : Fin L → Bool, (∑ j : Fin L, signVal σ j) ^ 2 =
      ∑ i : Fin L, ∑ j : Fin L, signVal σ i * signVal σ j := by
    intro σ
    rw [pow_two, Finset.sum_mul_sum]
  rw [Finset.sum_congr rfl fun σ _ => hexp σ, Finset.sum_comm]
  have hi : ∀ i : Fin L, (∑ σ : Fin L → Bool, ∑ j : Fin L, signVal σ i * signVal σ j) =
      ((2 : ℝ) ^ L) := by
    intro i
    rw [Finset.sum_comm]
    simp_rw [sum_signVal_mul, Finset.sum_ite_eq]
    simp
  simp_rw [hi]
  simp [Finset.sum_const, nsmul_eq_mul]

lemma sum_signVal_mul_sum_signVal {L : ℕ} (l : Fin L) :
    (∑ σ : Fin L → Bool, signVal σ l * (∑ j : Fin L, signVal σ j)) = ((2 : ℝ) ^ L) := by
  have h1 : ∀ σ : Fin L → Bool, signVal σ l * (∑ j : Fin L, signVal σ j) =
      ∑ j : Fin L, signVal σ l * signVal σ j := fun σ => Finset.mul_sum _ _ _
  simp_rw [h1]
  rw [Finset.sum_comm]
  simp_rw [sum_signVal_mul, Finset.sum_ite_eq]
  simp

/-- **Centred-noise second moment**: `sum_sigma (v_l sigma)^2 = 2^L * eps^2 * (1 - 1/L)`,
i.e. the uniform-pattern average of `v_l^2` is `eps^2 (1 - 1/L)`. -/
lemma sum_centredNoise_sq {L : ℕ} (hL : 0 < L) (eps : ℝ) (l : Fin L) :
    (∑ σ : Fin L → Bool, (centredNoise eps σ l) ^ 2) =
      ((2 : ℝ) ^ L) * (eps ^ 2 * (1 - 1 / (L : ℝ))) := by
  have hLne : (L : ℝ) ≠ 0 := by exact_mod_cast hL.ne'
  have hexp : ∀ σ : Fin L → Bool, (centredNoise eps σ l) ^ 2 =
      eps ^ 2 * ((signVal σ l) ^ 2 -
        (2 : ℝ) * (signVal σ l * ((∑ j : Fin L, signVal σ j) / (L : ℝ))) +
        ((∑ j : Fin L, signVal σ j) / (L : ℝ)) ^ 2) := by
    intro σ
    unfold centredNoise
    ring
  have hA : (∑ σ : Fin L → Bool, (signVal σ l) ^ 2) = ((2 : ℝ) ^ L) := by
    simp_rw [signVal_sq]
    simp
  have hB : (∑ σ : Fin L → Bool,
        (2 : ℝ) * (signVal σ l * ((∑ j : Fin L, signVal σ j) / (L : ℝ)))) =
      (2 : ℝ) / (L : ℝ) * ((2 : ℝ) ^ L) := by
    have hterm : ∀ σ : Fin L → Bool,
        (2 : ℝ) * (signVal σ l * ((∑ j : Fin L, signVal σ j) / (L : ℝ))) =
          ((2 : ℝ) / (L : ℝ)) * (signVal σ l * (∑ j : Fin L, signVal σ j)) := fun σ => by ring
    simp_rw [hterm, ← Finset.mul_sum, sum_signVal_mul_sum_signVal]
  have hC : (∑ σ : Fin L → Bool, ((∑ j : Fin L, signVal σ j) / (L : ℝ)) ^ 2) =
      ((2 : ℝ) ^ L) / (L : ℝ) := by
    have hterm : ∀ σ : Fin L → Bool, ((∑ j : Fin L, signVal σ j) / (L : ℝ)) ^ 2 =
        (((L : ℝ) ^ 2)⁻¹) * ((∑ j : Fin L, signVal σ j) ^ 2) := fun σ => by ring
    simp_rw [hterm, ← Finset.mul_sum, sum_sq_sum_signVal]
    field_simp [hLne]
  calc (∑ σ : Fin L → Bool, (centredNoise eps σ l) ^ 2)
      = eps ^ 2 * (∑ σ : Fin L → Bool, ((signVal σ l) ^ 2 -
          (2 : ℝ) * (signVal σ l * ((∑ j : Fin L, signVal σ j) / (L : ℝ))) +
          ((∑ j : Fin L, signVal σ j) / (L : ℝ)) ^ 2)) := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun σ _ => hexp σ
    _ = eps ^ 2 * ((∑ σ : Fin L → Bool, (signVal σ l) ^ 2) -
          (∑ σ : Fin L → Bool,
            (2 : ℝ) * (signVal σ l * ((∑ j : Fin L, signVal σ j) / (L : ℝ)))) +
          (∑ σ : Fin L → Bool, ((∑ j : Fin L, signVal σ j) / (L : ℝ)) ^ 2)) := by
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
    _ = ((2 : ℝ) ^ L) * (eps ^ 2 * (1 - 1 / (L : ℝ))) := by
        rw [hA, hB, hC]
        field_simp [hLne]
        ring

/-- Uniform-average form of the centred-noise second moment. -/
lemma centredNoise_sq_average {L : ℕ} (hL : 0 < L) (eps : ℝ) (l : Fin L) :
    (∑ σ : Fin L → Bool, (centredNoise eps σ l) ^ 2) / ((2 : ℝ) ^ L) =
      eps ^ 2 * (1 - 1 / (L : ℝ)) := by
  have h2ne : ((2 : ℝ) ^ L) ≠ 0 := pow_ne_zero _ (by norm_num)
  rw [sum_centredNoise_sq hL eps l, mul_div_cancel_left₀ _ h2ne]

/-! ### The quadratic (Wiener) surrogate and its exact minimizer -/

/-- Quadratic surrogate `(1-p)^2 * s + p^2 * τ` (second-order law of `log E[R(p)]`). -/
noncomputable def quadObjective (s τ p : ℝ) : ℝ :=
  (1 - p) ^ 2 * s + p ^ 2 * τ

/-- Wiener shrinkage exponent `s / (s + τ)`. -/
noncomputable def wienerShrinkage (s τ : ℝ) : ℝ :=
  s / (s + τ)

lemma quadObjective_eq_complete_square {s τ : ℝ} (h : s + τ ≠ 0) (p : ℝ) :
    quadObjective s τ p =
      (s + τ) * (p - wienerShrinkage s τ) ^ 2 + s * τ / (s + τ) := by
  unfold quadObjective wienerShrinkage
  field_simp [h]
  ring

/-- The Wiener exponent globally minimizes the quadratic surrogate. -/
theorem wiener_minimizes_quad {s τ : ℝ} (_hs : 0 ≤ s) (_hτ : 0 ≤ τ)
    (hpos : 0 < s + τ) (p : ℝ) :
    quadObjective s τ (wienerShrinkage s τ) ≤ quadObjective s τ p := by
  rw [quadObjective_eq_complete_square hpos.ne' (wienerShrinkage s τ),
    quadObjective_eq_complete_square hpos.ne' p]
  simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero,
    zero_add]
  have hnn : (0 : ℝ) ≤ (s + τ) * (p - wienerShrinkage s τ) ^ 2 :=
    mul_nonneg hpos.le (sq_nonneg _)
  linarith

/-- Uniqueness of the quadratic minimizer. -/
theorem quadObjective_eq_wiener_iff {s τ : ℝ} (hpos : 0 < s + τ) (p : ℝ) :
    quadObjective s τ p = quadObjective s τ (wienerShrinkage s τ) ↔
      p = wienerShrinkage s τ := by
  rw [quadObjective_eq_complete_square hpos.ne' p,
    quadObjective_eq_complete_square hpos.ne' (wienerShrinkage s τ)]
  simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero,
    zero_add]
  constructor
  · intro h
    have hterm : (s + τ) * (p - wienerShrinkage s τ) ^ 2 = 0 := by linarith
    rcases mul_eq_zero.mp hterm with h1 | h2
    · exact absurd h1 hpos.ne'
    · have : p - wienerShrinkage s τ = 0 := pow_eq_zero_iff (by norm_num : (2:ℕ) ≠ 0) |>.mp h2
      linarith
  · intro h
    rw [h]
    simp

theorem wiener_mem_Icc {s τ : ℝ} (hs : 0 ≤ s) (hτ : 0 ≤ τ) (hpos : 0 < s + τ) :
    wienerShrinkage s τ ∈ Set.Icc (0 : ℝ) 1 :=
  ⟨div_nonneg hs hpos.le, (div_le_one hpos).mpr (by linarith)⟩

lemma wiener_eq_one_of_tau_zero {s : ℝ} (hs : 0 < s) :
    wienerShrinkage s 0 = 1 := by
  unfold wienerShrinkage
  simp [hs.ne']

lemma wiener_eq_zero_of_s_zero {τ : ℝ} (_hτ : 0 < τ) :
    wienerShrinkage 0 τ = 0 := by
  unfold wienerShrinkage
  simp

/-- Wiener exponent is antitone in the noise variance `τ`. -/
lemma wiener_antitone_tau {s τ1 τ2 : ℝ} (hs : 0 ≤ s) (hpos : 0 < s + τ1)
    (h : τ1 ≤ τ2) :
    wienerShrinkage s τ2 ≤ wienerShrinkage s τ1 :=
  div_le_div_of_nonneg_left hs hpos (by linarith)

/-- Wiener exponent is small when `τ` is large relative to `s`. -/
lemma wiener_small_of_large_tau {s τ δ : ℝ} (hs : 0 ≤ s) (_hδ0 : 0 < δ)
    (_hδ1 : δ ≤ 1) (hτ : 0 < τ) (h : (1 - δ) * s ≤ δ * τ) :
    wienerShrinkage s τ ≤ δ := by
  have hsp : (0 : ℝ) < s + τ := by linarith
  unfold wienerShrinkage
  rw [div_le_iff₀ hsp]
  linarith

lemma wiener_eq_half_iff {s τ : ℝ} (hpos : 0 < s + τ) :
    wienerShrinkage s τ = 1 / 2 ↔ s = τ := by
  unfold wienerShrinkage
  rw [div_eq_iff hpos.ne']
  constructor <;> intro h <;> linarith

lemma one_sub_inv_nat_nonneg {L : ℕ} (hL : 0 < L) :
    (0 : ℝ) ≤ 1 - 1 / (L : ℝ) := by
  have hLpos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  have hL1 : (1 : ℝ) ≤ (L : ℝ) := by exact_mod_cast hL
  have hle : (1 : ℝ) / (L : ℝ) ≤ 1 := by
    rw [div_le_one hLpos]; exact hL1
  linarith

/-- With centred noise variance `τ = eps^2 (1 - 1/L)`, the Wiener exponent is `1/2`
iff the signal variance equals the noise variance. -/
theorem quadShrinkage_eq_half_iff {L : ℕ} (hL : 0 < L) {s eps : ℝ} (hs : 0 < s) :
    wienerShrinkage s (eps ^ 2 * (1 - 1 / (L : ℝ))) = 1 / 2 ↔
      s = eps ^ 2 * (1 - 1 / (L : ℝ)) := by
  apply wiener_eq_half_iff
  have hτnn : (0 : ℝ) ≤ eps ^ 2 * (1 - 1 / (L : ℝ)) :=
    mul_nonneg (sq_nonneg eps) (one_sub_inv_nat_nonneg hL)
  linarith

/-- With `τ = eps^2 (1 - 1/L)`, the Wiener exponent is antitone in `eps ≥ 0`,
equals `1` at `eps = 0`, and shrinks toward `0` as `eps` grows. -/
theorem quadShrinkage_antitone_eps {L : ℕ} (hL : 0 < L) {s e1 e2 : ℝ}
    (hs : 0 ≤ s) (he1 : 0 ≤ e1) (h12 : e1 ≤ e2)
    (hpos : 0 < s + e1 ^ 2 * (1 - 1 / (L : ℝ))) :
    wienerShrinkage s (e2 ^ 2 * (1 - 1 / (L : ℝ))) ≤
      wienerShrinkage s (e1 ^ 2 * (1 - 1 / (L : ℝ))) := by
  apply wiener_antitone_tau hs hpos
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ he1 h12 2)
    (one_sub_inv_nat_nonneg hL)

lemma quadShrinkage_at_eps_zero {L : ℕ} {s : ℝ} (hs : 0 < s) :
    wienerShrinkage s ((0 : ℝ) ^ 2 * (1 - 1 / (L : ℝ))) = 1 := by
  simp [wienerShrinkage, hs.ne']

/-- The quadratic surrogate with the centred-noise variance is minimized at the
Wiener exponent `sigma^2 / (sigma^2 + eps^2 (1 - 1/L))`. -/
theorem quadShrinkage_minimizes {L : ℕ} (hL : 0 < L) {s eps : ℝ}
    (hs : 0 ≤ s) (hpos : 0 < s + eps ^ 2 * (1 - 1 / (L : ℝ))) (p : ℝ) :
    quadObjective s (eps ^ 2 * (1 - 1 / (L : ℝ)))
        (wienerShrinkage s (eps ^ 2 * (1 - 1 / (L : ℝ)))) ≤
      quadObjective s (eps ^ 2 * (1 - 1 / (L : ℝ))) p :=
  wiener_minimizes_quad hs
    (mul_nonneg (sq_nonneg eps) (one_sub_inv_nat_nonneg hL)) hpos p

lemma signalVar_nonneg {L : ℕ} (u : Fin L → ℝ) : 0 ≤ signalVar u := by
  unfold signalVar
  positivity

/-- Wiener exponent with `s = signalVar u`: the quadratic surrogate is minimized at
`signalVar u / (signalVar u + eps^2 (1 - 1/L))`. -/
theorem quadShrinkage_signalVar_minimizes {L : ℕ} (hL : 0 < L) (u : Fin L → ℝ) (eps : ℝ)
    (hpos : 0 < signalVar u + eps ^ 2 * (1 - 1 / (L : ℝ))) (p : ℝ) :
    quadObjective (signalVar u) (eps ^ 2 * (1 - 1 / (L : ℝ)))
        (wienerShrinkage (signalVar u) (eps ^ 2 * (1 - 1 / (L : ℝ)))) ≤
      quadObjective (signalVar u) (eps ^ 2 * (1 - 1 / (L : ℝ))) p :=
  quadShrinkage_minimizes hL (signalVar_nonneg u) hpos p

theorem quadShrinkage_signalVar_eq_half_iff {L : ℕ} (hL : 0 < L) {u : Fin L → ℝ}
    (eps : ℝ) (hs : 0 < signalVar u) :
    wienerShrinkage (signalVar u) (eps ^ 2 * (1 - 1 / (L : ℝ))) = 1 / 2 ↔
      signalVar u = eps ^ 2 * (1 - 1 / (L : ℝ)) :=
  quadShrinkage_eq_half_iff hL hs

end OPQ.Shrinkage
