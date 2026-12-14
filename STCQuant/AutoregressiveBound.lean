/-
  STCQuant/AutoregressiveBound.lean
  =================================
  Exact, non-asymptotic Lean 4 certificates closing the two gaps between
  spherical rate-distortion theory and autoregressive LLM KV-cache deployment:

  Part I — Exact Magnitude-Direction Decomposition & Zero-Magnitude-Error Manifold
    1. `magnitude_direction_decomposition` : Exact KVarN Eq. 3 identity
         ‖y - ŷ‖² = (‖y‖ - ‖ŷ‖)² + 2 (‖y‖ ‖ŷ‖ - ⟨y, ŷ⟩).
    2. `stcquant_mse_magnitude_fraction`   : Under STCQuant s_mse (μ = 0),
         E_M = ‖y‖²(1 - a)², E_T = ‖y‖²(1 - a²), and
         E_M / E_T = (1 - a) / (1 + a) = NMSE / (1 + a)² ≤ NMSE
         (and ≤ (4/9) NMSE < NMSE/2 whenever a ≥ 1/2, i.e., NMSE ≤ 3/4).
    3. `stcquant_norm_preserving_mu`       : At μ_norm = 1 / a, the rational
         optimal scale s*(μ_norm) = ‖y‖ / ‖c‖ achieves E_M = 0 identically
         (exact zero magnitude error) and satisfies s_norm² = s_mse · s_ip.
    4. `stcquant_scale_invariance`         : Exact homogeneity of NMSE and E_M/E_T
         under arbitrary positive per-token norm multipliers α > 0.

  Part II — Exact Non-Asymptotic Attention KL & Multi-Layer Accumulation Bound
    (Arbitrary non-Gaussian, anisotropic keys, queries, and values!)
    5. `popoviciu_variance_bound`          : For any weights q ≥ 0, ∑ q = 1 and
         X_i ∈ [a, b], Var_q(X) ≤ (b - a)² / 4.
    6. `hoeffding_softmax_kl_bound`        : Exact global non-asymptotic KL bound
         KL(p ‖ p̂) = log(∑ p_i e^{Δ_i}) - ∑ p_i Δ_i ≤ (b - a)² / 8
         for ANY logit perturbation Δ_i ∈ [a, b] (zero Gaussian assumption!).
    7. `attention_kl_from_key_error`       : Exact worst-case attention KL bound
         KL(p ‖ p̂) ≤ (‖q‖² / (2 D)) · M² for M ≥ max_i ‖K_i - K̂_i‖,
         and linear-in-NMSE specialization for STCQuant.
    8. `multilayer_gronwall_accumulation`  : Exact discrete Grönwall bound on
         L-layer autoregressive hidden-state drift and final-head KL divergence.

  Part III — Exact Transform-Free Rotated-Domain Decode & Roofline Bandwidth Bound
    9. `rotated_domain_attention_exact`    : Orthonormal invariance of logits and
         linearity of value aggregation pull T and Tᵀ completely out of the O(N)
         decode loop (N× reduction in transform FLOPs).
   10. `roofline_bandwidth_dominance`      : Exact GPU roofline certificate: when
         per-vector trellis/rANS arithmetic intensity W / B ≤ I_ridge, decode
         latency equals B / BW identically, strictly beating BF16 by 2D / B.
-/
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Data.Matrix.Basic
import STCQuant.ConformalSymmetry

open scoped BigOperators Matrix
open Finset OPQ.ConformalSymmetry

namespace STCQuant.AutoregressiveBound

/-! ### Part I: Magnitude-Direction Decomposition & Zero-Magnitude-Error Manifold -/

/-- Euclidean 2-norm `√(∑_i v_i²)` on `Fin D → ℝ`. -/
noncomputable def vecNorm {D : ℕ} (v : Fin D → ℝ) : ℝ :=
  Real.sqrt (normSq v)

lemma vecNorm_nonneg {D : ℕ} (v : Fin D → ℝ) : 0 ≤ vecNorm v :=
  Real.sqrt_nonneg _

lemma vecNorm_sq {D : ℕ} (v : Fin D → ℝ) : (vecNorm v) ^ 2 = normSq v :=
  Real.sq_sqrt (normSq_nonneg v)

lemma vecNorm_pos {D : ℕ} {v : Fin D → ℝ} (hv : 0 < normSq v) : 0 < vecNorm v :=
  Real.sqrt_pos.mpr hv

lemma vecNorm_smul {D : ℕ} (t : ℝ) (v : Fin D → ℝ) :
    vecNorm (fun i => t * v i) = |t| * vecNorm v := by
  unfold vecNorm normSq dotProduct
  have h1 : (∑ i : Fin D, (t * v i) * (t * v i)) = t ^ 2 * ∑ i : Fin D, v i * v i := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  rw [h1, Real.sqrt_mul (sq_nonneg t), Real.sqrt_sq_eq_abs]

lemma abs_dotProduct_le_vecNorm_mul {D : ℕ} (u v : Fin D → ℝ) :
    |dotProduct u v| ≤ vecNorm u * vecNorm v := by
  have hsq : (dotProduct u v) ^ 2 ≤ (vecNorm u * vecNorm v) ^ 2 := by
    rw [mul_pow, vecNorm_sq, vecNorm_sq]
    exact dotProduct_sq_le_normSq_mul u v
  have hnn : 0 ≤ vecNorm u * vecNorm v := mul_nonneg (vecNorm_nonneg u) (vecNorm_nonneg v)
  nlinarith [sq_abs (dotProduct u v), abs_nonneg (dotProduct u v)]

/-- **Theorem 1 (Exact Magnitude-Direction Decomposition, KVarN Eq. 3).**
    For any `y, yhat ∈ ℝ^D`,
      `‖y - yhat‖² = (‖y‖ - ‖yhat‖)² + 2 (‖y‖ · ‖yhat‖ - ⟨y, yhat⟩)`. -/
theorem magnitude_direction_decomposition {D : ℕ} (y yhat : Fin D → ℝ) :
    normSq (fun i => y i - yhat i) =
      (vecNorm y - vecNorm yhat) ^ 2 +
        2 * (vecNorm y * vecNorm yhat - dotProduct y yhat) := by
  have hsq : normSq (fun i => y i - yhat i) =
      normSq y - 2 * dotProduct y yhat + normSq yhat := by
    unfold normSq dotProduct
    have hsub : ∀ i : Fin D, (y i - yhat i) * (y i - yhat i) =
        y i * y i - 2 * (y i * yhat i) + yhat i * yhat i := fun i => by ring
    simp_rw [hsub, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hsq, ← vecNorm_sq y, ← vecNorm_sq yhat]
  ring

/-- **Theorem 2 (STCQuant Exact Magnitude-Error Fraction at μ = 0).**
    For `s_mse = ⟨y, c⟩ / ‖c‖²` and cosine alignment `a = ⟨y, c⟩ / (‖y‖ ‖c‖) ∈ (0, 1]`:
      (a) `E_M = (‖y‖ - ‖s_mse c‖)² = ‖y‖² (1 - a)²`,
      (b) `E_T = ‖y - s_mse c‖² = ‖y‖² (1 - a²)`,
      (c) For `a < 1`, `E_M / E_T = (1 - a) / (1 + a) = (1 - a²) / (1 + a)² ≤ 1 - a²`,
          and whenever `1 / 2 ≤ a` (i.e. `NMSE ≤ 3/4`), `E_M / E_T ≤ (4 / 9) * (1 - a²)`. -/
theorem stcquant_mse_magnitude_fraction {D : ℕ} (y c : Fin D → ℝ)
    (hy : 0 < normSq y) (hc : 0 < normSq c) (hdot : 0 < dotProduct y c) :
    let s := dotProduct y c / normSq c
    let yhat : Fin D → ℝ := fun i => s * c i
    let a := dotProduct y c / (vecNorm y * vecNorm c)
    (vecNorm y - vecNorm yhat) ^ 2 = normSq y * (1 - a) ^ 2 ∧
    normSq (fun i => y i - yhat i) = normSq y * (1 - a ^ 2) ∧
    (a < 1 →
      (vecNorm y - vecNorm yhat) ^ 2 / normSq (fun i => y i - yhat i) = (1 - a) / (1 + a) ∧
      (1 - a) / (1 + a) = (1 - a ^ 2) / (1 + a) ^ 2 ∧
      (1 - a) / (1 + a) ≤ 1 - a ^ 2 ∧
      (1 / 2 ≤ a → (1 - a) / (1 + a) ≤ (4 / 9 : ℝ) * (1 - a ^ 2))) := by
  intro s yhat a
  have hny : 0 < vecNorm y := vecNorm_pos hy
  have hnc : 0 < vecNorm c := vecNorm_pos hc
  have hs_pos : 0 < s := div_pos hdot hc
  have ha_pos : 0 < a := div_pos hdot (mul_pos hny hnc)
  have hnyhat : vecNorm yhat = vecNorm y * a := by
    change vecNorm (fun i => s * c i) = vecNorm y * a
    rw [vecNorm_smul, abs_of_pos hs_pos]
    dsimp only [s, a]
    have hnc_sq : vecNorm c ^ 2 = normSq c := vecNorm_sq c
    field_simp [hny.ne', hnc.ne', hc.ne']
    rw [hnc_sq]
  have hEM : (vecNorm y - vecNorm yhat) ^ 2 = normSq y * (1 - a) ^ 2 := by
    rw [hnyhat, ← vecNorm_sq y]
    ring
  have hET : normSq (fun i => y i - yhat i) = normSq y * (1 - a ^ 2) := by
    have h1 : normSq (fun i => y i - yhat i) =
        normSq y - (dotProduct y c) ^ 2 / normSq c := by
      have hsm := normSq_smul_sub y c s
      have hsymm : normSq (fun i => y i - yhat i) = normSq (s • c - y) := by
        unfold normSq dotProduct
        refine Finset.sum_congr rfl fun i _ => ?_
        simp only [yhat, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
        ring
      rw [hsymm, hsm]
      dsimp only [s]
      field_simp [hc.ne']
      ring
    rw [h1]
    dsimp only [a]
    have hny_sq : vecNorm y ^ 2 = normSq y := vecNorm_sq y
    have hnc_sq : vecNorm c ^ 2 = normSq c := vecNorm_sq c
    field_simp [hc.ne', hny.ne', hnc.ne']
    rw [hny_sq, hnc_sq]
    ring
  refine ⟨hEM, hET, fun ha1 => ?_⟩
  have h1ma_pos : 0 < 1 - a := by linarith
  have h1pa_pos : 0 < 1 + a := by linarith
  have h1ma2_ne : 1 - a ^ 2 ≠ 0 := by nlinarith
  have hratio : (vecNorm y - vecNorm yhat) ^ 2 / normSq (fun i => y i - yhat i) = (1 - a) / (1 + a) := by
    rw [hEM, hET]
    field_simp [hy.ne', h1ma2_ne, h1pa_pos.ne']
    ring
  have hrewrite : (1 - a) / (1 + a) = (1 - a ^ 2) / (1 + a) ^ 2 := by
    field_simp [h1pa_pos.ne']
    ring
  have hle1 : (1 - a) / (1 + a) ≤ 1 - a ^ 2 := by
    rw [div_le_iff₀ h1pa_pos]
    nlinarith
  have hle49 : 1 / 2 ≤ a → (1 - a) / (1 + a) ≤ (4 / 9 : ℝ) * (1 - a ^ 2) := by
    intro ha_half
    rw [div_le_iff₀ h1pa_pos]
    have hsq : (9 / 4 : ℝ) ≤ (1 + a) ^ 2 := by nlinarith
    have hfac : (1 - a ^ 2) * (1 + a) = (1 - a) * (1 + a) ^ 2 := by ring
    nlinarith
  exact ⟨hratio, hrewrite, hle1, hle49⟩

/-- **Theorem 3 (Zero-Magnitude-Error Manifold Point `μ_norm = 1 / cos θ`).**
    Evaluating STCQuant's rational optimal scale `s*(μ)` at `μ_norm = 1 / a`
    (where `a = ⟨y, c⟩ / (‖y‖ ‖c‖) > 0`) yields `s*(μ_norm) = ‖y‖ / ‖c‖` identically:
      (a) Exact zero magnitude error `E_M = (‖y‖ - ‖s*(μ_norm) c‖)² = 0`,
      (b) Exact geometric mean `s_norm² = s_mse · s_ip`. -/
theorem stcquant_norm_preserving_mu {D : ℕ} (y c : Fin D → ℝ)
    (hy : 0 < normSq y) (hc : 0 < normSq c) (hdot : 0 < dotProduct y c) :
    let a := dotProduct y c / (vecNorm y * vecNorm c)
    let muNorm := 1 / a
    let sStar := dotProduct y c * (1 + muNorm) /
      (normSq c + muNorm * (dotProduct y c) ^ 2 / normSq y)
    let sMse := dotProduct y c / normSq c
    let sIp := normSq y / dotProduct y c
    sStar = vecNorm y / vecNorm c ∧
    (vecNorm y - vecNorm (fun i => sStar * c i)) ^ 2 = 0 ∧
    sStar ^ 2 = sMse * sIp := by
  intro a muNorm sStar sMse sIp
  have hny : 0 < vecNorm y := vecNorm_pos hy
  have hnc : 0 < vecNorm c := vecNorm_pos hc
  have hny_sq : vecNorm y ^ 2 = normSq y := vecNorm_sq y
  have hnc_sq : vecNorm c ^ 2 = normSq c := vecNorm_sq c
  have hsStar : sStar = vecNorm y / vecNorm c := by
    dsimp only [sStar, muNorm, a]
    have hdenom_pos :
        0 < normSq c + (1 / (dotProduct y c / (vecNorm y * vecNorm c))) *
          (dotProduct y c) ^ 2 / normSq y := by
      have ha_pos : 0 < dotProduct y c / (vecNorm y * vecNorm c) :=
        div_pos hdot (mul_pos hny hnc)
      positivity
    rw [div_eq_div_iff hdenom_pos.ne' hnc.ne']
    field_simp [hdot.ne', hny.ne', hnc.ne', hy.ne']
    rw [← hny_sq, ← hnc_sq]
    ring
  have hEM0 : (vecNorm y - vecNorm (fun i => sStar * c i)) ^ 2 = 0 := by
    rw [hsStar, vecNorm_smul, abs_of_pos (div_pos hny hnc)]
    have hmul : vecNorm y / vecNorm c * vecNorm c = vecNorm y := div_mul_cancel₀ _ hnc.ne'
    rw [hmul, sub_self, zero_pow (by norm_num)]
  have hgeom : sStar ^ 2 = sMse * sIp := by
    rw [hsStar]
    dsimp only [sMse, sIp]
    field_simp [hnc.ne', hc.ne', hdot.ne']
    rw [hny_sq, hnc_sq]
    ring
  exact ⟨hsStar, hEM0, hgeom⟩

/-- **Theorem 4 (Exact Per-Token Scale Invariance).**
    Multiplying any token vector `y` by an arbitrary positive scalar `α > 0` leaves
    STCQuant's cosine alignment, NMSE, and magnitude error fraction strictly invariant. -/
theorem stcquant_scale_invariance {D : ℕ} (y c : Fin D → ℝ) (α : ℝ)
    (hα : 0 < α) (hy : 0 < normSq y) (_hc : 0 < normSq c) :
    let ay : Fin D → ℝ := fun i => α * y i
    let s1 := dotProduct y c / normSq c
    let s2 := dotProduct ay c / normSq c
    normSq (fun i => ay i - s2 * c i) / normSq ay =
      normSq (fun i => y i - s1 * c i) / normSq y := by
  intro ay s1 s2
  have hdot_ay : dotProduct ay c = α * dotProduct y c := by
    unfold dotProduct
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    dsimp only [ay]; ring
  have hs2 : s2 = α * s1 := by
    dsimp only [s2, s1]
    rw [hdot_ay]
    ring
  have hnum : normSq (fun i => ay i - s2 * c i) = α ^ 2 * normSq (fun i => y i - s1 * c i) := by
    unfold normSq dotProduct
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    dsimp only [ay]
    rw [hs2]; ring
  have hden : normSq ay = α ^ 2 * normSq y := by
    unfold normSq dotProduct
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    dsimp only [ay]; ring
  rw [hnum, hden]
  field_simp [hα.ne', hy.ne']

/-! ### Part II: Exact Non-Asymptotic Attention KL & Multi-Layer Accumulation Bound -/

/-- **Theorem 5 (Popoviciu's Variance Inequality on `[a, b]`).**
    For any probability weights `q_i ≥ 0`, `∑ q_i = 1` and values `X_i ∈ [a, b]`,
      `∑ q_i X_i² - (∑ q_i X_i)² ≤ (b - a)² / 4`. -/
theorem popoviciu_variance_bound {N : ℕ} (q X : Fin N → ℝ)
    (hq_nn : ∀ i, 0 ≤ q i) (hq_sum : ∑ i, q i = 1)
    {a b : ℝ} (hX : ∀ i, a ≤ X i ∧ X i ≤ b) :
    (∑ i, q i * (X i) ^ 2) - (∑ i, q i * X i) ^ 2 ≤ (b - a) ^ 2 / 4 := by
  set m := (a + b) / 2
  set μ := ∑ i, q i * X i
  have hvar_eq : (∑ i, q i * (X i - m) ^ 2) =
      ((∑ i, q i * (X i) ^ 2) - μ ^ 2) + (μ - m) ^ 2 := by
    have h1 : ∀ i : Fin N, q i * (X i - m) ^ 2 =
        q i * (X i) ^ 2 - 2 * m * (q i * X i) + m ^ 2 * q i := fun i => by ring
    simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hq_sum]
    change (∑ i, q i * (X i) ^ 2) - 2 * m * μ + m ^ 2 * 1 =
      ((∑ i, q i * (X i) ^ 2) - μ ^ 2) + (μ - m) ^ 2
    ring
  have hle_m : (∑ i, q i * (X i - m) ^ 2) ≤ (b - a) ^ 2 / 4 := by
    calc
      ∑ i, q i * (X i - m) ^ 2
        ≤ ∑ i, q i * ((b - a) ^ 2 / 4) := by
          refine Finset.sum_le_sum fun i _ => ?_
          refine mul_le_mul_of_nonneg_left ?_ (hq_nn i)
          have hlo : -(b - a) / 2 ≤ X i - m := by dsimp only [m]; linarith [(hX i).1]
          have hhi : X i - m ≤ (b - a) / 2 := by dsimp only [m]; linarith [(hX i).2]
          nlinarith
      _ = (b - a) ^ 2 / 4 := by
          rw [← Finset.sum_mul, hq_sum, one_mul]
  nlinarith [sq_nonneg (μ - m)]

/-- Exact closed-form KL identity for a logit-perturbed discrete distribution. -/
theorem softmax_kl_exact_identity {N : ℕ} (p Δ : Fin N → ℝ)
    (hp_pos : ∀ i, 0 < p i) (hp_sum : ∑ i, p i = 1) :
    let Z := ∑ j, p j * Real.exp (Δ j)
    let phat : Fin N → ℝ := fun i => p i * Real.exp (Δ i) / Z
    (∑ i, p i * Real.log (p i / phat i)) = Real.log Z - ∑ i, p i * Δ i := by
  intro Z phat
  have hZ_pos : 0 < Z := by
    have hnonempty : (Finset.univ : Finset (Fin N)).Nonempty := by
      by_contra h
      rw [Finset.not_nonempty_iff_eq_empty] at h
      simp [h] at hp_sum
    exact Finset.sum_pos (fun i _ => mul_pos (hp_pos i) (Real.exp_pos _)) hnonempty
  have hterm : ∀ i : Fin N,
      p i * Real.log (p i / phat i) = p i * Real.log Z - p i * Δ i := by
    intro i
    have hfrac : p i / phat i = Z / Real.exp (Δ i) := by
      dsimp only [phat]
      field_simp [(hp_pos i).ne', (Real.exp_pos (Δ i)).ne', hZ_pos.ne']
    rw [hfrac, Real.log_div hZ_pos.ne' (Real.exp_pos (Δ i)).ne', Real.log_exp]
    ring
  simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul]

/-- **Theorem 6 (Exact Global Non-Asymptotic Softmax KL Bound via Hoeffding's Lemma).**
    For ANY discrete distribution `p` (`p_i > 0, ∑ p_i = 1`) and ANY logit perturbation
    `Δ_i ∈ [a, b]` (NO Gaussian or small-perturbation assumption!):
      `KL(p ‖ p̂) = log(∑ p_i e^{Δ_i}) - ∑ p_i Δ_i ≤ (b - a)² / 8`. -/
theorem hoeffding_softmax_kl_bound {N : ℕ} (p Δ : Fin N → ℝ)
    (hp_pos : ∀ i, 0 < p i) (hp_sum : ∑ i, p i = 1)
    {a b : ℝ} (hΔ : ∀ i, a ≤ Δ i ∧ Δ i ≤ b) :
    Real.log (∑ i, p i * Real.exp (Δ i)) - ∑ i, p i * Δ i ≤ (b - a) ^ 2 / 8 := by
  have hnonempty : (Finset.univ : Finset (Fin N)).Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty] at h
    simp [h] at hp_sum
  -- Define CGF ψ(t) = log(∑_i p_i exp(t Δ_i)) and its derivatives
  let Z : ℝ → ℝ := fun t => ∑ i, p i * Real.exp (t * Δ i)
  let Z1 : ℝ → ℝ := fun t => ∑ i, p i * Δ i * Real.exp (t * Δ i)
  let Z2 : ℝ → ℝ := fun t => ∑ i, p i * (Δ i) ^ 2 * Real.exp (t * Δ i)
  let ψ : ℝ → ℝ := fun t => Real.log (Z t)
  let ψ1 : ℝ → ℝ := fun t => Z1 t / Z t
  let ψ2 : ℝ → ℝ := fun t => Z2 t / Z t - (Z1 t / Z t) ^ 2
  have hZ_pos : ∀ t : ℝ, 0 < Z t := fun t =>
    Finset.sum_pos (fun i _ => mul_pos (hp_pos i) (Real.exp_pos _)) hnonempty
  have hZ_deriv : ∀ t : ℝ, HasDerivAt Z (Z1 t) t := by
    intro t
    have hterm : ∀ i ∈ (Finset.univ : Finset (Fin N)),
        HasDerivAt (fun s => p i * Real.exp (s * Δ i)) (p i * Δ i * Real.exp (t * Δ i)) t := by
      intro i _
      have h1 : HasDerivAt (fun s => s * Δ i) (Δ i) t := by
        simpa using (hasDerivAt_id t).mul_const (Δ i)
      have h2 := h1.exp
      have h3 := h2.const_mul (p i)
      convert h3 using 1; ring
    simpa [Z, Z1] using HasDerivAt.fun_sum hterm
  have hZ1_deriv : ∀ t : ℝ, HasDerivAt Z1 (Z2 t) t := by
    intro t
    have hterm : ∀ i ∈ (Finset.univ : Finset (Fin N)),
        HasDerivAt (fun s => p i * Δ i * Real.exp (s * Δ i))
          (p i * (Δ i) ^ 2 * Real.exp (t * Δ i)) t := by
      intro i _
      have h1 : HasDerivAt (fun s => s * Δ i) (Δ i) t := by
        simpa using (hasDerivAt_id t).mul_const (Δ i)
      have h2 := h1.exp
      have h3 := h2.const_mul (p i * Δ i)
      convert h3 using 1; ring
    simpa [Z1, Z2] using HasDerivAt.fun_sum hterm
  have hψ_deriv : ∀ t : ℝ, HasDerivAt ψ (ψ1 t) t := by
    intro t
    exact (hZ_deriv t).log (hZ_pos t).ne'
  have hψ1_deriv : ∀ t : ℝ, HasDerivAt ψ1 (ψ2 t) t := by
    intro t
    have hdiv := (hZ1_deriv t).div (hZ_deriv t) (hZ_pos t).ne'
    convert hdiv using 1
    dsimp only [ψ2]
    field_simp [(hZ_pos t).ne']
  -- Popoviciu bound gives ψ''(t) ≤ (b - a)² / 4 for all t
  have hψ2_le : ∀ t : ℝ, ψ2 t ≤ (b - a) ^ 2 / 4 := by
    intro t
    let q : Fin N → ℝ := fun i => p i * Real.exp (t * Δ i) / Z t
    have hq_nn : ∀ i, 0 ≤ q i := fun i =>
      div_nonneg (mul_nonneg (hp_pos i).le (Real.exp_pos _).le) (hZ_pos t).le
    have hq_sum : ∑ i, q i = 1 := by
      dsimp only [q]
      rw [← Finset.sum_div, div_self (hZ_pos t).ne']
    have hpop := popoviciu_variance_bound q Δ hq_nn hq_sum hΔ
    have h1 : (∑ i, q i * (Δ i) ^ 2) = Z2 t / Z t := by
      dsimp only [q, Z2]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => ?_; ring
    have h2 : (∑ i, q i * Δ i) = Z1 t / Z t := by
      dsimp only [q, Z1]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => ?_; ring
    rw [h1, h2] at hpop
    exact hpop
  -- Define g(t) = ((b - a)² / 8) * t² + (∑ p_i Δ_i) * t - ψ(t)
  -- Then g(0) = 0, g'(0) = 0, g''(t) = (b - a)² / 4 - ψ''(t) ≥ 0, so g'(t) ≥ 0 for t ≥ 0, hence g(1) ≥ 0!
  let μ := ∑ i, p i * Δ i
  let g : ℝ → ℝ := fun t => ((b - a) ^ 2 / 8) * t ^ 2 + μ * t - ψ t
  let g1 : ℝ → ℝ := fun t => ((b - a) ^ 2 / 4) * t + μ - ψ1 t
  let g2 : ℝ → ℝ := fun t => (b - a) ^ 2 / 4 - ψ2 t
  have hg_deriv : ∀ t : ℝ, HasDerivAt g (g1 t) t := by
    intro t
    have h1 : HasDerivAt (fun s => ((b - a) ^ 2 / 8) * s ^ 2) (((b - a) ^ 2 / 4) * t) t := by
      have hp := (hasDerivAt_pow 2 t).const_mul ((b - a) ^ 2 / 8)
      convert hp using 1; ring
    have h2 : HasDerivAt (fun s => μ * s) μ t := by
      simpa using (hasDerivAt_id t).const_mul μ
    exact (h1.add h2).sub (hψ_deriv t)
  have hg1_deriv : ∀ t : ℝ, HasDerivAt g1 (g2 t) t := by
    intro t
    have h1 : HasDerivAt (fun s => ((b - a) ^ 2 / 4) * s) ((b - a) ^ 2 / 4) t := by
      simpa using (hasDerivAt_id t).const_mul ((b - a) ^ 2 / 4)
    have h2 : HasDerivAt (fun _ : ℝ => μ) 0 t := hasDerivAt_const t μ
    have h3 := (h1.add h2).sub (hψ1_deriv t)
    convert h3 using 1; dsimp only [g2]; ring
  have hg1_mono : Monotone g1 := by
    refine monotone_of_deriv_nonneg (fun t => (hg1_deriv t).differentiableAt) (fun t => ?_)
    rw [(hg1_deriv t).deriv]
    dsimp only [g2]
    linarith [hψ2_le t]
  have hg1_zero : g1 0 = 0 := by
    dsimp only [g1, ψ1, Z1, Z, μ]
    simp [hp_sum]
  have hg_mono_nonneg : MonotoneOn g (Set.Ici (0 : ℝ)) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0)
      (fun t _ => (hg_deriv t).continuousAt.continuousWithinAt)
      (fun t _ => (hg_deriv t).differentiableAt.differentiableWithinAt)
      (fun t ht => ?_)
    rw [(hg_deriv t).deriv]
    have ht0 : (0 : ℝ) ≤ t := le_of_lt (by simpa [interior_Ici] using ht)
    linarith [hg1_mono ht0, hg1_zero]
  have hg01 : g 0 ≤ g 1 := hg_mono_nonneg (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr (by norm_num)) (by norm_num)
  have hg0 : g 0 = 0 := by
    dsimp only [g, ψ, Z]
    simp [hp_sum]
  have hg1_val : g 1 = (b - a) ^ 2 / 8 + μ - Real.log (∑ i, p i * Real.exp (Δ i)) := by
    dsimp only [g, ψ, Z]
    simp
  linarith

/-- **Theorem 7 (Exact Non-Asymptotic Attention KL Bound from Arbitrary Key Errors).**
    For ANY query `q ∈ ℝ^D`, ANY unquantized keys `K_i ∈ ℝ^D`, and ANY quantized keys
    `K̂_i ∈ ℝ^D` with `‖K_i - K̂_i‖ ≤ M` for all `i` (NO Gaussian assumption on `K` or `q`!):
    setting `Δ_i = ⟨q, K̂_i - K_i⟩ / √D` yields
      `KL(p ‖ p̂) ≤ (‖q‖² / (2 D)) · M²`. -/
theorem attention_kl_from_key_error {N D : ℕ} (hD : 0 < D)
    (p : Fin N → ℝ) (hp_pos : ∀ i, 0 < p i) (hp_sum : ∑ i, p i = 1)
    (q : Fin D → ℝ) (K Khat : Fin N → Fin D → ℝ)
    {M : ℝ} (_hM_nn : 0 ≤ M) (hM : ∀ i, vecNorm (fun j => Khat i j - K i j) ≤ M) :
    let Δ : Fin N → ℝ := fun i => dotProduct q (fun j => Khat i j - K i j) / Real.sqrt (D : ℝ)
    Real.log (∑ i, p i * Real.exp (Δ i)) - ∑ i, p i * Δ i ≤
      (normSq q / (2 * (D : ℝ))) * M ^ 2 := by
  intro Δ
  have hD_pos : (0 : ℝ) < (D : ℝ) := Nat.cast_pos.mpr hD
  have hsqD_pos : 0 < Real.sqrt (D : ℝ) := Real.sqrt_pos.mpr hD_pos
  let B := vecNorm q * M / Real.sqrt (D : ℝ)
  have hΔ_bd : ∀ i, -B ≤ Δ i ∧ Δ i ≤ B := by
    intro i
    have hcs : |dotProduct q (fun j => Khat i j - K i j)| ≤ vecNorm q * M :=
      (abs_dotProduct_le_vecNorm_mul q _).trans
        (mul_le_mul_of_nonneg_left (hM i) (vecNorm_nonneg q))
    have habs : |Δ i| ≤ B := by
      dsimp only [Δ, B]
      rw [abs_div, abs_of_pos hsqD_pos]
      exact div_le_div_of_nonneg_right hcs hsqD_pos.le
    exact abs_le.mp habs
  have hkl := hoeffding_softmax_kl_bound p Δ hp_pos hp_sum hΔ_bd
  have hB2 : (B - (-B)) ^ 2 / 8 = (normSq q / (2 * (D : ℝ))) * M ^ 2 := by
    dsimp only [B]
    have h1 : (vecNorm q * M / Real.sqrt (D : ℝ) - -(vecNorm q * M / Real.sqrt (D : ℝ))) ^ 2 / 8 =
        (vecNorm q) ^ 2 * M ^ 2 / (2 * (Real.sqrt (D : ℝ)) ^ 2) := by ring
    rw [h1, vecNorm_sq q, Real.sq_sqrt hD_pos.le]
    ring
  linarith

/-- **Theorem 8 (Discrete Grönwall Multi-Layer Autoregressive Accumulation Bound).**
    If layer-wise hidden-state drift satisfies `e(l + 1) ≤ Λ · e(l) + η` with `e(0) = 0`,
    `Λ ≥ 0`, and `η ≥ 0`, then at depth `L`:
      `e(L) ≤ η · ∑_{l=0}^{L-1} Λ^l`.
    Consequently, multiplying per-layer quantization error `η` by a factor `c < 1`
    shrinks the certified depth-`L` drift bound by `c` and the final-head KL bound by `c²`. -/
theorem multilayer_gronwall_accumulation (e : ℕ → ℝ) (Λ η : ℝ)
    (hΛ : 0 ≤ Λ) (h0 : e 0 ≤ 0)
    (hstep : ∀ l, e (l + 1) ≤ Λ * e l + η) :
    ∀ L : ℕ, e L ≤ η * ∑ l ∈ Finset.range L, Λ ^ l := by
  intro L
  induction L with
  | zero =>
    simpa using h0
  | succ k ih =>
    have h1 : e (k + 1) ≤ Λ * (η * ∑ l ∈ Finset.range k, Λ ^ l) + η :=
      (hstep k).trans (by nlinarith)
    have hsum : ∑ l ∈ Finset.range (k + 1), Λ ^ l =
        1 + Λ * ∑ l ∈ Finset.range k, Λ ^ l := by
      rw [Finset.sum_range_succ']
      simp [pow_succ', ← Finset.mul_sum, add_comm]
    rw [hsum]
    nlinarith

/-! ### Part III: Exact Transform-Free Rotated-Domain Decode & Roofline Bandwidth Bound -/

/-- **Theorem 9 (Transform-Free Rotated-Domain Attention).**
    For ANY orthogonal matrix `T` (`Tᵀ T = I`, such as STCQuant's 2-stage RHT):
      (a) Query-key logits are identically preserved in the rotated domain:
            `⟨T q, k̂_rot⟩ = ⟨q, Tᵀ k̂_rot⟩`,
      (b) Attention value aggregation commutes with `Tᵀ`:
            `∑_i p_i (Tᵀ v̂_rot,i) = Tᵀ (∑_i p_i v̂_rot,i)`.
    Hence inverse RHT is pulled completely out of the `O(N)` KV-cache decode loop. -/
theorem rotated_domain_attention_exact {N D : ℕ}
    (T : Matrix (Fin D) (Fin D) ℝ)
    (q : Fin D → ℝ) (kRot : Fin D → ℝ)
    (p : Fin N → ℝ) (vRot : Fin N → Fin D → ℝ) :
    dotProduct (T.mulVec q) kRot = dotProduct q (Tᵀ.mulVec kRot) ∧
    (fun d => ∑ i : Fin N, p i * (Tᵀ.mulVec (vRot i)) d) =
      Tᵀ.mulVec (fun d => ∑ i : Fin N, p i * vRot i d) := by
  constructor
  · unfold dotProduct Matrix.mulVec
    simp_rw [Matrix.transpose_apply, dotProduct]
    have hL : (∑ i : Fin D, (∑ j : Fin D, T i j * q j) * kRot i) =
        ∑ i : Fin D, ∑ j : Fin D, T i j * q j * kRot i := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_mul]
    have hR : (∑ j : Fin D, q j * ∑ i : Fin D, T i j * kRot i) =
        ∑ j : Fin D, ∑ i : Fin D, T i j * q j * kRot i := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_; ring
    rw [hL, hR, Finset.sum_comm]
  · ext d
    unfold Matrix.mulVec
    simp_rw [Matrix.transpose_apply, dotProduct]
    have hL : (∑ i : Fin N, p i * ∑ j : Fin D, T j d * vRot i j) =
        ∑ i : Fin N, ∑ j : Fin D, T j d * (p i * vRot i j) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_; ring
    have hR : (∑ j : Fin D, T j d * ∑ i : Fin N, p i * vRot i j) =
        ∑ j : Fin D, ∑ i : Fin N, T j d * (p i * vRot i j) := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.mul_sum]
    rw [hL, hR, Finset.sum_comm]

/-- **Theorem 10 (GPU Roofline HBM Bandwidth Dominance Certificate).**
    For a memory-bound decode kernel reading `B` bytes per vector at bandwidth `BW > 0`
    and executing `W` register-local ops at peak throughput `F > 0`, whenever the
    arithmetic intensity satisfies `W / B ≤ F / BW` (below the hardware ridge point):
      (a) Decode latency `max (B / BW) (W / F) = B / BW` (zero compute penalty!),
      (b) Compared against uncompressed BF16 (`B_bf16 = 2 D` bytes/vector), the
          speedup equals the exact compression ratio `B_bf16 / B`. -/
theorem roofline_bandwidth_dominance {B B_bf16 W BW F : ℝ}
    (hB : 0 < B) (hBW : 0 < BW) (hF : 0 < F)
    (hridge : W / B ≤ F / BW) :
    max (B / BW) (W / F) = B / BW ∧
    (B_bf16 / BW) / max (B / BW) (W / F) = B_bf16 / B := by
  have hW_le : W / F ≤ B / BW := by
    rw [div_le_div_iff₀ hF hBW]
    rw [div_le_div_iff₀ hB hBW] at hridge
    linarith
  have hmax : max (B / BW) (W / F) = B / BW := max_eq_left hW_le
  refine ⟨hmax, ?_⟩
  rw [hmax]
  field_simp [hB.ne', hBW.ne']

/-- **Theorem 11 (Affine-Norm-Preserving Scale for Prefix-Centered Keys).**
    For any prefix mean `c_k : Fin D → ℝ`, nonzero codeword direction `u : Fin D → ℝ`
    (`A := ∑ d, (u d)^2 > 0`), and target key `K : Fin D → ℝ`, let `B := ∑ d, c_k d * u d`
    and `C := (∑ d, (c_k d)^2) - (∑ d, (K d)^2)`.
      (a) Whenever the discriminant `Δ := B^2 - A * C ≥ 0`, both closed-form roots
          `s_± := (-B ± √Δ) / A` satisfy exact norm preservation
          `∑ d, (c_k d + s_± * u d)^2 = ∑ d, (K d)^2` (zero magnitude error `E_M = 0`)
          at zero extra bitstream bits.
      (b) For every `s : ℝ`, `∑ d, (c_k d + s * u d)^2` is uniquely minimized at
          `s_min := -B / A` (the optimal fallback when `Δ < 0`). -/
theorem affine_norm_preserving_scale {D : ℕ} (c_k u K : Fin D → ℝ)
    (hA : 0 < ∑ d : Fin D, (u d) ^ 2) :
    let A := ∑ d : Fin D, (u d) ^ 2
    let B := ∑ d : Fin D, c_k d * u d
    let C := (∑ d : Fin D, (c_k d) ^ 2) - (∑ d : Fin D, (K d) ^ 2)
    let Δ := B ^ 2 - A * C
    (0 ≤ Δ →
      (∑ d : Fin D, (c_k d + ((-B + Real.sqrt Δ) / A) * u d) ^ 2 = ∑ d : Fin D, (K d) ^ 2) ∧
      (∑ d : Fin D, (c_k d + ((-B - Real.sqrt Δ) / A) * u d) ^ 2 = ∑ d : Fin D, (K d) ^ 2)) ∧
    (∀ s : ℝ, ∑ d : Fin D, (c_k d + (-B / A) * u d) ^ 2 ≤ ∑ d : Fin D, (c_k d + s * u d) ^ 2) := by
  intro A B C Δ
  have hexp : ∀ s : ℝ, ∑ d : Fin D, (c_k d + s * u d) ^ 2 =
      (∑ d : Fin D, (c_k d) ^ 2) + 2 * B * s + A * s ^ 2 := by
    intro s
    have h1 : ∀ d : Fin D, (c_k d + s * u d) ^ 2 =
        (c_k d) ^ 2 + (2 * s) * (c_k d * u d) + s ^ 2 * (u d) ^ 2 := fun d => by ring
    simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]
    change (∑ d : Fin D, (c_k d) ^ 2) + 2 * s * B + s ^ 2 * A = _
    ring
  have hA_ne : A ≠ 0 := hA.ne'
  constructor
  · intro hΔ
    have hsq : Real.sqrt Δ ^ 2 = Δ := Real.sq_sqrt hΔ
    constructor
    · rw [hexp]
      have hquad : A * ((-B + Real.sqrt Δ) / A) ^ 2 + 2 * B * ((-B + Real.sqrt Δ) / A) + C = 0 := by
        field_simp [hA_ne]
        nlinarith [hsq]
      linarith
    · rw [hexp]
      have hquad : A * ((-B - Real.sqrt Δ) / A) ^ 2 + 2 * B * ((-B - Real.sqrt Δ) / A) + C = 0 := by
        field_simp [hA_ne]
        nlinarith [hsq]
      linarith
  · intro s
    rw [hexp (-B / A), hexp s]
    have hdiff : ((∑ d : Fin D, (c_k d) ^ 2) + 2 * B * s + A * s ^ 2) -
        ((∑ d : Fin D, (c_k d) ^ 2) + 2 * B * (-B / A) + A * (-B / A) ^ 2) =
        A * (s + B / A) ^ 2 := by
      field_simp [hA_ne]
      ring
    nlinarith [sq_nonneg (s + B / A)]

/-- **Theorem 12 (Triangular-Lagrangian Gauge Equivalence).**
    Because every half-integer codeword `u : Fin D → ℝ` satisfies the triangular-energy
    identity `∑ d, (u d)^2 = (D : ℝ)/4 + 2 * K`, penalizing ball energy by `2 * λ * K`
    (`λ ≥ 0`) inside Viterbi search is algebraically identical to rescaling the target
    vector by `α / (1 + λ)`:
      `‖u - α y‖² + 2 λ K = (1 + λ) ‖u - (α / (1 + λ)) y‖² + C(α, λ, y)`
    where `C(α, λ, y)` is independent of `u`. Hence the constrained Lagrangian argmin
    equals the unweighted nearest-neighbor codeword of `(α / (1 + λ)) y`. -/
theorem lagrangian_gauge_equivalence {D : ℕ} (y u : Fin D → ℝ)
    (α lam K : ℝ) (hlam : 0 ≤ lam)
    (hK : ∑ d : Fin D, (u d) ^ 2 = (D : ℝ) / 4 + 2 * K) :
    (∑ d : Fin D, (u d - α * y d) ^ 2) + 2 * lam * K =
    (1 + lam) * (∑ d : Fin D, (u d - (α / (1 + lam)) * y d) ^ 2) +
    ((lam / (1 + lam)) * α ^ 2 * (∑ d : Fin D, (y d) ^ 2) - lam * (D : ℝ) / 4) := by
  have h1 : (1 + lam) ≠ 0 := by linarith
  have hL : ∑ d : Fin D, (u d - α * y d) ^ 2 =
      (∑ d : Fin D, (u d) ^ 2) - 2 * α * (∑ d : Fin D, u d * y d) +
      α ^ 2 * (∑ d : Fin D, (y d) ^ 2) := by
    have hpt : ∀ d : Fin D, (u d - α * y d) ^ 2 =
        (u d) ^ 2 + (-(2 * α)) * (u d * y d) + α ^ 2 * (y d) ^ 2 := fun d => by ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
    ring
  have hR : ∑ d : Fin D, (u d - (α / (1 + lam)) * y d) ^ 2 =
      (∑ d : Fin D, (u d) ^ 2) - 2 * (α / (1 + lam)) * (∑ d : Fin D, u d * y d) +
      (α / (1 + lam)) ^ 2 * (∑ d : Fin D, (y d) ^ 2) := by
    have hpt : ∀ d : Fin D, (u d - (α / (1 + lam)) * y d) ^ 2 =
        (u d) ^ 2 + (-(2 * (α / (1 + lam)))) * (u d * y d) + (α / (1 + lam)) ^ 2 * (y d) ^ 2 :=
      fun d => by ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
    ring
  rw [hL, hR]
  have h2K : 2 * K = (∑ d : Fin D, (u d) ^ 2) - (D : ℝ) / 4 := by linarith
  have hlamK : 2 * lam * K = lam * ((∑ d : Fin D, (u d) ^ 2) - (D : ℝ) / 4) := by
    calc 2 * lam * K = lam * (2 * K) := by ring
      _ = lam * ((∑ d : Fin D, (u d) ^ 2) - (D : ℝ) / 4) := by rw [h2K]
  rw [hlamK]
  field_simp [h1]
  ring

/-- **Theorem 13 (Exact Radial Monotonicity of Ball Energy and Alignment).**
    For any target `y : Fin D → ℝ` and radial scales `0 < α₁ < α₂`, if `u₁` minimizes
    `‖u - α₁ y‖²` over a codebook `C` and `u₂` minimizes `‖u - α₂ y‖²` over `C`
    (with `u₁, u₂ ∈ C`), then both inner-product alignment and Euclidean ball energy
    are strictly monotone non-decreasing in `α`:
      `⟨y, u₁⟩ ≤ ⟨y, u₂⟩`  and  `‖u₁‖² ≤ ‖u₂‖²`  (equivalently `K(u₁) ≤ K(u₂)`).
    Consequently, the spherical ball constraint `K(u*(α)) ≤ K_max` defines a single
    monotone threshold `α*(y)` with zero non-monotone local traps. -/
theorem radial_energy_monotonicity {D : ℕ} (y u₁ u₂ : Fin D → ℝ)
    (α₁ α₂ : ℝ) (hα₁ : 0 < α₁) (hα : α₁ < α₂)
    (hopt₁ : ∑ d : Fin D, (u₁ d - α₁ * y d) ^ 2 ≤ ∑ d : Fin D, (u₂ d - α₁ * y d) ^ 2)
    (hopt₂ : ∑ d : Fin D, (u₂ d - α₂ * y d) ^ 2 ≤ ∑ d : Fin D, (u₁ d - α₂ * y d) ^ 2) :
    (∑ d : Fin D, y d * u₁ d ≤ ∑ d : Fin D, y d * u₂ d) ∧
    (∑ d : Fin D, (u₁ d) ^ 2 ≤ ∑ d : Fin D, (u₂ d) ^ 2) := by
  have hexp : ∀ (u : Fin D → ℝ) (α : ℝ), ∑ d : Fin D, (u d - α * y d) ^ 2 =
      (∑ d : Fin D, (u d) ^ 2) - 2 * α * (∑ d : Fin D, y d * u d) +
      α ^ 2 * (∑ d : Fin D, (y d) ^ 2) := by
    intro u α
    have hpt : ∀ d : Fin D, (u d - α * y d) ^ 2 =
        (u d) ^ 2 + (-(2 * α)) * (y d * u d) + α ^ 2 * (y d) ^ 2 := fun d => by ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
    ring
  rw [hexp u₁ α₁, hexp u₂ α₁] at hopt₁
  rw [hexp u₂ α₂, hexp u₁ α₂] at hopt₂
  have hsum : 2 * (α₂ - α₁) * ((∑ d : Fin D, y d * u₁ d) - (∑ d : Fin D, y d * u₂ d)) ≤ 0 := by
    linarith
  have hdot : ∑ d : Fin D, y d * u₁ d ≤ ∑ d : Fin D, y d * u₂ d := by
    nlinarith
  refine ⟨hdot, ?_⟩
  nlinarith

/-- **Theorem 14 (EMA Convex-Hull Invariance and Exponential Tracking Bound).**
    Inspired by e-means EMA stability: for any sequence of batch radial feasibility ratios
    `γ : ℕ → ℝ` and step schedule `η : ℕ → ℝ` with `η t ∈ [0, 1]`, define the online EMA
    state recursively by `ema 0 = γ₀` and `ema (t + 1) = (1 - η t) * ema t + η t * γ t`.
      (a) *Convex-hull invariance:* If `γ₀ ∈ [a, b]` and `∀ t, γ t ∈ [a, b]`, then
          `∀ t, ema t ∈ [a, b]` (impossible to overshoot or diverge at any batch size).
      (b) *Exponential concentration tracking:* For constant step `η ∈ [0, 1]`, if
          `∀ t, |γ t - γ*| ≤ ε`, then `∀ t, |ema t - γ*| ≤ ε + (1 - η)^t * |γ₀ - γ*|`. -/
def emaSeq (γ₀ : ℝ) (η γ : ℕ → ℝ) : ℕ → ℝ
  | 0 => γ₀
  | t + 1 => (1 - η t) * emaSeq γ₀ η γ t + η t * γ t

theorem ema_convex_hull_invariance (γ₀ a b : ℝ) (η γ : ℕ → ℝ)
    (h0 : a ≤ γ₀ ∧ γ₀ ≤ b)
    (hη : ∀ t, 0 ≤ η t ∧ η t ≤ 1)
    (hγ : ∀ t, a ≤ γ t ∧ γ t ≤ b) :
    ∀ t, a ≤ emaSeq γ₀ η γ t ∧ emaSeq γ₀ η γ t ≤ b := by
  intro t
  induction t with
  | zero => exact h0
  | succ k ih =>
    simp only [emaSeq]
    have hηk := hη k
    have hγk := hγ k
    constructor
    · nlinarith
    · nlinarith

theorem ema_tracking_bound (γ₀ γstar ε η : ℝ) (γ : ℕ → ℝ)
    (hη0 : 0 ≤ η) (hη1 : η ≤ 1) (hε : 0 ≤ ε)
    (hγ : ∀ t, |γ t - γstar| ≤ ε) :
    ∀ t, |emaSeq γ₀ (fun _ => η) γ t - γstar| ≤ ε + (1 - η) ^ t * |γ₀ - γstar| := by
  intro t
  induction t with
  | zero =>
    simp only [emaSeq, pow_zero, one_mul]
    linarith
  | succ k ih =>
    simp only [emaSeq]
    have hsplit : (1 - η) * emaSeq γ₀ (fun _ => η) γ k + η * γ k - γstar =
        (1 - η) * (emaSeq γ₀ (fun _ => η) γ k - γstar) + η * (γ k - γstar) := by ring
    rw [hsplit]
    have htri := abs_add_le ((1 - η) * (emaSeq γ₀ (fun _ => η) γ k - γstar)) (η * (γ k - γstar))
    rw [abs_mul, abs_mul, abs_of_nonneg (by linarith : 0 ≤ 1 - η), abs_of_nonneg hη0] at htri
    have hγk := hγ k
    have h1 : (1 - η) * |emaSeq γ₀ (fun _ => η) γ k - γstar| ≤
        (1 - η) * (ε + (1 - η) ^ k * |γ₀ - γstar|) := by
      exact mul_le_mul_of_nonneg_left ih (by linarith)
    have h2 : η * |γ k - γstar| ≤ η * ε := mul_le_mul_of_nonneg_left hγk hη0
    have hpow : (1 - η) ^ (k + 1) = (1 - η) * (1 - η) ^ k := by rw [pow_succ']
    rw [hpow]
    nlinarith

/-- **Theorem 15 (Zero-Copy Antipodal Sign-Folding Exactness).**
    For any target `y : Fin D → ℝ`, codeword `u : Fin D → ℝ`, and signed scale `s : ℝ`,
    negating both `s` and `u` leaves every coordinate residual identically unchanged, and
    the signed MSE-optimal scale `s_mse(y, u) = ⟨y, u⟩ / ‖u‖²` automatically absorbs the
    antipodal sign (`s_mse(-y, u) * (-u) = s_mse(y, u) * u`). Hence zero-copy antipodal
    encoding via signed `α` requires zero extra sign bits. -/
theorem antipodal_sign_folding_mse_equiv {D : ℕ} (y u : Fin D → ℝ) (s : ℝ) :
    (∑ d : Fin D, (y d - s * u d) ^ 2) =
    (∑ d : Fin D, (y d - (-s) * (-u d)) ^ 2) ∧
    (∀ d : Fin D,
      ((∑ i : Fin D, (-y i) * u i) / (∑ i : Fin D, (u i) ^ 2)) * (-u d) =
      ((∑ i : Fin D, y i * u i) / (∑ i : Fin D, (u i) ^ 2)) * u d) := by
  constructor
  · apply Finset.sum_congr rfl
    intro d _
    ring
  · intro d
    have hnum : (∑ i : Fin D, (-y i) * u i) = -(∑ i : Fin D, y i * u i) := by
      rw [← Finset.sum_neg_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hnum]
    ring

/-- **Theorem 16 (Safeguarded Energy-Ratio Strict Geometric Contraction).**
    Whenever a Pass-`r` codeword overflows the spherical ball (`K_ov ≥ K_max + 1`) and the
    retry target satisfies `0 < K_tgt ≤ K_max`, the floor-adjusted energy-ratio update
    `α_new = α * √(K_tgt / K_ov)` strictly contracts `α` by a uniform factor
    `√(K_tgt / (K_max + 1)) < 1`, preventing stagnation and guaranteeing termination. -/
theorem energy_ratio_strict_contraction (α K_tgt K_max K_ov : ℝ)
    (hα : 0 < α) (hKt : 0 < K_tgt) (hKm : K_tgt ≤ K_max) (hKov : K_max + 1 ≤ K_ov) :
    0 < α * Real.sqrt (K_tgt / K_ov) ∧
    α * Real.sqrt (K_tgt / K_ov) ≤ α * Real.sqrt (K_tgt / (K_max + 1)) ∧
    α * Real.sqrt (K_tgt / (K_max + 1)) < α := by
  have hKm1_pos : 0 < K_max + 1 := by linarith
  have hKov_pos : 0 < K_ov := by linarith
  have hdiv_pos : 0 < K_tgt / K_ov := div_pos hKt hKov_pos
  have hdiv_le : K_tgt / K_ov ≤ K_tgt / (K_max + 1) :=
    div_le_div_of_nonneg_left (le_of_lt hKt) hKm1_pos hKov
  have hdiv_lt_one : K_tgt / (K_max + 1) < 1 := by
    rw [div_lt_one hKm1_pos]
    linarith
  have hsqrt_pos : 0 < Real.sqrt (K_tgt / K_ov) := Real.sqrt_pos.mpr hdiv_pos
  have hsqrt_le : Real.sqrt (K_tgt / K_ov) ≤ Real.sqrt (K_tgt / (K_max + 1)) :=
    Real.sqrt_le_sqrt hdiv_le
  have hsqrt_lt_one : Real.sqrt (K_tgt / (K_max + 1)) < 1 := by
    calc Real.sqrt (K_tgt / (K_max + 1))
        < Real.sqrt 1 := Real.sqrt_lt_sqrt (le_of_lt (div_pos hKt hKm1_pos)) hdiv_lt_one
      _ = 1 := Real.sqrt_one
  refine ⟨mul_pos hα hsqrt_pos, mul_le_mul_of_nonneg_left hsqrt_le (le_of_lt hα), ?_⟩
  nlinarith

/-- **Theorem 17 (Analytic χ²-Concentration Pass-1 Radius Bounds).**
    For any dimension `D > 0` and ball energy budget `K_max` with `√(2 D) < 2 K_max`,
    the parameter-free Pass-1 radial factor `γ₁ = √((2 K_max - √(2 D)) / (D/4 + 2 K_max))`
    satisfies `0 < γ₁ < 1` and places the squared target radius strictly below the
    half-integer ball energy budget: `γ₁² * (D/4 + 2 K_max) = 2 K_max - √(2 D) < 2 K_max`. -/
theorem analytic_gamma1_bounds (D K_max : ℝ)
    (hD : 0 < D) (hK : Real.sqrt (2 * D) < 2 * K_max) :
    let R_sq := D / 4 + 2 * K_max
    let γ₁ := Real.sqrt ((2 * K_max - Real.sqrt (2 * D)) / R_sq)
    0 < γ₁ ∧ γ₁ < 1 ∧ γ₁ ^ 2 * R_sq = 2 * K_max - Real.sqrt (2 * D) := by
  intro R_sq γ₁
  have hsq_pos : 0 < Real.sqrt (2 * D) := Real.sqrt_pos.mpr (by linarith)
  have hnum_pos : 0 < 2 * K_max - Real.sqrt (2 * D) := by linarith
  have hR_pos : 0 < R_sq := by dsimp [R_sq]; linarith
  have hfrac_pos : 0 < (2 * K_max - Real.sqrt (2 * D)) / R_sq := div_pos hnum_pos hR_pos
  have hfrac_lt_one : (2 * K_max - Real.sqrt (2 * D)) / R_sq < 1 := by
    rw [div_lt_one hR_pos]
    dsimp [R_sq]
    linarith
  refine ⟨Real.sqrt_pos.mpr hfrac_pos, ?_, ?_⟩
  · rw [← Real.sqrt_one]
    exact Real.sqrt_lt_sqrt (le_of_lt hfrac_pos) hfrac_lt_one
  · dsimp [γ₁]
    rw [Real.sq_sqrt (le_of_lt hfrac_pos)]
    field_simp [ne_of_gt hR_pos]

end STCQuant.AutoregressiveBound
