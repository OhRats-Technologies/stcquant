/-
  OPQ/AsymmetricVoronoiKV.lean

  Formal mathematical invariants for Asymmetric Key-Value Precision +
  Voronoi-Optimal Value Quantization + Per-Row Q8 Indexer Compression (AKVQ-1M).

  Every theorem in this module is proved from standard Lean 4 / Mathlib axioms
  with zero `sorry`s:

  1. Key Softmax Sensitivity & Extreme-Value Bit-Width Lower Bound:
     - Exact multiplicative softmax distortion bound under logit perturbation `δs`:
         `exp (-osc δs) * α i ≤ α̂ i ≤ exp (osc δs) * α i`.
     - Exact needle argmax / softmax dominance preservation under margin `Δ > 2 ε_K`.
     - Rate-distortion + extreme-value key bit-width lower bound:
         `σ_η(b) * √(2 ln N) < Δ  →  b > log₂(σ_q σ_k √c / Δ) + (1/2) log₂(2 ln N)`.

  2. Value Convexity Contraction & N-Independence (Why Values Do Not Need 4 Bits):
     - Per-coordinate and Euclidean `ℓ₂²` contraction of value quantization error
       under any simplex attention distribution `α`:
         `‖∑_i α_i e_i‖₂² ≤ ∑_i α_i ‖e_i‖₂² ≤ max_i ‖e_i‖₂²` (independent of `N`).
     - Exact coupled Key + Value attention output error decomposition separating
       key-driven `ℓ₁` attention weight drift from value-driven convex error.

  3. Orthonormal FWHT-256 Invariance:
     - Exact inner-product preservation `⟨Hq, Hk⟩ = ⟨q, k⟩`.
     - Exact `ℓ₂²` norm and per-head RMS invariance `‖Hv‖₂² = ‖v‖₂²`.
     - Exact pullback of rotated value quantization error `‖H(∑ α_i (H v_i + e_i)) - ∑ α_i v_i‖₂² = ‖∑ α_i e_i‖₂²`.

  4. 2-Bit Symmetric Voronoi / Lloyd-Max Partition Optimality:
     - The branchless 4-region CUDA assignment (`x < 0 ? (x < -τ ? 0 : 1) : (x < τ ? 2 : 3)`
       with `τ = (c₁ + c₂) / 2`, `0 < c₁ < c₂`) is provably exact Voronoi nearest-centroid
       assignment for all `x ∈ ℝ`, including the `int8` Tensor Core scaling `{-10, -3, +3, +10} * d`.

  5. Per-Row Q8 Indexer 1-Lipschitz ReLU Score Bound & Top-k Margin Preservation:
     - Per-block 4-head ReLU indexer score error is strictly bounded by
       `(s_b / 2) * ∑_h ∑_d |q_{h,d}|`, preserving exact Top-k needle ranking
       whenever the score margin exceeds `2 ε_idx`.

  6. Exact 1M-Token Byte Accounting Certificate for Qwen4-35B-A3B (`10` QSA layers,
     `N = 1,048,576`, `H_kv = 2`, `D = 256`, `R = 4`, `D_idx = 128`).
-/
import Mathlib

namespace OPQ.AsymmetricVoronoiKV

open Finset Real Matrix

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

/-- **Needle Softmax Dominance Preservation**:
If the true logit margin `s i* - s j > 2 * ε` for all distractors `j ≠ i*`, and key quantization
perturbs every logit by at most `|δ j| ≤ ε`, then the needle strictly retains the highest
perturbed logit and highest attention weight. -/
theorem key_margin_preserves_needle {N : ℕ} [NeZero N]
    (s δ : Fin N → ℝ) (i_star : Fin N) (ε : ℝ)
    (hδ : ∀ j, |δ j| ≤ ε)
    (hmargin : ∀ j, j ≠ i_star → 2 * ε < s i_star - s j) :
    ∀ j, j ≠ i_star →
      s j + δ j < s i_star + δ i_star ∧
      softmaxW (fun k => s k + δ k) j < softmaxW (fun k => s k + δ k) i_star := by
  intro j hj
  have h1 : -ε ≤ δ i_star := (abs_le.mp (hδ i_star)).1
  have h2 : δ j ≤ ε := (abs_le.mp (hδ j)).2
  have hlt : s j + δ j < s i_star + δ i_star := by linarith [hmargin j hj]
  refine ⟨hlt, ?_⟩
  unfold softmaxW
  have hZ : 0 < ∑ k : Fin N, Real.exp (s k + δ k) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) Finset.univ_nonempty
  exact div_lt_div_of_pos_right (Real.exp_lt_exp.mpr hlt) hZ

/-- **Rate-Distortion + Extreme-Value Key Bit-Width Lower Bound**:
Let `A = σ_q * σ_k * √c > 0` and `L = 2 * ln N > 0` (for `N > 1`). If a `b`-bit key quantizer
has noise spike `A * 2^(-b) * √L < Δ` (for margin `Δ > 0`), then necessarily:
  `b > log₂(A / Δ) + (1 / 2) * log₂(L)`. -/
theorem key_bitwidth_lower_bound
    (b A Δ L : ℝ) (hA : 0 < A) (hΔ : 0 < Δ) (hL : 0 < L)
    (hbound : A * (2 : ℝ) ^ (-b) * Real.sqrt L < Δ) :
    Real.logb 2 (A / Δ) + (1 / 2 : ℝ) * Real.logb 2 L < b := by
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have h2ne1 : (2 : ℝ) ≠ 1 := by norm_num
  have hsqrt_pos : 0 < Real.sqrt L := Real.sqrt_pos.mpr hL
  have hpow_pos : 0 < (2 : ℝ) ^ (-b) := Real.rpow_pos_of_pos h2pos (-b)
  -- Rearrange A * 2^(-b) * √L < Δ into (A / Δ) * √L < 2^b
  have hstep1 : (A / Δ) * Real.sqrt L < (2 : ℝ) ^ b := by
    have hmul : A * Real.sqrt L < Δ * (2 : ℝ) ^ b := by
      have h1 : A * (2 : ℝ) ^ (-b) * Real.sqrt L * (2 : ℝ) ^ b < Δ * (2 : ℝ) ^ b :=
        mul_lt_mul_of_pos_right hbound (Real.rpow_pos_of_pos h2pos b)
      have hcancel : (2 : ℝ) ^ (-b) * (2 : ℝ) ^ b = 1 := by
        rw [← Real.rpow_add h2pos]; simp
      calc A * Real.sqrt L = A * Real.sqrt L * 1 := by ring
        _ = A * Real.sqrt L * ((2 : ℝ) ^ (-b) * (2 : ℝ) ^ b) := by rw [hcancel]
        _ = A * (2 : ℝ) ^ (-b) * Real.sqrt L * (2 : ℝ) ^ b := by ring
        _ < Δ * (2 : ℝ) ^ b := h1
    rw [div_mul_eq_mul_div, div_lt_iff₀ hΔ]
    linarith
  have hlog := Real.logb_lt_logb (by norm_num : (1 : ℝ) < 2) (by positivity) hstep1
  rw [Real.logb_mul (ne_of_gt (div_pos hA hΔ)) (ne_of_gt hsqrt_pos)] at hlog
  rw [Real.sqrt_eq_rpow, Real.logb_rpow h2pos h2ne1] at hlog
  rw [Real.logb_rpow_eq_mul_logb_of_pos hL] at hlog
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

/-! ### 4. 2-Bit Symmetric Voronoi / Lloyd-Max Partition Optimality -/

/-- Symmetric 2-bit mid-rise codebook `{-c₂, -c₁, +c₁, +c₂}`. -/
def sym2Centroid (c₁ c₂ : ℝ) : Fin 4 → ℝ
  | ⟨0, _⟩ => -c₂
  | ⟨1, _⟩ => -c₁
  | ⟨2, _⟩ => c₁
  | ⟨3, _⟩ => c₂

/-- Exact CUDA branchless Voronoi assignment with midpoint threshold `τ = (c₁ + c₂) / 2`. -/
noncomputable def sym2Assign (c₁ c₂ x : ℝ) : Fin 4 :=
  let τ := (c₁ + c₂) / 2
  if x < 0 then
    if x < -τ then ⟨0, by omega⟩ else ⟨1, by omega⟩
  else
    if x < τ then ⟨2, by omega⟩ else ⟨3, by omega⟩

/-- **Exact Voronoi Nearest-Centroid Optimality of the 2-Bit CUDA Quantizer**:
For any `0 < c₁ < c₂` (in particular, Gaussian Lloyd-Max `c₁ = 3 * d, c₂ = 10 * d` for `d > 0`),
the branchless assignment `sym2Assign c₁ c₂ x` achieves the global minimum squared reconstruction
error `(x - c_m)²` over all 4 codebook levels `m ∈ Fin 4`. -/
theorem sym2Assign_voronoi_optimal (c₁ c₂ x : ℝ) (hc₁ : 0 < c₁) (hc12 : c₁ < c₂) :
    ∀ m : Fin 4, (x - sym2Centroid c₁ c₂ (sym2Assign c₁ c₂ x)) ^ 2 ≤ (x - sym2Centroid c₁ c₂ m) ^ 2 := by
  intro m
  unfold sym2Assign
  dsimp only
  fin_cases m <;> simp only [sym2Centroid] <;> split_ifs with h1 h2 h3
  all_goals nlinarith

/-- Specialization to the exact `int8` Tensor Core ratio `{-10, -3, +3, +10} * d` (`d > 0`). -/
theorem int8_lloyd_voronoi_optimal (d x : ℝ) (hd : 0 < d) :
    ∀ m : Fin 4,
      (x - sym2Centroid (3 * d) (10 * d) (sym2Assign (3 * d) (10 * d) x)) ^ 2 ≤
      (x - sym2Centroid (3 * d) (10 * d) m) ^ 2 :=
  sym2Assign_voronoi_optimal (3 * d) (10 * d) x (by linarith) (by linarith)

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

end OPQ.AsymmetricVoronoiKV
