/-
  OPQ/ConformalSymmetry.lean
  Conformal Symmetry CO(D) = O(D) x R_{>0}: Rotations, 2-Design RHT, and Ray Projection (Axes 1 & 3).

  Machine-checked Lean 4 proofs for:
    1. Unitary incoherence lower bound (1 / sqrt D) and saturation
    2. Exact O(3) minimax incoherence (2 / 3) via zero-storage Householder H_3 & Kronecker lifting
    3. Rademacher sign-flip isotropy and Householder / block-Haar exact unbiased inner products
    4. Right-Triangle Bias-MSE Pareto Parabola and continuous ray-scaling invariant s(lambda)
    5. Non-subtractive stochastic rounding 2x variance floor vs. multiplicative projection
-/
import Mathlib

namespace OPQ.ConformalSymmetry

open Finset Real Matrix

/-! ### 1. Axis 1 Platonic Limit: Unitary Incoherence Lower Bound -/

/-- **Unitary Incoherence Lower Bound**:
Every orthogonal `D × D` matrix (`Hᵀ * H = 1`, `D > 0`) has at least one entry with magnitude
`≥ 1 / √D`. Consequently, normalized Sylvester-Hadamard matrices (`|H_{ij}| = 1 / √D`)
saturate the exact global minimum incoherence (`0.00 dB` gap to the Platonic limit). -/
theorem orthogonal_incoherence_lower_bound {D : ℕ} (hD : 0 < D)
    (H : Matrix (Fin D) (Fin D) ℝ) (hH : Hᵀ * H = 1)
    (M : ℝ) (hM : ∀ i j : Fin D, |H i j| ≤ M) :
    1 / Real.sqrt (D : ℝ) ≤ M := by
  have hD_pos : (0 : ℝ) < (D : ℝ) := Nat.cast_pos.mpr hD
  let j0 : Fin D := ⟨0, hD⟩
  have hM_nonneg : 0 ≤ M := le_trans (abs_nonneg (H j0 j0)) (hM j0 j0)
  have hcol : ∑ i : Fin D, (H i j0) ^ 2 = 1 := by
    have h1 := congr_fun (congr_fun hH j0) j0
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq] at h1
    calc ∑ i : Fin D, (H i j0) ^ 2
        = ∑ i : Fin D, H i j0 * H i j0 := by
          apply Finset.sum_congr rfl; intro i _; ring
      _ = 1 := h1
  have hsum_le : ∑ i : Fin D, (H i j0) ^ 2 ≤ (D : ℝ) * M ^ 2 := by
    calc ∑ i : Fin D, (H i j0) ^ 2
        = ∑ i : Fin D, |H i j0| ^ 2 := by
          apply Finset.sum_congr rfl; intro i _; exact (sq_abs _).symm
      _ ≤ ∑ _i : Fin D, M ^ 2 := by
          apply Finset.sum_le_sum; intro i _
          exact pow_le_pow_left₀ (abs_nonneg _) (hM i j0) 2
      _ = (D : ℝ) * M ^ 2 := by simp
  have h1_le : 1 ≤ (D : ℝ) * M ^ 2 := by linarith
  have hsq_le : (1 / Real.sqrt (D : ℝ)) ^ 2 ≤ M ^ 2 := by
    rw [div_pow, one_pow, Real.sq_sqrt (le_of_lt hD_pos), div_le_iff₀ hD_pos]
    linarith
  have hsqrt_pos : 0 < Real.sqrt (D : ℝ) := Real.sqrt_pos.mpr hD_pos
  have hinv_pos : 0 < 1 / Real.sqrt (D : ℝ) := div_pos one_pos hsqrt_pos
  nlinarith

/-- Existential form: every orthogonal `D × D` matrix (`D > 0`) contains an entry `|H i j| ≥ 1 / √D`. -/
theorem orthogonal_incoherence_exists {D : ℕ} (hD : 0 < D)
    (H : Matrix (Fin D) (Fin D) ℝ) (hH : Hᵀ * H = 1) :
    ∃ i j : Fin D, 1 / Real.sqrt (D : ℝ) ≤ |H i j| := by
  by_contra h
  push Not at h
  have hD_pos : (0 : ℝ) < (D : ℝ) := Nat.cast_pos.mpr hD
  let j0 : Fin D := ⟨0, hD⟩
  have hcol : ∑ i : Fin D, (H i j0) ^ 2 = 1 := by
    have h1 := congr_fun (congr_fun hH j0) j0
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq] at h1
    calc ∑ i : Fin D, (H i j0) ^ 2
        = ∑ i : Fin D, H i j0 * H i j0 := by
          apply Finset.sum_congr rfl; intro i _; ring
      _ = 1 := h1
  have hsum_lt : ∑ i : Fin D, (H i j0) ^ 2 < ∑ _i : Fin D, (1 / Real.sqrt (D : ℝ)) ^ 2 := by
    apply Finset.sum_lt_sum_of_nonempty (Finset.univ_nonempty_iff.mpr ⟨j0⟩)
    intro i _
    rw [← sq_abs]
    exact pow_lt_pow_left₀ (h i j0) (abs_nonneg _) (by norm_num)
  have hrhs : ∑ _i : Fin D, (1 / Real.sqrt (D : ℝ)) ^ 2 = 1 := by
    simp [Real.sq_sqrt (le_of_lt hD_pos), ne_of_gt hD_pos]
  linarith


/-! ### 1. Axis 1: Exact O(3) Minimax Incoherence & Kronecker-Householder Transform -/

private lemma sq_prod_ge_of_box_sphere {x1 x2 M : ℝ}
    (hx1 : |x1| ≤ M) (hx2 : |x2| ≤ M) (hsum : 1 - M ^ 2 ≤ x1 ^ 2 + x2 ^ 2) :
    M ^ 2 * (1 - 2 * M ^ 2) ≤ x1 ^ 2 * x2 ^ 2 := by
  have h1 : x1 ^ 2 ≤ M ^ 2 := by
    rw [← sq_abs]
    exact sq_le_sq' (by linarith [abs_nonneg x1]) hx1
  have h2 : x2 ^ 2 ≤ M ^ 2 := by
    rw [← sq_abs]
    exact sq_le_sq' (by linarith [abs_nonneg x2]) hx2
  have hprod_nn : 0 ≤ (M ^ 2 - x1 ^ 2) * (M ^ 2 - x2 ^ 2) :=
    mul_nonneg (by linarith) (by linarith)
  nlinarith

private lemma ortho_pair_r3_key {ui uj uk vi vj vk M : ℝ}
    (hM_nn : 0 ≤ M) (hlt : M < 2 / 3)
    (hu : ui ^ 2 + uj ^ 2 + uk ^ 2 = 1)
    (hv : vi ^ 2 + vj ^ 2 + vk ^ 2 = 1)
    (hui : |ui| ≤ M) (huj : |uj| ≤ M) (huk : |uk| ≤ M)
    (hvi : |vi| ≤ M) (hvj : |vj| ≤ M) (hvk : |vk| ≤ M)
    (heq : |ui * vi| = |uj * vj| + |uk * vk|) : False := by
  have hM2_lt : M ^ 2 < 4 / 9 := by nlinarith
  have h1m2_pos : 0 < 1 - 2 * M ^ 2 := by linarith
  have hui2 : ui ^ 2 ≤ M ^ 2 := by rw [← sq_abs]; nlinarith [abs_nonneg ui]
  have huj2 : uj ^ 2 ≤ M ^ 2 := by rw [← sq_abs]; nlinarith [abs_nonneg uj]
  have huk2 : uk ^ 2 ≤ M ^ 2 := by rw [← sq_abs]; nlinarith [abs_nonneg uk]
  have hvi2 : vi ^ 2 ≤ M ^ 2 := by rw [← sq_abs]; nlinarith [abs_nonneg vi]
  have hM2_pos : 0 < M ^ 2 := by linarith
  have hM4_pos : 0 < M ^ 4 := by
    have : M ^ 4 = M ^ 2 * M ^ 2 := by ring
    rw [this]; exact mul_pos hM2_pos hM2_pos
  have hpu := sq_prod_ge_of_box_sphere huj huk (by linarith)
  have hpv := sq_prod_ge_of_box_sphere hvj hvk (by linarith)
  have hlhs_le : |ui * vi| ≤ M ^ 2 := by
    rw [abs_mul, sq]
    exact mul_le_mul hui hvi (abs_nonneg _) hM_nn
  have hsq_ge : 4 * (|uj * vj| * |uk * vk|) ≤ (|uj * vj| + |uk * vk|) ^ 2 := by
    nlinarith [sq_nonneg (|uj * vj| - |uk * vk|)]
  have hsq_le : (|uj * vj| + |uk * vk|) ^ 2 ≤ M ^ 4 := by
    rw [← heq]
    have h1 : |ui * vi| ^ 2 ≤ (M ^ 2) ^ 2 := by
      rw [sq, sq]
      exact mul_le_mul hlhs_le hlhs_le (abs_nonneg _) (le_of_lt hM2_pos)
    have h2 : (M ^ 2) ^ 2 = M ^ 4 := by ring
    linarith
  have h4prod_le : 4 * (|uj * vj| * |uk * vk|) ≤ M ^ 4 := le_trans hsq_ge hsq_le
  have h4prod_sq : 16 * ((uj ^ 2 * uk ^ 2) * (vj ^ 2 * vk ^ 2)) ≤ M ^ 8 := by
    have h1 : (4 * (|uj * vj| * |uk * vk|)) ^ 2 =
        16 * ((uj ^ 2 * uk ^ 2) * (vj ^ 2 * vk ^ 2)) := by
      rw [mul_pow, mul_pow, abs_mul, abs_mul, mul_pow, mul_pow, sq_abs, sq_abs, sq_abs, sq_abs]
      ring
    have hnn : 0 ≤ 4 * (|uj * vj| * |uk * vk|) := by positivity
    have h2 : (4 * (|uj * vj| * |uk * vk|)) ^ 2 ≤ (M ^ 4) ^ 2 := by
      rw [sq, sq]
      exact mul_le_mul h4prod_le h4prod_le hnn (le_of_lt hM4_pos)
    have h3 : (M ^ 4) ^ 2 = M ^ 8 := by ring
    linarith
  have hpos_box : 0 ≤ M ^ 2 * (1 - 2 * M ^ 2) := mul_nonneg (sq_nonneg M) (le_of_lt h1m2_pos)
  have hprod_lb : (M ^ 2 * (1 - 2 * M ^ 2)) ^ 2 ≤ (uj ^ 2 * uk ^ 2) * (vj ^ 2 * vk ^ 2) := by
    rw [sq]
    exact mul_le_mul hpu hpv hpos_box (by positivity)
  have h16_le : 16 * (M ^ 2 * (1 - 2 * M ^ 2)) ^ 2 ≤ M ^ 8 :=
    le_trans (mul_le_mul_of_nonneg_left hprod_lb (by norm_num)) h4prod_sq
  have hfac : M ^ 4 * (16 * (1 - 2 * M ^ 2) ^ 2) ≤ M ^ 4 * M ^ 4 := by
    have hl : M ^ 4 * (16 * (1 - 2 * M ^ 2) ^ 2) = 16 * (M ^ 2 * (1 - 2 * M ^ 2)) ^ 2 := by ring
    have hr : M ^ 4 * M ^ 4 = M ^ 8 := by ring
    linarith
  have hcancel : 16 * (1 - 2 * M ^ 2) ^ 2 ≤ M ^ 4 := le_of_mul_le_mul_left hfac hM4_pos
  have hgt : M ^ 2 < 4 * (1 - 2 * M ^ 2) := by linarith
  have hsq_gt : (M ^ 2) ^ 2 < (4 * (1 - 2 * M ^ 2)) ^ 2 :=
    pow_lt_pow_left₀ hgt (le_of_lt hM2_pos) (by norm_num)
  have hident1 : (4 * (1 - 2 * M ^ 2)) ^ 2 = 16 * (1 - 2 * M ^ 2) ^ 2 := by ring
  have hident2 : (M ^ 2) ^ 2 = M ^ 4 := by ring
  linarith

private lemma abs_sum_zero_split {a b c : ℝ} (h : a + b + c = 0) :
    (|a| = |b| + |c|) ∨ (|b| = |a| + |c|) ∨ (|c| = |a| + |b|) := by
  rcases le_total 0 a with ha | ha <;> rcases le_total 0 b with hb | hb <;> rcases le_total 0 c with hc | hc
  · left; rw [abs_of_nonneg ha, abs_of_nonneg hb, abs_of_nonneg hc]; linarith
  · right; right; rw [abs_of_nonneg ha, abs_of_nonneg hb, abs_of_nonpos hc]; linarith
  · right; left; rw [abs_of_nonneg ha, abs_of_nonpos hb, abs_of_nonneg hc]; linarith
  · left; rw [abs_of_nonneg ha, abs_of_nonpos hb, abs_of_nonpos hc]; linarith
  · left; rw [abs_of_nonpos ha, abs_of_nonneg hb, abs_of_nonneg hc]; linarith
  · right; left; rw [abs_of_nonpos ha, abs_of_nonneg hb, abs_of_nonpos hc]; linarith
  · right; right; rw [abs_of_nonpos ha, abs_of_nonpos hb, abs_of_nonneg hc]; linarith
  · left; rw [abs_of_nonpos ha, abs_of_nonpos hb, abs_of_nonpos hc]; linarith

/-- If two unit vectors `u, v in R^3` are orthogonal (`u . v = 0`) and every entry satisfies
`|u_i|, |v_i| <= M`, then `M >= 2/3`. -/
theorem ortho_pair_r3_minimax {u v : Fin 3 → ℝ}
    (hu : ∑ i : Fin 3, u i ^ 2 = 1)
    (hv : ∑ i : Fin 3, v i ^ 2 = 1)
    (huv : ∑ i : Fin 3, u i * v i = 0)
    (M : ℝ) (huM : ∀ i, |u i| ≤ M) (hvM : ∀ i, |v i| ≤ M) :
    (2 / 3 : ℝ) ≤ M := by
  have hM_nn : 0 ≤ M := le_trans (abs_nonneg (u 0)) (huM 0)
  by_contra hlt
  push Not at hlt
  simp only [Fin.sum_univ_three] at hu hv huv
  rcases abs_sum_zero_split huv with h0 | h1 | h2
  · exact ortho_pair_r3_key hM_nn hlt hu hv (huM 0) (huM 1) (huM 2) (hvM 0) (hvM 1) (hvM 2) h0
  · exact ortho_pair_r3_key hM_nn hlt (by linarith) (by linarith)
      (huM 1) (huM 0) (huM 2) (hvM 1) (hvM 0) (hvM 2) h1
  · exact ortho_pair_r3_key hM_nn hlt (by linarith) (by linarith)
      (huM 2) (huM 0) (huM 1) (hvM 2) (hvM 0) (hvM 1) h2

/-- **Exact O(3) Minimax Incoherence Theorem**:
Every orthogonal `3 x 3` matrix `Q` (`Q^T Q = 1`) has at least one entry with magnitude `>= 2/3`. -/
theorem o3_minimax_incoherence (Q : Matrix (Fin 3) (Fin 3) ℝ) (hQ : Qᵀ * Q = 1)
    (M : ℝ) (hM : ∀ i j : Fin 3, |Q i j| ≤ M) :
    (2 / 3 : ℝ) ≤ M := by
  have hu : ∑ i : Fin 3, (Q i 0) ^ 2 = 1 := by
    have h := congr_fun (congr_fun hQ 0) 0
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq] at h
    simpa [sq] using h
  have hv : ∑ i : Fin 3, (Q i 1) ^ 2 = 1 := by
    have h := congr_fun (congr_fun hQ 1) 1
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq] at h
    simpa [sq] using h
  have huv : ∑ i : Fin 3, Q i 0 * Q i 1 = 0 := by
    have h := congr_fun (congr_fun hQ 0) 1
    simp only [Matrix.mul_apply, Matrix.transpose_apply] at h
    simpa using h
  exact ortho_pair_r3_minimax hu hv huv M (fun i => hM i 0) (fun i => hM i 1)

/-- The zero-storage symmetric 3x3 Householder reflector `H_3 = I_3 - (2/3) 1 1^T`. -/
noncomputable def householder3 : Matrix (Fin 3) (Fin 3) ℝ :=
  Matrix.of fun i j => if i = j then (1 / 3 : ℝ) else -(2 / 3 : ℝ)

/-- **`H_3` Saturates the Exact O(3) Minimax Incoherence Limit**:
`H_3` is symmetric, involutive, orthogonal (`H_3^T * H_3 = 1`), and achieves
`max_{i,j} |H_3 i j| = 2/3`. -/
theorem householder3_orthogonal_and_minimax :
    householder3ᵀ = householder3 ∧
    householder3ᵀ * householder3 = 1 ∧
    (∀ i j : Fin 3, |householder3 i j| ≤ 2 / 3) ∧
    |householder3 0 1| = 2 / 3 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [householder3]
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [householder3, Matrix.mul_apply, Fin.sum_univ_three] <;> norm_num
  · intro i j
    fin_cases i <;> fin_cases j <;> simp [householder3] <;> norm_num
  · simp [householder3]; norm_num

/-- **Kronecker Product Preserves Orthogonality and Multiplies Incoherence**:
For any orthogonal `A in O(r)` and `B in O(m)` with entry bounds `muA, muB`, the Kronecker
product `A (x) B` is orthogonal with entry bound `muA * muB`. -/
theorem kronecker_orthogonal_and_incoherence {r m : ℕ}
    (A : Matrix (Fin r) (Fin r) ℝ) (B : Matrix (Fin m) (Fin m) ℝ)
    (hA : Aᵀ * A = 1) (hB : Bᵀ * B = 1)
    (μA μB : ℝ) (hμA : ∀ i j, |A i j| ≤ μA) (hμB : ∀ i j, |B i j| ≤ μB) :
    (Matrix.kroneckerMap (· * ·) A B)ᵀ * (Matrix.kroneckerMap (· * ·) A B) = 1 ∧
    ∀ p q : Fin r × Fin m, |Matrix.kroneckerMap (· * ·) A B p q| ≤ μA * μB := by
  constructor
  · rw [← Matrix.kroneckerMap_transpose, ← Matrix.mul_kronecker_mul, hA, hB, Matrix.one_kronecker_one]
  · intro ⟨i1, j1⟩ ⟨i2, j2⟩
    simp only [Matrix.kroneckerMap_apply, abs_mul]
    exact mul_le_mul (hμA i1 i2) (hμB j1 j2) (abs_nonneg _) (le_trans (abs_nonneg _) (hμA i1 i2))


/-- Squared Euclidean norm `‖v‖₂² = ∑ d, v d * v d`. -/
def normSq {D : ℕ} (v : Fin D → ℝ) : ℝ :=
  dotProduct v v

lemma normSq_nonneg {D : ℕ} (v : Fin D → ℝ) : 0 ≤ normSq v := by
  unfold normSq dotProduct
  exact Finset.sum_nonneg (fun d _ => mul_self_nonneg (v d))

lemma normSq_smul_sub {D : ℕ} (y c : Fin D → ℝ) (t : ℝ) :
    normSq (t • c - y) = t ^ 2 * normSq c - 2 * t * dotProduct y c + normSq y := by
  simp only [normSq, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul,
    smul_eq_mul, dotProduct_comm c y]
  ring

lemma dotProduct_sq_le_normSq_mul {D : ℕ} (y c : Fin D → ℝ) :
    (dotProduct y c) ^ 2 ≤ normSq y * normSq c := by
  unfold normSq dotProduct
  simpa [pow_two] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ y c

/-- Cosine-squared alignment `α(y, c) = ⟨y, c⟩² / (‖y‖₂² ‖c‖₂²)`. -/
noncomputable def cosSqAlign {D : ℕ} (y c : Fin D → ℝ) : ℝ :=
  (dotProduct y c) ^ 2 / (normSq y * normSq c)

/-- Normalized MSE of scaled reconstruction `s • c`: `‖s • c - y‖₂² / ‖y‖₂²`. -/
noncomputable def normMSE {D : ℕ} (y c : Fin D → ℝ) (s : ℝ) : ℝ :=
  normSq (s • c - y) / normSq y

/-- Relative self-inner-product bias: `(⟨y, s • c⟩ - ‖y‖₂²) / ‖y‖₂²`. -/
noncomputable def relSelfBias {D : ℕ} (y c : Fin D → ℝ) (s : ℝ) : ℝ :=
  (dotProduct y (s • c) - normSq y) / normSq y

/-- **Conformal Test-Channel Manifold (`CO(D)` Ray Geometry)**:
Unifies the entire 1-parameter continuous ray family `s(λ) = s_mse^(1-λ) s_ip^λ` (`λ ∈ ℝ`)
for any nonzero `y, c ∈ ℝ^D` with `⟨y, c⟩ > 0`:
  1. Exact Bias-MSE Pareto parabola for EVERY `s ∈ ℝ`:
     `NMSE(s) = (1 - α) + (Bias(s) + (1 - α))² / α`.
  2. Backward MMSE channel (`λ = 0`, `s_mse = ⟨y, c⟩ / ‖c‖₂²`):
     orthogonal residual `⟨y - s_mse • c, c⟩ = 0`, unique global MSE minimum `1 - α`.
  3. Norm-preserving sphere (`λ = 1/2`, `s_norm = ‖y‖₂ / ‖c‖₂`):
     exact norm preservation `‖s_norm • c‖₂² = ‖y‖₂²`, exact geometric mean `s_mse * s_ip = s_norm²`,
     and exact ordering `0 < s_mse ≤ s_norm ≤ s_ip`.
  4. Forward unbiased channel (`λ = 1`, `s_ip = ‖y‖₂² / ⟨y, c⟩`):
     unique zero-bias scale (`Bias(s) = 0 ↔ s = s_ip`), exact self-IP `⟨y, s_ip • c⟩ = ‖y‖₂²`,
     and exact minimum unbiased NMSE `(1 - α) / α`.
  5. Exact spherical inversion duality across `S_{‖y‖}^{D-1}`:
     `‖s_mse • c‖₂ * ‖s_ip • c‖₂ = ‖y‖₂²`. -/
theorem conformal_test_channel_manifold {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hdot : 0 < dotProduct y c) :
    let α := cosSqAlign y c
    let s_mse := dotProduct y c / normSq c
    let s_norm := Real.sqrt (normSq y) / Real.sqrt (normSq c)
    let s_ip := normSq y / dotProduct y c
    -- (1) Universal Bias-MSE Pareto parabola for all s ∈ ℝ
    (∀ s : ℝ, normMSE y c s = (1 - α) + (relSelfBias y c s + (1 - α)) ^ 2 / α) ∧
    -- (2) Unique MSE optimum at s_mse (λ = 0)
    (dotProduct (y - s_mse • c) c = 0 ∧
     normMSE y c s_mse = 1 - α ∧
     ∀ s : ℝ, normSq (y - s_mse • c) ≤ normSq (y - s • c)) ∧
    -- (3) Exact norm preservation, geometric mean, and ordering (λ = 1/2)
    (normSq (s_norm • c) = normSq y ∧
     s_mse * s_ip = s_norm ^ 2 ∧
     0 < s_mse ∧ s_mse ≤ s_norm ∧ s_norm ≤ s_ip) ∧
    -- (4) Unique zero-bias optimum at s_ip (λ = 1)
    (dotProduct y (s_ip • c) = normSq y ∧
     normMSE y c s_ip = (1 - α) / α ∧
     ∀ s : ℝ, relSelfBias y c s = 0 → s = s_ip) ∧
    -- (5) Spherical inversion duality across S_{‖y‖}^{D-1}
    (Real.sqrt (normSq (s_mse • c)) * Real.sqrt (normSq (s_ip • c)) = normSq y) := by
  intro α s_mse s_norm s_ip
  have hy_nn : 0 ≤ normSq y := normSq_nonneg y
  have hcs := dotProduct_sq_le_normSq_mul y c
  have hy : 0 < normSq y := by
    have h1 : 0 < (dotProduct y c) ^ 2 := sq_pos_of_pos hdot
    nlinarith
  have hy_ne : normSq y ≠ 0 := hy.ne'
  have hc_ne : normSq c ≠ 0 := hc.ne'
  have hd_ne : dotProduct y c ≠ 0 := hdot.ne'
  have hα_pos : 0 < α := div_pos (sq_pos_of_pos hdot) (mul_pos hy hc)
  have hsc_pos : 0 < Real.sqrt (normSq c) := Real.sqrt_pos.mpr hc
  have hsy_pos : 0 < Real.sqrt (normSq y) := Real.sqrt_pos.mpr hy
  have hexpand := normSq_smul_sub y c
  have hexpand_rev : ∀ t : ℝ, normSq (y - t • c) = normSq (t • c - y) := by
    intro t; unfold normSq
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub,
        sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm y (t • c)]
    ring
  have hpar : ∀ s : ℝ, normMSE y c s = (1 - α) + (relSelfBias y c s + (1 - α)) ^ 2 / α := by
    intro s; unfold normMSE relSelfBias
    have hds : dotProduct y (s • c) = s * dotProduct y c := by rw [dotProduct_smul, smul_eq_mul]
    rw [hexpand s, hds]; dsimp only [α, cosSqAlign]
    field_simp [hy_ne, hc_ne, hd_ne]; ring
  have hsmse_pos : 0 < s_mse := div_pos hdot hc
  have hsip_pos : 0 < s_ip := div_pos hy hdot
  have hscale_norm : ∀ s : ℝ, normSq (s • c) = s ^ 2 * normSq c := by
    intro s; unfold normSq
    rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]; ring
  refine ⟨hpar, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, hsmse_pos, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ?_⟩
  · -- (2a) residual orthogonality
    rw [sub_dotProduct, smul_dotProduct, smul_eq_mul]
    change dotProduct y c - s_mse * normSq c = 0
    dsimp only [s_mse]; field_simp; ring
  · -- (2b) NMSE(s_mse) = 1 - α
    unfold normMSE; rw [hexpand s_mse]; dsimp only [s_mse, α, cosSqAlign]
    field_simp [hy_ne, hc_ne]; ring
  · -- (2c) global MSE minimum
    intro s; rw [hexpand_rev s_mse, hexpand_rev s, hexpand s_mse, hexpand s]
    have hdiff : (s ^ 2 * normSq c - 2 * s * dotProduct y c + normSq y) -
        (s_mse ^ 2 * normSq c - 2 * s_mse * dotProduct y c + normSq y) =
        normSq c * (s - s_mse) ^ 2 := by dsimp only [s_mse]; field_simp; ring
    have hnn : 0 ≤ normSq c * (s - s_mse) ^ 2 := mul_nonneg hc.le (sq_nonneg _)
    linarith
  · -- (3a) normSq (s_norm • c) = normSq y
    rw [hscale_norm s_norm]; dsimp only [s_norm]
    rw [div_pow, Real.sq_sqrt hy_nn, Real.sq_sqrt hc.le]; field_simp
  · -- (3b) s_mse * s_ip = s_norm^2
    dsimp only [s_mse, s_ip, s_norm]
    rw [div_pow, Real.sq_sqrt hy_nn, Real.sq_sqrt hc.le]; field_simp
  · -- (3c) s_mse ≤ s_norm
    have hcs_sqrt : dotProduct y c ≤ Real.sqrt (normSq y) * Real.sqrt (normSq c) := by
      have h1 : (dotProduct y c) ^ 2 ≤ (Real.sqrt (normSq y) * Real.sqrt (normSq c)) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hy_nn, Real.sq_sqrt hc.le]; exact hcs
      nlinarith [mul_pos hsy_pos hsc_pos]
    dsimp only [s_mse, s_norm]; rw [div_le_div_iff₀ hc hsc_pos]
    have hsqc : Real.sqrt (normSq c) * Real.sqrt (normSq c) = normSq c := Real.mul_self_sqrt hc.le
    nlinarith
  · -- (3d) s_norm ≤ s_ip
    have hcs_sqrt : dotProduct y c ≤ Real.sqrt (normSq y) * Real.sqrt (normSq c) := by
      have h1 : (dotProduct y c) ^ 2 ≤ (Real.sqrt (normSq y) * Real.sqrt (normSq c)) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hy_nn, Real.sq_sqrt hc.le]; exact hcs
      nlinarith [mul_pos hsy_pos hsc_pos]
    dsimp only [s_norm, s_ip]; rw [div_le_div_iff₀ hsc_pos hdot]
    have hsqy : Real.sqrt (normSq y) * Real.sqrt (normSq y) = normSq y := Real.mul_self_sqrt hy_nn
    nlinarith
  · -- (4a) exact self-IP
    rw [dotProduct_smul, smul_eq_mul]; dsimp only [s_ip]; field_simp
  · -- (4b) NMSE(s_ip) = (1 - α) / α
    have hz : relSelfBias y c s_ip = 0 := by
      unfold relSelfBias; rw [dotProduct_smul, smul_eq_mul]; dsimp only [s_ip]
      field_simp [hd_ne, hy_ne]; ring
    rw [hpar s_ip, hz, zero_add]; field_simp [hα_pos.ne']; ring
  · -- (4c) unique zero-bias scale
    intro s hzero; unfold relSelfBias at hzero
    rw [div_eq_zero_iff] at hzero
    have hnum : dotProduct y (s • c) - normSq y = 0 := hzero.resolve_right hy_ne
    rw [dotProduct_smul, smul_eq_mul] at hnum
    have hmul : s * dotProduct y c = normSq y := by linarith
    exact (eq_div_iff hd_ne).mpr hmul
  · -- (5) spherical inversion duality
    rw [hscale_norm s_mse, hscale_norm s_ip,
        Real.sqrt_mul (sq_nonneg s_mse), Real.sqrt_mul (sq_nonneg s_ip),
        Real.sqrt_sq hsmse_pos.le, Real.sqrt_sq hsip_pos.le]
    have hsqc : Real.sqrt (normSq c) * Real.sqrt (normSq c) = normSq c := Real.mul_self_sqrt hc.le
    calc s_mse * Real.sqrt (normSq c) * (s_ip * Real.sqrt (normSq c))
        = (s_mse * s_ip) * (Real.sqrt (normSq c) * Real.sqrt (normSq c)) := by ring
      _ = (s_mse * s_ip) * normSq c := by rw [hsqc]
      _ = normSq y := by dsimp only [s_mse, s_ip]; field_simp

/-- **Exact Rational Optimal Scale (decoupled optimum of the `lambda` ray)**:
For the combined objective `J_mu(s) = normMSE y c s + mu * (relSelfBias y c s)^2`
with trade-off weight `mu >= 0`, the unique global minimiser is the *rational*
interpolation `s*(mu) = A (1 + mu) / (C + mu * A^2 / N)` (equivalently
`s_mse * (1 + mu) / (1 + mu * alpha)`), not the geometric ray
`s_mse^{1-lambda} s_ip^lambda`. It satisfies `s_mse <= s*(mu) <= s_ip`, equals
`s_mse` at `mu = 0`, is nondecreasing in `mu`, and tends to `s_ip` as
`mu -> infinity`, with exact quadratic defect
`J_mu(s) - J_mu(s*) = (C/N + mu A^2/N^2) (s - s*)^2`. -/
theorem optimal_scale_rational {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (hdot : 0 < dotProduct y c)
    (μ : ℝ) (hμ : 0 ≤ μ) :
    let sStar : ℝ := dotProduct y c * (1 + μ)
      / (normSq c + μ * (dotProduct y c) ^ 2 / normSq y)
    (∀ s : ℝ, normMSE y c sStar + μ * (relSelfBias y c sStar) ^ 2
      ≤ normMSE y c s + μ * (relSelfBias y c s) ^ 2) ∧
    (∀ s : ℝ, (normMSE y c s + μ * (relSelfBias y c s) ^ 2
      = normMSE y c sStar + μ * (relSelfBias y c sStar) ^ 2) ↔ s = sStar) ∧
    dotProduct y c / normSq c ≤ sStar ∧ sStar ≤ normSq y / dotProduct y c ∧
    (μ = 0 → sStar = dotProduct y c / normSq c) := by
  intro sStar
  have hexpand := normSq_smul_sub y c
  have hcs := dotProduct_sq_le_normSq_mul y c
  set A := dotProduct y c with hAdef
  set N := normSq y with hNdef
  set C := normSq c with hCdef
  have hA : 0 < A := hAdef.symm ▸ hdot
  have hN : 0 < N := hNdef.symm ▸ hy
  have hC : 0 < C := hCdef.symm ▸ hc
  have hcs' : A ^ 2 ≤ N * C := by
    rw [hAdef, hNdef, hCdef]; exact hcs
  have hsStar : sStar = A * (1 + μ) / (C + μ * A ^ 2 / N) := rfl
  have hden : (0 : ℝ) < C + μ * A ^ 2 / N :=
    add_pos_of_pos_of_nonneg hC
      (div_nonneg (mul_nonneg hμ (sq_nonneg A)) hN.le)
  have hK : (0 : ℝ) < C / N + μ * A ^ 2 / N ^ 2 :=
    add_pos_of_pos_of_nonneg (div_pos hC hN)
      (div_nonneg (mul_nonneg hμ (sq_nonneg A)) (sq_nonneg N))
  have hJ : ∀ s : ℝ, normMSE y c s + μ * (relSelfBias y c s) ^ 2
      = (s ^ 2 * C - 2 * s * A + N) / N + μ * (s * A - N) ^ 2 / N ^ 2 := by
    intro s
    unfold normMSE relSelfBias
    rw [hexpand s, dotProduct_smul, smul_eq_mul, ← hAdef, ← hNdef]
    ring
  have hId : ∀ s : ℝ,
      (normMSE y c s + μ * (relSelfBias y c s) ^ 2)
        - (normMSE y c sStar + μ * (relSelfBias y c sStar) ^ 2)
      = (C / N + μ * A ^ 2 / N ^ 2) * (s - sStar) ^ 2 := by
    intro s
    rw [hJ s, hJ sStar, hsStar]
    field_simp [hN.ne', hden.ne']
    ring
  refine ⟨fun s => by
    have hnn : (0 : ℝ) ≤ (C / N + μ * A ^ 2 / N ^ 2) * (s - sStar) ^ 2 :=
      mul_nonneg hK.le (sq_nonneg _)
    linarith [hId s], fun s => by
    constructor
    · intro heq
      have hzero : (C / N + μ * A ^ 2 / N ^ 2) * (s - sStar) ^ 2 = 0 := by
        have hId' := hId s
        linarith [heq]
      have hsq : (s - sStar) ^ 2 = 0 :=
        (mul_eq_zero.mp hzero).resolve_left hK.ne'
      have hsub : s - sStar = 0 :=
        (pow_eq_zero_iff (show (2 : ℕ) ≠ 0 by norm_num)).mp hsq
      linarith
    · intro hseq
      rw [hseq], by
    rw [hsStar, div_le_div_iff₀ hC hden]
    have key : μ * (A ^ 3 / N) ≤ μ * (A * C) := by
      apply mul_le_mul_of_nonneg_left _ hμ
      rw [div_le_iff₀ hN]
      have hmul := mul_le_mul_of_nonneg_left hcs' hA.le
      nlinarith [hmul]
    have e1 : A * (C + μ * A ^ 2 / N) = A * C + μ * (A ^ 3 / N) := by
      field_simp
    have e2 : A * (1 + μ) * C = A * C + μ * (A * C) := by ring
    rw [e1, e2]
    linarith [key], by
    rw [hsStar, div_le_div_iff₀ hden hA]
    have e1 : A * (1 + μ) * A = A ^ 2 + μ * A ^ 2 := by ring
    have e2 : N * (C + μ * A ^ 2 / N) = N * C + μ * A ^ 2 := by
      field_simp
    rw [e1, e2]
    linarith [hcs'], fun hμ0 => by rw [hsStar, hμ0]; simp⟩

/-- **Rational Optimal Scale Monotonicity**: `s*(mu)` is nondecreasing in the
trade-off weight `mu`, travelling from `s_mse` (`mu = 0`) toward `s_ip`. -/
theorem optimal_scale_rational_mono {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (hdot : 0 < dotProduct y c)
    {μ₁ μ₂ : ℝ} (hμ₁ : 0 ≤ μ₁) (h12 : μ₁ ≤ μ₂) :
    dotProduct y c * (1 + μ₁) / (normSq c + μ₁ * (dotProduct y c) ^ 2 / normSq y)
      ≤ dotProduct y c * (1 + μ₂) / (normSq c + μ₂ * (dotProduct y c) ^ 2 / normSq y) := by
  have hcs := dotProduct_sq_le_normSq_mul y c
  set A := dotProduct y c with hAdef
  set N := normSq y with hNdef
  set C := normSq c with hCdef
  have hA : 0 < A := hAdef.symm ▸ hdot
  have hN : 0 < N := hNdef.symm ▸ hy
  have hC : 0 < C := hCdef.symm ▸ hc
  have hcs' : A ^ 2 ≤ N * C := by rw [hAdef, hNdef, hCdef]; exact hcs
  have hα1 : A ^ 2 / (N * C) ≤ 1 := by
    rw [div_le_one (mul_pos hN hC)]
    exact hcs'
  have hform : ∀ μ : ℝ, 0 ≤ μ →
      A * (1 + μ) / (C + μ * A ^ 2 / N) = (A / C) * ((1 + μ) / (1 + μ * (A ^ 2 / (N * C)))) := by
    intro μ hμ
    have hden : (0 : ℝ) < C + μ * A ^ 2 / N :=
      add_pos_of_pos_of_nonneg hC (div_nonneg (mul_nonneg hμ (sq_nonneg A)) hN.le)
    have hden2 : (0 : ℝ) < 1 + μ * (A ^ 2 / (N * C)) := by
      have : (0 : ℝ) ≤ μ * (A ^ 2 / (N * C)) :=
        mul_nonneg hμ (div_nonneg (sq_nonneg A) (mul_pos hN hC).le)
      linarith
    field_simp
  have hμ₂ : 0 ≤ μ₂ := le_trans hμ₁ h12
  rw [hform μ₁ hμ₁, hform μ₂ hμ₂]
  apply mul_le_mul_of_nonneg_left _ (div_pos hA hC).le
  have hden1 : (0 : ℝ) < 1 + μ₁ * (A ^ 2 / (N * C)) := by
    have : (0 : ℝ) ≤ μ₁ * (A ^ 2 / (N * C)) :=
      mul_nonneg hμ₁ (div_nonneg (sq_nonneg A) (mul_pos hN hC).le)
    linarith
  have hden2 : (0 : ℝ) < 1 + μ₂ * (A ^ 2 / (N * C)) := by
    have : (0 : ℝ) ≤ μ₂ * (A ^ 2 / (N * C)) :=
      mul_nonneg hμ₂ (div_nonneg (sq_nonneg A) (mul_pos hN hC).le)
    linarith
  rw [div_le_div_iff₀ hden1 hden2]
  nlinarith [mul_nonneg (sub_nonneg.mpr h12) (show (0 : ℝ) ≤ 1 - A ^ 2 / (N * C) by linarith [hα1]),
    hμ₁, hμ₂]

/-- **Rational Optimal Scale Limit**: `s*(mu) -> s_ip` as the bias weight
`mu -> infinity`, with the exact endpoint values of `optimal_scale_rational`. -/
theorem optimal_scale_rational_tendsto {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (hdot : 0 < dotProduct y c) :
    Filter.Tendsto
      (fun t : ℝ => dotProduct y c * (1 + t)
        / (normSq c + t * (dotProduct y c) ^ 2 / normSq y))
      Filter.atTop (nhds (normSq y / dotProduct y c)) := by
  set A := dotProduct y c with hAdef
  set N := normSq y with hNdef
  set C := normSq c with hCdef
  have hA : 0 < A := hAdef.symm ▸ hdot
  have hN : 0 < N := hNdef.symm ▸ hy
  have hC : 0 < C := hCdef.symm ▸ hc
  have hform : ∀ t : ℝ, 1 ≤ t →
      A * (1 + t⁻¹) / (C * t⁻¹ + A ^ 2 / N) = A * (1 + t) / (C + t * A ^ 2 / N) := by
    intro t ht
    have ht0 : t ≠ 0 := ne_of_gt (lt_of_lt_of_le one_pos ht)
    have hden : (0 : ℝ) < C + t * A ^ 2 / N :=
      add_pos_of_pos_of_nonneg hC
        (div_nonneg (mul_nonneg (le_trans zero_le_one ht) (sq_nonneg A)) hN.le)
    field_simp
    ring
  have hev : (fun t : ℝ => A * (1 + t⁻¹) / (C * t⁻¹ + A ^ 2 / N))
      =ᶠ[Filter.atTop] (fun t : ℝ => A * (1 + t) / (C + t * A ^ 2 / N)) :=
    Filter.eventually_atTop.mpr ⟨1, fun t ht => hform t ht⟩
  have hinv : Filter.Tendsto (fun t : ℝ => t⁻¹) Filter.atTop (nhds 0) :=
    tendsto_inv_atTop_zero
  have hnum : Filter.Tendsto (fun t : ℝ => A * (1 + t⁻¹)) Filter.atTop
      (nhds (A * (1 + 0))) :=
    (tendsto_const_nhds.add hinv).const_mul A
  have hden' : Filter.Tendsto (fun t : ℝ => C * t⁻¹ + A ^ 2 / N) Filter.atTop
      (nhds (C * 0 + A ^ 2 / N)) :=
    (hinv.const_mul C).add tendsto_const_nhds
  have hdiv := hnum.div hden' (by
    have : (0 : ℝ) < A ^ 2 / N := div_pos (pow_pos hA 2) hN
    simp [this.ne'])
  have hval : A * (1 + 0) / (C * 0 + A ^ 2 / N) = N / A := by
    field_simp
    ring
  rw [hval] at hdiv
  exact Filter.Tendsto.congr' hev hdiv

/-- **Quadratic Expansion of Normalized MSE around `s_mse`**:
`NMSE(s) = (1 - alpha) + (C/N) (s - s_mse)^2` exactly, for every scale `s`. -/
theorem normMSE_quadratic_expansion {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (s : ℝ) :
    normMSE y c s = (1 - cosSqAlign y c)
      + (normSq c / normSq y) * (s - dotProduct y c / normSq c) ^ 2 := by
  have hexpand := normSq_smul_sub y c
  unfold normMSE cosSqAlign
  rw [hexpand s]
  field_simp
  ring

/-- **Scale-Slot Perturbation (exact)**: storing the MSE-optimal scale with
relative error `delta` (e.g. FP16 rounding, `|delta| <= 2^{-11}`) inflates
NMSE by exactly `alpha * delta^2`, and by at most `delta^2` unconditionally. -/
theorem normMSE_scaled_perturbation {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (δ : ℝ) :
    normMSE y c ((dotProduct y c / normSq c) * (1 + δ))
      = (1 - cosSqAlign y c) + cosSqAlign y c * δ ^ 2 := by
  rw [normMSE_quadratic_expansion y c hc hy]
  unfold cosSqAlign
  field_simp
  ring

theorem scale_slot_perturbation_bound {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) {δ ε : ℝ} (hδ : |δ| ≤ ε) (hε : 0 ≤ ε) :
    normMSE y c ((dotProduct y c / normSq c) * (1 + δ))
      ≤ (1 - cosSqAlign y c) + ε ^ 2 := by
  have hcs := dotProduct_sq_le_normSq_mul y c
  have hα1 : cosSqAlign y c ≤ 1 := by
    unfold cosSqAlign
    rw [div_le_one (mul_pos hy hc)]
    exact hcs
  have hα0 : (0 : ℝ) ≤ cosSqAlign y c := by
    unfold cosSqAlign
    exact div_nonneg (sq_nonneg _) (mul_pos hy hc).le
  have hδ2 : δ ^ 2 ≤ ε ^ 2 := by
    have h := pow_le_pow_left₀ (abs_nonneg δ) hδ 2
    rwa [sq_abs] at h
  rw [normMSE_scaled_perturbation y c hc hy δ]
  have hmul : cosSqAlign y c * δ ^ 2 ≤ 1 * ε ^ 2 :=
    mul_le_mul hα1 hδ2 (sq_nonneg δ) (by norm_num)
  linarith [hmul]

/-- **Joint Optimal Value (exact)**: at the rational minimiser `s*(mu)`, the
combined objective has the closed form
`J*(mu) = (1 - alpha) (1 + mu) / (1 + alpha * mu)`, interpolating the MSE
optimum `1 - alpha` (`mu = 0`) and the unbiased optimum `(1 - alpha)/alpha`
(`mu -> infinity`). -/
theorem joint_optimal_value {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (hdot : 0 < dotProduct y c)
    (μ : ℝ) (hμ : 0 ≤ μ) :
    normMSE y c (dotProduct y c * (1 + μ)
        / (normSq c + μ * (dotProduct y c) ^ 2 / normSq y))
      + μ * (relSelfBias y c (dotProduct y c * (1 + μ)
        / (normSq c + μ * (dotProduct y c) ^ 2 / normSq y))) ^ 2
    = (1 - cosSqAlign y c) * (1 + μ) / (1 + μ * cosSqAlign y c) := by
  have hexpand := normSq_smul_sub y c
  have hden : (0 : ℝ) < normSq c + μ * (dotProduct y c) ^ 2 / normSq y :=
    add_pos_of_pos_of_nonneg hc
      (div_nonneg (mul_nonneg hμ (sq_nonneg _)) hy.le)
  have hden2 : (0 : ℝ) < normSq y * normSq c + μ * (dotProduct y c) ^ 2 :=
    add_pos_of_pos_of_nonneg (mul_pos hy hc) (mul_nonneg hμ (sq_nonneg _))
  unfold normMSE relSelfBias cosSqAlign
  rw [hexpand, dotProduct_smul, smul_eq_mul]
  field_simp [hy.ne', hc.ne', hdot.ne', hden.ne', hden2.ne']
  ring

/-- **Joint Pareto Wall (rate × bias-tradeoff unification)**:
For every scale `s` and trade-off weight `mu >= 0`, the combined objective at
rate `R` (Shannon hypothesis `4^{-R} <= 1 - alpha`) is bounded below by
`W(R, mu) = 4^{-R} (1 + mu) / (1 + mu - mu * 4^{-R})`, attained at `s*(mu)`
when the code is Shannon-tight (`alpha = 1 - 4^{-R}`). Endpoints: `mu = 0`
gives the Shannon MSE bound `4^{-R}`; `mu -> infinity` gives the unbiased
wall `1 / (4^R - 1)` of `finite_rate_unbiased_shannon_bound`. -/
theorem joint_pareto_wall {D : ℕ} (y c : Fin D → ℝ)
    (hc : 0 < normSq c) (hy : 0 < normSq y) (hdot : 0 < dotProduct y c)
    (μ : ℝ) (hμ : 0 ≤ μ) (R : ℝ)
    (hshannon : (4 : ℝ) ^ (-R) ≤ 1 - cosSqAlign y c) :
    (4 : ℝ) ^ (-R) * (1 + μ) / (1 + μ - μ * (4 : ℝ) ^ (-R))
      ≤ normMSE y c (dotProduct y c * (1 + μ)
          / (normSq c + μ * (dotProduct y c) ^ 2 / normSq y))
        + μ * (relSelfBias y c (dotProduct y c * (1 + μ)
          / (normSq c + μ * (dotProduct y c) ^ 2 / normSq y))) ^ 2 ∧
    (∀ s : ℝ, normMSE y c (dotProduct y c * (1 + μ)
          / (normSq c + μ * (dotProduct y c) ^ 2 / normSq y))
        + μ * (relSelfBias y c (dotProduct y c * (1 + μ)
          / (normSq c + μ * (dotProduct y c) ^ 2 / normSq y))) ^ 2
      ≤ normMSE y c s + μ * (relSelfBias y c s) ^ 2) := by
  have hα0 : (0 : ℝ) ≤ cosSqAlign y c := by
    unfold cosSqAlign
    exact div_nonneg (sq_nonneg _) (mul_pos hy hc).le
  have h4pos : (0 : ℝ) < (4 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) _
  have hαle : cosSqAlign y c ≤ 1 - (4 : ℝ) ^ (-R) := by linarith [hshannon]
  have hanti : (1 - (1 - (4 : ℝ) ^ (-R))) * (1 + μ) / (1 + (1 - (4 : ℝ) ^ (-R)) * μ)
      ≤ (1 - cosSqAlign y c) * (1 + μ) / (1 + cosSqAlign y c * μ) := by
    have hd1 : (0 : ℝ) < 1 + cosSqAlign y c * μ := by
      have := mul_nonneg hα0 hμ
      linarith
    have hα2ge : (0 : ℝ) ≤ 1 - (4 : ℝ) ^ (-R) := le_trans hα0 hαle
    have hd2 : (0 : ℝ) < 1 + (1 - (4 : ℝ) ^ (-R)) * μ := by
      have := mul_nonneg hα2ge hμ
      linarith
    rw [div_le_div_iff₀ hd2 hd1]
    have hdiff : (0 : ℝ) ≤ ((1 - (4 : ℝ) ^ (-R)) - cosSqAlign y c) * ((1 + μ) * (1 + μ)) :=
      mul_nonneg (by linarith [hαle]) (mul_nonneg (by linarith [hμ]) (by linarith [hμ]))
    have e : (1 - cosSqAlign y c) * (1 + μ) * (1 + (1 - (4 : ℝ) ^ (-R)) * μ)
        - (1 - (1 - (4 : ℝ) ^ (-R))) * (1 + μ) * (1 + cosSqAlign y c * μ)
        = ((1 - (4 : ℝ) ^ (-R)) - cosSqAlign y c) * ((1 + μ) * (1 + μ)) := by ring
    linarith [hdiff]
  refine ⟨?_, fun s => (optimal_scale_rational y c hc hy hdot μ hμ).1 s⟩
  rw [joint_optimal_value y c hc hy hdot μ hμ]
  have e : (1 - (1 - (4 : ℝ) ^ (-R))) * (1 + μ) / (1 + (1 - (4 : ℝ) ^ (-R)) * μ)
      = (4 : ℝ) ^ (-R) * (1 + μ) / (1 + μ - μ * (4 : ℝ) ^ (-R)) := by ring
  rw [e] at hanti
  have e2 : (1 : ℝ) + cosSqAlign y c * μ = 1 + μ * cosSqAlign y c := by ring
  rw [e2] at hanti
  exact hanti

/-- **Joint Wall Endpoint Limit**: as `mu -> infinity` the joint wall tends to
the unbiased Shannon wall `1 / (4^R - 1)` (for `4^{-R} < 1`). -/
theorem joint_pareto_wall_tendsto {R : ℝ} (hR : (4 : ℝ) ^ (-R) < 1) :
    Filter.Tendsto (fun μ : ℝ => (4 : ℝ) ^ (-R) * (1 + μ) / (1 + μ - μ * (4 : ℝ) ^ (-R)))
      Filter.atTop (nhds (1 / ((4 : ℝ) ^ R - 1))) := by
  have h4pos : (0 : ℝ) < (4 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) _
  have hform : ∀ μ : ℝ, 1 ≤ μ →
      (4 : ℝ) ^ (-R) * (1 + μ⁻¹) / ((1 - (4 : ℝ) ^ (-R)) + μ⁻¹)
        = (4 : ℝ) ^ (-R) * (1 + μ) / (1 + μ - μ * (4 : ℝ) ^ (-R)) := by
    intro μ hμ
    have hμ0 : μ ≠ 0 := ne_of_gt (lt_of_lt_of_le one_pos hμ)
    have hden : (0 : ℝ) < 1 + μ - μ * (4 : ℝ) ^ (-R) := by
      have h1 : μ * (4 : ℝ) ^ (-R) < μ * 1 :=
        mul_lt_mul_of_pos_left hR (lt_of_lt_of_le one_pos hμ)
      linarith [h1]
    have hden2 : (0 : ℝ) < (1 - (4 : ℝ) ^ (-R)) + μ⁻¹ :=
      add_pos_of_pos_of_nonneg (by linarith [hR])
        (inv_nonneg.mpr (le_trans zero_le_one hμ))
    rw [div_eq_div_iff hden2.ne' hden.ne']
    field_simp [hμ0]
    ring
  have hev : (fun μ : ℝ => (4 : ℝ) ^ (-R) * (1 + μ⁻¹) / ((1 - (4 : ℝ) ^ (-R)) + μ⁻¹))
      =ᶠ[Filter.atTop] (fun μ : ℝ => (4 : ℝ) ^ (-R) * (1 + μ) / (1 + μ - μ * (4 : ℝ) ^ (-R))) :=
    Filter.eventually_atTop.mpr ⟨1, fun μ hμ => hform μ hμ⟩
  have hinv : Filter.Tendsto (fun μ : ℝ => μ⁻¹) Filter.atTop (nhds 0) :=
    tendsto_inv_atTop_zero
  have hnum : Filter.Tendsto (fun μ : ℝ => (4 : ℝ) ^ (-R) * (1 + μ⁻¹)) Filter.atTop
      (nhds ((4 : ℝ) ^ (-R) * (1 + 0))) :=
    (tendsto_const_nhds.add hinv).const_mul _
  have hden' : Filter.Tendsto (fun μ : ℝ => (1 - (4 : ℝ) ^ (-R)) + μ⁻¹) Filter.atTop
      (nhds ((1 - (4 : ℝ) ^ (-R)) + 0)) :=
    tendsto_const_nhds.add hinv
  have hdiv := hnum.div hden' (by
    have : (0 : ℝ) < 1 - (4 : ℝ) ^ (-R) := by linarith [hR]
    simp [this.ne'])
  have hval : (4 : ℝ) ^ (-R) * (1 + 0) / ((1 - (4 : ℝ) ^ (-R)) + 0)
      = 1 / ((4 : ℝ) ^ R - 1) := by
    rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4)]
    have h4 : ((4 : ℝ) ^ R) ≠ 0 := (Real.rpow_pos_of_pos (by norm_num) R).ne'
    field_simp
    ring
  rw [hval] at hdiv
  exact Filter.Tendsto.congr' hev hdiv

/-- **Exact Finite-Rate Unbiased Inner-Product Shannon Wall (`NMSE_ip ≥ 1 / (4^R - 1)`)**:
Combining Shannon's Gaussian MSE rate-distortion lower bound `1 - α ≥ 4^(-R)` (`R > 0`) with
the exact conformal spherical-inversion penalty `NMSE(s_ip) = (1 - α) / α` yields the exact
finite-rate unbiased lower bound `1 / (4^R - 1)` for ALL rates `R > 0`, strictly separating it
from the asymptotic high-rate approximation `4^(-R)` at finite bit-widths. -/
theorem finite_rate_unbiased_shannon_bound (R α : ℝ)
    (hR : 0 < R) (hα_pos : 0 < α) (hshannon : (4 : ℝ) ^ (-R) ≤ 1 - α) :
    1 / ((4 : ℝ) ^ R - 1) ≤ (1 - α) / α ∧
    (4 : ℝ) ^ (-R) < 1 / ((4 : ℝ) ^ R - 1) ∧
    (1 / ((4 : ℝ) ^ R - 1) = (1 - α) / α ↔ (4 : ℝ) ^ (-R) = 1 - α) := by
  have h4R_gt1 : (1 : ℝ) < (4 : ℝ) ^ R := by
    have := Real.rpow_lt_rpow_of_exponent_lt (by norm_num : (1 : ℝ) < 4) hR
    simpa using this
  have h4R_pos : (0 : ℝ) < (4 : ℝ) ^ R := by linarith
  have hden_pos : (0 : ℝ) < (4 : ℝ) ^ R - 1 := by linarith
  have h4neg : (4 : ℝ) ^ (-R) = 1 / (4 : ℝ) ^ R := by
    rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4), one_div]
  have hα_le : α ≤ 1 - (4 : ℝ) ^ (-R) := by linarith
  have h1m_eq : 1 - (4 : ℝ) ^ (-R) = ((4 : ℝ) ^ R - 1) / (4 : ℝ) ^ R := by
    rw [h4neg]; field_simp
  refine ⟨?_, ?_, ?_⟩
  · rw [div_le_div_iff₀ hden_pos hα_pos]
    have hmul : α * (4 : ℝ) ^ R ≤ (4 : ℝ) ^ R - 1 := by
      have h1 : α ≤ ((4 : ℝ) ^ R - 1) / (4 : ℝ) ^ R := by linarith
      exact (le_div_iff₀ h4R_pos).mp h1
    nlinarith
  · rw [h4neg, one_div_lt_one_div h4R_pos hden_pos]; linarith
  · constructor
    · intro heq
      rw [div_eq_div_iff hden_pos.ne' hα_pos.ne'] at heq
      have h1 : α * (4 : ℝ) ^ R = (4 : ℝ) ^ R - 1 := by linarith
      have h2 : α = ((4 : ℝ) ^ R - 1) / (4 : ℝ) ^ R := (eq_div_iff h4R_pos.ne').mpr h1
      linarith
    · intro heq
      have hα_eq : α = ((4 : ℝ) ^ R - 1) / (4 : ℝ) ^ R := by linarith
      rw [← heq, h4neg, hα_eq]; field_simp [h4R_pos.ne', hden_pos.ne']

/-! ### 2. Exact Algebraic Unbiasedness (Householder Antithetic Symmetry) & Isotropic `D_prod` Variance -/

/-- Householder reflection fixing `x` and negating its orthogonal complement `x⊥`:
`P_x(v) = (2 ⟨x, v⟩ / ‖x‖₂²) x - v`. -/
noncomputable def householderFix {D : ℕ} (x v : Fin D → ℝ) : Fin D → ℝ :=
  ((2 * dotProduct x v / normSq x) • x) - v

lemma householderFix_self {D : ℕ} (x : Fin D → ℝ) (hx : 0 < normSq x) :
    householderFix x x = x := by
  ext d
  unfold householderFix normSq
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  have hne : dotProduct x x ≠ 0 := ne_of_gt hx
  field_simp
  ring

lemma householderFix_dot_symm {D : ℕ} (x u v : Fin D → ℝ) (_hx : 0 < normSq x) :
    dotProduct (householderFix x u) v = dotProduct u (householderFix x v) := by
  unfold householderFix normSq
  rw [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul,
      smul_eq_mul, smul_eq_mul, dotProduct_comm x u, dotProduct_comm u x]
  ring

/-- **Exact Algebraic Unbiasedness of `s_ip` via Householder Reflection Symmetry**:
For ANY vector `x` (`‖x‖₂² > 0`), ANY query `q`, ANY orthogonal matrix `R`, and ANY
quantized code `c` with `⟨R x, c⟩ > 0`, let `x_hat := Rᵀ (s_ip • c)` be the reconstruction
under `R` and `x_hat_ref := P_x x_hat` be the reconstruction under the reflected orthogonal
rotation `R' = R P_x` (which produces the identical rotated vector `R' x = R x` and hence
the identical code `c` and scale `s_ip`). Then the antithetic average equals `⟨q, x⟩`
**identically** for every `R` and `q`:
  `(1/2) (⟨q, x_hat⟩ + ⟨q, P_x x_hat⟩) = ⟨q, x⟩`.
By right-invariance of Haar measure on `O(D)` under the orthogonal reflection `P_x`, this
directly implies exact unbiasedness `E_R[⟨q, x_hat(R)⟩] = ⟨q, x⟩`. -/
theorem householder_reflection_unbiased_ip {D : ℕ}
    (R : Matrix (Fin D) (Fin D) ℝ) (hR : Rᵀ * R = 1)
    (x q c : Fin D → ℝ) (hx : 0 < normSq x)
    (hdot : 0 < dotProduct (Matrix.mulVec R x) c) :
    let y := Matrix.mulVec R x
    let s_ip := normSq y / dotProduct y c
    let x_hat := Matrix.mulVec Rᵀ (s_ip • c)
    (dotProduct q x_hat + dotProduct q (householderFix x x_hat)) / 2 = dotProduct q x := by
  intro y s_ip x_hat
  have hy_norm : normSq y = normSq x := by
    unfold normSq y
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hR, Matrix.one_mulVec]
  have hself : dotProduct x x_hat = normSq x := by
    change dotProduct x (Matrix.mulVec Rᵀ (s_ip • c)) = normSq x
    rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
    change dotProduct y (s_ip • c) = normSq x
    rw [dotProduct_smul, smul_eq_mul]
    dsimp only [s_ip]
    have hne : dotProduct y c ≠ 0 := ne_of_gt hdot
    rw [hy_norm]
    field_simp
  unfold householderFix
  rw [dotProduct_sub, dotProduct_smul, smul_eq_mul, hself]
  have hne : normSq x ≠ 0 := ne_of_gt hx
  field_simp
  ring

/-- **Zero Parallel Error & Exact Orthogonal-Complement Projection**:
Decomposing `q = α y + q_⊥` with `α = ⟨q, y⟩ / ‖y‖₂²`, the inner-product error of `s_ip • c`
depends strictly on the orthogonal component `q_⊥` (`⟨q, s_ip • c⟩ - ⟨q, y⟩ = ⟨q_⊥, s_ip • c⟩`)
and vanishes identically whenever `q` is parallel to `y`. -/
theorem scale_ip_error_orthogonal_projection {D : ℕ}
    (y q c : Fin D → ℝ) (hy : 0 < normSq y) (hdot : 0 < dotProduct y c) :
    let s_ip := normSq y / dotProduct y c
    let q_perp := q - (dotProduct q y / normSq y) • y
    dotProduct q_perp y = 0 ∧
    dotProduct q (s_ip • c) - dotProduct q y = dotProduct q_perp (s_ip • c) := by
  intro s_ip q_perp
  have hny : normSq y ≠ 0 := ne_of_gt hy
  have hnd : dotProduct y c ≠ 0 := ne_of_gt hdot
  have hself : dotProduct y (s_ip • c) = normSq y := by rw [dotProduct_smul, smul_eq_mul]; dsimp only [s_ip]; field_simp
  constructor
  · unfold q_perp
    rw [sub_dotProduct, smul_dotProduct, smul_eq_mul]
    change dotProduct q y - (dotProduct q y / normSq y) * normSq y = 0
    field_simp
    ring
  · unfold q_perp
    rw [sub_dotProduct, smul_dotProduct, smul_eq_mul, hself]
    field_simp

/-! ### 3. Unified Axis 1 + Axis 3 Breakthrough: Decoupled Block-Haar-FWHT Exact Unbiasedness -/

/-- **Decoupled Block-Haar-FWHT Exact Algebraic Unbiasedness**:
Partitioning any globally preconditioned vector `z = H x` and query `w = H q` (`Hᵀ * H = 1`)
into `m` blocks of size `B` (so `⟨q, x⟩ = ∑ k, ⟨w k, z k⟩`), applying a local `B × B`
orthogonal rotation `G k` (`(G k)ᵀ * G k = 1`) and block projection scale
`s_ip^(k) = ‖G k *ᵥ z k‖₂² / ⟨G k *ᵥ z k, c k⟩` per block yields exact antithetic unbiasedness
under per-block Householder reflection `P_{z k}`:
  `(1/2) ∑ k, (⟨w k, z_hat k⟩ + ⟨w k, P_{z k}(z_hat k)⟩) = ∑ k, ⟨w k, z k⟩`.
Taking expectation over `G k ~ Haar(O(B))` (even with a single shared `B × B` matrix `G`
across all `m` blocks, requiring only `O(D log D + D B)` compute and `O(B²)` memory instead
of `O(D²)` dense Haar) gives exact unbiasedness `E[⟨q, x_hat⟩] = ⟨q, x⟩` for ALL `x, q`. -/
theorem block_haar_fwht_exact_unbiased_ip {m B : ℕ}
    (G : Fin m → Matrix (Fin B) (Fin B) ℝ) (hG : ∀ k, (G k)ᵀ * G k = 1)
    (z w c : Fin m → Fin B → ℝ)
    (hz : ∀ k, 0 < normSq (z k))
    (hdot : ∀ k, 0 < dotProduct (Matrix.mulVec (G k) (z k)) (c k)) :
    let y := fun k => Matrix.mulVec (G k) (z k)
    let s_ip := fun k => normSq (y k) / dotProduct (y k) (c k)
    let z_hat := fun k => Matrix.mulVec (G k)ᵀ (s_ip k • c k)
    (∑ k : Fin m, (dotProduct (w k) (z_hat k) + dotProduct (w k) (householderFix (z k) (z_hat k))) / 2) =
      ∑ k : Fin m, dotProduct (w k) (z k) := by
  intro y s_ip z_hat
  apply Finset.sum_congr rfl
  intro k _
  exact householder_reflection_unbiased_ip (G k) (hG k) (z k) (w k) (c k) (hz k) (hdot k)

/-! ### 1. Codebook Optimality Equivalence & Stochastic Rounding Dichotomy -/

/-- **Exact Unbiased-to-MSE Inflation Ratio & Codebook Optimality Equivalence**:
1. Moving from global MSE-optimal `s_mse` (`NMSE = 1 - α`) to zero-bias `s_ip` (`NMSE = (1 - α)/α`)
   inflates NMSE by the exact factor `1 / α`.
2. For any two codebooks achieving alignments `0 < α₁ < α₂ ≤ 1`, the higher-alignment codebook
   achieves BOTH strictly lower MSE (`1 - α₂ < 1 - α₁`) AND strictly lower zero-bias IP variance
   (`(1 - α₂)/α₂ < (1 - α₁)/α₁`), proving that minimizing unbiased IP distortion is mathematically
   equivalent to maximizing cosine alignment (minimizing MSE). -/
theorem unbiased_inflation_and_codebook_equivalence (α₁ α₂ : ℝ)
    (h1 : 0 < α₁) (h12 : α₁ < α₂) :
    (1 - α₁) / α₁ = (1 / α₁) * (1 - α₁) ∧
    (1 - α₂ < 1 - α₁) ∧
    ((1 - α₂) / α₂ < (1 - α₁) / α₁) := by
  have h2 : 0 < α₂ := lt_trans h1 h12
  refine ⟨by ring, by linarith, ?_⟩
  rw [div_lt_div_iff₀ h2 h1]
  nlinarith

/-! ### 2. Exact Dichotomy: Additive Stochastic Dithering (2× Floor) vs. Multiplicative Projection (1/α) -/

/-- **Stochastic Rounding Exact Unbiasedness and Variance on Any Interval `[a, b]`**:
For any grid endpoints `a < b` and any point `y ∈ [a, b]`, randomized rounding to `b` with
probability `p = (y - a)/(b - a)` and `a` with probability `1 - p = (b - y)/(b - a)` satisfies:
1. Exact unbiasedness: `p * b + (1 - p) * a = y` (for ANY deterministic rotation and ZERO extra bits).
2. Exact variance: `p * (b - y)² + (1 - p) * (a - y)² = (y - a) * (b - y)`. -/
theorem stochastic_rounding_unbiased_and_variance (a b y : ℝ) (hab : a < b) :
    let p : ℝ := (y - a) / (b - a)
    p * b + (1 - p) * a = y ∧
    p * (b - y) ^ 2 + (1 - p) * (a - y) ^ 2 = (y - a) * (b - y) := by
  intro p
  have hne : b - a ≠ 0 := sub_ne_zero.mpr (ne_of_gt hab)
  dsimp only [p]
  constructor
  · field_simp [hne]; ring
  · field_simp [hne]; ring

/-- **Pointwise Dominance of Deterministic Nearest-Level MSE Over Stochastic Rounding Variance**:
For every `y ∈ [a, b]`, stochastic rounding variance `(y - a)(b - y)` is always at least the
deterministic nearest-endpoint squared error `min ((y - a)²) ((b - y)²)`, with equality only
at `{a, (a+b)/2, b}`. -/
theorem stochastic_ge_deterministic_pointwise (a b y : ℝ) (ha : a ≤ y) (hb : y ≤ b) :
    min ((y - a) ^ 2) ((b - y) ^ 2) ≤ (y - a) * (b - y) := by
  have h1 : 0 ≤ y - a := sub_nonneg.mpr ha
  have h2 : 0 ≤ b - y := sub_nonneg.mpr hb
  by_cases hmid : y - a ≤ b - y
  · refine le_trans (min_le_left _ _) ?_
    nlinarith
  · refine le_trans (min_le_right _ _) ?_
    nlinarith

/-- **Exact `2×` Average Variance Penalty of Stochastic Rounding Over Deterministic Quantization**:
Averaging over a uniform coordinate `y ∈ [0, Δ]` (`Δ > 0`), stochastic rounding variance integrates to
`Δ² / 6`, whereas deterministic nearest-endpoint MSE integrates to `Δ² / 12` — an exact `2×`
(`+3.01 dB`) variance floor for non-subtractive stochastic rounding (by contrast, subtractive dithering with
shared encoder-decoder dither achieves Δ²/12, matching deterministic rounding). -/
theorem stochastic_avg_variance_double_deterministic (Δ : ℝ) (hΔ : 0 < Δ) :
    (∫ y in (0 : ℝ)..Δ, y * (Δ - y)) / Δ = Δ ^ 2 / 6 ∧
    ((∫ y in (0 : ℝ)..(Δ / 2), y ^ 2) + (∫ y in (Δ / 2)..Δ, (Δ - y) ^ 2)) / Δ = Δ ^ 2 / 12 ∧
    (Δ ^ 2 / 6) = 2 * (Δ ^ 2 / 12) := by
  have hΔne : Δ ≠ 0 := ne_of_gt hΔ
  have h1 : ∫ y in (0 : ℝ)..Δ, y * (Δ - y) = Δ ^ 3 / 6 := by
    have hfun : (fun y : ℝ => y * (Δ - y)) = (fun y : ℝ => Δ * y - y ^ 2) := by
      funext y; ring
    have hi1 : IntervalIntegrable (fun y : ℝ => Δ * y) MeasureTheory.volume 0 Δ :=
      (continuous_const.mul continuous_id).intervalIntegrable 0 Δ
    have hi2 : IntervalIntegrable (fun y : ℝ => y ^ 2) MeasureTheory.volume 0 Δ :=
      (continuous_pow 2).intervalIntegrable 0 Δ
    rw [hfun, intervalIntegral.integral_sub hi1 hi2,
        intervalIntegral.integral_const_mul, integral_id, integral_pow]
    norm_num
    ring
  have h2a : ∫ y in (0 : ℝ)..(Δ / 2), y ^ 2 = Δ ^ 3 / 24 := by
    rw [integral_pow]
    norm_num
    ring
  have h2b : ∫ y in (Δ / 2)..Δ, (Δ - y) ^ 2 = Δ ^ 3 / 24 := by
    have hsub := intervalIntegral.integral_comp_sub_left (fun u : ℝ => u ^ 2) Δ (a := Δ / 2) (b := Δ)
    have h0 : Δ - Δ = 0 := sub_self Δ
    have hh : Δ - Δ / 2 = Δ / 2 := by ring
    rw [h0, hh] at hsub
    rw [hsub, h2a]
  refine ⟨?_, ?_, by ring⟩
  · rw [h1]; field_simp [hΔne]
  · rw [h2a, h2b]; field_simp [hΔne]; ring

/-- **Exact Projection vs. Stochastic-Dithering Crossover (`α > 1/2 ⇔ 1/α < 2`)**:
Whenever deterministic codebook alignment satisfies `α = 1 - D_mse > 1/2` (which holds for
every Gaussian Lloyd-Max codebook `b ≥ 1`, since `1 - 0.3634 = 0.6366 > 1/2`), multiplicative
projection scaling `s_ip` (`1/α` inflation) strictly beats stochastic rounding's `2×` floor,
approaching `1×` as `b` grows (`1.133×` at `b=2`, `1.036×` at `b=3`, `1.010×` at `b=4`). -/
theorem projection_beats_stochastic_dithering_regime (α : ℝ) (hα : 1 / 2 < α) :
    1 / α < 2 := by
  have hpos : 0 < α := by linarith
  rw [div_lt_iff₀ hpos]
  linarith


/-! ### 4. Randomized Sign-Flip Second-Moment Isotropy (Connecting RHT / DASHQuant to Axis 1) -/

/-- Sign map `{false, true} → {-1, +1}`. -/
def signVal (b : Bool) : ℝ := if b then 1 else -1

/-- **Exact Diagonal Second-Moment Isotropy Under Uniform Sign Flips**:
For any two coordinates `i, j ∈ Fin D`, summing `σ_i σ_j` over all `2^D` uniform sign vectors
`σ : Fin D → Bool` equals `2^D` if `i = j` and `0` identically if `i ≠ j`.
Consequently, prepending a random sign diagonal `D_σ` to ANY fixed orthogonal matrix `H`
(e.g., `FWHT-256`) preserves inner products identically and annihilates all off-diagonal
second-moment cross terms `E_σ[(H D_σ x)_a (H D_σ x)_b] = (1/D) ‖x‖₂² δ_{ab}`. -/
theorem sign_flip_second_moment_isotropy {D : ℕ} (i j : Fin D) :
    (∑ σ : Fin D → Bool, signVal (σ i) * signVal (σ j)) =
      if i = j then (2 ^ D : ℝ) else 0 := by
  by_cases hij : i = j
  · subst hij
    simp only [↓reduceIte]
    have hsq : ∀ σ : Fin D → Bool, signVal (σ i) * signVal (σ i) = 1 := by
      intro σ; cases σ i <;> simp [signVal]
    simp_rw [hsq]
    simp [Finset.sum_const, Fintype.card_bool, Fintype.card_fin]
  · simp only [hij, ↓reduceIte]
    let flip : (Fin D → Bool) → (Fin D → Bool) := fun σ k => if k = i then !(σ i) else σ k
    have hinv : ∀ σ, flip (flip σ) = σ := by
      intro σ; ext k; dsimp only [flip]
      by_cases hk : k = i
      · subst hk; simp
      · simp [hk]
    have hneg : ∀ σ, signVal (flip σ i) * signVal (flip σ j) = -(signVal (σ i) * signVal (σ j)) := by
      intro σ; dsimp only [flip]
      have hji : j ≠ i := Ne.symm hij
      simp only [↓reduceIte, hji]
      cases σ i <;> cases σ j <;> simp [signVal]
    have hsum_eq : ∑ σ : Fin D → Bool, signVal (flip σ i) * signVal (flip σ j) =
        ∑ σ : Fin D → Bool, signVal (σ i) * signVal (σ j) := by
      refine Fintype.sum_bijective flip ⟨?_, ?_⟩ _ _ (fun _ => rfl)
      · intro a b hab
        have := congr_arg flip hab
        simpa [hinv] using this
      · intro b
        exact ⟨flip b, hinv b⟩
    have hsum_neg : ∑ σ : Fin D → Bool, signVal (flip σ i) * signVal (flip σ j) =
        -(∑ σ : Fin D → Bool, signVal (σ i) * signVal (σ j)) := by
      simp_rw [hneg, Finset.sum_neg_distrib]
    linarith





/-! ### 5. Conformal Group CO(D) = O(D) × R_{>0}: Spherical Inversion & 2-Stage RHT 2-Design Theorem -/

/-- Helper: 4-way Rademacher sign sum for distinct pairs `(k₁ ≠ k₂)` and `(l₁ ≠ l₂)`. -/
private lemma sign_flip_distinct_pairs_sum {D : ℕ} (k1 k2 l1 l2 : Fin D)
    (hk : k1 ≠ k2) (hl : l1 ≠ l2) :
    (∑ σ : Fin D → Bool,
      signVal (σ k1) * signVal (σ k2) * signVal (σ l1) * signVal (σ l2)) =
      if (k1 = l1 ∧ k2 = l2) ∨ (k1 = l2 ∧ k2 = l1) then (2 ^ D : ℝ) else 0 := by
  have hsq : ∀ b : Bool, signVal b * signVal b = 1 := fun b => by cases b <;> simp [signVal]
  by_cases hmatch : (k1 = l1 ∧ k2 = l2) ∨ (k1 = l2 ∧ k2 = l1)
  · simp only [hmatch, ↓reduceIte]
    have hone : ∀ σ : Fin D → Bool,
        signVal (σ k1) * signVal (σ k2) * signVal (σ l1) * signVal (σ l2) = 1 := by
      intro σ
      rcases hmatch with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · calc signVal (σ k1) * signVal (σ k2) * signVal (σ k1) * signVal (σ k2)
            = (signVal (σ k1) * signVal (σ k1)) * (signVal (σ k2) * signVal (σ k2)) := by ring
          _ = 1 := by rw [hsq, hsq, one_mul]
      · calc signVal (σ k1) * signVal (σ k2) * signVal (σ k2) * signVal (σ k1)
            = (signVal (σ k1) * signVal (σ k1)) * (signVal (σ k2) * signVal (σ k2)) := by ring
          _ = 1 := by rw [hsq, hsq, one_mul]
    simp_rw [hone]
    simp [Finset.sum_const, Fintype.card_bool, Fintype.card_fin]
  · simp only [hmatch, ↓reduceIte]
    -- At least one coordinate appears with odd multiplicity (in fact multiplicity 1):
    -- choose an index `u` that appears exactly once among `(k1, k2, l1, l2)`.
    have hex : ∃ u : Fin D,
        (u = k1 ∧ u ≠ k2 ∧ u ≠ l1 ∧ u ≠ l2) ∨
        (u = k2 ∧ u ≠ k1 ∧ u ≠ l1 ∧ u ≠ l2) ∨
        (u = l1 ∧ u ≠ k1 ∧ u ≠ k2 ∧ u ≠ l2) ∨
        (u = l2 ∧ u ≠ k1 ∧ u ≠ k2 ∧ u ≠ l1) := by
      by_cases h1 : k1 = l1
      · by_cases h2 : k2 = l2
        · exfalso; exact hmatch (Or.inl ⟨h1, h2⟩)
        · refine ⟨k2, Or.inr (Or.inl ⟨rfl, Ne.symm hk, ?_, h2⟩)⟩
          rw [← h1]; exact Ne.symm hk
      · by_cases h2 : k1 = l2
        · by_cases h3 : k2 = l1
          · exfalso; exact hmatch (Or.inr ⟨h2, h3⟩)
          · refine ⟨k2, Or.inr (Or.inl ⟨rfl, Ne.symm hk, h3, ?_⟩)⟩
            rw [← h2]; exact Ne.symm hk
        · exact ⟨k1, Or.inl ⟨rfl, hk, h1, h2⟩⟩
    rcases hex with ⟨u, hu⟩
    let flip : (Fin D → Bool) → (Fin D → Bool) := fun σ t => if t = u then !(σ u) else σ t
    have hinv : ∀ σ, flip (flip σ) = σ := by
      intro σ; ext t; dsimp only [flip]
      by_cases ht : t = u
      · subst ht; simp
      · simp [ht]
    have hneg_sign : ∀ b : Bool, signVal (!b) = -signVal b := fun b => by cases b <;> simp [signVal]
    have hneg : ∀ σ,
        signVal (flip σ k1) * signVal (flip σ k2) * signVal (flip σ l1) * signVal (flip σ l2) =
        -(signVal (σ k1) * signVal (σ k2) * signVal (σ l1) * signVal (σ l2)) := by
      intro σ; dsimp only [flip]
      rcases hu with ⟨rfl, h12, h13, h14⟩ | ⟨rfl, h21, h23, h24⟩ | ⟨rfl, h31, h32, h34⟩ | ⟨rfl, h41, h42, h43⟩
      · simp only [↓reduceIte, Ne.symm h12, Ne.symm h13, Ne.symm h14, hneg_sign]; ring
      · simp only [↓reduceIte, Ne.symm h21, Ne.symm h23, Ne.symm h24, hneg_sign]; ring
      · simp only [↓reduceIte, Ne.symm h31, Ne.symm h32, Ne.symm h34, hneg_sign]; ring
      · simp only [↓reduceIte, Ne.symm h41, Ne.symm h42, Ne.symm h43, hneg_sign]; ring
    have hsum_eq :
        ∑ σ : Fin D → Bool,
          signVal (flip σ k1) * signVal (flip σ k2) * signVal (flip σ l1) * signVal (flip σ l2) =
        ∑ σ : Fin D → Bool,
          signVal (σ k1) * signVal (σ k2) * signVal (σ l1) * signVal (σ l2) := by
      refine Fintype.sum_bijective flip ⟨?_, ?_⟩ _ _ (fun _ => rfl)
      · intro a b hab; have := congr_arg flip hab; simpa [hinv] using this
      · intro b; exact ⟨flip b, hinv b⟩
    have hsum_neg :
        ∑ σ : Fin D → Bool,
          signVal (flip σ k1) * signVal (flip σ k2) * signVal (flip σ l1) * signVal (flip σ l2) =
        -(∑ σ : Fin D → Bool,
          signVal (σ k1) * signVal (σ k2) * signVal (σ l1) * signVal (σ l2)) := by
      simp_rw [hneg, Finset.sum_neg_distrib]
    linarith

/-- Helper: Exact Rademacher fourth-moment bilinear identity over all `2^D` uniform sign flips:
`E_σ[(∑ a_k σ_k)² (∑ b_l σ_l)²] = (∑ a_k²)(∑ b_l²) + 2 (∑ a_k b_k)² - 2 ∑ a_k² b_k²`. -/
private lemma rademacher_fourth_moment_identity {D : ℕ} (a b : Fin D → ℝ) :
    (∑ σ : Fin D → Bool, (∑ k : Fin D, a k * signVal (σ k)) ^ 2 *
      (∑ l : Fin D, b l * signVal (σ l)) ^ 2) =
      (2 ^ D : ℝ) * ((∑ k : Fin D, a k ^ 2) * (∑ l : Fin D, b l ^ 2) +
        2 * (∑ k : Fin D, a k * b k) ^ 2 - 2 * (∑ k : Fin D, a k ^ 2 * b k ^ 2)) := by
  have hsq : ∀ b : Bool, signVal b * signVal b = 1 := fun b => by cases b <;> simp [signVal]
  have hdecomp : ∀ (u : Fin D → ℝ) (σ : Fin D → Bool),
      (∑ k : Fin D, u k * signVal (σ k)) ^ 2 =
        (∑ k : Fin D, u k ^ 2) +
        ∑ k1 : Fin D, ∑ k2 ∈ Finset.univ.erase k1,
          u k1 * u k2 * (signVal (σ k1) * signVal (σ k2)) := by
    intro u σ
    rw [sq, Finset.sum_mul]
    have h1 : ∀ k1 : Fin D,
        (u k1 * signVal (σ k1)) * (∑ k2 : Fin D, u k2 * signVal (σ k2)) =
        u k1 ^ 2 + ∑ k2 ∈ Finset.univ.erase k1,
          u k1 * u k2 * (signVal (σ k1) * signVal (σ k2)) := by
      intro k1
      rw [Finset.mul_sum, ← Finset.add_sum_erase _ _ (Finset.mem_univ k1)]
      congr 1
      · calc u k1 * signVal (σ k1) * (u k1 * signVal (σ k1))
            = u k1 ^ 2 * (signVal (σ k1) * signVal (σ k1)) := by ring
          _ = u k1 ^ 2 := by rw [hsq, mul_one]
      · refine Finset.sum_congr rfl (fun k2 _ => by ring)
    simp_rw [h1, Finset.sum_add_distrib]
  set A0 := ∑ k : Fin D, a k ^ 2
  set B0 := ∑ l : Fin D, b l ^ 2
  let A2 : (Fin D → Bool) → ℝ := fun σ =>
    ∑ k1 : Fin D, ∑ k2 ∈ Finset.univ.erase k1, a k1 * a k2 * (signVal (σ k1) * signVal (σ k2))
  let B2 : (Fin D → Bool) → ℝ := fun σ =>
    ∑ l1 : Fin D, ∑ l2 ∈ Finset.univ.erase l1, b l1 * b l2 * (signVal (σ l1) * signVal (σ l2))
  have hsum_off_zero : ∀ (u : Fin D → ℝ),
      ∑ σ : Fin D → Bool,
        (∑ k1 : Fin D, ∑ k2 ∈ Finset.univ.erase k1, u k1 * u k2 * (signVal (σ k1) * signVal (σ k2))) = 0 := by
    intro u
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero (fun k1 _ => ?_)
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero (fun k2 hk2 => ?_)
    have hne : k1 ≠ k2 := (Finset.ne_of_mem_erase hk2).symm
    rw [← Finset.mul_sum, sign_flip_second_moment_isotropy k1 k2, ite_eq_right_iff.mpr (fun h => absurd h hne), mul_zero]
  have hA2_zero : ∑ σ : Fin D → Bool, A2 σ = 0 := hsum_off_zero a
  have hB2_zero : ∑ σ : Fin D → Bool, B2 σ = 0 := hsum_off_zero b
  have hA2B2 : ∑ σ : Fin D → Bool, A2 σ * B2 σ =
      (2 ^ D : ℝ) * (2 * (∑ k : Fin D, a k * b k) ^ 2 - 2 * (∑ k : Fin D, a k ^ 2 * b k ^ 2)) := by
    have hexpand : ∀ σ : Fin D → Bool,
        A2 σ * B2 σ =
        ∑ k1 : Fin D, ∑ k2 ∈ Finset.univ.erase k1,
          ∑ l1 : Fin D, ∑ l2 ∈ Finset.univ.erase l1,
            (a k1 * a k2 * b l1 * b l2) *
              (signVal (σ k1) * signVal (σ k2) * signVal (σ l1) * signVal (σ l2)) := by
      intro σ; dsimp only [A2, B2]
      rw [Finset.sum_mul]; refine Finset.sum_congr rfl (fun k1 _ => ?_)
      rw [Finset.sum_mul]; refine Finset.sum_congr rfl (fun k2 _ => ?_)
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun l1 _ => ?_)
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun l2 _ => by ring)
    simp_rw [hexpand]
    -- Push sum over σ inside all 4 nested sums
    rw [Finset.sum_comm]
    have hinner : ∀ k1 : Fin D,
        ∑ σ : Fin D → Bool, ∑ k2 ∈ Finset.univ.erase k1,
          ∑ l1 : Fin D, ∑ l2 ∈ Finset.univ.erase l1,
            (a k1 * a k2 * b l1 * b l2) *
              (signVal (σ k1) * signVal (σ k2) * signVal (σ l1) * signVal (σ l2)) =
        ∑ k2 ∈ Finset.univ.erase k1,
          (2 ^ D : ℝ) * (2 * (a k1 * b k1 * (a k2 * b k2))) := by
      intro k1
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun k2 hk2 => ?_)
      have hk : k1 ≠ k2 := (Finset.ne_of_mem_erase hk2).symm
      rw [Finset.sum_comm]
      have hl1 : ∀ l1 : Fin D,
          ∑ σ : Fin D → Bool, ∑ l2 ∈ Finset.univ.erase l1,
            (a k1 * a k2 * b l1 * b l2) *
              (signVal (σ k1) * signVal (σ k2) * signVal (σ l1) * signVal (σ l2)) =
          if l1 = k1 then (2 ^ D : ℝ) * (a k1 * b k1 * (a k2 * b k2))
          else if l1 = k2 then (2 ^ D : ℝ) * (a k1 * b k1 * (a k2 * b k2))
          else 0 := by
        intro l1
        rw [Finset.sum_comm]
        have hl2 : ∀ l2 ∈ Finset.univ.erase l1,
            ∑ σ : Fin D → Bool,
              (a k1 * a k2 * b l1 * b l2) *
                (signVal (σ k1) * signVal (σ k2) * signVal (σ l1) * signVal (σ l2)) =
            if (k1 = l1 ∧ k2 = l2) ∨ (k1 = l2 ∧ k2 = l1)
              then (2 ^ D : ℝ) * (a k1 * a k2 * b l1 * b l2) else 0 := by
          intro l2 hl2_mem
          have hl : l1 ≠ l2 := (Finset.ne_of_mem_erase hl2_mem).symm
          rw [← Finset.mul_sum, sign_flip_distinct_pairs_sum k1 k2 l1 l2 hk hl]
          split_ifs <;> ring
        rw [Finset.sum_congr rfl hl2]
        by_cases h1 : l1 = k1
        · subst h1
          rw [ite_eq_left_iff.mpr (fun h => absurd rfl h)]
          have hsimp : ∀ l2 ∈ Finset.univ.erase l1,
              (if (l1 = l1 ∧ k2 = l2) ∨ (l1 = l2 ∧ k2 = l1)
                then (2 ^ D : ℝ) * (a l1 * a k2 * b l1 * b l2) else 0) =
              if l2 = k2 then (2 ^ D : ℝ) * (a l1 * a k2 * b l1 * b l2) else 0 := by
            intro l2 hl2_mem
            have hne : l1 ≠ l2 := (Finset.ne_of_mem_erase hl2_mem).symm
            by_cases h2 : l2 = k2
            · subst h2; simp
            · have hne' : k2 ≠ l2 := Ne.symm h2
              simp [hne, hne', h2]
          rw [Finset.sum_congr rfl hsimp, Finset.sum_ite_eq', ite_eq_left_iff.mpr (fun h => absurd hk2 h)]; ring
        · by_cases h2 : l1 = k2
          · subst h2
            rw [ite_eq_right_iff.mpr (fun h => absurd h h1), ite_eq_left_iff.mpr (fun h => absurd rfl h)]
            have hk1_mem : k1 ∈ Finset.univ.erase l1 := Finset.mem_erase.mpr ⟨Ne.symm h1, Finset.mem_univ _⟩
            have hsimp : ∀ l2 ∈ Finset.univ.erase l1,
                (if (k1 = l1 ∧ l1 = l2) ∨ (k1 = l2 ∧ l1 = l1)
                  then (2 ^ D : ℝ) * (a k1 * a l1 * b l1 * b l2) else 0) =
                if l2 = k1 then (2 ^ D : ℝ) * (a k1 * a l1 * b l1 * b l2) else 0 := by
              intro l2 _
              by_cases h3 : l2 = k1
              · subst h3; simp
              · have hne' : k1 ≠ l2 := Ne.symm h3
                have h1' : k1 ≠ l1 := Ne.symm h1
                simp [h1', hne', h3]
            rw [Finset.sum_congr rfl hsimp, Finset.sum_ite_eq', ite_eq_left_iff.mpr (fun h => absurd hk1_mem h)]; ring
          · simp only [h1, h2, ↓reduceIte]
            refine Finset.sum_eq_zero (fun l2 _ => ?_)
            have h1' : k1 ≠ l1 := Ne.symm h1
            have h2' : k2 ≠ l1 := Ne.symm h2
            simp [h1', h2']
      simp_rw [hl1]
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k1),
          ← Finset.add_sum_erase _ _ hk2]
      have hrest : ∑ x ∈ (Finset.univ.erase k1).erase k2,
          (if x = k1 then (2 ^ D : ℝ) * (a k1 * b k1 * (a k2 * b k2))
           else if x = k2 then (2 ^ D : ℝ) * (a k1 * b k1 * (a k2 * b k2))
           else 0) = 0 := by
        refine Finset.sum_eq_zero (fun x hx => ?_)
        have hx2 : x ≠ k2 := Finset.ne_of_mem_erase hx
        have hx1 : x ≠ k1 := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hx)
        simp [hx1, hx2]
      simp only [↓reduceIte, Ne.symm hk, hrest, add_zero]; ring
    simp_rw [hinner]
    have hdiag_split :
        ∑ k1 : Fin D, ∑ k2 ∈ Finset.univ.erase k1, (2 ^ D : ℝ) * (2 * (a k1 * b k1 * (a k2 * b k2))) =
        (2 ^ D : ℝ) * (2 * ∑ k1 : Fin D, ∑ k2 ∈ Finset.univ.erase k1, a k1 * b k1 * (a k2 * b k2)) := by
      simp_rw [← Finset.mul_sum]
    rw [hdiag_split]
    have hoff_eq :
        ∑ k1 : Fin D, ∑ k2 ∈ Finset.univ.erase k1, a k1 * b k1 * (a k2 * b k2) =
        (∑ k : Fin D, a k * b k) ^ 2 - ∑ k : Fin D, a k ^ 2 * b k ^ 2 := by
      rw [sq, Finset.sum_mul]
      have hrow : ∀ k1 : Fin D,
          (a k1 * b k1) * (∑ k2 : Fin D, a k2 * b k2) =
          a k1 ^ 2 * b k1 ^ 2 + ∑ k2 ∈ Finset.univ.erase k1, a k1 * b k1 * (a k2 * b k2) := by
        intro k1
        rw [Finset.mul_sum, ← Finset.add_sum_erase _ _ (Finset.mem_univ k1)]
        congr 1; ring
      simp_rw [hrow, Finset.sum_add_distrib]; ring
    rw [hoff_eq]; ring
  have hprod_expand : ∀ σ : Fin D → Bool,
      (∑ k : Fin D, a k * signVal (σ k)) ^ 2 * (∑ l : Fin D, b l * signVal (σ l)) ^ 2 =
      A0 * B0 + A0 * B2 σ + B0 * A2 σ + A2 σ * B2 σ := by
    intro σ
    rw [hdecomp a σ, hdecomp b σ]
    dsimp only [A0, B0, A2, B2]; ring
  simp_rw [hprod_expand, Finset.sum_add_distrib, ← Finset.mul_sum, hA2_zero, hB2_zero, hA2B2]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Fintype.card_bool,
             Finset.prod_const, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat,
             mul_zero, add_zero]
  dsimp only [A0, B0]; ring

/-- **2-Stage RHT 2-Design Fourth-Moment & Block-Norm Variance Theorem**:
Let `H ∈ ℝ^{D × D}` (`D > 0`) be any normalized Hadamard matrix (`H_{ik}² = 1/D` and orthogonal rows),
and consider a worst-case 1-sparse unit outlier spike `e_j` (`j ∈ Fin D`) and any `m`-dimensional
coordinate block `B ⊆ Fin D` (`B.card = m`):
  1. **1-Stage RHT Failure (1-design only):** Under `y⁽¹⁾ = H Σ₁ e_j`, every coordinate has
     `(y⁽¹⁾_i)² = 1/D` deterministically, so the block squared norm equals `m / D` with variance
     identically `0` (destroying `χ_m` rank order statistics and overloading small-radix bins).
  2. **2-Stage RHT Universal 4th Moments (approximate 2-design):** Under `y⁽²⁾ = H Σ₂ H Σ₁ e_j`:
       - Exact diagonal 4th moment: `E[(y⁽²⁾_i)⁴] = (3 D - 2) / D³`,
       - Exact off-diagonal 4th moment (`i ≠ i'`): `E[(y⁽²⁾_i)² (y⁽²⁾_{i'})²] = (D - 2) / D³`.
  3. **Exact Block-Norm Variance & Haar Ratio:** The `m`-dimensional block squared norm
     `S_B = ∑_{i ∈ B} (y⁽²⁾_i)²` has exact mean `m / D` and exact variance
       `Var(S_B) = 2 m (D - m) / D³`,
     matching dense `O(D²)` Haar `O(D)` (`Var_Haar = 2 m (D - m) / (D² (D + 2))`) to the exact
     factor `1 + 2 / D` (`1.56%` at `D = 128`, `0.13%` at `D = 1536`). -/
theorem two_stage_rht_spike_fourth_moment {D : ℕ} (hD : 0 < D)
    (H : Matrix (Fin D) (Fin D) ℝ)
    (hH_entry : ∀ i k : Fin D, (H i k) ^ 2 = 1 / (D : ℝ))
    (hH_orth : ∀ i i' : Fin D, i ≠ i' → ∑ k : Fin D, H i k * H i' k = 0)
    (j : Fin D) (B : Finset (Fin D)) :
    let m : ℝ := (B.card : ℝ)
    let y1 : (Fin D → Bool) → Fin D → ℝ := fun σ1 i => H i j * signVal (σ1 j)
    let y2 : (Fin D → Bool) → Fin D → ℝ := fun σ2 i => ∑ k : Fin D, H i k * signVal (σ2 k) * H k j
    let E : ((Fin D → Bool) → ℝ) → ℝ := fun f => (∑ σ : Fin D → Bool, f σ) / (2 ^ D : ℝ)
    -- (1) 1-Stage RHT: deterministic flat block norm m/D (zero variance)
    (∀ σ1 : Fin D → Bool, (∑ i ∈ B, (y1 σ1 i) ^ 2) = m / (D : ℝ)) ∧
    -- (2) 2-Stage RHT: exact diagonal 4th moment (3D - 2) / D³
    (∀ i : Fin D, E (fun σ2 => (y2 σ2 i) ^ 4) = (3 * (D : ℝ) - 2) / (D : ℝ) ^ 3) ∧
    -- (3) 2-Stage RHT: exact off-diagonal 4th moment (D - 2) / D³
    (∀ i i' : Fin D, i ≠ i' →
      E (fun σ2 => (y2 σ2 i) ^ 2 * (y2 σ2 i') ^ 2) = ((D : ℝ) - 2) / (D : ℝ) ^ 3) ∧
    -- (4) 2-Stage RHT: exact block squared-norm mean m/D and variance 2 m (D - m) / D³
    (E (fun σ2 => ∑ i ∈ B, (y2 σ2 i) ^ 2) = m / (D : ℝ)) ∧
    (E (fun σ2 => ((∑ i ∈ B, (y2 σ2 i) ^ 2) - m / (D : ℝ)) ^ 2) =
      2 * m * ((D : ℝ) - m) / (D : ℝ) ^ 3) ∧
    -- (5) Exact ratio to dense Haar O(D) block-norm variance = 1 + 2/D
    (2 * m * ((D : ℝ) - m) / (D : ℝ) ^ 3 =
      (1 + 2 / (D : ℝ)) * (2 * m * ((D : ℝ) - m) / ((D : ℝ) ^ 2 * ((D : ℝ) + 2)))) := by
  intro m y1 y2 E
  have hD_pos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
  have hD_ne : (D : ℝ) ≠ 0 := ne_of_gt hD_pos
  have h2D_pos : (0 : ℝ) < (2 ^ D : ℝ) := by positivity
  have h2D_ne : (2 ^ D : ℝ) ≠ 0 := ne_of_gt h2D_pos
  have hsign_sq : ∀ b : Bool, (signVal b) ^ 2 = 1 := fun b => by cases b <;> simp [signVal]
  -- Rewrite y2 σ2 i as ∑ k, (H i k * H k j) * signVal (σ2 k)
  let a : Fin D → Fin D → ℝ := fun i k => H i k * H k j
  have hy2_eq : ∀ σ2 i, y2 σ2 i = ∑ k : Fin D, a i k * signVal (σ2 k) := by
    intro σ2 i; dsimp only [y2, a]; refine Finset.sum_congr rfl (fun k _ => by ring)
  have ha_sq : ∀ i k, (a i k) ^ 2 = 1 / (D : ℝ) ^ 2 := by
    intro i k; dsimp only [a]
    rw [mul_pow, hH_entry i k, hH_entry k j]; field_simp
  have hsum_a_sq : ∀ i, ∑ k : Fin D, (a i k) ^ 2 = 1 / (D : ℝ) := by
    intro i; simp_rw [ha_sq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hsum_a4 : ∀ i i', ∑ k : Fin D, (a i k) ^ 2 * (a i' k) ^ 2 = 1 / (D : ℝ) ^ 3 := by
    intro i i'; simp_rw [ha_sq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hsum_a_cross : ∀ i i', i ≠ i' → ∑ k : Fin D, a i k * a i' k = 0 := by
    intro i i' hne
    have ht : ∀ k : Fin D, a i k * a i' k = (1 / (D : ℝ)) * (H i k * H i' k) := by
      intro k; dsimp only [a]
      calc H i k * H k j * (H i' k * H k j) = (H k j) ^ 2 * (H i k * H i' k) := by ring
        _ = (1 / (D : ℝ)) * (H i k * H i' k) := by rw [hH_entry k j]
    simp_rw [ht, ← Finset.mul_sum, hH_orth i i' hne, mul_zero]
  have hdiag4 : ∀ i : Fin D, E (fun σ2 => (y2 σ2 i) ^ 4) = (3 * (D : ℝ) - 2) / (D : ℝ) ^ 3 := by
    intro i; dsimp only [E]
    have h4 : ∀ σ2, (y2 σ2 i) ^ 4 = (y2 σ2 i) ^ 2 * (y2 σ2 i) ^ 2 := fun _ => by ring
    simp_rw [h4, hy2_eq, rademacher_fourth_moment_identity (a i) (a i),
             hsum_a_sq i, hsum_a4 i i]
    have hself : ∑ k : Fin D, a i k * a i k = 1 / (D : ℝ) := by
      simpa [sq] using hsum_a_sq i
    rw [hself]; field_simp; ring
  have hcross4 : ∀ i i' : Fin D, i ≠ i' →
      E (fun σ2 => (y2 σ2 i) ^ 2 * (y2 σ2 i') ^ 2) = ((D : ℝ) - 2) / (D : ℝ) ^ 3 := by
    intro i i' hne; dsimp only [E]
    simp_rw [hy2_eq, rademacher_fourth_moment_identity (a i) (a i'),
             hsum_a_sq i, hsum_a_sq i', hsum_a_cross i i' hne, hsum_a4 i i']
    field_simp; ring
  have hmean_coord : ∀ i : Fin D, E (fun σ2 => (y2 σ2 i) ^ 2) = 1 / (D : ℝ) := by
    intro i; dsimp only [E]
    have hsq_exp : ∀ σ2, (y2 σ2 i) ^ 2 =
        ∑ k1 : Fin D, ∑ k2 : Fin D, (a i k1 * a i k2) * (signVal (σ2 k1) * signVal (σ2 k2)) := by
      intro σ2; rw [hy2_eq, sq, Finset.sum_mul]
      refine Finset.sum_congr rfl (fun k1 _ => ?_)
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun k2 _ => by ring)
    simp_rw [hsq_exp]
    rw [Finset.sum_comm]
    have h1 : ∀ k1 : Fin D,
        ∑ σ2 : Fin D → Bool, ∑ k2 : Fin D, (a i k1 * a i k2) * (signVal (σ2 k1) * signVal (σ2 k2)) =
        (2 ^ D : ℝ) * (a i k1) ^ 2 := by
      intro k1; rw [Finset.sum_comm]
      have h2 : ∀ k2 : Fin D,
          ∑ σ2 : Fin D → Bool, (a i k1 * a i k2) * (signVal (σ2 k1) * signVal (σ2 k2)) =
          if k1 = k2 then (2 ^ D : ℝ) * (a i k1) ^ 2 else 0 := by
        intro k2; rw [← Finset.mul_sum, sign_flip_second_moment_isotropy k1 k2]
        split_ifs with h
        · subst h; ring
        · ring
      simp_rw [h2]; simp
    simp_rw [h1, ← Finset.mul_sum, hsum_a_sq i]
    field_simp
  have hmean_B : E (fun σ2 => ∑ i ∈ B, (y2 σ2 i) ^ 2) = m / (D : ℝ) := by
    dsimp only [E]
    rw [Finset.sum_comm, Finset.sum_div]
    have ht : ∀ i ∈ B, (∑ σ2 : Fin D → Bool, (y2 σ2 i) ^ 2) / (2 ^ D : ℝ) = 1 / (D : ℝ) :=
      fun i _ => hmean_coord i
    rw [Finset.sum_congr rfl ht, Finset.sum_const, nsmul_eq_mul]
    dsimp only [m]; field_simp
  refine ⟨?_, hdiag4, hcross4, hmean_B, ?_, ?_⟩
  · -- (1) 1-Stage RHT deterministic flat block norm
    intro σ1
    have ht : ∀ i ∈ B, (y1 σ1 i) ^ 2 = 1 / (D : ℝ) := by
      intro i _; dsimp only [y1]; rw [mul_pow, hH_entry i j, hsign_sq, mul_one]
    rw [Finset.sum_congr rfl ht, Finset.sum_const, nsmul_eq_mul]
    dsimp only [m]; field_simp
  · -- (4) Exact block squared-norm variance 2 m (D - m) / D³
    have hE_S2 : E (fun σ2 => (∑ i ∈ B, (y2 σ2 i) ^ 2) ^ 2) =
        m * ((3 * (D : ℝ) - 2) / (D : ℝ) ^ 3) + m * (m - 1) * (((D : ℝ) - 2) / (D : ℝ) ^ 3) := by
      dsimp only [E]
      have hsq_B : ∀ σ2, (∑ i ∈ B, (y2 σ2 i) ^ 2) ^ 2 =
          (∑ i ∈ B, (y2 σ2 i) ^ 4) +
          ∑ i ∈ B, ∑ i' ∈ B.erase i, (y2 σ2 i) ^ 2 * (y2 σ2 i') ^ 2 := by
        intro σ2; rw [sq, Finset.sum_mul]
        have hrow : ∀ i ∈ B, (y2 σ2 i) ^ 2 * (∑ i' ∈ B, (y2 σ2 i') ^ 2) =
            (y2 σ2 i) ^ 4 + ∑ i' ∈ B.erase i, (y2 σ2 i) ^ 2 * (y2 σ2 i') ^ 2 := by
          intro i hi
          rw [Finset.mul_sum, ← Finset.add_sum_erase _ _ hi]
          congr 1; ring
        rw [Finset.sum_congr rfl hrow, Finset.sum_add_distrib]
      simp_rw [hsq_B, Finset.sum_add_distrib, add_div]
      congr 1
      · rw [Finset.sum_comm, Finset.sum_div]
        have ht : ∀ i ∈ B, (∑ σ2 : Fin D → Bool, (y2 σ2 i) ^ 4) / (2 ^ D : ℝ) =
            (3 * (D : ℝ) - 2) / (D : ℝ) ^ 3 := fun i _ => hdiag4 i
        rw [Finset.sum_congr rfl ht, Finset.sum_const, nsmul_eq_mul]
      · rw [Finset.sum_comm, Finset.sum_div]
        have hrow : ∀ i ∈ B,
            (∑ σ2 : Fin D → Bool, ∑ i' ∈ B.erase i, (y2 σ2 i) ^ 2 * (y2 σ2 i') ^ 2) / (2 ^ D : ℝ) =
            (m - 1) * (((D : ℝ) - 2) / (D : ℝ) ^ 3) := by
          intro i hi
          rw [Finset.sum_comm, Finset.sum_div]
          have ht : ∀ i' ∈ B.erase i,
              (∑ σ2 : Fin D → Bool, (y2 σ2 i) ^ 2 * (y2 σ2 i') ^ 2) / (2 ^ D : ℝ) =
              ((D : ℝ) - 2) / (D : ℝ) ^ 3 := by
            intro i' hi'
            exact hcross4 i i' (Finset.ne_of_mem_erase hi').symm
          rw [Finset.sum_congr rfl ht, Finset.sum_const, nsmul_eq_mul, Finset.card_erase_of_mem hi]
          have hpos_card : 1 ≤ B.card := Finset.card_pos.mpr ⟨i, hi⟩
          rw [Nat.cast_sub hpos_card]; simp [m]
        rw [Finset.sum_congr rfl hrow, Finset.sum_const, nsmul_eq_mul]; dsimp only [m]; ring
    have hvar_id : E (fun σ2 => ((∑ i ∈ B, (y2 σ2 i) ^ 2) - m / (D : ℝ)) ^ 2) =
        E (fun σ2 => (∑ i ∈ B, (y2 σ2 i) ^ 2) ^ 2) - (m / (D : ℝ)) ^ 2 := by
      have hexp : ∀ σ2, ((∑ i ∈ B, (y2 σ2 i) ^ 2) - m / (D : ℝ)) ^ 2 =
          (∑ i ∈ B, (y2 σ2 i) ^ 2) ^ 2 - 2 * (m / (D : ℝ)) * (∑ i ∈ B, (y2 σ2 i) ^ 2) +
          (m / (D : ℝ)) ^ 2 := fun _ => by ring
      dsimp only [E] at hmean_B ⊢
      simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Fintype.card_bool,
                 Finset.prod_const, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]
      have hdiv_sub : ∀ x y z : ℝ, (x - y + z) / (2 ^ D : ℝ) =
          x / (2 ^ D : ℝ) - y / (2 ^ D : ℝ) + z / (2 ^ D : ℝ) := fun x y z => by ring
      rw [hdiv_sub, mul_div_assoc, hmean_B, mul_div_cancel_left₀ _ h2D_ne]; ring
    rw [hvar_id, hE_S2]
    field_simp; ring
  · -- (5) Exact ratio to dense Haar O(D) block-norm variance
    have hDp2_ne : (D : ℝ) + 2 ≠ 0 := by linarith
    field_simp



/-! ### 6. Affine Conformal Gauge Symmetry of Softmax Attention (`Sim(D) = R^D ⋊ (O(D) × R_{>0})`)

For any query `q`, Key `k`, constant gauge offset `c` (independent of token position), and
positive inverse temperature `β > 0`, adding a constant logit shift `-(β * ⟨q, c⟩)` across all
tokens leaves `softmax` attention weights invariant (`softmax_shift_invariance` in
`SpectralWaterFilling`), while translating Keys by `-c` before quantization never requires
re-adding `c` at decode time. Moreover, among all constant offsets `u : Fin D → ℝ`, the
mean-centered gauge `u = μ` uniquely minimizes expected squared error `E[‖k - u‖₂²]` by
the Pythagorean decomposition around the mean `μ`:
  `∑ t, ‖k t - u‖₂² = (∑ t, ‖k t - μ‖₂²) + (N : ℝ) * ‖μ - u‖₂²`. -/

/-- **Affine Conformal Key Gauge Symmetry & Pythagorean Variance Minimum**:
Let `k : Fin N → Fin D → ℝ` be `N` Key vectors in `ℝ^D` with sample mean `μ d = (∑ t, k t d) / N`
(for `N > 0`), and let `q : Fin D → ℝ` and `c : Fin D → ℝ` be arbitrary vectors:
  1. **Exact Logit Gauge Invariance:** Translating every Key by `-c` shifts every raw score
     `⟨q, k t - c⟩` by the exact same token-independent constant `-⟨q, c⟩`, so any constant
     vector `c` cancels identically across all tokens without adding `c` back at decode time.
  2. **Pythagorean Mean-Gauge Optimality:** For every offset `u : Fin D → ℝ`, the total squared
     Key deviation decomposes orthogonally into centered residual energy plus mean-gauge error:
       `∑ t, normSq (k t - u) = (∑ t, normSq (k t - μ)) + (N : ℝ) * normSq (μ - u)`.
     In particular, centering at `u = μ` strictly minimizes expected squared Key error. -/
theorem affine_conformal_key_gauge_symmetry {N D : ℕ} (hN : 0 < N)
    (k : Fin N → Fin D → ℝ) (q c u : Fin D → ℝ) :
    let μ : Fin D → ℝ := fun d => (∑ t : Fin N, k t d) / (N : ℝ)
    let shiftQ : ℝ := ∑ d : Fin D, q d * c d
    (∀ t : Fin N, (∑ d : Fin D, q d * (k t d - c d)) = (∑ d : Fin D, q d * k t d) - shiftQ) ∧
    ((∑ t : Fin N, normSq (fun d => k t d - u d)) =
      (∑ t : Fin N, normSq (fun d => k t d - μ d)) + (N : ℝ) * normSq (fun d => μ d - u d)) := by
  intro μ shiftQ
  have hN_pos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hN_ne : (N : ℝ) ≠ 0 := ne_of_gt hN_pos
  refine ⟨?_, ?_⟩
  · intro t; dsimp only [shiftQ]
    have ht : ∀ d : Fin D, q d * (k t d - c d) = q d * k t d - q d * c d := fun d => by ring
    simp_rw [ht, Finset.sum_sub_distrib]
  · have hcoord : ∀ d : Fin D,
        (∑ t : Fin N, (k t d - u d) ^ 2) =
        (∑ t : Fin N, (k t d - μ d) ^ 2) + (N : ℝ) * (μ d - u d) ^ 2 := by
      intro d
      have hcross_sum : ∑ t : Fin N, (k t d - μ d) = 0 := by
        dsimp only [μ]
        rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
            nsmul_eq_mul, mul_div_cancel₀ _ hN_ne, sub_self]
      have halg : ∀ t : Fin N,
          (k t d - u d) ^ 2 = (k t d - μ d) ^ 2 + 2 * (μ d - u d) * (k t d - μ d) + (μ d - u d) ^ 2 := by
        intro t; ring
      simp_rw [halg, Finset.sum_add_distrib, ← Finset.mul_sum, hcross_sum, mul_zero, add_zero,
               Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    unfold normSq dotProduct
    have hsq : ∀ (v : Fin D → ℝ), (∑ i : Fin D, v i * v i) = ∑ i : Fin D, (v i) ^ 2 :=
      fun v => Finset.sum_congr rfl (fun i _ => (sq (v i)).symm)
    simp_rw [hsq]
    rw [Finset.sum_comm]
    have hsum_eq : (∑ d : Fin D, ∑ t : Fin N, (k t d - u d) ^ 2) =
        ∑ d : Fin D, ((∑ t : Fin N, (k t d - μ d) ^ 2) + (N : ℝ) * (μ d - u d) ^ 2) :=
      Finset.sum_congr rfl (fun d _ => hcoord d)
    rw [hsum_eq, Finset.sum_add_distrib]
    congr 1
    · exact Finset.sum_comm
    · rw [← Finset.mul_sum]

end OPQ.ConformalSymmetry
