import Mathlib
import STCQuant.AutoregressiveBound
import STCQuant.ConformalSymmetry

/-! # Weight-error predictors of quantization quality

## Setting and exact metrics

Fix finite dimensions `m` (output channels) and `d` (input channels). A weight
error is `E : Fin m -> Fin d -> ℝ`, and `C : Fin d -> Fin d -> ℝ` is the input
second-moment or Fisher curvature matrix.

* Isotropic (unweighted) weight distortion is the squared Frobenius norm
  `frobSq E = sum_i sum_j E i j ^ 2`.
* The exact mean output perturbation energy is
  `outputEnergy E C = sum_i sum_j sum_l E i j * C j l * E i l`.
* `errorGram E j l = sum_i E i j * E i l` is the input-column Gram matrix of the
  error.

The exact predictor is the Gram-Hessian inner product
`outputEnergy E C = sum_{j,l} errorGram E j l * C j l`.
When `C` is isotropic, or only its diagonal is equal, this reduces to the
scalar Frobenius statistic. The main obstruction below shows that equal
Frobenius norms can have arbitrarily different output energies under an
anisotropic diagonal `C`, so a scalar NMSE cannot determine model quality.

The sign-twirl theorem shows that averaging over independent sign flips of the
error coordinates removes off-diagonal Hessian coupling but still leaves the
diagonal curvature weights. Finally, Hoeffding's softmax KL bound yields the
logit-energy certificate `KL <= (1/2) sum_i Δ_i^2`. -/

namespace STCQuant.Allocation.QuantQualityPrediction

open Finset
open scoped BigOperators

/-- Squared Frobenius norm of a weight-error matrix. -/
def frobSq {m d : ℕ} (E : Fin m -> Fin d -> ℝ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin d, (E i j) ^ 2

/-- Input-column Gram matrix of a weight-error matrix. -/
def errorGram {m d : ℕ} (E : Fin m -> Fin d -> ℝ) (j l : Fin d) : ℝ :=
  ∑ i : Fin m, E i j * E i l

/-- Quadratic form of a curvature matrix on one input vector. -/
def quadForm {d : ℕ} (C : Fin d -> Fin d -> ℝ) (x : Fin d -> ℝ) : ℝ :=
  ∑ j : Fin d, ∑ l : Fin d, x j * C j l * x l

/-- Exact mean squared output perturbation under input curvature `C`. -/
def outputEnergy {m d : ℕ} (E : Fin m -> Fin d -> ℝ)
    (C : Fin d -> Fin d -> ℝ) : ℝ :=
  ∑ i : Fin m, quadForm C (E i)

/-- **Exact Gram-Hessian predictor**: the output perturbation energy is the
inner product of the error-column Gram matrix with the curvature matrix. -/
theorem outputEnergy_eq_errorGram_inner {m d : ℕ}
    (E : Fin m -> Fin d -> ℝ) (C : Fin d -> Fin d -> ℝ) :
    outputEnergy E C = ∑ j : Fin d, ∑ l : Fin d, errorGram E j l * C j l := by
  unfold outputEnergy quadForm errorGram
  calc
    (∑ i : Fin m, ∑ j : Fin d, ∑ l : Fin d, E i j * C j l * E i l)
        = ∑ i : Fin m, ∑ j : Fin d, ∑ l : Fin d, (E i j * E i l) * C j l := by
          refine Finset.sum_congr rfl fun i _ => ?_
          refine Finset.sum_congr rfl fun j _ => ?_
          refine Finset.sum_congr rfl fun l _ => ?_
          ring
    _ = ∑ j : Fin d, ∑ l : Fin d, (∑ i : Fin m, E i j * E i l) * C j l := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [Finset.sum_mul]

/-- **Isotropic curvature predictor**: if `C` is a scalar multiple of the
identity, the output energy is exactly that scalar times the squared
Frobenius norm. -/
theorem outputEnergy_isotropic {m d : ℕ} (E : Fin m -> Fin d -> ℝ) (h : ℝ) :
    outputEnergy E (fun j l : Fin d => if j = l then h else 0) = h * frobSq E := by
  unfold outputEnergy quadForm frobSq
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_eq_single j]
  · simp
    ring
  · intro l _ hlj
    have hne : j ≠ l := fun h => hlj h.symm
    simp [hne]
  · intro hj
    exact absurd (Finset.mem_univ j) hj

/-- **Diagonal curvature predictor**: if `C` has zero off-diagonal entries,
output energy is the diagonal-curvature-weighted column energy. -/
theorem outputEnergy_diagonal {m d : ℕ} (E : Fin m -> Fin d -> ℝ)
    (C : Fin d -> Fin d -> ℝ) (hdiag : ∀ j l : Fin d, j ≠ l -> C j l = 0) :
    outputEnergy E C = ∑ i : Fin m, ∑ j : Fin d, (E i j) ^ 2 * C j j := by
  unfold outputEnergy quadForm
  refine Finset.sum_congr rfl fun i _ => ?_
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_eq_single j]
  · ring
  · intro l _ hlj
    have hne : j ≠ l := fun h => hlj h.symm
    simp [hdiag j l hne]
  · intro hj
    exact absurd (Finset.mem_univ j) hj

/-- **Sharp quadratic-form bounds for curvature uncertainty**: if every input
quadratic form is between `a` and `b` times its squared norm, then the output
energy is bounded by `a` and `b` times the squared Frobenius norm of the error. -/
theorem outputEnergy_bounds {m d : ℕ} (E : Fin m -> Fin d -> ℝ)
    (C : Fin d -> Fin d -> ℝ) (a b : ℝ)
    (hC : ∀ x : Fin d -> ℝ,
      a * (∑ j : Fin d, (x j) ^ 2) ≤ quadForm C x ∧
        quadForm C x ≤ b * (∑ j : Fin d, (x j) ^ 2)) :
    a * frobSq E ≤ outputEnergy E C ∧ outputEnergy E C ≤ b * frobSq E := by
  constructor
  · unfold outputEnergy frobSq
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => (hC (E i)).1
  · unfold outputEnergy frobSq
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => (hC (E i)).2

/-- **Equal-NMSE obstruction**: two weight errors with equal squared Frobenius
norm can have output energies in any prescribed positive ratio `lam` on the
same diagonal curvature matrix. A scalar NMSE therefore cannot predict output
quality without a curvature or isotropy assumption. -/
theorem frobenius_obstruction_two_directions (lam : ℝ) :
    let E1 : Fin 1 -> Fin 2 -> ℝ := fun _ j => if j = (0 : Fin 2) then 1 else 0
    let E2 : Fin 1 -> Fin 2 -> ℝ := fun _ j => if j = (1 : Fin 2) then 1 else 0
    let C : Fin 2 -> Fin 2 -> ℝ :=
      fun j l => if j = l then (if j = (0 : Fin 2) then lam else 1) else 0
    frobSq E1 = frobSq E2 ∧
      outputEnergy E1 C = lam * outputEnergy E2 C ∧
      outputEnergy E2 C = 1 := by
  intro E1 E2 C
  have hf1 : frobSq E1 = 1 := by
    simp [frobSq, E1]
  have hf2 : frobSq E2 = 1 := by
    simp [frobSq, E2]
  have ho1 : outputEnergy E1 C = lam := by
    simp [outputEnergy, quadForm, E1, C]
  have ho2 : outputEnergy E2 C = 1 := by
    simp [outputEnergy, quadForm, E2, C]
  refine ⟨hf1.trans hf2.symm, ?_, ho2⟩
  rw [ho1, ho2]
  ring

/-- **Sign-twirl identity**: averaging the exact output energy over all
`2 ^ d` coordinate sign flips of the error cancels every off-diagonal curvature
term, leaving only the diagonal curvature weights `C j j` times the column
energies. Random sign changes do not remove diagonal Hessian anisotropy. -/
theorem sign_twirl_outputEnergy {m d : ℕ} (E : Fin m -> Fin d -> ℝ)
    (C : Fin d -> Fin d -> ℝ) :
    (∑ σ : Fin d -> Bool,
      outputEnergy (fun i j => OPQ.ConformalSymmetry.signVal (σ j) * E i j) C) /
        (2 ^ d : ℝ) =
      ∑ i : Fin m, ∑ j : Fin d, (E i j) ^ 2 * C j j := by
  have h2pos : (0 : ℝ) < (2 ^ d : ℝ) := by positivity
  have h2ne : (2 ^ d : ℝ) ≠ 0 := ne_of_gt h2pos
  have hsum :
      (∑ σ : Fin d -> Bool,
        outputEnergy (fun i j => OPQ.ConformalSymmetry.signVal (σ j) * E i j) C) =
      (2 ^ d : ℝ) * (∑ i : Fin m, ∑ j : Fin d, (E i j) ^ 2 * C j j) := by
    calc
      (∑ σ : Fin d -> Bool,
          outputEnergy (fun i j => OPQ.ConformalSymmetry.signVal (σ j) * E i j) C)
          = ∑ σ : Fin d -> Bool, ∑ i : Fin m, ∑ j : Fin d, ∑ l : Fin d,
              (E i j * E i l * C j l) *
                (OPQ.ConformalSymmetry.signVal (σ j) *
                  OPQ.ConformalSymmetry.signVal (σ l)) := by
            refine Finset.sum_congr rfl fun σ _ => ?_
            unfold outputEnergy quadForm
            refine Finset.sum_congr rfl fun i _ => ?_
            refine Finset.sum_congr rfl fun j _ => ?_
            refine Finset.sum_congr rfl fun l _ => ?_
            ring
      _ = ∑ i : Fin m, ∑ j : Fin d, ∑ l : Fin d, ∑ σ : Fin d -> Bool,
              (E i j * E i l * C j l) *
                (OPQ.ConformalSymmetry.signVal (σ j) *
                  OPQ.ConformalSymmetry.signVal (σ l)) := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.sum_comm]
      _ = ∑ i : Fin m, ∑ j : Fin d, ∑ l : Fin d,
              (E i j * E i l * C j l) *
                (if j = l then (2 ^ d : ℝ) else 0) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            refine Finset.sum_congr rfl fun j _ => ?_
            refine Finset.sum_congr rfl fun l _ => ?_
            rw [← Finset.mul_sum,
              OPQ.ConformalSymmetry.sign_flip_second_moment_isotropy j l]
      _ = (2 ^ d : ℝ) * (∑ i : Fin m, ∑ j : Fin d, (E i j) ^ 2 * C j j) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.sum_eq_single j]
            · simp
              ring
            · intro l _ hlj
              have hne : j ≠ l := fun h => hlj h.symm
              simp [hne]
            · intro hj
              exact absurd (Finset.mem_univ j) hj
  rw [hsum, mul_div_cancel_left₀ _ h2ne]

/-- **Logit-energy KL certificate**: for any positive probability vector `p`
and logit perturbation `Δ`, the softmax KL divergence obeys
`KL ≤ (1/2) sum_i Δ_i^2`. -/
theorem softmax_kl_le_half_l2_sq {N : ℕ} (p Δ : Fin N -> ℝ)
    (hp_pos : ∀ i, 0 < p i) (hp_sum : ∑ i, p i = 1) :
    Real.log (∑ i, p i * Real.exp (Δ i)) - ∑ i, p i * Δ i ≤
      (1 / 2 : ℝ) * ∑ i : Fin N, (Δ i) ^ 2 := by
  let R : ℝ := Real.sqrt (∑ i : Fin N, (Δ i) ^ 2)
  have hsum_nonneg : 0 ≤ ∑ i : Fin N, (Δ i) ^ 2 :=
    Finset.sum_nonneg fun i _ => sq_nonneg (Δ i)
  have hterm : ∀ i : Fin N, |Δ i| ≤ R := by
    intro i
    have hle : (Δ i) ^ 2 ≤ ∑ j : Fin N, (Δ j) ^ 2 :=
      Finset.single_le_sum (f := fun j => (Δ j) ^ 2)
        (fun j _ => sq_nonneg (Δ j)) (Finset.mem_univ i)
    have habs_sq : |Δ i| ^ 2 ≤ R ^ 2 := by
      rw [sq_abs, Real.sq_sqrt hsum_nonneg]
      exact hle
    have h := sq_le_sq.mp habs_sq
    have hRnonneg : 0 ≤ R := Real.sqrt_nonneg _
    rw [abs_abs, abs_of_nonneg hRnonneg] at h
    exact h
  have hΔ : ∀ i : Fin N, -R ≤ Δ i ∧ Δ i ≤ R := fun i => abs_le.mp (hterm i)
  have hkl := STCQuant.AutoregressiveBound.hoeffding_softmax_kl_bound p Δ hp_pos hp_sum hΔ
  have hR : R ^ 2 = ∑ i : Fin N, (Δ i) ^ 2 := Real.sq_sqrt hsum_nonneg
  have hbound : (R - -R) ^ 2 / 8 = (1 / 2 : ℝ) * ∑ i : Fin N, (Δ i) ^ 2 := by
    rw [show R - -R = 2 * R by ring]
    rw [mul_pow, hR]
    norm_num
    ring
  linarith

end STCQuant.Allocation.QuantQualityPrediction