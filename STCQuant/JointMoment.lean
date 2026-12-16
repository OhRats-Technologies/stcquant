import Mathlib

/-! The exact weight of a linear-layer error on a sampled readout.

Sample `n` has input `a n` and readout `g n`; a weight error `Δ` moves its decision by
`r n m = g nᵀ Δ a m` with `m = n`. The exact error sums the `N` matched pairs. The Kronecker
proxy `tr(G Δ S Δᵀ)`, with `G = ∑ g gᵀ` and `S = ∑ a aᵀ`, sums all `N²` pairings,
mismatched ones included. The matched error is a quadratic form whose Gram matrix in sample
space is the Schur product of the readout and input Gram matrices, so its nonzero spectrum
lives in `N` dimensions and every error orthogonal to the `N` rank-one atoms `g n a nᵀ` is
invisible. -/
namespace STCQuant.JointMoment

open Finset Matrix

variable {m d N : ℕ}

/-- Decision change of sample `n` read through input `t`. -/
def r (g : Fin N → Fin m → ℝ) (a : Fin N → Fin d → ℝ) (Δ : Fin m → Fin d → ℝ)
    (n t : Fin N) : ℝ :=
  ∑ i, ∑ j, g n i * Δ i j * a t j

/-- Move a pair of outer sums inside a third. -/
theorem move_pair {A B C : Type*} [Fintype A] [Fintype B] [Fintype C] (F : A → B → C → ℝ) :
    ∑ a, ∑ b, ∑ c, F a b c = ∑ c, ∑ a, ∑ b, F a b c :=
  (Finset.sum_congr rfl fun _ _ => Finset.sum_comm).trans Finset.sum_comm

/-- **Kronecker proxy sums every pairing**: `∑_{n,t} r n t² = ∑ G_ik Δ_ij S_jl Δ_kl`. -/
theorem kronecker_all_pairs (g : Fin N → Fin m → ℝ) (a : Fin N → Fin d → ℝ)
    (Δ : Fin m → Fin d → ℝ) :
    ∑ n, ∑ t, r g a Δ n t ^ 2 =
      ∑ i, ∑ k, ∑ j, ∑ l, (∑ n, g n i * g n k) * Δ i j * (∑ t, a t j * a t l) * Δ k l := by
  have e : ∀ n t, r g a Δ n t ^ 2 = ∑ i, ∑ k, ∑ j, ∑ l,
      g n i * g n k * Δ i j * (a t j * a t l) * Δ k l := by
    intro n t
    simp only [r, sq, Finset.sum_mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => ?_
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => ?_
    ring
  simp only [e]
  rw [move_pair]; refine Finset.sum_congr rfl fun i _ => ?_
  rw [move_pair]; refine Finset.sum_congr rfl fun k _ => ?_
  rw [move_pair]; refine Finset.sum_congr rfl fun j _ => ?_
  rw [move_pair]; refine Finset.sum_congr rfl fun l _ => ?_
  simp only [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]

/-- The matched (exact) error is the diagonal of the same pairing. -/
def exact (g : Fin N → Fin m → ℝ) (a : Fin N → Fin d → ℝ) (Δ : Fin m → Fin d → ℝ) : ℝ :=
  ∑ n, r g a Δ n n ^ 2

/-- **Schur Gram**: the atoms `g n a nᵀ` have Frobenius inner products
`(g n · g t) (a n · a t)`, the entrywise product of the two sample Gram matrices. -/
theorem atom_gram (g : Fin N → Fin m → ℝ) (a : Fin N → Fin d → ℝ) (n t : Fin N) :
    ∑ i, ∑ j, (g n i * a n j) * (g t i * a t j) =
      (∑ i, g n i * g t i) * (∑ j, a n j * a t j) := by
  rw [Finset.sum_mul_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

/-- **Invisible errors**: an error orthogonal to every atom `g n a nᵀ` leaves every sampled
decision unchanged, so the exact error lives on an at most `N`-dimensional subspace. -/
theorem exact_zero_of_orthogonal (g : Fin N → Fin m → ℝ) (a : Fin N → Fin d → ℝ)
    (Δ : Fin m → Fin d → ℝ) (h : ∀ n, ∑ i, ∑ j, Δ i j * (g n i * a n j) = 0) :
    exact g a Δ = 0 := by
  unfold exact r
  refine Finset.sum_eq_zero fun n _ => ?_
  have : ∑ i, ∑ j, g n i * Δ i j * a n j = ∑ i, ∑ j, Δ i j * (g n i * a n j) :=
    Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [this, h n]; ring

/-- The matched error never exceeds the all-pairs Kronecker proxy. -/
theorem exact_le_all_pairs (g : Fin N → Fin m → ℝ) (a : Fin N → Fin d → ℝ)
    (Δ : Fin m → Fin d → ℝ) : exact g a Δ ≤ ∑ n, ∑ t, r g a Δ n t ^ 2 := by
  unfold exact
  refine Finset.sum_le_sum fun n _ => ?_
  exact Finset.single_le_sum (f := fun t => r g a Δ n t ^ 2) (fun t _ => sq_nonneg _)
    (Finset.mem_univ n)

/-- Sample-to-weight map: row `n` is the atom `g n a nᵀ`, flattened. -/
def atoms (g : Fin N → Fin m → ℝ) (a : Fin N → Fin d → ℝ) :
    Matrix (Fin N) (Fin m × Fin d) ℝ :=
  fun n p => g n p.1 * a n p.2

/-- `M Mᵀ` is the Schur Gram matrix. -/
theorem atoms_mul_transpose (g : Fin N → Fin m → ℝ) (a : Fin N → Fin d → ℝ) (n t : Fin N) :
    (atoms g a * (atoms g a)ᵀ) n t = (∑ i, g n i * g t i) * (∑ j, a n j * a t j) := by
  rw [Matrix.mul_apply, ← atom_gram, ← Finset.sum_product']
  rfl

/-- **Spectrum in sample space**: the weight operator `Mᵀ M` (dimension `m d`) and the Schur
Gram `M Mᵀ` (dimension `N`) have the same determinant `det(1 + c X)` for every scale `c`,
hence the same nonzero eigenvalues with multiplicity. -/
theorem weight_operator_det_eq_schur (g : Fin N → Fin m → ℝ) (a : Fin N → Fin d → ℝ) (c : ℝ) :
    (1 + c • ((atoms g a)ᵀ * atoms g a)).det = (1 + c • (atoms g a * (atoms g a)ᵀ)).det := by
  rw [← Matrix.smul_mul, Matrix.det_one_add_mul_comm, Matrix.mul_smul]

end STCQuant.JointMoment
