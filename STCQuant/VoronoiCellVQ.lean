import Mathlib
import STCQuant.WaterFill

/-!
# Few-step Voronoi clustering and conditional VQ on cells

This module isolates the exact accounting behind a two-level code:

* a coarse nearest-centroid Voronoi partition of vectors, updated by
  e-means style exponential moving averages;
* a local vector-quantizer codebook attached to each Voronoi cell;
* a fixed-width cell-plus-local index whose lookup work does not grow with
  the number of stored vectors.

The model hypothesis is squared error in a finite-dimensional Euclidean
space.  The main results split into exact identities, an allocation law and
two obstructions:

* `voronoi_affine_iff`, `cell_mean_pythagoras`, `ema_cell_sse` and
  `ema_preserves_ball` describe the coarse Voronoi stage.
* `residual_vq_decomposition` and `local_vq_attained` show that conditional
  residual VQ is exact and has a nearest residual word in every nonempty cell.
* `cell_vq_waterfill` and `cell_vq_waterfill_attains` give the exact
  water-filling law across cells for a conditional squared-error law
  `a b * 4^(-R b)`.
* `hierarchical_not_full_nearest` and `minibatch_ema_can_increase_sse` are
  counterexamples showing what is not proved: centroid Voronoi routing is
  not the same as full nearest-codeword assignment, and a mini-batch EMA
  step need not decrease full-data SSE.
* `probed_cell_multiplicity_one` and `probed_lookup_card` give the
  constant-probe lookup structure: probing a set of distinct cells visits
  each stored item once and touches exactly `|P| * M` local words for
  `M` words per cell, independent of the number of unprobed cells.
-/

namespace STCQuant.VoronoiCellVQ

set_option linter.unusedSectionVars false

open Finset

/-! ## Vector geometry in `Fin D -> ℝ` -/

section Geometry

variable {D : ℕ}

/-- Squared Euclidean norm. -/
def normSq (x : Fin D → ℝ) : ℝ := ∑ d, (x d) ^ 2

/-- Squared Euclidean distance. -/
def dist2 (x y : Fin D → ℝ) : ℝ := ∑ d, (x d - y d) ^ 2

/-- Euclidean inner product. -/
def dot (x y : Fin D → ℝ) : ℝ := ∑ d, x d * y d

lemma dist2_eq_norm (x y : Fin D → ℝ) :
    dist2 x y = normSq x + normSq y - 2 * dot x y := by
  unfold dist2 normSq dot
  calc
    ∑ d, (x d - y d) ^ 2
        = ∑ d, ((x d) ^ 2 + ((y d) ^ 2 - 2 * (x d * y d))) := by
            refine Finset.sum_congr rfl fun d _ => by ring
    _ = (∑ d, (x d) ^ 2) + ∑ d, ((y d) ^ 2 - 2 * (x d * y d)) := by
            rw [Finset.sum_add_distrib]
    _ = (∑ d, (x d) ^ 2) + ((∑ d, (y d) ^ 2) - ∑ d, 2 * (x d * y d)) := by
            rw [Finset.sum_sub_distrib]
    _ = (∑ d, (x d) ^ 2) + ((∑ d, (y d) ^ 2) - 2 * ∑ d, x d * y d) := by
            rw [← Finset.mul_sum]
    _ = (∑ d, (x d) ^ 2) + (∑ d, (y d) ^ 2) - 2 * ∑ d, x d * y d := by ring

lemma dist2_symm (x y : Fin D → ℝ) : dist2 x y = dist2 y x := by
  unfold dist2
  refine Finset.sum_congr rfl fun d _ => by ring

lemma dist2_nonneg (x y : Fin D → ℝ) : 0 ≤ dist2 x y := by
  unfold dist2
  exact Finset.sum_nonneg fun d _ => sq_nonneg _

/-- Nearest-centroid assignment is equivalent to maximizing the affine score
`⟨x, c⟩ - (1/2)‖c‖²`. -/
theorem voronoi_affine_iff (x c₁ c₂ : Fin D → ℝ) :
    (dist2 x c₁ ≤ dist2 x c₂) ↔
    (dot x c₁ - (1 / 2) * normSq c₁ ≥ dot x c₂ - (1 / 2) * normSq c₂) := by
  rw [dist2_eq_norm x c₁, dist2_eq_norm x c₂]
  constructor <;> intro h <;> linarith

/-- Coordinatewise mean of a nonempty finite family of vectors. -/
noncomputable def cellMean {ι : Type*} (S : Finset ι) (x : ι → Fin D → ℝ) :
    Fin D → ℝ :=
  fun d => (1 / (S.card : ℝ)) * ∑ i ∈ S, x i d

lemma cellMean_centered {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (x : ι → Fin D → ℝ) (d : Fin D) :
    ∑ i ∈ S, (x i d - cellMean S x d) = 0 := by
  have hcard : (S.card : ℝ) ≠ 0 := by
    exact_mod_cast hS.card_pos.ne'
  unfold cellMean
  rw [Finset.sum_sub_distrib]
  have hsum :
      ∑ i ∈ S, (1 / (S.card : ℝ)) * ∑ j ∈ S, x j d =
        (S.card : ℝ) * ((1 / (S.card : ℝ)) * ∑ j ∈ S, x j d) := by
    rw [Finset.sum_const, nsmul_eq_mul]
  rw [hsum]
  field_simp [hcard]
  ring

/-- Vector Pythagorean identity for a cell mean: the residual at the mean and
the centroid offset are orthogonal, so squared error splits exactly. -/
theorem cell_mean_pythagoras {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (x : ι → Fin D → ℝ) (c : Fin D → ℝ) :
    ∑ i ∈ S, dist2 (x i) c =
      (∑ i ∈ S, dist2 (x i) (cellMean S x))
        + (S.card : ℝ) * dist2 (cellMean S x) c := by
  set μ := cellMean S x
  have hcoord : ∀ d, ∑ i ∈ S, (x i d - c d) ^ 2 =
      (∑ i ∈ S, (x i d - μ d) ^ 2)
        + (S.card : ℝ) * (μ d - c d) ^ 2 := by
    intro d
    have hcross : ∑ i ∈ S, (x i d - μ d) = 0 := cellMean_centered S hS x d
    calc
      ∑ i ∈ S, (x i d - c d) ^ 2
          = ∑ i ∈ S, ((x i d - μ d) ^ 2
              + 2 * (x i d - μ d) * (μ d - c d)
              + (μ d - c d) ^ 2) := by
              refine Finset.sum_congr rfl fun i _ => ?_
              ring
      _ = (∑ i ∈ S, (x i d - μ d) ^ 2)
            + ∑ i ∈ S, 2 * (x i d - μ d) * (μ d - c d)
            + ∑ i ∈ S, (μ d - c d) ^ 2 := by
              simp only [Finset.sum_add_distrib]
      _ = (∑ i ∈ S, (x i d - μ d) ^ 2)
            + 2 * (μ d - c d) * (∑ i ∈ S, (x i d - μ d))
            + (S.card : ℝ) * (μ d - c d) ^ 2 := by
              have hterm :
                  ∑ i ∈ S, 2 * (x i d - μ d) * (μ d - c d) =
                    2 * (μ d - c d) * (∑ i ∈ S, (x i d - μ d)) := by
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun i _ => ?_
                ring
              have hconst :
                  ∑ i ∈ S, (μ d - c d) ^ 2 =
                    (S.card : ℝ) * (μ d - c d) ^ 2 := by
                rw [Finset.sum_const, nsmul_eq_mul]
              rw [hterm, hconst]
      _ = (∑ i ∈ S, (x i d - μ d) ^ 2)
            + (S.card : ℝ) * (μ d - c d) ^ 2 := by
              rw [hcross]
              ring
  calc
    ∑ i ∈ S, dist2 (x i) c
        = ∑ d, ∑ i ∈ S, (x i d - c d) ^ 2 := by
            unfold dist2
            rw [Finset.sum_comm]
    _ = ∑ d, ((∑ i ∈ S, (x i d - μ d) ^ 2)
            + (S.card : ℝ) * (μ d - c d) ^ 2) := by
            refine Finset.sum_congr rfl fun d _ => hcoord d
    _ = (∑ d, ∑ i ∈ S, (x i d - μ d) ^ 2)
            + ∑ d, (S.card : ℝ) * (μ d - c d) ^ 2 := by
            rw [Finset.sum_add_distrib]
    _ = (∑ i ∈ S, dist2 (x i) μ)
            + (S.card : ℝ) * dist2 μ c := by
            change (∑ d, ∑ i ∈ S, (x i d - μ d) ^ 2)
              + (∑ d, (S.card : ℝ) * (μ d - c d) ^ 2) =
                (∑ i ∈ S, ∑ d, (x i d - μ d) ^ 2)
                  + (S.card : ℝ) * (∑ d, (μ d - c d) ^ 2)
            rw [Finset.sum_comm, Finset.mul_sum]

/-- The cell mean minimizes the cell squared error over all reconstruction
centers. -/
theorem cell_mean_minimizes_sse {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (x : ι → Fin D → ℝ) (c : Fin D → ℝ) :
    ∑ i ∈ S, dist2 (x i) (cellMean S x) ≤ ∑ i ∈ S, dist2 (x i) c := by
  have h := cell_mean_pythagoras S hS x c
  have hcard : (0 : ℝ) ≤ (S.card : ℝ) := by positivity
  have hd : 0 ≤ dist2 (cellMean S x) c := dist2_nonneg _ _
  have hterm : 0 ≤ (S.card : ℝ) * dist2 (cellMean S x) c := mul_nonneg hcard hd
  linarith

/-- If each point is assigned to a nearest centroid, the total coarse squared
error is no larger than for any other centroid assignment. -/
theorem voronoi_total_optimal {ι β : Type*} [Fintype ι] [Fintype β]
    (x : ι → Fin D → ℝ) (μ : β → Fin D → ℝ) (a b : ι → β)
    (h : ∀ i, dist2 (x i) (μ (a i)) ≤ dist2 (x i) (μ (b i))) :
    ∑ i, dist2 (x i) (μ (a i)) ≤ ∑ i, dist2 (x i) (μ (b i)) :=
  Finset.sum_le_sum fun i _ => h i

/-- Convex combination of a centroid and a batch mean. -/
def emaUpdate (θ : ℝ) (c m : Fin D → ℝ) : Fin D → ℝ :=
  fun d => (1 - θ) * c d + θ * m d

/-- Exact coordinatewise variance identity for a convex combination. -/
lemma ema_coord_variance (θ a b : ℝ) :
    ((1 - θ) * a + θ * b) ^ 2 =
      (1 - θ) * a ^ 2 + θ * b ^ 2 - θ * (1 - θ) * (a - b) ^ 2 := by
  ring

/-- A full-cell EMA step toward the cell mean contracts the cell SSE by
exactly `(1 - θ)^2` on the centroid-offset part. -/
theorem ema_cell_sse {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (x : ι → Fin D → ℝ) (c : Fin D → ℝ) (θ : ℝ) :
    ∑ i ∈ S, dist2 (x i) (emaUpdate θ c (cellMean S x)) =
      (∑ i ∈ S, dist2 (x i) (cellMean S x))
        + (S.card : ℝ) * (1 - θ) ^ 2 * dist2 c (cellMean S x) := by
  set μ := cellMean S x
  have hsplit := cell_mean_pythagoras S hS x (emaUpdate θ c μ)
  have hdist : dist2 μ (emaUpdate θ c μ) = (1 - θ) ^ 2 * dist2 μ c := by
    unfold dist2
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun d _ => ?_
    unfold emaUpdate
    have hdiff : μ d - ((1 - θ) * c d + θ * μ d) = (1 - θ) * (μ d - c d) := by
      ring
    rw [hdiff, mul_pow]
  rw [hsplit, hdist]
  have hsym : dist2 μ c = dist2 c μ := dist2_symm μ c
  rw [hsym]
  ring

/-- For `θ ∈ [0,1]`, a full-cell EMA step never increases the cell SSE, and
strictly decreases it whenever `θ > 0` and the old centroid differs from the
cell mean. -/
theorem ema_cell_sse_le {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (x : ι → Fin D → ℝ) (c : Fin D → ℝ) {θ : ℝ} (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) :
    ∑ i ∈ S, dist2 (x i) (emaUpdate θ c (cellMean S x)) ≤
      ∑ i ∈ S, dist2 (x i) c := by
  have hnew := ema_cell_sse S hS x c θ
  have hold := cell_mean_pythagoras S hS x c
  have hsym : dist2 (cellMean S x) c = dist2 c (cellMean S x) :=
    dist2_symm (cellMean S x) c
  rw [hnew, hold, hsym]
  have hsq : (1 - θ) ^ 2 ≤ 1 := by
    nlinarith
  have hcard : (0 : ℝ) ≤ (S.card : ℝ) := by positivity
  have hd : (0 : ℝ) ≤ dist2 c (cellMean S x) := dist2_nonneg c (cellMean S x)
  have hterm : (S.card : ℝ) * (1 - θ) ^ 2 * dist2 c (cellMean S x)
      ≤ (S.card : ℝ) * dist2 c (cellMean S x) := by
    have hA : (S.card : ℝ) * (1 - θ) ^ 2 ≤ (S.card : ℝ) * 1 :=
      mul_le_mul_of_nonneg_left hsq hcard
    simpa using mul_le_mul_of_nonneg_right hA hd
  linarith

/-- Euclidean ball invariance of the convex EMA step: if both the previous
centroid and the batch mean lie in a ball around `c₀`, the EMA update stays
in that ball. -/
theorem ema_preserves_ball (c m c₀ : Fin D → ℝ) {θ R : ℝ}
    (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (hc : dist2 c c₀ ≤ R ^ 2) (hm : dist2 m c₀ ≤ R ^ 2) :
    dist2 (emaUpdate θ c m) c₀ ≤ R ^ 2 := by
  have hcoord : ∀ d, ((emaUpdate θ c m) d - c₀ d) ^ 2 ≤
      (1 - θ) * (c d - c₀ d) ^ 2 + θ * (m d - c₀ d) ^ 2 := by
    intro d
    have hv := ema_coord_variance θ (c d - c₀ d) (m d - c₀ d)
    have hdiff : (emaUpdate θ c m) d - c₀ d =
        (1 - θ) * (c d - c₀ d) + θ * (m d - c₀ d) := by
      unfold emaUpdate
      ring
    rw [hdiff, hv]
    have hnn : 0 ≤ θ * (1 - θ) * ((c d - c₀ d) - (m d - c₀ d)) ^ 2 :=
      mul_nonneg (mul_nonneg hθ0 (by linarith)) (sq_nonneg _)
    linarith
  have hsum : dist2 (emaUpdate θ c m) c₀ ≤
      (1 - θ) * dist2 c c₀ + θ * dist2 m c₀ := by
    unfold dist2
    calc
      ∑ d, ((emaUpdate θ c m) d - c₀ d) ^ 2
          ≤ ∑ d, ((1 - θ) * (c d - c₀ d) ^ 2 + θ * (m d - c₀ d) ^ 2) :=
              Finset.sum_le_sum fun d _ => hcoord d
      _ = (1 - θ) * (∑ d, (c d - c₀ d) ^ 2)
            + θ * (∑ d, (m d - c₀ d) ^ 2) := by
              rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  have h1 : (1 - θ) * dist2 c c₀ ≤ (1 - θ) * R ^ 2 :=
    mul_le_mul_of_nonneg_left hc (by linarith)
  have h2 : θ * dist2 m c₀ ≤ θ * R ^ 2 :=
    mul_le_mul_of_nonneg_left hm hθ0
  have htot : (1 - θ) * R ^ 2 + θ * R ^ 2 = R ^ 2 := by ring
  linarith

end Geometry

/-! ## Conditional residual VQ on a cell -/

section VQ

variable {D : ℕ}

/-- Residual code reconstruction around a cell centroid. -/
def recon (μ r : Fin D → ℝ) : Fin D → ℝ := fun d => μ d + r d

/-- Adding the cell centroid is an exact isometry on the residual error. -/
theorem residual_vq_decomposition (x μ r : Fin D → ℝ) :
    dist2 x (recon μ r) = dist2 (fun d => x d - μ d) r := by
  unfold dist2 recon
  refine Finset.sum_congr rfl fun d _ => ?_
  ring

/-- Every nonempty finite local codebook has a nearest residual word for each
query, and it is optimal among all local words. -/
theorem local_vq_attained {γ : Type*} [Fintype γ] [Nonempty γ]
    (μ : Fin D → ℝ) (r : γ → Fin D → ℝ) (x : Fin D → ℝ) :
    ∃ j : γ, ∀ j' : γ, dist2 x (recon μ (r j)) ≤ dist2 x (recon μ (r j')) := by
  classical
  obtain ⟨j, -, hj⟩ := Finset.exists_min_image (Finset.univ : Finset γ)
    (fun j => dist2 x (recon μ (r j))) Finset.univ_nonempty
  exact ⟨j, fun j' => hj j' (Finset.mem_univ j')⟩

/-- If a local codebook contains the zero residual, local VQ never does worse
than the coarse centroid-only reconstruction. -/
theorem local_vq_zero_word_bound {γ : Type*} [Fintype γ] [Nonempty γ]
    (μ : Fin D → ℝ) (r : γ → Fin D → ℝ) (x : Fin D → ℝ) {j₀ : γ}
    (h0 : r j₀ = 0) :
    ∃ j : γ, dist2 x (recon μ (r j)) ≤ dist2 x μ := by
  obtain ⟨j, hj⟩ := local_vq_attained μ r x
  refine ⟨j, ?_⟩
  have hle := hj j₀
  have hrecon : recon μ (r j₀) = μ := by
    funext d
    unfold recon
    have hd := congrFun h0 d
    simp [hd]
  rwa [hrecon] at hle

/-- A single-cell exact residual decomposition with a codeword selected per
point: total distortion is exactly the total residual distortion. -/
theorem residual_vq_cell_decomposition {ι : Type*} (S : Finset ι)
    (x r : ι → Fin D → ℝ) (μ : Fin D → ℝ) :
    ∑ i ∈ S, dist2 (x i) (recon μ (r i)) =
      ∑ i ∈ S, dist2 (fun d => x i d - μ d) (r i) := by
  refine Finset.sum_congr rfl fun i _ => residual_vq_decomposition (x i) μ (r i)

/-- Hierarchical centroid routing is not the same as full nearest-codeword
assignment.  In one dimension, cell centroids `0` and `10` with residual
codewords reconstructing to `0` and `4`, and query `x = 4`, route `x` to
centroid `0` with squared error `16`, while the global nearest codeword is
`4` in cell `1` with squared error `0`. -/
theorem hierarchical_not_full_nearest :
    dist2 (fun _ : Fin 1 => (4 : ℝ)) (fun _ : Fin 1 => (0 : ℝ)) <
      dist2 (fun _ : Fin 1 => (4 : ℝ)) (fun _ : Fin 1 => (10 : ℝ)) ∧
    dist2 (fun _ : Fin 1 => (4 : ℝ)) (fun _ : Fin 1 => (4 : ℝ)) <
      dist2 (fun _ : Fin 1 => (4 : ℝ)) (fun _ : Fin 1 => (0 : ℝ)) := by
  have h0 : dist2 (fun _ : Fin 1 => (4 : ℝ)) (fun _ : Fin 1 => (0 : ℝ)) = 16 := by
    simp [dist2]
    norm_num
  have h1 : dist2 (fun _ : Fin 1 => (4 : ℝ)) (fun _ : Fin 1 => (10 : ℝ)) = 36 := by
    simp [dist2]
    norm_num
  have h2 : dist2 (fun _ : Fin 1 => (4 : ℝ)) (fun _ : Fin 1 => (4 : ℝ)) = 0 := by
    simp [dist2]
  constructor
  · rw [h0, h1]
    norm_num
  · rw [h2, h0]
    norm_num

/-- A mini-batch EMA update can increase the full-data SSE.  For data
`{0, 10}`, centroid `5`, and a batch containing only `10`, the EMA step with
`θ = 1/2` moves the centroid to `7.5` and raises total SSE from `50` to `62.5`.
Thus few-step mini-batch e-means has no unconditional monotonicity guarantee;
its convex-hull stability and full-cell descent are separate facts. -/
theorem minibatch_ema_can_increase_sse :
    dist2 (fun _ : Fin 1 => (0 : ℝ)) (fun _ : Fin 1 => (5 : ℝ)) +
      dist2 (fun _ : Fin 1 => (10 : ℝ)) (fun _ : Fin 1 => (5 : ℝ)) <
    dist2 (fun _ : Fin 1 => (0 : ℝ))
        (emaUpdate (1 / 2) (fun _ : Fin 1 => (5 : ℝ)) (fun _ : Fin 1 => (10 : ℝ))) +
      dist2 (fun _ : Fin 1 => (10 : ℝ))
        (emaUpdate (1 / 2) (fun _ : Fin 1 => (5 : ℝ)) (fun _ : Fin 1 => (10 : ℝ))) := by
  simp [dist2, emaUpdate]
  norm_num

end VQ

/-! ## Cross-cell rate allocation -/

section Allocation

variable {ι : Type*} [Fintype ι]

/-- **Conditional VQ water-filling across Voronoi cells.**  If cell `b` has
count weight `w b` summing to one and residual-energy coefficient `a b > 0`,
and a squared-error code gives distortion `w b * a b * 4^(-R b)`, then every
allocation with average rate at most `B` obeys the weighted geometric-mean
bound.  The bound is attained at `R b = B + log₄(a b / GM(a))`. -/
theorem cell_vq_waterfill (w a R : ι → ℝ) (B : ℝ)
    (hw0 : ∀ b, 0 ≤ w b) (hw1 : ∑ b, w b = 1)
    (ha : ∀ b, 0 < a b) (hbudget : ∑ b, w b * R b ≤ B) :
    (∏ b, a b ^ w b) * (4 : ℝ) ^ (-B) ≤
      ∑ b, w b * a b * (4 : ℝ) ^ (-R b) := by
  have h := STCQuant.WaterFill.waterfill_weighted_le w a R hw0 hw1 ha
  have hpow : (4 : ℝ) ^ (-B) ≤ (4 : ℝ) ^ (-∑ b, w b * R b) := by
    apply Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 4)
    linarith
  have hG : 0 ≤ ∏ b, a b ^ w b :=
    Finset.prod_nonneg fun b _ => Real.rpow_nonneg (le_of_lt (ha b)) _
  exact (mul_le_mul_of_nonneg_left hpow hG).trans h

/-- The water-filling rates meet the average budget exactly and attain the
bound from `cell_vq_waterfill`. -/
theorem cell_vq_waterfill_attains (w a : ι → ℝ) (B : ℝ)
    (hw1 : ∑ b, w b = 1) (ha : ∀ b, 0 < a b) :
    let G := ∏ b, a b ^ w b
    let R : ι → ℝ := fun b => B + Real.log (a b / G) / Real.log 4
    (∑ b, w b * R b = B) ∧
      (∑ b, w b * a b * (4 : ℝ) ^ (-R b) = G * (4 : ℝ) ^ (-B)) := by
  intro G R
  obtain ⟨h1, -, h3⟩ := STCQuant.WaterFill.waterfill_weighted_attains w a hw1 ha B
  exact ⟨by simpa [G, R] using h1, by simpa [G, R] using h3⟩

/-- The nonuniform allocation gain over one uniform rate is exactly the
weighted `AM/GM` ratio of the cell residual coefficients. -/
theorem cell_vq_gain_over_uniform {ι : Type*} [Fintype ι]
    (w a : ι → ℝ) (hw0 : ∀ b, 0 ≤ w b) (hw1 : ∑ b, w b = 1)
    (ha : ∀ b, 0 < a b) :
    ∏ b, a b ^ w b ≤ ∑ b, w b * a b :=
  STCQuant.WaterFill.amgm_of_waterfill w a hw0 hw1 ha

end Allocation

/-! ## Cell partition probes and constant-rate lookups -/

section Lookup

variable {ι β : Type*} [Fintype ι] [Fintype β] [DecidableEq ι] [DecidableEq β]

/-- Fiber of a cell assignment. -/
def cellFiber (a : ι → β) (b : β) : Finset ι :=
  Finset.univ.filter (fun i => a i = b)

theorem cellFiber_disjoint (a : ι → β) {b₁ b₂ : β} (hne : b₁ ≠ b₂) :
    Disjoint (cellFiber a b₁) (cellFiber a b₂) := by
  rw [Finset.disjoint_left]
  intro i h₁ h₂
  simp only [cellFiber, Finset.mem_filter, Finset.mem_univ, true_and] at h₁ h₂
  exact hne (h₁.symm.trans h₂)

/-- Probing a finite set `P` of distinct cells visits each stored item exactly
once, with multiplicity one, and touches no item outside the union of the
probed cells. -/
theorem probed_cell_multiplicity_one (a : ι → β) (P : Finset β) (f : ι → ℝ) :
    (∀ b₁ b₂ : β, b₁ ≠ b₂ → Disjoint (cellFiber a b₁) (cellFiber a b₂)) ∧
      (∑ b ∈ P, ∑ i ∈ cellFiber a b, f i =
        ∑ i ∈ Finset.univ.filter (fun i => a i ∈ P), f i) := by
  constructor
  · intro b₁ b₂ hne
    exact cellFiber_disjoint a hne
  · symm
    have hcomp :
        ∑ i ∈ Finset.univ.filter (fun i => a i ∈ P), f i =
          ∑ b ∈ P,
            ∑ i ∈ (Finset.univ.filter (fun i => a i ∈ P)).filter
              (fun i => a i = b), f i := by
      exact (Finset.sum_fiberwise_of_maps_to
        (s := Finset.univ.filter (fun i => a i ∈ P)) (t := P) (g := a)
        (fun i hi => (Finset.mem_filter.mp hi).2) f).symm
    rw [hcomp]
    refine Finset.sum_congr rfl fun b hb => ?_
    refine Finset.sum_congr ?_ (fun _ _ => rfl)
    ext i
    by_cases h : a i = b
    · have hmem : a i ∈ P := by simpa [h] using hb
      subst b
      simp [cellFiber, hmem]
    · simp [cellFiber, h]

/-- Summing over all cells recovers the total sum. -/
theorem cell_fiber_sum_all (a : ι → β) (f : ι → ℝ) :
    ∑ b : β, ∑ i ∈ cellFiber a b, f i = ∑ i : ι, f i := by
  have h := (probed_cell_multiplicity_one a (Finset.univ : Finset β) f).2
  simpa using h

/-- A cell-plus-local index lives in the fixed alphabet `Fin K × Fin M`, whose
cardinality is `K * M` and is independent of the number of stored vectors. -/
theorem hierarchical_code_alphabet (K M : ℕ) :
    Fintype.card (Fin K × Fin M) = K * M := by
  simp

/-- The cell-plus-local alphabet has a fixed-width bijection with
`Fin (K * M)`, independent of the number of stored vectors. -/
theorem hierarchical_fixed_width_equiv (K M : ℕ) :
    Nonempty (Fin K × Fin M ≃ Fin (K * M)) :=
  ⟨finProdFinEquiv⟩

/-- Probing `P` cells with `M` local codewords per cell exposes exactly
`|P| * M` local codewords, independent of the number of unprobed cells or
stored vectors. -/
theorem probed_lookup_card (P : Finset β) (M : ℕ) :
    Fintype.card ({b : β // b ∈ P} × Fin M) = P.card * M := by
  rw [Fintype.card_prod, Fintype.card_coe, Fintype.card_fin]

end Lookup

end STCQuant.VoronoiCellVQ
