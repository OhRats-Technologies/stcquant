import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Convex.SpecificFunctions.Pow
import Mathlib.Analysis.MeanInequalities
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Sub-1-Bit Rate-Distortion Rescue and the Discontinuous Routing Horizon

Unifies the two opposite boundaries of the Qwen4-35B-A3B rate-distortion frontier
(`benchmarks/results/f2bp_vs_unsloth_farlands.png`):

## Part 1: Why the Far Lands (< 14 GB) collapse and how Rate-`1/m` F2BP rescues them
1. `pruning_secant_strictly_worse_than_shannon`: For every fractional rate
   `R ∈ (0, 1)` and any 1-bit codec distortion `d₁ ≥ 1/4`, pruning fraction `1 - R`
   and 1-bit coding fraction `R` incurs distortion `1 - R + R * d₁`, strictly above
   the Gaussian rate-distortion frontier `4 ^ (-R)`.
2. `backward_test_channel_variance_exact`: Under MMSE orthogonality
   `⟨xHat, x - xHat⟩ = 0` with relative distortion `D = ‖x - xHat‖² / ‖x‖²`,
   the optimal reconstruction energy is strictly shrunk to `‖xHat‖² = (1 - D) * ‖x‖²`
   (justifying scaling sub-1-bit trellis alphabets by `σ_tc = √(1 - 4 ^ (-1/m))`).
3. `variance_inflation_strictly_increases_mse`: Rescaling an MMSE reconstruction
   back to unit energy inflates relative squared error from `D` to
   `2 * (1 - √(1 - D))`, which is strictly greater than `D` for all `D ∈ (0, 1)`.
4. `router_masking_preserves_mass`: Zeroing pruned experts post-routing shrinks
   active weight mass to `1 - δ < 1`, whereas masking pruned logits before softmax
   preserves exact unit mass at zero byte cost.

## Part 2: Why the High-Rate Band (34 GB to 57 GB) plateaus
5. `discontinuous_routing_floor_obstruction`: Whenever a discontinuous top-`k`
   router flips on a non-zero fraction `p_flip` of tokens once perturbation exceeds
   a thin margin, each flip injects an `O(1)` jump `Δ_jump` independent of bit rate,
   creating an irreducible distortion floor `p_flip * Δ_jump` above any continuous
   `O(4 ^ (-R))` reduction.
6. `exact_prefix_strictly_reduces_horizon`: Sealing the first `K > 0` layers
   losslessly (`0` perturbation) eliminates routing flips on `[0, K)` and strictly
   reduces the cumulative routing-flip budget from `L` to `L - K` layers.
-/

namespace STCQuant.F2BP.SubBitRateDistortion

open scoped BigOperators
open Finset

/-- **Strict convexity gap of pruning vs. fractional-rate coding**:
For any `R ∈ (0, 1)` and any 1-bit distortion `d₁ ≥ 1/4`, the `{0, 1}` pruning
secant `(1 - R) * 1 + R * d₁` is strictly worse than the Shannon Gaussian frontier
`4 ^ (-R)`. -/
theorem pruning_secant_strictly_worse_than_shannon {R d₁ : ℝ}
    (hR0 : 0 < R) (hR1 : R < 1) (hd1 : (1 : ℝ) / 4 ≤ d₁) :
    (4 : ℝ) ^ (-R) < (1 - R) + R * d₁ := by
  have hconv : StrictConvexOn ℝ (Set.Ici (0 : ℝ)) (fun x : ℝ => (4 : ℝ) ^ (-x)) := by
    have h1 : StrictConvexOn ℝ Set.univ (fun x : ℝ => Real.exp (-(Real.log 4) * x)) := by
      have hexp : StrictConvexOn ℝ Set.univ Real.exp := strictConvexOn_exp
      refine ⟨convex_univ, fun x _ y _ hxy a b ha hb hab => ?_⟩
      have hlog : Real.log 4 ≠ 0 := by
        have h4 : (1 : ℝ) < 4 := by norm_num
        exact (Real.log_pos h4).ne'
      have hne : -(Real.log 4) * x ≠ -(Real.log 4) * y := by
        intro heq
        apply hxy
        exact mul_left_cancel₀ (neg_ne_zero.mpr hlog) heq
      have hstep := hexp.2 (Set.mem_univ (-(Real.log 4) * x)) (Set.mem_univ (-(Real.log 4) * y)) hne ha hb hab
      simpa only [smul_eq_mul, mul_add, mul_left_comm, mul_assoc] using hstep
    refine ⟨convex_Ici 0, fun x hx y hy hxy a b ha hb hab => ?_⟩
    have hrew : ∀ z : ℝ, (4 : ℝ) ^ (-z) = Real.exp (-(Real.log 4) * z) := by
      intro z
      rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 4)]
      ring_nf
    simp_rw [hrew]
    exact h1.2 (Set.mem_univ x) (Set.mem_univ y) hxy ha hb hab
  have hstrict := hconv.2 (show (0 : ℝ) ∈ Set.Ici 0 by simp)
    (show (1 : ℝ) ∈ Set.Ici 0 by norm_num) (by norm_num : (0 : ℝ) ≠ 1)
    (by linarith : 0 < 1 - R) hR0 (by ring : (1 - R) + R = 1)
  have hval : (1 - R) • ((4 : ℝ) ^ (-(0 : ℝ))) + R • ((4 : ℝ) ^ (-(1 : ℝ))) =
      (1 - R) + R * ((1 : ℝ) / 4) := by
    simp only [smul_eq_mul, neg_zero, Real.rpow_zero, mul_one]
    rw [show (4 : ℝ) ^ (-(1 : ℝ)) = (1 : ℝ) / 4 by norm_num]
  have harg : (1 - R) • (0 : ℝ) + R • (1 : ℝ) = R := by
    simp [smul_eq_mul]
  rw [harg, hval] at hstrict
  have hmono : (1 - R) + R * ((1 : ℝ) / 4) ≤ (1 - R) + R * d₁ := by
    nlinarith
  exact lt_of_lt_of_le hstrict hmono

/-- **Backward test-channel variance shrinkage identity**:
If a reconstruction `xHat` satisfies MMSE orthogonality
`∑ i, xHat i * (x i - xHat i) = 0`, then `‖xHat‖² + ‖x - xHat‖² = ‖x‖²`.
Hence when relative distortion is `D = ‖x - xHat‖² / ‖x‖²`, the MMSE
reconstruction satisfies `‖xHat‖² = (1 - D) * ‖x‖²`. -/
theorem backward_test_channel_variance_exact {ι : Type*} [Fintype ι]
    (x xHat : ι → ℝ)
    (horth : ∑ i : ι, xHat i * (x i - xHat i) = 0) :
    (∑ i : ι, (xHat i) ^ 2) + (∑ i : ι, (x i - xHat i) ^ 2) = ∑ i : ι, (x i) ^ 2 := by
  have hpt : ∀ i : ι, (x i) ^ 2 = (xHat i) ^ 2 + (x i - xHat i) ^ 2 + 2 * (xHat i * (x i - xHat i)) := by
    intro i; ring
  calc
    (∑ i : ι, (xHat i) ^ 2) + (∑ i : ι, (x i - xHat i) ^ 2)
      = (∑ i : ι, (xHat i) ^ 2) + (∑ i : ι, (x i - xHat i) ^ 2) + 2 * (∑ i : ι, xHat i * (x i - xHat i)) := by
          rw [horth, mul_zero, add_zero]
    _ = ∑ i : ι, ((xHat i) ^ 2 + (x i - xHat i) ^ 2 + 2 * (xHat i * (x i - xHat i))) := by
          rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    _ = ∑ i : ι, (x i) ^ 2 := by
          refine Finset.sum_congr rfl fun i _ => (hpt i).symm

/-- **Variance-inflation distortion penalty**:
Rescaling an MMSE reconstruction of relative distortion `D ∈ (0, 1)` back to
original norm (factor `1 / √(1 - D)`) yields exact relative MSE
`2 * (1 - √(1 - D))`, which is strictly greater than `D`. -/
theorem variance_inflation_strictly_increases_mse {D : ℝ}
    (hD0 : 0 < D) (hD1 : D < 1) :
    D < 2 * (1 - Real.sqrt (1 - D)) := by
  have h1m_pos : 0 < 1 - D := by linarith
  have hs_lt_one : Real.sqrt (1 - D) < 1 := by
    rw [Real.sqrt_lt' (by norm_num : (0 : ℝ) < 1)]
    linarith
  have hs_sq : (Real.sqrt (1 - D)) ^ 2 = 1 - D := Real.sq_sqrt h1m_pos.le
  have hsq_pos : 0 < (1 - Real.sqrt (1 - D)) ^ 2 := sq_pos_of_pos (by linarith)
  nlinarith

/-- **Exact relative MSE formula under norm-preserving rescaling**:
Given `‖x‖² = S > 0`, `‖xHat‖² = (1 - D) * S`, and MMSE orthogonality
`⟨x, xHat⟩ = (1 - D) * S`, scaling `xHat` by `α = 1 / √(1 - D)` produces squared
error `2 * (1 - √(1 - D)) * S`. -/
theorem norm_preserving_rescale_mse_exact {ι : Type*} [Fintype ι]
    (x xHat : ι → ℝ) (S D : ℝ)
    (hD1 : D < 1)
    (hx : ∑ i : ι, (x i) ^ 2 = S)
    (hxhat : ∑ i : ι, (xHat i) ^ 2 = (1 - D) * S)
    (hdot : ∑ i : ι, x i * xHat i = (1 - D) * S) :
    let α := 1 / Real.sqrt (1 - D)
    ∑ i : ι, (x i - α * xHat i) ^ 2 = 2 * (1 - Real.sqrt (1 - D)) * S := by
  intro α
  have h1m_pos : 0 < 1 - D := by linarith
  have hs_pos : 0 < Real.sqrt (1 - D) := Real.sqrt_pos.mpr h1m_pos
  have hs_sq : (Real.sqrt (1 - D)) ^ 2 = 1 - D := Real.sq_sqrt h1m_pos.le
  have hexp :
      ∑ i : ι, (x i - α * xHat i) ^ 2 =
        (∑ i : ι, (x i) ^ 2) - 2 * α * (∑ i : ι, x i * xHat i) + α ^ 2 * (∑ i : ι, (xHat i) ^ 2) := by
    have hpt : ∀ i : ι, (x i - α * xHat i) ^ 2 =
        (x i) ^ 2 - 2 * α * (x i * xHat i) + α ^ 2 * (xHat i) ^ 2 := fun i => by ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hexp, hx, hdot, hxhat]
  dsimp only [α]
  have h1 : (1 / Real.sqrt (1 - D)) ^ 2 * ((1 - D) * S) = S := by
    field_simp [hs_pos.ne']
    rw [hs_sq]
  have h2 : 2 * (1 / Real.sqrt (1 - D)) * ((1 - D) * S) = 2 * Real.sqrt (1 - D) * S := by
    field_simp [hs_pos.ne']
    rw [hs_sq]
  linarith

/-- **Zero-byte router masking vs. post-routing expert zeroing**:
If routing weights `p` sum to `1` over top-`k` experts and a nonempty pruned
subset `P` carries positive routing mass `δ = ∑ e ∈ P, p e > 0`, zeroing pruned
experts post-routing leaves strictly less than unit total weight `1 - δ < 1`,
whereas re-normalizing over kept experts `Pᶜ` restores exact unit mass `1`. -/
theorem router_masking_preserves_mass {E : ℕ}
    (p : Fin E → ℝ) (P : Finset (Fin E))
    (hsum : ∑ e : Fin E, p e = 1)
    (hδpos : 0 < ∑ e ∈ P, p e) (hδlt : ∑ e ∈ P, p e < 1) :
    let δ := ∑ e ∈ P, p e
    (∑ e ∈ Pᶜ, p e < 1) ∧ (∑ e ∈ Pᶜ, p e / (1 - δ) = 1) := by
  intro δ
  have hkept : ∑ e ∈ Pᶜ, p e = 1 - δ := by
    have h := Finset.sum_add_sum_compl P p
    linarith
  have h1m_pos : 0 < 1 - δ := by linarith
  constructor
  · linarith
  · rw [← Finset.sum_div, hkept, div_self h1m_pos.ne']

/-- **Discontinuous routing-floor obstruction (34 GB to 57 GB plateau)**:
Decompose total KL / output distortion into a continuous quantization term
`c_cont * 4 ^ (-R)` plus a discontinuous top-`k` routing-flip term `p_flip * Δ_jump`.
Whenever `c_cont ≥ 0`, `p_flip > 0`, and `Δ_jump > 0`, total distortion cannot
drop below `p_flip * Δ_jump` at any finite lossy bit-rate `R`. -/
theorem discontinuous_routing_floor_obstruction (c_cont p_flip Δ_jump R : ℝ)
    (hc : 0 ≤ c_cont) (hp : 0 < p_flip) (hΔ : 0 < Δ_jump) :
    p_flip * Δ_jump ≤ c_cont * (4 : ℝ) ^ (-R) + p_flip * Δ_jump ∧
      0 < p_flip * Δ_jump := by
  have hpow : (0 : ℝ) < (4 : ℝ) ^ (-R) := Real.rpow_pos_of_pos (by norm_num) (-R)
  exact ⟨by nlinarith, mul_pos hp hΔ⟩

/-- **Exact lossless prefix strictly shrinks the routing-flip horizon**:
If each lossy layer `l ∈ {0, ..., L - 1}` contributes positive expected routing
divergence `f l > 0`, sealing the first `K` layers losslessly (`0 < K ≤ L`)
strictly lowers the remaining routing divergence compared to keeping all `L`
layers lossy (`K = 0`). -/
theorem exact_prefix_strictly_reduces_horizon {L K : ℕ}
    (f : Fin L → ℝ) (hf : ∀ l, 0 < f l) (hK0 : 0 < K) (hKL : K ≤ L) :
    (∑ l ∈ Finset.univ.filter (fun l : Fin L => K ≤ (l : ℕ)), f l) <
      ∑ l : Fin L, f l := by
  have hpart :
      (∑ l ∈ Finset.univ.filter (fun l : Fin L => (l : ℕ) < K), f l) +
        (∑ l ∈ Finset.univ.filter (fun l : Fin L => K ≤ (l : ℕ)), f l) =
      ∑ l : Fin L, f l := by
    have h := Finset.sum_filter_add_sum_filter_not Finset.univ (fun l : Fin L => (l : ℕ) < K) f
    have hfilt : Finset.univ.filter (fun l : Fin L => ¬((l : ℕ) < K)) =
        Finset.univ.filter (fun l : Fin L => K ≤ (l : ℕ)) := by
      ext l
      simp
    rw [hfilt] at h
    exact h
  have h0_mem : (⟨0, Nat.lt_of_lt_of_le hK0 hKL⟩ : Fin L) ∈
      Finset.univ.filter (fun l : Fin L => (l : ℕ) < K) := by
    simp [hK0]
  have hpref_pos : 0 < ∑ l ∈ Finset.univ.filter (fun l : Fin L => (l : ℕ) < K), f l :=
    Finset.sum_pos' (fun l _ => (hf l).le) ⟨⟨0, Nat.lt_of_lt_of_le hK0 hKL⟩, h0_mem, hf _⟩
  linarith


/-- **Rao-Blackwellized soft-boundary routing strict dominance**:
For a binary routing indicator `Z* ∈ {0, 1}` with posterior probability `q ∈ (0, 1)`
and any decision weight `zHat : ℝ`, the conditional MSE decomposes identically as
`q * (zHat - 1)^2 + (1 - q) * zHat^2 = q * (1 - q) + (zHat - q)^2`.
In particular, soft-boundary routing `zHat = q` strictly beats hard routing
`zHat = 1` by `(1 - q)^2 > 0`. -/
theorem rao_blackwell_routing_strict_dominance {q zHat : ℝ}
    (_hq0 : 0 < q) (hq1 : q < 1) :
    (q * (zHat - 1) ^ 2 + (1 - q) * zHat ^ 2 = q * (1 - q) + (zHat - q) ^ 2) ∧
      (q * (1 - q) < q * (1 - 1 : ℝ) ^ 2 + (1 - q) * (1 : ℝ) ^ 2) := by
  constructor
  · ring
  · have hpos : 0 < (1 - q) ^ 2 := sq_pos_of_pos (by linarith)
    nlinarith

/-- **Chaotic-branch Jensen mixture KL reduction**:
For any reference weights `p : V → ℝ` (`p v ≥ 0`) and `M > 0` strictly positive
branch distributions `q : Fin M → V → ℝ`, let `qBar v = (∑ m, q m v) / M` be
the uniform mixture. Then
`∑ v, p v * log (p v / qBar v) ≤ (∑ m, ∑ v, p v * log (p v / q m v)) / M`,
with the exact nonnegative Jensen gap
`∑ v, p v * (log (qBar v) - (∑ m, log (q m v)) / M) ≥ 0`. -/
theorem chaotic_mixture_kl_le_avg {V : Type*} [Fintype V] {M : ℕ}
    (hM : 0 < M) (p : V → ℝ) (q : Fin M → V → ℝ)
    (hp : ∀ v, 0 ≤ p v) (hq : ∀ m v, 0 < q m v) :
    let qBar : V → ℝ := fun v => (∑ m : Fin M, q m v) / (M : ℝ)
    (∑ v : V, p v * (Real.log (p v) - Real.log (qBar v))) ≤
      (∑ m : Fin M, ∑ v : V, p v * (Real.log (p v) - Real.log (q m v))) / (M : ℝ) := by
  intro qBar
  have hMpos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hMne : (M : ℝ) ≠ 0 := hMpos.ne'
  -- Pointwise: (∑ m, log (q m v)) / M ≤ log (qBar v) by concavity of log (log x ≤ x - 1)
  have hpt : ∀ v : V, (∑ m : Fin M, Real.log (q m v)) / (M : ℝ) ≤ Real.log (qBar v) := by
    intro v
    have hqb_pos : 0 < qBar v := by
      dsimp only [qBar]
      refine div_pos ?_ hMpos
      exact Finset.sum_pos (fun m _ => hq m v) ⟨⟨0, hM⟩, Finset.mem_univ _⟩
    have hstep : ∑ m : Fin M, Real.log (q m v / qBar v) ≤ ∑ m : Fin M, (q m v / qBar v - 1) :=
      Finset.sum_le_sum fun m _ => Real.log_le_sub_one_of_pos (div_pos (hq m v) hqb_pos)
    have hrhs : ∑ m : Fin M, (q m v / qBar v - 1) = 0 := by
      rw [Finset.sum_sub_distrib, ← Finset.sum_div, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
      dsimp only [qBar]
      field_simp [hMne, hqb_pos.ne']
      have hsum_pos : 0 < ∑ m : Fin M, q m v := Finset.sum_pos (fun m _ => hq m v) ⟨⟨0, hM⟩, Finset.mem_univ _⟩
      field_simp [hsum_pos.ne']
      ring
    have hlhs : ∑ m : Fin M, Real.log (q m v / qBar v) =
        (∑ m : Fin M, Real.log (q m v)) - (M : ℝ) * Real.log (qBar v) := by
      have heq : ∀ m : Fin M, Real.log (q m v / qBar v) = Real.log (q m v) - Real.log (qBar v) :=
        fun m => Real.log_div (hq m v).ne' hqb_pos.ne'
      simp_rw [heq, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hlhs, hrhs] at hstep
    rw [div_le_iff₀ hMpos]
    linarith
  have hrew :
      (∑ m : Fin M, ∑ v : V, p v * (Real.log (p v) - Real.log (q m v))) / (M : ℝ) =
        ∑ v : V, p v * (Real.log (p v) - (∑ m : Fin M, Real.log (q m v)) / (M : ℝ)) := by
    rw [Finset.sum_comm, Finset.sum_div]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hMne]
  rw [hrew]
  refine Finset.sum_le_sum fun v _ => ?_
  have hv := hpt v
  have hpv := hp v
  nlinarith

end STCQuant.F2BP.SubBitRateDistortion
