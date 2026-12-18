import STCQuant.WaterFill
import STCQuant.Allocation.UniversalDynamic
import Mathlib

/-! # Exact Closed-Form Pareto Configuration Solver

Derives the exact Pareto-optimal quantization configuration directly from
architectural invariants, self-bootstrapped routing frequencies `p_self`,
exact lossless BF16 packing rate `R_exact`, and target byte budget `B`,
eliminating brute-force grid search across thousands of quantization trials.

1. **Routing-Weighted `p_self` Closed Form**
   (`pself_routed_kkt_optimal`, `pself_strictly_beats_uniform_when_skewed`):
   Under shrinkage exponent `α > 0`, allocating routed expert rates by
   `r*(L, e) = R_bar + (α / 2) * log_2(p_self(L, e) / GM(p_self))` achieves
   the exact global minimum distortion `(N * GM(p^α)) * c * 4^(-R_bar)` and
   strictly beats uniform allocation whenever any two experts differ in
   routing frequency.

2. **Exact-Prefix Hybrid Cutoff & Tail-Starvation Law**
   (`hybrid_tail_rate_strictly_decreasing`, `hybrid_beats_lossy_iff`):
   Keeping `K` early layers at exact lossless BF16 rate `R_exact > R_bar`
   consumes `K * R_exact` layer-rate units and leaves exact tail mean rate
   `R_tail(K) = (L * R_bar - K * R_exact) / (L - K)`. Whenever `R_exact > R_bar`,
   `R_tail(K)` is strictly decreasing in `K` (explaining why oversized exact
   prefixes starve the tail). An exact-prefix hybrid strictly beats pure lossy
   coding iff its butterfly-floor reduction strictly exceeds the tail-starvation
   distortion cost.

3. **Codebook Shaping Separation (Trellis vs 1D Scalar Grid)**
   (`codebook_shaping_strict_dominance`, `codebook_shaping_rate_savings`):
   Any codec with rate-distortion factor `c_1 < c_2` (e.g., rotated `F2BP-{1,2}`
   trellis vs a 1D scalar product grid such as RTN/GSQ) strictly dominates at
   every bit budget by factor `c_1 / c_2 < 1`, saving exactly
   `(1/2) * log_2(c_2 / c_1)` bits/weight at matched distortion.
-/

namespace STCQuant.Allocation.ParetoSolver

open Finset
open scoped BigOperators
open STCQuant.WaterFill

/-! ## 1. Self-Bootstrapped `p_self` Closed-Form Routed Allocation -/

/-- Shrinkage-weighted routing sensitivity `w i = (p i) ^ α`. -/
noncomputable def routingWeight {ι : Type*} (p : ι → ℝ) (α : ℝ) (i : ι) : ℝ :=
  (p i) ^ α

/-- Closed-form `p_self` KKT rate:
`r*(i) = R_bar + log(p_i^α / GM(p^α)) / log 4`. -/
noncomputable def pselfRate {ι : Type*} [Fintype ι] (p : ι → ℝ) (α R_bar : ℝ) (i : ι) : ℝ :=
  R_bar + Real.log (routingWeight p α i / GM (routingWeight p α)) / Real.log 4

private lemma routingWeight_pos {ι : Type*} (p : ι → ℝ) (α : ℝ)
    (hp : ∀ i, 0 < p i) (i : ι) : 0 < routingWeight p α i :=
  Real.rpow_pos_of_pos (hp i) α

/-- **Closed-Form `p_self` Rate Gap**:
`r*(i) - r*(j) = (α / 2) * log_2(p i / p j)`. -/
theorem pself_rate_gap {ι : Type*} [Fintype ι] (p : ι → ℝ) (α R_bar : ℝ) (i j : ι)
    (hp : ∀ u, 0 < p u) :
    pselfRate p α R_bar i - pselfRate p α R_bar j =
      (α / 2) * Real.logb 2 (p i / p j) := by
  have hw := routingWeight_pos p α hp
  have hG : 0 < GM (routingWeight p α) := GM_pos _ hw
  have hlog4 : Real.log 4 = 2 * Real.log 2 := by
    have h4 : (4 : ℝ) = (2 : ℝ) ^ (2 : ℕ) := by norm_num
    rw [h4, Real.log_pow]
    ring
  have hlog2 : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num : (1 : ℝ) < 2)).ne'
  unfold pselfRate Real.logb
  rw [show (R_bar + Real.log (routingWeight p α i / GM (routingWeight p α)) / Real.log 4) -
        (R_bar + Real.log (routingWeight p α j / GM (routingWeight p α)) / Real.log 4) =
      (Real.log (routingWeight p α i / GM (routingWeight p α)) -
        Real.log (routingWeight p α j / GM (routingWeight p α))) / Real.log 4 by ring]
  rw [Real.log_div (hw i).ne' hG.ne', Real.log_div (hw j).ne' hG.ne']
  unfold routingWeight
  rw [Real.log_rpow (hp i), Real.log_rpow (hp j), Real.log_div (hp i).ne' (hp j).ne', hlog4]
  field_simp [hlog2]
  ring

/-- **Exact `p_self` Global Optimality**:
for any routing distribution `p > 0`, shrinkage `α`, codec factor `c > 0`, and
mean rate `R_bar`, `pselfRate` meets the exact rate budget and achieves the
global minimum routing-weighted distortion across all rate assignments. -/
theorem pself_routed_kkt_optimal {ι : Type*} [Fintype ι] [Nonempty ι]
    (p : ι → ℝ) (α c R_bar : ℝ) (hp : ∀ i, 0 < p i) (hc : 0 < c) :
    (∑ i : ι, pselfRate p α R_bar i = (Fintype.card ι : ℝ) * R_bar) ∧
    (∀ r : ι → ℝ, ∑ i : ι, r i ≤ (Fintype.card ι : ℝ) * R_bar →
      ∑ i : ι, routingWeight p α i * c * (4 : ℝ) ^ (-pselfRate p α R_bar i) ≤
        ∑ i : ι, routingWeight p α i * c * (4 : ℝ) ^ (-r i)) := by
  have hw := routingWeight_pos p α hp
  obtain ⟨hbud, hatt⟩ := waterfill_attains (routingWeight p α) R_bar hw
  refine ⟨hbud, ?_⟩
  intro r hr
  have hlb := waterfill_le (routingWeight p α) r R_bar hw hr
  have h1 : ∑ i : ι, routingWeight p α i * c * (4 : ℝ) ^ (-pselfRate p α R_bar i) =
      c * ∑ i : ι, routingWeight p α i * (4 : ℝ) ^ (-pselfRate p α R_bar i) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  have h2 : ∑ i : ι, routingWeight p α i * c * (4 : ℝ) ^ (-r i) =
      c * ∑ i : ι, routingWeight p α i * (4 : ℝ) ^ (-r i) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [h1, h2]
  unfold pselfRate
  rw [hatt]
  exact mul_le_mul_of_nonneg_left hlb hc.le

/-- **Strict Gain Over Uniform Under Skewed Routing**:
whenever `α > 0` and any two experts `i, j` have different routing frequencies
`p i ≠ p j`, `pselfRate` achieves strictly lower distortion than uniform rate
`R_bar` at the exact same byte budget. -/
theorem pself_strictly_beats_uniform_when_skewed {ι : Type*} [Fintype ι] [Nonempty ι]
    (p : ι → ℝ) (α c R_bar : ℝ) (i j : ι)
    (hp : ∀ u, 0 < p u) (hα : 0 < α) (hc : 0 < c) (hne : p i ≠ p j) :
    ∑ u : ι, routingWeight p α u * c * (4 : ℝ) ^ (-pselfRate p α R_bar u) <
      ∑ u : ι, routingWeight p α u * c * (4 : ℝ) ^ (-R_bar) := by
  have hw_ne : routingWeight p α i ≠ routingWeight p α j := by
    intro heq
    apply hne
    unfold routingWeight at heq
    have h1 := congrArg (fun x => x ^ (1 / α)) heq
    rw [← Real.rpow_mul (hp i).le, ← Real.rpow_mul (hp j).le,
        mul_one_div_cancel hα.ne', Real.rpow_one, Real.rpow_one] at h1
    exact h1
  have h1 := STCQuant.Allocation.UniversalDynamic.heterogeneous_strictly_beats_uniform
    (fun _ => (1 : ℝ)) (routingWeight p α) (fun _ => c) R_bar i j
    (fun _ => zero_lt_one) (routingWeight_pos p α hp) (fun _ => hc)
    (by
      unfold STCQuant.Allocation.UniversalDynamic.energyDensity
      intro heq
      have h2 : routingWeight p α i * c = routingWeight p α j * c := by simpa using heq
      exact hw_ne (mul_right_cancel₀ hc.ne' h2))
  -- Identify kktRate with pselfRate when N ≡ 1 and c ≡ const
  have hrate_eq : ∀ u : ι,
      STCQuant.Allocation.UniversalDynamic.kktRate (fun _ => (1 : ℝ)) (routingWeight p α) (fun _ => c) R_bar u =
      pselfRate p α R_bar u := by
    intro u
    have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    have hsum1 : (∑ _v : ι, (1 : ℝ)) = (Fintype.card ι : ℝ) := by simp
    have hG_eq : STCQuant.Allocation.UniversalDynamic.weightedDensityGM
        (fun _ => (1 : ℝ)) (routingWeight p α) (fun _ => c) =
        c * GM (routingWeight p α) := by
      unfold STCQuant.Allocation.UniversalDynamic.weightedDensityGM
        STCQuant.Allocation.UniversalDynamic.paramShare
        STCQuant.Allocation.UniversalDynamic.energyDensity GM
      simp only [div_one, hsum1]
      have hmul : ∀ v : ι, (routingWeight p α v * c) ^ (1 / (Fintype.card ι : ℝ)) =
          c ^ (1 / (Fintype.card ι : ℝ)) * (routingWeight p α v) ^ (1 / (Fintype.card ι : ℝ)) := by
        intro v
        rw [mul_comm, Real.mul_rpow hc.le (routingWeight_pos p α hp v).le]
      simp_rw [hmul, Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ]
      rw [← Real.rpow_natCast, ← Real.rpow_mul hc.le]
      have hinv : (1 / (Fintype.card ι : ℝ)) * (Fintype.card ι : ℝ) = 1 := by field_simp [hn]
      rw [hinv, Real.rpow_one]
    unfold STCQuant.Allocation.UniversalDynamic.kktRate pselfRate
    rw [hG_eq]
    unfold STCQuant.Allocation.UniversalDynamic.energyDensity
    have hdiv : routingWeight p α u * c / 1 / (c * GM (routingWeight p α)) =
        routingWeight p α u / GM (routingWeight p α) := by
      have hGpos : GM (routingWeight p α) ≠ 0 := (GM_pos _ (routingWeight_pos p α hp)).ne'
      field_simp [hc.ne', hGpos]
    rw [hdiv]
  simpa [hrate_eq] using h1

/-! ## 2. Exact-Prefix Hybrid Cutoff & Tail-Starvation Law -/

/-- Exact mean rate remaining for the `L - K` lossy tail layers when `K` early
layers are stored losslessly at rate `R_exact` within total layer-rate budget
`L * R_bar`. -/
noncomputable def hybridTailRate (L K R_bar R_exact : ℝ) : ℝ :=
  (L * R_bar - K * R_exact) / (L - K)

/-- **Exact Budget Conservation for Exact-Prefix Hybrid**:
`K * R_exact + (L - K) * hybridTailRate L K R_bar R_exact = L * R_bar`. -/
theorem hybrid_budget_exact (L K R_bar R_exact : ℝ) (hLK : K < L) :
    K * R_exact + (L - K) * hybridTailRate L K R_bar R_exact = L * R_bar := by
  unfold hybridTailRate
  have hne : L - K ≠ 0 := sub_ne_zero.mpr hLK.ne'
  field_simp [hne]
  ring

/-- **Tail-Starvation Monotonicity**:
whenever `R_exact > R_bar`, increasing the exact prefix from `K_1` to `K_2`
(`K_1 < K_2 < L`) strictly decreases the available tail rate `R_tail(K)`. -/
theorem hybrid_tail_rate_strictly_decreasing (L K1 K2 R_bar R_exact : ℝ)
    (hL : 0 < L) (hK12 : K1 < K2) (hK2L : K2 < L) (hR : R_bar < R_exact) :
    hybridTailRate L K2 R_bar R_exact < hybridTailRate L K1 R_bar R_exact := by
  unfold hybridTailRate
  have h1 : 0 < L - K1 := by linarith
  have h2 : 0 < L - K2 := by linarith
  rw [div_lt_div_iff₀ h2 h1]
  have hdiff : (L * R_bar - K1 * R_exact) * (L - K2) - (L * R_bar - K2 * R_exact) * (L - K1) =
      L * (K2 - K1) * (R_exact - R_bar) := by ring
  have hpos : 0 < L * (K2 - K1) * (R_exact - R_bar) :=
    mul_pos (mul_pos hL (by linarith)) (by linarith)
  linarith

/-- **Exact Regime-Switching Criterion (Pure Lossy vs Exact-Prefix Hybrid)**:
let `D_lossy = F_0 + L * D_tail(R_bar)` be pure lossy total distortion (butterfly
floor `F_0` plus `L` lossy layers) and `D_hybrid(K) = F_K + (L - K) * D_tail(R_tail(K))`
be the exact-prefix hybrid distortion. Then the hybrid strictly dominates pure
lossy coding if and only if the butterfly-floor reduction `F_0 - F_K` strictly
exceeds the tail-starvation cost `(L - K) * D_tail(R_tail(K)) - L * D_tail(R_bar)`. -/
theorem hybrid_beats_lossy_iff (F0 FK L K D_bar D_tail : ℝ) :
    FK + (L - K) * D_tail < F0 + L * D_bar ↔
      (L - K) * D_tail - L * D_bar < F0 - FK := by
  constructor <;> intro h <;> linarith

/-! ## 3. Codebook Shaping Separation (Trellis vs 1D Scalar Grid) -/

/-- **Strict Codebook Shaping Dominance**:
for any positive sensitivity weights `w i > 0`, any bit budget `R_bar`, and any
two codecs with rate-distortion factors `0 < c_trellis < c_scalar`, the optimal
trellis allocation strictly beats every feasible allocation of the scalar-grid
codec at the same bit budget. -/
theorem codebook_shaping_strict_dominance {ι : Type*} [Fintype ι] [Nonempty ι]
    (w r_scalar : ι → ℝ) (c_trellis c_scalar R_bar : ℝ)
    (hw : ∀ i, 0 < w i) (hct : 0 < c_trellis) (hgap : c_trellis < c_scalar)
    (hbud : ∑ i : ι, r_scalar i ≤ (Fintype.card ι : ℝ) * R_bar) :
    (Fintype.card ι : ℝ) * GM w * c_trellis * (4 : ℝ) ^ (-R_bar) <
      ∑ i : ι, w i * c_scalar * (4 : ℝ) ^ (-r_scalar i) := by
  have hcs : 0 < c_scalar := lt_trans hct hgap
  have hlb := waterfill_le w r_scalar R_bar hw hbud
  have hcard_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := by
    exact_mod_cast (Fintype.card_pos : 0 < Fintype.card ι)
  have hG_pos : 0 < GM w := GM_pos w hw
  have h4_pos : (0 : ℝ) < (4 : ℝ) ^ (-R_bar) := by positivity
  have hstrict : (Fintype.card ι : ℝ) * GM w * c_trellis * (4 : ℝ) ^ (-R_bar) <
      c_scalar * ((Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-R_bar)) := by
    have hbase : 0 < (Fintype.card ι : ℝ) * GM w * (4 : ℝ) ^ (-R_bar) :=
      mul_pos (mul_pos hcard_pos hG_pos) h4_pos
    nlinarith
  have hrew : ∑ i : ι, w i * c_scalar * (4 : ℝ) ^ (-r_scalar i) =
      c_scalar * ∑ i : ι, w i * (4 : ℝ) ^ (-r_scalar i) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [hrew]
  exact lt_of_lt_of_le hstrict (mul_le_mul_of_nonneg_left hlb hcs.le)

/-- **Exact Rate Savings From Shaping Gain**:
matching distortion `c_trellis * 4^(-R_trellis) = c_scalar * 4^(-R_scalar)`
saves exactly `R_scalar - R_trellis = (1/2) * log_2(c_scalar / c_trellis)` bits
per weight. -/
theorem codebook_shaping_rate_savings (c_trellis c_scalar R_trellis R_scalar : ℝ)
    (hct : 0 < c_trellis) (hcs : 0 < c_scalar)
    (heq : c_trellis * (4 : ℝ) ^ (-R_trellis) = c_scalar * (4 : ℝ) ^ (-R_scalar)) :
    R_scalar - R_trellis = (1 / 2 : ℝ) * Real.logb 2 (c_scalar / c_trellis) := by
  have hlog4 : Real.log 4 = 2 * Real.log 2 := by
    have h4 : (4 : ℝ) = (2 : ℝ) ^ (2 : ℕ) := by norm_num
    rw [h4, Real.log_pow]
    ring
  have hlog2 : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num : (1 : ℝ) < 2)).ne'
  have h1 := congrArg Real.log heq
  rw [Real.log_mul hct.ne' (by positivity), Real.log_mul hcs.ne' (by positivity),
      Real.log_rpow (by norm_num : (0 : ℝ) < 4), Real.log_rpow (by norm_num : (0 : ℝ) < 4)] at h1
  unfold Real.logb
  rw [hlog4] at h1
  rw [Real.log_div hcs.ne' hct.ne']
  have h2 : (R_scalar - R_trellis) * (2 * Real.log 2) = Real.log c_scalar - Real.log c_trellis := by
    linarith
  field_simp [hlog2]
  linarith


/-! ## 4. Floor-Saturated Component Skipping & Box-Cap Suboptimality -/

section FloorAndBox

/-- **Floor-Saturated Rate Lies Strictly Above the Lower Convex Hull**:
for a component with additive discrete-selector floor `F > 0` (`D(R) = F + c * 4^(-R)`
for `R < R_exact` and `D(R_exact) = 0`), any intermediate lossy rate `R ∈ (R0, R_exact)`
whose marginal distortion drop per bit is strictly below the secant slope from `R0` to
`R_exact` lies strictly above the convex hull segment connecting `(R0, D(R0))` and
`(R_exact, 0)`. -/
theorem floor_saturated_above_hull (F c R0 R R_exact : ℝ)
    (hR0 : R0 < R) (hRex : R < R_exact)
    (hslope : (c * (4 : ℝ) ^ (-R0) - c * (4 : ℝ) ^ (-R)) / (R - R0) <
              (F + c * (4 : ℝ) ^ (-R0)) / (R_exact - R0)) :
    (1 - (R - R0) / (R_exact - R0)) * (F + c * (4 : ℝ) ^ (-R0)) <
      F + c * (4 : ℝ) ^ (-R) := by
  have h1 : 0 < R - R0 := by linarith
  have h2 : 0 < R_exact - R0 := by linarith
  have hmul : c * (4 : ℝ) ^ (-R0) - c * (4 : ℝ) ^ (-R) <
      ((R - R0) / (R_exact - R0)) * (F + c * (4 : ℝ) ^ (-R0)) := by
    have hlt := (div_lt_iff₀ h1).mp hslope
    calc c * (4 : ℝ) ^ (-R0) - c * (4 : ℝ) ^ (-R)
        < (F + c * (4 : ℝ) ^ (-R0)) / (R_exact - R0) * (R - R0) := hlt
      _ = ((R - R0) / (R_exact - R0)) * (F + c * (4 : ℝ) ^ (-R0)) := by ring
  linarith

/-- **Floor-Saturated Intermediate Rates Are Never Lagrangian-Optimal**:
under the same slope condition, for EVERY Lagrange multiplier `λ : ℝ` (hence at every
target byte budget), either the lower rate `R0` or the exact lossless rate `R_exact`
strictly beats the intermediate rate `R` in the Lagrangian objective `D(r) + λ * r`.
This proves that once a floor-limited component (such as Layer-1 Engram at `E3`) saturates
its discrete routing floor, any Pareto-optimal schedule skips `E4, E5, E6` and jumps
directly to `R_exact`. -/
theorem floor_saturated_never_lagrangian_optimal (F c R0 R R_exact lam : ℝ)
    (hR0 : R0 < R) (hRex : R < R_exact)
    (hslope : (c * (4 : ℝ) ^ (-R0) - c * (4 : ℝ) ^ (-R)) / (R - R0) <
              (F + c * (4 : ℝ) ^ (-R0)) / (R_exact - R0)) :
    min ((F + c * (4 : ℝ) ^ (-R0)) + lam * R0) (0 + lam * R_exact) <
      (F + c * (4 : ℝ) ^ (-R)) + lam * R := by
  have h_hull := floor_saturated_above_hull F c R0 R R_exact hR0 hRex hslope
  set θ : ℝ := (R - R0) / (R_exact - R0)
  have hden : 0 < R_exact - R0 := by linarith
  have hθ0 : 0 < θ := div_pos (by linarith) hden
  have hθ1 : θ < 1 := (div_lt_one hden).mpr (by linarith)
  have hR_comb : (1 - θ) * R0 + θ * R_exact = R := by
    dsimp [θ]
    field_simp [hden.ne']
    ring
  have hcomb : (1 - θ) * ((F + c * (4 : ℝ) ^ (-R0)) + lam * R0) +
      θ * (0 + lam * R_exact) < (F + c * (4 : ℝ) ^ (-R)) + lam * R := by
    calc (1 - θ) * ((F + c * (4 : ℝ) ^ (-R0)) + lam * R0) + θ * (0 + lam * R_exact)
        = (1 - θ) * (F + c * (4 : ℝ) ^ (-R0)) + lam * ((1 - θ) * R0 + θ * R_exact) := by ring
      _ = (1 - θ) * (F + c * (4 : ℝ) ^ (-R0)) + lam * R := by rw [hR_comb]
      _ < (F + c * (4 : ℝ) ^ (-R)) + lam * R := by linarith
  by_contra hge
  push Not at hge
  have hA : (F + c * (4 : ℝ) ^ (-R)) + lam * R ≤ (F + c * (4 : ℝ) ^ (-R0)) + lam * R0 :=
    le_trans hge (min_le_left _ _)
  have hB : (F + c * (4 : ℝ) ^ (-R)) + lam * R ≤ 0 + lam * R_exact :=
    le_trans hge (min_le_right _ _)
  have hge_comb : (F + c * (4 : ℝ) ^ (-R)) + lam * R ≤
      (1 - θ) * ((F + c * (4 : ℝ) ^ (-R0)) + lam * R0) + θ * (0 + lam * R_exact) := by
    nlinarith
  linarith

/-- **Binding Box Cap Strictly Suboptimal for `p_self` Water-Filling**:
if a feasible allocation `r` is box-capped by `∀ i, r i ≤ R_max` and the unconstrained
KKT rate `pselfRate p α R_bar i0` strictly exceeds `R_max` for at least one expert `i0`,
then the box-capped allocation incurs strictly higher distortion than the uncapped KKT
allocation at the exact same byte budget. -/
theorem box_cap_strictly_suboptimal {ι : Type*} [Fintype ι] [Nonempty ι]
    (p r : ι → ℝ) (α c R_bar R_max : ℝ) (i0 : ι)
    (hp : ∀ i, 0 < p i) (hc : 0 < c)
    (hbud : ∑ i : ι, r i ≤ (Fintype.card ι : ℝ) * R_bar)
    (hcap : ∀ i, r i ≤ R_max)
    (hbind : R_max < pselfRate p α R_bar i0) :
    ∑ i : ι, routingWeight p α i * c * (4 : ℝ) ^ (-pselfRate p α R_bar i) <
      ∑ i : ι, routingWeight p α i * c * (4 : ℝ) ^ (-r i) := by
  have hw : ∀ i, 0 < routingWeight p α i := fun i => Real.rpow_pos_of_pos (hp i) α
  have hGpos : 0 < GM (routingWeight p α) := GM_pos _ hw
  have hlog4_pos : 0 < Real.log 4 := Real.log_pos (by norm_num : (1 : ℝ) < 4)
  have h4pos : (0 : ℝ) < 4 := by norm_num
  -- Unconstrained KKT equalizes every term to c * GM(w) * 4^(-R_bar)
  have hterm_eq : ∀ i : ι,
      routingWeight p α i * (4 : ℝ) ^ (-pselfRate p α R_bar i) =
        GM (routingWeight p α) * (4 : ℝ) ^ (-R_bar) := by
    intro i
    unfold pselfRate
    rw [neg_add, Real.rpow_add h4pos]
    have hpow : (4 : ℝ) ^ (-(Real.log (routingWeight p α i / GM (routingWeight p α)) / Real.log 4)) =
        GM (routingWeight p α) / routingWeight p α i := by
      rw [Real.rpow_def_of_pos h4pos]
      have hsimp : Real.log 4 * -(Real.log (routingWeight p α i / GM (routingWeight p α)) / Real.log 4) =
          Real.log (GM (routingWeight p α) / routingWeight p α i) := by
        rw [Real.log_div (hw i).ne' hGpos.ne', Real.log_div hGpos.ne' (hw i).ne']
        field_simp [hlog4_pos.ne']
        ring
      rw [hsimp, Real.exp_log (div_pos hGpos (hw i))]
    rw [hpow]
    have hwi : routingWeight p α i ≠ 0 := (hw i).ne'
    field_simp [hwi]
  have hterm_r : ∀ i : ι,
      routingWeight p α i * (4 : ℝ) ^ (-r i) =
        (GM (routingWeight p α) * (4 : ℝ) ^ (-R_bar)) *
          Real.exp ((pselfRate p α R_bar i - r i) * Real.log 4) := by
    intro i
    have hsplit : -r i = -pselfRate p α R_bar i + (pselfRate p α R_bar i - r i) := by ring
    have hexp : (4 : ℝ) ^ (pselfRate p α R_bar i - r i) =
        Real.exp ((pselfRate p α R_bar i - r i) * Real.log 4) := by
      rw [Real.rpow_def_of_pos h4pos, mul_comm]
    rw [hsplit, Real.rpow_add h4pos, ← mul_assoc, hterm_eq i, hexp]
  -- Sum strict inequality via exp(x) ≥ x + 1 with strictness at i0
  have hsum_strict :
      ∑ i : ι, ((pselfRate p α R_bar i - r i) * Real.log 4 + 1) <
        ∑ i : ι, Real.exp ((pselfRate p α R_bar i - r i) * Real.log 4) := by
    refine Finset.sum_lt_sum (fun i _ => Real.add_one_le_exp _) ⟨i0, Finset.mem_univ i0, ?_⟩
    have hdiff_pos : 0 < pselfRate p α R_bar i0 - r i0 := by linarith [hcap i0]
    exact Real.add_one_lt_exp (mul_pos hdiff_pos hlog4_pos).ne'
  obtain ⟨hbud_star, _⟩ := waterfill_attains (routingWeight p α) R_bar hw
  have hsum_ge_card : (Fintype.card ι : ℝ) ≤
      ∑ i : ι, ((pselfRate p α R_bar i - r i) * Real.log 4 + 1) := by
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one,
        ← Finset.sum_mul, Finset.sum_sub_distrib]
    have hstar : ∑ i : ι, pselfRate p α R_bar i = (Fintype.card ι : ℝ) * R_bar := hbud_star
    have hdiff_nn : 0 ≤ ∑ i : ι, pselfRate p α R_bar i - ∑ i : ι, r i := by linarith
    have hmul_nn : 0 ≤ (∑ i : ι, pselfRate p α R_bar i - ∑ i : ι, r i) * Real.log 4 :=
      mul_nonneg hdiff_nn hlog4_pos.le
    linarith
  have hcard_lt : (Fintype.card ι : ℝ) <
      ∑ i : ι, Real.exp ((pselfRate p α R_bar i - r i) * Real.log 4) :=
    lt_of_le_of_lt hsum_ge_card hsum_strict
  have hbase_pos : 0 < c * (GM (routingWeight p α) * (4 : ℝ) ^ (-R_bar)) := by
    have : (0 : ℝ) < (4 : ℝ) ^ (-R_bar) := by positivity
    positivity
  have hL : ∑ i : ι, routingWeight p α i * c * (4 : ℝ) ^ (-pselfRate p α R_bar i) =
      c * (GM (routingWeight p α) * (4 : ℝ) ^ (-R_bar)) * (Fintype.card ι : ℝ) := by
    have hrew : ∀ i : ι, routingWeight p α i * c * (4 : ℝ) ^ (-pselfRate p α R_bar i) =
        c * (GM (routingWeight p α) * (4 : ℝ) ^ (-R_bar)) := by
      intro i
      calc routingWeight p α i * c * (4 : ℝ) ^ (-pselfRate p α R_bar i)
          = c * (routingWeight p α i * (4 : ℝ) ^ (-pselfRate p α R_bar i)) := by ring
        _ = c * (GM (routingWeight p α) * (4 : ℝ) ^ (-R_bar)) := by rw [hterm_eq i]
    simp_rw [hrew, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    ring
  have hR : ∑ i : ι, routingWeight p α i * c * (4 : ℝ) ^ (-r i) =
      c * (GM (routingWeight p α) * (4 : ℝ) ^ (-R_bar)) *
        ∑ i : ι, Real.exp ((pselfRate p α R_bar i - r i) * Real.log 4) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    calc routingWeight p α i * c * (4 : ℝ) ^ (-r i)
        = c * (routingWeight p α i * (4 : ℝ) ^ (-r i)) := by ring
      _ = c * ((GM (routingWeight p α) * (4 : ℝ) ^ (-R_bar)) *
            Real.exp ((pselfRate p α R_bar i - r i) * Real.log 4)) := by rw [hterm_r i]
      _ = c * (GM (routingWeight p α) * (4 : ℝ) ^ (-R_bar)) *
            Real.exp ((pselfRate p α R_bar i - r i) * Real.log 4) := by ring
  rw [hL, hR]
  exact mul_lt_mul_of_pos_left hcard_lt hbase_pos

end FloorAndBox

end STCQuant.Allocation.ParetoSolver
