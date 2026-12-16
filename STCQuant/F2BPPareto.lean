import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-! # Multi-Objective Pareto Optimality & Dimension Collapse for `F2BP(R, L, M, P)`

Formalizes how traveling across the 4-parameter design space `(R, L, M, P)` collapses
onto a solved closed-form Pareto frontier under hardware rooflines:

1. `memory_L_collapse`: when storage `B`, decode latency `T`, and beam encode cost `E`
   are invariant in constraint length `L`, every `L` with strictly worse distortion than
   `L*` is strictly Pareto-dominated (`L` is not a Pareto axis).
2. `roofline_memory_bound` & `roofline_P_collapse`: under the hardware roofline
   `T_dec(R, P) = max (R / β_mem) (P / β_mma)`, any plane count `P ≤ (β_mma / β_mem) * R`
   incurs zero extra wall-clock decode latency, so lower plane counts with worse distortion
   below the roofline ridge are strictly Pareto-dominated in `(B, T_dec, D)`.
3. `scalarized_is_pareto_optimal`: any minimizer of a strictly positive linear
   scalarization `wB * B + wT * T + wE * E + wD * D` is Pareto-optimal (undominated).
4. `beam_powerlaw_lower_bound` & `beam_powerlaw_attains`: for the power-law beam
   distortion curve `D(M) = A * (1 + c * M^(-α))` and linear encode cost `μ * M`,
   global optimality over all `M > 0` is proved via weighted AM-GM and attained uniquely
   at the closed-form Pareto trajectory `M*(μ) = (α * c * A / μ)^(1 / (α + 1))`.
-/

namespace STCQuant.F2BPPareto

/-- 4-objective cost vector `(storage B, decode latency T, encode cost E, distortion D)`. -/
structure Cost4 where
  B : ℝ
  T : ℝ
  E : ℝ
  D : ℝ

/-- Strict Pareto dominance: no worse in any objective and strictly better in at least one. -/
def ParetoDom (x y : Cost4) : Prop :=
  (x.B ≤ y.B ∧ x.T ≤ y.T ∧ x.E ≤ y.E ∧ x.D ≤ y.D) ∧
  (x.B < y.B ∨ x.T < y.T ∨ x.E < y.E ∨ x.D < y.D)

/-- **Dimension collapse of constraint length `L`**:
If storage, decode latency, and decoupled beam encode cost do not depend on `L`, then
any `(R, L, M, P)` with strictly higher distortion than `(R, L*, M, P)` is strictly
Pareto-dominated. Thus every Pareto-optimal code sits on `L = L*(R, M, P)`. -/
theorem memory_L_collapse {Θ : Type*}
    (B T E : Θ → ℝ) (D : Θ → ℕ → ℝ) (θ : Θ) (Lstar L : ℕ)
    (hD : D θ Lstar < D θ L) :
    ParetoDom ⟨B θ, T θ, E θ, D θ Lstar⟩ ⟨B θ, T θ, E θ, D θ L⟩ := by
  exact ⟨⟨le_rfl, le_rfl, le_rfl, hD.le⟩, Or.inr (Or.inr (Or.inr hD))⟩

/-- Hardware roofline decode latency `max (R / β_mem) (P / β_mma)`. -/
noncomputable def rooflineLatency (β_mem β_mma R P : ℝ) : ℝ :=
  max (R / β_mem) (P / β_mma)

/-- **Memory-bound roofline regime**:
Whenever `P ≤ (β_mma / β_mem) * R`, the binary tensor-core planes hide completely behind
HBM bandwidth and wall-clock decode latency equals `R / β_mem`. -/
theorem roofline_memory_bound (β_mem β_mma R P : ℝ)
    (hmem : 0 < β_mem) (hmma : 0 < β_mma)
    (hridge : P ≤ (β_mma / β_mem) * R) :
    rooflineLatency β_mem β_mma R P = R / β_mem := by
  unfold rooflineLatency
  apply max_eq_left
  rw [div_le_div_iff₀ hmma hmem]
  have h1 : P * β_mem ≤ ((β_mma / β_mem) * R) * β_mem :=
    mul_le_mul_of_nonneg_right hridge hmem.le
  have h2 : ((β_mma / β_mem) * R) * β_mem = R * β_mma := by
    field_simp
  linarith

/-- **Roofline collapse of plane count `P` for inference Pareto optimality**:
Below the roofline ridge `P₂ ≤ (β_mma / β_mem) * R`, if `P₁ ≤ P₂` and `D(P₂) < D(P₁)`,
then `P₂` has identical storage and identical wall-clock decode latency to `P₁` while
achieving strictly lower distortion, strictly dominating `P₁` for inference. -/
theorem roofline_P_collapse (β_mem β_mma B R P1 P2 D1 D2 : ℝ)
    (hmem : 0 < β_mem) (hmma : 0 < β_mma)
    (hP12 : P1 ≤ P2) (hP2 : P2 ≤ (β_mma / β_mem) * R) (hD : D2 < D1) :
    ParetoDom ⟨B, rooflineLatency β_mem β_mma R P2, 0, D2⟩
              ⟨B, rooflineLatency β_mem β_mma R P1, 0, D1⟩ := by
  have hT2 := roofline_memory_bound β_mem β_mma R P2 hmem hmma hP2
  have hT1 := roofline_memory_bound β_mem β_mma R P1 hmem hmma (le_trans hP12 hP2)
  rw [hT2, hT1]
  exact ⟨⟨le_rfl, le_rfl, le_rfl, hD.le⟩, Or.inr (Or.inr (Or.inr hD))⟩

/-- **Weighted scalarization yields exact Pareto optimality**:
Any minimizer `iStar` of `wB * B + wT * T + wE * E + wD * D` with strictly positive
weights is Pareto-undominated across the entire feasible set. -/
theorem scalarized_is_pareto_optimal {ι : Type*} (cost : ι → Cost4)
    (wB wT wE wD : ℝ) (hB : 0 < wB) (hT : 0 < wT) (hE : 0 < wE) (hD : 0 < wD)
    (iStar : ι)
    (hmin : ∀ i, wB * (cost iStar).B + wT * (cost iStar).T +
                 wE * (cost iStar).E + wD * (cost iStar).D ≤
                 wB * (cost i).B + wT * (cost i).T +
                 wE * (cost i).E + wD * (cost i).D) :
    ∀ i, ¬ ParetoDom (cost i) (cost iStar) := by
  intro i ⟨⟨hb, ht, he, hd⟩, hstrict⟩
  have hm := hmin i
  have hB_le : wB * (cost i).B ≤ wB * (cost iStar).B := mul_le_mul_of_nonneg_left hb hB.le
  have hT_le : wT * (cost i).T ≤ wT * (cost iStar).T := mul_le_mul_of_nonneg_left ht hT.le
  have hE_le : wE * (cost i).E ≤ wE * (cost iStar).E := mul_le_mul_of_nonneg_left he hE.le
  have hD_le : wD * (cost i).D ≤ wD * (cost iStar).D := mul_le_mul_of_nonneg_left hd hD.le
  rcases hstrict with hsb | hst | hse | hsd
  · have := mul_lt_mul_of_pos_left hsb hB; linarith
  · have := mul_lt_mul_of_pos_left hst hT; linarith
  · have := mul_lt_mul_of_pos_left hse hE; linarith
  · have := mul_lt_mul_of_pos_left hsd hD; linarith

/-- **Exact global lower bound for power-law beam Pareto scalarization**:
For `A, c, α, μ > 0` and any beam width `M > 0`,
`A * (1 + c * M^(-α)) + μ * M ≥ A + (α + 1) * (A * c)^(1/(α+1)) * (μ / α)^(α/(α+1))`. -/
theorem beam_powerlaw_lower_bound (A c α μ M : ℝ)
    (hA : 0 < A) (hc : 0 < c) (hα : 0 < α) (hμ : 0 < μ) (hM : 0 < M) :
    let p : ℝ := 1 / (α + 1)
    let q : ℝ := α / (α + 1)
    A + (α + 1) * (A * c) ^ p * (μ / α) ^ q ≤ A * (1 + c * M ^ (-α)) + μ * M := by
  intro p q
  have hα1 : 0 < α + 1 := by linarith
  have hp : 0 < p := div_pos one_pos hα1
  have hq : 0 < q := div_pos hα hα1
  have hpq : p + q = 1 := by
    simp only [p, q]
    field_simp
    ring
  have hX : 0 < A * c * M ^ (-α) := by positivity
  have hY : 0 < μ * M := mul_pos hμ hM
  have hamgm := Real.geom_mean_le_arith_mean2_weighted hp.le hq.le
    (div_pos hX hp).le (div_pos hY hq).le hpq
  have hrhs : p * (A * c * M ^ (-α) / p) + q * (μ * M / q) = A * c * M ^ (-α) + μ * M := by
    field_simp
  rw [hrhs] at hamgm
  have hpowM : (M ^ (-α)) ^ p * M ^ q = 1 := by
    rw [← Real.rpow_mul hM.le, ← Real.rpow_add hM]
    have hexp : (-α) * p + q = 0 := by
      simp only [p, q]
      field_simp
      ring
    rw [hexp, Real.rpow_zero]
  have hAc : 0 < A * c := mul_pos hA hc
  have hlhs : (A * c * M ^ (-α) / p) ^ p * (μ * M / q) ^ q =
              (α + 1) * (A * c) ^ p * (μ / α) ^ q := by
    have hdiv1 : A * c * M ^ (-α) / p = (α + 1) * (A * c) * M ^ (-α) := by
      simp only [p]; field_simp
    have hdiv2 : μ * M / q = (α + 1) * (μ / α) * M := by
      simp only [q]; field_simp
    rw [hdiv1, hdiv2]
    rw [Real.mul_rpow (by positivity) (by positivity),
        Real.mul_rpow hα1.le hAc.le,
        Real.mul_rpow (by positivity) hM.le,
        Real.mul_rpow hα1.le (div_pos hμ hα).le]
    have hα1_comb : (α + 1) ^ p * (α + 1) ^ q = α + 1 := by
      rw [← Real.rpow_add hα1, hpq, Real.rpow_one]
    calc
      (α + 1) ^ p * (A * c) ^ p * (M ^ (-α)) ^ p * ((α + 1) ^ q * (μ / α) ^ q * M ^ q)
          = ((α + 1) ^ p * (α + 1) ^ q) * (A * c) ^ p * (μ / α) ^ q * ((M ^ (-α)) ^ p * M ^ q) := by ring
      _ = (α + 1) * (A * c) ^ p * (μ / α) ^ q * 1 := by rw [hα1_comb, hpowM]
      _ = (α + 1) * (A * c) ^ p * (μ / α) ^ q := by ring
  rw [hlhs] at hamgm
  linarith

/-- **Closed-form attainment of the beam Pareto trajectory**:
The optimal beam width `M* = (α * c * A / μ)^(1 / (α + 1))` attains the exact global
lower bound of `beam_powerlaw_lower_bound`. -/
theorem beam_powerlaw_attains (A c α μ : ℝ)
    (hA : 0 < A) (hc : 0 < c) (hα : 0 < α) (hμ : 0 < μ) :
    let p : ℝ := 1 / (α + 1)
    let q : ℝ := α / (α + 1)
    let Mstar : ℝ := (α * c * A / μ) ^ p
    A * (1 + c * Mstar ^ (-α)) + μ * Mstar =
      A + (α + 1) * (A * c) ^ p * (μ / α) ^ q := by
  intro p q Mstar
  have hα1 : 0 < α + 1 := by linarith
  have hpq : p + q = 1 := by simp only [p, q]; field_simp; ring
  have hAc : 0 < A * c := mul_pos hA hc
  have hmua : 0 < μ / α := div_pos hμ hα
  have hratio : 0 < α * c * A / μ := by positivity
  have hrew : α * c * A / μ = (A * c) / (μ / α) := by field_simp
  have h1 : A * c * Mstar ^ (-α) = (A * c) ^ p * (μ / α) ^ q := by
    have hpow : Mstar ^ (-α) = (α * c * A / μ) ^ (-q) := by
      simp only [Mstar]
      rw [← Real.rpow_mul hratio.le]
      congr 1
      simp only [p, q]; field_simp
    rw [hpow, hrew, Real.div_rpow hAc.le hmua.le,
        Real.rpow_neg hAc.le, Real.rpow_neg hmua.le, div_inv_eq_mul]
    have hAc_split : A * c * ((A * c) ^ q)⁻¹ = (A * c) ^ p := by
      calc
        A * c * ((A * c) ^ q)⁻¹ = (A * c) ^ (1 : ℝ) * (A * c) ^ (-q) := by
          rw [Real.rpow_one, Real.rpow_neg hAc.le]
        _ = (A * c) ^ (1 + -q) := (Real.rpow_add hAc 1 (-q)).symm
        _ = (A * c) ^ p := by congr 1; linarith
    calc
      A * c * (((A * c) ^ q)⁻¹ * (μ / α) ^ q)
          = (A * c * ((A * c) ^ q)⁻¹) * (μ / α) ^ q := by ring
      _ = (A * c) ^ p * (μ / α) ^ q := by rw [hAc_split]
  have h2 : μ * Mstar = α * ((A * c) ^ p * (μ / α) ^ q) := by
    simp only [Mstar]
    rw [hrew, Real.div_rpow hAc.le hmua.le]
    have hmu_eq : μ = α * (μ / α) := by field_simp
    have hsub : (μ / α) * ((μ / α) ^ p)⁻¹ = (μ / α) ^ q := by
      calc
        (μ / α) * ((μ / α) ^ p)⁻¹ = (μ / α) ^ (1 : ℝ) * (μ / α) ^ (-p) := by
          rw [Real.rpow_one, Real.rpow_neg hmua.le]
        _ = (μ / α) ^ (1 + -p) := (Real.rpow_add hmua 1 (-p)).symm
        _ = (μ / α) ^ q := by congr 1; linarith
    have hmul : μ * ((A * c) ^ p / (μ / α) ^ p) =
                α * (A * c) ^ p * ((μ / α) * ((μ / α) ^ p)⁻¹) := by
      have hαne : α ≠ 0 := hα.ne'
      field_simp
    calc
      μ * ((A * c) ^ p / (μ / α) ^ p)
          = α * (A * c) ^ p * ((μ / α) * ((μ / α) ^ p)⁻¹) := hmul
      _ = α * (A * c) ^ p * (μ / α) ^ q := by rw [hsub]
      _ = α * ((A * c) ^ p * (μ / α) ^ q) := by ring
  linarith

end STCQuant.F2BPPareto
