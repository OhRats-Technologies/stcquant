import STCQuant.WaterFill

/-! Forward-only rate allocation.

The rollout recursion `E (t+1) = g t * E t + η t` unrolls into a linear form: the fresh
error of step `t` reaches the output multiplied by the product of the later gains. With
amplitude `η t = c t * 2^(-b t)`, the output error bound is a water-filling sum whose weights
are built from Lipschitz gains alone, so the optimal per-step bits need no backward pass. -/
namespace STCQuant.ForwardAllocation

open Finset Matrix

/-- The rollout error recursion. -/
def rollout (g η : ℕ → ℝ) (E₀ : ℝ) : ℕ → ℝ
  | 0 => E₀
  | t + 1 => g t * rollout g η E₀ t + η t

/-- **Unrolled rollout**: the error after `T` steps is the amplified initial error plus each
step's fresh error amplified by the gains of the steps after it. -/
theorem rollout_closed_form (g η : ℕ → ℝ) (E₀ : ℝ) (T : ℕ) :
    rollout g η E₀ T =
      (∏ s ∈ range T, g s) * E₀ + ∑ t ∈ range T, (∏ s ∈ Ico (t + 1) T, g s) * η t := by
  induction T with
  | zero => simp [rollout]
  | succ T ih =>
    rw [rollout, ih, Finset.prod_range_succ, Finset.sum_range_succ, Finset.Ico_self,
      Finset.prod_empty, one_mul, mul_add, Finset.mul_sum]
    have h : ∀ t ∈ range T, g T * ((∏ s ∈ Ico (t + 1) T, g s) * η t) =
        (∏ s ∈ Ico (t + 1) (T + 1), g s) * η t := by
      intro t ht
      rw [Finset.prod_Ico_succ_top (by simpa using Nat.succ_le_of_lt (Finset.mem_range.mp ht))]
      ring
    rw [Finset.sum_congr rfl h]
    ring

/-- **Forward water-filling**: with fresh error amplitudes `c t * 2^(-b t)` and output weights
`a t = c t * ∏_{s>t} g s`, every allocation of mean rate `R` over `T` steps has output error
term at least `T * GM(a) * 2^(-R)`; `waterfill_attains` gives the rates that reach it. -/
theorem forward_waterfill (T : ℕ) [NeZero T] (a b : Fin T → ℝ) (R : ℝ) (ha : ∀ t, 0 < a t)
    (hb : ∑ t, b t ≤ (T : ℝ) * R) :
    (T : ℝ) * STCQuant.WaterFill.GM a * (2 : ℝ) ^ (-R) ≤ ∑ t, a t * (2 : ℝ) ^ (-b t) := by
  have h2 : ∀ x : ℝ, (2 : ℝ) ^ (-x) = (4 : ℝ) ^ (-(x / 2)) := by
    intro x
    rw [show (4 : ℝ) = 2 ^ (2 : ℝ) by norm_num, ← Real.rpow_mul (by norm_num)]
    congr 1; ring
  have hb' : ∑ t, b t / 2 ≤ (Fintype.card (Fin T) : ℝ) * (R / 2) := by
    rw [← Finset.sum_div, Fintype.card_fin]; linarith
  have h := STCQuant.WaterFill.waterfill_le a (fun t => b t / 2) (R / 2) ha hb'
  simp only [Fintype.card_fin] at h
  simpa only [h2] using h

/-- **Comparison**: any error sequence obeying the step inequality with nonnegative gains
stays below the rollout, and the rollout itself meets every step with equality, so this
recursion is the tight envelope. -/
theorem rollout_comparison (g η e : ℕ → ℝ) (E₀ : ℝ) (hg : ∀ t, 0 ≤ g t) (h0 : e 0 ≤ E₀)
    (hstep : ∀ t, e (t + 1) ≤ g t * e t + η t) : ∀ T, e T ≤ rollout g η E₀ T := by
  intro T
  induction T with
  | zero => simpa [rollout] using h0
  | succ T ih =>
    rw [rollout]
    exact (hstep T).trans (by gcongr; exact hg T)

/-- Constant gain: the unrolled weights are powers, `∑_{l<T} Λ^l η`. -/
theorem rollout_const (Λ η : ℝ) (T : ℕ) :
    rollout (fun _ => Λ) (fun _ => η) 0 T = η * ∑ l ∈ range T, Λ ^ l := by
  rw [rollout_closed_form, mul_zero, zero_add, Finset.mul_sum]
  simp only [Finset.prod_const, Nat.card_Ico]
  rw [← Finset.sum_range_reflect]
  refine Finset.sum_congr rfl fun t ht => ?_
  have := Finset.mem_range.mp ht
  rw [show T - (T - 1 - t + 1) = t by omega]; ring

/-- **Backprop is dominated by forward**: a decision readout `g = Jᵀ u` with `|u|² ≤ 1`
weights an output error direction `v` by at most `|J v|²`, the forward Gram of the
downstream Jacobian. -/
theorem readout_le_forward {m n : ℕ} (J : Matrix (Fin m) (Fin n) ℝ) (u : Fin m → ℝ)
    (hu : u ⬝ᵥ u ≤ 1) (v : Fin n → ℝ) :
    (u ⬝ᵥ (J *ᵥ v)) ^ 2 ≤ (J *ᵥ v) ⬝ᵥ (J *ᵥ v) := by
  have cs : (u ⬝ᵥ (J *ᵥ v)) ^ 2 ≤ (u ⬝ᵥ u) * ((J *ᵥ v) ⬝ᵥ (J *ᵥ v)) := by
    have := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u (J *ᵥ v)
    simpa [dotProduct, pow_two] using this
  have hnn : 0 ≤ (J *ᵥ v) ⬝ᵥ (J *ᵥ v) := by
    simp only [dotProduct]; exact Finset.sum_nonneg fun i _ => mul_self_nonneg _
  nlinarith

/-- The geometric mean is monotone. -/
theorem GM_mono {ι : Type*} [Fintype ι] (μ ν : ι → ℝ) (hμ : ∀ v, 0 < μ v)
    (hle : ∀ v, μ v ≤ ν v) : STCQuant.WaterFill.GM μ ≤ STCQuant.WaterFill.GM ν := by
  unfold STCQuant.WaterFill.GM
  gcongr with v hv
  all_goals first | exact hle v | exact (hμ v).le | exact fun i _ => Real.rpow_nonneg (hμ i).le _

/-- **Price of forward-only allocation**: when the backprop spectrum `μ` is dominated by the
forward spectrum `ν`, the forward wall is at least the backprop wall, by the factor
`GM ν / GM μ ≥ 1`. -/
theorem forward_wall_ge {ι : Type*} [Fintype ι] (μ ν : ι → ℝ) (hμ : ∀ v, 0 < μ v)
    (hle : ∀ v, μ v ≤ ν v) (R : ℝ) :
    (Fintype.card ι : ℝ) * STCQuant.WaterFill.GM μ * (4 : ℝ) ^ (-R) ≤
      (Fintype.card ι : ℝ) * STCQuant.WaterFill.GM ν * (4 : ℝ) ^ (-R) := by
  gcongr; exact GM_mono μ ν hμ hle

end STCQuant.ForwardAllocation
