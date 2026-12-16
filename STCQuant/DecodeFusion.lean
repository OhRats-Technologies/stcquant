import STCQuant.AttentionMemory

/-!
Invariants behind the fused single-token decode kernels.

* `stacked_gemv`: stacking row blocks of a matrix-vector product and splitting the
  output gives each block's product. With per-row scales this makes one GEMV over the
  concatenated in-projections exact.
* `split_attention`: softmax attention over chunks, each with its own shift `m c`,
  equals the merge of unnormalized chunk partials. Any shift is allowed, so a kernel may
  use the chunk maximum for range and merge with the global maximum.
* `delta_column`: one gated delta-rule step and its readout act on each value column
  independently, so value tiles can run in separate blocks with no reduction.
-/
namespace STCQuant.DecodeFusion

open Finset
open STCQuant.AttentionMemory
noncomputable section

section Stack
variable {R₁ R₂ K : Type*} [Fintype K]

/-- Row-stacked matrix-vector product. -/
def gemv {R : Type*} (W : R → K → ℝ) (x : K → ℝ) (r : R) : ℝ := ∑ k, W r k * x k

theorem stacked_gemv (W₁ : R₁ → K → ℝ) (W₂ : R₂ → K → ℝ) (s₁ : R₁ → ℝ) (s₂ : R₂ → ℝ)
    (x : K → ℝ) :
    (fun r => Sum.elim s₁ s₂ r * gemv (Sum.elim W₁ W₂) x r) =
      Sum.elim (fun r => s₁ r * gemv W₁ x r) (fun r => s₂ r * gemv W₂ x r) := by
  funext r; cases r <;> rfl

end Stack

section Split
variable {I C : Type*} [Fintype I] [Nonempty I] [Fintype C] [DecidableEq C]

/-- Shifted chunk partition function. -/
def chunkZ (chunk : I → C) (l : I → ℝ) (m : C → ℝ) (c : C) : ℝ :=
  ∑ i ∈ univ.filter (fun i => chunk i = c), Real.exp (l i - m c)

/-- Shifted chunk numerator. -/
def chunkN (chunk : I → C) (l v : I → ℝ) (m : C → ℝ) (c : C) : ℝ :=
  ∑ i ∈ univ.filter (fun i => chunk i = c), Real.exp (l i - m c) * v i

omit [Nonempty I] in
theorem merge_sum (chunk : I → C) (f : I → ℝ) (m : C → ℝ) (g : I → ℝ) :
    ∑ c, Real.exp (m c) * ∑ i ∈ univ.filter (fun i => chunk i = c),
        Real.exp (f i - m c) * g i = ∑ i, Real.exp (f i) * g i := by
  rw [← Finset.sum_fiberwise univ chunk (fun i => Real.exp (f i) * g i)]
  refine sum_congr rfl fun c _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [← mul_assoc, ← Real.exp_add]
  ring_nf

omit [Nonempty I] in
theorem split_attention (chunk : I → C) (l v : I → ℝ) (m : C → ℝ) :
    attention l v =
      (∑ c, Real.exp (m c) * chunkN chunk l v m c) /
        (∑ c, Real.exp (m c) * chunkZ chunk l m c) := by
  have hN := merge_sum chunk l m v
  have hZ := merge_sum chunk l m (fun _ => 1)
  simp only [mul_one] at hZ
  unfold attention partition chunkN chunkZ
  rw [hN, hZ]

omit [Nonempty I] in
/-- The global shift `M` cancels: kernels merge with `exp (m c - M)` to stay in range. -/
theorem split_attention_shift (chunk : I → C) (l v : I → ℝ) (m : C → ℝ) (M : ℝ) :
    attention l v =
      (∑ c, Real.exp (m c - M) * chunkN chunk l v m c) /
        (∑ c, Real.exp (m c - M) * chunkZ chunk l m c) := by
  rw [split_attention chunk l v m]
  have h : ∀ c, Real.exp (m c - M) = Real.exp (-M) * Real.exp (m c) := fun c => by
    rw [← Real.exp_add]; ring_nf
  simp only [h, mul_assoc, ← mul_sum]
  rw [mul_div_mul_left _ _ (Real.exp_pos _).ne']

end Split

section Delta
variable {Kd Vd : Type*} [Fintype Kd]

/-- One gated delta-rule step: decay `a`, write strength `β`, key `k`, value `v`. -/
def deltaStep (a β : ℝ) (k : Kd → ℝ) (v : Vd → ℝ) (S : Kd → Vd → ℝ) : Kd → Vd → ℝ :=
  fun i j => a * S i j + k i * (β * (v j - ∑ i', a * S i' j * k i'))

/-- Readout of the updated state with query `q`. -/
def deltaOut (a β : ℝ) (k q : Kd → ℝ) (v : Vd → ℝ) (S : Kd → Vd → ℝ) (j : Vd) : ℝ :=
  ∑ i, deltaStep a β k v S i j * q i

theorem delta_column (a β : ℝ) (k q : Kd → ℝ) (v v' : Vd → ℝ) (S S' : Kd → Vd → ℝ)
    (j j' : Vd) (hS : ∀ i, S i j = S' i j') (hv : v j = v' j') :
    (∀ i, deltaStep a β k v S i j = deltaStep a β k v' S' i j') ∧
      deltaOut a β k q v S j = deltaOut a β k q v' S' j' := by
  have h : ∀ i, deltaStep a β k v S i j = deltaStep a β k v' S' i j' := fun i => by
    simp only [deltaStep, hS, hv]
  exact ⟨h, by simp only [deltaOut, h]⟩

end Delta

end

end STCQuant.DecodeFusion
