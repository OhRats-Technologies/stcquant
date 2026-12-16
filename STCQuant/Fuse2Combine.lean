import STCQuant.DecodeFusion

/-!
Algebra for the fused MoE combine and hyper-connection injection epilogue.

The routed experts form a weighted sum over slots. The shared expert contributes
a scalar-gated vector, and the hyper-connection injection applies a per-stream
scalar weight to the combined update before adding the residual stream. The
theorems below state that all three stages can be written as one weighted sum
with the stream weight pushed into the slot weights, without changing the sum.
-/
namespace STCQuant.Fuse2Combine

open STCQuant.DecodeFusion

section Combine
variable {S I G : Type*} [Fintype S]

/-- Weighted routed mixture over selected slots. -/
def routedMix (w : S → ℝ) (d : S → I → ℝ) (i : I) : ℝ :=
  ∑ s, w s * d s i

/-- Routed mixture plus the scalar-gated shared-expert contribution. -/
def combine (w : S → ℝ) (d : S → I → ℝ) (shared : I → ℝ) (gate : ℝ) (i : I) : ℝ :=
  routedMix w d i + gate * shared i

/-- Residual hyper-connection injection: stream `g` adds `inj g` times the update. -/
def inject (residual : G → I → ℝ) (update : I → ℝ) (inj : G → ℝ) (g : G) (i : I) : ℝ :=
  residual g i + inj g * update i

/-- The combine plus injection epilogue equals one weighted sum over slots and the
shared term, with the stream scalar folded into every weight. -/
theorem inject_combine (w : S → ℝ) (d : S → I → ℝ) (shared : I → ℝ) (gate : ℝ)
    (residual : G → I → ℝ) (inj : G → ℝ) (g : G) (i : I) :
    inject residual (combine w d shared gate) inj g i =
      residual g i + (∑ s, (inj g * w s) * d s i) + (inj g * gate) * shared i := by
  unfold inject combine routedMix
  rw [mul_add]
  have hsum : inj g * ∑ s, w s * d s i = ∑ s, (inj g * w s) * d s i := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun s _ => ?_
    ring
  rw [hsum]
  ring

/-- The residual stream is untouched by slot order: accumulating the weighted
slot contributions in any order yields the same real-valued routed mixture. -/
theorem routed_mix_perm {e : Equiv.Perm S} (w : S → ℝ) (d : S → I → ℝ) (i : I) :
    routedMix w d i = routedMix (fun s => w (e s)) (fun s => d (e s)) i := by
  unfold routedMix
  simpa using (Equiv.sum_comp e (fun s => w s * d s i)).symm

/-- Folding a slot scale into the weights preserves the per-coordinate mixture. -/
theorem routed_mix_scale (w : S → ℝ) (d : S → I → ℝ) (c : ℝ) (i : I) :
    c * routedMix w d i = routedMix (fun s => c * w s) d i := by
  unfold routedMix
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  ring

/-- Shared gate is a scalar on the shared vector and folds into its slot weight. -/
theorem combine_shared_slot (w : S → ℝ) (d : S → I → ℝ) (shared : I → ℝ) (gate : ℝ)
    (i : I) :
    combine w d shared gate i = routedMix w d i + routedMix (fun _ : Unit => gate)
      (fun _ _ => shared i) () := by
  unfold combine routedMix
  simp

end Combine

end STCQuant.Fuse2Combine
