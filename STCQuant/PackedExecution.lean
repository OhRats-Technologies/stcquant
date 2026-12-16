import Mathlib

/-! Matrix-vector products on packed codes, without dequantization.

A packed weight block is `w = A (c v)`: an integer code vector `v` (the rANS and trellis
output), one scale `c`, and a fixed linear decoder `A` (the inverse randomized Hadamard
transform). Only the code `v` depends on the row. Transposing the decoder onto the input
gives `⟪w, x⟫ = c ⟪v, Aᵀ x⟫`. The vector `z = Aᵀ x` depends only on the input block, so
one transform per input block serves every output row. Each row then needs only its code
stream and one multiply-add per symbol; no weight block is ever reconstructed. Codes are
decoded once and serve every token of a batch.

This file also fixes the scope and the cost of that transformation.

Scope: the only elementwise maps that may pass through a block scale are linear
(`eq_smul_one_of_scale_commute`), and the gated SiLU does not (`silu_not_scale_commute`).
A nonlinear frontier therefore stays in activation space. Every weight-linear map of the
network, including attention projections, experts and the output head, is evaluated from
codes; only the per-token activation vectors are materialized.

Cost: for one decoded token the unpacked path applies the decoder once per block and row
and moves two bytes per weight, while the packed path applies it once per input block and
moves `b / 8` bytes per weight, with the same multiply-add count. `packed_cost_lt_unpack`
proves strict dominance whenever `b < 16` and a block serves more than one row, which is
the decode regime. The remaining approximation of the integer path is the level grid,
bounded by `packed_level_dot_error`. -/
namespace STCQuant.PackedExecution

open Matrix

variable {D : ℕ}

/-- **Decoder transpose**: a decoded block read through `x` equals the code read through
`Aᵀ x`, times the scale. -/
theorem decoder_transpose_dot (A : Matrix (Fin D) (Fin D) ℝ) (c : ℝ) (v x : Fin D → ℝ) :
    (A *ᵥ (c • v)) ⬝ᵥ x = c * (v ⬝ᵥ (Aᵀ *ᵥ x)) := by
  rw [dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose, dotProduct_comm,
    smul_dotProduct, smul_eq_mul]

/-- **Packed GEMV**: row `i` of a block-packed matrix applied to the input with blocks `x b`
equals `∑_b c i b ⟪v i b, z b⟫`, where `z b = Aᵀ x b` does not depend on the row. -/
theorem packed_gemv {m nb : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) (c : Fin m → Fin nb → ℝ)
    (v : Fin m → Fin nb → Fin D → ℝ) (x : Fin nb → Fin D → ℝ) (i : Fin m) :
    ∑ b, (A *ᵥ (c i b • v i b)) ⬝ᵥ x b = ∑ b, c i b * (v i b ⬝ᵥ (Aᵀ *ᵥ x b)) :=
  Finset.sum_congr rfl fun b _ => decoder_transpose_dot A (c i b) (v i b) (x b)

/-- **Decode once, serve a batch**: for tokens `k`, every output uses the same codes `v i b`;
only the shared vectors `z b k = Aᵀ x b k` change with the token. -/
theorem packed_gemm {m nb T : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) (c : Fin m → Fin nb → ℝ)
    (v : Fin m → Fin nb → Fin D → ℝ) (x : Fin nb → Fin T → Fin D → ℝ) (i : Fin m) (k : Fin T) :
    ∑ b, (A *ᵥ (c i b • v i b)) ⬝ᵥ x b k = ∑ b, c i b * (v i b ⬝ᵥ (Aᵀ *ᵥ x b k)) :=
  packed_gemv A c v (fun b => x b k) i

/-- The weight-linear map of a block-packed layer, as an ordinary matrix on the flattened
input `Fin nb × Fin D`. Its row `i` block `b` is the decoded weight block. -/
noncomputable def packedLayer (A : Matrix (Fin D) (Fin D) ℝ) {m nb : ℕ}
    (c : Fin m → Fin nb → ℝ) (v : Fin m → Fin nb → Fin D → ℝ) :
    Matrix (Fin m) (Fin nb × Fin D) ℝ :=
  fun i p => (A *ᵥ (c i p.1 • v i p.1)) p.2

/-- **Every weight-linear map is evaluated from codes**: the dense layer `packedLayer`
applied to any activation is a sum over blocks of `c i b * ⟪v i b, Aᵀ x b⟫`. The decoded
rows of `packedLayer` never have to be formed. This is the whole-map form of
`packed_gemv`, so it covers attention projections, experts and the output head alike. -/
theorem packed_layer_apply {m nb : ℕ} (A : Matrix (Fin D) (Fin D) ℝ)
    (c : Fin m → Fin nb → ℝ) (v : Fin m → Fin nb → Fin D → ℝ)
    (x : Fin nb × Fin D → ℝ) (i : Fin m) :
    (packedLayer A c v *ᵥ x) i
      = ∑ b, c i b * (v i b ⬝ᵥ (Aᵀ *ᵥ (fun j => x (b, j)))) := by
  rw [Matrix.mulVec, dotProduct, Fintype.sum_prod_type]
  simp only [packedLayer]
  exact packed_gemv A c v (fun b j => x (b, j)) i

/-! ### Loop order: routed mixture and expert-major reuse

The decode kernel and the prefill kernel differ only in which sum is outermost.

For decode, the output coordinate accumulates over the selected experts, so one output
vector is materialized instead of one per expert.

For prefill, the tokens routed to one expert share its codes. Decoding the code tile once
and applying it to every token's shared vector is the same sum as decoding it per pair, but
the decode work is paid once per expert tile. -/

/-- **Routed mixture accumulates in one output vector**: the weighted sum over selected
experts of the packed block evaluations equals a sum over blocks with the expert weights
folded into one accumulator per output coordinate. No per-expert output is materialized. -/
theorem packed_route_mix {S nb : ℕ} (A : Matrix (Fin D) (Fin D) ℝ) (p : Fin S → ℝ)
    (c : Fin S → Fin nb → ℝ) (v : Fin S → Fin nb → Fin D → ℝ)
    (z : Fin nb → Fin D → ℝ) :
    ∑ s, p s * (∑ b, c s b * (v s b ⬝ᵥ (Aᵀ *ᵥ z b)))
      = ∑ b, ∑ s, p s * c s b * (v s b ⬝ᵥ (Aᵀ *ᵥ z b)) := by
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun b _ => by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun s _ => by ring

/-- **Expert-major code reuse**: for tokens `t` routed to one expert, evaluating every
token separately equals decoding each weight once and applying it to the summed shared
vectors. This is the sum exchange that makes decode cost per expert tile, not per pair. -/
theorem packed_expert_code_reuse {T : ℕ} (w : Fin D → ℝ) (z : Fin T → Fin D → ℝ) :
    ∑ t, ∑ k, w k * z t k = ∑ k, w k * ∑ t, z t k := by
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ => (Finset.mul_sum _ _ _).symm

/-- **Selection, not sorting**: the routed output depends only on the chosen expert set and
weights, not on the order of the top-k slots. Any permutation of the slots gives the same
mixture, so a selection network may replace an order sort. -/
theorem routed_sum_perm {S : ℕ} (e : Equiv.Perm (Fin S)) (p w : Fin S → ℝ) :
    ∑ s, p s * w s = ∑ s, p (e s) * w (e s) := by
  simpa using (Equiv.sum_comp e fun s => p s * w s).symm

/-- For an orthogonal decoder the shared vector is the forward transform of the input:
`Aᵀ = A⁻¹`, so `z = A⁻¹ x` is the same transform the encoder applied to the weights. -/
theorem shared_vector_inverse (A : Matrix (Fin D) (Fin D) ℝ) (hA : Aᵀ * A = 1)
    (x : Fin D → ℝ) : A *ᵥ (Aᵀ *ᵥ x) = x := by
  have h : A * Aᵀ = 1 := mul_eq_one_comm.mp hA
  rw [mulVec_mulVec, h, one_mulVec]

/-! ### Cost of the transformation

One block has `D` weights, a row has `nb` blocks, and there are `m` output rows. The
decoder pass costs `L` scalar operations per block. The code evaluation (trellis and
sign) is paid once per weight on both paths and cancels; the multiply-add is also common.
What differs is the number of decoder passes and the bytes of weight traffic.

The unpacked path reconstructs `m` rows, so it applies the decoder `m * nb` times and
reads two bytes per weight. The packed path applies the decoder `nb` times, once per
input block of a single token, and reads `b / 8` bytes per weight. -/

/-- Per-token cost of reconstructing every weight block, in decoder passes plus bytes. -/
noncomputable def unpackCost (m nb D L : ℝ) : ℝ :=
  m * nb * L + m * nb * D + 2 * (m * nb * D)

/-- Per-token cost of evaluating from codes at `b` bits per weight. -/
noncomputable def packedCost (m nb D L b : ℝ) : ℝ :=
  nb * L + m * nb * D + (b / 8) * (m * nb * D)

/-- **Packed decode cost dominance**: for a single token, if a block serves more than one
row and the packed format uses fewer than sixteen bits per weight, the packed path costs
strictly less than reconstructing the weights. The advantage has two independent terms,
`nb * L * (m - 1)` fewer decoder passes and `m * nb * D * (2 - b / 8)` fewer bytes. -/
theorem packed_cost_lt_unpack {m nb D L b : ℝ} (hm : 1 < m) (hnb : 0 < nb)
    (hD : 0 < D) (hL : 0 < L) (hb : b < 16) :
    packedCost m nb D L b < unpackCost m nb D L := by
  have hm0 : 0 < m := by linarith
  have hm1 : 0 < m - 1 := by linarith
  have hbytes : 0 < 2 - b / 8 := by linarith
  have h1 : 0 < nb * L * (m - 1) := mul_pos (mul_pos hnb hL) hm1
  have h2 : 0 < m * nb * D * (2 - b / 8) :=
    mul_pos (mul_pos (mul_pos hm0 hnb) hD) hbytes
  have hdiff : unpackCost m nb D L - packedCost m nb D L b
      = nb * L * (m - 1) + m * nb * D * (2 - b / 8) := by
    unfold unpackCost packedCost
    ring
  linarith

/-- STC2 at 36 bytes per 128 weights is `b = 2.25`. For a 1024-row expert block set the
packed path is cheaper by the decoder term alone, before counting bytes. -/
example : packedCost 1024 16 128 896 (36 / 16) < unpackCost 1024 16 128 896 :=
  packed_cost_lt_unpack (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-! ### Scope of the transformation

Packing scales a whole block by one scalar. A map can be moved from the weight side to
the code side only if it commutes with that scaling. Every such map is linear, so a
nonlinear activation must consume a materialized activation vector, never a code. -/

/-- A map that commutes with every block scale is a linear scaling. -/
theorem eq_smul_one_of_scale_commute (σ : ℝ → ℝ)
    (h : ∀ c u : ℝ, σ (c * u) = c * σ u) (x : ℝ) : σ x = x * σ 1 := by
  have hx := h x 1
  simpa [mul_comm] using hx

/-- SiLU, the gated activation used by the feed-forward blocks. -/
noncomputable def silu (x : ℝ) : ℝ := x / (1 + Real.exp (-x))

/-- **SiLU has no code-domain morphism**: doubling the block scale and then applying SiLU
differs from applying SiLU and then doubling, so the activation cannot be pushed through
the per-block scale. The witness is `x = 1`. -/
theorem silu_not_scale_commute : silu (2 * 1) ≠ 2 * silu 1 := by
  unfold silu
  have h1 : (1 + Real.exp (-1)) ≠ 0 := by positivity
  have h2 : (1 + Real.exp (-2)) ≠ 0 := by positivity
  have hR : 2 * (1 / (1 + Real.exp (-1))) = 2 / (1 + Real.exp (-1)) := by ring
  rw [hR]
  intro h
  have hnorm : 2 * 1 / (1 + Real.exp (-(2 * 1))) = 2 / (1 + Real.exp (-2)) := by norm_num
  rw [hnorm] at h
  have h' : 2 * (1 + Real.exp (-1)) = 2 * (1 + Real.exp (-2)) := by
    rwa [div_eq_div_iff h2 h1] at h
  have he : Real.exp (-1) = Real.exp (-2) := by linarith
  have hne : (-1 : ℝ) = -2 := Real.exp_injective he
  norm_num at hne

/-! ### Error of the integer level grid

The packed integer path replaces each decoded magnitude by the nearest grid level. If
every weight is within `δ` of its packed value, the dot product error is at most
`δ` times the `l1` norm of the activation block. -/

/-- **Level-grid dot error**: per-weight perturbation at most `δ` moves the dot product
by at most `δ * ∑ |z i|`. -/
theorem packed_level_dot_error {ι : Type*} [Fintype ι] {w ŵ z : ι → ℝ} {δ : ℝ}
    (hw : ∀ i, |w i - ŵ i| ≤ δ) :
    |∑ i, w i * z i - ∑ i, ŵ i * z i| ≤ δ * ∑ i, |z i| := by
  have heq : ∑ i, w i * z i - ∑ i, ŵ i * z i = ∑ i, (w i - ŵ i) * z i := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [heq]
  calc |∑ i, (w i - ŵ i) * z i| ≤ ∑ i, |(w i - ŵ i) * z i| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, δ * |z i| := by
        refine Finset.sum_le_sum fun i _ => ?_
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_right (hw i) (abs_nonneg _)
    _ = δ * ∑ i, |z i| := (Finset.mul_sum _ _ _).symm

end STCQuant.PackedExecution
