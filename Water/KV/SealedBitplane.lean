import Water.WaterFill
import Water.Allocation.EnergyDensity
import Mathlib

/-! # Sealed-Block Lookup-Free Bit-Plane KV Compression

Formalizes the mathematical trade-off between LUT-based sealed-block KV trellis
codecs (such as SealKV / CPTC) and lookup-free F2 bit-plane trellis codecs
(one- and two-bit stages) with Block-Mean Subtraction (BMS) and heterogeneous cross-layer
K/V water-filling:

1. **Block-Mean Subtraction (BMS) Orthogonal Decomposition & Fused Attention**
   (`bms_orthogonal_decomp`, `bms_strict_energy_reduction`,
    `bms_key_logit_exact`, `bms_value_output_exact`):
   Subtracting the per-block channel mean `μ_d = (1/B) ∑_t X_{t,d}` orthogonally
   splits block energy as `‖X‖_F² = ‖E‖_F² + B ‖μ‖_2²`, strictly lowering residual
   coding energy whenever `μ ≠ 0`, while entering attention in closed form via
   one inner product per block (keys) and one rank-1 update per block (values).

2. **LUT-Wall vs Lookup-Free Bit-Plane Decode Roofline**
   (`lut_decoder_flat_below_wall`, `bitplane_beats_lut_below_threshold`):
   Any LUT-based decoder with constant per-value lookup latency `c_lut > 0`
   (e.g., 32-way replicated SMEM table lookups) saturates at `c_lut` once
   `b ≤ W_hbm * c_lut`, so lowering bit-width `b` yields zero further speedup.
   A lookup-free bit-plane decoder with per-value work `c_bp * b` scales
   linearly with `b` and strictly beats the LUT ceiling whenever
   `c_bp * b < c_lut` and `b < W_hbm * c_lut`.

3. **Online Viterbi Encoding Complexity Separation**
   (`bitplane_stage2_beats_cptc_l10`, `bitplane_stage1_beats_cptc_l10`,
    `bitplane_two_stage_4bit_beats_cptc_l10`):
   Two-bit stages (`256` transitions/value) and one-bit stages (`128` transitions/value)
   cut per-stage Viterbi search work by `4x` and `8x` vs `CPTC(L=10)` (`1024`),
   and two-stage 4-bit `[2, 2]` (`512` transitions/value) cuts 4-bit online
   sealing work in half.

4. **Cross-Layer & Asymmetric K/V Water-Filling Strict Gain**
   (`kv_heterogeneous_strictly_beats_uniform`):
   Allocating bit-plane stages heterogeneously across `(layer, K/V)` streams
   using post-BMS residual sensitivities strictly beats uniform `(b_K, b_V)`
   allocation whenever any two streams differ in sensitivity, at identical KV
   cache byte budget.
-/

namespace Water.KV.SealedBitplane

open Finset
open scoped BigOperators
open Water.WaterFill

/-! ## 1. Block-Mean Subtraction (BMS) & Closed-Form Fused Attention -/

/-- Per-channel block mean over `B` tokens (`B > 0`). -/
noncomputable def blockMean {B D : ℕ} (X : Fin B → Fin D → ℝ) (d : Fin D) : ℝ :=
  (∑ t : Fin B, X t d) / (B : ℝ)

/-- Centered residual `E_{t,d} = X_{t,d} - μ_d`. -/
noncomputable def blockResidual {B D : ℕ} (X : Fin B → Fin D → ℝ) (t : Fin B) (d : Fin D) : ℝ :=
  X t d - blockMean X d

/-- **Pythagorean BMS Orthogonal Decomposition (single channel)**:
`∑_t X_{t,d}² = ∑_t (X_{t,d} - μ_d)² + B * μ_d²`. -/
theorem bms_channel_orthogonal_decomp {B D : ℕ} (hB : 0 < B)
    (X : Fin B → Fin D → ℝ) (d : Fin D) :
    ∑ t : Fin B, (X t d) ^ 2 =
      ∑ t : Fin B, (blockResidual X t d) ^ 2 + (B : ℝ) * (blockMean X d) ^ 2 := by
  have hBne : (B : ℝ) ≠ 0 := by exact_mod_cast hB.ne'
  have hsum : ∑ t : Fin B, X t d = (B : ℝ) * blockMean X d := by
    unfold blockMean
    field_simp [hBne]
  have hexpand : ∀ t : Fin B,
      (blockResidual X t d) ^ 2 =
        (X t d) ^ 2 - 2 * blockMean X d * X t d + (blockMean X d) ^ 2 := by
    intro t
    unfold blockResidual
    ring
  simp_rw [hexpand, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
           Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hsum]
  ring

/-- **Pythagorean BMS Orthogonal Decomposition (full block)**:
`‖X‖_F² = ‖E‖_F² + B * ‖μ‖_2²`. -/
theorem bms_orthogonal_decomp {B D : ℕ} (hB : 0 < B) (X : Fin B → Fin D → ℝ) :
    ∑ t : Fin B, ∑ d : Fin D, (X t d) ^ 2 =
      (∑ t : Fin B, ∑ d : Fin D, (blockResidual X t d) ^ 2) +
        (B : ℝ) * ∑ d : Fin D, (blockMean X d) ^ 2 := by
  rw [Finset.sum_comm (f := fun t d => (X t d) ^ 2),
      Finset.sum_comm (f := fun t d => (blockResidual X t d) ^ 2),
      Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun d _ => bms_channel_orthogonal_decomp hB X d

/-- **Strict Energy Reduction Under Nonzero Block Offset**:
whenever any channel has `blockMean X d0 ≠ 0`, the residual Frobenius energy
`‖E‖_F²` is strictly smaller than the raw block energy `‖X‖_F²`. -/
theorem bms_strict_energy_reduction {B D : ℕ} (hB : 0 < B)
    (X : Fin B → Fin D → ℝ) (d0 : Fin D) (hμ : blockMean X d0 ≠ 0) :
    ∑ t : Fin B, ∑ d : Fin D, (blockResidual X t d) ^ 2 <
      ∑ t : Fin B, ∑ d : Fin D, (X t d) ^ 2 := by
  rw [bms_orthogonal_decomp hB X]
  have hBpos : (0 : ℝ) < (B : ℝ) := by exact_mod_cast hB
  have hterm_pos : 0 < (blockMean X d0) ^ 2 := sq_pos_of_ne_zero hμ
  have hsum_pos : 0 < ∑ d : Fin D, (blockMean X d) ^ 2 := by
    refine Finset.sum_pos' (fun d _ => sq_nonneg _) ⟨d0, Finset.mem_univ d0, hterm_pos⟩
  have hprod_pos : 0 < (B : ℝ) * ∑ d : Fin D, (blockMean X d) ^ 2 := mul_pos hBpos hsum_pos
  linarith

/-- **Exact Fused Key Logit Identity**:
for `k_hat d = a * k_bar d + μ d`, the inner product splits exactly into the
scaled code dot product plus one per-block offset dot product `∑_d q d * μ d`. -/
theorem bms_key_logit_exact {D : ℕ} (q k_bar μ : Fin D → ℝ) (a : ℝ) :
    ∑ d : Fin D, q d * (a * k_bar d + μ d) =
      a * (∑ d : Fin D, q d * k_bar d) + ∑ d : Fin D, q d * μ d := by
  have h : ∀ d : Fin D, q d * (a * k_bar d + μ d) = a * (q d * k_bar d) + q d * μ d := by
    intro d; ring
  simp_rw [h, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- **Exact Fused Value Output Identity**:
for `v_hat t d = a t * v_bar t d + μ d`, the attention-weighted block sum splits
exactly into the scaled code sum plus one rank-1 update `(∑_t p t) * μ d`. -/
theorem bms_value_output_exact {B D : ℕ} (p a : Fin B → ℝ)
    (v_bar : Fin B → Fin D → ℝ) (μ : Fin D → ℝ) (d : Fin D) :
    ∑ t : Fin B, p t * (a t * v_bar t d + μ d) =
      (∑ t : Fin B, (p t * a t) * v_bar t d) + (∑ t : Fin B, p t) * μ d := by
  have h : ∀ t : Fin B, p t * (a t * v_bar t d + μ d) = (p t * a t) * v_bar t d + p t * μ d := by
    intro t; ring
  simp_rw [h, Finset.sum_add_distrib, ← Finset.sum_mul]

/-! ## 2. LUT-Wall vs Lookup-Free Bit-Plane Decode Roofline -/

/-- Roofline per-value latency of a LUT-based decoder with HBM bandwidth `W_hbm`
and constant per-value SMEM lookup overhead `c_lut`. -/
noncomputable def lutLatency (W_hbm c_lut b : ℝ) : ℝ :=
  max (b / W_hbm) c_lut

/-- Roofline per-value latency of a lookup-free bit-plane decoder whose
compute work scales linearly with bit-width `b` (`c_bp * b`). -/
noncomputable def bitplaneLatency (W_hbm c_bp b : ℝ) : ℝ :=
  max (b / W_hbm) (c_bp * b)

/-- **LUT-Decoder Flat Ceiling Below the Wall**:
whenever `b ≤ W_hbm * c_lut`, a LUT-based decoder is completely instruction-bound
at `c_lut`, so cutting bit-width `b` yields zero latency reduction. -/
theorem lut_decoder_flat_below_wall (W_hbm c_lut b : ℝ)
    (hW : 0 < W_hbm) (hb : b ≤ W_hbm * c_lut) :
    lutLatency W_hbm c_lut b = c_lut := by
  unfold lutLatency
  apply max_eq_right
  exact (div_le_iff₀ hW).mpr (by linarith)

/-- **Lookup-Free Bit-Plane Strictly Beats LUT Below Threshold**:
whenever `b < W_hbm * c_lut` and `c_bp * b < c_lut`, the lookup-free
bit-plane decoder achieves strictly lower per-value decode latency than any
LUT-based decoder with constant lookup cost `c_lut`. -/
theorem bitplane_beats_lut_below_threshold (W_hbm c_lut c_bp b : ℝ)
    (hW : 0 < W_hbm) (hb_hbm : b < W_hbm * c_lut) (hb_bp : c_bp * b < c_lut) :
    bitplaneLatency W_hbm c_bp b < lutLatency W_hbm c_lut b := by
  have h1 : b / W_hbm < c_lut := (div_lt_iff₀ hW).mpr (by linarith)
  have h2 : lutLatency W_hbm c_lut b = c_lut :=
    lut_decoder_flat_below_wall W_hbm c_lut b hW hb_hbm.le
  rw [h2]
  unfold bitplaneLatency
  exact max_lt h1 hb_bp

/-! ## 3. Online Viterbi Encoding Complexity Separation -/

/-- Transitions per value for an `L`-bit sliding-window trellis (`2^L`). -/
def cptcTransitions (L : ℕ) : ℕ := 2 ^ L

/-- Transitions per value for one bit-plane stage of memory `nu` and rate `r`. -/
def bitplaneStageTransitions (nu r : ℕ) : ℕ := 2 ^ nu * 2 ^ r

theorem bitplane_stage2_beats_cptc_l10 :
    4 * bitplaneStageTransitions 6 2 = cptcTransitions 10 := by
  decide

theorem bitplane_stage1_beats_cptc_l10 :
    8 * bitplaneStageTransitions 6 1 = cptcTransitions 10 := by
  decide

theorem bitplane_two_stage_4bit_beats_cptc_l10 :
    2 * (bitplaneStageTransitions 6 2 + bitplaneStageTransitions 6 2) = cptcTransitions 10 := by
  decide

/-! ## 4. Cross-Layer & Asymmetric K/V Water-Filling Strict Gain -/

/-- **Heterogeneous Cross-Layer K/V Allocation Strictly Beats Uniform**:
given positive per-stream post-BMS residual sensitivities `w : ι → ℝ` (spanning
layers, heads, and K vs V), codec factor `c > 0`, and mean KV budget `R_bar`,
whenever any two streams `i, j` have different sensitivities `w i ≠ w j`,
closed-form water-filling strictly lowers total KV distortion compared to
uniform allocation `R_bar` at the exact same KV cache byte budget. -/
theorem kv_heterogeneous_strictly_beats_uniform {ι : Type*} [Fintype ι] [Nonempty ι]
    (w : ι → ℝ) (c R_bar : ℝ) (i j : ι)
    (hw : ∀ u, 0 < w u) (hc : 0 < c) (hne : w i ≠ w j) :
    ∑ u : ι, w u * c * (4 : ℝ) ^
        (-(Water.Allocation.EnergyDensity.kktRate (fun _ => (1 : ℝ)) w (fun _ => c) R_bar u)) <
      ∑ u : ι, w u * c * (4 : ℝ) ^ (-R_bar) := by
  refine Water.Allocation.EnergyDensity.heterogeneous_strictly_beats_uniform
    (fun _ => (1 : ℝ)) w (fun _ => c) R_bar i j (fun _ => one_pos) hw (fun _ => hc) ?_
  unfold Water.Allocation.EnergyDensity.energyDensity
  intro heq
  apply hne
  have h2 : w i * c = w j * c := by simpa using heq
  exact mul_right_cancel₀ hc.ne' h2

end Water.KV.SealedBitplane
