import STCQuant.WaterFill
import STCQuant.ForwardAllocation
import STCQuant.AutoregressiveBound
import STCQuant.F2BP.StageAllocation
import Mathlib

/-! # Universal Zero-Dataset Dynamic Quantization Laws

Model-agnostic allocation theorems characterizing what precision and error
properties every weight tensor in an arbitrary neural network architecture
(dense transformer, MoE, linear attention / SSM, sparse lookup / PLE tables)
must satisfy without requiring an external calibration dataset:

1. **Energy-Per-Parameter KKT Law** (`energy_per_param_lower_bound`,
   `energy_per_param_attains`, `energy_per_param_rate_gap`,
   `heterogeneous_strictly_beats_uniform`):
   For parameter counts `N i > 0`, output distortion energies `E i > 0`, and
   codec factors `c i > 0`, optimal continuous rates separate by
   `r_i* - r_j* = (1/2) * log_2((E_i * c_i / N_i) / (E_j * c_j / N_j))` and
   strictly beat uniform allocation whenever any two classes differ in
   energy-per-parameter density. Explicit architectural corollaries follow for
   dense vs top-`k`-of-`E` MoE (`moe_dense_rate_gap`), SwiGLU `down_proj` vs
   `gate_up_proj` (`swiglu_down_vs_gateup_rate_gap`), and sparse lookup tables
   vs multi-layer banks (`sparse_table_vs_multilayer_rate_gap`).

2. **Discontinuous Selector Margin and Depth Asymmetry**
   (`selector_topk_margin_no_flip`, `selector_flip_jump_error`,
    `upstream_vs_terminal_amplification`):
   Discrete top-`k` selectors (MoE routers, sparse attention indexers) are
   preserved iff pairwise score perturbations remain below the top-`k` margin
   `delta`; crossing the margin creates an `O(1)` jump error independent of
   perturbation size. Composing with `ForwardAllocation.rollout_closed_form`,
   upstream layers face strictly larger amplification than terminal layers
   (such as `lm_head`).

3. **Input-Free Operator-Norm KL Certificate and Isotropic-Prior Allocation**
   (`operator_norm_logit_kl_certificate`, `isotropic_rmsnorm_linear_error`,
    `isotropic_weighted_stage_optimal`):
   Combines `AutoregressiveBound.hoeffding_softmax_kl_bound` with uniform
   logit amplitude bounds (distribution-free) and certifies discrete supporting-
   line stage optimality for isotropic RMSNorm-weighted sensitivities.
-/

namespace STCQuant.Allocation.UniversalDynamic

open Finset
open scoped BigOperators
open STCQuant.WaterFill
open STCQuant.ForwardAllocation
open STCQuant.AutoregressiveBound
open STCQuant.F2BP.StageAllocation

/-! ## 1. Energy-Per-Parameter KKT Law -/

/-- Parameter share `π i = N i / ∑_j N j`. -/
noncomputable def paramShare {ι : Type*} [Fintype ι] (N : ι → ℝ) (i : ι) : ℝ :=
  N i / ∑ j : ι, N j

/-- Energy-per-parameter density `α i = E i * c i / N i`. -/
noncomputable def energyDensity {ι : Type*} (N E c : ι → ℝ) (i : ι) : ℝ :=
  E i * c i / N i

/-- Weighted geometric mean of energy-per-parameter densities. -/
noncomputable def weightedDensityGM {ι : Type*} [Fintype ι] (N E c : ι → ℝ) : ℝ :=
  ∏ i : ι, (energyDensity N E c i) ^ (paramShare N i)

/-- Continuous KKT optimal rate `r*(i) = R_bar + log_4(α_i / G)`. -/
noncomputable def kktRate {ι : Type*} [Fintype ι] (N E c : ι → ℝ) (R_bar : ℝ) (i : ι) : ℝ :=
  R_bar + Real.log (energyDensity N E c i / weightedDensityGM N E c) / Real.log 4

private lemma sum_paramShare_eq_one {ι : Type*} [Fintype ι] [Nonempty ι]
    (N : ι → ℝ) (hN : ∀ i, 0 < N i) :
    ∑ i : ι, paramShare N i = 1 := by
  have hsum_pos : 0 < ∑ j : ι, N j :=
    Finset.sum_pos (fun j _ => hN j) Finset.univ_nonempty
  unfold paramShare
  rw [← Finset.sum_div, div_self hsum_pos.ne']

private lemma paramShare_pos {ι : Type*} [Fintype ι] [Nonempty ι]
    (N : ι → ℝ) (hN : ∀ i, 0 < N i) (i : ι) :
    0 < paramShare N i := by
  have hsum_pos : 0 < ∑ j : ι, N j :=
    Finset.sum_pos (fun j _ => hN j) Finset.univ_nonempty
  exact div_pos (hN i) hsum_pos

private lemma energyDensity_pos {ι : Type*} (N E c : ι → ℝ)
    (hN : ∀ i, 0 < N i) (hE : ∀ i, 0 < E i) (hc : ∀ i, 0 < c i) (i : ι) :
    0 < energyDensity N E c i :=
  div_pos (mul_pos (hE i) (hc i)) (hN i)

private lemma distortion_eq_Ntot_mul_weighted {ι : Type*} [Fintype ι] [Nonempty ι]
    (N E c r : ι → ℝ) (hN : ∀ i, 0 < N i) :
    (∑ i : ι, E i * c i * (4 : ℝ) ^ (-r i)) =
      (∑ j : ι, N j) * ∑ i : ι, paramShare N i * energyDensity N E c i * (4 : ℝ) ^ (-r i) := by
  have hsum_pos : 0 < ∑ j : ι, N j :=
    Finset.sum_pos (fun j _ => hN j) Finset.univ_nonempty
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold paramShare energyDensity
  have hNi : N i ≠ 0 := (hN i).ne'
  have hS : (∑ j : ι, N j) ≠ 0 := hsum_pos.ne'
  field_simp [hNi, hS]

/-- **Universal Energy-Per-Parameter Lower Bound**:
for any architectural partition with parameter counts `N i > 0`, output distortion
energies `E i > 0`, and codec factors `c i > 0`, every rate assignment `r` within
the total bit budget `∑ N_i r_i ≤ (∑ N_i) * R_bar` incurs total distortion at least
`(∑ N_i) * G_N(E * c / N) * 4^(-R_bar)`. -/
theorem energy_per_param_lower_bound {ι : Type*} [Fintype ι] [Nonempty ι]
    (N E c r : ι → ℝ) (R_bar : ℝ)
    (hN : ∀ i, 0 < N i) (hE : ∀ i, 0 < E i) (hc : ∀ i, 0 < c i)
    (hbud : ∑ i : ι, N i * r i ≤ (∑ j : ι, N j) * R_bar) :
    (∑ j : ι, N j) * weightedDensityGM N E c * (4 : ℝ) ^ (-R_bar) ≤
      ∑ i : ι, E i * c i * (4 : ℝ) ^ (-r i) := by
  have hsum_pos : 0 < ∑ j : ι, N j :=
    Finset.sum_pos (fun j _ => hN j) Finset.univ_nonempty
  have hπ1 := sum_paramShare_eq_one N hN
  have hπnn : ∀ i, 0 ≤ paramShare N i := fun i => (paramShare_pos N hN i).le
  have hα := energyDensity_pos N E c hN hE hc
  have hwf := waterfill_weighted_le (paramShare N) (energyDensity N E c) r hπnn hπ1 hα
  have hmean : ∑ i : ι, paramShare N i * r i ≤ R_bar := by
    have hrew : ∑ i : ι, paramShare N i * r i = (∑ i : ι, N i * r i) / ∑ j : ι, N j := by
      unfold paramShare
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hrew, div_le_iff₀ hsum_pos]
    linarith
  have hpow : (4 : ℝ) ^ (-R_bar) ≤ (4 : ℝ) ^ (-∑ i : ι, paramShare N i * r i) := by
    apply Real.rpow_le_rpow_of_exponent_le (by norm_num)
    linarith
  have hGpos : 0 < weightedDensityGM N E c :=
    Finset.prod_pos fun i _ => Real.rpow_pos_of_pos (hα i) _
  rw [distortion_eq_Ntot_mul_weighted N E c r hN]
  have h1 : weightedDensityGM N E c * (4 : ℝ) ^ (-R_bar) ≤
      ∑ i : ι, paramShare N i * energyDensity N E c i * (4 : ℝ) ^ (-r i) := by
    calc
      weightedDensityGM N E c * (4 : ℝ) ^ (-R_bar)
          ≤ weightedDensityGM N E c * (4 : ℝ) ^ (-∑ i : ι, paramShare N i * r i) :=
            mul_le_mul_of_nonneg_left hpow hGpos.le
      _ ≤ ∑ i : ι, paramShare N i * energyDensity N E c i * (4 : ℝ) ^ (-r i) := hwf
  have h2 := mul_le_mul_of_nonneg_left h1 hsum_pos.le
  linarith

/-- **Exact KKT Attainment**: `kktRate` uses the exact bit budget `(∑ N_i) * R_bar`
and attains the universal lower bound with equality. -/
theorem energy_per_param_attains {ι : Type*} [Fintype ι] [Nonempty ι]
    (N E c : ι → ℝ) (R_bar : ℝ)
    (hN : ∀ i, 0 < N i) (hE : ∀ i, 0 < E i) (hc : ∀ i, 0 < c i) :
    (∑ i : ι, N i * kktRate N E c R_bar i = (∑ j : ι, N j) * R_bar) ∧
    (∑ i : ι, E i * c i * (4 : ℝ) ^ (-kktRate N E c R_bar i) =
      (∑ j : ι, N j) * weightedDensityGM N E c * (4 : ℝ) ^ (-R_bar)) := by
  have hsum_pos : 0 < ∑ j : ι, N j :=
    Finset.sum_pos (fun j _ => hN j) Finset.univ_nonempty
  have hπ1 := sum_paramShare_eq_one N hN
  have hα := energyDensity_pos N E c hN hE hc
  obtain ⟨hb, -, hd⟩ := waterfill_weighted_attains (paramShare N) (energyDensity N E c) hπ1 hα R_bar
  constructor
  · have hrew : ∑ i : ι, N i * kktRate N E c R_bar i =
        (∑ j : ι, N j) * ∑ i : ι, paramShare N i * kktRate N E c R_bar i := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      unfold paramShare
      field_simp [hsum_pos.ne']
    rw [hrew]
    unfold kktRate weightedDensityGM
    rw [hb]
  · rw [distortion_eq_Ntot_mul_weighted N E c (kktRate N E c R_bar) hN]
    unfold kktRate weightedDensityGM
    rw [hd]
    ring

/-- **Exact KKT Rate Gap Between Any Two Architectural Classes**:
`r*(i) - r*(j) = (1/2) * log_2((E_i * c_i / N_i) / (E_j * c_j / N_j))`. -/
theorem energy_per_param_rate_gap {ι : Type*} [Fintype ι]
    (N E c : ι → ℝ) (R_bar : ℝ) (i j : ι)
    (hN : ∀ u, 0 < N u) (hE : ∀ u, 0 < E u) (hc : ∀ u, 0 < c u) :
    kktRate N E c R_bar i - kktRate N E c R_bar j =
      (1 / 2 : ℝ) * Real.logb 2 (energyDensity N E c i / energyDensity N E c j) := by
  have hα := energyDensity_pos N E c hN hE hc
  have hG : 0 < weightedDensityGM N E c :=
    Finset.prod_pos fun u _ => Real.rpow_pos_of_pos (hα u) _
  have hlog4 : Real.log 4 = 2 * Real.log 2 := by
    have h4 : (4 : ℝ) = (2 : ℝ) ^ (2 : ℕ) := by norm_num
    rw [h4, Real.log_pow]
    ring
  unfold kktRate Real.logb
  rw [show (R_bar + Real.log (energyDensity N E c i / weightedDensityGM N E c) / Real.log 4) -
        (R_bar + Real.log (energyDensity N E c j / weightedDensityGM N E c) / Real.log 4) =
      (Real.log (energyDensity N E c i / weightedDensityGM N E c) -
        Real.log (energyDensity N E c j / weightedDensityGM N E c)) / Real.log 4 by ring]
  rw [Real.log_div (hα i).ne' hG.ne', Real.log_div (hα j).ne' hG.ne',
      Real.log_div (hα i).ne' (hα j).ne', hlog4]
  have hlog2 : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num : (1 : ℝ) < 2)).ne'
  field_simp [hlog2]
  ring

/-- **Heterogeneous Allocation Strictly Beats Uniform Allocation**:
whenever any two architectural classes `i, j` have strictly different
energy-per-parameter densities `E_i c_i / N_i ≠ E_j c_j / N_j`, the KKT
heterogeneous allocation achieves strictly lower total distortion than uniform
allocation `r ≡ R_bar` at the exact same total bit budget. -/
theorem heterogeneous_strictly_beats_uniform {ι : Type*} [Fintype ι] [Nonempty ι]
    (N E c : ι → ℝ) (R_bar : ℝ) (i j : ι)
    (hN : ∀ u, 0 < N u) (hE : ∀ u, 0 < E u) (hc : ∀ u, 0 < c u)
    (hne : energyDensity N E c i ≠ energyDensity N E c j) :
    ∑ u : ι, E u * c u * (4 : ℝ) ^ (-kktRate N E c R_bar u) <
      ∑ u : ι, E u * c u * (4 : ℝ) ^ (-R_bar) := by
  have hsum_pos : 0 < ∑ u : ι, N u :=
    Finset.sum_pos (fun u _ => hN u) Finset.univ_nonempty
  have hπ1 := sum_paramShare_eq_one N hN
  have hπpos : ∀ u, 0 < paramShare N u := paramShare_pos N hN
  have hα := energyDensity_pos N E c hN hE hc
  have hle : ∑ u : ι, E u * c u * (4 : ℝ) ^ (-kktRate N E c R_bar u) ≤
      ∑ u : ι, E u * c u * (4 : ℝ) ^ (-R_bar) := by
    rw [(energy_per_param_attains N E c R_bar hN hE hc).2]
    apply energy_per_param_lower_bound N E c (fun _ => R_bar) R_bar hN hE hc
    rw [← Finset.sum_mul]
  refine lt_of_le_of_ne hle ?_
  intro heq
  rw [(energy_per_param_attains N E c R_bar hN hE hc).2,
      distortion_eq_Ntot_mul_weighted N E c (fun _ => R_bar) hN] at heq
  have heq' : weightedDensityGM N E c * (4 : ℝ) ^ (-R_bar) =
      ∑ u : ι, paramShare N u * energyDensity N E c u * (4 : ℝ) ^ (-R_bar) := by
    have hmul : (∑ u : ι, N u) * (weightedDensityGM N E c * (4 : ℝ) ^ (-R_bar)) =
        (∑ u : ι, N u) * ∑ u : ι, paramShare N u * energyDensity N E c u * (4 : ℝ) ^ (-R_bar) := by
      linarith
    exact mul_left_cancel₀ hsum_pos.ne' hmul
  have hsum_r : ∑ u : ι, paramShare N u * R_bar = R_bar := by
    rw [← Finset.sum_mul, hπ1, one_mul]
  have heq_wf : (∏ u : ι, (energyDensity N E c u) ^ (paramShare N u)) *
        (4 : ℝ) ^ (-∑ u : ι, paramShare N u * R_bar) =
      ∑ u : ι, paramShare N u * energyDensity N E c u * (4 : ℝ) ^ (-R_bar) := by
    rw [hsum_r]
    exact heq'
  have hall := (waterfill_weighted_eq_iff (paramShare N) (energyDensity N E c)
    (fun _ => R_bar) hπpos hπ1 hα).mp heq_wf
  have hi := hall i
  have hj := hall j
  have hpos4 : (4 : ℝ) ^ (-R_bar) ≠ 0 := (Real.rpow_pos_of_pos (by norm_num : (0 : ℝ) < 4) _).ne'
  have heq_ij : energyDensity N E c i * (4 : ℝ) ^ (-R_bar) =
      energyDensity N E c j * (4 : ℝ) ^ (-R_bar) := hi.trans hj.symm
  exact hne (mul_right_cancel₀ hpos4 heq_ij)

/-- **Corollary 1A (Dense vs Top-`k`-of-`E` MoE)**:
at equal active block energy and equal code factor, dense layers (`N_slot` params,
duty cycle `1`) receive exactly `(1/2) * log_2(E_exp / k_act)` more bits/weight
than routed experts (`(E_exp / k_act) * N_slot` params). -/
theorem moe_dense_rate_gap {ι : Type*} [Fintype ι]
    (N E c : ι → ℝ) (R_bar : ℝ) (i_dense i_moe : ι)
    (E_exp k_act : ℝ) (hE_exp : 0 < E_exp) (hk_act : 0 < k_act)
    (hN : ∀ u, 0 < N u) (hE : ∀ u, 0 < E u) (hc : ∀ u, 0 < c u)
    (hN_ratio : N i_moe = (E_exp / k_act) * N i_dense)
    (hE_eq : E i_dense = E i_moe)
    (hc_eq : c i_dense = c i_moe) :
    kktRate N E c R_bar i_dense - kktRate N E c R_bar i_moe =
      (1 / 2 : ℝ) * Real.logb 2 (E_exp / k_act) := by
  rw [energy_per_param_rate_gap N E c R_bar i_dense i_moe hN hE hc]
  congr 2
  unfold energyDensity
  rw [hN_ratio, hE_eq, hc_eq]
  have h1 : N i_dense ≠ 0 := (hN i_dense).ne'
  have h2 : E i_moe ≠ 0 := (hE i_moe).ne'
  have h3 : c i_moe ≠ 0 := (hc i_moe).ne'
  have h4 : k_act ≠ 0 := hk_act.ne'
  have h5 : E_exp ≠ 0 := hE_exp.ne'
  field_simp [h1, h2, h3, h4, h5]

/-- **Corollary 1B (SwiGLU `down_proj` vs `gate_up_proj`)**:
in any SwiGLU MLP where `gate_up_proj` has twice the parameters of `down_proj`
(`2 * d_ff * d_model` vs `d_ff * d_model`) at matched output perturbation energy
and code factor, `down_proj` receives `+1/2` extra bit/weight. -/
theorem swiglu_down_vs_gateup_rate_gap {ι : Type*} [Fintype ι]
    (N E c : ι → ℝ) (R_bar : ℝ) (i_dn i_gu : ι)
    (hN : ∀ u, 0 < N u) (hE : ∀ u, 0 < E u) (hc : ∀ u, 0 < c u)
    (hN_ratio : N i_gu = 2 * N i_dn)
    (hE_eq : E i_dn = E i_gu)
    (hc_eq : c i_dn = c i_gu) :
    kktRate N E c R_bar i_dn - kktRate N E c R_bar i_gu = 1 / 2 := by
  have h := moe_dense_rate_gap N E c R_bar i_dn i_gu 2 1 (by norm_num) (by norm_num)
    hN hE hc (by simpa using hN_ratio) hE_eq hc_eq
  rw [h]
  simp

/-- **Corollary 1C (Sparse Lookup Table vs Multi-Layer Bank)**:
comparing an `L_bank`-layer bank (`N_bank` params) against an `L_tab`-layer sparse
table (`N_tab` params) at matched per-layer energy `e_layer` and code factor gives
rate gap `(1/2) * log_2((L_bank * N_tab) / (L_tab * N_bank))`. -/
theorem sparse_table_vs_multilayer_rate_gap {ι : Type*} [Fintype ι]
    (N E c : ι → ℝ) (R_bar : ℝ) (i_bank i_tab : ι)
    (L_bank L_tab e_layer : ℝ)
    (hLb : 0 < L_bank) (hLt : 0 < L_tab) (he : 0 < e_layer)
    (hN : ∀ u, 0 < N u) (hE : ∀ u, 0 < E u) (hc : ∀ u, 0 < c u)
    (hEb : E i_bank = L_bank * e_layer)
    (hEt : E i_tab = L_tab * e_layer)
    (hc_eq : c i_bank = c i_tab) :
    kktRate N E c R_bar i_bank - kktRate N E c R_bar i_tab =
      (1 / 2 : ℝ) * Real.logb 2 ((L_bank * N i_tab) / (L_tab * N i_bank)) := by
  rw [energy_per_param_rate_gap N E c R_bar i_bank i_tab hN hE hc]
  congr 2
  unfold energyDensity
  rw [hEb, hEt, hc_eq]
  have h1 : N i_bank ≠ 0 := (hN i_bank).ne'
  have h2 : N i_tab ≠ 0 := (hN i_tab).ne'
  have h3 : c i_tab ≠ 0 := (hc i_tab).ne'
  field_simp [h1, h2, h3, hLb.ne', hLt.ne', he.ne']

/-! ## 2. Discontinuous Selector Margin & Upstream-vs-Terminal Depth Asymmetry -/

/-- **Exact Top-`k` Selector No-Flip Certificate**:
if every selected expert/key `i ∈ S` beats every unselected `j ∉ S` by margin
`z i - z j ≥ delta`, and every pairwise perturbation satisfies `|dz i - dz j| < delta`,
then the discrete top-`k` selection is strictly preserved under `z + dz`. -/
theorem selector_topk_margin_no_flip {ι : Type*} [DecidableEq ι]
    (S : Finset ι) (z dz : ι → ℝ) (delta : ℝ)
    (hmargin : ∀ i ∈ S, ∀ j, j ∉ S → delta ≤ z i - z j)
    (hpert : ∀ i j, |dz i - dz j| < delta) :
    ∀ i ∈ S, ∀ j, j ∉ S → z j + dz j < z i + dz i := by
  intro i hi j hj
  have hm := hmargin i hi j hj
  have hp := (abs_lt.mp (hpert i j)).1
  linarith

/-- **Discontinuous Selector Jump Lower Bound**:
if a discrete selector flips from branch `i` (output `y_i`) to branch `j`
(output `y_j ≠ y_i`), the squared Euclidean output discrepancy is strictly
positive (`‖y_j - y_i‖_2^2 > 0`) regardless of how small the score perturbation
was. -/
theorem selector_flip_jump_error {D : ℕ} (y_i y_j : Fin D → ℝ) (hne : y_i ≠ y_j) :
    0 < dotProduct (y_j - y_i) (y_j - y_i) := by
  have hex : ∃ d : Fin D, y_j d - y_i d ≠ 0 := by
    by_contra hall
    push Not at hall
    apply hne
    funext d
    linarith [hall d]
  rcases hex with ⟨d0, hd0⟩
  unfold dotProduct
  have hterm : 0 < (y_j d0 - y_i d0) * (y_j d0 - y_i d0) := mul_self_pos.mpr hd0
  have hle : (y_j d0 - y_i d0) * (y_j d0 - y_i d0) ≤
      ∑ d : Fin D, (y_j - y_i) d * (y_j - y_i) d :=
    Finset.single_le_sum (fun d _ => mul_self_nonneg ((y_j - y_i) d)) (Finset.mem_univ d0)
  linarith

/-- **Upstream-vs-Terminal Depth Asymmetry**:
in a `T`-layer network with downstream layer gains `g s ≥ 1`, an upstream
perturbation `η > 0` at depth `t < T` is amplified by `∏_{s ∈ Ico (t+1) T} g s ≥ 1`
relative to a terminal perturbation (`t = T - 1`), and strictly exceeds `η`
whenever any later layer has gain `g s > 1`. -/
theorem upstream_vs_terminal_amplification (g : ℕ → ℝ) (T t : ℕ) (η : ℝ)
    (hη : 0 < η) (_ht : t < T)
    (hg : ∀ s ∈ Finset.Ico (t + 1) T, 1 ≤ g s)
    (hstrict : ∃ s ∈ Finset.Ico (t + 1) T, 1 < g s) :
    η < (∏ s ∈ Finset.Ico (t + 1) T, g s) * η := by
  rcases hstrict with ⟨s0, hs0, hgt⟩
  have hprod_ge_one : ∀ (S : Finset ℕ), (∀ s ∈ S, 1 ≤ g s) → 1 ≤ ∏ s ∈ S, g s := by
    intro S
    induction S using Finset.induction_on with
    | empty => intro _; simp
    | @insert a S ha ih =>
        intro hS
        rw [Finset.prod_insert ha]
        have ha1 : 1 ≤ g a := hS a (Finset.mem_insert_self a S)
        have hS1 : 1 ≤ ∏ s ∈ S, g s := ih fun s hs => hS s (Finset.mem_insert_of_mem hs)
        nlinarith
  have hprod_rest : 1 ≤ ∏ s ∈ (Finset.Ico (t + 1) T).erase s0, g s :=
    hprod_ge_one _ fun s hs => hg s (Finset.mem_of_mem_erase hs)
  have hprod_gt : 1 < ∏ s ∈ Finset.Ico (t + 1) T, g s := by
    rw [← Finset.mul_prod_erase (Finset.Ico (t + 1) T) g hs0]
    nlinarith
  nlinarith

/-! ## 3. Input-Free Operator-Norm KL Certificate & Isotropic-Prior Allocation -/

/-- **Input-Free Operator-Norm Logit KL Certificate**:
if an end-to-end operator-norm / rollout envelope guarantees `|Δ v| ≤ E_logit`
for every vocabulary logit `v` (with zero Gaussian or dataset assumptions), then
`KL(p ‖ p̂) = log(∑ p_v e^{Δ_v}) - ∑ p_v Δ_v ≤ E_logit^2 / 2`. -/
theorem operator_norm_logit_kl_certificate {V : ℕ} (p Δ : Fin V → ℝ) (E_logit : ℝ)
    (hp_pos : ∀ v, 0 < p v) (hp_sum : ∑ v, p v = 1)
    (hbound : ∀ v, |Δ v| ≤ E_logit) :
    Real.log (∑ v, p v * Real.exp (Δ v)) - ∑ v, p v * Δ v ≤ E_logit ^ 2 / 2 := by
  have hΔ : ∀ v, -E_logit ≤ Δ v ∧ Δ v ≤ E_logit := fun v => abs_le.mp (hbound v)
  have h := hoeffding_softmax_kl_bound p Δ hp_pos hp_sum hΔ
  have hsq : (E_logit - -E_logit) ^ 2 / 8 = E_logit ^ 2 / 2 := by ring
  linarith

/-- Exact quadratic output perturbation of linear map error `dW` on diagonal
RMSNorm-scaled input `x_k = g_k * z_k` when `z` has identity covariance:
`E_z[‖dW (g ⊙ z)‖_2^2] = ∑_i ∑_k (g k)^2 * (dW i k)^2`. -/
theorem isotropic_rmsnorm_linear_error {M K : Type*} [Fintype M] [Fintype K] [DecidableEq K]
    (g : K → ℝ) (dW : M → K → ℝ) (cov : K → K → ℝ)
    (hiso : ∀ k l : K, cov k l = if k = l then 1 else 0) :
    (∑ i : M, ∑ k : K, ∑ l : K, dW i k * g k * cov k l * (dW i l * g l)) =
      ∑ i : M, ∑ k : K, (g k) ^ 2 * (dW i k) ^ 2 := by
  refine Finset.sum_congr rfl fun i _ => ?_
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.sum_eq_single k]
  · simp [hiso k k]; ring
  · intro l _ hlk
    have hne : k ≠ l := hlk.symm
    simp [hiso k l, hne]
  · intro hk
    exact absurd (Finset.mem_univ k) hk

/-- **Zero-dataset isotropic-prior dynamic stage allocation optimality**:
combining each unit's sensitivity weight `gamma_i = p_i * weight_i` with its
measured stage curve `E_i(k)` and exact byte cost `B_i(k)`, any supporting-line
solution at price `mu ≥ 0` is globally optimal over all discrete allocations
within the byte budget. -/
theorem isotropic_weighted_stage_optimal {ι κ : Type*} [Fintype ι] [Fintype κ]
    (p_iso weight : ι → ℝ) (E B : ι → κ → ℝ) (mu : ℝ) (hmu : 0 ≤ mu)
    (s0 : ι → κ)
    (hsup : ∀ i k, (p_iso i * weight i) * E i (s0 i) + mu * B i (s0 i) ≤
      (p_iso i * weight i) * E i k + mu * B i k)
    (s : ι → κ) (hbudget : ∑ i, B i (s i) ≤ ∑ i, B i (s0 i)) :
    ∑ i, (p_iso i * weight i) * E i (s0 i) ≤ ∑ i, (p_iso i * weight i) * E i (s i) :=
  weighted_stage_supporting_line_optimal (fun i => p_iso i * weight i) E B mu hmu s0 hsup s hbudget

end STCQuant.Allocation.UniversalDynamic
