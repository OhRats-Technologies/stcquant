import STCQuant.ANFBitplaneTrellis
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-! # Zero-Carry Chunk-Parallel & Multi-Stage Residual F2BP Bounds

Formalizes the two mechanisms behind the Qwen4-35B-A3B F2BP breakthroughs:

1. `zero_carry_chunk_excess_bound`: pinning `s_0 = 0` at every chunk boundary of
   length `D_c` pays `0` boundary-carry bits and bounds the mean per-step MSE by
   `d_ss + (ν / D_c) * (d_init - d_ss)` whenever the first `ν` transient steps have
   MSE `≤ d_init` and the remaining `D_c - ν` steady steps have MSE `≤ d_ss`.
2. `zero_carry_strict_depth_reduction`: splitting `K = C * D_c` into `C ≥ 2`
   independent chunks strictly reduces sequential critical-path depth `D_c < K`.
3. `residual_f2bp_geometric_decay`: cascading `S` residual F2BP stages with per-stage
   NMSE contraction `≤ ρ` contracts total residual energy geometrically to `≤ ρ^S * E_0`.
4. `residual_f2bp_dot_exact`: the inner product of an `S`-stage `P`-plane residual
   F2BP weight with activation `x` equals the weighted sum of `S * P` binary `mma.b1`
   plane dot products, preserving lookup-free execution.
-/

namespace STCQuant.ZeroCarryResidualF2BP

open scoped BigOperators
open Finset
open STCQuant.ANFBitplaneTrellis

/-- **Zero-carry chunk-parallel transient MSE bound**:
If a chunk of length `D_c > 0` has `ν ≤ D_c` boundary-startup steps with error `≤ d_init`
and `D_c - ν` steady-state steps with error `≤ d_ss`, then the average chunk error is at
most `d_ss + (ν / D_c) * (d_init - d_ss)` with zero stored boundary-carry bits. -/
theorem zero_carry_chunk_excess_bound (D_c ν : ℕ) (d_init d_ss err_total : ℝ)
    (hDc : 0 < D_c) (hν : ν ≤ D_c)
    (herr : err_total ≤ (ν : ℝ) * d_init + ((D_c - ν : ℕ) : ℝ) * d_ss) :
    err_total / (D_c : ℝ) ≤ d_ss + ((ν : ℝ) / (D_c : ℝ)) * (d_init - d_ss) := by
  have hDc_pos : (0 : ℝ) < (D_c : ℝ) := by exact_mod_cast hDc
  have hsub : ((D_c - ν : ℕ) : ℝ) = (D_c : ℝ) - (ν : ℝ) := Nat.cast_sub hν
  rw [hsub] at herr
  rw [div_le_iff₀ hDc_pos]
  have hrhs : (d_ss + ((ν : ℝ) / (D_c : ℝ)) * (d_init - d_ss)) * (D_c : ℝ) =
      (ν : ℝ) * d_init + ((D_c : ℝ) - (ν : ℝ)) * d_ss := by
    field_simp
    ring
  linarith

/-- **Strict sequential-depth reduction from zero-carry chunking**:
Partitioning a row of length `K = C * D_c` into `C ≥ 2` independent chunks of length
`D_c > 0` strictly reduces critical-path depth (`D_c < K`). -/
theorem zero_carry_strict_depth_reduction (C D_c : ℕ) (hC : 2 ≤ C) (hDc : 0 < D_c) :
    D_c < C * D_c := by
  calc
    D_c = 1 * D_c := (Nat.one_mul D_c).symm
    _ < C * D_c := Nat.mul_lt_mul_of_pos_right (by omega) hDc

/-- **Geometric NMSE contraction of `S`-stage residual F2BP**:
If each residual stage `k` satisfies `E (k + 1) ≤ ρ * E k` with `0 ≤ ρ`, then after `S`
stages the residual energy satisfies `E S ≤ ρ ^ S * E 0`. -/
theorem residual_f2bp_geometric_decay (E : ℕ → ℝ) (ρ : ℝ) (hρ : 0 ≤ ρ)
    (hstep : ∀ k, E (k + 1) ≤ ρ * E k) :
    ∀ S : ℕ, E S ≤ ρ ^ S * E 0
  | 0 => by simp
  | S + 1 => by
      have ih := residual_f2bp_geometric_decay E ρ hρ hstep S
      calc
        E (S + 1) ≤ ρ * E S := hstep S
        _ ≤ ρ * (ρ ^ S * E 0) := mul_le_mul_of_nonneg_left ih hρ
        _ = ρ ^ (S + 1) * E 0 := by rw [pow_succ']; ring

/-- **Exact `S * P`-plane `mma.b1` inner product for `S`-stage residual F2BP**:
Cascading `S` residual stages of `P`-plane F2BP weights with stage scales `α s`
preserves exact lookup-free binary plane dot-product linearity. -/
theorem residual_f2bp_dot_exact {ι Ω : Type*} [Fintype ι] {S P : ℕ}
    (α : Fin S → ℝ) (c : Fin S → Fin P → ℝ) (f : Fin S → Fin P → Ω → Bool)
    (state : Fin S → ι → Ω) (x : ι → ℝ) :
    (∑ i : ι, (∑ s : Fin S, α s * anfWeight (c s) (f s) (state s i)) * x i) =
      ∑ s : Fin S, α s * ∑ m : Fin P, c s m * ∑ i : ι, chi (f s m (state s i)) * x i := by
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  have hrew : (∑ i : ι, α s * anfWeight (c s) (f s) (state s i) * x i) =
      α s * ∑ i : ι, anfWeight (c s) (f s) (state s i) * x i := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [hrew, anf_plane_dot_exact Finset.univ (c s) (f s) (state s) x]

end STCQuant.ZeroCarryResidualF2BP
