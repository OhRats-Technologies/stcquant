import Mathlib
import STCQuant.DecodeFusion
import STCQuant.MTPSpec
import STCQuant.DraftPolicy
import STCQuant.ScoutLevers

/-!
# Exact invariants for tensor-core multi-token verify, tree branching, and Pillar 3 fusions

This module formalizes the algebraic identities behind:

* **Exact int8-to-BF16 embedding (`int8_exact_bf16_mantissa`)**: every integer in
  `[-128, 128]` has an exact radix-2 floating representation with an 8-bit significand
  (1 implicit + 7 explicit bits), so converting per-row symmetric int8 weights to BF16
  in registers before `mma.m16n8k16.f32.bf16` adds zero quantization error.
* **Batched weight-sharing GEMM (`batched_gemv_eq`, `gemv_k_perm`, `gemv_splitk_sum`)**:
  streaming int8 weight rows once across `T` tokens, permuting K-chunks across lanes, and
  splitting K across warps preserve exact real inner products.
* **Two-branch tree verification (`tree_verify_two_branch_exact`, `branch_worthwhile_iff`)**:
  verifying a primary draft chain plus an alternate depth-1 branch preserves exact greedy
  equivalence to the target model, and adding a branch strictly lowers ms/token iff its
  marginal yield `dE / dC` strictly exceeds the unbranched throughput `E / C`.
* **Pillar 3 exact fusions (`inject_norm_group_local`, `moe_two_stream_independent`)**:
  fusing group RMSNorm into its `hc_inject` producer is group-local and exact; running
  `shared_expert` concurrently with `router + routed_experts` on a second stream preserves
  the MoE output because both paths read `hs` without mutating it.
-/
namespace STCQuant.TensorVerify

open Finset
open STCQuant.DecodeFusion
open STCQuant.MTPSpec
open STCQuant.ScoutLevers

section BF16Exact

/-- A real value is exactly representable with a `p`-bit signed integer significand
and binary exponent `e : ℤ` when it equals `m * 2^e` with `|m| < 2^p`. BF16 has
`p = 8` (1 implicit + 7 explicit significand bits). -/
def ExactRadix2 (p : ℕ) (x : ℝ) : Prop :=
  ∃ (m : ℤ) (e : ℤ), |m| < (2 : ℤ) ^ p ∧ x = (m : ℝ) * (2 : ℝ) ^ e

/-- Every symmetric int8 weight `z ∈ [-127, 127]` (indeed every `z` with `|z| ≤ 128`)
is exactly representable with an 8-bit significand (BF16), incurring zero conversion
rounding error. -/
theorem int8_exact_bf16_mantissa (z : ℤ) (hlo : -128 ≤ z) (hhi : z ≤ 128) :
    ExactRadix2 8 (z : ℝ) := by
  refine ⟨z, 0, ?_, by simp⟩
  have habs : |z| ≤ 128 := abs_le.mpr ⟨hlo, hhi⟩
  norm_num
  omega

/-- Exactness holds specifically for the symmetric int8 weight range `[-127, 127]`. -/
theorem sym_int8_exact_bf16 (z : ℤ) (hlo : -127 ≤ z) (hhi : z ≤ 127) :
    ExactRadix2 8 (z : ℝ) :=
  int8_exact_bf16_mantissa z (by omega) (by omega)

end BF16Exact

section BatchedGemm

variable {R K T S : Type*} [Fintype K]

/-- Multi-token scaled GEMM sharing one weight matrix `W` and per-row scale `s`. -/
def batchedGemv (W : R → K → ℝ) (s : R → ℝ) (X : T → K → ℝ) (t : T) (r : R) : ℝ :=
  s r * gemv W (X t) r

/-- Streaming `W` once across `T` tokens equals evaluating each token's GEMV independently. -/
theorem batched_gemv_eq (W : R → K → ℝ) (s : R → ℝ) (X : T → K → ℝ) (t : T) (r : R) :
    batchedGemv W s X t r = s r * ∑ k, W r k * X t k := rfl

/-- Permuting the K reduction order (for example, lane-strided `uint4` K-chunks in
`dense_int8_bf16mma_kernel`) leaves the real GEMV exact. -/
theorem gemv_k_perm (W : R → K → ℝ) (x : K → ℝ) (e : Equiv.Perm K) (r : R) :
    gemv (fun r' k => W r' (e k)) (fun k => x (e k)) r = gemv W x r := by
  unfold gemv
  exact Equiv.sum_comp e (fun k => W r k * x k)

/-- Splitting K across slices `slice : K → S` (as in `splitk2` / `splitk4`) and summing
the slice partials reproduces the full row dot product. -/
theorem gemv_splitk_sum [Fintype S] [DecidableEq S]
    (W : R → K → ℝ) (x : K → ℝ) (slice : K → S) (r : R) :
    ∑ u : S, ∑ k ∈ univ.filter (fun k => slice k = u), W r k * x k = gemv W x r := by
  unfold gemv
  exact Finset.sum_fiberwise univ slice (fun k => W r k * x k)

end BatchedGemm

section TreeVerify

variable {Token State : Type*} [DecidableEq Token]

/-- Two-branch greedy verification at depth 1: given a primary draft chain `d₁ :: ds₁`
and an alternate branch `d₂ :: ds₂` (from the runner-up token at depth 1), verify the
primary branch if `d₁` matches `target s`; otherwise verify the alternate branch if `d₂`
matches `target s`; otherwise emit `[target s]` and advance once. -/
def verifyTwoBranch (target : State → Token) (advance : State → Token → State)
    (d₁ : Token) (ds₁ : List Token) (d₂ : Token) (ds₂ : List Token) (s : State) :
    List Token × State :=
  let t := target s
  if d₁ = t then
    let r := verify target advance ds₁ (advance s t)
    (t :: r.1, r.2)
  else if d₂ = t then
    let r := verify target advance ds₂ (advance s t)
    (t :: r.1, r.2)
  else
    ([t], advance s t)

/-- **Two-branch tree verification is greedy-exact.** Regardless of how the primary and
alternate draft branches are proposed (including from a lossy cell-probed draft head),
the emitted tokens form a nonempty prefix of the target model's greedy continuation and
the resulting state matches that prefix. -/
theorem tree_verify_two_branch_exact (target : State → Token) (advance : State → Token → State)
    (d₁ : Token) (ds₁ : List Token) (d₂ : Token) (ds₂ : List Token) (s : State) :
    let r := verifyTwoBranch target advance d₁ ds₁ d₂ ds₂ s
    r.1 = greedyTake target advance s r.1.length ∧
      r.2 = greedyState target advance s r.1.length ∧
      1 ≤ r.1.length := by
  unfold verifyTwoBranch
  by_cases h1 : d₁ = target s
  · simp only [h1, ite_true]
    have hm := verify_matches_greedy target advance ds₁ (advance s (target s))
    simp only at hm
    obtain ⟨hpref, hstate, _⟩ := hm
    refine ⟨?_, ?_, by simp⟩
    · change target s :: (verify target advance ds₁ (advance s (target s))).1 =
        greedyTake target advance s
          ((verify target advance ds₁ (advance s (target s))).1.length + 1)
      rw [greedyTake, ← hpref]
    · change (verify target advance ds₁ (advance s (target s))).2 =
        greedyState target advance s
          ((verify target advance ds₁ (advance s (target s))).1.length + 1)
      rw [greedyState, ← hstate]
  · simp only [h1, ite_false]
    by_cases h2 : d₂ = target s
    · simp only [h2, ite_true]
      have hm := verify_matches_greedy target advance ds₂ (advance s (target s))
      simp only at hm
      obtain ⟨hpref, hstate, _⟩ := hm
      refine ⟨?_, ?_, by simp⟩
      · change target s :: (verify target advance ds₂ (advance s (target s))).1 =
          greedyTake target advance s
            ((verify target advance ds₂ (advance s (target s))).1.length + 1)
        rw [greedyTake, ← hpref]
      · change (verify target advance ds₂ (advance s (target s))).2 =
          greedyState target advance s
            ((verify target advance ds₂ (advance s (target s))).1.length + 1)
        rw [greedyState, ← hstate]
    · simp only [h2, ite_false]
      exact ⟨rfl, rfl, le_rfl⟩

/-- **Marginal profitability criterion for speculative branching (Dinkelbach form).**
Starting from expected tokens `E` and cycle cost `C > 0`, adding a speculative branch
with positive extra cost `dC > 0` and extra expected tokens `dE` strictly improves
tokens per unit cost iff `dE / dC > E / C`. Equivalently, when `dE / dC ≤ E / C`, the
extra branch cannot beat the unbranched policy. -/
theorem branch_worthwhile_iff (E C dE dC : ℝ) (hC : 0 < C) (hdC : 0 < dC) :
    (E + dE) / (C + dC) > E / C ↔ dE / dC > E / C := by
  have hCdC : 0 < C + dC := add_pos hC hdC
  rw [gt_iff_lt, gt_iff_lt, div_lt_div_iff₀ hC hCdC, div_lt_div_iff₀ hC hdC]
  constructor <;> intro h <;> nlinarith

end TreeVerify

section Pillar3Fusions

variable {Γ I : Type*} [Fintype I]

/-- Group-normalized output produced directly from `hyperInject x hs w` on stream `g`. -/
noncomputable def injectGroupNorm (x : Γ → I → ℝ) (hs : I → ℝ) (w : Γ → ℝ)
    (nw : Γ → I → ℝ) (eps : ℝ) (Hd : ℝ) (g : Γ) (i : I) : ℝ :=
  let out := hyperInject x hs w g
  let rs := ((∑ j, (out j) ^ 2) / Hd + eps) ^ (-(1 / 2 : ℝ))
  (out i * rs) * (1 + nw g i)

/-- **Producer-side `hc_inject_norm` is group-local**: changing inputs or norm weights
on other streams `g' ≠ g` does not affect stream `g`'s normalized output, so launching
one CTA per stream `g` computes both `OUT g` and `HN g` in registers with zero
cross-stream synchronization. -/
theorem inject_norm_group_local (x x' : Γ → I → ℝ) (hs : I → ℝ) (w w' : Γ → ℝ)
    (nw nw' : Γ → I → ℝ) (eps Hd : ℝ) (g : Γ)
    (hx : ∀ i, x' g i = x g i) (hw : w' g = w g) (hnw : ∀ i, nw' g i = nw g i) (i : I) :
    injectGroupNorm x' hs w' nw' eps Hd g i = injectGroupNorm x hs w nw eps Hd g i := by
  dsimp only [injectGroupNorm, hyperInject]
  have hsum : (∑ j : I, (x' g j + hs j * w' g) ^ 2) = ∑ j : I, (x g j + hs j * w g) ^ 2 := by
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hx j, hw]
  rw [hsum, hx i, hw, hnw i]

/-- **Two-stream MoE independence**: given pure maps `shared : X → Y`, `gate : X → R`,
and `routed : X → Y` reading the same activation `x`, combining them after evaluating
`shared`/`gate` and `routed` in either order (or concurrently on disjoint streams) yields
the exact same result. -/
theorem moe_two_stream_independent {X Y R : Type*}
    (shared : X → Y) (gate : X → R) (routed : X → Y) (combine : Y → Y → R → Y) (x : X) :
    (let (s, g) := (shared x, gate x); let r := routed x; combine r s g) =
      (let r := routed x; let (s, g) := (shared x, gate x); combine r s g) := rfl

end Pillar3Fusions

end STCQuant.TensorVerify
