import STCQuant.F2BPPareto
import STCQuant.AutonomousBudget
import STCQuant.UncodedChunkBreakthrough
import STCQuant.ChunkParallelBreakthrough
import STCQuant.ZeroCarryResidualF2BP
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-! # F2BP hyperparameter derivation and Pareto decoupling

Separates the F2BP codec parameters into three classes:

1. **Algebraically determined parameters** such as the bit-plane storage rate
   and the uncoded window / state relationship (`winLen nu = 2 * (nu + 1)`).
2. **Parameters on the storage / decode / encode / distortion Pareto wall**:
   - The zero-carry chunk length `D_c` has a closed-form scalarized optimum
     from the transient error bound `d_ss + (nu / D_c) * (d_init - d_ss)` and
     a linear depth price. The optimum is independent of `d_ss`.
   - The residual stage count `S` has a closed-form minimum for any target
     distortion budget when `0 < rho < 1`.
3. **Source-dependent codebook tables** (masks, levels, RHT seed), which are
   not determined by architecture dimensions alone.
-/

namespace STCQuant.F2BP.ParameterCollapse

open STCQuant.F2BPPareto
open STCQuant.AutonomousBudget
open STCQuant.UncodedChunkBreakthrough
open STCQuant.ZeroCarryResidualF2BP

/-! ## Rate arithmetic: plane bits plus row-scale overhead -/

/-- Effective bits per weight of an `S`-stage F2BP tensor with `payload_bits`
stored payload bits per stage (2 for A/C) and a `scale_bits` scale per
`K`-weight row. -/
theorem f2bp_rate_formula (payload_bits scale_bits K S : ℕ) (hK : 0 < K) :
    (S : ℚ) * (payload_bits + (scale_bits : ℚ) / K) =
      ((S * payload_bits : ℕ) * K + S * scale_bits : ℚ) / K := by
  have hKq : (K : ℚ) ≠ 0 := by exact_mod_cast hK.ne'
  push_cast
  field_simp [hKq]

/-- Routed expert rate from the two F2BP bit planes and fp16 row scales:
the gate/up matrices have `K = 2048`, down matrices `K = 512`, and the
element-weighted mixed rate is `2.015625` bits/weight, matching the manifest. -/
theorem routed_rate_from_planes_and_scale :
    ((1024 * 2048 : ℚ) * (2 + 16 / 2048) +
        (2048 * 512 : ℚ) * (2 + 16 / 512)) /
      ((1024 * 2048 : ℚ) + (2048 * 512 : ℚ)) = 2.015625 := by
  norm_num

/-- Engram rate from the two F2BP bit planes and fp16 row scales at `K = 128`
is `2.125` bits/weight, matching the manifest. -/
theorem engram_rate_from_planes_and_scale :
    (2 : ℚ) + 16 / 128 = 2.125 := by
  norm_num

/-! ## Uncoded window/state collapse and attainment -/

/-- The `P` effective coordinates of an uncoded-one-bit code with state bits
`nu = P - 2`: plane 0 uses the uncoded position 1, and planes `m > 0` use the
`P - 1` even coded positions `0, 2, ..., 2*(P-2)`. -/
private def minimalCoord {P : ℕ} (hP : 2 ≤ P) (m : Fin P) :
    Fin (winLen (P - 2)) :=
  if hm : m.val = 0 then uncodedPos (P - 2)
  else ⟨2 * (m.val - 1), by
    have hlt := m.isLt
    unfold winLen
    omega⟩

private lemma minimalCoord_val_zero {P : ℕ} (hP : 2 ≤ P) :
    (minimalCoord hP ⟨0, by omega⟩).val = 1 := by
  simp [minimalCoord, uncodedPos]

private lemma minimalCoord_val_pos {P : ℕ} (hP : 2 ≤ P) (m : Fin P) (hm : m.val ≠ 0) :
    (minimalCoord hP m).val = 2 * (m.val - 1) := by
  simp [minimalCoord, hm]

private lemma minimalCoord_injective {P : ℕ} (hP : 2 ≤ P) :
    Function.Injective (minimalCoord hP) := by
  intro a b h
  by_cases ha : a.val = 0 <;> by_cases hb : b.val = 0
  · apply Fin.ext
    omega
  · exfalso
    have hca : (minimalCoord hP a).val = 1 := by
      have ha0 : a = ⟨0, by omega⟩ := Fin.ext ha
      rw [ha0]
      exact minimalCoord_val_zero hP
    have hcb : (minimalCoord hP b).val = 2 * (b.val - 1) :=
      minimalCoord_val_pos hP b hb
    have hv := congrArg Fin.val h
    rw [hca, hcb] at hv
    omega
  · exfalso
    have hca : (minimalCoord hP a).val = 2 * (a.val - 1) :=
      minimalCoord_val_pos hP a ha
    have hcb : (minimalCoord hP b).val = 1 := by
      have hb0 : b = ⟨0, by omega⟩ := Fin.ext hb
      rw [hb0]
      exact minimalCoord_val_zero hP
    have hv := congrArg Fin.val h
    rw [hca, hcb] at hv
    omega
  · apply Fin.ext
    have hv := congrArg Fin.val h
    rw [minimalCoord_val_pos hP a ha, minimalCoord_val_pos hP b hb] at hv
    omega

/-- Coordinate-projection mask family on the `P` effective coordinates. -/
private def minimalMask {P : ℕ} (hP : 2 ≤ P) :
    Fin P -> Fin (winLen (P - 2)) -> ZMod 2 :=
  fun m j => if j = minimalCoord hP m then 1 else 0

private lemma minimalMask_uncoded {P : ℕ} (hP : 2 ≤ P) :
    UncodedMasks ⟨0, by omega⟩ (minimalMask hP) := by
  constructor
  · intro m j h1 hodd
    by_cases hm : m.val = 0
    · -- coordinate is position 1, not j
      have hcoord : (minimalCoord hP m).val = 1 := by
        have hm0 : m = ⟨0, by omega⟩ := Fin.ext hm
        rw [hm0]
        exact minimalCoord_val_zero hP
      have hne : j ≠ minimalCoord hP m := by
        intro h
        have hv := congrArg Fin.val h
        omega
      simp [minimalMask, hne]
    · have hcoord : (minimalCoord hP m).val = 2 * (m.val - 1) :=
        minimalCoord_val_pos hP m hm
      have hne : j ≠ minimalCoord hP m := by
        intro h
        have hv := congrArg Fin.val h
        rw [hcoord] at hv
        omega
      simp [minimalMask, hne]
  · intro m hm
    have hmval : m.val ≠ 0 := by
      intro h0
      apply hm
      apply Fin.ext
      simpa using h0
    have hcoord : (minimalCoord hP m).val = 2 * (m.val - 1) :=
      minimalCoord_val_pos hP m hmval
    have hne : uncodedPos (P - 2) ≠ minimalCoord hP m := by
      intro h
      have hv := congrArg Fin.val h
      simp [uncodedPos] at hv
      rw [hcoord] at hv
      omega
    simp [minimalMask, hne]
  · simp [minimalMask, minimalCoord, uncodedPos]

/-- **Minimal uncoded state/window attainment**: for any `P ≥ 2`, `nu = P - 2`
coded state bits (`2^(P-2)` states) and the minimum window `L = 2*(P-1)`
attain a surjective `P`-plane uncoded-one-bit mask family. -/
theorem uncoded_minimal_state_window_attained (P : ℕ) (hP : 2 ≤ P) :
    let ν := P - 2
    ∃ (z : Fin P) (mask : Fin P -> Fin (winLen ν) -> ZMod 2),
      UncodedMasks z mask ∧ Function.Surjective (maskPlane mask) := by
  intro ν
  let z : Fin P := ⟨0, by omega⟩
  refine ⟨z, minimalMask hP, minimalMask_uncoded hP, ?_⟩
  intro y
  classical
  let w : Fin (winLen ν) -> ZMod 2 := fun j =>
    if h : ∃ m : Fin P, minimalCoord hP m = j then y (Classical.choose h) else 0
  refine ⟨w, ?_⟩
  funext m
  unfold maskPlane
  rw [Finset.sum_eq_single (minimalCoord hP m)]
  · have hex : ∃ m' : Fin P, minimalCoord hP m' = minimalCoord hP m := ⟨m, rfl⟩
    have hchoose : Classical.choose hex = m :=
      minimalCoord_injective hP (Classical.choose_spec hex)
    simp [minimalMask, w, hex, hchoose]
  · intro j _ hj
    have hEq : j ≠ minimalCoord hP m := hj
    simp [minimalMask, hEq]
  · intro hmem
    exact absurd (Finset.mem_univ _) hmem

/-- The lower bound `2 * (P - 1) <= winLen nu` is tight: for `P ≥ 2` the
minimum state count is `nu = P - 2` and the minimum window length is
`L = 2 * (P - 1)`. -/
theorem uncoded_window_bound_tight (P : ℕ) (hP : 2 ≤ P) :
    2 * (P - 1) = winLen (P - 2) ∧
    ∃ (z : Fin P) (mask : Fin P -> Fin (winLen (P - 2)) -> ZMod 2),
      UncodedMasks z mask ∧ Function.Surjective (maskPlane mask) := by
  constructor
  · unfold winLen
    omega
  · simpa using uncoded_minimal_state_window_attained P hP

/-- Autonomous window lower bound with the uncoded-one-bit constraint: the
budget-derived `autoL_min` must be raised to at least `2 * (P - 1)`, because
an uncoded `P`-plane family requires `P <= nu + 2` and
`winLen nu = 2 * (nu + 1) >= 2 * (P - 1)`. -/
def autoLUncoded (R P M : ℕ) : ℕ :=
  max (autoL_min R P M) (2 * (P - 1))

/-- **Corrected autonomous window floor**: `autoLUncoded` preserves full-rank
and collision-free guarantees and enforces the uncoded window bound. -/
theorem autoLUncoded_guarantees (R P M : ℕ) :
    P ≤ autoLUncoded R P M ∧
    M ≤ 2 ^ (autoLUncoded R P M - R) ∧
    2 * (P - 1) ≤ autoLUncoded R P M := by
  have hbase := autoL_min_full_rank_and_collision_free R P M
  have hP : P ≤ autoLUncoded R P M :=
    le_trans hbase.1 (le_max_left _ _)
  have hM : M ≤ 2 ^ (autoLUncoded R P M - R) := by
    have hexp : autoL_min R P M - R ≤ autoLUncoded R P M - R :=
      Nat.sub_le_sub_right (le_max_left _ _) R
    exact le_trans hbase.2 (Nat.pow_le_pow_right (by norm_num) hexp)
  have hL : 2 * (P - 1) ≤ autoLUncoded R P M := le_max_right _ _
  exact ⟨hP, hM, hL⟩

/-- **Uncoded window penalty on the autonomous budget**: for every uncoded
one-bit mask family with `nu` state bits and full rank `P`, the realized
window length `winLen nu` must be at least both the budget floor `autoL_min`
and the uncoded floor `2 * (P - 1)`. The earlier autonomous `autoL_min` can be
too small for an uncoded code because it ignores the uncoded parity-rank
penalty. -/
theorem uncoded_window_meets_autonomous_floor {nu P : ℕ}
    (z : Fin P) (mask : Fin P -> Fin (winLen nu) -> ZMod 2)
    (hm : UncodedMasks z mask) (hsurj : Function.Surjective (maskPlane mask)) :
    2 * (P - 1) ≤ winLen nu :=
  uncoded_min_window_length z mask hm hsurj

/-! ## Chunk length: closed-form zero-carry Pareto optimum -/

/-- The zero-carry chunk excess-error upper bound from
`ZeroCarryResidualF2BP.zero_carry_chunk_excess_bound`, parametrized by chunk
length `D`. -/
noncomputable def zeroCarryBound (nu : ℕ) (d_init d_ss D : ℝ) : ℝ :=
  d_ss + ((nu : ℝ) / D) * (d_init - d_ss)

/-- Scalarized Pareto cost of a zero-carry chunk length: distortion weight
times the zero-carry bound plus a linear depth price. -/
noncomputable def chunkParetoCost (nu : ℕ) (d_init d_ss wD wT D : ℝ) : ℝ :=
  wD * zeroCarryBound nu d_init d_ss D + wT * D

/-- Closed-form optimal zero-carry chunk length for distortion weight `wD`
and depth weight `wT`, clamped to the zero-carry domain `D >= nu`. -/
noncomputable def optimalChunkLength (nu : ℕ) (d_init d_ss wD wT : ℝ) : ℝ :=
  max (nu : ℝ) (Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) / wT))

private lemma chunk_cost_ge_amgm (nu : ℕ) (d_init d_ss wD wT D : ℝ)
    (hν : 0 < (nu : ℝ)) (hwD : 0 < wD) (hwT : 0 < wT)
    (hgap : 0 ≤ d_init - d_ss) (hD : 0 < D) :
    wD * d_ss + 2 * Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) * wT) ≤
      chunkParetoCost nu d_init d_ss wD wT D := by
  have hleft : 0 ≤ wT * D := le_of_lt (mul_pos hwT hD)
  have hright : 0 ≤ wD * (nu : ℝ) * (d_init - d_ss) / D := by positivity
  have harg : wT * D * (wD * (nu : ℝ) * (d_init - d_ss) / D) =
      wD * (nu : ℝ) * (d_init - d_ss) * wT := by
    field_simp [hD.ne']
  have hprod : Real.sqrt (wT * D) * Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) / D) =
      Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) * wT) := by
    rw [← Real.sqrt_mul hleft]
    rw [harg]
  have hsq1 : Real.sqrt (wT * D) ^ 2 = wT * D := Real.sq_sqrt hleft
  have hsq2 : Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) / D) ^ 2 =
      wD * (nu : ℝ) * (d_init - d_ss) / D := Real.sq_sqrt hright
  have hexp : (Real.sqrt (wT * D) - Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) / D)) ^ 2 =
      wT * D + wD * (nu : ℝ) * (d_init - d_ss) / D -
        2 * Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) * wT) := by
    calc
      (Real.sqrt (wT * D) - Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) / D)) ^ 2 =
          Real.sqrt (wT * D) ^ 2 +
            Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) / D) ^ 2 -
            2 * (Real.sqrt (wT * D) * Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) / D)) := by
        ring
      _ = wT * D + wD * (nu : ℝ) * (d_init - d_ss) / D -
            2 * Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) * wT) := by
        rw [hsq1, hsq2, hprod]
  have hnonneg := sq_nonneg (Real.sqrt (wT * D) - Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) / D))
  rw [hexp] at hnonneg
  have hcross : 2 * Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) * wT) ≤
      wT * D + wD * (nu : ℝ) * (d_init - d_ss) / D := by linarith
  have hrew : chunkParetoCost nu d_init d_ss wD wT D =
      wD * d_ss + (wT * D + wD * (nu : ℝ) * (d_init - d_ss) / D) := by
    unfold chunkParetoCost zeroCarryBound
    field_simp [hD.ne']
    ring
  rw [hrew]
  linarith [hcross]

/-- **Zero-carry chunk length Pareto optimum**: for any positive distortion
and depth weights, the scalarized cost `wD * bound + wT * D` over the feasible
zero-carry domain `D >= nu` is minimized at `optimalChunkLength`. -/
theorem optimalChunkLength_minimizes (nu : ℕ) (d_init d_ss wD wT : ℝ)
    (hν0 : 0 < nu) (hwD : 0 < wD) (hwT : 0 < wT)
    (hgap : 0 ≤ d_init - d_ss) :
    ∀ D : ℝ, (nu : ℝ) ≤ D →
      chunkParetoCost nu d_init d_ss wD wT
          (optimalChunkLength nu d_init d_ss wD wT) ≤
        chunkParetoCost nu d_init d_ss wD wT D := by
  have hν : 0 < (nu : ℝ) := by exact_mod_cast hν0
  set A : ℝ := (nu : ℝ) * (d_init - d_ss)
  set s : ℝ := Real.sqrt (wD * A / wT)
  have hA : 0 ≤ A := by positivity
  have hs2 : s ^ 2 = wD * A / wT := by
    rw [sq, Real.mul_self_sqrt]
    positivity
  intro D hDν
  have hD : 0 < D := lt_of_lt_of_le hν hDν
  have hsdef : Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) / wT) = s := by
    simp [s, A, mul_assoc]
  by_cases hle : s ≤ (nu : ℝ)
  · -- optimum is the boundary nu
    have hopt : optimalChunkLength nu d_init d_ss wD wT = (nu : ℝ) := by
      unfold optimalChunkLength
      rw [hsdef]
      exact max_eq_left hle
    rw [hopt]
    have hbound : wD * A ≤ wT * ((nu : ℝ) * (nu : ℝ)) := by
      have hsquare : wD * A / wT ≤ (nu : ℝ) ^ 2 := by
        rw [← hs2]
        exact pow_le_pow_left₀ (Real.sqrt_nonneg _) hle 2
      have hsquare' : wD * A ≤ (nu : ℝ) ^ 2 * wT := (div_le_iff₀ hwT).mp hsquare
      nlinarith [hsquare']
    have hfactor : chunkParetoCost nu d_init d_ss wD wT D -
        chunkParetoCost nu d_init d_ss wD wT (nu : ℝ) =
        (D - (nu : ℝ)) * (wT - wD * A / (D * (nu : ℝ))) := by
      unfold chunkParetoCost zeroCarryBound
      have hneD : D ≠ 0 := hD.ne'
      have hneν : (nu : ℝ) ≠ 0 := hν.ne'
      field_simp [hneD, hneν]
      ring
    have hbracket : 0 ≤ wT - wD * A / (D * (nu : ℝ)) := by
      have hDνpos : 0 < D * (nu : ℝ) := mul_pos hD hν
      rw [sub_nonneg, div_le_iff₀ hDνpos]
      have hprod : (nu : ℝ) * (nu : ℝ) ≤ D * (nu : ℝ) := by
        have := mul_le_mul_of_nonneg_right hDν hν.le
        simpa [mul_comm] using this
      nlinarith
    have hnonneg : 0 ≤ chunkParetoCost nu d_init d_ss wD wT D -
        chunkParetoCost nu d_init d_ss wD wT (nu : ℝ) := by
      rw [hfactor]
      exact mul_nonneg (sub_nonneg.mpr hDν) hbracket
    linarith
  · -- interior optimum at D = sqrt(wD*A/wT)
    have hgt : (nu : ℝ) ≤ s := le_of_lt (lt_of_not_ge hle)
    have hopt : optimalChunkLength nu d_init d_ss wD wT = s := by
      unfold optimalChunkLength
      rw [hsdef]
      exact max_eq_right hgt
    rw [hopt]
    have hspos : 0 < s := lt_of_lt_of_le hν hgt
    have hmul : wT * s ^ 2 = wD * A := by
      rw [hs2]
      field_simp [hwT.ne']
    have hAs : wD * A / s = wT * s := by
      rw [div_eq_iff hspos.ne']
      nlinarith [hmul]
    have hwts : wT * s = Real.sqrt (wD * A * wT) := by
      have hsqw : (wT * s) ^ 2 = wD * A * wT := by
        calc
          (wT * s) ^ 2 = wT * (wT * s ^ 2) := by ring
          _ = wT * (wD * A) := by rw [hmul]
          _ = wD * A * wT := by ring
      have hnn : 0 ≤ wT * s := mul_nonneg hwT.le hspos.le
      calc
        wT * s = Real.sqrt ((wT * s) ^ 2) := (Real.sqrt_sq hnn).symm
        _ = Real.sqrt (wD * A * wT) := by rw [hsqw]
    have hcost : chunkParetoCost nu d_init d_ss wD wT s =
        wD * d_ss + 2 * Real.sqrt (wD * A * wT) := by
      have hterm : wD * ((nu : ℝ) * (d_init - d_ss) / s) = wD * A / s := by
        field_simp [hspos.ne']
        simp [A]
      unfold chunkParetoCost zeroCarryBound
      have hrew : wD * (d_ss + (nu : ℝ) / s * (d_init - d_ss)) + wT * s =
          wD * d_ss + wD * ((nu : ℝ) * (d_init - d_ss) / s) + wT * s := by
        field_simp [hspos.ne']
      rw [hrew, hterm, hAs, hwts]
      ring
    have hrb := chunk_cost_ge_amgm nu d_init d_ss wD wT D hν hwD hwT hgap hD
    have hsqrt' : Real.sqrt (wD * A * wT) =
        Real.sqrt (wD * (nu : ℝ) * (d_init - d_ss) * wT) := by
      congr 1
      simp only [A]
      ring
    rw [hcost, hsqrt']
    exact hrb

/-- The optimal zero-carry chunk length depends only on the transient gap
`d_init - d_ss`, not on the steady-state distortion level itself. -/
theorem optimalChunkLength_gap_only (nu : ℕ) (d_init d_ss shift wD wT : ℝ) :
    optimalChunkLength nu (d_init + shift) (d_ss + shift) wD wT =
      optimalChunkLength nu d_init d_ss wD wT := by
  unfold optimalChunkLength
  congr 2
  ring_nf

/-! ## Residual stage count: closed-form budget minimum and Pareto frontier -/

/-- Minimum number of residual F2BP stages needed to drive the geometric
contraction bound `rho ^ S * E0` below a target distortion `T`. -/
noncomputable def residualStagesForBudget (rho E0 T : ℝ) : ℕ :=
  Nat.ceil (Real.log (T / E0) / Real.log rho)

/-- **Residual stage minimum from distortion budget**: for `0 < rho < 1` and
`0 < T <= E0`, `S* = ceil(log(T/E0) / log(rho))` is the unique minimum stage
count satisfying `rho^S * E0 <= T`. -/
theorem residual_stage_minimum_budget (rho E0 T : ℝ)
    (hrho0 : 0 < rho) (hrho1 : rho < 1) (hE0 : 0 < E0)
    (hT : 0 < T) (hTE : T ≤ E0) :
    let Sstar := residualStagesForBudget rho E0 T
    rho ^ Sstar * E0 ≤ T ∧
      ∀ S : ℕ, rho ^ S * E0 ≤ T → Sstar ≤ S := by
  intro Sstar
  have hlogrho : Real.log rho < 0 := Real.log_neg hrho0 hrho1
  have hTEpos : 0 < T / E0 := div_pos hT hE0
  have hlogT : Real.log (T / E0) ≤ 0 := by
    have hle1 : T / E0 ≤ 1 := by
      rw [div_le_one hE0]
      exact hTE
    by_cases h1 : T / E0 = 1
    · rw [h1, Real.log_one]
    · exact le_of_lt (Real.log_neg hTEpos (lt_of_le_of_ne hle1 h1))
  have hceil : Real.log (T / E0) / Real.log rho ≤ (Sstar : ℝ) := by
    exact Nat.le_ceil _
  have hRlog : Real.log rho * (Real.log (T / E0) / Real.log rho) =
      Real.log (T / E0) := by
    calc
      Real.log rho * (Real.log (T / E0) / Real.log rho)
          = Real.log (T / E0) * (Real.log rho / Real.log rho) := by ring
      _ = Real.log (T / E0) * 1 := by rw [div_self (ne_of_lt hlogrho)]
      _ = Real.log (T / E0) := by rw [mul_one]
  have hmul := mul_le_mul_of_nonpos_left hceil hlogrho.le
  have hSlog : (Sstar : ℝ) * Real.log rho ≤ Real.log (T / E0) := by
    nlinarith [hmul, hRlog]
  have hpow : rho ^ Sstar ≤ T / E0 :=
    (Real.pow_le_iff_le_log hrho0 hTEpos).mpr hSlog
  constructor
  · have hmulE := mul_le_mul_of_nonneg_right hpow hE0.le
    have hdiv : (T / E0) * E0 = T := div_mul_cancel₀ T hE0.ne'
    rwa [hdiv] at hmulE
  · intro S hS
    have hpowS : rho ^ S ≤ T / E0 := by
      rw [le_div_iff₀ hE0]
      exact hS
    have hlogS : (S : ℝ) * Real.log rho ≤ Real.log (T / E0) :=
      (Real.pow_le_iff_le_log hrho0 hTEpos).mp hpowS
    have hRle : Real.log (T / E0) / Real.log rho ≤ (S : ℝ) := by
      rw [div_le_iff_of_neg hlogrho]
      exact hlogS
    exact Nat.ceil_le.mpr hRle

/-- **Residual stage Pareto frontier**: with positive contraction `0 < rho < 1`,
increasing the residual stage count from `S1` to `S2 > S1` strictly increases
linear storage and strictly decreases the geometric distortion bound. Every
feasible stage count is therefore Pareto-undominated without any further
distortion-curve assumption, and `residual_stage_minimum_budget` selects the
unique minimum feasible stage count for an explicit distortion budget. -/
theorem residual_stage_pareto_frontier (rho E0 bytesPerStage : ℝ)
    (hrho0 : 0 < rho) (hrho1 : rho < 1) (hE0 : 0 < E0) (hb : 0 < bytesPerStage) :
    ∀ S1 S2 : ℕ, S1 < S2 →
      (S1 : ℝ) * bytesPerStage < (S2 : ℝ) * bytesPerStage ∧
      rho ^ S2 * E0 < rho ^ S1 * E0 := by
  intro S1 S2 hlt
  have hcast : (S1 : ℝ) < (S2 : ℝ) := by exact_mod_cast hlt
  constructor
  · exact mul_lt_mul_of_pos_right hcast hb
  · have hpow : rho ^ S2 < rho ^ S1 :=
      pow_lt_pow_right_of_lt_one₀ hrho0 hrho1 hlt
    exact mul_lt_mul_of_pos_right hpow hE0

end STCQuant.F2BP.ParameterCollapse
