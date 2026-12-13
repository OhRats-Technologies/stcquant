/-
  OPQ/TailBiting.lean
  Tail-Biting SS-TCQ: exact closed-loop bijection over F₂ (affine LFSR recursion,
  Freshman's-dream invertibility criterion, antipodal disjointness, and the
  deployed/searched profile matrices). Extracted from LatticePacking §3c.
-/
import Mathlib
import STCQuant.LatticePacking

namespace OPQ.TailBiting

open Finset Matrix
open OPQ.LatticePacking

/-! ### 3c. Tail-Biting SS-TCQ: Exact Closed-Loop Bijection (`F₂`-Affine Recursion) -/

/-- Index `0` in `Fin ν` for `ν ≥ 1` (the parity-bit position). -/
def finZero {ν : ℕ} [NeZero ν] : Fin ν := ⟨0, NeZero.pos ν⟩

/-- Every element of `ZMod 2` is self-inverse under addition. -/
theorem zmod2_add_self (a : ZMod 2) : a + a = 0 := CharTwo.add_self_eq_zero a

/-- Every vector over `ZMod 2` is self-inverse under addition. -/
theorem vec_add_self {ν : ℕ} (v : Fin ν → ZMod 2) : v + v = 0 :=
  funext fun i => CharTwo.add_self_eq_zero (v i)

/-- Driven affine state trajectory over `F₂`: `s_{t+1} = M • s_t + τ_t • bvec`. -/
def affineStateAt {ν : ℕ} (M : Matrix (Fin ν) (Fin ν) (ZMod 2)) (bvec : Fin ν → ZMod 2)
    {D : ℕ} (τ : Fin D → ZMod 2) (s0 : Fin ν → ZMod 2) : ∀ t : ℕ, t ≤ D → Fin ν → ZMod 2
  | 0, _ => s0
  | t + 1, h => M.mulVec (affineStateAt M bvec τ s0 t (Nat.le_of_succ_le h)) + τ ⟨t, h⟩ • bvec

/-- Affine superposition: the driven trajectory splits into the homogeneous
response `M^t • s0` plus the zero-initial-state response. -/
theorem affineStateAt_decomp {ν : ℕ} (M : Matrix (Fin ν) (Fin ν) (ZMod 2))
    (bvec : Fin ν → ZMod 2) {D : ℕ} (τ : Fin D → ZMod 2) (s0 : Fin ν → ZMod 2) :
    ∀ t (ht : t ≤ D),
      affineStateAt M bvec τ s0 t ht
        = (M ^ t).mulVec s0 + affineStateAt M bvec τ 0 t ht := by
  intro t
  induction t with
  | zero =>
    intro _
    simp [affineStateAt]
  | succ k ih =>
    intro hk
    simp only [affineStateAt]
    rw [ih (Nat.le_of_succ_le hk), Matrix.mulVec_add, Matrix.mulVec_mulVec, ← pow_succ',
      add_assoc]

/-- Closed-loop (tail-biting) condition in operator form. -/
theorem affineStateAt_eq_self_iff {ν : ℕ} (M : Matrix (Fin ν) (Fin ν) (ZMod 2))
    (bvec : Fin ν → ZMod 2) {D : ℕ} (τ : Fin D → ZMod 2) (s0 : Fin ν → ZMod 2) :
    affineStateAt M bvec τ s0 D le_rfl = s0
      ↔ (1 + M ^ D).mulVec s0 = affineStateAt M bvec τ 0 D le_rfl := by
  rw [affineStateAt_decomp, Matrix.add_mulVec, Matrix.one_mulVec]
  constructor
  · intro h
    calc s0 + (M ^ D).mulVec s0
        = ((M ^ D).mulVec s0 + affineStateAt M bvec τ 0 D le_rfl) + (M ^ D).mulVec s0 := by rw [h]
      _ = affineStateAt M bvec τ 0 D le_rfl := by
          rw [add_comm ((M ^ D).mulVec s0) (affineStateAt M bvec τ 0 D le_rfl), add_assoc,
            vec_add_self, add_zero]
  · intro h
    calc (M ^ D).mulVec s0 + affineStateAt M bvec τ 0 D le_rfl
        = (M ^ D).mulVec s0 + (s0 + (M ^ D).mulVec s0) := by rw [h]
      _ = s0 := by
          have hz := vec_add_self ((M ^ D).mulVec s0)
          calc (M ^ D).mulVec s0 + (s0 + (M ^ D).mulVec s0)
              = s0 + ((M ^ D).mulVec s0 + (M ^ D).mulVec s0) := by abel
            _ = s0 := by rw [hz, add_zero]

/-- Existence and uniqueness of the closed-loop initial state whenever
`1 + M^D` is a unit over `F₂`. -/
theorem affine_closed_exists_unique {ν : ℕ} (M : Matrix (Fin ν) (Fin ν) (ZMod 2))
    (bvec : Fin ν → ZMod 2) {D : ℕ} (τ : Fin D → ZMod 2)
    (hU : IsUnit (1 + M ^ D)) :
    ∃! s0 : Fin ν → ZMod 2, affineStateAt M bvec τ s0 D le_rfl = s0 := by
  obtain ⟨u, hu⟩ := hU
  refine ⟨((u⁻¹).val).mulVec (affineStateAt M bvec τ 0 D le_rfl), ?_, ?_⟩
  · show affineStateAt M bvec τ (((u⁻¹).val).mulVec (affineStateAt M bvec τ 0 D le_rfl)) D le_rfl
      = ((u⁻¹).val).mulVec (affineStateAt M bvec τ 0 D le_rfl)
    rw [affineStateAt_eq_self_iff]
    calc (1 + M ^ D).mulVec (((u⁻¹).val).mulVec (affineStateAt M bvec τ 0 D le_rfl))
        = ((1 + M ^ D) * ((u⁻¹).val)).mulVec (affineStateAt M bvec τ 0 D le_rfl) :=
          Matrix.mulVec_mulVec _ _ _
      _ = affineStateAt M bvec τ 0 D le_rfl := by
          rw [← hu]
          simp
  · intro s0 hs0
    have h1 := (affineStateAt_eq_self_iff M bvec τ s0).mp hs0
    calc s0 = (((u⁻¹).val) * (1 + M ^ D)).mulVec s0 := by
          rw [← hu]
          simp
      _ = ((u⁻¹).val).mulVec ((1 + M ^ D).mulVec s0) := (Matrix.mulVec_mulVec _ _ _).symm
      _ = ((u⁻¹).val).mulVec (affineStateAt M bvec τ 0 D le_rfl) := by rw [h1]

theorem one_add_sq_mat {ν : ℕ} (X : Matrix (Fin ν) (Fin ν) (ZMod 2)) :
    (1 + X) ^ 2 = 1 + X ^ 2 := by
  have hXX : X + X = 0 := Matrix.ext fun i j => CharTwo.add_self_eq_zero (X i j)
  calc (1 + X) ^ 2 = 1 + (X + X) + X ^ 2 := by noncomm_ring
    _ = 1 + X ^ 2 := by rw [hXX, add_zero]

theorem one_add_pow_two_pow {ν : ℕ} (M : Matrix (Fin ν) (Fin ν) (ZMod 2)) (k : ℕ) :
    (1 + M) ^ (2 ^ k) = 1 + M ^ (2 ^ k) := by
  induction k with
  | zero => simp
  | succ k ih =>
    calc (1 + M) ^ (2 ^ (k + 1)) = ((1 + M) ^ (2 ^ k)) ^ 2 := by
          rw [show (2 : ℕ) ^ (k + 1) = 2 ^ k * 2 from by ring, pow_mul]
      _ = (1 + M ^ (2 ^ k)) ^ 2 := by rw [ih]
      _ = 1 + (M ^ (2 ^ k)) ^ 2 := one_add_sq_mat _
      _ = 1 + M ^ (2 ^ (k + 1)) := by
          rw [← pow_mul, show (2 : ℕ) ^ k * 2 = 2 ^ (k + 1) from by ring]

/-- **Freshman's-dream invertibility criterion (power-of-two dimensions)**:
over `F₂`, `1 + M^{2^k}` is a unit iff `1 + M` is. -/
theorem isUnit_one_add_pow_two_pow_iff {ν : ℕ} (M : Matrix (Fin ν) (Fin ν) (ZMod 2)) (k : ℕ) :
    IsUnit (1 + M ^ (2 ^ k)) ↔ IsUnit (1 + M) := by
  have hpow : ∀ a : ZMod 2, a ^ (2 ^ k) = a := by
    have hsq : ∀ a : ZMod 2, a ^ 2 = a := by decide
    induction k with
    | zero => intro a; simp
    | succ j ih =>
      intro a
      rw [pow_succ, pow_mul, ih a]
      exact hsq a
  rw [← one_add_pow_two_pow, Matrix.isUnit_iff_isUnit_det, Matrix.isUnit_iff_isUnit_det,
    Matrix.det_pow, hpow]

/-- Type bit of a magnitude, as an `F₂` scalar: `0` for Type A, `1` for Type B. -/
def tbTau (m : ℕ) : ZMod 2 := cond (isTypeA m) 0 1

/-- Column-`0` matrix `E` with `E • s = (s 0) • bvec`. -/
theorem tbE_mulVec {ν : ℕ} [NeZero ν] (bvec : Fin ν → ZMod 2) (s : Fin ν → ZMod 2) :
    (Matrix.of fun i j => if j = finZero then bvec i else 0).mulVec s
      = (s finZero) • bvec := by
  funext i
  simp only [Matrix.mulVec, Matrix.of_apply, dotProduct, Pi.smul_apply, smul_eq_mul]
  rw [Finset.sum_eq_single finZero]
  · simp [mul_comm]
  · intro j _ hj
    simp [hj]
  · simp

/-- One-step identity: the LFSR branch driven by magnitude `m` equals the
affine recursion with `M = M' + E`. -/
theorem tb_step {ν : ℕ} [NeZero ν] {M M' : Matrix (Fin ν) (Fin ν) (ZMod 2)}
    {bvec : Fin ν → ZMod 2}
    (hM : M = M' + Matrix.of (fun i j => if j = finZero then bvec i else 0))
    (s : Fin ν → ZMod 2) (m : ℕ) :
    (M'.mulVec s + (if sstcqBranchBit (s finZero == 1) m then bvec else 0))
      = M.mulVec s + tbTau m • bvec := by
  have hscalar : (if sstcqBranchBit (s finZero == 1) m then bvec else 0)
      = (s finZero + tbTau m) • bvec := by
    have hz : ∀ a : ZMod 2, a = 0 ∨ a = 1 := by decide
    rcases hz (s finZero) with h0 | h1 <;> cases hTA : isTypeA m <;>
      simp_all [sstcqBranchBit, tbTau, show ((1 : ZMod 2) + 1) = 0 from by decide]
  rw [hscalar, hM, Matrix.add_mulVec, tbE_mulVec, add_smul]
  abel

/-- The `sstcqStateAt` trajectory of the affine trellis equals the driven
affine recursion. -/
theorem tb_stateAt_eq_affine {ν : ℕ} [NeZero ν] {M M' : Matrix (Fin ν) (Fin ν) (ZMod 2)}
    {bvec : Fin ν → ZMod 2}
    (hM : M = M' + Matrix.of (fun i j => if j = finZero then bvec i else 0))
    {D : ℕ} (m : Fin D → ℕ) (s0 : Fin ν → ZMod 2) :
    ∀ t (ht : t ≤ D),
      sstcqStateAt (fun s => s finZero == 1)
          (fun s b => M'.mulVec s + (if b then bvec else 0)) s0 m t ht
        = affineStateAt M bvec (fun i => tbTau (m i)) s0 t ht := by
  intro t
  induction t with
  | zero => intro _; rfl
  | succ k ih =>
    intro hk
    simp only [sstcqStateAt, affineStateAt, ih (Nat.le_of_succ_le hk)]
    exact tb_step hM _ (m ⟨k, hk⟩)

/-- Closed-loop initial state for drive `τ`: `s0* = (1 + M^D)⁻¹ • w_D`. -/
noncomputable def tbInitState {ν : ℕ} (M : Matrix (Fin ν) (Fin ν) (ZMod 2))
    (bvec : Fin ν → ZMod 2) {D : ℕ} (τ : Fin D → ZMod 2) : Fin ν → ZMod 2 :=
  (1 + M ^ D)⁻¹.mulVec (affineStateAt M bvec τ 0 D le_rfl)

/-- Tail-biting trellis parity (bit 0 of the state). -/
def tbParity {ν : ℕ} [NeZero ν] (s : Fin ν → ZMod 2) : Bool := s finZero == 1

/-- Tail-biting trellis transition (affine LFSR step `M' • s + b • bvec`). -/
def tbNext {ν : ℕ} (M' : Matrix (Fin ν) (Fin ν) (ZMod 2)) (bvec : Fin ν → ZMod 2)
    (s : Fin ν → ZMod 2) (b : Bool) : Fin ν → ZMod 2 :=
  M'.mulVec s + (if b then bvec else 0)

/-- Tail-biting SS-TCQ encoding map `Φ_TB`: magnitude vector to its unique
closed-loop trellis codeword. -/
noncomputable def sstcqPathTB {ν : ℕ} [NeZero ν] (M M' : Matrix (Fin ν) (Fin ν) (ZMod 2))
    (bvec : Fin ν → ZMod 2) {D : ℕ} (m : Fin D → ℕ) : Fin D → ℤ :=
  sstcqPath tbParity (tbNext M' bvec) (tbInitState M bvec (fun i => tbTau (m i))) m

set_option maxHeartbeats 1600000 in
/-- **Tail-Biting SS-TCQ Master Theorem (Exact Closed-Loop Bijection, Zero Bits)**:
For an affine LFSR trellis (`M = M' + E`, `E` the column-`0` drive matrix) with
`det (1 + M^D) ≠ 0` over `F₂`:
  1. `Φ_TB` is injective with the same magnitude left-inverse as `sstcqPath`.
  2. Exact triangular-energy identity and ball characterization, identical to the
     fixed-initial-state master theorem (same `K_max`, same rate).
  3. Every `Φ_TB m` is a *closed* trellis path: its final state equals its
     (magnitude-dependent) initial state `tbInitState`.
  4. Surjectivity onto closed valid codewords. -/
theorem sstcq_tailbiting_bijection {ν : ℕ} [NeZero ν] {M M' : Matrix (Fin ν) (Fin ν) (ZMod 2)}
    {bvec : Fin ν → ZMod 2}
    (hM : M = M' + Matrix.of (fun i j => if j = finZero then bvec i else 0))
    {D : ℕ} (hdet : (1 + M ^ D).det ≠ 0) :
    let Φ := sstcqPathTB M M' bvec (D := D)
    let Φinv : (Fin D → ℤ) → (Fin D → ℕ) := fun v t => ((v t).natAbs - 1) / 2
    (∀ m : Fin D → ℕ, Φinv (Φ m) = m) ∧
    Function.Injective Φ ∧
    (∀ m : Fin D → ℕ,
      (∑ t : Fin D, ((Φ m t : ℝ) / 2) ^ 2) =
        (D : ℝ) / 4 + 2 * (∑ t : Fin D, (triEnergy (m t) : ℝ))) ∧
    (∀ m : Fin D → ℕ,
      ∀ K_max : ℕ,
        (∑ t : Fin D, triEnergy (m t) ≤ K_max) ↔
        (∑ t : Fin D, ((Φ m t : ℝ) / 2) ^ 2) ≤ ((D : ℝ) + 8 * (K_max : ℝ)) / 4) ∧
    (∀ m : Fin D → ℕ,
      sstcqStateAt tbParity (tbNext M' bvec) (tbInitState M bvec (fun i => tbTau (m i))) m D le_rfl
        = tbInitState M bvec (fun i => tbTau (m i))) ∧
    (∀ v : Fin D → ℤ, ∀ s0 : Fin ν → ZMod 2,
      isValidTrellisCodeword tbParity (tbNext M' bvec) s0 v →
      sstcqStateAt tbParity (tbNext M' bvec) s0 (Φinv v) D le_rfl = s0 →
      Φ (Φinv v) = v) := by
  intro Φ Φinv
  haveI : Invertible (1 + M ^ D) :=
    Matrix.invertibleOfIsUnitDet (1 + M ^ D) (isUnit_iff_ne_zero.mpr hdet)
  have hleft : ∀ m : Fin D → ℕ, Φinv (Φ m) = m := by
    intro m
    funext t
    exact (sstcq_coord_bijection _ (m t)).2.2.1
  have hinj : Function.Injective Φ := by
    intro m₁ m₂ h
    have := congr_arg Φinv h
    rwa [hleft m₁, hleft m₂] at this
  have henergy : ∀ m : Fin D → ℕ,
      (∑ t : Fin D, ((Φ m t : ℝ) / 2) ^ 2) =
        (D : ℝ) / 4 + 2 * (∑ t : Fin D, (triEnergy (m t) : ℝ)) := by
    intro m
    have hterm : ∀ t : Fin D, ((Φ m t : ℝ) / 2) ^ 2 = (1 / 4 : ℝ) + 2 * (triEnergy (m t) : ℝ) :=
      fun t => (sstcq_coord_bijection _ (m t)).2.2.2.2.1
    simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, ← Finset.mul_sum]
    ring
  have hball : ∀ m : Fin D → ℕ, ∀ K_max : ℕ,
      (∑ t : Fin D, triEnergy (m t) ≤ K_max) ↔
      (∑ t : Fin D, ((Φ m t : ℝ) / 2) ^ 2) ≤ ((D : ℝ) + 8 * (K_max : ℝ)) / 4 := by
    intro m K_max
    rw [henergy m]
    have hcast : (∑ t : Fin D, (triEnergy (m t) : ℝ)) = ((∑ t : Fin D, triEnergy (m t) : ℕ) : ℝ) := by
      push_cast; rfl
    rw [hcast]
    constructor
    · intro hle
      have hr : ((∑ t : Fin D, triEnergy (m t) : ℕ) : ℝ) ≤ (K_max : ℝ) := by exact_mod_cast hle
      linarith
    · intro hle
      have hr : ((∑ t : Fin D, triEnergy (m t) : ℕ) : ℝ) ≤ (K_max : ℝ) := by linarith
      exact_mod_cast hr
  have hclosed : ∀ m : Fin D → ℕ,
      sstcqStateAt tbParity (tbNext M' bvec) (tbInitState M bvec (fun i => tbTau (m i))) m D le_rfl
        = tbInitState M bvec (fun i => tbTau (m i)) := by
    intro m
    have htraj := tb_stateAt_eq_affine hM m (tbInitState M bvec (fun i => tbTau (m i))) D le_rfl
    refine htraj.trans ?_
    rw [affineStateAt_eq_self_iff]
    calc (1 + M ^ D).mulVec (tbInitState M bvec (fun i => tbTau (m i)))
        = ((1 + M ^ D) * (1 + M ^ D)⁻¹).mulVec
            (affineStateAt M bvec (fun i => tbTau (m i)) 0 D le_rfl) :=
          Matrix.mulVec_mulVec _ _ _
      _ = affineStateAt M bvec (fun i => tbTau (m i)) 0 D le_rfl := by
          rw [Matrix.mul_inv_of_invertible, Matrix.one_mulVec]
  have hsurj : ∀ v : Fin D → ℤ, ∀ s0 : Fin ν → ZMod 2,
      isValidTrellisCodeword tbParity (tbNext M' bvec) s0 v →
      sstcqStateAt tbParity (tbNext M' bvec) s0 (Φinv v) D le_rfl = s0 →
      Φ (Φinv v) = v := by
    intro v s0 hv hclosed_v
    have htraj := tb_stateAt_eq_affine hM (Φinv v) s0 D le_rfl
    have haff : affineStateAt M bvec (fun i => tbTau (Φinv v i)) s0 D le_rfl = s0 := by
      rw [← htraj]
      exact hclosed_v
    have h1 : (1 + M ^ D).mulVec s0
        = affineStateAt M bvec (fun i => tbTau (Φinv v i)) 0 D le_rfl :=
      (affineStateAt_eq_self_iff M bvec (fun i => tbTau (Φinv v i)) s0).mp haff
    have h0eq : s0 = tbInitState M bvec (fun i => tbTau (Φinv v i)) := by
      calc s0 = ((1 + M ^ D)⁻¹ * (1 + M ^ D)).mulVec s0 := by
            rw [Matrix.inv_mul_of_invertible, Matrix.one_mulVec]
        _ = (1 + M ^ D)⁻¹.mulVec ((1 + M ^ D).mulVec s0) := (Matrix.mulVec_mulVec _ _ _).symm
        _ = tbInitState M bvec (fun i => tbTau (Φinv v i)) := by rw [h1]; rfl
    have hmaster := (sstcq_triangular_energy_bijection tbParity (tbNext M' bvec) s0 (D := D) 0).2.2.2.2.2
    have hΦ : Φ (Φinv v) = sstcqPath tbParity (tbNext M' bvec) s0 (Φinv v) := by
      unfold Φ sstcqPathTB
      rw [← h0eq]
    rw [hΦ]
    exact hmaster v hv
  exact ⟨hleft, hinj, henergy, hball, hclosed, hsurj⟩

/-- **Antipodal Disjointness (fixed initial state)**: no valid trellis codeword
and its negation are both valid (for `D ≥ 1`), since both share the same
magnitude vector but the encoding map is injective. -/
theorem sstcqPath_ne_neg {State : Type*} (parity : State → Bool) (nextState : State → Bool → State)
    (s0 : State) {D : ℕ} (hD : 0 < D) (m : Fin D → ℕ) :
    sstcqPath parity nextState s0 m ≠ -sstcqPath parity nextState s0 m := by
  intro h
  have hcoord : (sstcqPath parity nextState s0 m ⟨0, hD⟩).natAbs = 2 * m ⟨0, hD⟩ + 1 :=
    (sstcq_coord_bijection _ (m ⟨0, hD⟩)).2.1
  have ht := congrFun h ⟨0, hD⟩
  simp only [Pi.neg_apply] at ht
  have hpos : 0 < (sstcqPath parity nextState s0 m ⟨0, hD⟩).natAbs := by rw [hcoord]; omega
  have hz : sstcqPath parity nextState s0 m ⟨0, hD⟩ = 0 := by omega
  rw [hz] at hpos
  simp at hpos

/-- **Antipodal Disjointness (tail-biting)**: `Φ_TB m ≠ -Φ_TB m`. -/
theorem sstcqPathTB_ne_neg {ν : ℕ} [NeZero ν] (M M' : Matrix (Fin ν) (Fin ν) (ZMod 2))
    (bvec : Fin ν → ZMod 2) {D : ℕ} (hD : 0 < D) (m : Fin D → ℕ) :
    sstcqPathTB M M' bvec m ≠ -sstcqPathTB M M' bvec m :=
  sstcqPath_ne_neg tbParity (tbNext M' bvec) _ hD m

/-! #### Concrete deployed/searched profile matrices over `F₂` -/

/-- Deployed ν=6 affine matrix `M` (taps `a=33`, `bmask=10`, `c=a⊕bmask=43`). -/
def tbM6 : Matrix (Fin 6) (Fin 6) (ZMod 2) :=
  !![1, 1, 0, 0, 0, 0;
     1, 0, 1, 0, 0, 0;
     0, 0, 0, 1, 0, 0;
     1, 0, 0, 0, 1, 0;
     0, 0, 0, 0, 0, 1;
     1, 0, 0, 0, 0, 0]

/-- Deployed ν=6 feedback matrix `M'` (taps `a=33`). -/
def tbM6' : Matrix (Fin 6) (Fin 6) (ZMod 2) :=
  !![1, 1, 0, 0, 0, 0;
     0, 0, 1, 0, 0, 0;
     0, 0, 0, 1, 0, 0;
     0, 0, 0, 0, 1, 0;
     0, 0, 0, 0, 0, 1;
     1, 0, 0, 0, 0, 0]

/-- Deployed ν=6 drive vector (bits of `bmask=10`). -/
def tbBvec6 : Fin 6 → ZMod 2 := ![0, 1, 0, 1, 0, 0]

/-- Inverse certificate for `1 + tbM6` over `F₂`. -/
def tbM6inv : Matrix (Fin 6) (Fin 6) (ZMod 2) :=
  !![1, 1, 1, 1, 1, 1;
     1, 0, 0, 0, 0, 0;
     0, 0, 1, 1, 1, 1;
     0, 0, 0, 1, 1, 1;
     1, 1, 1, 1, 0, 0;
     1, 1, 1, 1, 1, 0]

/-- Searched ν=8 affine matrix `M` (taps `a=161`, `bmask=26`, `c=a⊕bmask=171`). -/
def tbM8 : Matrix (Fin 8) (Fin 8) (ZMod 2) :=
  !![1, 1, 0, 0, 0, 0, 0, 0;
     1, 0, 1, 0, 0, 0, 0, 0;
     0, 0, 0, 1, 0, 0, 0, 0;
     1, 0, 0, 0, 1, 0, 0, 0;
     1, 0, 0, 0, 0, 1, 0, 0;
     1, 0, 0, 0, 0, 0, 1, 0;
     0, 0, 0, 0, 0, 0, 0, 1;
     1, 0, 0, 0, 0, 0, 0, 0]

/-- Searched ν=8 feedback matrix `M'` (taps `a=161`). -/
def tbM8' : Matrix (Fin 8) (Fin 8) (ZMod 2) :=
  !![1, 1, 0, 0, 0, 0, 0, 0;
     0, 0, 1, 0, 0, 0, 0, 0;
     0, 0, 0, 1, 0, 0, 0, 0;
     0, 0, 0, 0, 1, 0, 0, 0;
     0, 0, 0, 0, 0, 1, 0, 0;
     1, 0, 0, 0, 0, 0, 1, 0;
     0, 0, 0, 0, 0, 0, 0, 1;
     1, 0, 0, 0, 0, 0, 0, 0]

/-- Searched ν=8 drive vector (bits of `bmask=26`). -/
def tbBvec8 : Fin 8 → ZMod 2 := ![0, 1, 0, 1, 1, 0, 0, 0]

/-- Inverse certificate for `1 + tbM8` over `F₂`. -/
def tbM8inv : Matrix (Fin 8) (Fin 8) (ZMod 2) :=
  !![1, 1, 1, 1, 1, 1, 1, 1;
     1, 0, 0, 0, 0, 0, 0, 0;
     0, 0, 1, 1, 1, 1, 1, 1;
     0, 0, 0, 1, 1, 1, 1, 1;
     1, 1, 1, 1, 0, 0, 0, 0;
     0, 0, 0, 0, 0, 1, 1, 1;
     1, 1, 1, 1, 1, 1, 0, 0;
     1, 1, 1, 1, 1, 1, 1, 0]

/-- The deployed ν=6 matrices satisfy the affine relation `M = M' + E`. -/
theorem tbM6_eq : tbM6 = tbM6' + Matrix.of (fun i j => if j = finZero then tbBvec6 i else 0) := by
  decide

/-- The searched ν=8 matrices satisfy the affine relation `M = M' + E`. -/
theorem tbM8_eq : tbM8 = tbM8' + Matrix.of (fun i j => if j = finZero then tbBvec8 i else 0) := by
  decide

/-- `1 + tbM6` is a unit over `F₂` (explicit inverse certificate). -/
theorem tbM6_isUnit : IsUnit (1 + tbM6) :=
  ⟨⟨1 + tbM6, tbM6inv, by decide, by decide⟩, rfl⟩

/-- `1 + tbM8` is a unit over `F₂` (explicit inverse certificate). -/
theorem tbM8_isUnit : IsUnit (1 + tbM8) :=
  ⟨⟨1 + tbM8, tbM8inv, by decide, by decide⟩, rfl⟩

/-- Freshman's-dream corollary: tail-biting is invertible at every
power-of-two dimension for the deployed ν=6 trellis. -/
theorem tbM6_isUnit_pow_two (k : ℕ) : IsUnit (1 + tbM6 ^ (2 ^ k)) :=
  (isUnit_one_add_pow_two_pow_iff tbM6 k).mpr tbM6_isUnit

/-- Freshman's-dream corollary: tail-biting is invertible at every
power-of-two dimension for the searched ν=8 trellis. -/
theorem tbM8_isUnit_pow_two (k : ℕ) : IsUnit (1 + tbM8 ^ (2 ^ k)) :=
  (isUnit_one_add_pow_two_pow_iff tbM8 k).mpr tbM8_isUnit
/-- Full-rank ν=4 affine matrix `M` (taps `a=11`, `bmask=7`, `c=a⊕bmask=12`, `h0=0o27, h1=0o16`). -/
def tbM4 : Matrix (Fin 4) (Fin 4) (ZMod 2) :=
  !![0, 1, 0, 0;
     0, 0, 1, 0;
     1, 0, 0, 1;
     1, 0, 0, 0]

/-- Full-rank ν=4 feedback matrix `M'` (taps `a=11`). -/
def tbM4' : Matrix (Fin 4) (Fin 4) (ZMod 2) :=
  !![1, 1, 0, 0;
     1, 0, 1, 0;
     0, 0, 0, 1;
     1, 0, 0, 0]

/-- Full-rank ν=4 drive vector (bits of `bmask=7`). -/
def tbBvec4 : Fin 4 → ZMod 2 := ![1, 1, 1, 0]

/-- Inverse certificate for `1 + tbM4` over `F₂`. -/
def tbM4inv : Matrix (Fin 4) (Fin 4) (ZMod 2) :=
  !![1, 1, 1, 1;
     0, 1, 1, 1;
     0, 0, 1, 1;
     1, 1, 1, 0]

/-- Inverse certificate for `1 + tbM4 + tbM4^2` over `F₂`. -/
def tbM4cyc3inv : Matrix (Fin 4) (Fin 4) (ZMod 2) :=
  !![0, 1, 1, 0;
     1, 0, 1, 1;
     0, 1, 0, 1;
     1, 1, 0, 0]

/-- Inverse certificate for `1 + tbM6 + tbM6^2` over `F₂`. -/
def tbM6cyc3inv : Matrix (Fin 6) (Fin 6) (ZMod 2) :=
  !![1, 0, 1, 1, 0, 1;
     0, 1, 1, 0, 1, 1;
     1, 0, 0, 0, 0, 0;
     1, 1, 0, 0, 0, 0;
     1, 1, 0, 1, 0, 1;
     0, 1, 1, 0, 1, 0]

/-- Inverse certificate for `1 + tbM8 + tbM8^2` over `F₂`. -/
def tbM8cyc3inv : Matrix (Fin 8) (Fin 8) (ZMod 2) :=
  !![1, 0, 1, 1, 0, 1, 1, 0;
     0, 1, 1, 0, 1, 1, 0, 1;
     1, 0, 0, 0, 0, 0, 0, 0;
     1, 1, 0, 0, 0, 0, 0, 0;
     1, 1, 0, 1, 0, 1, 1, 0;
     1, 1, 0, 1, 1, 1, 0, 1;
     1, 1, 0, 1, 1, 0, 0, 0;
     0, 1, 1, 0, 1, 1, 0, 0]

/-- The full-rank ν=4 matrices satisfy the affine relation `M = M' + E`. -/
theorem tbM4_eq : tbM4 = tbM4' + Matrix.of (fun i j => if j = finZero then tbBvec4 i else 0) := by
  decide

/-- `1 + tbM4` is a unit over `F₂` (explicit inverse certificate). -/
theorem tbM4_isUnit : IsUnit (1 + tbM4) :=
  ⟨⟨1 + tbM4, tbM4inv, by decide, by decide⟩, rfl⟩

/-- Freshman's-dream corollary: tail-biting is invertible at every
power-of-two dimension for the ν=4 trellis `(a=11, b=7)`. -/
theorem tbM4_isUnit_pow_two (k : ℕ) : IsUnit (1 + tbM4 ^ (2 ^ k)) :=
  (isUnit_one_add_pow_two_pow_iff tbM4 k).mpr tbM4_isUnit

/-! ### 5. Universal `3 · 2^k` Invertibility, Coset-Reversal Duality, and Joint Dual-Split Pareto Flow -/

/-- Cube factorization over `F₂`: `(1 + X)(1 + X + X²) = 1 + X³`. -/
theorem one_add_cube_char2 {ν : ℕ} (X : Matrix (Fin ν) (Fin ν) (ZMod 2)) :
    (1 + X) * (1 + X + X ^ 2) = 1 + X ^ 3 := by
  have hself : ∀ Y : Matrix (Fin ν) (Fin ν) (ZMod 2), Y + Y = 0 := fun Y =>
    Matrix.ext fun i j => CharTwo.add_self_eq_zero (Y i j)
  calc (1 + X) * (1 + X + X ^ 2) = 1 + (X + X) + (X ^ 2 + X ^ 2) + X ^ 3 := by noncomm_ring
    _ = 1 + X ^ 3 := by rw [hself X, hself (X ^ 2), add_zero, add_zero]

/-- **Freshman's-dream criterion for all `D = 3 · 2^k` dimensions**:
over `F₂`, `1 + M^{3 · 2^k}` is a unit iff `1 + M³` is. -/
theorem isUnit_one_add_three_mul_pow_two_iff {ν : ℕ} (M : Matrix (Fin ν) (Fin ν) (ZMod 2)) (k : ℕ) :
    IsUnit (1 + M ^ (3 * 2 ^ k)) ↔ IsUnit (1 + M ^ 3) := by
  rw [pow_mul]
  exact isUnit_one_add_pow_two_pow_iff (M ^ 3) k

/-- Factorized `3 · 2^k` invertibility: if both `1 + M` and `1 + M + M²` are units
over `F₂`, then `1 + M^{3 · 2^k}` is a unit for every `k : ℕ`. -/
theorem isUnit_one_add_three_mul_pow_two_of_factors {ν : ℕ} (M : Matrix (Fin ν) (Fin ν) (ZMod 2))
    (h1 : IsUnit (1 + M)) (h2 : IsUnit (1 + M + M ^ 2)) (k : ℕ) :
    IsUnit (1 + M ^ (3 * 2 ^ k)) := by
  rw [isUnit_one_add_three_mul_pow_two_iff, ← one_add_cube_char2]
  exact IsUnit.mul h1 h2

/-- `1 + tbM4 + tbM4²` is a unit over `F₂`. -/
theorem tbM4_cyc3_isUnit : IsUnit (1 + tbM4 + tbM4 ^ 2) := by
  refine ⟨⟨1 + tbM4 + tbM4 ^ 2, tbM4cyc3inv, ?_, ?_⟩, rfl⟩ <;>
  · ext i j; fin_cases i <;> fin_cases j <;> decide

/-- `1 + tbM6 + tbM6²` is a unit over `F₂`. -/
theorem tbM6_cyc3_isUnit : IsUnit (1 + tbM6 + tbM6 ^ 2) := by
  refine ⟨⟨1 + tbM6 + tbM6 ^ 2, tbM6cyc3inv, ?_, ?_⟩, rfl⟩ <;>
  · ext i j; fin_cases i <;> fin_cases j <;> decide

/-- `1 + tbM8 + tbM8²` is a unit over `F₂`. -/
theorem tbM8_cyc3_isUnit : IsUnit (1 + tbM8 + tbM8 ^ 2) := by
  refine ⟨⟨1 + tbM8 + tbM8 ^ 2, tbM8cyc3inv, ?_, ?_⟩, rfl⟩ <;>
  · ext i j; fin_cases i <;> fin_cases j <;> decide

/-- Tail-biting invertibility at every `D = 3 · 2^k` for ν=4 `(a=11, b=7)`. -/
theorem tbM4_isUnit_three_mul_pow_two (k : ℕ) : IsUnit (1 + tbM4 ^ (3 * 2 ^ k)) :=
  isUnit_one_add_three_mul_pow_two_of_factors tbM4 tbM4_isUnit tbM4_cyc3_isUnit k

/-- Tail-biting invertibility at every `D = 3 · 2^k` for deployed ν=6. -/
theorem tbM6_isUnit_three_mul_pow_two (k : ℕ) : IsUnit (1 + tbM6 ^ (3 * 2 ^ k)) :=
  isUnit_one_add_three_mul_pow_two_of_factors tbM6 tbM6_isUnit tbM6_cyc3_isUnit k

/-- Tail-biting invertibility at every `D = 3 · 2^k` for searched ν=8. -/
theorem tbM8_isUnit_three_mul_pow_two (k : ℕ) : IsUnit (1 + tbM8 ^ (3 * 2 ^ k)) :=
  isUnit_one_add_three_mul_pow_two_of_factors tbM8 tbM8_isUnit tbM8_cyc3_isUnit k

/-- Specialization to `D = 1536 = 3 · 2^9` for deployed ν=6. -/
theorem tbM6_isUnit_1536 : IsUnit (1 + tbM6 ^ 1536) :=
  tbM6_isUnit_three_mul_pow_two 9

/-- Half-integer Ungerboeck coset point `4k + c + 1/2` for `c : Fin 4`, `k : ℤ`. -/
noncomputable def cosetPoint (c : Fin 4) (k : ℤ) : ℝ :=
  4 * (k : ℝ) + (c.val : ℝ) + (1 / 2 : ℝ)

/-- Coset reversal involution `c ↦ 3 - c` on `Fin 4`. -/
def revCoset (c : Fin 4) : Fin 4 := ⟨3 - c.val, by omega⟩

/-- **Coset-reversal point duality**: negating a point in coset `c` lands in
coset `3 - c` with shifted integer index `-k - 1`. -/
theorem cosetPoint_neg (c : Fin 4) (k : ℤ) :
    -cosetPoint c k = cosetPoint (revCoset c) (-k - 1) := by
  unfold cosetPoint revCoset
  have hle : c.val ≤ 3 := by omega
  have hcast : ((3 - c.val : ℕ) : ℝ) = 3 - (c.val : ℝ) := by
    exact_mod_cast Nat.cast_sub (R := ℝ) hle
  push_cast
  rw [hcast]
  ring

/-- **Coset-reversal squared-distance duality**: `(-z - u)² = (z - (-u))²` pairs
coset `c` of `-z` bijectively with coset `3 - c` of `+z`. -/
theorem coset_neg_sq_dist (z : ℝ) (c : Fin 4) (k : ℤ) :
    (-z - cosetPoint c k) ^ 2 = (z - cosetPoint (revCoset c) (-k - 1)) ^ 2 := by
  rw [← cosetPoint_neg]
  ring

/-- **Coset-reversal lower-bound equivalence**: the infimum squared distance from `-z`
to coset `c` equals the infimum squared distance from `+z` to coset `3 - c`. -/
theorem coset_neg_min_dist_equiv (z : ℝ) (c : Fin 4) (d : ℝ) :
    (∀ k : ℤ, d ≤ (-z - cosetPoint c k) ^ 2) ↔
    (∀ k : ℤ, d ≤ (z - cosetPoint (revCoset c) k) ^ 2) := by
  constructor
  · intro h k
    have hk := h (-k - 1)
    rw [coset_neg_sq_dist] at hk
    have hidx : -(-k - 1) - 1 = k := by ring
    rwa [hidx] at hk
  · intro h k
    rw [coset_neg_sq_dist]
    exact h (-k - 1)

/-- Segment DP cost-to-go: minimum accumulated step cost plus terminal
potential, by backward recursion (always finite). -/
def costToGo {State : Type*} (nextState : State → Bool → State)
    (stepCost : ℕ → State → Bool → ℝ) (terminal : State → ℝ) : ℕ → ℕ → State → ℝ
  | _, 0, s => terminal s
  | t, len + 1, s =>
      min (stepCost t s false + costToGo nextState stepCost terminal (t + 1) len (nextState s false))
          (stepCost t s true + costToGo nextState stepCost terminal (t + 1) len (nextState s true))

/-- Dual-split lower-bound potential: `L_φ(s) = B₁⁽ᶠ⁾(s) + F₂⁽⁻ᶠ⁾(s)` for segment
cost functions `d₁` (first half), `d₂` (second half) and midpoint potential `φ`. -/
noncomputable def dualSplitLB {State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : State → State → ℝ) (φ : State → ℝ) (s : State) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty (fun u => d1 s u + φ u) +
  Finset.univ.inf' Finset.univ_nonempty (fun v => d2 v s - φ v)

/-- Exact closed-loop segment cost `C(s) = min_u (d₁(s,u) + d₂(u,s))`. -/
noncomputable def segClosedCost {State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : State → State → ℝ) (s : State) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty (fun u => d1 s u + d2 u s)

/-- **Dual-split exact lower bound**: `L_φ(s) ≤ C(s)` for every potential `φ`. -/
theorem dual_split_lower_bound {State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : State → State → ℝ) (φ : State → ℝ) (s : State) :
    dualSplitLB d1 d2 φ s ≤ segClosedCost d1 d2 s := by
  refine Finset.le_inf' Finset.univ_nonempty _ fun u _ => ?_
  have h1 := Finset.inf'_le (fun u => d1 s u + φ u) (Finset.mem_univ u)
  have h2 := Finset.inf'_le (fun v => d2 v s - φ v) (Finset.mem_univ u)
  unfold dualSplitLB
  linarith

/-- **Dual-split midpoint-match exactness**: if both half-pass minimisers agree
at a midpoint state `u₁ = u₂`, the lower bound is tight and the concatenated
path is an exact minimum-cost closed loop for `s`. -/
theorem dual_split_exact_of_midpoint_match {State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : State → State → ℝ) (φ : State → ℝ) (s u1 : State)
    (hu1 : ∀ u : State, d1 s u1 + φ u1 ≤ d1 s u + φ u)
    (hu2 : ∀ v : State, d2 u1 s - φ u1 ≤ d2 v s - φ v) :
    dualSplitLB d1 d2 φ s = d1 s u1 + d2 u1 s ∧ segClosedCost d1 d2 s = d1 s u1 + d2 u1 s := by
  have h1 : Finset.univ.inf' Finset.univ_nonempty (fun u => d1 s u + φ u) = d1 s u1 + φ u1 :=
    le_antisymm (Finset.inf'_le _ (Finset.mem_univ u1)) (Finset.le_inf' _ _ fun u _ => hu1 u)
  have h2 : Finset.univ.inf' Finset.univ_nonempty (fun v => d2 v s - φ v) = d2 u1 s - φ u1 :=
    le_antisymm (Finset.inf'_le _ (Finset.mem_univ u1)) (Finset.le_inf' _ _ fun v _ => hu2 v)
  have hLB : dualSplitLB d1 d2 φ s = d1 s u1 + d2 u1 s := by unfold dualSplitLB; rw [h1, h2]; ring
  exact ⟨hLB, le_antisymm (Finset.inf'_le _ (Finset.mem_univ u1))
    (hLB ▸ dual_split_lower_bound d1 d2 φ s)⟩

/-- **Dual-split global optimality certificate**: if `s*` minimises `L_φ` and the
midpoint minimisers match at `s*`, then `s*` is a global exact cyclic optimum. -/
theorem dual_split_global_opt_certificate {State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : State → State → ℝ) (φ : State → ℝ) (sstar u1 : State)
    (hmin : ∀ s : State, dualSplitLB d1 d2 φ sstar ≤ dualSplitLB d1 d2 φ s)
    (hu1 : ∀ u : State, d1 sstar u1 + φ u1 ≤ d1 sstar u + φ u)
    (hu2 : ∀ v : State, d2 u1 sstar - φ u1 ≤ d2 v sstar - φ v) :
    ∀ s : State, segClosedCost d1 d2 sstar ≤ segClosedCost d1 d2 s := by
  intro s
  obtain ⟨hLB, hC⟩ := dual_split_exact_of_midpoint_match d1 d2 φ sstar u1 hu1 hu2
  calc segClosedCost d1 d2 sstar = dualSplitLB d1 d2 φ sstar := by rw [hC, hLB]
    _ ≤ dualSplitLB d1 d2 φ s := hmin s
    _ ≤ segClosedCost d1 d2 s := dual_split_lower_bound d1 d2 φ s

/-- **Dual-split exact pruning**: any state with `L_φ(s) ≥ U` satisfies
`C(s) ≥ U` and cannot beat a certified upper bound `U`. -/
theorem dual_split_prune {State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : State → State → ℝ) (φ : State → ℝ) (s : State) {U : ℝ}
    (hU : U ≤ dualSplitLB d1 d2 φ s) :
    U ≤ segClosedCost d1 d2 s :=
  le_trans hU (dual_split_lower_bound d1 d2 φ s)

/-- Joint dual-split lower bound over `Sign × State` (e.g. `Σ = Bool` for antipodal `{±1}`). -/
noncomputable def jointDualSplitLB {Sign State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : Sign → State → State → ℝ) (φ : Sign → State → ℝ) (p : Sign × State) : ℝ :=
  dualSplitLB (d1 p.1) (d2 p.1) (φ p.1) p.2

/-- Joint closed-loop cost over `Sign × State`. -/
noncomputable def jointClosedCost {Sign State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : Sign → State → State → ℝ) (p : Sign × State) : ℝ :=
  segClosedCost (d1 p.1) (d2 p.1) p.2

/-- **Joint dual-split lower bound**: `L(σ, s) ≤ C(σ, s)` across all signs and states. -/
theorem joint_dual_split_lower_bound {Sign State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : Sign → State → State → ℝ) (φ : Sign → State → ℝ) (p : Sign × State) :
    jointDualSplitLB d1 d2 φ p ≤ jointClosedCost d1 d2 p :=
  dual_split_lower_bound (d1 p.1) (d2 p.1) (φ p.1) p.2

/-- **Joint global optimality certificate**: if `(σ*, s*)` minimises `L` across all
`(σ, s) ∈ Sign × State` and its midpoint minimisers agree, then `(σ*, s*)` is the
global exact optimum across the entire antipodal tail-biting codebook `C*`. -/
theorem joint_dual_split_global_opt_certificate {Sign State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : Sign → State → State → ℝ) (φ : Sign → State → ℝ) (pstar : Sign × State) (u1 : State)
    (hmin : ∀ p : Sign × State, jointDualSplitLB d1 d2 φ pstar ≤ jointDualSplitLB d1 d2 φ p)
    (hu1 : ∀ u : State, d1 pstar.1 pstar.2 u1 + φ pstar.1 u1 ≤ d1 pstar.1 pstar.2 u + φ pstar.1 u)
    (hu2 : ∀ v : State, d2 pstar.1 u1 pstar.2 - φ pstar.1 u1 ≤ d2 pstar.1 v pstar.2 - φ pstar.1 v) :
    ∀ p : Sign × State, jointClosedCost d1 d2 pstar ≤ jointClosedCost d1 d2 p := by
  intro p
  obtain ⟨hLB, hC⟩ := dual_split_exact_of_midpoint_match (d1 pstar.1) (d2 pstar.1) (φ pstar.1)
    pstar.2 u1 hu1 hu2
  calc jointClosedCost d1 d2 pstar = jointDualSplitLB d1 d2 φ pstar := by
        unfold jointClosedCost jointDualSplitLB; rw [hC, hLB]
    _ ≤ jointDualSplitLB d1 d2 φ p := hmin p
    _ ≤ jointClosedCost d1 d2 p := joint_dual_split_lower_bound d1 d2 φ p

/-- **Continuous `(1 + δ)`-certified Pareto pruning theorem**: for any tolerance `δ ≥ 0`,
if a feasible upper bound `U` beats every evaluated `(σ, s) ∈ E` and every unevaluated
`(σ, s) ∉ E` satisfies `U ≤ (1 + δ) · L(σ, s)`, then `U` is provably within a factor
`1 + δ` of the global optimum across the entire joint space `Sign × State`. -/
theorem joint_dual_split_approx_certificate {Sign State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : Sign → State → State → ℝ) (φ : Sign → State → ℝ)
    {δ U : ℝ} (hδ : 0 ≤ δ) (hCnn : ∀ p : Sign × State, 0 ≤ jointClosedCost d1 d2 p)
    (E : Set (Sign × State))
    (heval : ∀ p ∈ E, U ≤ jointClosedCost d1 d2 p)
    (hprune : ∀ p ∉ E, U ≤ (1 + δ) * jointDualSplitLB d1 d2 φ p) :
    ∀ p : Sign × State, U ≤ (1 + δ) * jointClosedCost d1 d2 p := by
  intro p
  by_cases hp : p ∈ E
  · have h1 : U ≤ jointClosedCost d1 d2 p := heval p hp
    have h2 : jointClosedCost d1 d2 p ≤ (1 + δ) * jointClosedCost d1 d2 p := by
      nlinarith [hCnn p]
    exact le_trans h1 h2
  · have h1 : U ≤ (1 + δ) * jointDualSplitLB d1 d2 φ p := hprune p hp
    have h2 : (1 + δ) * jointDualSplitLB d1 d2 φ p ≤ (1 + δ) * jointClosedCost d1 d2 p :=
      mul_le_mul_of_nonneg_left (joint_dual_split_lower_bound d1 d2 φ p) (by linarith)
    exact le_trans h1 h2

/-- Exact specialization at `δ = 0`: `(1 + 0)`-pruning recovers provable global optimality. -/
theorem joint_dual_split_exact_of_delta_zero {Sign State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : Sign → State → State → ℝ) (φ : Sign → State → ℝ)
    {U : ℝ} (hCnn : ∀ p : Sign × State, 0 ≤ jointClosedCost d1 d2 p)
    (E : Set (Sign × State))
    (heval : ∀ p ∈ E, U ≤ jointClosedCost d1 d2 p)
    (hprune : ∀ p ∉ E, U ≤ jointDualSplitLB d1 d2 φ p) :
    ∀ p : Sign × State, U ≤ jointClosedCost d1 d2 p := by
  intro p
  have h := joint_dual_split_approx_certificate d1 d2 φ le_rfl hCnn E heval
    (by simpa using hprune) p
  simpa using h

/-- Monotonicity of the pruned region in `δ`: larger `δ` monotonically prunes more
states whenever lower bounds are nonnegative, forming a continuous compute-distortion flow. -/
theorem joint_dual_split_prune_mono {Sign State : Type*} [Fintype State] [Nonempty State]
    (d1 d2 : Sign → State → State → ℝ) (φ : Sign → State → ℝ)
    {δ₁ δ₂ U : ℝ} (hδ : δ₁ ≤ δ₂) (p : Sign × State)
    (hLnn : 0 ≤ jointDualSplitLB d1 d2 φ p)
    (hp : U ≤ (1 + δ₁) * jointDualSplitLB d1 d2 φ p) :
    U ≤ (1 + δ₂) * jointDualSplitLB d1 d2 φ p :=
  le_trans hp (mul_le_mul_of_nonneg_right (by linarith) hLnn)

end OPQ.TailBiting
