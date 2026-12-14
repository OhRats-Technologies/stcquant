/-
  OPQ/FastMorphisms.lean
  Formal Verification of the Three Performance Morphisms for Spherical Tail-Biting TCQ:
    1. Fused Butterfly Orthonormal Transform Equivalence (FWHT stage norm preservation,
       involution, and stage commutativity for register/shared-memory fusion).
    2. Exact Radial Ball-Boundary Monotonicity, Shell-Hit Global Optimality Certificate,
       and Safeguarded Secant Bracket Contraction.
    3. Exact Fixed-Slot 32-Bit Gibbs-rANS Coding (Gibbs triangular-ball self-information
       bound, integer rANS step bijection, state growth inequality, and deterministic
       fixed-slot capacity certificate with zero overflow exceptions).
-/
import Mathlib
import STCQuant.ConformalSymmetry
import STCQuant.LatticePacking
import STCQuant.TailBiting

namespace OPQ.FastMorphisms

open Finset
open OPQ.ConformalSymmetry
open OPQ.LatticePacking
open OPQ.TailBiting

/-! ### 1. Fused Butterfly Transform Equivalence (FWHT Stages) -/

/-- Flip bit `s` in a `k`-bit index `i : Fin (2 ^ k)`. -/
def flipBit {k : ℕ} (s : Fin k) (i : Fin (2 ^ k)) : Fin (2 ^ k) :=
  ⟨i.val ^^^ (2 ^ s.val), by
    have hs : 2 ^ s.val < 2 ^ k := Nat.pow_lt_pow_right (by omega) s.isLt
    exact Nat.xor_lt_two_pow i.isLt hs⟩

/-- Bit-flip is an involution. -/
theorem flipBit_involutive {k : ℕ} (s : Fin k) (i : Fin (2 ^ k)) :
    flipBit s (flipBit s i) = i := by
  ext
  simp [flipBit]

/-- Bit-flips at distinct bit positions commute. -/
theorem flipBit_comm {k : ℕ} (s₁ s₂ : Fin k) (i : Fin (2 ^ k)) :
    flipBit s₁ (flipBit s₂ i) = flipBit s₂ (flipBit s₁ i) := by
  ext
  simp only [flipBit]
  rw [Nat.xor_assoc, Nat.xor_comm (2 ^ s₂.val) (2 ^ s₁.val), ← Nat.xor_assoc]

/-- Test whether bit `s` is set in index `i`. -/
def bitSign {k : ℕ} (s : Fin k) (i : Fin (2 ^ k)) : ℝ :=
  if Nat.testBit i.val s.val then -1 else 1

theorem bitSign_sq {k : ℕ} (s : Fin k) (i : Fin (2 ^ k)) :
    bitSign s i ^ 2 = 1 := by
  unfold bitSign
  split_ifs <;> norm_num

theorem bitSign_flipBit {k : ℕ} (s : Fin k) (i : Fin (2 ^ k)) :
    bitSign s (flipBit s i) = -bitSign s i := by
  unfold bitSign flipBit
  rw [Nat.testBit_xor, Nat.testBit_two_pow_self]
  cases Nat.testBit i.val s.val <;> simp

theorem bitSign_flipBit_ne {k : ℕ} {s₁ s₂ : Fin k} (hne : s₁ ≠ s₂) (i : Fin (2 ^ k)) :
    bitSign s₁ (flipBit s₂ i) = bitSign s₁ i := by
  unfold bitSign flipBit
  have hval : s₂.val ≠ s₁.val := fun h => hne (Fin.ext h.symm)
  rw [Nat.testBit_xor, Nat.testBit_two_pow_of_ne hval, Bool.xor_false]

/-- One normalized Walsh-Hadamard butterfly stage at bit `s`. -/
noncomputable def butterflyStage {k : ℕ} (s : Fin k) (x : Fin (2 ^ k) → ℝ) : Fin (2 ^ k) → ℝ :=
  fun i => (x (flipBit s i) + bitSign s i * x i) / Real.sqrt 2

/-- Every normalized butterfly stage is a strict involution: `B_s (B_s x) = x`. -/
theorem butterflyStage_involutive {k : ℕ} (s : Fin k) (x : Fin (2 ^ k) → ℝ) :
    butterflyStage s (butterflyStage s x) = x := by
  funext i
  unfold butterflyStage
  rw [flipBit_involutive, bitSign_flipBit]
  have hsq_ne : Real.sqrt 2 ≠ 0 := by positivity
  have hbs := bitSign_sq s i
  have h2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  field_simp [hsq_ne]
  calc x i + -(bitSign s i * x (flipBit s i)) + bitSign s i * (x (flipBit s i) + x i * bitSign s i)
      = x i * (1 + bitSign s i ^ 2) := by ring
    _ = x i * 2 := by rw [hbs]; ring
    _ = x i * Real.sqrt 2 ^ 2 := by rw [h2]

/-- Every normalized butterfly stage preserves exact Euclidean norm squared. -/
theorem butterflyStage_normSq {k : ℕ} (s : Fin k) (x : Fin (2 ^ k) → ℝ) :
    normSq (butterflyStage s x) = normSq x := by
  unfold normSq dotProduct butterflyStage
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hsq_ne : Real.sqrt 2 ≠ 0 := by positivity
  have hterm : ∀ i : Fin (2 ^ k),
      ((x (flipBit s i) + bitSign s i * x i) / Real.sqrt 2) *
      ((x (flipBit s i) + bitSign s i * x i) / Real.sqrt 2) =
      (x (flipBit s i) * x (flipBit s i) + x i * x i) / 2 + bitSign s i * (x (flipBit s i) * x i) := by
    intro i
    have hbs := bitSign_sq s i
    have hsq2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    field_simp [hsq_ne]
    rw [hsq2]
    calc (x (flipBit s i) + bitSign s i * x i) ^ 2 * 2
        = 2 * (x (flipBit s i) ^ 2 + bitSign s i ^ 2 * x i ^ 2 + x (flipBit s i) * bitSign s i * x i * 2) := by ring
      _ = 2 * (x (flipBit s i) ^ 2 + x i ^ 2 + x (flipBit s i) * bitSign s i * x i * 2) := by rw [hbs]; ring
  rw [Finset.sum_congr rfl fun i _ => hterm i, Finset.sum_add_distrib]
  have hflip_sq : ∑ i : Fin (2 ^ k), x (flipBit s i) * x (flipBit s i) = ∑ i : Fin (2 ^ k), x i * x i := by
    refine Fintype.sum_equiv (Equiv.ofBijective (flipBit s)
      ⟨fun a b h => by simpa [flipBit_involutive] using congrArg (flipBit s) h,
       fun a => ⟨flipBit s a, flipBit_involutive s a⟩⟩) _ _ (fun _ => rfl)
  have hcross_eq : ∑ i : Fin (2 ^ k), bitSign s i * (x (flipBit s i) * x i) =
      -(∑ i : Fin (2 ^ k), bitSign s i * (x (flipBit s i) * x i)) := by
    calc ∑ i : Fin (2 ^ k), bitSign s i * (x (flipBit s i) * x i)
        = ∑ i : Fin (2 ^ k), bitSign s (flipBit s i) * (x (flipBit s (flipBit s i)) * x (flipBit s i)) := by
          refine (Fintype.sum_equiv (Equiv.ofBijective (flipBit s)
            ⟨fun a b h => by simpa [flipBit_involutive] using congrArg (flipBit s) h,
             fun a => ⟨flipBit s a, flipBit_involutive s a⟩⟩) _ _ (fun _ => rfl)).symm
      _ = ∑ i : Fin (2 ^ k), -(bitSign s i * (x (flipBit s i) * x i)) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [bitSign_flipBit, flipBit_involutive]
          ring
      _ = -(∑ i : Fin (2 ^ k), bitSign s i * (x (flipBit s i) * x i)) := Finset.sum_neg_distrib _
  have hcross_zero : ∑ i : Fin (2 ^ k), bitSign s i * (x (flipBit s i) * x i) = 0 := by linarith
  rw [hcross_zero, add_zero]
  have hsplit : ∑ i : Fin (2 ^ k), (x (flipBit s i) * x (flipBit s i) + x i * x i) / 2 =
      (∑ i : Fin (2 ^ k), x (flipBit s i) * x (flipBit s i) + ∑ i : Fin (2 ^ k), x i * x i) / 2 := by
    rw [← Finset.sum_div, Finset.sum_add_distrib]
  rw [hsplit, hflip_sq]
  ring

/-- Distinct butterfly stages commute, justifying arbitrary fused register/shared-memory ordering. -/
theorem butterflyStage_comm {k : ℕ} {s₁ s₂ : Fin k} (hne : s₁ ≠ s₂) (x : Fin (2 ^ k) → ℝ) :
    butterflyStage s₁ (butterflyStage s₂ x) = butterflyStage s₂ (butterflyStage s₁ x) := by
  funext i
  unfold butterflyStage
  rw [flipBit_comm s₂ s₁ i, bitSign_flipBit_ne hne, bitSign_flipBit_ne hne.symm]
  ring

/-- Composed `k`-stage fused FWHT butterfly transform. -/
noncomputable def fwhtFused {k : ℕ} : List (Fin k) → (Fin (2 ^ k) → ℝ) → (Fin (2 ^ k) → ℝ)
  | [], x => x
  | s :: rest, x => fwhtFused rest (butterflyStage s x)

/-- Composing any list of butterfly stages preserves exact Euclidean norm squared. -/
theorem fwhtFused_normSq {k : ℕ} (stages : List (Fin k)) (x : Fin (2 ^ k) → ℝ) :
    normSq (fwhtFused stages x) = normSq x := by
  induction stages generalizing x with
  | nil => rfl
  | cons s rest ih =>
    simp only [fwhtFused]
    rw [ih, butterflyStage_normSq]

/-- Reversing the stage order inverts any fused butterfly pipeline exactly. -/
theorem fwhtFused_reverse_inv {k : ℕ} (stages : List (Fin k)) (x : Fin (2 ^ k) → ℝ) :
    fwhtFused stages.reverse (fwhtFused stages x) = x := by
  induction stages generalizing x with
  | nil => rfl
  | cons s rest ih =>
    have happend : ∀ (l₁ l₂ : List (Fin k)) (v : Fin (2 ^ k) → ℝ),
        fwhtFused (l₁ ++ l₂) v = fwhtFused l₂ (fwhtFused l₁ v) := by
      intro l₁
      induction l₁ with
      | nil => intro l₂ v; rfl
      | cons a t iha => intro l₂ v; exact iha l₂ (butterflyStage a v)
    simp only [fwhtFused, List.reverse_cons]
    rw [happend, ih]
    exact butterflyStage_involutive s x

/-! ### 2. Exact Radial Ball-Boundary Monotonicity & Shell Optimality Certificate -/

/-- Exact radial nearest-neighbor monotonicity:
    if `u₁` minimizes `‖α₁ y - u‖²` and `u₂` minimizes `‖α₂ y - u‖²` over any codebook `C`
    with `0 < α₁ < α₂`, then BOTH norm squared `‖u₁‖² ≤ ‖u₂‖²` and inner product
    `⟨y, u₁⟩ ≤ ⟨y, u₂⟩` are strictly monotone (non-decreasing) in `α`. -/
theorem radial_nn_energy_monotone {D : ℕ} (y u₁ u₂ : Fin D → ℝ)
    (α₁ α₂ : ℝ) (hα₁ : 0 < α₁) (hα : α₁ < α₂)
    (hopt₁ : normSq (fun i => α₁ * y i - u₁ i) ≤ normSq (fun i => α₁ * y i - u₂ i))
    (hopt₂ : normSq (fun i => α₂ * y i - u₂ i) ≤ normSq (fun i => α₂ * y i - u₁ i)) :
    normSq u₁ ≤ normSq u₂ ∧ dotProduct y u₁ ≤ dotProduct y u₂ := by
  have hα₂ : 0 < α₂ := lt_trans hα₁ hα
  have hexp : ∀ (α : ℝ) (u : Fin D → ℝ),
      normSq (fun i => α * y i - u i) = α ^ 2 * normSq y - 2 * α * dotProduct y u + normSq u := by
    intro α u
    unfold normSq dotProduct
    have hpt : ∀ i : Fin D, (α * y i - u i) * (α * y i - u i) = α ^ 2 * (y i * y i) - 2 * α * (y i * u i) + (u i * u i) := by
      intro i; ring
    rw [Finset.sum_congr rfl fun i _ => hpt i, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  rw [hexp α₁ u₁, hexp α₁ u₂] at hopt₁
  rw [hexp α₂ u₂, hexp α₂ u₁] at hopt₂
  have h1 : normSq u₁ - normSq u₂ ≤ 2 * α₁ * (dotProduct y u₁ - dotProduct y u₂) := by linarith
  have h2 : normSq u₂ - normSq u₁ ≤ 2 * α₂ * (dotProduct y u₂ - dotProduct y u₁) := by linarith
  -- Add h1 / α₁ and h2 / α₂, or equivalently multiply by α₂ and α₁
  have hm1 : α₂ * (normSq u₁ - normSq u₂) ≤ 2 * α₁ * α₂ * (dotProduct y u₁ - dotProduct y u₂) := by
    nlinarith
  have hm2 : α₁ * (normSq u₂ - normSq u₁) ≤ 2 * α₁ * α₂ * (dotProduct y u₂ - dotProduct y u₁) := by
    nlinarith
  have hnorm : normSq u₁ ≤ normSq u₂ := by nlinarith
  have hdot : dotProduct y u₁ ≤ dotProduct y u₂ := by nlinarith
  exact ⟨hnorm, hdot⟩

/-- Exact Lagrangian gap certificate for ball-constrained encoding:
    if `u*` minimizes `‖α y - u‖²` at scale `α > 0` and satisfies `‖u*‖² ≤ Rmax²`, then
    every feasible codeword `u` (`‖u‖² ≤ Rmax²`) satisfies
      `⟨y, u⟩ - ⟨y, u*⟩ ≤ (Rmax² - ‖u*‖²) / (2 α)`. -/
theorem radial_lagrangian_gap_certificate {D : ℕ} (y uStar u : Fin D → ℝ)
    (α RmaxSq : ℝ) (hα : 0 < α)
    (hopt : normSq (fun i => α * y i - uStar i) ≤ normSq (fun i => α * y i - u i))
    (hu_feas : normSq u ≤ RmaxSq) :
    dotProduct y u - dotProduct y uStar ≤ (RmaxSq - normSq uStar) / (2 * α) := by
  have hexp : ∀ (v : Fin D → ℝ),
      normSq (fun i => α * y i - v i) = α ^ 2 * normSq y - 2 * α * dotProduct y v + normSq v := by
    intro v
    unfold normSq dotProduct
    have hpt : ∀ i : Fin D, (α * y i - v i) * (α * y i - v i) = α ^ 2 * (y i * y i) - 2 * α * (y i * v i) + (v i * v i) := by
      intro i; ring
    rw [Finset.sum_congr rfl fun i _ => hpt i, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  rw [hexp uStar, hexp u] at hopt
  have h2α : 0 < 2 * α := by positivity
  rw [le_div_iff₀ h2α]
  linarith

/-- Immediate shell-hit global optimality certificate:
    the instant `u* = argmin ‖α y - u‖²` lands on the exact outer ball shell `‖u*‖² = Rmax²`
    (equivalently `K(u*) = K_max`), `u*` is provably globally optimal for inner product
    over the entire ball `‖u‖² ≤ Rmax²` (and for cosine alignment on the shell), certifying
    immediate early exit with zero further passes. -/
theorem radial_exact_shell_optimality {D : ℕ} (y uStar u : Fin D → ℝ)
    (α RmaxSq : ℝ) (hα : 0 < α)
    (hopt : normSq (fun i => α * y i - uStar i) ≤ normSq (fun i => α * y i - u i))
    (hshell : normSq uStar = RmaxSq)
    (hu_feas : normSq u ≤ RmaxSq) :
    dotProduct y u ≤ dotProduct y uStar := by
  have h := radial_lagrangian_gap_certificate y uStar u α RmaxSq hα hopt hu_feas
  rw [hshell, sub_self, zero_div] at h
  linarith

/-- Safeguarded secant / energy-ratio bracket contraction:
    clamping any trial radius `α_next` into `[lo + η (hi - lo), hi - η (hi - lo)]`
    with `0 < η ≤ 1/2` strictly contracts the bracket width by at least `(1 - η)`
    regardless of which side of the ball boundary `α_next` falls on. -/
theorem safeguarded_secant_contraction (lo hi mid η : ℝ)
    (hlo : lo ≤ mid - η * (hi - lo))
    (hhi : mid + η * (hi - lo) ≤ hi) :
    hi - mid ≤ (1 - η) * (hi - lo) ∧ mid - lo ≤ (1 - η) * (hi - lo) := by
  constructor <;> linarith

/-! ### 3. Exact Fixed-Slot 32-Bit Gibbs-rANS Coding -/

/-- Partition function `Z(β) = ∑_{a=0}^{M} exp(-β * tri(a))` over nonnegative magnitudes. -/
noncomputable def gibbsZ (M : ℕ) (β : ℝ) : ℝ :=
  ∑ a : Fin (M + 1), Real.exp (-β * (triEnergy a.val : ℝ))

theorem gibbsZ_pos (M : ℕ) (β : ℝ) : 0 < gibbsZ M β := by
  unfold gibbsZ
  exact Finset.sum_pos (fun a _ => Real.exp_pos _) Finset.univ_nonempty

/-- Exact Gibbs-Kraft triangular-ball self-information bound:
    for EVERY sequence `m : Fin D → Fin (M + 1)` inside the spherical ball
    `∑_t tri(m_t) ≤ K_max`, the product Gibbs probability satisfies
      `-log₂ (∏_t p_β(m_t)) ≤ D * log₂ Z(β) + (β / ln 2) * K_max`. -/
theorem gibbs_ball_self_info_bound {D M : ℕ} (β : ℝ) (hβ : 0 ≤ β) (Kmax : ℕ)
    (m : Fin D → Fin (M + 1))
    (hball : ∑ t : Fin D, triEnergy (m t).val ≤ Kmax) :
    ∑ t : Fin D, Real.logb 2 (gibbsZ M β / Real.exp (-β * (triEnergy (m t).val : ℝ)))
      ≤ (D : ℝ) * Real.logb 2 (gibbsZ M β) + (β / Real.log 2) * (Kmax : ℝ) := by
  have hZpos : 0 < gibbsZ M β := gibbsZ_pos M β
  have hlog2pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hterm : ∀ t : Fin D,
      Real.logb 2 (gibbsZ M β / Real.exp (-β * (triEnergy (m t).val : ℝ))) =
      Real.logb 2 (gibbsZ M β) + (β / Real.log 2) * (triEnergy (m t).val : ℝ) := by
    intro t
    rw [Real.logb_div (ne_of_gt hZpos) (ne_of_gt (Real.exp_pos _))]
    unfold Real.logb
    rw [Real.log_exp]
    ring
  simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
           nsmul_eq_mul, ← Finset.mul_sum]
  have hball_r : (∑ t : Fin D, (triEnergy (m t).val : ℝ)) ≤ (Kmax : ℝ) := by
    exact_mod_cast hball
  have hcoeff : 0 ≤ β / Real.log 2 := div_nonneg hβ (le_of_lt hlog2pos)
  nlinarith

/-- Integer rANS single-symbol encoding step:
    `x' = (x / f) * Q + C + (x % f)`. -/
def ransEncodeStep (Q f C x : ℕ) : ℕ :=
  (x / f) * Q + C + (x % f)

/-- Integer rANS single-symbol state decoding step given symbol `(f, C)`:
    `x = (y / Q) * f + (y % Q - C)`. -/
def ransDecodeState (Q f C y : ℕ) : ℕ :=
  (y / Q) * f + (y % Q - C)

/-- Exact integer rANS slot recovery and state inversion bijection:
    for any valid symbol `(f, C)` with `f > 0` and `C + f ≤ Q`,
    `y = ransEncodeStep Q f C x` satisfies:
      (1) `y % Q ∈ [C, C + f)` (uniquely identifying the symbol `a` in the CDF table),
      (2) `ransDecodeState Q f C y = x` (exact left-inverse),
      (3) for any `y` with `C ≤ y % Q < C + f`, `ransEncodeStep Q f C (ransDecodeState Q f C y) = y`. -/
theorem rans_step_bijection (Q f C : ℕ) (hf : 0 < f) (hcf : C + f ≤ Q) :
    (∀ x : ℕ, C ≤ ransEncodeStep Q f C x % Q ∧ ransEncodeStep Q f C x % Q < C + f) ∧
    (∀ x : ℕ, ransDecodeState Q f C (ransEncodeStep Q f C x) = x) ∧
    (∀ y : ℕ, C ≤ y % Q → y % Q < C + f → ransEncodeStep Q f C (ransDecodeState Q f C y) = y) := by
  have hQ : 0 < Q := by omega
  refine ⟨?_, ?_, ?_⟩
  · intro x
    unfold ransEncodeStep
    have hmod : x % f < f := Nat.mod_lt x hf
    have hlt : C + x % f < Q := by omega
    have hrem : ((x / f) * Q + C + x % f) % Q = C + x % f := by
      rw [show (x / f) * Q + C + x % f = (C + x % f) + Q * (x / f) by ring]
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlt]
    rw [hrem]
    omega
  · intro x
    unfold ransDecodeState ransEncodeStep
    have hmod : x % f < f := Nat.mod_lt x hf
    have hlt : C + x % f < Q := by omega
    have heq : (x / f) * Q + C + x % f = (C + x % f) + Q * (x / f) := by ring
    rw [heq, Nat.add_mul_div_left _ _ hQ, Nat.div_eq_of_lt hlt, zero_add,
        Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlt]
    have hsub : C + x % f - C = x % f := Nat.add_sub_cancel_left C (x % f)
    rw [hsub, mul_comm]
    exact Nat.div_add_mod x f
  · intro y hlo hhi
    unfold ransEncodeStep ransDecodeState
    have hsub_lt : y % Q - C < f := by omega
    have hmul : (y / Q) * f + (y % Q - C) = (y % Q - C) + f * (y / Q) := by ring
    rw [hmul, Nat.add_mul_div_left _ _ hf, Nat.div_eq_of_lt hsub_lt, zero_add,
        Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hsub_lt]
    have hre : C + (y % Q - C) = y % Q := Nat.add_sub_of_le hlo
    calc (y / Q) * Q + C + (y % Q - C)
        = Q * (y / Q) + (C + (y % Q - C)) := by ring
      _ = Q * (y / Q) + y % Q := by rw [hre]
      _ = y := Nat.div_add_mod y Q

/-- Exact real-valued rANS state growth inequality:
    for any `Q, f, C, x : ℕ` with `0 < f`, `C + f ≤ Q`, and `x * Q ≥ f * L` (the standard
    rANS lower-invariant `x ≥ (f / Q) * L` after renormalization),
      `ransEncodeStep Q f C x ≤ (Q / f) * (1 + Q / L) * x`. -/
theorem rans_step_growth_bound (Q f C x L : ℕ)
    (hf : 0 < f) (hL : 0 < L) (hcf : C + f ≤ Q) (hinv : f * L ≤ x * Q) :
    (ransEncodeStep Q f C x : ℝ) ≤
      ((Q : ℝ) / (f : ℝ)) * (1 + (Q : ℝ) / (L : ℝ)) * (x : ℝ) := by
  have hfR : (0 : ℝ) < f := Nat.cast_pos.mpr hf
  have hLR : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hQR : (0 : ℝ) < Q := Nat.cast_pos.mpr (by omega)
  have hcfR : (C : ℝ) + (f : ℝ) ≤ (Q : ℝ) := by exact_mod_cast hcf
  have hinvR : (f : ℝ) * (L : ℝ) ≤ (x : ℝ) * (Q : ℝ) := by exact_mod_cast hinv
  have hdiv_le : ((x / f : ℕ) : ℝ) * (f : ℝ) + ((x % f : ℕ) : ℝ) = (x : ℝ) := by
    exact_mod_cast (by rw [mul_comm]; exact Nat.div_add_mod x f)
  have hmod_nonneg : (0 : ℝ) ≤ ((x % f : ℕ) : ℝ) := Nat.cast_nonneg _
  have hstep_le : (ransEncodeStep Q f C x : ℝ) ≤ ((Q : ℝ) / (f : ℝ)) * (x : ℝ) + (Q : ℝ) := by
    unfold ransEncodeStep
    push_cast
    have hq_ge_f : (f : ℝ) ≤ (Q : ℝ) := by linarith
    have hdiv_bound : ((x / f : ℕ) : ℝ) ≤ (x : ℝ) / (f : ℝ) := by
      rw [le_div_iff₀ hfR]; linarith
    have h1 : ((x / f : ℕ) : ℝ) * (Q : ℝ) + (C : ℝ) + ((x % f : ℕ) : ℝ)
        = ((Q : ℝ) / (f : ℝ)) * (x : ℝ) + (C : ℝ) - ((Q : ℝ) - (f : ℝ)) / (f : ℝ) * ((x % f : ℕ) : ℝ) := by
      field_simp [ne_of_gt hfR]
      nlinarith [hdiv_le]
    have h2 : 0 ≤ ((Q : ℝ) - (f : ℝ)) / (f : ℝ) * ((x % f : ℕ) : ℝ) := by
      apply mul_nonneg (div_nonneg (by linarith) (le_of_lt hfR)) hmod_nonneg
    linarith
  have hQ_le : (Q : ℝ) ≤ ((Q : ℝ) / (f : ℝ)) * ((Q : ℝ) / (L : ℝ)) * (x : ℝ) := by
    have hfl : (0 : ℝ) < (f : ℝ) * (L : ℝ) := mul_pos hfR hLR
    have hrew : ((Q : ℝ) / (f : ℝ)) * ((Q : ℝ) / (L : ℝ)) * (x : ℝ) =
        (Q : ℝ) * ((x : ℝ) * (Q : ℝ) / ((f : ℝ) * (L : ℝ))) := by ring
    rw [hrew]
    have hratio : (1 : ℝ) ≤ (x : ℝ) * (Q : ℝ) / ((f : ℝ) * (L : ℝ)) := by
      rw [one_le_div hfl]; exact hinvR
    nlinarith
  calc (ransEncodeStep Q f C x : ℝ)
      ≤ ((Q : ℝ) / (f : ℝ)) * (x : ℝ) + (Q : ℝ) := hstep_le
    _ ≤ ((Q : ℝ) / (f : ℝ)) * (x : ℝ) + ((Q : ℝ) / (f : ℝ)) * ((Q : ℝ) / (L : ℝ)) * (x : ℝ) := by linarith
    _ = ((Q : ℝ) / (f : ℝ)) * (1 + (Q : ℝ) / (L : ℝ)) * (x : ℝ) := by ring

/-- Exact multi-step deterministic fixed-slot capacity invariant for 32-bit rANS:
    across `D` encode steps where step `t` renormalizes by emitting `r t` bits
    (`x_renorm = x / 2^(r t)`) while maintaining `f_t * L ≤ x_renorm * Q`, the final
    state `x_D` and total emitted bits `B = ∑_t r t` satisfy:
      `x_D * 2^B ≤ x_0 * (1 + Q / L)^D * ∏_t (Q / f_t)`.
    Combined with `gibbs_ball_self_info_bound`, this certifies a strict deterministic
    fixed byte-slot upper bound for EVERY vector in `C_TB(D, K_max)`. -/
theorem rans_fixed_slot_capacity (Q L : ℕ) (hL : 0 < L) :
    ∀ (D : ℕ) (f C r : Fin D → ℕ) (x : Fin (D + 1) → ℕ),
      (∀ t : Fin D, 0 < f t ∧ C t + f t ≤ Q) →
      (∀ t : Fin D, f t * L ≤ (x t.castSucc / 2 ^ (r t)) * Q) →
      (∀ t : Fin D, x t.succ = ransEncodeStep Q (f t) (C t) (x t.castSucc / 2 ^ (r t))) →
      (x (Fin.last D) : ℝ) * (2 : ℝ) ^ (∑ t : Fin D, r t)
        ≤ (x 0 : ℝ) * (1 + (Q : ℝ) / (L : ℝ)) ^ D *
          ∏ t : Fin D, ((Q : ℝ) / (f t : ℝ)) := by
  intro D
  induction D with
  | zero =>
    intro f C r x _ _ _
    simp
  | succ n ih =>
    intro f C r x hfc hinv hstep
    let f' : Fin n → ℕ := fun t => f t.castSucc
    let C' : Fin n → ℕ := fun t => C t.castSucc
    let r' : Fin n → ℕ := fun t => r t.castSucc
    let x' : Fin (n + 1) → ℕ := fun t => x t.castSucc
    have hprev := ih f' C' r' x'
      (fun t => hfc t.castSucc)
      (fun t => hinv t.castSucc)
      (fun t => hstep t.castSucc)
    have hlast_fc := hfc (Fin.last n)
    have hlast_inv := hinv (Fin.last n)
    have hlast_step := hstep (Fin.last n)
    have hgrowth := rans_step_growth_bound Q (f (Fin.last n)) (C (Fin.last n))
      (x (Fin.last n).castSucc / 2 ^ (r (Fin.last n))) L
      hlast_fc.1 hL hlast_fc.2 hlast_inv
    rw [← hlast_step] at hgrowth
    have hdiv_nat : (x (Fin.last n).castSucc / 2 ^ (r (Fin.last n)) : ℕ) * 2 ^ (r (Fin.last n))
        ≤ x (Fin.last n).castSucc := Nat.div_mul_le_self _ _
    have hdiv_r : ((x (Fin.last n).castSucc / 2 ^ (r (Fin.last n)) : ℕ) : ℝ) * (2 : ℝ) ^ (r (Fin.last n))
        ≤ (x (Fin.last n).castSucc : ℝ) := by exact_mod_cast hdiv_nat
    have hpow_pos : (0 : ℝ) < (2 : ℝ) ^ (∑ t : Fin n, r' t) := by positivity
    have hpow_last_pos : (0 : ℝ) < (2 : ℝ) ^ (r (Fin.last n)) := by positivity
    have hsum_split : ∑ t : Fin (n + 1), r t = (∑ t : Fin n, r' t) + r (Fin.last n) :=
      Fin.sum_univ_castSucc r
    have hprod_split : ∏ t : Fin (n + 1), ((Q : ℝ) / (f t : ℝ)) =
        (∏ t : Fin n, ((Q : ℝ) / (f' t : ℝ))) * ((Q : ℝ) / (f (Fin.last n) : ℝ)) :=
      Fin.prod_univ_castSucc (fun t => (Q : ℝ) / (f t : ℝ))
    have hcoeff_nn : 0 ≤ ((Q : ℝ) / (f (Fin.last n) : ℝ)) * (1 + (Q : ℝ) / (L : ℝ)) := by
      positivity
    rw [hsum_split, pow_add, hprod_split]
    have hstep_mul : (x (Fin.last (n + 1)) : ℝ) * (2 : ℝ) ^ (r (Fin.last n)) ≤
        ((Q : ℝ) / (f (Fin.last n) : ℝ)) * (1 + (Q : ℝ) / (L : ℝ)) * (x (Fin.last n).castSucc : ℝ) := by
      calc (x (Fin.last (n + 1)) : ℝ) * (2 : ℝ) ^ (r (Fin.last n))
          ≤ (((Q : ℝ) / (f (Fin.last n) : ℝ)) * (1 + (Q : ℝ) / (L : ℝ)) *
             ((x (Fin.last n).castSucc / 2 ^ (r (Fin.last n)) : ℕ) : ℝ)) * (2 : ℝ) ^ (r (Fin.last n)) := by
            exact mul_le_mul_of_nonneg_right hgrowth (le_of_lt hpow_last_pos)
        _ = ((Q : ℝ) / (f (Fin.last n) : ℝ)) * (1 + (Q : ℝ) / (L : ℝ)) *
            (((x (Fin.last n).castSucc / 2 ^ (r (Fin.last n)) : ℕ) : ℝ) * (2 : ℝ) ^ (r (Fin.last n))) := by ring
        _ ≤ ((Q : ℝ) / (f (Fin.last n) : ℝ)) * (1 + (Q : ℝ) / (L : ℝ)) * (x (Fin.last n).castSucc : ℝ) := by
            exact mul_le_mul_of_nonneg_left hdiv_r hcoeff_nn
    have hlast_eq : x' (Fin.last n) = x (Fin.last n).castSucc := rfl
    have hzero_eq : x' 0 = x 0 := rfl
    rw [hlast_eq, hzero_eq] at hprev
    calc (x (Fin.last (n + 1)) : ℝ) * ((2 : ℝ) ^ (∑ t : Fin n, r' t) * (2 : ℝ) ^ (r (Fin.last n)))
        = ((x (Fin.last (n + 1)) : ℝ) * (2 : ℝ) ^ (r (Fin.last n))) * (2 : ℝ) ^ (∑ t : Fin n, r' t) := by ring
      _ ≤ (((Q : ℝ) / (f (Fin.last n) : ℝ)) * (1 + (Q : ℝ) / (L : ℝ)) * (x (Fin.last n).castSucc : ℝ))
          * (2 : ℝ) ^ (∑ t : Fin n, r' t) := by
          exact mul_le_mul_of_nonneg_right hstep_mul (le_of_lt hpow_pos)
      _ = ((Q : ℝ) / (f (Fin.last n) : ℝ)) * (1 + (Q : ℝ) / (L : ℝ)) *
          ((x (Fin.last n).castSucc : ℝ) * (2 : ℝ) ^ (∑ t : Fin n, r' t)) := by ring
      _ ≤ ((Q : ℝ) / (f (Fin.last n) : ℝ)) * (1 + (Q : ℝ) / (L : ℝ)) *
          ((x 0 : ℝ) * (1 + (Q : ℝ) / (L : ℝ)) ^ n * ∏ t : Fin n, ((Q : ℝ) / (f' t : ℝ))) := by
          exact mul_le_mul_of_nonneg_left hprev hcoeff_nn
      _ = (x 0 : ℝ) * (1 + (Q : ℝ) / (L : ℝ)) ^ (n + 1) *
          ((∏ t : Fin n, ((Q : ℝ) / (f' t : ℝ))) * ((Q : ℝ) / (f (Fin.last n) : ℝ))) := by
          rw [pow_succ]; ring


/-! ### 4. Absorbed-Hadamard Attention Invariance (Zero-Online-V / Zero-Inverse-O Morphism) -/

/-- Every normalized butterfly stage is additive. -/
theorem butterflyStage_add {k : ℕ} (s : Fin k) (x y : Fin (2 ^ k) → ℝ) :
    butterflyStage s (fun i => x i + y i) = fun i => butterflyStage s x i + butterflyStage s y i := by
  funext i
  unfold butterflyStage
  ring

/-- Every normalized butterfly stage is homogeneous. -/
theorem butterflyStage_smul {k : ℕ} (s : Fin k) (c : ℝ) (x : Fin (2 ^ k) → ℝ) :
    butterflyStage s (fun i => c * x i) = fun i => c * butterflyStage s x i := by
  funext i
  unfold butterflyStage
  ring

/-- Every normalized butterfly stage preserves exact inner products (orthogonal morphism). -/
theorem butterflyStage_dotProduct {k : ℕ} (s : Fin k) (x y : Fin (2 ^ k) → ℝ) :
    dotProduct (butterflyStage s x) (butterflyStage s y) = dotProduct x y := by
  have hpol : ∀ u v : Fin (2 ^ k) → ℝ,
      2 * dotProduct u v = normSq (fun i => u i + v i) - normSq u - normSq v := by
    intro u v
    unfold normSq dotProduct
    have hpt : ∀ i : Fin (2 ^ k), (u i + v i) * (u i + v i) = u i * u i + 2 * (u i * v i) + v i * v i := by
      intro i; ring
    rw [Finset.sum_congr rfl fun i _ => hpt i, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    ring
  have h1 := hpol (butterflyStage s x) (butterflyStage s y)
  have h2 := hpol x y
  rw [← butterflyStage_add s x y, butterflyStage_normSq, butterflyStage_normSq, butterflyStage_normSq] at h1
  linarith

/-- Any composed fused FWHT butterfly pipeline preserves exact inner products. -/
theorem fwhtFused_dotProduct {k : ℕ} (stages : List (Fin k)) (x y : Fin (2 ^ k) → ℝ) :
    dotProduct (fwhtFused stages x) (fwhtFused stages y) = dotProduct x y := by
  induction stages generalizing x y with
  | nil => rfl
  | cons s rest ih =>
    simp only [fwhtFused]
    rw [ih, butterflyStage_dotProduct]

theorem fwhtFused_add {k : ℕ} (stages : List (Fin k)) (x y : Fin (2 ^ k) → ℝ) :
    fwhtFused stages (fun i => x i + y i) = fun i => fwhtFused stages x i + fwhtFused stages y i := by
  induction stages generalizing x y with
  | nil => rfl
  | cons s rest ih =>
    simp only [fwhtFused]
    rw [butterflyStage_add]
    exact ih (butterflyStage s x) (butterflyStage s y)

theorem fwhtFused_smul {k : ℕ} (stages : List (Fin k)) (c : ℝ) (x : Fin (2 ^ k) → ℝ) :
    fwhtFused stages (fun i => c * x i) = fun i => c * fwhtFused stages x i := by
  induction stages generalizing x with
  | nil => rfl
  | cons s rest ih =>
    simp only [fwhtFused]
    rw [butterflyStage_smul]
    exact ih (butterflyStage s x)

theorem fwhtFused_zero {k : ℕ} (stages : List (Fin k)) :
    fwhtFused stages (fun _ => 0) = fun _ => 0 := by
  have h := fwhtFused_smul stages 0 (fun _ => 0)
  simpa using h

theorem fwhtFused_finset_sum {k : ℕ} {ι : Type*} (S : Finset ι)
    (stages : List (Fin k)) (w : ι → ℝ) (v : ι → Fin (2 ^ k) → ℝ) :
    fwhtFused stages (fun i => ∑ t ∈ S, w t * v t i) =
      fun i => ∑ t ∈ S, w t * fwhtFused stages (v t) i := by
  classical
  induction S using Finset.induction_on with
  | empty =>
    simpa using fwhtFused_zero stages
  | insert a s ha ih =>
    have h1 : (fun i => ∑ t ∈ insert a s, w t * v t i) =
        fun i => (w a * v a i) + ∑ t ∈ s, w t * v t i := by
      funext i; exact Finset.sum_insert ha
    rw [h1, fwhtFused_add, fwhtFused_smul, ih]
    funext i
    exact (Finset.sum_insert ha).symm

/-- Exact Absorbed-Hadamard Attention Invariance (QuaRot / KVarN Fig. 7):
    Rotating Q, K, and V (with V absorbed offline into `W_v`) and applying the inverse
    transform (absorbed offline into `W_o`) yields the exact same attention output for
    every score-weighting operator `attnWeight` (including causal softmax). -/
theorem fwhtFused_attention_invariance {k T : ℕ} (stages : List (Fin k))
    (attnWeight : (Fin T → ℝ) → (Fin T → ℝ))
    (q : Fin (2 ^ k) → ℝ) (K V : Fin T → Fin (2 ^ k) → ℝ) :
    fwhtFused stages.reverse
      (fun i => ∑ t : Fin T,
        attnWeight (fun t' => dotProduct (fwhtFused stages q) (fwhtFused stages (K t'))) t *
        fwhtFused stages (V t) i) =
      fun i => ∑ t : Fin T, attnWeight (fun t' => dotProduct q (K t')) t * V t i := by
  have hscores : (fun t' : Fin T => dotProduct (fwhtFused stages q) (fwhtFused stages (K t'))) =
      fun t' : Fin T => dotProduct q (K t') := by
    funext t'; exact fwhtFused_dotProduct stages q (K t')
  rw [hscores, ← fwhtFused_finset_sum Finset.univ stages (attnWeight (fun t' => dotProduct q (K t'))) V]
  exact fwhtFused_reverse_inv stages _

/-! ### 5. Single-Byte Renormalization & 3-Byte Header Invariant for Byte-Aligned rANS -/

/-- Single-byte renormalization sufficiency and state-range invariance for byte-aligned rANS
    (`Q = B`, `B ∣ L`, e.g. `B = 256, L = 65536` so `B * L = 2^24` fits in 3 header bytes):
    emitting at most ONE byte (`x_r = if x ≥ f * L then x / B else x`) guarantees:
      (1) `x_r < f * L` (no second renormalization iteration is ever needed),
      (2) `f * L ≤ x_r * B` (the `rans_fixed_slot_capacity` lower invariant holds),
      (3) `L ≤ ransEncodeStep B f C x_r < B * L` (state stays strictly inside `[L, B * L)`). -/
theorem rans_single_byte_renorm_enc (B L f C x : ℕ)
    (hB : 0 < B) (hf : 0 < f) (hcf : C + f ≤ B) (hBL : B ∣ L)
    (hL_lo : L ≤ x) (hL_hi : x < B * L) :
    let x_r := if f * L ≤ x then x / B else x
    x_r < f * L ∧
    f * L ≤ x_r * B ∧
    L ≤ ransEncodeStep B f C x_r ∧
    ransEncodeStep B f C x_r < B * L := by
  rcases hBL with ⟨k, rfl⟩
  have hupper : ∀ x_r : ℕ, x_r < f * (B * k) → ransEncodeStep B f C x_r < B * (B * k) := by
    intro x_r hxr
    unfold ransEncodeStep
    have hdiv_lt : x_r / f < B * k := (Nat.div_lt_iff_lt_mul hf).mpr (by rw [mul_comm]; exact hxr)
    have hmod_lt : x_r % f < f := Nat.mod_lt x_r hf
    have hrem_lt : C + x_r % f < B := by omega
    calc (x_r / f) * B + C + x_r % f
        < (x_r / f) * B + B := by omega
      _ = (x_r / f + 1) * B := by ring
      _ ≤ (B * k) * B := Nat.mul_le_mul_right B hdiv_lt
      _ = B * (B * k) := by ring
  dsimp only
  split_ifs with hge
  · have hdiv_lt : x / B < f * (B * k) := by
      have h1 : x / B < B * k := (Nat.div_lt_iff_lt_mul hB).mpr (by rw [mul_comm]; exact hL_hi)
      have h2 : B * k ≤ f * (B * k) := Nat.le_mul_of_pos_left (B * k) hf
      omega
    have hfk_le : f * k ≤ x / B := by
      refine (Nat.le_div_iff_mul_le hB).mpr ?_
      calc f * k * B = f * (B * k) := by ring
        _ ≤ x := hge
    have hinv : f * (B * k) ≤ (x / B) * B := by
      calc f * (B * k) = (f * k) * B := by ring
        _ ≤ (x / B) * B := Nat.mul_le_mul_right B hfk_le
    have hk_le : k ≤ (x / B) / f := by
      refine (Nat.le_div_iff_mul_le hf).mpr ?_
      calc k * f = f * k := by ring
        _ ≤ x / B := hfk_le
    have hstep_lo : B * k ≤ ransEncodeStep B f C (x / B) := by
      unfold ransEncodeStep
      have h1 : k * B ≤ ((x / B) / f) * B := Nat.mul_le_mul_right B hk_le
      calc B * k = k * B := by ring
        _ ≤ ((x / B) / f) * B := h1
        _ ≤ ((x / B) / f) * B + C + (x / B) % f := by omega
    exact ⟨hdiv_lt, hinv, hstep_lo, hupper (x / B) hdiv_lt⟩
  · push Not at hge
    have hfB : f ≤ B := by omega
    have hinv : f * (B * k) ≤ x * B := by
      calc f * (B * k) ≤ B * (B * k) := Nat.mul_le_mul_right (B * k) hfB
        _ ≤ B * x := Nat.mul_le_mul_left B hL_lo
        _ = x * B := by ring
    have hstep_lo : B * k ≤ ransEncodeStep B f C x := by
      unfold ransEncodeStep
      have hdm : (x / f) * f + x % f = x := by rw [mul_comm]; exact Nat.div_add_mod x f
      have hmul : (x / f) * f ≤ (x / f) * B := Nat.mul_le_mul_left (x / f) hfB
      omega
    exact ⟨hge, hinv, hstep_lo, hupper x hge⟩

/-- Exact single-branch byte-renormalized rANS decode inversion:
    decoding `y = ransEncodeStep B f C x_r` via `x' = ransDecodeState B f C y`
    recovers the exact pre-renormalization state `x ∈ [L, B * L)` with a single
    branch `if x' < L then x' * B + (x % B) else x'`. -/
theorem rans_single_byte_renorm_dec (B L f C x : ℕ)
    (hB : 0 < B) (hf : 0 < f) (hcf : C + f ≤ B)
    (hL_lo : L ≤ x) (hL_hi : x < B * L) :
    let x_r := if f * L ≤ x then x / B else x
    let y := ransEncodeStep B f C x_r
    let x' := ransDecodeState B f C y
    (if x' < L then x' * B + x % B else x') = x := by
  dsimp only
  have hbij := (rans_step_bijection B f C hf hcf).2.1
  split_ifs with hge hlt hlt'
  · rw [hbij (x / B)]
    rw [mul_comm (x / B) B]
    exact Nat.div_add_mod x B
  · exfalso
    rw [hbij (x / B)] at hlt
    have hdiv_lt : x / B < L := (Nat.div_lt_iff_lt_mul hB).mpr (by rw [mul_comm]; exact hL_hi)
    exact hlt hdiv_lt
  · exfalso
    rw [hbij x] at hlt'
    omega
  · exact hbij x

/-! ### 6. Bitwise ALU Trellis Step Equivalence to `tbNext` (Zero-Table Decode Morphism) -/

/-- Register-level bitwise ALU Ungerboeck trellis transition used by the SoA Triton kernel. -/
def aluNextState (aTap bTap : ℕ) (s : ℕ) (b : Bool) : ℕ :=
  (s >>> 1) ^^^ (if (s &&& 1) == 1 then aTap else 0) ^^^ (if b then bTap else 0)

/-- Interpret the low `ν` bits of a natural number as a state vector in `Fin ν → ZMod 2`. -/
def natToStateVec {ν : ℕ} (s : ℕ) : Fin ν → ZMod 2 :=
  fun i => if Nat.testBit s i.val then 1 else 0

/-- Exact bitwise ALU equivalence to `tbNext tbM4' tbBvec4` across all `16 × 2` transitions (`ν = 4`, `a = 11, b = 7`). -/
theorem alu_trellis_step_equiv_nu4 :
    ∀ (s : Fin 16) (b : Bool),
      natToStateVec (ν := 4) (aluNextState 11 7 s.val b) =
      tbNext tbM4' tbBvec4 (natToStateVec (ν := 4) s.val) b := by
  decide

/-- Exact bitwise ALU equivalence to `tbNext tbM6' tbBvec6` across all `64 × 2` transitions (`ν = 6`, `a = 33, b = 10`). -/
theorem alu_trellis_step_equiv_nu6 :
    ∀ (s : Fin 64) (b : Bool),
      natToStateVec (ν := 6) (aluNextState 33 10 s.val b) =
      tbNext tbM6' tbBvec6 (natToStateVec (ν := 6) s.val) b := by
  decide


/-! ### 7. Zero-Multiply `M_TAP = A_TAP ^^^ B_TAP` Identity & `K`-Step `F₂`-Superposition Homomorphism -/

/-- Zero-multiply ALU trellis step directly driven by the magnitude parity bit `tau`:
    replaces `b = y0 ^^^ tau; (s >>> 1) ^^^ (y0 * A) ^^^ (b * B)` with
    `(s >>> 1) ^^^ (y0 * (A ^^^ B)) ^^^ (tau * B)`. -/
def aluTauStep (aTap bTap s : ℕ) (tau : Bool) : ℕ :=
  (s >>> 1) ^^^ (if (s &&& 1) == 1 then (aTap ^^^ bTap) else 0) ^^^ (if tau then bTap else 0)

/-- Exact zero-multiply `M_TAP = A_TAP ^^^ B_TAP` equivalence for all taps, states, and `tau`. -/
theorem aluTauStep_eq_aluNextState (aTap bTap s : ℕ) (tau : Bool) :
    aluTauStep aTap bTap s tau = aluNextState aTap bTap s (xor ((s &&& 1) == 1) tau) := by
  unfold aluTauStep aluNextState
  cases ((s &&& 1) == 1) <;> cases tau <;> simp [Nat.xor_assoc]

/- In delay coordinates bit i of h is u[t-1-i]. The trellis output is
   y = (D + D² + D³)u and tau = (1 + D³ + D⁴)u, with D a unit delay. -/
def stc2DelayState (h : ℕ) : ℕ :=
  let a := h &&& 1
  let b := (h >>> 1) &&& 1
  let c := (h >>> 2) &&& 1
  let d := (h >>> 3) &&& 1
  (a ^^^ b ^^^ c) ||| ((a ^^^ b ^^^ c ^^^ d) <<< 1) |||
    ((a ^^^ b ^^^ d) <<< 2) ||| ((b ^^^ c ^^^ d) <<< 3)

/-- Each deployed state has exactly one four-bit history. -/
theorem stc2_delay_bijection :
    ∀ s : Fin 16, ∃ h : Fin 16, stc2DelayState h.val = s.val ∧
      ∀ k : Fin 16, stc2DelayState k.val = s.val → k = h := by
  decide

/-- Conjugacy for the actual (11,7) feedback taps, including the emitted parity.
    A closed path therefore uses the last four input bits as its initial history. -/
theorem stc2_delay_step :
    ∀ h : Fin 16, ∀ u : Fin 2,
      let x := h.val
      let tau := u.val ^^^ ((x >>> 2) &&& 1) ^^^ (x >>> 3)
      (stc2DelayState x &&& 1) = ((x ^^^ (x >>> 1) ^^^ (x >>> 2)) &&& 1) ∧
      aluTauStep 11 7 (stc2DelayState x) (tau == 1) =
        stc2DelayState (((x <<< 1) ||| u.val) &&& 15) := by
  decide

/-- Fixed-width accounting for two binary planes and an independent scale field.
    This is injectivity on bit strings, not a distortion or average-rate bound. -/
theorem stc2_fixed_width_minimum (d scaleBits bits : ℕ)
    (pack : ((Fin d → Bool) × (Fin d → Bool) × (Fin scaleBits → Bool)) → (Fin bits → Bool))
    (h : Function.Injective pack) : 2*d + scaleBits ≤ bits := by
  have hc := Fintype.card_le_of_injective pack h
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, Fintype.card_bool] at hc
  rw [← pow_add, ← pow_add, ← Nat.add_assoc, ← two_mul] at hc
  exact le_of_not_gt fun hlt => (Nat.pow_lt_pow_right (by decide : 1 < 2) hlt).not_ge hc

/-- Parallel inversion of the delay polynomial in the cyclic binary shift ring.
    At length 128, n = 5: five Frobenius factors and a rotation replace 128 serial steps. -/
theorem stc2_delay_inverse {R : Type*} [CommRing R] [CharP R 2]
    (D : R) (n : ℕ) (h : D ^ (4 * 2^n) = 1) :
    let P := 1 + D^3 + D^4
    P * (D^(2^n) * P^(2^n - 1)) = 1 := by
  intro P
  have hP : P^(2^n) = D^(3 * 2^n) := by
    unfold P
    rw [add_pow_char_pow _ _ 2 n, add_pow_char_pow _ _ 2 n, one_pow,
        ← pow_mul, ← pow_mul, h, add_right_comm]
    have htwo : (1 : R) + 1 = 0 := by
      rw [one_add_one_eq_two, ← Nat.cast_ofNat, CharP.cast_eq_zero R 2]
    rw [htwo, zero_add]
  have hpos : 0 < (2 : ℕ)^n := by positivity
  rw [mul_left_comm, ← pow_succ', Nat.sub_add_cancel (Nat.succ_le_of_lt hpos),
      hP, ← pow_add, show 2^n + 3 * 2^n = 4 * 2^n by ring, h]

/-- Exact `F₂`-linearity of `aluTauStep` in `(s, tau)`. -/
theorem aluTauStep_xor (aTap bTap s₁ s₂ : ℕ) (τ₁ τ₂ : Bool) :
    aluTauStep aTap bTap (s₁ ^^^ s₂) (xor τ₁ τ₂) =
      aluTauStep aTap bTap s₁ τ₁ ^^^ aluTauStep aTap bTap s₂ τ₂ := by
  apply Nat.eq_of_testBit_eq
  intro i
  unfold aluTauStep
  simp only [Nat.testBit_xor, Nat.testBit_shiftRight, Nat.and_one_is_mod]
  have hm : (s₁ ^^^ s₂) % 2 = 1 ↔ xor (s₁ % 2 == 1) (s₂ % 2 == 1) = true := by
    have h0 := Nat.testBit_xor s₁ s₂ 0
    simp only [Nat.testBit_zero] at h0
    cases h1 : (s₁ % 2 == 1) <;> cases h2 : (s₂ % 2 == 1) <;> simp_all
  cases h1 : (s₁ % 2 == 1) <;> cases h2 : (s₂ % 2 == 1) <;> cases τ₁ <;> cases τ₂ <;>
    simp_all [Bool.xor_comm, Bool.xor_left_comm]

/-- `K`-step trellis rollout returning `(s_end, y0_mask)` where bit `j` of `y0_mask`
    is the state parity `y0` at step `j` (`0 ≤ j < K`), driven by `tauBits`. -/
def aluTauRollout (aTap bTap : ℕ) : ℕ → ℕ → ℕ → ℕ × ℕ
  | 0, s, _ => (s, 0)
  | k + 1, s, tauBits =>
    let y0 := s &&& 1
    let s' := aluTauStep aTap bTap s (Nat.testBit tauBits 0)
    let res := aluTauRollout aTap bTap k s' (tauBits >>> 1)
    (res.1, y0 ^^^ (res.2 <<< 1))

/-- Exact `K`-step `F₂`-superposition homomorphism for BOTH next state and `K`-bit parity mask:
    `aluTauRollout aTap bTap K s tauBits = (Hom_S[s] ^^^ Hom_T[tauBits], Par_S[s] ^^^ Par_T[tauBits])`
    where `(Hom_S[s], Par_S[s]) = aluTauRollout aTap bTap K s 0` and
    `(Hom_T[tauBits], Par_T[tauBits]) = aluTauRollout aTap bTap K 0 tauBits`. -/
theorem aluTauRollout_superposition (aTap bTap : ℕ) :
    ∀ (K s₁ s₂ τ₁ τ₂ : ℕ),
      (aluTauRollout aTap bTap K (s₁ ^^^ s₂) (τ₁ ^^^ τ₂)).1 =
        (aluTauRollout aTap bTap K s₁ τ₁).1 ^^^ (aluTauRollout aTap bTap K s₂ τ₂).1 ∧
      (aluTauRollout aTap bTap K (s₁ ^^^ s₂) (τ₁ ^^^ τ₂)).2 =
        (aluTauRollout aTap bTap K s₁ τ₁).2 ^^^ (aluTauRollout aTap bTap K s₂ τ₂).2 := by
  intro K
  induction K with
  | zero =>
    intro s₁ s₂ τ₁ τ₂
    simp [aluTauRollout]
  | succ k ih =>
    intro s₁ s₂ τ₁ τ₂
    simp only [aluTauRollout, Nat.testBit_xor, Nat.shiftRight_xor_distrib]
    rw [aluTauStep_xor aTap bTap s₁ s₂ (Nat.testBit τ₁ 0) (Nat.testBit τ₂ 0)]
    have hrec := ih
      (aluTauStep aTap bTap s₁ (Nat.testBit τ₁ 0))
      (aluTauStep aTap bTap s₂ (Nat.testBit τ₂ 0))
      (τ₁ >>> 1) (τ₂ >>> 1)
    refine ⟨hrec.1, ?_⟩
    rw [hrec.2]
    apply Nat.eq_of_testBit_eq
    intro i
    simp only [Nat.testBit_xor, Nat.testBit_and, Nat.testBit_shiftLeft]
    cases i with
    | zero => simp [Bool.xor_comm]
    | succ n =>
      have h1 : Nat.testBit 1 (n + 1) = false := by simp [Nat.testBit_succ]
      simp [h1]

/-- `K = 8` chunked superposition corollary: decomposing `s = s ^^^ 0` and `tau8 = 0 ^^^ tau8`
    yields exact 8-step state + 8-bit parity lookup via `Hom_S8[s] ^^^ Hom_T8[tau8]`. -/
theorem aluTauRollout_chunk8_hom (aTap bTap s tau8 : ℕ) :
    (aluTauRollout aTap bTap 8 s tau8).1 =
      (aluTauRollout aTap bTap 8 s 0).1 ^^^ (aluTauRollout aTap bTap 8 0 tau8).1 ∧
    (aluTauRollout aTap bTap 8 s tau8).2 =
      (aluTauRollout aTap bTap 8 s 0).2 ^^^ (aluTauRollout aTap bTap 8 0 tau8).2 := by
  have h := aluTauRollout_superposition aTap bTap 8 s 0 0 tau8
  simpa using h

/-! ### 8. Generalized Single-Word Renormalization (`Q ∣ B`, `B ∣ L`, e.g. 2-Symbol 16-Bit rANS) -/

/-- Generalized single-word renormalization sufficiency and state-range invariance for rANS
    with probability resolution `Q`, word radix `B` (`Q ∣ B`), and lower bound `L` (`B ∣ L`)
    (covering both 8-bit byte renorm `Q=256, B=256, L=65536` and 16-bit word renorm
    `Q=1024, B=65536, L=65536` for 2-symbol super-symbol rANS). -/
theorem rans_word_renorm_enc (Q B L f C x : ℕ)
    (hQ : 0 < Q) (hQB : Q ∣ B) (hBL : B ∣ L) (hf : 0 < f) (hcf : C + f ≤ Q)
    (hL_lo : L ≤ x) (hL_hi : x < B * L) :
    let x_max := f * (L / Q) * B
    let x_r := if x_max ≤ x then x / B else x
    x_r < x_max ∧
    f * L ≤ x_r * Q ∧
    L ≤ ransEncodeStep Q f C x_r ∧
    ransEncodeStep Q f C x_r < B * L := by
  rcases hQB with ⟨m, rfl⟩
  rcases hBL with ⟨k, rfl⟩
  have hm : 0 < m := by
    by_contra h0
    have hm0 : m = 0 := by omega
    subst hm0
    simp at hL_hi
  have hB : 0 < Q * m := Nat.mul_pos hQ hm
  have hLQ : (Q * m * k) / Q = m * k := by
    rw [show Q * m * k = Q * (m * k) by ring, Nat.mul_div_cancel_left _ hQ]
  have hupper : ∀ x_r : ℕ, x_r < f * (m * k) * (Q * m) →
      ransEncodeStep Q f C x_r < (Q * m) * (Q * m * k) := by
    intro x_r hxr
    unfold ransEncodeStep
    have hdiv_lt : x_r / f < (m * k) * (Q * m) := by
      refine (Nat.div_lt_iff_lt_mul hf).mpr ?_
      calc x_r < f * (m * k) * (Q * m) := hxr
        _ = (m * k) * (Q * m) * f := by ring
    have hmod_lt : x_r % f < f := Nat.mod_lt x_r hf
    have hrem_lt : C + x_r % f < Q := by omega
    calc (x_r / f) * Q + C + x_r % f
        < (x_r / f) * Q + Q := by omega
      _ = (x_r / f + 1) * Q := by ring
      _ ≤ ((m * k) * (Q * m)) * Q := Nat.mul_le_mul_right Q hdiv_lt
      _ = (Q * m) * (Q * m * k) := by ring
  dsimp only
  rw [hLQ]
  split_ifs with hge
  · have hdiv_lt : x / (Q * m) < f * (m * k) * (Q * m) := by
      have h1 : x / (Q * m) < Q * m * k :=
        (Nat.div_lt_iff_lt_mul hB).mpr (by rw [mul_comm]; exact hL_hi)
      have h2 : Q * m * k ≤ f * (m * k) * (Q * m) := by
        calc Q * m * k = 1 * (1 * k) * (Q * m) := by ring
          _ ≤ f * (m * k) * (Q * m) := Nat.mul_le_mul_right _ (Nat.mul_le_mul hf (Nat.mul_le_mul_right k hm))
      omega
    have hfmk_le : f * (m * k) ≤ x / (Q * m) := by
      refine (Nat.le_div_iff_mul_le hB).mpr ?_
      exact hge
    have hinv : f * (Q * m * k) ≤ (x / (Q * m)) * Q := by
      calc f * (Q * m * k) = (f * (m * k)) * Q := by ring
        _ ≤ (x / (Q * m)) * Q := Nat.mul_le_mul_right Q hfmk_le
    have hmk_le : m * k ≤ (x / (Q * m)) / f := by
      refine (Nat.le_div_iff_mul_le hf).mpr ?_
      calc m * k * f = f * (m * k) := by ring
        _ ≤ x / (Q * m) := hfmk_le
    have hstep_lo : Q * m * k ≤ ransEncodeStep Q f C (x / (Q * m)) := by
      unfold ransEncodeStep
      have h1 : (m * k) * Q ≤ ((x / (Q * m)) / f) * Q := Nat.mul_le_mul_right Q hmk_le
      calc Q * m * k = (m * k) * Q := by ring
        _ ≤ ((x / (Q * m)) / f) * Q := h1
        _ ≤ ((x / (Q * m)) / f) * Q + C + (x / (Q * m)) % f := by omega
    exact ⟨hdiv_lt, hinv, hstep_lo, hupper (x / (Q * m)) hdiv_lt⟩
  · push Not at hge
    have hfQ : f ≤ Q := by omega
    have hinv : f * (Q * m * k) ≤ x * Q := by
      calc f * (Q * m * k) ≤ Q * (Q * m * k) := Nat.mul_le_mul_right _ hfQ
        _ ≤ Q * x := Nat.mul_le_mul_left Q hL_lo
        _ = x * Q := by ring
    have hstep_lo : Q * m * k ≤ ransEncodeStep Q f C x := by
      unfold ransEncodeStep
      have hdm : (x / f) * f + x % f = x := by rw [mul_comm]; exact Nat.div_add_mod x f
      have hmul : (x / f) * f ≤ (x / f) * Q := Nat.mul_le_mul_left (x / f) hfQ
      omega
    exact ⟨hge, hinv, hstep_lo, hupper x hge⟩

/-- Exact single-branch word-renormalized rANS decode inversion (`Q ∣ B`, `B ∣ L`). -/
theorem rans_word_renorm_dec (Q B L f C x : ℕ)
    (hB : 0 < B) (hf : 0 < f) (hcf : C + f ≤ Q)
    (hL_lo : L ≤ x) (hL_hi : x < B * L) :
    let x_max := f * (L / Q) * B
    let x_r := if x_max ≤ x then x / B else x
    let y := ransEncodeStep Q f C x_r
    let x' := ransDecodeState Q f C y
    (if x' < L then x' * B + x % B else x') = x := by
  dsimp only
  have hbij := (rans_step_bijection Q f C hf hcf).2.1
  split_ifs with hge hlt hlt'
  · rw [hbij (x / B), mul_comm (x / B) B]
    exact Nat.div_add_mod x B
  · exfalso
    rw [hbij (x / B)] at hlt
    have hdiv_lt : x / B < L := (Nat.div_lt_iff_lt_mul hB).mpr (by rw [mul_comm]; exact hL_hi)
    exact hlt hdiv_lt
  · exfalso
    rw [hbij x] at hlt'
    omega
  · exact hbij x

/-! ### 8. Generalized Magnitude Antipodal Disjointness, Multi-Lane rANS Invariance & Register-Fused GQA Exactness -/

/-- **Generalized Magnitude Profile Antipodal Disjointness (Unifies Exact Spherical C* and STCQuant-Turbo):**
    For ANY strictly positive injective magnitude profile `a : ℕ → ℝ` (half-integers `m + 1/2` for spherical `C*`,
    or universal `S^{D-1}`-optimal centroids `a_0 < ... < a_{2^R-1}` for zero-rANS `STCQuant-Turbo`),
    every coordinate `± a(m_t)` is strictly nonzero, so antipodal sign absorption into the FP16 scale
    doubles the codebook (`C_TB ∩ (-C_TB) = ∅`) at zero extra bits whenever `D > 0`. -/
theorem generalized_antipodal_disjoint {D : ℕ} (hD : 0 < D)
    (a : ℕ → ℝ) (ha_pos : ∀ m, 0 < a m) (ha_inj : Function.Injective a)
    (sgn : (Fin D → ℕ) → Fin D → Bool)
    (m₁ m₂ : Fin D → ℕ)
    (hneg : ∀ t, (if sgn m₁ t then -(a (m₁ t)) else a (m₁ t)) =
                 -(if sgn m₂ t then -(a (m₂ t)) else a (m₂ t))) :
    False := by
  have hm_eq : m₁ = m₂ := by
    funext t
    have ht := hneg t
    have habs : |if sgn m₁ t then -(a (m₁ t)) else a (m₁ t)| =
                |-(if sgn m₂ t then -(a (m₂ t)) else a (m₂ t))| := congrArg abs ht
    rw [abs_neg] at habs
    have h1 : |if sgn m₁ t then -(a (m₁ t)) else a (m₁ t)| = a (m₁ t) := by
      cases sgn m₁ t <;> simp [abs_neg, abs_of_pos (ha_pos _)]
    have h2 : |if sgn m₂ t then -(a (m₂ t)) else a (m₂ t)| = a (m₂ t) := by
      cases sgn m₂ t <;> simp [abs_neg, abs_of_pos (ha_pos _)]
    rw [h1, h2] at habs
    exact ha_inj habs
  subst hm_eq
  let t0 : Fin D := ⟨0, hD⟩
  have h0 := hneg t0
  have hp := ha_pos (m₁ t0)
  cases h : sgn m₁ t0 <;> simp [h] at h0 <;> linarith

/-- **Multi-Lane Interleaved Gibbs-rANS Total Capacity Invariance:**
    Splitting `D = 4 * K` symbols across 4 interleaved rANS lanes (`I_0 ⊔ I_1 ⊔ I_2 ⊔ I_3 = Fin (4 * K)`)
    sharing ONE contiguous byte/word stream preserves the exact product of inverse symbol probabilities
    `∏_{l=0}^3 ∏_{k=0}^{K-1} w(4k + l) = ∏_{t=0}^{4K-1} w(t)`, so the combined emitted capacity obeys
    the exact same Gibbs tangent bound as single-lane rANS (zero per-lane worst-case blowup). -/
theorem multilane4_product_invariance {K : ℕ} (w : Fin (4 * K) → ℝ) :
    (∏ l : Fin 4, ∏ k : Fin K, w ⟨4 * k.val + l.val, by omega⟩) =
      ∏ t : Fin (4 * K), w t := by
  let e : Fin 4 × Fin K ≃ Fin (4 * K) :=
    { toFun := fun p => ⟨4 * p.2.val + p.1.val, by omega⟩
      invFun := fun t => (⟨t.val % 4, Nat.mod_lt _ (by norm_num)⟩,
                          ⟨t.val / 4, Nat.div_lt_of_lt_mul (by omega)⟩)
      left_inv := fun ⟨⟨l, hl⟩, ⟨k, hk⟩⟩ => by
        ext <;> dsimp
        · omega
        · omega
      right_inv := fun ⟨t, ht⟩ => by
        ext; dsimp; omega }
  rw [← Fintype.prod_prod_type']
  exact Fintype.prod_equiv e (fun p => w (e p)) w (fun _ => rfl)

/-- **Fused Zero-Materialization GQA Register Attention Exactness:**
    Computing scaled `Q @ K^T` logits and `P @ V` value sums directly in registers from decoded
    unscaled trellis codewords `u_K, u_V` and per-vector signed FP16 scales `s_K, s_V` is algebraically
    identical to materializing BF16/FP32 K and V tensors first:
      (a) `⟨q, s_K · u_K⟩ = s_K · ⟨q, u_K⟩`,
      (b) `∑_t p_t · (s_{V,t} · u_{V,t}) = ∑_t (p_t · s_{V,t}) · u_{V,t}`. -/
theorem fused_gqa_register_attention_exact {T D : ℕ}
    (q : Fin D → ℝ) (uK : Fin D → ℝ) (sK : ℝ)
    (p sV : Fin T → ℝ) (uV : Fin T → Fin D → ℝ) :
    dotProduct q (fun d => sK * uK d) = sK * dotProduct q uK ∧
    (fun d => ∑ t : Fin T, p t * (sV t * uV t d)) =
      fun d => ∑ t : Fin T, (p t * sV t) * uV t d := by
  constructor
  · unfold dotProduct
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun d _ => ?_; ring
  · funext d
    refine Finset.sum_congr rfl fun t _ => ?_; ring

end OPQ.FastMorphisms
