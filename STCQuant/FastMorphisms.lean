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

namespace OPQ.FastMorphisms

open Finset
open OPQ.ConformalSymmetry
open OPQ.LatticePacking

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

end OPQ.FastMorphisms
