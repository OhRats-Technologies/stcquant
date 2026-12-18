import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic

/-!
# Bilinear GF(2)-to-`mma.b1` Attention Homomorphism and Certified Tail Pruning

Formalizes the mathematical structure behind lookup-free bit-plane attention over
multi-stage F2BP-compressed keys (`patches/qsa_f2bp_kv.cu`) and documents the
associated low-rank obstruction (`Dead End #66`):

1. `low_rank_storage_obstruction`: rank-`r` factorization of an `M × N` matrix
   strictly reduces weight traffic iff `r < M * N / (M + N)`.
2. `bipolar_odd_expansion_exact`: every `B`-bit unsigned index `k < 2 ^ B`
   encodes the exact odd-integer bipolar value `(2 ^ B - 1) - 2 * k` via
   `∑ a, 2^a * boolSign (k.testBit a)`.
3. `bitplane_xor_popc_dot_exact`: the signed `±1` inner product of two length-`D`
   bit-planes equals `D - 2 * popc(u ⊕ v)`.
4. `f2bp_bilinear_mmab1_homomorphism`: the inner product between a `B_q`-plane
   bipolar query and an `S`-stage, `P`-plane linear bit-plane key factors
   identically into shift-weighted `XOR+POPC` (`mma.b1`) contractions with zero
   LUT decoding.
5. `softmax_tail_pruning_direct_bound` & `softmax_tail_pruning_renorm_bound`:
   pruning softmax weights outside an active support `A` with dropped mass `δ`
   incurs vector norm error at most `δ * V_max` (direct) or `2 * δ * V_max`
   (renormalized) in any real normed space `E`.
-/

namespace STCQuant.F2BP.BilinearBitplaneAttention

open scoped BigOperators
open Finset

/-- Signed bipolar bit map: `false ↦ +1`, `true ↦ -1`. -/
def boolSign (b : Bool) : ℝ :=
  if b then (-1 : ℝ) else (1 : ℝ)

/-- Hamming distance (`popcount(u XOR v)`) between two length-`D` bit-planes. -/
def popcXor {D : ℕ} (u v : Fin D → Bool) : ℕ :=
  (Finset.univ.filter fun d : Fin D => xor (u d) (v d) = true).card

lemma boolSign_mul_eq_xor (a b : Bool) :
    boolSign a * boolSign b = boolSign (xor a b) := by
  cases a <;> cases b <;> simp [boolSign]

lemma boolSign_eq_one_sub_two (b : Bool) :
    boolSign b = 1 - 2 * (if b then (1 : ℝ) else 0) := by
  cases b <;> norm_num [boolSign]

lemma geom_sum_two_real (B : ℕ) :
    ∑ a : Fin B, (2 : ℝ) ^ (a : ℕ) = (2 : ℝ) ^ B - 1 := by
  induction B with
  | zero => simp
  | succ n ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [ih]
    ring

/-- **Low-rank storage obstruction (`Dead End #66`)**:
Factoring an `M × N` matrix into `(M × r) * (r × N)` strictly reduces stored
parameters and HBM traffic iff `r < M * N / (M + N)`. Conversely, whenever
`r * (M + N) ≥ M * N`, factorization offers no byte reduction. -/
theorem low_rank_storage_obstruction (M N r : ℕ) (hM : 0 < M) (hN : 0 < N) :
    r * (M + N) < M * N ↔ (r : ℝ) < ((M * N : ℕ) : ℝ) / ((M + N : ℕ) : ℝ) := by
  have hMN_pos : (0 : ℝ) < ((M + N : ℕ) : ℝ) := by positivity
  rw [lt_div_iff₀ hMN_pos]
  exact_mod_cast Iff.rfl

/-- **Exact `B`-bit odd-integer bipolar expansion**:
For any `B` and `k < 2 ^ B`, summing `2 ^ a * boolSign (k.testBit a)` over
`a ∈ Fin B` yields `(2 ^ B - 1) - 2 * k`. -/
theorem bipolar_odd_expansion_exact :
    ∀ (B k : ℕ), k < 2 ^ B →
      ∑ a : Fin B, (2 : ℝ) ^ (a : ℕ) * boolSign (Nat.testBit k (a : ℕ)) =
        ((2 : ℝ) ^ B - 1) - 2 * (k : ℝ) := by
  intro B
  induction B with
  | zero =>
    intro k hk
    have hk0 : k = 0 := Nat.lt_one_iff.mp hk
    subst hk0
    simp
  | succ n ih =>
    intro k hk
    have hk_div : k / 2 < 2 ^ n := by
      have : 2 * (k / 2) ≤ k := Nat.mul_div_le k 2
      have hpow : 2 ^ (n + 1) = 2 * 2 ^ n := by ring
      omega
    rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero, pow_zero, one_mul, Fin.val_succ]
    have hshift :
        ∑ i : Fin n, (2 : ℝ) ^ ((i : ℕ) + 1) * boolSign (Nat.testBit k ((i : ℕ) + 1)) =
          2 * ∑ i : Fin n, (2 : ℝ) ^ (i : ℕ) * boolSign (Nat.testBit (k / 2) (i : ℕ)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Nat.testBit_succ, pow_succ']
      ring
    rw [hshift, ih (k / 2) hk_div]
    have hmod : (k : ℝ) = 2 * ((k / 2 : ℕ) : ℝ) + ((k % 2 : ℕ) : ℝ) := by
      have := (Nat.div_add_mod k 2).symm
      exact_mod_cast this
    have hbit0 : boolSign (Nat.testBit k 0) = 1 - 2 * ((k % 2 : ℕ) : ℝ) := by
      rw [Nat.testBit_zero]
      rcases Nat.mod_two_eq_zero_or_one k with h0 | h1
      · simp [h0, boolSign]
      · simp [h1, boolSign]; norm_num
    rw [hbit0, hmod, pow_succ']
    ring

/-- **Exact `XOR + POPC` inner-product identity**:
The bipolar inner product of two length-`D` bit-planes equals `D - 2 * popcXor u v`. -/
theorem bitplane_xor_popc_dot_exact {D : ℕ} (u v : Fin D → Bool) :
    ∑ d : Fin D, boolSign (u d) * boolSign (v d) = (D : ℝ) - 2 * (popcXor u v : ℝ) := by
  have hstep :
      ∑ d : Fin D, boolSign (u d) * boolSign (v d) =
        ∑ d : Fin D, ((1 : ℝ) - 2 * (if xor (u d) (v d) = true then (1 : ℝ) else 0)) := by
    refine Finset.sum_congr rfl fun d _ => ?_
    rw [boolSign_mul_eq_xor, boolSign_eq_one_sub_two]
  rw [hstep, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one, ← Finset.mul_sum, Finset.sum_boole]
  rfl

/-- **Bilinear `GF(2)`-to-`mma.b1` attention homomorphism**:
The inner product between a `B_q`-plane bipolar query
`q̂ d = γ * ∑ a, 2^a * boolSign (U a d)` and an `S`-stage, `P`-plane linear
bit-plane key `k d = ∑ r, s r * ∑ b, w b * boolSign (K r b d)` equals the
shift-weighted `XOR + POPC` tensor-core contraction with zero LUT lookups. -/
theorem f2bp_bilinear_mmab1_homomorphism {D Bq S P : ℕ}
    (γ : ℝ) (U : Fin Bq → Fin D → Bool)
    (s : Fin S → ℝ) (w : Fin P → ℝ) (K : Fin S → Fin P → Fin D → Bool) :
    ∑ d : Fin D,
      (γ * ∑ a : Fin Bq, (2 : ℝ) ^ (a : ℕ) * boolSign (U a d)) *
        (∑ r : Fin S, s r * ∑ b : Fin P, w b * boolSign (K r b d)) =
      γ * ∑ r : Fin S, s r * ∑ b : Fin P, w b *
        ((D : ℝ) * ((2 : ℝ) ^ Bq - 1) -
          2 * ∑ a : Fin Bq, (2 : ℝ) ^ (a : ℕ) * (popcXor (U a) (K r b) : ℝ)) := by
  have hterm : ∀ d : Fin D,
      (γ * ∑ a : Fin Bq, (2 : ℝ) ^ (a : ℕ) * boolSign (U a d)) *
        (∑ r : Fin S, s r * ∑ b : Fin P, w b * boolSign (K r b d)) =
      γ * ∑ r : Fin S, s r * ∑ b : Fin P, w b *
        ∑ a : Fin Bq, (2 : ℝ) ^ (a : ℕ) * (boolSign (U a d) * boolSign (K r b d)) := by
    intro d
    rw [mul_assoc]
    congr 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [mul_left_comm, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [mul_left_comm, Finset.sum_mul]
    congr 1
    refine Finset.sum_congr rfl fun a _ => ?_
    ring
  have h1 :
      ∑ d : Fin D,
        (γ * ∑ a : Fin Bq, (2 : ℝ) ^ (a : ℕ) * boolSign (U a d)) *
          (∑ r : Fin S, s r * ∑ b : Fin P, w b * boolSign (K r b d)) =
      γ * ∑ r : Fin S, s r * ∑ b : Fin P, w b *
        ∑ a : Fin Bq, (2 : ℝ) ^ (a : ℕ) *
          ∑ d : Fin D, boolSign (U a d) * boolSign (K r b d) := by
    simp_rw [hterm, ← Finset.mul_sum]
    congr 1
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [← Finset.mul_sum]
    congr 1
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [← Finset.mul_sum]
    congr 1
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [← Finset.mul_sum]
  rw [h1]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun b _ => ?_
  congr 1
  have hinner :
      ∑ a : Fin Bq, (2 : ℝ) ^ (a : ℕ) * ∑ d : Fin D, boolSign (U a d) * boolSign (K r b d) =
        ∑ a : Fin Bq, ((2 : ℝ) ^ (a : ℕ) * (D : ℝ) -
          2 * ((2 : ℝ) ^ (a : ℕ) * (popcXor (U a) (K r b) : ℝ))) := by
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [bitplane_xor_popc_dot_exact]
    ring
  rw [hinner, Finset.sum_sub_distrib, ← Finset.sum_mul, geom_sum_two_real, ← Finset.mul_sum]
  ring

section SoftmaxTailPruning

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- **Certified direct softmax tail pruning bound**:
Dropping value indices outside an active support `A ⊆ Fin N` whose total
attention probability mass is `δ = ∑ i ∈ Aᶜ, p i` incurs error at most `δ * Vmax`
in any real normed space `E`. -/
theorem softmax_tail_pruning_direct_bound {N : ℕ}
    (p : Fin N → ℝ) (v : Fin N → E) (A : Finset (Fin N)) (Vmax : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hv : ∀ i, ‖v i‖ ≤ Vmax) :
    ‖(∑ i : Fin N, p i • v i) - (∑ i ∈ A, p i • v i)‖ ≤ (∑ i ∈ Aᶜ, p i) * Vmax := by
  have hsplit : (∑ i : Fin N, p i • v i) - (∑ i ∈ A, p i • v i) = ∑ i ∈ Aᶜ, p i • v i := by
    have h := Finset.sum_add_sum_compl A (fun i : Fin N => p i • v i)
    exact sub_eq_of_eq_add' h.symm
  rw [hsplit]
  calc
    ‖∑ i ∈ Aᶜ, p i • v i‖ ≤ ∑ i ∈ Aᶜ, ‖p i • v i‖ := norm_sum_le _ _
    _ = ∑ i ∈ Aᶜ, p i * ‖v i‖ := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [norm_smul, Real.norm_of_nonneg (hp i)]
    _ ≤ ∑ i ∈ Aᶜ, p i * Vmax := by
        refine Finset.sum_le_sum fun i _ => ?_
        exact mul_le_mul_of_nonneg_left (hv i) (hp i)
    _ = (∑ i ∈ Aᶜ, p i) * Vmax := (Finset.sum_mul _ _ _).symm

/-- **Certified renormalized softmax tail pruning bound**:
Renormalizing the kept attention weights on `A` by `1 / (1 - δ)` (where
`δ = ∑ i ∈ Aᶜ, p i < 1`) incurs error at most `2 * δ * Vmax` in any real normed
space `E`. -/
theorem softmax_tail_pruning_renorm_bound {N : ℕ}
    (p : Fin N → ℝ) (v : Fin N → E) (A : Finset (Fin N)) (Vmax : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i : Fin N, p i = 1)
    (hδlt : ∑ i ∈ Aᶜ, p i < 1) (hv : ∀ i, ‖v i‖ ≤ Vmax) :
    let δ := ∑ i ∈ Aᶜ, p i
    ‖(∑ i : Fin N, p i • v i) - (∑ i ∈ A, (p i / (1 - δ)) • v i)‖ ≤ 2 * δ * Vmax := by
  intro δ
  have hA_sum : ∑ i ∈ A, p i = 1 - δ := by
    have h := Finset.sum_add_sum_compl A p
    linarith
  have h1m_pos : 0 < 1 - δ := by linarith
  have hδ_nonneg : 0 ≤ δ := Finset.sum_nonneg fun i _ => hp i
  have hdecomp :
      (∑ i : Fin N, p i • v i) - (∑ i ∈ A, (p i / (1 - δ)) • v i) =
        ((∑ i : Fin N, p i • v i) - (∑ i ∈ A, p i • v i)) -
          (δ / (1 - δ)) • (∑ i ∈ A, p i • v i) := by
    have hcoeff : ∀ i ∈ A, (p i / (1 - δ)) • v i = p i • v i + ((δ / (1 - δ)) * p i) • v i := by
      intro i _
      rw [← add_smul]
      congr 1
      field_simp [h1m_pos.ne']
      ring
    rw [Finset.sum_congr rfl hcoeff, Finset.sum_add_distrib]
    have hsmul :
        ∑ i ∈ A, ((δ / (1 - δ)) * p i) • v i = (δ / (1 - δ)) • ∑ i ∈ A, p i • v i := by
      rw [Finset.smul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [mul_smul]
    rw [hsmul]
    abel
  rw [hdecomp]
  have h1 := softmax_tail_pruning_direct_bound p v A Vmax hp hv
  have h2 : ‖(δ / (1 - δ)) • ∑ i ∈ A, p i • v i‖ ≤ δ * Vmax := by
    rw [norm_smul, Real.norm_of_nonneg (div_nonneg hδ_nonneg h1m_pos.le)]
    have hA_norm : ‖∑ i ∈ A, p i • v i‖ ≤ (1 - δ) * Vmax := by
      calc
        ‖∑ i ∈ A, p i • v i‖ ≤ ∑ i ∈ A, ‖p i • v i‖ := norm_sum_le _ _
        _ = ∑ i ∈ A, p i * ‖v i‖ := by
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [norm_smul, Real.norm_of_nonneg (hp i)]
        _ ≤ ∑ i ∈ A, p i * Vmax := by
            refine Finset.sum_le_sum fun i _ => ?_
            exact mul_le_mul_of_nonneg_left (hv i) (hp i)
        _ = (∑ i ∈ A, p i) * Vmax := (Finset.sum_mul _ _ _).symm
        _ = (1 - δ) * Vmax := by rw [hA_sum]
    calc
      (δ / (1 - δ)) * ‖∑ i ∈ A, p i • v i‖ ≤ (δ / (1 - δ)) * ((1 - δ) * Vmax) :=
        mul_le_mul_of_nonneg_left hA_norm (div_nonneg hδ_nonneg h1m_pos.le)
      _ = δ * Vmax := by field_simp [h1m_pos.ne']
  calc
    ‖((∑ i : Fin N, p i • v i) - (∑ i ∈ A, p i • v i)) -
        (δ / (1 - δ)) • (∑ i ∈ A, p i • v i)‖
      ≤ ‖(∑ i : Fin N, p i • v i) - (∑ i ∈ A, p i • v i)‖ +
          ‖(δ / (1 - δ)) • (∑ i ∈ A, p i • v i)‖ := norm_sub_le _ _
    _ ≤ δ * Vmax + δ * Vmax := add_le_add h1 h2
    _ = 2 * δ * Vmax := by ring

end SoftmaxTailPruning

end STCQuant.F2BP.BilinearBitplaneAttention
