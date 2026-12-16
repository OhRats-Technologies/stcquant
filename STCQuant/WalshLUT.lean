import Mathlib

/-! Walsh-Hadamard lookup tables for STC2 trellis-coded weights.

Contracts.
* `sgnB b` is `(-1)^b` for `b : Bool` (`true` is the odd exponent).
* `signedSum x p = ∑ j, (-1)^(p j) * x j` for activations `x : Fin g → R`.
* `wtab n x` is the list of all `2^n` signed sums, built by the doubling recursion
  `T(x0 :: xs) = (T xs + x0) ++ (T xs - x0)`. Index `patIdx p` puts `p 0` in the most
  significant bit. Construction cost: `2^(g+1) - 2` additions (one per produced entry),
  which is below the `g * 2^g` of the radix-2 butterfly; the count is not proved in Lean.
* Section 2 proves that xoring an index equals flipping activation signs.
* Section 3 proves the binary dot product identity behind xor plus popcount.
* Section 4 expands a four-level magnitude `m : Bool → Bool → K` (bits `a`, `b`) in the
  characters `1, (-1)^a, (-1)^b, (-1)^(a+b)`, and bounds the number of sign planes
  `(-1)^(p·(s,a,b))` needed to express `(-1)^s * m a b`.
* Section 5 maps the repository STC2 levels to bits. The LUT index is `a + 2 b`, from
  `stcquant/stc2_repack.py` (`repack_stc2` docstring: magnitude index bit0 is the a plane,
  bit1 the b plane, LUT {12, 41, 72, 127}) and `patches/stc2_swar_dp4a.cu`
  (`swar_pack_4_i8`: `mag4 = 12 + 29 a + 60 b + 26 a b`). The float levels are
  `stcquant/triton_kernels.py` `_stc2_tables`: index 0 gives 0.17669999599456787,
  index 1 gives 0.6035000085830688, index 2 gives 1.055799961090088,
  index 3 gives 1.8524999618530273. So `m false false` is level 0, `m true false` is
  level 1, `m false true` is level 2, and `m true true` is level 3.
  No assignment of the four levels to `(a, b)` admits a three-plane form. -/
namespace STCQuant.WalshLUT

open Finset

/-! ## 0. Signs -/

/-- `(-1)^b` as an element of `R`. -/
def sgnB {R : Type*} [One R] [Neg R] (b : Bool) : R := if b then -1 else 1

theorem sgnB_xor {R : Type*} [Ring R] (a b : Bool) :
    (sgnB (xor a b) : R) = sgnB a * sgnB b := by
  cases a <;> cases b <;> simp [sgnB]

/-! ## 1. Walsh table -/

/-- Signed sum `∑ j, (-1)^(p j) * x j`. -/
def signedSum {R : Type*} [CommRing R] {g : ℕ} (x : Fin g → R) (p : Fin g → Bool) : R :=
  ∑ j, (sgnB (p j) : R) * x j

/-- Doubling table of all `2^n` signed sums. Entry `k` is `signedSum x p` for
`p` with `patIdx p = k`. Each level adds `±x 0` to the previous table. -/
def wtab {R : Type*} [CommRing R] : (n : ℕ) → (Fin n → R) → List R
  | 0, _ => [0]
  | n + 1, x => (wtab n (Fin.tail x)).map (· + x 0) ++ (wtab n (Fin.tail x)).map (· - x 0)

/-- Bit index of a pattern, most significant bit first. -/
def patIdx {n : ℕ} (p : Fin n → Bool) : ℕ :=
  ∑ j, (p j).toNat * 2 ^ (n - 1 - (j : ℕ))

theorem patIdx_eq {n : ℕ} (p : Fin (n + 1) → Bool) :
    patIdx p = (p 0).toNat * 2 ^ n + patIdx (Fin.tail p) := by
  unfold patIdx
  rw [Fin.sum_univ_succ]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  simp only [Fin.tail, Fin.val_succ]
  congr 2
  omega

theorem patIdx_lt {n : ℕ} (p : Fin n → Bool) : patIdx p < 2 ^ n := by
  induction n with
  | zero => simp [patIdx]
  | succ n ih =>
    rw [patIdx_eq]
    have h1 := ih (Fin.tail p)
    have hb : (p 0).toNat ≤ 1 := by cases p 0 <;> simp
    have h3 : (p 0).toNat * 2 ^ n ≤ 1 * 2 ^ n := Nat.mul_le_mul_right (2 ^ n) hb
    rw [pow_succ]
    nlinarith

theorem wtab_length {R : Type*} [CommRing R] (n : ℕ) (x : Fin n → R) :
    (wtab n x).length = 2 ^ n := by
  induction n with
  | zero => simp [wtab]
  | succ n ih =>
    simp only [wtab, List.length_append, List.length_map, ih, pow_succ]
    ring

/-- The Walsh table entry at the index of `p` is the signed sum `∑ j, (-1)^(p j) x j`.
The proof splits on the most significant bit of `p`. -/
theorem wtab_get_eq_signedSum {R : Type*} [CommRing R] (n : ℕ) (x : Fin n → R) (p : Fin n → Bool) :
    (wtab n x)[patIdx p]? = some (signedSum x p) := by
  induction n with
  | zero => simp [wtab, patIdx, signedSum]
  | succ n ih =>
    have hsig : signedSum x p =
        (sgnB (p 0) : R) * x 0 + signedSum (Fin.tail x) (Fin.tail p) := by
      unfold signedSum
      rw [Fin.sum_univ_succ]
      rfl
    have hk := patIdx_lt (Fin.tail p)
    rw [hsig, patIdx_eq]
    cases hb : p 0
    · simp only [Bool.toNat_false, zero_mul, zero_add, sgnB]
      simp only [wtab]
      rw [List.getElem?_append_left (by simp [wtab_length]; exact hk), List.getElem?_map,
        ih]
      simp only [Option.map_some, Option.some.injEq]
      simp [sgnB]
      ring
    · simp only [Bool.toNat_true, one_mul]
      simp only [wtab]
      rw [List.getElem?_append_right (by simp [wtab_length])]
      simp only [List.length_map, wtab_length, Nat.add_sub_cancel_left, List.getElem?_map, ih]
      simp only [Option.map_some, Option.some.injEq]
      simp [sgnB]
      ring

/-! ## 2. XOR re-indexing -/

/-- Xoring the index by `q` equals flipping the activation signs by `q`. -/
theorem signedSum_xor {R : Type*} [CommRing R] {g : ℕ} (x : Fin g → R)
    (p q : Fin g → Bool) :
    signedSum x (fun j => xor (p j) (q j)) = signedSum (fun j => (sgnB (q j) : R) * x j) p := by
  unfold signedSum
  apply Finset.sum_congr rfl
  intro j _
  rw [sgnB_xor]
  ring

/-! ## 3. Binary dot product -/

/-- For bit vectors, `∑ (-1)^(a i) (-1)^(b i) = n - 2 #{i | a i ≠ b i}` over `ℤ`. -/
theorem binary_dot_eq_card (n : ℕ) (a b : Fin n → Bool) :
    ∑ i, (sgnB (a i) : ℤ) * (sgnB (b i) : ℤ)
      = (n : ℤ) - 2 * ((univ.filter fun i => a i ≠ b i).card : ℤ) := by
  have h : ∀ i, (sgnB (a i) : ℤ) * (sgnB (b i) : ℤ)
      = 1 - 2 * (if a i ≠ b i then 1 else 0) := by
    intro i
    generalize a i = u
    generalize b i = v
    cases u <;> cases v <;> simp [sgnB]
  rw [Finset.sum_congr rfl (fun i _ => h i), Finset.sum_sub_distrib, ← Finset.mul_sum,
    Finset.sum_boole]
  simp

/-! ## 4. Magnitude planes

Coefficients for a four-level magnitude `m a b` (first argument `a`, second `b`). They
are `(1/4)` times the Walsh transform, so the expansion is unique (Section 4.2). -/

section Planes

variable {K : Type*} [Field K] [CharZero K]

/-- Constant coefficient. -/
def mc0 (m : Bool → Bool → K) : K :=
  (m false false + m false true + m true false + m true true) / 4

/-- Coefficient of `(-1)^a`. -/
def mc1 (m : Bool → Bool → K) : K :=
  (m false false + m false true - m true false - m true true) / 4

/-- Coefficient of `(-1)^b`. -/
def mc2 (m : Bool → Bool → K) : K :=
  (m false false - m false true + m true false - m true true) / 4

/-- Coefficient of `(-1)^(a+b)`. -/
def mc3 (m : Bool → Bool → K) : K :=
  (m false false - m false true - m true false + m true true) / 4

/-- Four-level expansion `m a b = c0 + c1 (-1)^a + c2 (-1)^b + c3 (-1)^(a+b)`. -/
theorem magnitude_expansion (m : Bool → Bool → K) (a b : Bool) :
    m a b = mc0 m + mc1 m * (sgnB a : K) + mc2 m * (sgnB b : K)
      + mc3 m * (sgnB (xor a b) : K) := by
  cases a <;> cases b <;> simp [mc0, mc1, mc2, mc3, sgnB] <;> ring

/-- Uniqueness: any expansion in the four characters has the coefficients `mc0..mc3`. -/
theorem magnitude_coeff_unique (m : Bool → Bool → K) (d0 d1 d2 d3 : K)
    (h : ∀ a b, m a b = d0 + d1 * (sgnB a : K) + d2 * (sgnB b : K)
      + d3 * (sgnB (xor a b) : K)) :
    d0 = mc0 m ∧ d1 = mc1 m ∧ d2 = mc2 m ∧ d3 = mc3 m := by
  have h1 := h false false
  have h2 := h false true
  have h3 := h true false
  have h4 := h true true
  simp [sgnB] at h1 h2 h3 h4
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [mc0, h1, h2, h3, h4]; ring
  · simp only [mc1, h1, h2, h3, h4]; ring
  · simp only [mc2, h1, h2, h3, h4]; ring
  · simp only [mc3, h1, h2, h3, h4]; ring

/-! ### 4.1 Planes over the sign bit

Characters on `(s, a, b)`: `chi3 p x = (-1)^(p · x)` with `p · x = p_s s + p_a a + p_b b`
mod 2. The four planes `(-1)^s`, `(-1)^(s+a)`, `(-1)^(s+b)`, `(-1)^(s+a+b)` are the
characters with `p_s = 1`. -/

/-- Parity `p · x` over `Bool`. Components are `(s, a, b)`. -/
def par (p x : Bool × Bool × Bool) : Bool :=
  xor (xor (p.1 && x.1) (p.2.1 && x.2.1)) (p.2.2 && x.2.2)

/-- Character `(-1)^(p · x)`. -/
def chi3 (p x : Bool × Bool × Bool) : K := sgnB (par p x)

/-- Orthogonality of the eight characters on `Bool × Bool × Bool`. -/
theorem chi3_orth (p q : Bool × Bool × Bool) :
    ∑ x : Bool × Bool × Bool, (chi3 p x : K) * chi3 q x
      = if p = q then 8 else 0 := by
  obtain ⟨p1, p2, p3⟩ := p
  obtain ⟨q1, q2, q3⟩ := q
  cases p1 <;> cases p2 <;> cases p3 <;> cases q1 <;> cases q2 <;> cases q3 <;>
    simp [chi3, par, sgnB, Fintype.sum_prod_type] <;> norm_num

/-- Coefficient of the character `p` in `f(s,a,b) = (-1)^s m(a,b)`. -/
def coeffOf (m : Bool → Bool → K) (p : Bool × Bool × Bool) : K :=
  (1 / 8 : K) * ∑ x : Bool × Bool × Bool, chi3 p x * ((sgnB x.1 : K) * m x.2.1 x.2.2)

theorem coeffOf_TFF (m : Bool → Bool → K) :
    coeffOf m (true, false, false) = mc0 m := by
  simp [coeffOf, chi3, par, sgnB, mc0, Fintype.sum_prod_type]
  ring

theorem coeffOf_TTF (m : Bool → Bool → K) :
    coeffOf m (true, true, false) = mc1 m := by
  simp [coeffOf, chi3, par, sgnB, mc1, Fintype.sum_prod_type]
  ring

theorem coeffOf_TFT (m : Bool → Bool → K) :
    coeffOf m (true, false, true) = mc2 m := by
  simp [coeffOf, chi3, par, sgnB, mc2, Fintype.sum_prod_type]
  ring

theorem coeffOf_TTT (m : Bool → Bool → K) :
    coeffOf m (true, true, true) = mc3 m := by
  simp [coeffOf, chi3, par, sgnB, mc3, Fintype.sum_prod_type]
  ring

theorem coeffOf_F (m : Bool → Bool → K) (p2 p3 : Bool) :
    coeffOf m (false, p2, p3) = 0 := by
  cases p2 <;> cases p3 <;> simp [coeffOf, chi3, par, sgnB, Fintype.sum_prod_type] <;> ring

/-- Lower bound on any plane representation. If `(-1)^s m(a,b) = ∑_{p ∈ T} d p χ_p` for
all `(s,a,b)`, then every character with nonzero coefficient lies in `T`. -/
theorem plane_mem_of_coeff_ne_zero (m : Bool → Bool → K)
    (T : Finset (Bool × Bool × Bool)) (d : Bool × Bool × Bool → K)
    (h : ∀ x : Bool × Bool × Bool, (sgnB x.1 : K) * m x.2.1 x.2.2
      = ∑ q ∈ T, d q * chi3 q x)
    (p : Bool × Bool × Bool) (hp : coeffOf m p ≠ 0) : p ∈ T := by
  by_contra hpT
  apply hp
  have hzero : ∀ q ∈ T, ∑ x : Bool × Bool × Bool, chi3 p x * (d q * chi3 q x) = 0 := by
    intro q hq
    have hne : p ≠ q := fun e => hpT (e ▸ hq)
    calc ∑ x : Bool × Bool × Bool, chi3 p x * (d q * chi3 q x)
        = d q * ∑ x : Bool × Bool × Bool, (chi3 p x : K) * chi3 q x := by
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro x _
          ring
      _ = 0 := by rw [chi3_orth, if_neg hne, mul_zero]
  have hsum : ∑ x : Bool × Bool × Bool, chi3 p x * (∑ q ∈ T, d q * chi3 q x) = 0 := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_eq_zero (fun q hq => hzero q hq)
  unfold coeffOf
  simp only [h]
  rw [hsum]
  simp

open Classical in
/-- Any representation of `(-1)^s m(a,b)` by `k` characters has `k ≥` the number of
characters with nonzero coefficient. Coefficients are unique by orthogonality, so no
representation can omit a nonzero character. -/
theorem plane_card_lower_bound (m : Bool → Bool → K)
    (T : Finset (Bool × Bool × Bool)) (d : Bool × Bool × Bool → K)
    (h : ∀ x : Bool × Bool × Bool, (sgnB x.1 : K) * m x.2.1 x.2.2
      = ∑ q ∈ T, d q * chi3 q x) :
    (univ.filter fun p : Bool × Bool × Bool => coeffOf m p ≠ 0).card ≤ T.card := by
  apply Finset.card_le_card
  intro p hp
  rw [Finset.mem_filter] at hp
  exact plane_mem_of_coeff_ne_zero m T d h p hp.2

/-- The four planes are a representation with coefficients `mc0..mc3`. -/
theorem four_plane_expansion (m : Bool → Bool → K) (x : Bool × Bool × Bool) :
    (sgnB x.1 : K) * m x.2.1 x.2.2
      = coeffOf m (true, false, false) * chi3 (true, false, false) x
        + coeffOf m (true, true, false) * chi3 (true, true, false) x
        + coeffOf m (true, false, true) * chi3 (true, false, true) x
        + coeffOf m (true, true, true) * chi3 (true, true, true) x := by
  obtain ⟨s, a, b⟩ := x
  rw [coeffOf_TFF, coeffOf_TTF, coeffOf_TFT, coeffOf_TTT]
  cases s <;> cases a <;> cases b <;> simp [chi3, par, sgnB, mc0, mc1, mc2, mc3] <;> ring

end Planes

/-! ## 5. Repository STC2 levels -/

/-- Four STC2 magnitude levels, indexed by `a + 2 b` (`stcquant/triton_kernels.py`
`_stc2_tables`). -/
def levelQ : Fin 4 → ℚ :=
  ![0.17669999599456787, 0.6035000085830688, 1.055799961090088, 1.8524999618530273]

/-- Repository mapping: `m a b = levelQ (a + 2 b)`. -/
def repoM : Bool → Bool → ℚ
  | false, false => 0.17669999599456787
  | true, false => 0.6035000085830688
  | false, true => 1.055799961090088
  | true, true => 1.8524999618530273

theorem repo_c0_pos : 0 < mc0 repoM := by norm_num [mc0, repoM]

theorem repo_c1_neg : mc1 repoM < 0 := by norm_num [mc1, repoM]

theorem repo_c2_neg : mc2 repoM < 0 := by norm_num [mc2, repoM]

/-- Interaction coefficient of the repository mapping is positive, hence nonzero. -/
theorem repo_c3_pos : 0 < mc3 repoM := by norm_num [mc3, repoM]

/-- For distinct level indices `i, j, k, l`, no pairing of the four levels has equal sums.
This covers all 24 assignments of the levels to `(a, b)`. -/
theorem levelQ_pair_sums_ne (i j k l : Fin 4) (hij : i ≠ j) (hik : i ≠ k) (hil : i ≠ l)
    (hjk : j ≠ k) (hjl : j ≠ l) (hkl : k ≠ l) :
    levelQ i + levelQ j ≠ levelQ k + levelQ l ∧
    levelQ i + levelQ k ≠ levelQ j + levelQ l ∧
    levelQ i + levelQ l ≠ levelQ j + levelQ k := by
  fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
    simp_all [levelQ] <;> norm_num

/-- For any assignment of the four levels to `(a, b)` (a bijection, encoded by distinct
indices), the constant term and all three non-constant planes are nonzero. -/
theorem assignment_coeffs_ne_zero (i00 i10 i01 i11 : Fin 4)
    (h1 : i00 ≠ i10) (h2 : i00 ≠ i01) (h3 : i00 ≠ i11)
    (h4 : i10 ≠ i01) (h5 : i10 ≠ i11) (h6 : i01 ≠ i11) (m : Bool → Bool → ℚ)
    (hm00 : m false false = levelQ i00) (hm10 : m true false = levelQ i10)
    (hm01 : m false true = levelQ i01) (hm11 : m true true = levelQ i11) :
    mc1 m ≠ 0 ∧ mc2 m ≠ 0 ∧ mc3 m ≠ 0 ∧ mc0 m ≠ 0 := by
  obtain ⟨p1, p2, p3⟩ := levelQ_pair_sums_ne i00 i10 i01 i11 h1 h2 h3 h4 h5 h6
  have hpos : ∀ i, 0 < levelQ i := by intro i; fin_cases i <;> norm_num [levelQ]
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [mc1, hm00, hm10, hm01, hm11]
    intro h; apply p2
    linarith
  · simp only [mc2, hm00, hm10, hm01, hm11]
    intro h; apply p1
    linarith
  · simp only [mc3, hm00, hm10, hm01, hm11]
    intro h; apply p3
    linarith
  · simp only [mc0, hm00, hm10, hm01, hm11]
    have := hpos i00; have := hpos i10; have := hpos i01; have := hpos i11
    intro h; linarith

/-- Lower bound for the repository mapping: any representation of `(-1)^s m(a,b)` by sign
planes needs all four planes, so no three-plane form exists. -/
theorem repo_needs_four_planes (T : Finset (Bool × Bool × Bool))
    (d : Bool × Bool × Bool → ℚ)
    (h : ∀ x : Bool × Bool × Bool, (sgnB x.1 : ℚ) * repoM x.2.1 x.2.2
      = ∑ q ∈ T, d q * chi3 q x) :
    4 ≤ T.card := by
  have hsub : ({(true, false, false), (true, true, false), (true, false, true),
      (true, true, true)} : Finset (Bool × Bool × Bool)) ⊆ T := by
    intro p hp
    apply plane_mem_of_coeff_ne_zero repoM T d h p
    simp only [Finset.mem_insert, Finset.mem_singleton] at hp
    rcases hp with rfl | rfl | rfl | rfl
    · rw [coeffOf_TFF]; exact ne_of_gt repo_c0_pos
    · rw [coeffOf_TTF]; exact ne_of_lt repo_c1_neg
    · rw [coeffOf_TFT]; exact ne_of_lt repo_c2_neg
    · rw [coeffOf_TTT]; exact ne_of_gt repo_c3_pos
  have hcard := Finset.card_le_card hsub
  have h4 : ({(true, false, false), (true, true, false), (true, false, true),
      (true, true, true)} : Finset (Bool × Bool × Bool)).card = 4 := by decide
  omega

/-- Lower bound for every assignment of the four levels to `(a, b)`. -/
theorem assignment_needs_four_planes (i00 i10 i01 i11 : Fin 4)
    (h1 : i00 ≠ i10) (h2 : i00 ≠ i01) (h3 : i00 ≠ i11)
    (h4 : i10 ≠ i01) (h5 : i10 ≠ i11) (h6 : i01 ≠ i11) (m : Bool → Bool → ℚ)
    (hm00 : m false false = levelQ i00) (hm10 : m true false = levelQ i10)
    (hm01 : m false true = levelQ i01) (hm11 : m true true = levelQ i11)
    (T : Finset (Bool × Bool × Bool)) (d : Bool × Bool × Bool → ℚ)
    (h : ∀ x : Bool × Bool × Bool, (sgnB x.1 : ℚ) * m x.2.1 x.2.2
      = ∑ q ∈ T, d q * chi3 q x) :
    4 ≤ T.card := by
  obtain ⟨n1, n2, n3, n0⟩ := assignment_coeffs_ne_zero i00 i10 i01 i11 h1 h2 h3 h4 h5 h6 m
    hm00 hm10 hm01 hm11
  have hsub : ({(true, false, false), (true, true, false), (true, false, true),
      (true, true, true)} : Finset (Bool × Bool × Bool)) ⊆ T := by
    intro p hp
    apply plane_mem_of_coeff_ne_zero m T d h p
    simp only [Finset.mem_insert, Finset.mem_singleton] at hp
    rcases hp with rfl | rfl | rfl | rfl
    · rw [coeffOf_TFF]; exact n0
    · rw [coeffOf_TTF]; exact n1
    · rw [coeffOf_TFT]; exact n2
    · rw [coeffOf_TTT]; exact n3
  have hcard := Finset.card_le_card hsub
  have h4' : ({(true, false, false), (true, true, false), (true, false, true),
      (true, true, true)} : Finset (Bool × Bool × Bool)).card = 4 := by decide
  omega

end STCQuant.WalshLUT
