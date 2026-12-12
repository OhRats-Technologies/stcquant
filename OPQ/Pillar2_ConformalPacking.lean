/-
  OPQ/Pillar2_ConformalPacking.lean
  Pillar II: Conformal Lattice Packing (Axis 4 & Conformal Obstruction).

  Machine-checked Lean 4 proofs for:
    1. 1D Panter-Dite vs. 8D E_8 Zador-Gersho packing x shaping factorization
    2. Conway-Sloane nested Voronoi coset bijection (Lambda / q Lambda)
    3. Conformal Obstruction of Radial Companding in dimension m >= 2
    4. Pythagorean 1D Lloyd-cell certificate for integer-ratio scalar fallback
-/
import Mathlib

namespace OPQ.Pillar2_ConformalPacking

open Finset Real Matrix

/-! ### 3. Axes 4 & 5 Platonic Gap: Panter-Dite Space-Filling × Shaping Factorization -/

/-- **Exact Space-Filling × Shaping Factorization of Fixed-Rate Scalar Quantization**:
The asymptotic gap `√3 * π / 2` (`4.35 dB`) between fixed-rate 1D Gaussian Lloyd-Max and
Shannon's lower bound `4^(-b)` factors identically into:
  - Axis 4 (Lattice Space-Filling, `m = 1` vs. `m → ∞`): `π * e / 6 ∈ (1.42, 1.43)` (`1.53 dB`)
  - Axis 5 (Entropy / Shaping, fixed-rate vs. ECSQ):     `3 * √3 / e ∈ (1.90, 1.92)` (`2.81 dB`)
Plus the concrete `b = 2` certificate showing the combined 2-bit gap is `< 1.88x` (`2.74 dB`). -/
theorem panter_dite_factorization_and_bounds :
    let C_total : ℝ := Real.sqrt 3 * Real.pi / 2
    let C_space : ℝ := Real.pi * Real.exp 1 / 6
    let C_shape : ℝ := 3 * Real.sqrt 3 / Real.exp 1
    C_total = C_space * C_shape ∧
    (142 / 100 : ℝ) < C_space ∧ C_space < (143 / 100 : ℝ) ∧
    (190 / 100 : ℝ) < C_shape ∧ C_shape < (192 / 100 : ℝ) ∧
    (271 / 100 : ℝ) < C_total ∧ C_total < (273 / 100 : ℝ) ∧
    (11748 / 100000 : ℝ) / ((4 : ℝ) ^ (-(2 : ℝ))) < (188 / 100 : ℝ) := by
  intro C_total C_space C_shape
  have he_pos : 0 < Real.exp 1 := Real.exp_pos 1
  have he_ne : Real.exp 1 ≠ 0 := ne_of_gt he_pos
  have hpi_gt : (3.1415 : ℝ) < Real.pi := Real.pi_gt_d4
  have hpi_lt : Real.pi < (3.1416 : ℝ) := Real.pi_lt_d4
  have he_gt : (2.7182818283 : ℝ) < Real.exp 1 := Real.exp_one_gt_d9
  have he_lt : Real.exp 1 < (2.7182818286 : ℝ) := Real.exp_one_lt_d9
  have hsq3_pos : 0 < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
  have hsq3_sq : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hsq3_gt : (1.732 : ℝ) < Real.sqrt 3 := by nlinarith
  have hsq3_lt : Real.sqrt 3 < (1.733 : ℝ) := by nlinarith
  have hfact : C_total = C_space * C_shape := by
    dsimp only [C_total, C_space, C_shape]
    field_simp
    ring
  have hsp_lo : (142 / 100 : ℝ) < C_space := by dsimp only [C_space]; nlinarith
  have hsp_hi : C_space < (143 / 100 : ℝ) := by dsimp only [C_space]; nlinarith
  have hsh_lo : (190 / 100 : ℝ) < C_shape := by
    dsimp only [C_shape]; rw [lt_div_iff₀ he_pos]; nlinarith
  have hsh_hi : C_shape < (192 / 100 : ℝ) := by
    dsimp only [C_shape]; rw [div_lt_iff₀ he_pos]; nlinarith
  have htot_lo : (271 / 100 : ℝ) < C_total := by dsimp only [C_total]; nlinarith
  have htot_hi : C_total < (273 / 100 : ℝ) := by dsimp only [C_total]; nlinarith
  have h2bit : (11748 / 100000 : ℝ) / ((4 : ℝ) ^ (-(2 : ℝ))) < (188 / 100 : ℝ) := by
    have h4m2 : (4 : ℝ) ^ (-(2 : ℝ)) = 1 / 16 := by
      rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4)]
      norm_num
    rw [h4m2]
    norm_num
  exact ⟨hfact, hsp_lo, hsp_hi, hsh_lo, hsh_hi, htot_lo, htot_hi, h2bit⟩


/-! ### 3. Axes 4 & 5 Unified: Zador-Gersho Dimensional Gain (E_8 vs 1D Scalar) -/

/-- **Zador-Gersho 8D `E_8` Space-Filling x Shaping Factorization**:
For an 8D isotropic Gaussian source quantized with `E_8` (`G(E_8) <= 0.071683`),
the asymptotic distortion constant above Shannon's bound `4^(-b)` factors identically into:
  - Axis 4 (Space-Filling): `G_8 * 2*pi*e < 1.225x` (`+0.88 dB`, down from `1.423x` / `+1.53 dB`)
  - Axis 5 (8D Spherical Shaping): `(10/8)^5 / e < 1.124x` (`+0.50 dB`, down from `1.912x` / `+2.81 dB`)
  - Combined `C_8 < 1.376x` (`+1.38 dB`), cutting total gap by `> 1.97x` vs. 1D Lloyd-Max (`> 2.71x`). -/
theorem zador_gersho_e8_bounds :
    let G8 : ℝ := 71683 / 1000000
    let C_space8 : ℝ := G8 * (2 * Real.pi * Real.exp 1)
    let C_shape8 : ℝ := ((10 / 8 : ℝ) ^ 5) / Real.exp 1
    let C_total8 : ℝ := G8 * (2 * Real.pi) * ((10 / 8 : ℝ) ^ 5)
    C_total8 = C_space8 * C_shape8 ∧
    C_space8 < (1225 / 1000 : ℝ) ∧
    C_shape8 < (1124 / 1000 : ℝ) ∧
    C_total8 < (1376 / 1000 : ℝ) := by
  intro G8 C_space8 C_shape8 C_total8
  have he_pos : 0 < Real.exp 1 := Real.exp_pos 1
  have he_ne : Real.exp 1 ≠ 0 := ne_of_gt he_pos
  have hpi_lt : Real.pi < (3.1416 : ℝ) := Real.pi_lt_d4
  have he_gt : (2.7182818 : ℝ) < Real.exp 1 := lt_trans (by norm_num) Real.exp_one_gt_d9
  have he_lt : Real.exp 1 < (2.7182819 : ℝ) := lt_trans Real.exp_one_lt_d9 (by norm_num)
  refine ⟨?_, ?_, ?_, ?_⟩
  · dsimp only [C_total8, C_space8, C_shape8]
    field_simp
  · dsimp only [C_space8, G8]
    nlinarith
  · dsimp only [C_shape8]
    rw [div_lt_iff₀ he_pos]
    norm_num at *
    linarith
  · dsimp only [C_total8, G8]
    nlinarith

/-! ### 4. Conway-Sloane Nested Lattice Voronoi Code Bijection (`Lambda / q Lambda`) -/

/-- **Nested Lattice Voronoi Code Bijection (Exact `q^m` Codewords, Zero LUTs)**:
For any integer radix `q >= 1`, lattice generator `B` with inverse `Binv` (`Binv * B = 1`),
arbitrary shift `a`, and arbitrary lattice rounding coordinates `u(k) : Fin m -> Z`, the
Conway-Sloane Voronoi codeword `c(k) = (B * k - a) - q * (B * u(k))` is strictly injective
on `Fin m -> Fin q`, guaranteeing exactly `q^m` distinct codewords at fixed rate `log2(q)`
with algebraic inverse `k = (Binv * (c + a)) mod q`. -/
theorem nested_voronoi_coset_bijection {m : ℕ} (q : ℕ) (_hq : 0 < q)
    (B Binv : Matrix (Fin m) (Fin m) ℝ) (hinv : Binv * B = 1)
    (a : Fin m → ℝ)
    (u : (Fin m → Fin q) → (Fin m → ℤ)) :
    let decode : (Fin m → Fin q) → (Fin m → ℝ) := fun k =>
      fun i => (B.mulVec (fun j => ((k j : ℕ) : ℝ)) i - a i) -
               (q : ℝ) * (B.mulVec (fun j => (u k j : ℝ)) i)
    Function.Injective decode := by
  intro decode k1 k2 heq
  have hmul : ∀ i : Fin m,
      ((k1 i : ℕ) : ℝ) - (q : ℝ) * (u k1 i : ℝ) =
      ((k2 i : ℕ) : ℝ) - (q : ℝ) * (u k2 i : ℝ) := by
    have hvec : (fun i => decode k1 i + a i) = (fun i => decode k2 i + a i) := by
      funext i; rw [congr_fun heq i]
    have hlin : ∀ k : Fin m → Fin q,
        Binv.mulVec (fun i => decode k i + a i) =
        fun i => ((k i : ℕ) : ℝ) - (q : ℝ) * (u k i : ℝ) := by
      intro k
      have harg : (fun i => decode k i + a i) =
          B.mulVec (fun j => ((k j : ℕ) : ℝ) - (q : ℝ) * (u k j : ℝ)) := by
        funext i
        dsimp only [decode]
        have hsub : (B.mulVec (fun j => ((k j : ℕ) : ℝ)) i - a i) -
            (q : ℝ) * (B.mulVec (fun j => (u k j : ℝ)) i) + a i =
            B.mulVec (fun j => ((k j : ℕ) : ℝ)) i -
            (q : ℝ) * (B.mulVec (fun j => (u k j : ℝ)) i) := by ring
        rw [hsub]
        simp only [Matrix.mulVec, dotProduct, mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
        congr 1
        apply Finset.sum_congr rfl; intro j _; ring
      rw [harg, Matrix.mulVec_mulVec, hinv, Matrix.one_mulVec]
    have h12 := congr_arg (Binv.mulVec) hvec
    rw [hlin k1, hlin k2] at h12
    exact fun i => congr_fun h12 i
  funext i
  have hint : ((k1 i : ℕ) : ℤ) - (q : ℤ) * u k1 i = ((k2 i : ℕ) : ℤ) - (q : ℤ) * u k2 i := by
    exact_mod_cast hmul i
  have hmod : ((k1 i : ℕ) : ℤ) % (q : ℤ) = ((k2 i : ℕ) : ℤ) % (q : ℤ) := by
    have h1 : (((k1 i : ℕ) : ℤ) - (q : ℤ) * u k1 i) % (q : ℤ) = ((k1 i : ℕ) : ℤ) % (q : ℤ) := by
      rw [sub_eq_add_neg, ← mul_neg, Int.add_mul_emod_self_left]
    have h2 : (((k2 i : ℕ) : ℤ) - (q : ℤ) * u k2 i) % (q : ℤ) = ((k2 i : ℕ) : ℤ) % (q : ℤ) := by
      rw [sub_eq_add_neg, ← mul_neg, Int.add_mul_emod_self_left]
    rw [← h1, ← h2, hint]
  have hk1 : ((k1 i : ℕ) : ℤ) % (q : ℤ) = ((k1 i : ℕ) : ℤ) :=
    Int.emod_eq_of_lt (Int.natCast_nonneg _) (Int.ofNat_lt.mpr (k1 i).isLt)
  have hk2 : ((k2 i : ℕ) : ℤ) % (q : ℤ) = ((k2 i : ℕ) : ℤ) :=
    Int.emod_eq_of_lt (Int.natCast_nonneg _) (Int.ofNat_lt.mpr (k2 i).isLt)
  rw [hk1, hk2] at hmod
  exact Fin.ext (Int.ofNat.inj hmod)


/-! ### Theorem 10: Conformal Obstruction of Radial Companding in Dimension m ≥ 2

For any smooth monotone radial map φ(x) = (g(r)/r) x on ℝᵐ (r = ‖x‖₂), the inverse Jacobian
Dφ⁻¹ has radial singular value σ_r = 1/g'(r) (multiplicity 1) and tangential singular value
σ_t = r/g(r) (multiplicity m - 1). Pulling isotropic lattice error through Dφ⁻¹ yields local
distortion factor (σ_r² + (m - 1) σ_t²) / m, which strictly exceeds the conformal determinant
bound (σ_r · σ_t^(m-1))^(2/m) whenever m ≥ 2 and σ_r ≠ σ_t (i.e., g is nonlinear). -/

theorem conformal_radial_companding_obstruction
    (m : ℕ) (hm : 2 ≤ m) (σr σt : ℝ) (hσr : 0 < σr) (hσt : 0 < σt) :
    (σr ^ 2) ^ ((1 : ℝ) / (m : ℝ)) * (σt ^ 2) ^ (((m : ℝ) - 1) / (m : ℝ))
      ≤ (σr ^ 2 + ((m : ℝ) - 1) * σt ^ 2) / (m : ℝ) ∧
    ((σr ^ 2) ^ ((1 : ℝ) / (m : ℝ)) * (σt ^ 2) ^ (((m : ℝ) - 1) / (m : ℝ))
      = (σr ^ 2 + ((m : ℝ) - 1) * σt ^ 2) / (m : ℝ) ↔ σr = σt) := by
  have hm_ge2 : (2 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
  have hm_pos : (0 : ℝ) < (m : ℝ) := by linarith
  have hm1_pos : (0 : ℝ) < (m : ℝ) - 1 := by linarith
  have hw1 : (0 : ℝ) < 1 / (m : ℝ) := div_pos zero_lt_one hm_pos
  have hw2 : (0 : ℝ) < ((m : ℝ) - 1) / (m : ℝ) := div_pos hm1_pos hm_pos
  have hw_sum : (1 : ℝ) / (m : ℝ) + ((m : ℝ) - 1) / (m : ℝ) = 1 := by
    rw [← add_div]; field_simp; ring
  have hr2_pos : 0 < σr ^ 2 := sq_pos_of_pos hσr
  have ht2_pos : 0 < σt ^ 2 := sq_pos_of_pos hσt
  have hrhs : (1 : ℝ) / (m : ℝ) * σr ^ 2 + (((m : ℝ) - 1) / (m : ℝ)) * σt ^ 2
      = (σr ^ 2 + ((m : ℝ) - 1) * σt ^ 2) / (m : ℝ) := by
    field_simp
  constructor
  · rw [← hrhs]
    exact Real.geom_mean_le_arith_mean2_weighted (le_of_lt hw1) (le_of_lt hw2)
      (le_of_lt hr2_pos) (le_of_lt ht2_pos) hw_sum
  · rw [← hrhs]
    constructor
    · intro heq
      by_contra hne
      have hsq_ne : σr ^ 2 ≠ σt ^ 2 := by
        intro hsq
        have h1 : Real.sqrt (σr ^ 2) = Real.sqrt (σt ^ 2) := congrArg Real.sqrt hsq
        rw [Real.sqrt_sq (le_of_lt hσr), Real.sqrt_sq (le_of_lt hσt)] at h1
        exact hne h1
      set A := (1 : ℝ) / (m : ℝ) * σr ^ 2 + (((m : ℝ) - 1) / (m : ℝ)) * σt ^ 2
      have hA_pos : 0 < A := add_pos (mul_pos hw1 hr2_pos) (mul_pos hw2 ht2_pos)
      have hz1_pos : 0 < σr ^ 2 / A := div_pos hr2_pos hA_pos
      have hz2_pos : 0 < σt ^ 2 / A := div_pos ht2_pos hA_pos
      have hz1_ne1 : σr ^ 2 / A ≠ 1 := by
        intro h1
        have hA_eq : σr ^ 2 = A := by rwa [div_eq_one_iff_eq (ne_of_gt hA_pos)] at h1
        have : (((m : ℝ) - 1) / (m : ℝ)) * (σr ^ 2 - σt ^ 2) = 0 := by
          have hsub : σr ^ 2 - A = 0 := sub_eq_zero.mpr hA_eq
          dsimp only [A] at hsub
          have : σr ^ 2 - (1 / (m : ℝ) * σr ^ 2 + ((m : ℝ) - 1) / (m : ℝ) * σt ^ 2)
              = ((m : ℝ) - 1) / (m : ℝ) * (σr ^ 2 - σt ^ 2) := by field_simp; ring
          linarith
        rcases mul_eq_zero.mp this with hzero | hdiff
        · linarith
        · exact hsq_ne (sub_eq_zero.mp hdiff)
      have hlt1 : Real.log (σr ^ 2 / A) < σr ^ 2 / A - 1 :=
        Real.log_lt_sub_one_of_pos hz1_pos hz1_ne1
      have hle2 : Real.log (σt ^ 2 / A) ≤ σt ^ 2 / A - 1 :=
        Real.log_le_sub_one_of_pos hz2_pos
      have hcomb : (1 : ℝ) / (m : ℝ) * Real.log (σr ^ 2 / A) +
          (((m : ℝ) - 1) / (m : ℝ)) * Real.log (σt ^ 2 / A) < 0 := by
        have h1 : (1 : ℝ) / (m : ℝ) * Real.log (σr ^ 2 / A) <
            (1 : ℝ) / (m : ℝ) * (σr ^ 2 / A - 1) := mul_lt_mul_of_pos_left hlt1 hw1
        have h2 : (((m : ℝ) - 1) / (m : ℝ)) * Real.log (σt ^ 2 / A) ≤
            (((m : ℝ) - 1) / (m : ℝ)) * (σt ^ 2 / A - 1) := mul_le_mul_of_nonneg_left hle2 (le_of_lt hw2)
        have hsum_rhs : (1 : ℝ) / (m : ℝ) * (σr ^ 2 / A - 1) +
            (((m : ℝ) - 1) / (m : ℝ)) * (σt ^ 2 / A - 1) = 0 := by
          have hA_ne : A ≠ 0 := ne_of_gt hA_pos
          calc (1 : ℝ) / (m : ℝ) * (σr ^ 2 / A - 1) + (((m : ℝ) - 1) / (m : ℝ)) * (σt ^ 2 / A - 1)
              = ((1 : ℝ) / (m : ℝ) * σr ^ 2 + (((m : ℝ) - 1) / (m : ℝ)) * σt ^ 2) / A -
                ((1 : ℝ) / (m : ℝ) + (((m : ℝ) - 1) / (m : ℝ))) := by ring
            _ = A / A - 1 := by rw [hw_sum]
            _ = 0 := by rw [div_self hA_ne, sub_self]
        linarith
      -- Contradict heq by taking log of both sides
      have hG_pos : 0 < (σr ^ 2) ^ ((1 : ℝ) / (m : ℝ)) * (σt ^ 2) ^ (((m : ℝ) - 1) / (m : ℝ)) :=
        mul_pos (Real.rpow_pos_of_pos hr2_pos _) (Real.rpow_pos_of_pos ht2_pos _)
      have hlog_eq : Real.log ((σr ^ 2) ^ ((1 : ℝ) / (m : ℝ)) * (σt ^ 2) ^ (((m : ℝ) - 1) / (m : ℝ)))
          = Real.log A := congrArg Real.log heq
      rw [Real.log_mul (ne_of_gt (Real.rpow_pos_of_pos hr2_pos _)) (ne_of_gt (Real.rpow_pos_of_pos ht2_pos _)),
          Real.log_rpow hr2_pos, Real.log_rpow ht2_pos] at hlog_eq
      rw [Real.log_div (ne_of_gt hr2_pos) (ne_of_gt hA_pos),
          Real.log_div (ne_of_gt ht2_pos) (ne_of_gt hA_pos)] at hcomb
      have hlog_lhs : (1 : ℝ) / (m : ℝ) * (Real.log (σr ^ 2) - Real.log A) +
          (((m : ℝ) - 1) / (m : ℝ)) * (Real.log (σt ^ 2) - Real.log A) = 0 := by
        calc (1 : ℝ) / (m : ℝ) * (Real.log (σr ^ 2) - Real.log A) +
              (((m : ℝ) - 1) / (m : ℝ)) * (Real.log (σt ^ 2) - Real.log A)
            = ((1 : ℝ) / (m : ℝ) * Real.log (σr ^ 2) + (((m : ℝ) - 1) / (m : ℝ)) * Real.log (σt ^ 2)) -
              ((1 : ℝ) / (m : ℝ) + (((m : ℝ) - 1) / (m : ℝ))) * Real.log A := by ring
          _ = Real.log A - 1 * Real.log A := by rw [hlog_eq, hw_sum]
          _ = 0 := by ring
      linarith
    · intro h
      rw [h, ← Real.rpow_add ht2_pos, hw_sum, Real.rpow_one]
      calc σt ^ 2 = ((1 : ℝ) / (m : ℝ) + (((m : ℝ) - 1) / (m : ℝ))) * σt ^ 2 := by rw [hw_sum, one_mul]
        _ = (1 : ℝ) / (m : ℝ) * σt ^ 2 + (((m : ℝ) - 1) / (m : ℝ)) * σt ^ 2 := by ring


/-! ### 4. 2-Bit Symmetric Voronoi / Lloyd-Max Partition Optimality -/

/-- Symmetric 2-bit mid-rise codebook `{-c₂, -c₁, +c₁, +c₂}`. -/
def sym2Centroid (c₁ c₂ : ℝ) : Fin 4 → ℝ
  | ⟨0, _⟩ => -c₂
  | ⟨1, _⟩ => -c₁
  | ⟨2, _⟩ => c₁
  | ⟨3, _⟩ => c₂

/-- Exact CUDA branchless Voronoi assignment with midpoint threshold `τ = (c₁ + c₂) / 2`. -/
noncomputable def sym2Assign (c₁ c₂ x : ℝ) : Fin 4 :=
  let τ := (c₁ + c₂) / 2
  if x < 0 then
    if x < -τ then ⟨0, by omega⟩ else ⟨1, by omega⟩
  else
    if x < τ then ⟨2, by omega⟩ else ⟨3, by omega⟩

/-- **Exact Voronoi Nearest-Centroid Optimality of the 2-Bit CUDA Quantizer**:
For any `0 < c₁ < c₂` (in particular, Gaussian Lloyd-Max `c₁ = 3 * d, c₂ = 10 * d` for `d > 0`),
the branchless assignment `sym2Assign c₁ c₂ x` achieves the global minimum squared reconstruction
error `(x - c_m)²` over all 4 codebook levels `m ∈ Fin 4`. -/
theorem sym2Assign_voronoi_optimal (c₁ c₂ x : ℝ) (hc₁ : 0 < c₁) (hc12 : c₁ < c₂) :
    ∀ m : Fin 4, (x - sym2Centroid c₁ c₂ (sym2Assign c₁ c₂ x)) ^ 2 ≤ (x - sym2Centroid c₁ c₂ m) ^ 2 := by
  intro m
  unfold sym2Assign
  dsimp only
  fin_cases m <;> simp only [sym2Centroid] <;> split_ifs with h1 h2 h3
  all_goals nlinarith

/-- Specialization to the exact `int8` Tensor Core ratio `{-10, -3, +3, +10} * d` (`d > 0`). -/
theorem int8_lloyd_voronoi_optimal (d x : ℝ) (hd : 0 < d) :
    ∀ m : Fin 4,
      (x - sym2Centroid (3 * d) (10 * d) (sym2Assign (3 * d) (10 * d) x)) ^ 2 ≤
      (x - sym2Centroid (3 * d) (10 * d) m) ^ 2 :=
  sym2Assign_voronoi_optimal (3 * d) (10 * d) x (by linarith) (by linarith)


/-! ### 2. Exact Pythagorean Centroid-Perturbation Certificate (`{-10, -3, +3, +10} * d`) -/

/-- **Parallel-Axis / Pythagorean Identity on a Lloyd-Optimal Cell**:
If `c_star` is the exact empirical mean of points `{x i | i ∈ S}` (the Lloyd centroid condition
`∑ i ∈ S, (x i - c_star) = 0`), then replacing `c_star` by any perturbed centroid `c_tilde`
adds exactly `|S| * (c_star - c_tilde)²` to the cell's squared error with zero linear cross-term. -/
theorem lloyd_cell_pythagoras {ι : Type} (S : Finset ι) (x : ι → ℝ) (c_star c_tilde : ℝ)
    (hmean : ∑ i ∈ S, (x i - c_star) = 0) :
    ∑ i ∈ S, (x i - c_tilde) ^ 2 =
      (∑ i ∈ S, (x i - c_star) ^ 2) + (S.card : ℝ) * (c_star - c_tilde) ^ 2 := by
  have hexp : ∀ i ∈ S, (x i - c_tilde) ^ 2 =
      (x i - c_star) ^ 2 + 2 * (c_star - c_tilde) * (x i - c_star) + (c_star - c_tilde) ^ 2 := by
    intro i _; ring
  rw [Finset.sum_congr rfl hexp, Finset.sum_add_distrib, Finset.sum_add_distrib,
      ← Finset.mul_sum, hmean, mul_zero, add_zero, Finset.sum_const, nsmul_eq_mul]

/-- **Global MSE Perturbation Bound for Integer-Ratio Voronoi Codebook**:
Given any finite dataset `x : Fin n → ℝ` partitioned into 4 Lloyd-optimal cells (`m_star : Fin n → Fin 4`)
with continuous centroids `c_star`, snapping to our branchless CUDA codebook `c_tilde = {-10, -3, +3, +10} * d`
increases total squared error by at most `n * δ²`, where `δ = max_m |c_star m - c_tilde m|`. -/
theorem int8_lloyd_voronoi_mse_certificate {n : ℕ}
    (x : Fin n → ℝ) (m_star : Fin n → Fin 4) (c_star : Fin 4 → ℝ) (d δ : ℝ)
    (hd : 0 < d) (hδ_nonneg : 0 ≤ δ)
    (hcentroid : ∀ m : Fin 4,
      ∑ i ∈ Finset.univ.filter (fun i => m_star i = m), (x i - c_star m) = 0)
    (hsnap : ∀ m : Fin 4, |c_star m - sym2Centroid (3 * d) (10 * d) m| ≤ δ) :
    ∑ i : Fin n, (x i - sym2Centroid (3 * d) (10 * d) (sym2Assign (3 * d) (10 * d) (x i))) ^ 2 ≤
      (∑ i : Fin n, (x i - c_star (m_star i)) ^ 2) + (n : ℝ) * δ ^ 2 := by
  have h1 : ∑ i : Fin n, (x i - sym2Centroid (3 * d) (10 * d) (sym2Assign (3 * d) (10 * d) (x i))) ^ 2 ≤
      ∑ i : Fin n, (x i - sym2Centroid (3 * d) (10 * d) (m_star i)) ^ 2 := by
    apply Finset.sum_le_sum
    intro i _
    exact int8_lloyd_voronoi_optimal d (x i) hd (m_star i)
  have hpart : ∀ (f : Fin n → Fin 4 → ℝ),
      ∑ i : Fin n, f i (m_star i) =
      ∑ m : Fin 4, ∑ i ∈ Finset.univ.filter (fun i => m_star i = m), f i m := by
    intro f
    rw [← Finset.sum_fiberwise_of_maps_to (g := m_star) (t := Finset.univ) (fun _ _ => Finset.mem_univ _)]
    apply Finset.sum_congr rfl
    intro m _
    apply Finset.sum_congr rfl
    intro i hi
    rw [(Finset.mem_filter.mp hi).2]
  have h2 : ∑ i : Fin n, (x i - sym2Centroid (3 * d) (10 * d) (m_star i)) ^ 2 ≤
      (∑ i : Fin n, (x i - c_star (m_star i)) ^ 2) + (n : ℝ) * δ ^ 2 := by
    rw [hpart (fun i m => (x i - sym2Centroid (3 * d) (10 * d) m) ^ 2),
        hpart (fun i m => (x i - c_star m) ^ 2)]
    have hcells : ∑ m : Fin 4, ∑ i ∈ Finset.univ.filter (fun i => m_star i = m),
          (x i - sym2Centroid (3 * d) (10 * d) m) ^ 2 =
        (∑ m : Fin 4, ∑ i ∈ Finset.univ.filter (fun i => m_star i = m), (x i - c_star m) ^ 2) +
        ∑ m : Fin 4, ((Finset.univ.filter (fun i => m_star i = m)).card : ℝ) *
          (c_star m - sym2Centroid (3 * d) (10 * d) m) ^ 2 := by
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro m _
      exact lloyd_cell_pythagoras _ x (c_star m) (sym2Centroid (3 * d) (10 * d) m) (hcentroid m)
    rw [hcells]
    have hcard_sum : ∑ m : Fin 4, ((Finset.univ.filter (fun i => m_star i = m)).card : ℝ) = (n : ℝ) := by
      norm_cast
      have hfib := Finset.card_eq_sum_card_fiberwise (f := m_star) (s := Finset.univ) (t := Finset.univ)
        (fun _ _ => Finset.mem_univ _)
      simpa using hfib.symm
    have htail : ∑ m : Fin 4, ((Finset.univ.filter (fun i => m_star i = m)).card : ℝ) *
          (c_star m - sym2Centroid (3 * d) (10 * d) m) ^ 2 ≤ (n : ℝ) * δ ^ 2 := by
      calc ∑ m : Fin 4, ((Finset.univ.filter (fun i => m_star i = m)).card : ℝ) *
            (c_star m - sym2Centroid (3 * d) (10 * d) m) ^ 2
          ≤ ∑ m : Fin 4, ((Finset.univ.filter (fun i => m_star i = m)).card : ℝ) * δ ^ 2 := by
            apply Finset.sum_le_sum
            intro m _
            apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
            have hsq : (c_star m - sym2Centroid (3 * d) (10 * d) m) ^ 2 =
                |c_star m - sym2Centroid (3 * d) (10 * d) m| ^ 2 := (sq_abs _).symm
            rw [hsq]
            exact sq_le_sq' (by linarith [abs_nonneg (c_star m - sym2Centroid (3 * d) (10 * d) m)]) (hsnap m)
        _ = (∑ m : Fin 4, ((Finset.univ.filter (fun i => m_star i = m)).card : ℝ)) * δ ^ 2 := by
            rw [← Finset.sum_mul]
        _ = (n : ℝ) * δ ^ 2 := by rw [hcard_sum]
    linarith
  exact le_trans h1 h2

/-- **Concrete Numerical Certificate for 2-Bit Gaussian Lloyd-Max Snapping**:
With `d = 0.15104176`, snapping `c₁* = 0.45278003` and `c₂* = 1.51041761` to `3d` and `10d`
yields maximum centroid gap `δ ≤ 0.000346`, so `δ² < 1.2e-7` (`< 0.00011%` of Gaussian 2-bit
MSE `0.11748`). -/
theorem gaussian_lloyd_int8_gap_bound :
    let d : ℝ := 15104176 / 100000000
    let c1 : ℝ := 45278003 / 100000000
    let c2 : ℝ := 151041761 / 100000000
    let δ : ℝ := 346 / 1000000
    |c1 - 3 * d| ≤ δ ∧
    |c2 - 10 * d| ≤ δ ∧
    δ ^ 2 < 12 / 100000000 ∧
    δ ^ 2 / (11748 / 100000) < 11 / 10000000 := by
  norm_num



end OPQ.Pillar2_ConformalPacking
