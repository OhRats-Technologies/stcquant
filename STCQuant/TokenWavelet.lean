/-
  OPQ/TokenWavelet.lean
  Token-axis predictive (Haar wavelet) gain and its access decoupling.

  Setting. Tokens `t = 0, ..., N - 1` are grouped into pairs. Along the token axis, each
  dimension coordinate is mapped by the 2-point orthonormal Haar butterfly
    coarse  c = (x_{2i} + x_{2i+1}) / sqrt 2,
    detail  d = (x_{2i} - x_{2i+1}) / sqrt 2.
  Per token pair `i` (aggregated over all head dimensions) write
    C_i = sum_j c_{ij}^2   (coarse energy),   D_i = sum_j d_{ij}^2   (detail energy),
    mu_i = (C_i + D_i) / 2                    (mean token energy of the pair, by Parseval),
    G_i = sqrt (C_i * D_i)                    (within-pair geometric mean).
  With `P` token pairs, `mu_all` is the global mean token energy, `G_band` the geometric
  mean of the `mu_i`, and `G_all` the geometric mean of all `2P` Haar coefficients.

  Results (all machine-checked below):
    1. `haar_pair_energy`, `haar_pair_energy_vec`: exact Parseval identity for the pair
       butterfly, scalar and summed over head dimensions; plus exact inversion
       (`haar_reconstruct_even` / `haar_reconstruct_odd`, vector form
       `haar_pair_reconstruction_vec`).
    2. `pathValue_eq_sum`: for the recursive pairwise-averaging (Haar) tree of depth `d`
       over `2^d` tokens, one token value is the sum of exactly `d + 1` node contributions
       (root plus one signed detail per level), each scaled by an explicit power of
       `1 / sqrt 2`. Hence random access to one token costs `d + 1 = log2 N + 1` node
       vectors (`recursive_access_log2`), versus all `K` coefficient vectors of a flat
       block-Haar block of size `K` (`recursive_access_le_block`, and the strict
       `recursive_access_lt_block` for depth `>= 2`).
    3. `token_wavelet_band_factorization`: instantiation of
       `OPQ.MetricTransformCoding.band_isotropic_factorization` with bands = token pairs
       and `m = 2` Haar slots (coarse, detail): `mu_all / G_all = K_between * K_within`,
       both factors `>= 1`, band-uniform rate conservation, attained distortion
       `(P * 2) * G_band * 4^{-R}`, and optimality over band-uniform allocations.
    4. `haar_slot_allocation_attains`: slot-wise Haar allocation (separate coarse/detail
       rates) attains `(2P) * G_all * 4^{-R}` and is optimal over all slot allocations
       (via `OPQ.MetricTransformCoding.allocation_lower_bound`).
    5. `token_wavelet_gain_factorization`: at equal total rate, flat independent-token
       distortion `D_flat = (2P) mu_all 4^{-R}`, band-uniform Haar distortion
       `D_band = (2P) G_band 4^{-R}`, slot-wise Haar distortion `D_slot = (2P) G_all 4^{-R}`
       satisfy `D_flat / D_band = K_between`, `D_band / D_slot = K_within`, and
       `D_flat / D_slot = K_between * K_within = mu_all / G_all`.
    6. `stationary_pair_gain`: if every pair has the same spectrum
       `C = s (1 + rho)`, `D = s (1 - rho)` (`s > 0`, `|rho| < 1`), then `K_between = 1`
       and the Haar gain is exactly `K_within = 1 / sqrt (1 - rho^2)`
       (the AM/GM factor `(C + D) / (2 sqrt (C D))`).

  High-rate model: a coefficient of energy `lam` quantized at rate `b` contributes
  distortion `lam * 4^{-b}` (the model of `OPQ.MetricTransformCoding`); all statements
  are in that model. Positivity `C_i, D_i > 0` is assumed throughout the spectral part.
-/
import Mathlib
import STCQuant.MetricTransformCoding

namespace OPQ.TokenWavelet

open Finset Real Filter

/-! ### 1. The 2-point Haar butterfly and exact energy preservation -/

/-- Haar coarse (pair average) coefficient `(a + b) / sqrt 2`. -/
noncomputable def haarCoarse (a b : ℝ) : ℝ := (a + b) / Real.sqrt 2

/-- Haar detail (pair difference) coefficient `(a - b) / sqrt 2`. -/
noncomputable def haarDetail (a b : ℝ) : ℝ := (a - b) / Real.sqrt 2

/-- **Parseval identity for one pair**: coarse and detail energies sum exactly to the
token energies, `(haarCoarse a b)^2 + (haarDetail a b)^2 = a^2 + b^2`. -/
theorem haar_pair_energy (a b : ℝ) :
    (haarCoarse a b) ^ 2 + (haarDetail a b) ^ 2 = a ^ 2 + b ^ 2 := by
  unfold haarCoarse haarDetail
  rw [div_pow, div_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  ring

/-- Exact inversion, even token: `(c + d) / sqrt 2 = a` for `c = haarCoarse a b`,
`d = haarDetail a b`. -/
theorem haar_reconstruct_even (a b : ℝ) :
    (haarCoarse a b + haarDetail a b) / Real.sqrt 2 = a := by
  unfold haarCoarse haarDetail
  rw [← add_div, div_div, Real.mul_self_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  ring

/-- Exact inversion, odd token: `(c - d) / sqrt 2 = b`. -/
theorem haar_reconstruct_odd (a b : ℝ) :
    (haarCoarse a b - haarDetail a b) / Real.sqrt 2 = b := by
  unfold haarCoarse haarDetail
  rw [← sub_div, div_div, Real.mul_self_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  ring

/-- **Vector Parseval identity**: summed over all head dimensions `j`, the coarse and
detail energies of a token pair `a, b : Fin d -> R` sum exactly to the two token energies.
In particular `mu_i = ((sum_j a_j^2) + (sum_j b_j^2)) / 2` equals the pair-mean energy
`(C_i + D_i) / 2` used in the spectral theorems below. -/
theorem haar_pair_energy_vec {d : ℕ} (a b : Fin d → ℝ) :
    (∑ j : Fin d, (haarCoarse (a j) (b j)) ^ 2) +
        (∑ j : Fin d, (haarDetail (a j) (b j)) ^ 2) =
      (∑ j : Fin d, (a j) ^ 2) + (∑ j : Fin d, (b j) ^ 2) := by
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun j _ => haar_pair_energy (a j) (b j))

/-- Vector form of exact pair inversion: both tokens of a pair are recovered exactly
from their coarse/detail coefficient vectors. -/
theorem haar_pair_reconstruction_vec {d : ℕ} (a b : Fin d → ℝ) :
    (∀ j : Fin d,
      (haarCoarse (a j) (b j) + haarDetail (a j) (b j)) / Real.sqrt 2 = a j) ∧
    (∀ j : Fin d,
      (haarCoarse (a j) (b j) - haarDetail (a j) (b j)) / Real.sqrt 2 = b j) :=
  ⟨fun j => haar_reconstruct_even (a j) (b j), fun j => haar_reconstruct_odd (a j) (b j)⟩

/-! ### 2. Recursive pairwise-averaging tree: reconstruction as a path sum -/

/-- Reconstruction along one root-to-leaf path of the recursive Haar tree.
`pathValue d c det sgn` starts from the root (coarsest) coefficient `c` and successively
combines it with the level-`0, 1, ..., d - 1` detail coefficients `det k` with signs
`sgn k` (the sign records which half of the level-`k` block the token lies in):
`v_{k+1} = (v_k + sgn k * det k) / sqrt 2`. Applied coordinatewise over head dimensions,
`det k` and `c` are the node coefficient vectors on the token's path. -/
noncomputable def pathValue : ℕ → ℝ → (ℕ → ℝ) → (ℕ → ℝ) → ℝ
  | 0, c, _, _ => c
  | k + 1, c, det, sgn => (pathValue k c det sgn + sgn k * det k) / Real.sqrt 2

/-- **Reconstruction-sum identity (depth-`d` Haar tree)**: a token value equals the sum of
exactly `d + 1` node contributions — the root term `c / (sqrt 2)^d` plus one signed detail
term `sgn k * det k / (sqrt 2)^(d - k)` per level `k < d`. Proved by induction on `d`. -/
theorem pathValue_eq_sum (d : ℕ) (c : ℝ) (det sgn : ℕ → ℝ) :
    pathValue d c det sgn =
      c / (Real.sqrt 2) ^ d +
        ∑ k ∈ Finset.range d, sgn k * det k / (Real.sqrt 2) ^ (d - k) := by
  induction d with
  | zero => simp [pathValue]
  | succ d ih =>
    have hsum : (∑ k ∈ Finset.range d, sgn k * det k / (Real.sqrt 2) ^ (d - k)) /
          Real.sqrt 2
        = ∑ k ∈ Finset.range d, sgn k * det k / (Real.sqrt 2) ^ (d + 1 - k) := by
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl (fun k hk => ?_)
      have hk' : k < d := Finset.mem_range.mp hk
      rw [div_div, ← pow_succ, show d - k + 1 = d + 1 - k by omega]
    have hc : (c / (Real.sqrt 2) ^ d) / Real.sqrt 2 = c / (Real.sqrt 2) ^ (d + 1) := by
      rw [div_div, ← pow_succ]
    have hz : (sgn d * det d) / Real.sqrt 2
        = sgn d * det d / (Real.sqrt 2) ^ (d + 1 - d) := by
      rw [show d + 1 - d = 1 by omega, pow_one]
    have hstep : pathValue (d + 1) c det sgn
        = (pathValue d c det sgn + sgn d * det d) / Real.sqrt 2 := by
      simp only [pathValue]
    rw [hstep, ih, Finset.sum_range_succ, add_div, add_div, hc, hsum, hz]
    ring

/-- Depth 1 is the pair butterfly: with sign `+1` (resp. `-1`) the path reconstruction
returns the even (resp. odd) token of the pair. -/
theorem haar_pair_path_reconstruction (a b : ℝ) :
    pathValue 1 (haarCoarse a b) (fun _ => haarDetail a b) (fun _ => 1) = a ∧
    pathValue 1 (haarCoarse a b) (fun _ => haarDetail a b) (fun _ => (-1 : ℝ)) = b := by
  have h1 : ∀ s : ℝ, pathValue 1 (haarCoarse a b) (fun _ => haarDetail a b) (fun _ => s)
      = (haarCoarse a b + s * haarDetail a b) / Real.sqrt 2 := by
    intro s
    simp only [pathValue]
  constructor
  · rw [h1 1, one_mul]
    exact haar_reconstruct_even a b
  · rw [h1 (-1)]
    have hneg : (-1 : ℝ) * haarDetail a b = -haarDetail a b := by ring
    rw [hneg, ← sub_eq_add_neg]
    exact haar_reconstruct_odd a b

/-! ### 3. Access-cost model: recursive tree vs flat block -/

/-- Node vectors read to reconstruct one token under the depth-`d` recursive Haar tree:
one root vector plus one detail vector per level. -/
def recursiveAccessNodes (d : ℕ) : ℕ := d + 1

/-- Node vectors read to reconstruct one token under a flat block-Haar transform of
block size `k`: all `k` coefficient vectors of the block are needed. -/
def blockAccessNodes (k : ℕ) : ℕ := k

/-- The recursive-tree access count is the root term plus the `d` level terms of
`pathValue_eq_sum`. -/
theorem recursive_access_node_count (d : ℕ) :
    recursiveAccessNodes d = (Finset.range d).card + 1 := by
  simp [recursiveAccessNodes]

/-- For a sequence of `N = 2^d` tokens, recursive access reads exactly `log2 N + 1`
node vectors per token. -/
theorem recursive_access_log2 (d : ℕ) :
    recursiveAccessNodes d = Nat.log2 (2 ^ d) + 1 := by
  rw [Nat.log2_eq_log_two, Nat.log_pow (by norm_num : 1 < 2)]
  rfl

/-- Recursive-tree access never exceeds flat block access at block size `2^d`:
`d + 1 <= 2^d`. -/
theorem recursive_access_le_block (d : ℕ) :
    recursiveAccessNodes d ≤ blockAccessNodes (2 ^ d) :=
  Nat.lt_two_pow_self

/-- For depth `d >= 2` the recursive-tree access is strictly cheaper than flat block
access: `d + 1 < 2^d` (e.g. depth 4: 5 node vectors vs 16 block coefficients). -/
theorem recursive_access_lt_block {d : ℕ} (hd : 2 ≤ d) :
    recursiveAccessNodes d < blockAccessNodes (2 ^ d) := by
  have h : ∀ n : ℕ, 2 ≤ n → n + 1 < 2 ^ n := by
    intro n hn
    induction n, hn using Nat.le_induction with
    | base => norm_num
    | succ n hn ih =>
      rw [pow_succ]
      omega
  exact h d hd

/-! ### 4. Token-pair spectrum: definitions -/

/-- Mean token energy of pair `i`: `mu_i = (C_i + D_i) / 2`. By `haar_pair_energy_vec`
this equals the average of the two token energies in the pair. -/
noncomputable def pairMu {P : ℕ} (C D : Fin P → ℝ) (i : Fin P) : ℝ := (C i + D i) / 2

/-- Within-pair geometric mean `G_i = (C_i * D_i)^{1/2}` (the `rpow` form of
`sqrt (C_i * D_i)`). -/
noncomputable def pairGeo {P : ℕ} (C D : Fin P → ℝ) (i : Fin P) : ℝ :=
  (C i * D i) ^ ((2 : ℝ)⁻¹)

/-- Global mean token energy `mu_all = (sum_i mu_i) / P`: the flat independent-token
spectrum level. -/
noncomputable def globalMu {P : ℕ} (C D : Fin P → ℝ) : ℝ :=
  (∑ i : Fin P, pairMu C D i) / (P : ℝ)

/-- Between-pair geometric mean `G_band = (prod_i mu_i)^{1/P}`: the distortion level
attained by band-uniform (per-token-pair) Haar rate allocation. -/
noncomputable def bandGeo {P : ℕ} (C D : Fin P → ℝ) : ℝ :=
  (∏ i : Fin P, pairMu C D i) ^ ((P : ℝ)⁻¹)

/-- Global geometric mean `G_all = (prod_i G_i)^{1/P}` of all `2P` Haar coefficients:
the distortion level attained by slot-wise (separate coarse/detail) Haar allocation. -/
noncomputable def globalGeo {P : ℕ} (C D : Fin P → ℝ) : ℝ :=
  (∏ i : Fin P, pairGeo C D i) ^ ((P : ℝ)⁻¹)

/-- Between-pair isotropy gain `K_between = mu_all / G_band >= 1`: heterogeneity of
pair-mean token energies. -/
noncomputable def kBetween {P : ℕ} (C D : Fin P → ℝ) : ℝ := globalMu C D / bandGeo C D

/-- Within-pair Haar gain `K_within = prod_i (mu_i / G_i)^{1/P} >= 1`: geometric mean
over pairs of the coarse/detail AM/GM factor `(C_i + D_i) / (2 sqrt (C_i D_i))`. -/
noncomputable def kWithin {P : ℕ} (C D : Fin P → ℝ) : ℝ :=
  ∏ i : Fin P, (pairMu C D i / pairGeo C D i) ^ ((P : ℝ)⁻¹)

/-- Optimal band-uniform Haar rate for pair `i`: `R + (1/2) log2 (mu_i / G_band)`. -/
noncomputable def bandRate {P : ℕ} (C D : Fin P → ℝ) (R : ℝ) (i : Fin P) : ℝ :=
  R + (1 / 2 : ℝ) * Real.logb 2 (pairMu C D i / bandGeo C D)

/-- Haar slot spectrum over `Fin P x Bool`: `true` is the coarse slot (`C_i`),
`false` the detail slot (`D_i`). -/
noncomputable def slotLam {P : ℕ} (C D : Fin P → ℝ) (i : Fin P) (s : Bool) : ℝ :=
  cond s (C i) (D i)

/-- Optimal slot-wise Haar rate for slot `x`: `R + (1/2) log2 (lam_x / G_all)`. -/
noncomputable def slotRateAll {P : ℕ} (C D : Fin P → ℝ) (R : ℝ) (x : Fin P × Bool) : ℝ :=
  R + (1 / 2 : ℝ) * Real.logb 2 (slotLam C D x.1 x.2 / globalGeo C D)

/-- `rpow` distributes over finite products of nonneg reals (the `prod_rpow_eq` of
`OPQ.SpectralWaterFilling`, restated locally since that copy is private). -/
private lemma prod_rpow_eq {ι : Type*} (s : Finset ι) (f : ι → ℝ) (p : ℝ)
    (hf : ∀ i ∈ s, 0 ≤ f i) :
    (∏ i ∈ s, f i) ^ p = ∏ i ∈ s, (f i) ^ p := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [Real.one_rpow]
  | @insert a s ha ih =>
    have ha0 : 0 ≤ f a := hf a (Finset.mem_insert_self a s)
    have hs0 : ∀ i ∈ s, 0 ≤ f i := fun i hi => hf i (Finset.mem_insert_of_mem hi)
    have hprod0 : 0 ≤ ∏ i ∈ s, f i := Finset.prod_nonneg hs0
    rw [Finset.prod_insert ha, Finset.prod_insert ha, Real.mul_rpow ha0 hprod0, ih hs0]

/-- Positivity of all spectrum quantities from `C_i, D_i > 0`. -/
private lemma pair_spectrum_pos {P : ℕ} (hP : 0 < P) {C D : Fin P → ℝ}
    (hC : ∀ i, 0 < C i) (hD : ∀ i, 0 < D i) :
    0 < globalMu C D ∧ 0 < bandGeo C D ∧ 0 < globalGeo C D ∧
      (∀ i, 0 < pairMu C D i) ∧ (∀ i, 0 < pairGeo C D i) := by
  have hP' : (0 : ℝ) < (P : ℝ) := by exact_mod_cast hP
  have hμ : ∀ i, 0 < pairMu C D i :=
    fun i => div_pos (add_pos (hC i) (hD i)) (by norm_num)
  have hGgeo : ∀ i, 0 < pairGeo C D i :=
    fun i => Real.rpow_pos_of_pos (mul_pos (hC i) (hD i)) _
  refine ⟨?_, ?_, ?_, hμ, hGgeo⟩
  · exact div_pos (Finset.sum_pos (fun i _ => hμ i)
      (Finset.univ_nonempty_iff.mpr ⟨⟨0, hP⟩⟩)) hP'
  · exact Real.rpow_pos_of_pos (Finset.prod_pos (fun i _ => hμ i)) _
  · exact Real.rpow_pos_of_pos (Finset.prod_pos (fun i _ => hGgeo i)) _

/-- Generic slot-wise allocation on any finite slot set: the rates
`r_i = R + (1/2) log2 (lam_i / G)` with `G` the geometric mean of the spectrum conserve
the budget `card * R`, attain distortion `card * G * 4^{-R}`, and are optimal over all
rate splits of the same budget (by `allocation_lower_bound`). -/
private lemma slot_allocation_attains_and_optimal {ι : Type*} [Fintype ι] [DecidableEq ι]
    (lam : ι → ℝ) (hlam : ∀ i, 0 < lam i) (hcard : 0 < Fintype.card ι) (R : ℝ) :
    let G : ℝ := (∏ i, lam i) ^ ((Fintype.card ι : ℝ)⁻¹)
    let r : ι → ℝ := fun i => R + (1 / 2 : ℝ) * Real.logb 2 (lam i / G)
    (∑ i, r i = (Fintype.card ι : ℝ) * R) ∧
    (∑ i, lam i * (4 : ℝ) ^ (-r i) = (Fintype.card ι : ℝ) * G * (4 : ℝ) ^ (-R)) ∧
    ∀ b : ι → ℝ, (∑ i, b i = (Fintype.card ι : ℝ) * R) →
      (Fintype.card ι : ℝ) * G * (4 : ℝ) ^ (-R) ≤ ∑ i, lam i * (4 : ℝ) ^ (-b i) := by
  intro G r
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have hGpos : 0 < G := Real.rpow_pos_of_pos (Finset.prod_pos (fun i _ => hlam i)) _
  have hsum_log : ∑ i, Real.logb 2 (lam i / G) = 0 := by
    have h1 : Real.logb 2 (∏ i, (lam i / G)) = ∑ i, Real.logb 2 (lam i / G) := by
      unfold Real.logb
      rw [Real.log_prod (fun i _ => (div_pos (hlam i) hGpos).ne'), Finset.sum_div]
    rw [← h1]
    have hprod1 : ∏ i, (lam i / G) = 1 := by
      rw [Finset.prod_div_distrib, Finset.prod_const, Finset.card_univ]
      have hGpow : G ^ (Fintype.card ι) = ∏ i, lam i := by
        dsimp only [G]
        exact Real.rpow_inv_natCast_pow (Finset.prod_nonneg (fun i _ => (hlam i).le)) hcard.ne'
      rw [hGpow, div_self (Finset.prod_pos (fun i _ => hlam i)).ne']
    rw [hprod1, Real.logb_one]
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [r]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, hsum_log, mul_zero, add_zero,
      Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  · have hterm : ∀ i, lam i * (4 : ℝ) ^ (-r i) = G * (4 : ℝ) ^ (-R) := by
      intro i
      dsimp only [r]
      have hexp : -(R + (1 / 2 : ℝ) * Real.logb 2 (lam i / G)) =
          -R + -((1 / 2 : ℝ) * Real.logb 2 (lam i / G)) := by ring
      have h4log : (4 : ℝ) ^ (-((1 / 2 : ℝ) * Real.logb 2 (lam i / G))) = G / lam i := by
        have h4eq : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by norm_num
        rw [h4eq, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
        have he : (2 : ℝ) * -((1 / 2 : ℝ) * Real.logb 2 (lam i / G)) =
            -Real.logb 2 (lam i / G) := by ring
        rw [he, Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2),
          Real.rpow_logb (by norm_num) (by norm_num) (div_pos (hlam i) hGpos), inv_div]
      rw [hexp, Real.rpow_add h4pos, h4log]
      have hne : lam i ≠ 0 := (hlam i).ne'
      field_simp
    simp_rw [hterm, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    ring
  · intro b hb
    exact OPQ.MetricTransformCoding.allocation_lower_bound lam hlam b R hb hcard

/-- The slot geometric mean over `Fin P x Bool` equals `G_all` in pair form:
`(prod_{i,s} lam_{i,s})^{1/(2P)} = (prod_i (C_i D_i)^{1/2})^{1/P}`. -/
theorem slot_geometric_eq_globalGeo {P : ℕ} {C D : Fin P → ℝ}
    (hC : ∀ i, 0 < C i) (hD : ∀ i, 0 < D i) :
    (∏ x : Fin P × Bool, slotLam C D x.1 x.2) ^
        ((Fintype.card (Fin P × Bool) : ℝ)⁻¹) = globalGeo C D := by
  have hprod : ∏ x : Fin P × Bool, slotLam C D x.1 x.2 = ∏ i : Fin P, (C i * D i) := by
    rw [Fintype.prod_prod_type]
    refine Finset.prod_congr rfl (fun i _ => ?_)
    rw [Fintype.prod_bool]
    simp [slotLam]
  have hcard : (Fintype.card (Fin P × Bool) : ℝ) = (2 : ℝ) * (P : ℝ) := by
    rw [Fintype.card_prod, Fintype.card_fin, Fintype.card_bool]
    push_cast
    ring
  have hexp : ((2 : ℝ) * (P : ℝ))⁻¹ = (2 : ℝ)⁻¹ * (P : ℝ)⁻¹ := by rw [mul_inv]
  rw [hprod, hcard, hexp]
  unfold globalGeo pairGeo
  rw [← prod_rpow_eq Finset.univ (fun i => C i * D i) ((2 : ℝ)⁻¹)
      (fun i _ => (mul_pos (hC i) (hD i)).le),
    ← Real.rpow_mul (Finset.prod_nonneg (fun i _ => (mul_pos (hC i) (hD i)).le))]

/-- **Token-wavelet band factorization** (instantiation of
`OPQ.MetricTransformCoding.band_isotropic_factorization` with `B = P` token pairs as
bands and `m = 2` Haar slots per band, `lam i 0 = C_i`, `lam i 1 = D_i`):
`mu_all / G_all = K_between * K_within` with both factors `>= 1`; the band-uniform
Haar rates `bandRate` conserve the budget `P * R`, attain distortion
`(P * 2) * G_band * 4^{-R}`, and are optimal over all band-uniform allocations. -/
theorem token_wavelet_band_factorization {P : ℕ} (hP : 0 < P) {C D : Fin P → ℝ}
    (hC : ∀ i, 0 < C i) (hD : ∀ i, 0 < D i) (R : ℝ) :
    (globalMu C D / globalGeo C D = kBetween C D * kWithin C D) ∧
    (1 ≤ kBetween C D) ∧
    (1 ≤ kWithin C D) ∧
    (∑ i, bandRate C D R i = (P : ℝ) * R) ∧
    (∑ i, (2 : ℝ) * pairMu C D i * (4 : ℝ) ^ (-bandRate C D R i) =
      (P : ℝ) * (2 : ℝ) * bandGeo C D * (4 : ℝ) ^ (-R)) ∧
    ∀ Rb : Fin P → ℝ, (∑ i, Rb i = (P : ℝ) * R) →
      (P : ℝ) * (2 : ℝ) * bandGeo C D * (4 : ℝ) ^ (-R) ≤
        ∑ i, (2 : ℝ) * pairMu C D i * (4 : ℝ) ^ (-Rb i) := by
  have hlam : ∀ (i : Fin P) (s : Fin 2), 0 < (fun i s => if s = 0 then C i else D i) i s := by
    intro i s
    fin_cases s <;> simp [hC i, hD i]
  have h := OPQ.MetricTransformCoding.band_isotropic_factorization hP (show 0 < 2 by norm_num)
    (fun i s => if s = 0 then C i else D i) hlam R
  obtain ⟨hfac, hkb, hkw, hrate, hdist, hopt⟩ := h
  have h10 : ¬ ((1 : Fin 2) = 0) := by decide
  simp only [Fin.sum_univ_two, Fin.prod_univ_two, Nat.cast_ofNat, h10, ite_false, ite_true]
    at hfac hkb hkw hrate hdist hopt
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [globalMu, globalGeo, bandGeo, pairMu, pairGeo, kBetween, kWithin]
    exact hfac
  · simp only [kBetween, globalMu, bandGeo, pairMu]
    exact hkb
  · simp only [kWithin, pairMu, pairGeo]
    exact hkw
  · simp only [bandRate, pairMu, bandGeo]
    exact hrate
  · simp only [bandRate, pairMu, bandGeo]
    exact hdist
  · intro Rb hRb
    simp only [pairMu, bandGeo]
    exact hopt Rb hRb

/-- **Slot-wise Haar allocation**: allocating separate rates to coarse and detail slots,
`r_{i,s} = R + (1/2) log2 (lam_{i,s} / G_all)`, conserves the total budget `2P * R`,
attains distortion `(2P) * G_all * 4^{-R}`, and is optimal over all slot allocations
`b : Fin P x Bool -> R` of budget `2P * R` (specialization of
`slot_allocation_attains_and_optimal` via `slot_geometric_eq_globalGeo`). -/
theorem haar_slot_allocation_attains {P : ℕ} (hP : 0 < P) {C D : Fin P → ℝ}
    (hC : ∀ i, 0 < C i) (hD : ∀ i, 0 < D i) (R : ℝ) :
    (∑ x : Fin P × Bool, slotRateAll C D R x = (2 : ℝ) * (P : ℝ) * R) ∧
    (∑ x : Fin P × Bool, slotLam C D x.1 x.2 * (4 : ℝ) ^ (-slotRateAll C D R x) =
      (2 : ℝ) * (P : ℝ) * globalGeo C D * (4 : ℝ) ^ (-R)) ∧
    ∀ b : Fin P × Bool → ℝ, (∑ x, b x = (2 : ℝ) * (P : ℝ) * R) →
      (2 : ℝ) * (P : ℝ) * globalGeo C D * (4 : ℝ) ^ (-R) ≤
        ∑ x, slotLam C D x.1 x.2 * (4 : ℝ) ^ (-b x) := by
  have hlam : ∀ x : Fin P × Bool, 0 < slotLam C D x.1 x.2 := by
    intro ⟨i, s⟩
    cases s
    · exact hD i
    · exact hC i
  have hcardpos : 0 < Fintype.card (Fin P × Bool) := by
    rw [Fintype.card_prod, Fintype.card_fin, Fintype.card_bool]
    exact Nat.mul_pos hP (by norm_num)
  have hcardR : (Fintype.card (Fin P × Bool) : ℝ) = (2 : ℝ) * (P : ℝ) := by
    rw [Fintype.card_prod, Fintype.card_fin, Fintype.card_bool]
    push_cast
    ring
  have hG := slot_geometric_eq_globalGeo hC hD
  obtain ⟨hr, hd, hopt⟩ := slot_allocation_attains_and_optimal
    (fun x : Fin P × Bool => slotLam C D x.1 x.2) hlam hcardpos R
  dsimp only at hr hd hopt
  rw [hG, hcardR] at hr hd hopt
  refine ⟨?_, ?_, ?_⟩
  · simp only [slotRateAll]
    exact hr
  · simp only [slotRateAll]
    exact hd
  · intro b hb
    exact hopt b hb

/-- `K_within` is exactly the ratio of the band-uniform and slot-wise distortion levels,
`K_within = G_band / G_all` (rearranged from the factorization in
`token_wavelet_band_factorization`). -/
theorem kWithin_eq_bandGeo_div_globalGeo {P : ℕ} (hP : 0 < P) {C D : Fin P → ℝ}
    (hC : ∀ i, 0 < C i) (hD : ∀ i, 0 < D i) :
    kWithin C D = bandGeo C D / globalGeo C D := by
  obtain ⟨hμall, hGband, hGall, -, -⟩ := pair_spectrum_pos hP hC hD
  obtain ⟨hfac, -, -, -, -, -⟩ := token_wavelet_band_factorization hP hC hD (0 : ℝ)
  have hkb_ne : kBetween C D ≠ 0 := div_ne_zero hμall.ne' hGband.ne'
  have hkw : kWithin C D = (globalMu C D / globalGeo C D) / kBetween C D := by
    rw [hfac]
    field_simp [hkb_ne]
  rw [hkw]
  unfold kBetween
  field_simp [hμall.ne', hGband.ne', hGall.ne']

/-- **Token-wavelet gain factorization (master identity)**: at equal total rate `R` per
coefficient, the flat independent-token distortion `(2P) mu_all 4^{-R}`, the band-uniform
Haar distortion `(2P) G_band 4^{-R}`, and the slot-wise Haar distortion
`(2P) G_all 4^{-R}` are related by exactly the band factorization applied to the
token-pair spectrum: `D_flat / D_band = K_between`, `D_band / D_slot = K_within`, and
`D_flat / D_slot = K_between * K_within = mu_all / G_all`. -/
theorem token_wavelet_gain_factorization {P : ℕ} (hP : 0 < P) {C D : Fin P → ℝ}
    (hC : ∀ i, 0 < C i) (hD : ∀ i, 0 < D i) (R : ℝ) :
    (((2 : ℝ) * (P : ℝ)) * globalMu C D * (4 : ℝ) ^ (-R)) /
        (((2 : ℝ) * (P : ℝ)) * bandGeo C D * (4 : ℝ) ^ (-R)) = kBetween C D ∧
    (((2 : ℝ) * (P : ℝ)) * bandGeo C D * (4 : ℝ) ^ (-R)) /
        (((2 : ℝ) * (P : ℝ)) * globalGeo C D * (4 : ℝ) ^ (-R)) = kWithin C D ∧
    (((2 : ℝ) * (P : ℝ)) * globalMu C D * (4 : ℝ) ^ (-R)) /
        (((2 : ℝ) * (P : ℝ)) * globalGeo C D * (4 : ℝ) ^ (-R)) =
      kBetween C D * kWithin C D := by
  obtain ⟨hμall, hGband, hGall, -, -⟩ := pair_spectrum_pos hP hC hD
  have hPne : (P : ℝ) ≠ 0 := by exact_mod_cast hP.ne'
  have h2Pne : ((2 : ℝ) * (P : ℝ)) ≠ 0 := mul_ne_zero (by norm_num) hPne
  have h4ne : ((4 : ℝ) ^ (-R)) ≠ 0 := (Real.rpow_pos_of_pos (by norm_num) _).ne'
  have hkW := kWithin_eq_bandGeo_div_globalGeo hP hC hD
  refine ⟨?_, ?_, ?_⟩
  · unfold kBetween
    field_simp [h2Pne, hGband.ne', h4ne]
  · rw [hkW]
    field_simp [h2Pne, hGall.ne', h4ne]
  · rw [hkW]
    unfold kBetween
    field_simp [h2Pne, hμall.ne', hGband.ne', hGall.ne', h4ne]

/-- **Stationary token-pair gain**: if every token pair has the same Haar spectrum
`C = s (1 + rho)`, `D = s (1 - rho)` with token energy `s > 0` and adjacent-token
correlation `rho` (`0 < 1 + rho`, `0 < 1 - rho`), then `mu_all = G_band = s` (so
`K_between = 1`), `G_all = s sqrt (1 - rho^2)`, the Haar gain is exactly
`K_within = 1 / sqrt (1 - rho^2) = (C + D) / (2 sqrt (C D))`, the detail/coarse energy
ratio is `D / C = (1 - rho) / (1 + rho)`, and the flat-to-slot distortion ratio at equal
rate is `1 / sqrt (1 - rho^2)`. For `rho = 0` the gain is `1`: uncorrelated adjacent
tokens give no Haar predictive gain. -/
theorem stationary_pair_gain {P : ℕ} (hP : 0 < P) {C D : Fin P → ℝ} {s ρ : ℝ}
    (hs : 0 < s) (hρ1 : 0 < 1 + ρ) (hρ2 : 0 < 1 - ρ)
    (hCst : ∀ i, C i = s * (1 + ρ)) (hDst : ∀ i, D i = s * (1 - ρ)) (R : ℝ) :
    (kBetween C D = 1) ∧ (globalMu C D = s) ∧
    (globalGeo C D = s * Real.sqrt (1 - ρ ^ 2)) ∧
    (kWithin C D = 1 / Real.sqrt (1 - ρ ^ 2)) ∧
    (∀ i, D i / C i = (1 - ρ) / (1 + ρ)) ∧
    ((((2 : ℝ) * (P : ℝ)) * globalMu C D * (4 : ℝ) ^ (-R)) /
        (((2 : ℝ) * (P : ℝ)) * globalGeo C D * (4 : ℝ) ^ (-R)) =
      1 / Real.sqrt (1 - ρ ^ 2)) := by
  have hCpos : ∀ i, 0 < C i := fun i => by rw [hCst i]; exact mul_pos hs hρ1
  have hDpos : ∀ i, 0 < D i := fun i => by rw [hDst i]; exact mul_pos hs hρ2
  have hPne : (P : ℝ) ≠ 0 := by exact_mod_cast hP.ne'
  have h1ρ : 0 < 1 - ρ ^ 2 := by
    have h := mul_pos hρ1 hρ2
    nlinarith [h]
  have hμeq : ∀ i, pairMu C D i = s := by
    intro i
    unfold pairMu
    rw [hCst i, hDst i]
    ring
  have hμall : globalMu C D = s := by
    unfold globalMu
    have hsum : (∑ i : Fin P, pairMu C D i) = ∑ _i : Fin P, s :=
      Finset.sum_congr rfl (fun i _ => hμeq i)
    rw [hsum, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_div_cancel_left₀ s hPne
  have hGband : bandGeo C D = s := by
    unfold bandGeo
    have hprod : (∏ i : Fin P, pairMu C D i) = ∏ _i : Fin P, s :=
      Finset.prod_congr rfl (fun i _ => hμeq i)
    rw [hprod, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
    exact Real.pow_rpow_inv_natCast hs.le hP.ne'
  have hsqrt : ∀ i, pairGeo C D i = s * Real.sqrt (1 - ρ ^ 2) := by
    intro i
    unfold pairGeo
    rw [hCst i, hDst i]
    have hcd : s * (1 + ρ) * (s * (1 - ρ)) = s ^ 2 * (1 - ρ ^ 2) := by ring
    rw [hcd]
    have hsqrt_eq : (s ^ 2 * (1 - ρ ^ 2)) ^ ((2 : ℝ)⁻¹) = Real.sqrt (s ^ 2 * (1 - ρ ^ 2)) := by
      rw [Real.sqrt_eq_rpow]
      congr 1
      norm_num
    rw [hsqrt_eq, Real.sqrt_mul (by positivity : (0 : ℝ) ≤ s ^ 2), Real.sqrt_sq hs.le]
  have hGall : globalGeo C D = s * Real.sqrt (1 - ρ ^ 2) := by
    unfold globalGeo
    have hprod : (∏ i : Fin P, pairGeo C D i) = ∏ _i : Fin P, (s * Real.sqrt (1 - ρ ^ 2)) :=
      Finset.prod_congr rfl (fun i _ => hsqrt i)
    rw [hprod, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
    exact Real.pow_rpow_inv_natCast (mul_nonneg hs.le (Real.sqrt_nonneg _)) hP.ne'
  have hkB : kBetween C D = 1 := by
    unfold kBetween
    rw [hμall, hGband]
    exact div_self hs.ne'
  have hkW : kWithin C D = 1 / Real.sqrt (1 - ρ ^ 2) := by
    rw [kWithin_eq_bandGeo_div_globalGeo hP hCpos hDpos, hGband, hGall]
    field_simp [hs.ne', (Real.sqrt_pos.mpr h1ρ).ne']
  have hratio : ∀ i, D i / C i = (1 - ρ) / (1 + ρ) := by
    intro i
    rw [hCst i, hDst i]
    field_simp [hs.ne', hρ1.ne']
  have hmaster := token_wavelet_gain_factorization hP hCpos hDpos R
  refine ⟨hkB, hμall, hGall, hkW, hratio, ?_⟩
  rw [hmaster.2.2, hkB, hkW, one_mul]

end OPQ.TokenWavelet
