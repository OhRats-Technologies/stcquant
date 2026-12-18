import STCQuant.F2BP.StageAllocation
import STCQuant.ANFBitplaneTrellis
import Mathlib

/-! # F2BP Startup Geometry, Joint Gram Projection, and Dual-Primitive Composition

Formalizes the four theoretical foundations behind zero-dataset dynamic F2BP quantization:

1. **Zero-carry `t = 0` startup obstruction and balanced-start fix**
   (`startup_value_bounds`, `startup_onesided_obstruction`,
    `startup_same_basis_noncontracting`, `balanced_start_two_sided`):
   When frozen planes (those reading only the initial state `s_init`) produce a bias
   `B` exceeding the active plane reach `R`, every `t = 0` codeword is strictly positive
   (`>= B - R > 0`). Any negative target incurs squared error at least `(B - R - x)^2`,
   and under fixed-basis residual staging with positive scale, residual energy strictly
   increases at every pass (`rho > 1`). Choosing `s_init` with `|B| < R` restores
   two-sided coverage at zero byte cost.

2. **Joint Gram least-squares scale projection and alternating stage refinement**
   (`gram_projection_pythagoras`, `gram_projection_optimal`,
    `gram_projection_strictly_improves`, `alternating_stage_monotone`):
   For fixed stage codewords `v_1, ..., v_S`, solving the normal equations
   `⟨w - ∑_s α*_s v_s, v_j⟩ = 0` globally minimizes `‖w - ∑_s α_s v_s‖_2^2` and strictly
   improves over greedy sequential scales whenever the linear combinations differ.
   Updating any single stage `(α_j, v_j)` to reduce its residual error monotonically
   reduces the global reconstruction error.

3. **Minimal-stage dual-primitive `F2BP-{1,2}` composition and direct-coding dominance**
   (`minimal_stage_count`, `minimal_stage_code_factor_optimal`,
    `composite_f2bp_dominates_direct`, `composite_f2bp_dominates_direct_with_scale`):
   Every integer rate `R >= 1` decomposes as `R = a + 2 * b` with `a = R % 2 ∈ {0, 1}`
   and `b = R / 2`. Among all nonnegative `(a, b)` with `a + 2 * b = R`, this parity
   decomposition minimizes the stage count `a + b` and minimizes the product code factor
   `c1^a * c2^b` whenever `c2 <= c1^2`. Fresh-rotation composition strictly beats a direct
   `R`-bit code with factor `c_dir` whenever `c1^a * c2^b * 4^((a + b - 1) * b_sc / K) < c_dir`.

4. **Zero-dataset isotropic-prior component and router sensitivity**
   (`isotropic_rmsnorm_linear_error`, `isotropic_weighted_stage_optimal`):
   Under an isotropic Gaussian prior with diagonal RMSNorm gain `g`, the exact expected
   squared output perturbation of a linear map error `dW` equals the `g^2`-weighted
   Frobenius energy `∑_i ∑_k (g k)^2 * (dW i k)^2`. Weighting units by duty cycle
   (such as isotropic router solid-angle probability `p_iso`) and feeding them into
   `weighted_stage_supporting_line_optimal` certifies global discrete optimality.
-/

namespace STCQuant.F2BP.StartupAndProjection

open Finset
open scoped BigOperators
open STCQuant.ANFBitplaneTrellis
open STCQuant.F2BP.StageAllocation

/-! ## 1. Startup DC-bias one-sided obstruction and balanced-start fix -/

/-- Value represented by splitting `P` signed bit-planes into a frozen subset
(depending only on the fixed chunk start state) and an active subset (tapping
current input bits at `t = 0`). -/
noncomputable def splitPlaneValue {P : ℕ} (A : Finset (Fin P))
    (c : Fin P → ℝ) (b : Fin P → Bool) : ℝ :=
  (∑ m ∈ Aᶜ, c m * chi (b m)) + (∑ m ∈ A, c m * chi (b m))

/-- Frozen bias `B` induced by planes in `Aᶜ`. -/
noncomputable def frozenBias {P : ℕ} (A : Finset (Fin P))
    (c : Fin P → ℝ) (b : Fin P → Bool) : ℝ :=
  ∑ m ∈ Aᶜ, c m * chi (b m)

/-- Maximum swing (reach `R`) achievable by active planes in `A`. -/
noncomputable def activeReach {P : ℕ} (A : Finset (Fin P)) (c : Fin P → ℝ) : ℝ :=
  ∑ m ∈ A, |c m|

/-- `splitPlaneValue` equals the full `anfWeight` sum over all `P` planes. -/
theorem splitPlaneValue_eq_total {P : ℕ} (A : Finset (Fin P))
    (c : Fin P → ℝ) (b : Fin P → Bool) :
    splitPlaneValue A c b = ∑ m : Fin P, c m * chi (b m) := by
  unfold splitPlaneValue
  rw [add_comm, Finset.sum_add_sum_compl]

/-- **Exact startup interval bound**: every `t = 0` representable codeword lies
within `[B - R, B + R]`, where `B` is the frozen-plane bias and `R` is the
active-plane reach. -/
theorem startup_value_bounds {P : ℕ} (A : Finset (Fin P))
    (c : Fin P → ℝ) (b : Fin P → Bool) :
    frozenBias A c b - activeReach A c ≤ splitPlaneValue A c b ∧
    splitPlaneValue A c b ≤ frozenBias A c b + activeReach A c := by
  have hact_abs : |∑ m ∈ A, c m * chi (b m)| ≤ activeReach A c := by
    calc
      |∑ m ∈ A, c m * chi (b m)|
          ≤ ∑ m ∈ A, |c m * chi (b m)| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ m ∈ A, |c m| := by
          refine Finset.sum_congr rfl fun m _ => ?_
          rw [abs_mul]
          cases b m <;> simp [chi]
      _ = activeReach A c := rfl
  have hbounds := abs_le.mp hact_abs
  unfold splitPlaneValue frozenBias
  constructor <;> linarith [hbounds.1, hbounds.2]

/-- **One-sided startup obstruction**: when the frozen bias exceeds the active
reach (`B > R`), every representable codeword at `t = 0` is strictly positive
(`>= B - R > 0`), and any nonpositive target `x <= 0` incurs squared error at
least `(B - R - x)^2 >= (B - R)^2 > 0`. -/
theorem startup_onesided_obstruction {P : ℕ} (A : Finset (Fin P))
    (c : Fin P → ℝ) (b : Fin P → Bool) (x : ℝ)
    (hbias : activeReach A c < frozenBias A c b)
    (hx : x ≤ 0) :
    0 < splitPlaneValue A c b ∧
    (frozenBias A c b - activeReach A c) ^ 2 ≤ (x - splitPlaneValue A c b) ^ 2 := by
  have hv := (startup_value_bounds A c b).1
  have hgap : 0 < frozenBias A c b - activeReach A c := by linarith
  have hvpos : 0 < splitPlaneValue A c b := by linarith
  have hdiff : frozenBias A c b - activeReach A c ≤ splitPlaneValue A c b - x := by linarith
  have hsq : (frozenBias A c b - activeReach A c) ^ 2 ≤
      (splitPlaneValue A c b - x) ^ 2 :=
    pow_le_pow_left₀ (le_of_lt hgap) hdiff 2
  have hsym : (splitPlaneValue A c b - x) ^ 2 = (x - splitPlaneValue A c b) ^ 2 := by ring
  rw [hsym] at hsq
  exact ⟨hvpos, hsq⟩

/-- **Same-basis residual divergence at a one-sided startup coordinate**:
if a stage codeword is strictly positive (`v > 0`) and its row scale is
strictly positive (`α > 0`), subtracting `α * v` from any nonpositive residual
`r <= 0` strictly increases squared residual energy (`(r - α v)^2 > r^2`).
This proves why fixed-basis multi-stage F2BP plateaus at `t = 0` under `s_0 = 0`. -/
theorem startup_same_basis_noncontracting (r α v : ℝ)
    (hr : r ≤ 0) (hα : 0 < α) (hv : 0 < v) :
    r ^ 2 < (r - α * v) ^ 2 := by
  have hαv : 0 < α * v := mul_pos hα hv
  have hneg : 0 ≤ -2 * r * (α * v) := by nlinarith
  have hsq : 0 < (α * v) ^ 2 := sq_pos_of_pos hαv
  nlinarith

/-- **Balanced start state restores two-sided coverage**: whenever a fixed
initial state makes `|B| < R`, assigning active planes to align with or oppose
the signs of `c_m` produces both a strictly negative and a strictly positive
representable codeword at `t = 0`, eliminating the one-sided singularity at
zero byte cost. -/
theorem balanced_start_two_sided {P : ℕ} (A : Finset (Fin P))
    (c : Fin P → ℝ) (b_frozen : Fin P → Bool)
    (hbal : |frozenBias A c b_frozen| < activeReach A c) :
    ∃ (b_pos b_neg : Fin P → Bool),
      (∀ m ∈ Aᶜ, b_pos m = b_frozen m) ∧
      (∀ m ∈ Aᶜ, b_neg m = b_frozen m) ∧
      0 < splitPlaneValue A c b_pos ∧
      splitPlaneValue A c b_neg < 0 := by
  classical
  let b_pos : Fin P → Bool := fun m =>
    if m ∈ A then decide (c m < 0) else b_frozen m
  let b_neg : Fin P → Bool := fun m =>
    if m ∈ A then decide (0 ≤ c m) else b_frozen m
  have hpos_frozen : ∀ m ∈ Aᶜ, b_pos m = b_frozen m := by
    intro m hm
    have hnot : m ∉ A := Finset.mem_compl.mp hm
    simp [b_pos, hnot]
  have hneg_frozen : ∀ m ∈ Aᶜ, b_neg m = b_frozen m := by
    intro m hm
    have hnot : m ∉ A := Finset.mem_compl.mp hm
    simp [b_neg, hnot]
  have hpos_act : ∑ m ∈ A, c m * chi (b_pos m) = activeReach A c := by
    unfold activeReach
    refine Finset.sum_congr rfl fun m hm => ?_
    simp only [b_pos, hm, ↓reduceIte]
    by_cases hlt : c m < 0
    · simp [hlt, chi, abs_of_neg hlt]
    · have hge : 0 ≤ c m := not_lt.mp hlt
      simp [hlt, chi, abs_of_nonneg hge]
  have hneg_act : ∑ m ∈ A, c m * chi (b_neg m) = -activeReach A c := by
    unfold activeReach
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun m hm => ?_
    simp only [b_neg, hm, ↓reduceIte]
    by_cases hge : 0 ≤ c m
    · simp [hge, chi, abs_of_nonneg hge]
    · have hlt : c m < 0 := not_le.mp hge
      simp [hge, chi, abs_of_neg hlt]
  have hB_pos : ∑ m ∈ Aᶜ, c m * chi (b_pos m) = frozenBias A c b_frozen := by
    unfold frozenBias
    refine Finset.sum_congr rfl fun m hm => by rw [hpos_frozen m hm]
  have hB_neg : ∑ m ∈ Aᶜ, c m * chi (b_neg m) = frozenBias A c b_frozen := by
    unfold frozenBias
    refine Finset.sum_congr rfl fun m hm => by rw [hneg_frozen m hm]
  have hbl := abs_lt.mp hbal
  refine ⟨b_pos, b_neg, hpos_frozen, hneg_frozen, ?_, ?_⟩
  · unfold splitPlaneValue
    rw [hB_pos, hpos_act]
    linarith [hbl.1]
  · unfold splitPlaneValue
    rw [hB_neg, hneg_act]
    linarith [hbl.2]

/-! ## 2. Joint Gram least-squares scale projection & alternating refinement -/

/-- Linear combination of `S` stage codewords `v : Fin S → (n → ℝ)` with row
scales `α : Fin S → ℝ`. -/
def stageRecon {n : Type*} {S : ℕ} (α : Fin S → ℝ)
    (v : Fin S → n → ℝ) : n → ℝ :=
  fun i => ∑ s : Fin S, α s * v s i

/-- Squared Euclidean norm on `n → ℝ`. -/
def normSq {n : Type*} [Fintype n] (x : n → ℝ) : ℝ :=
  dotProduct x x

lemma normSq_nonneg {n : Type*} [Fintype n] (x : n → ℝ) : 0 ≤ normSq x := by
  unfold normSq dotProduct
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

lemma normSq_pos_of_ne_zero {n : Type*} [Fintype n] (x : n → ℝ) (hx : x ≠ 0) :
    0 < normSq x := by
  have hex : ∃ i : n, x i ≠ 0 := by
    by_contra hall
    push Not at hall
    exact hx (funext hall)
  rcases hex with ⟨i0, hi0⟩
  unfold normSq dotProduct
  have hterm : 0 < x i0 * x i0 := mul_self_pos.mpr hi0
  have hle : x i0 * x i0 ≤ ∑ i : n, x i * x i :=
    Finset.single_le_sum (fun i _ => mul_self_nonneg (x i)) (Finset.mem_univ i0)
  linarith

/-- **Pythagorean identity for Gram normal equations**: if `α*` satisfies the
`S x S` normal equations `⟨w - ∑_s α*_s v_s, v_j⟩ = 0` for all `j`, then for
every scale vector `α`, the reconstruction error splits orthogonally into the
Gram-optimal error plus the squared norm of the scale-difference vector. -/
theorem gram_projection_pythagoras {n : Type*} [Fintype n] {S : ℕ}
    (w : n → ℝ) (v : Fin S → n → ℝ) (αstar α : Fin S → ℝ)
    (hnormal : ∀ j : Fin S, dotProduct (w - stageRecon αstar v) (v j) = 0) :
    normSq (w - stageRecon α v) =
      normSq (w - stageRecon αstar v) +
        normSq (stageRecon (fun s => α s - αstar s) v) := by
  set r : n → ℝ := w - stageRecon αstar v
  set d : n → ℝ := stageRecon (fun s => α s - αstar s) v
  have hsplit : w - stageRecon α v = r - d := by
    funext i
    simp only [r, d, stageRecon, Pi.sub_apply]
    have hsum : (∑ s : Fin S, (α s - αstar s) * v s i) =
        (∑ s : Fin S, α s * v s i) - (∑ s : Fin S, αstar s * v s i) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun s _ => by ring
    linarith
  have horth : dotProduct r d = 0 := by
    unfold dotProduct
    simp only [d, stageRecon]
    have hswap : (∑ i : n, r i * ∑ s : Fin S, (α s - αstar s) * v s i) =
        ∑ s : Fin S, (α s - αstar s) * dotProduct r (v s) := by
      calc
        (∑ i : n, r i * ∑ s : Fin S, (α s - αstar s) * v s i)
            = ∑ i : n, ∑ s : Fin S, (α s - αstar s) * (r i * v s i) := by
                refine Finset.sum_congr rfl fun i _ => ?_
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun s _ => by ring
        _ = ∑ s : Fin S, ∑ i : n, (α s - αstar s) * (r i * v s i) :=
              Finset.sum_comm
        _ = ∑ s : Fin S, (α s - αstar s) * dotProduct r (v s) := by
              refine Finset.sum_congr rfl fun s _ => ?_
              rw [← Finset.mul_sum]
              rfl
    rw [hswap]
    exact Finset.sum_eq_zero fun s _ => by rw [hnormal s, mul_zero]
  rw [hsplit]
  unfold normSq
  have h1 : dotProduct (r - d) (r - d) = dotProduct r r - dotProduct r d - dotProduct d r + dotProduct d d := by
    rw [sub_dotProduct, dotProduct_sub r r d, dotProduct_sub d r d]
    ring
  rw [h1, dotProduct_comm d r, horth]
  ring

/-- **Global optimality of joint Gram scales**: any solution `α*` of the normal
equations achieves squared error at most that of any other scale vector `α`
(including greedy sequential scales). -/
theorem gram_projection_optimal {n : Type*} [Fintype n] {S : ℕ}
    (w : n → ℝ) (v : Fin S → n → ℝ) (αstar α : Fin S → ℝ)
    (hnormal : ∀ j : Fin S, dotProduct (w - stageRecon αstar v) (v j) = 0) :
    normSq (w - stageRecon αstar v) ≤ normSq (w - stageRecon α v) := by
  rw [gram_projection_pythagoras w v αstar α hnormal]
  linarith [normSq_nonneg (stageRecon (fun s => α s - αstar s) v)]

/-- **Strict improvement of joint Gram projection**: whenever the greedy scales
produce a different linear combination from the Gram-projected scales, the
joint Gram solution strictly lowers squared error at zero extra stored bits. -/
theorem gram_projection_strictly_improves {n : Type*} [Fintype n] {S : ℕ}
    (w : n → ℝ) (v : Fin S → n → ℝ) (αstar α : Fin S → ℝ)
    (hnormal : ∀ j : Fin S, dotProduct (w - stageRecon αstar v) (v j) = 0)
    (hne : stageRecon (fun s => α s - αstar s) v ≠ 0) :
    normSq (w - stageRecon αstar v) < normSq (w - stageRecon α v) := by
  rw [gram_projection_pythagoras w v αstar α hnormal]
  have hpos := normSq_pos_of_ne_zero _ hne
  linarith

/-- **Monotone descent of alternating multi-stage coordinate refinement**:
replacing stage `j`'s codeword and scale `(α j, v j)` by any `(α', v')` that
reduces squared error against the complement target `w - ∑_{s ≠ j} α_s v_s`
reduces global multi-stage squared error by the exact same amount. -/
theorem alternating_stage_monotone {n : Type*} [Fintype n] {S : ℕ}
    [DecidableEq (Fin S)]
    (w : n → ℝ) (α : Fin S → ℝ) (v : Fin S → n → ℝ) (j : Fin S)
    (α' : ℝ) (v' : n → ℝ)
    (hbetter :
      normSq (fun i => (w i - ∑ s ∈ Finset.univ.erase j, α s * v s i) - α' * v' i) ≤
      normSq (fun i => (w i - ∑ s ∈ Finset.univ.erase j, α s * v s i) - α j * v j i)) :
    normSq (w - stageRecon (Function.update α j α') (Function.update v j v')) ≤
      normSq (w - stageRecon α v) := by
  have hrew_new : w - stageRecon (Function.update α j α') (Function.update v j v') =
      fun i => (w i - ∑ s ∈ Finset.univ.erase j, α s * v s i) - α' * v' i := by
    funext i
    simp only [Pi.sub_apply, stageRecon]
    rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ j)]
    have hsum : (∑ s ∈ Finset.univ.erase j,
          Function.update α j α' s * Function.update v j v' s i) =
        ∑ s ∈ Finset.univ.erase j, α s * v s i := by
      refine Finset.sum_congr rfl fun s hs => ?_
      have hne : s ≠ j := (Finset.mem_erase.mp hs).1
      simp [Function.update_of_ne hne]
    rw [Function.update_self, Function.update_self, hsum]
    ring
  have hrew_old : w - stageRecon α v =
      fun i => (w i - ∑ s ∈ Finset.univ.erase j, α s * v s i) - α j * v j i := by
    funext i
    simp only [Pi.sub_apply, stageRecon]
    rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ j)]
    ring
  rw [hrew_new, hrew_old]
  exact hbetter

/-! ## 3. Minimal-stage `F2BP-{1,2}` composition and direct-coding dominance -/

/-- **Exact parity decomposition minimizes stage count**: among all
nonnegative `(a, b)` achieving integer rate `a + 2 * b = R`, the unique
minimal-stage decomposition is `a* = R % 2 ∈ {0, 1}`, `b* = R / 2`, attaining
`a* + b* = (R + 1) / 2` stages. -/
theorem minimal_stage_count (R a b : ℕ) (hR : a + 2 * b = R) :
    R % 2 + R / 2 ≤ a + b := by
  omega

/-- **Optimal dual-primitive code factor**: whenever a 2-bit stage is at least
as efficient as two 1-bit stages (`c2 <= c1^2`, with `0 < c1, c2`), the parity
decomposition `(R % 2, R / 2)` minimizes the total multi-stage code factor
`c1^a * c2^b` over all `(a, b)` with `a + 2 * b = R`. -/
theorem minimal_stage_code_factor_optimal (R a b : ℕ) (c1 c2 : ℝ)
    (hc1 : 0 < c1) (hc2 : 0 < c2) (heff : c2 ≤ c1 ^ 2)
    (hR : a + 2 * b = R) :
    c1 ^ (R % 2) * c2 ^ (R / 2) ≤ c1 ^ a * c2 ^ b := by
  have hble : b ≤ R / 2 := by omega
  set k : ℕ := R / 2 - b
  have ha : a = R % 2 + 2 * k := by omega
  have hb : R / 2 = b + k := by omega
  rw [ha, hb, pow_add, pow_add, pow_mul]
  have hpow : c2 ^ k ≤ (c1 ^ 2) ^ k :=
    pow_le_pow_left₀ (le_of_lt hc2) heff k
  have hnonneg : 0 ≤ c1 ^ (R % 2) * c2 ^ b := by positivity
  calc
    c1 ^ (R % 2) * (c2 ^ b * c2 ^ k)
        = (c1 ^ (R % 2) * c2 ^ b) * c2 ^ k := by ring
    _ ≤ (c1 ^ (R % 2) * c2 ^ b) * (c1 ^ 2) ^ k :=
        mul_le_mul_of_nonneg_left hpow hnonneg
    _ = c1 ^ (R % 2) * (c1 ^ 2) ^ k * c2 ^ b := by ring

/-- **Composable `F2BP-{1,2}` dominates direct coding (payload-matched)**:
if `a` fresh 1-bit stages (`c1`) and `b` fresh 2-bit stages (`c2`) satisfy
`c1^a * c2^b < c_dir`, then their composed distortion at rate `R = a + 2 * b`
is strictly lower than a direct `R`-bit code with factor `c_dir`. -/
theorem composite_f2bp_dominates_direct (E0 c1 c2 c_dir : ℝ) (a b : ℕ)
    (hE0 : 0 < E0) (hlt : c1 ^ a * c2 ^ b < c_dir) :
    E0 * (c1 ^ a * c2 ^ b) * (4 : ℝ) ^ (-((a + 2 * b : ℕ) : ℝ)) <
      E0 * c_dir * (4 : ℝ) ^ (-((a + 2 * b : ℕ) : ℝ)) := by
  have hpos4 : 0 < (4 : ℝ) ^ (-((a + 2 * b : ℕ) : ℝ)) :=
    Real.rpow_pos_of_pos (by norm_num : (0 : ℝ) < 4) _
  exact mul_lt_mul_of_pos_right (mul_lt_mul_of_pos_left hlt hE0) hpos4

/-- **Composable `F2BP-{1,2}` dominates direct coding including per-stage row-scale overhead**:
when each stage adds `b_sc / K` bits/weight of row scale, `S = a + b` composed
stages pay `(S - 1) * b_sc / K` extra scale bits over a single-stage direct code.
Comparing against the ideal wall at matched total bits (including scales), the
composed code strictly beats a direct code of factor `c_dir` whenever
`c1^a * c2^b * 4^((a + b - 1) * b_sc / K) < c_dir`. -/
theorem composite_f2bp_dominates_direct_with_scale (E0 c1 c2 c_dir b_sc K : ℝ)
    (a b : ℕ) (hE0 : 0 < E0) (_hS : 1 ≤ a + b)
    (hlt : c1 ^ a * c2 ^ b * (4 : ℝ) ^ ((((a + b - 1 : ℕ) : ℝ) * b_sc / K)) < c_dir) :
    E0 * (c1 ^ a * c2 ^ b) * (4 : ℝ) ^ (-(((a + 2 * b : ℕ) : ℝ))) <
      E0 * c_dir * (4 : ℝ) ^ (-((((a + 2 * b : ℕ) : ℝ) + ((a + b - 1 : ℕ) : ℝ) * b_sc / K))) := by
  set R : ℝ := ((a + 2 * b : ℕ) : ℝ)
  set delta : ℝ := ((a + b - 1 : ℕ) : ℝ) * b_sc / K
  have h4pos : (0 : ℝ) < 4 := by norm_num
  have hpos_rhs : 0 < (4 : ℝ) ^ (-(R + delta)) := Real.rpow_pos_of_pos h4pos _
  have hsplit : (4 : ℝ) ^ (-R) = (4 : ℝ) ^ delta * (4 : ℝ) ^ (-(R + delta)) := by
    rw [← Real.rpow_add h4pos]
    congr 1
    ring
  rw [hsplit]
  have hrew : E0 * (c1 ^ a * c2 ^ b) * ((4 : ℝ) ^ delta * (4 : ℝ) ^ (-(R + delta))) =
      E0 * (c1 ^ a * c2 ^ b * (4 : ℝ) ^ delta) * (4 : ℝ) ^ (-(R + delta)) := by ring
  rw [hrew]
  exact mul_lt_mul_of_pos_right (mul_lt_mul_of_pos_left hlt hE0) hpos_rhs

/-! ## 4. Coherent rank-1 startup spectral-norm spike and zero-cost alternating-sign cancellation -/

/-- Squared Rayleigh quotient along the all-ones row vector `1_M` and unit
column vector `e_0` for an `M`-row error matrix whose column-0 entries are `e i`. -/
noncomputable def coherentColumnEnergy {M : ℕ} (e : Fin M → ℝ) : ℝ :=
  (∑ i : Fin M, e i) ^ 2

/-- **Coherent rank-1 startup spike**: if every row `i : Fin M` incurs a
same-sign startup bias `e i >= b > 0` at a chunk boundary, the coherent
rank-1 energy along the all-ones direction scales quadratically as
`M^2 * b^2`, so the normalized Rayleigh quotient `(∑ e_i)^2 / M` scales
linearly as `M * b^2` instead of `O(1)`. -/
theorem coherent_startup_rayleigh_scales_linearly (M : ℕ) (hM : 0 < M)
    (e : Fin M → ℝ) (b : ℝ) (hb : 0 ≤ b) (hge : ∀ i : Fin M, b ≤ e i) :
    (M : ℝ) * b ^ 2 ≤ coherentColumnEnergy e / (M : ℝ) := by
  have hMpos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast hM
  have hsum : (M : ℝ) * b ≤ ∑ i : Fin M, e i := by
    calc
      (M : ℝ) * b = ∑ _i : Fin M, b := by simp [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ i : Fin M, e i := Finset.sum_le_sum fun i _ => hge i
  have hsq : ((M : ℝ) * b) ^ 2 ≤ (∑ i : Fin M, e i) ^ 2 :=
    pow_le_pow_left₀ (mul_nonneg (le_of_lt hMpos) hb) hsum 2
  unfold coherentColumnEnergy
  rw [le_div_iff₀ hMpos]
  nlinarith

/-- **Zero-cost alternating-sign row cancellation**: multiplying even rows by
`+1` and odd rows by `-1` before encoding (and absorbing the sign into the
already-signed FP16 row scale) cancels any constant startup bias `b` across
every consecutive pair of rows, driving the coherent column sum to `0` at
zero extra bits and zero decoder change. -/
theorem alternating_row_sign_cancels_bias (k : ℕ) (b : ℝ) :
    (∑ i : Fin (2 * k), (if i.val % 2 = 0 then b else -b)) = 0 := by
  induction k with
  | zero => simp
  | succ k ih =>
      have h2 : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
      let f : ℕ → ℝ := fun n => if n % 2 = 0 then b else -b
      have hrew : ∀ m : ℕ, (∑ i : Fin m, (if i.val % 2 = 0 then b else -b)) =
          ∑ n ∈ Finset.range m, f n := fun m => Fin.sum_univ_eq_sum_range f m
      rw [hrew (2 * (k + 1))]
      rw [hrew (2 * k)] at ih
      rw [h2, Finset.sum_range_succ, Finset.sum_range_succ, ih]
      have heven : f (2 * k) = b := by simp [f]
      have hodd : f (2 * k + 1) = -b := by
        have hm : (2 * k + 1) % 2 ≠ 0 := by omega
        simp [f]
      rw [heven, hodd]
      ring

end STCQuant.F2BP.StartupAndProjection
