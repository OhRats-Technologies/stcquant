import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-! # Exact Algebraic Invariants for DeepSeek-V4.1 Acceleration

Proves four core invariants backing `patches/dsv41_fp8_tc_gemm.cu`,
`patches/stc2_cpu_avx2.cpp`, and global water-filled VRAM+RAM expert residency:

1. `e4m3_normal_exact_bf16` and `e4m3_subnormal_exact_bf16`: every finite FP8 E4M3FN value
   (exponent `e ∈ 0..15`, mantissa `m ∈ 0..7`, excluding `(15, 7)`) is an exact BF16 value
   (`8` exponent bits, `7` mantissa bits) with zero rounding error.
2. `block_scale_tile_eq`: moving a block scale `s` across a `K`-element dot product from
   the weight tile to the activation fragment preserves the exact sum.
3. `stc2_maddubs_no_overflow`: for STC2 magnitudes `m₁, m₂ ∈ {12, 41, 72, 127}` and
   symmetric `int8` activations `x₁, x₂ ∈ [-127, 127]`, the paired product sum
   `m₁ * x₁ + m₂ * x₂` stays strictly inside `[-32768, 32767]`, so AVX2 `vpmaddubsw`
   never saturates.
4. `global_topk_maximizes_mass`: for any nonnegative routing mass `p : ι → ℝ` and
   budget `N`, a subset `S` of size `N` whose minimum mass is at least the maximum mass
   outside `S` maximizes `∑ i ∈ S, p i` over all subsets of size `N`.
-/

namespace STCQuant.FP8ExactEmbed

open scoped BigOperators

/-- Value of a finite unsigned FP8 E4M3FN encoding `(e, m)` with `e < 16`, `m < 8`. -/
noncomputable def e4m3Val (e m : ℕ) : ℝ :=
  if e = 0 then (m : ℝ) * (2 : ℝ) ^ (-9 : ℤ)
  else (1 + (m : ℝ) / 8) * (2 : ℝ) ^ ((e : ℤ) - 7)

/-- Value of a normal unsigned BF16 encoding `(be, bm)` with `1 ≤ be ≤ 254`, `bm < 128`. -/
noncomputable def bf16NormalVal (be bm : ℕ) : ℝ :=
  (1 + (bm : ℝ) / 128) * (2 : ℝ) ^ ((be : ℤ) - 127)

/-- **Normal FP8 E4M3FN embeds bit-exact in BF16**:
`(be, bm) = (e + 120, 16 * m)` satisfies `1 ≤ be ≤ 254`, `bm < 128`, and exact equality. -/
theorem e4m3_normal_exact_bf16 (e m : ℕ) (he1 : 1 ≤ e) (he2 : e ≤ 15) (hm : m ≤ 7) :
    1 ≤ e + 120 ∧ e + 120 ≤ 254 ∧ 16 * m < 128 ∧
      e4m3Val e m = bf16NormalVal (e + 120) (16 * m) := by
  refine ⟨by omega, by omega, by omega, ?_⟩
  have hne : e ≠ 0 := by omega
  simp only [e4m3Val, bf16NormalVal, hne, ↓reduceIte]
  have hexp : ((e + 120 : ℕ) : ℤ) - 127 = (e : ℤ) - 7 := by omega
  rw [hexp]
  push_cast
  ring

/-- **Every nonzero FP8 E4M3FN subnormal (`e = 0`, `1 ≤ m ≤ 7`) embeds bit-exact as a normal BF16**. -/
theorem e4m3_subnormal_exact_bf16 (m : ℕ) (hm1 : 1 ≤ m) (hm2 : m ≤ 7) :
    ∃ be bm : ℕ, 1 ≤ be ∧ be ≤ 254 ∧ bm < 128 ∧ e4m3Val 0 m = bf16NormalVal be bm := by
  interval_cases m
  · refine ⟨118, 0, by omega, by omega, by omega, ?_⟩
    norm_num [e4m3Val, bf16NormalVal]
  · refine ⟨119, 0, by omega, by omega, by omega, ?_⟩
    norm_num [e4m3Val, bf16NormalVal]
  · refine ⟨119, 64, by omega, by omega, by omega, ?_⟩
    norm_num [e4m3Val, bf16NormalVal]
  · refine ⟨120, 0, by omega, by omega, by omega, ?_⟩
    norm_num [e4m3Val, bf16NormalVal]
  · refine ⟨120, 32, by omega, by omega, by omega, ?_⟩
    norm_num [e4m3Val, bf16NormalVal]
  · refine ⟨120, 64, by omega, by omega, by omega, ?_⟩
    norm_num [e4m3Val, bf16NormalVal]
  · refine ⟨120, 96, by omega, by omega, by omega, ?_⟩
    norm_num [e4m3Val, bf16NormalVal]

/-- **Block-scale tile linearity**: scaling activations inside a shared-scale block equals
scaling the unscaled dot product. -/
theorem block_scale_tile_eq {ι : Type*} (B : Finset ι) (s : ℝ) (w x : ι → ℝ) :
    (∑ i ∈ B, w i * (s * x i)) = s * ∑ i ∈ B, w i * x i := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-- **AVX2 `vpmaddubsw` overflow-freedom for STC2**:
For any unsigned STC2 magnitudes `m₁, m₂ ∈ [0, 127]` and symmetric int8 activations
`x₁, x₂ ∈ [-127, 127]`, the paired sum `m₁ * x₁ + m₂ * x₂` lies strictly within signed 16-bit
range `[-32768, 32767]`, so `_mm256_maddubs_epi16` never saturates. -/
theorem stc2_maddubs_no_overflow (m1 m2 x1 x2 : ℤ)
    (hm1 : 0 ≤ m1 ∧ m1 ≤ 127) (hm2 : 0 ≤ m2 ∧ m2 ≤ 127)
    (hx1 : -127 ≤ x1 ∧ x1 ≤ 127) (hx2 : -127 ≤ x2 ∧ x2 ≤ 127) :
    -32768 ≤ m1 * x1 + m2 * x2 ∧ m1 * x1 + m2 * x2 ≤ 32767 := by
  have h1lo : -16129 ≤ m1 * x1 := by nlinarith
  have h1hi : m1 * x1 ≤ 16129 := by nlinarith
  have h2lo : -16129 ≤ m2 * x2 := by nlinarith
  have h2hi : m2 * x2 ≤ 16129 := by nlinarith
  omega

/-- **Global water-filling optimality for fixed-capacity resident expert sets**:
If `S` and `T` have equal cardinality and every element in `S` has routing mass at least
every element outside `S`, then `S` captures at least as much routing mass as `T`. -/
theorem global_topk_maximizes_mass {ι : Type*} [DecidableEq ι]
    (p : ι → ℝ) (S T : Finset ι) (hcard : S.card = T.card)
    (htop : ∀ a ∈ S, ∀ b ∉ S, p b ≤ p a) :
    ∑ i ∈ T, p i ≤ ∑ i ∈ S, p i := by
  have hS_eq : S ∩ T ∪ S \ T = S := by
    ext x; simp only [Finset.mem_union, Finset.mem_inter, Finset.mem_sdiff]; tauto
  have hT_eq : T ∩ S ∪ T \ S = T := by
    ext x; simp only [Finset.mem_union, Finset.mem_inter, Finset.mem_sdiff]; tauto
  have hS : ∑ i ∈ S, p i = ∑ i ∈ S ∩ T, p i + ∑ i ∈ S \ T, p i := by
    have h := Finset.sum_union (f := p) (s₁ := S ∩ T) (s₂ := S \ T)
      (Finset.disjoint_left.mpr fun x hx1 hx2 => (Finset.mem_sdiff.mp hx2).2 (Finset.mem_inter.mp hx1).2)
    rw [hS_eq] at h
    exact h
  have hT : ∑ i ∈ T, p i = ∑ i ∈ S ∩ T, p i + ∑ i ∈ T \ S, p i := by
    have h := Finset.sum_union (f := p) (s₁ := T ∩ S) (s₂ := T \ S)
      (Finset.disjoint_left.mpr fun x hx1 hx2 => (Finset.mem_sdiff.mp hx2).2 (Finset.mem_inter.mp hx1).2)
    rw [hT_eq, Finset.inter_comm] at h
    exact h
  rw [hS, hT]
  have hdiff : ∑ b ∈ T \ S, p b ≤ ∑ a ∈ S \ T, p a := by
    have hcard_diff : (S \ T).card = (T \ S).card := by
      have h1 := Finset.card_sdiff_add_card_inter S T
      have h2 := Finset.card_sdiff_add_card_inter T S
      rw [Finset.inter_comm] at h2
      omega
    by_cases hne : (T \ S).Nonempty
    · obtain ⟨b0, hb0⟩ := hne
      have hSn : (S \ T).Nonempty := Finset.card_pos.mp (hcard_diff ▸ Finset.card_pos.mpr ⟨b0, hb0⟩)
      obtain ⟨m, hm_in, hm_min⟩ := (S \ T).exists_min_image p hSn
      have h_ub : ∀ b ∈ T \ S, p b ≤ p m := by
        intro b hb
        exact htop m (Finset.mem_sdiff.mp hm_in).1 b (Finset.mem_sdiff.mp hb).2
      have h1 : ∑ b ∈ T \ S, p b ≤ (T \ S).card • p m := Finset.sum_le_card_nsmul _ _ _ h_ub
      have h2 : (S \ T).card • p m ≤ ∑ a ∈ S \ T, p a := Finset.card_nsmul_le_sum _ _ _ hm_min
      rw [hcard_diff] at h2
      exact le_trans h1 h2
    · rw [Finset.not_nonempty_iff_eq_empty] at hne
      have hSe : S \ T = ∅ := Finset.card_eq_zero.mp (by rw [hcard_diff, hne]; simp)
      simp [hne, hSe]
  linarith

end STCQuant.FP8ExactEmbed
