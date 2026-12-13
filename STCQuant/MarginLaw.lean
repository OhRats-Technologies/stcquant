/-
  OPQ/MarginLaw.lean
  Deterministic top-k block-selection preservation under bounded score perturbation.

  This is the deterministic core behind the Q8 indexer margin question for QSA
  block selection (block = 4 tokens; budget 512 blocks = 2048 cells per query):
  if exact block scores are sorted decreasingly and every block score is
  perturbed by at most `ε` (here: per-row Q8 quantization, whose per-block error
  is bounded by `OPQ.SpectralWaterFilling.idx_q8_score_error_bound`), and if the
  boundary gap between the last selected and first unselected exact score
  exceeds `2 * ε`, then the selected top-k block set is exactly preserved
  (Finset equality, for any tie-breaking permutation that sorts the perturbed
  scores).  The proof is by contradiction from order properties, in the style
  of `idx_q8_preserves_ranking`: a block crossing the boundary in either
  direction would have to beat a block it strictly trails after perturbation.

  The probabilistic size of the boundary gap as `N` grows is NOT formalized
  here; it is derived under an explicit iid score assumption in RESULTS.md
  (and `benchmarks/margin_law.py`), where it is labelled assumption-dependent.
-/
import STCQuant.SpectralWaterFilling

namespace OPQ.MarginLaw

open Finset
open OPQ.SpectralWaterFilling

/-- The set of the first `k` block indices `{0, ..., k-1}` in `Fin M`. -/
def initialSegment {M k : ℕ} (hk : k ≤ M) : Finset (Fin M) :=
  Finset.univ.image (Fin.castLE hk)

lemma mem_initialSegment {M k : ℕ} (hk : k ≤ M) (i : Fin M) :
    i ∈ initialSegment hk ↔ i.val < k := by
  simp only [initialSegment, Finset.mem_image, Finset.mem_univ, true_and]
  exact ⟨fun ⟨j, hj⟩ => hj ▸ j.isLt, fun hi => ⟨⟨i.val, hi⟩, Fin.ext rfl⟩⟩

lemma card_initialSegment {M k : ℕ} (hk : k ≤ M) :
    (initialSegment hk).card = k := by
  simp [initialSegment, Finset.card_image_of_injective _ (Fin.castLE_injective hk)]

/-- The top-`k` set read off from a permutation `τ` that sorts the perturbed
scores decreasingly: the image of the first `k` positions under `τ`. -/
def perturbedTopk {M k : ℕ} (τ : Equiv.Perm (Fin M)) (hk : k ≤ M) : Finset (Fin M) :=
  Finset.univ.image (fun i : Fin k => τ (Fin.castLE hk i))

lemma mem_perturbedTopk {M k : ℕ} (τ : Equiv.Perm (Fin M)) (hk : k ≤ M) (x : Fin M) :
    x ∈ perturbedTopk τ hk ↔ ∃ i : Fin k, τ (Fin.castLE hk i) = x := by
  simp [perturbedTopk]

lemma card_perturbedTopk {M k : ℕ} (τ : Equiv.Perm (Fin M)) (hk : k ≤ M) :
    (perturbedTopk τ hk).card = k := by
  rw [perturbedTopk, Finset.card_image_of_injective _ (fun a b h => Fin.castLE_injective hk (τ.injective h))]
  simp

/-- **Deterministic top-k set preservation under bounded perturbation**:
Given exact scores `s` sorted decreasingly (`Antitone s`) on `Fin M`, perturbed
scores `t` with `|t i - s i| ≤ ε` for every block, and a boundary margin
`s_{k-1} - s_k > 2 * ε` (0-indexed; i.e. the gap between the `k`-th and
`(k+1)`-th largest exact scores), the top-`k` set selected from the perturbed
scores (via any sorting permutation `τ`) equals the exact top-`k` set
`initialSegment`. -/
theorem topk_set_preserved_of_margin {M k : ℕ} (hk0 : 0 < k) (hkM : k < M)
    (s t : Fin M → ℝ) (ε : ℝ)
    (hanti : Antitone s)
    (hδ : ∀ i, |t i - s i| ≤ ε)
    (hmargin : 2 * ε < s ⟨k - 1, by omega⟩ - s ⟨k, by omega⟩)
    (τ : Equiv.Perm (Fin M)) (hτ : Antitone (t ∘ τ)) :
    perturbedTopk τ hkM.le = initialSegment hkM.le := by
  -- Step 1: pairwise preservation across the boundary (the
  -- `idx_q8_preserves_ranking` argument, uniformly over the boundary).
  have hpair : ∀ i ∈ initialSegment hkM.le, ∀ j ∉ initialSegment hkM.le, t j < t i := by
    intro i hi j hj
    have hi' : i.val < k := (mem_initialSegment hkM.le i).mp hi
    have hj' : k ≤ j.val := by
      have h := (mem_initialSegment hkM.le j).not.mp hj
      omega
    have hia : i ≤ ⟨k - 1, by omega⟩ := by
      show i.val ≤ k - 1
      omega
    have hbj : (⟨k, by omega⟩ : Fin M) ≤ j := by
      show k ≤ j.val
      exact hj'
    have hsi : s ⟨k - 1, by omega⟩ ≤ s i := hanti hia
    have hsj : s j ≤ s ⟨k, by omega⟩ := hanti hbj
    have hti := (abs_le.mp (hδ i)).1
    have htj := (abs_le.mp (hδ j)).2
    linarith
  -- Step 2: the perturbed top-k set is separated in the perturbed scores.
  have hBsep : ∀ x ∈ perturbedTopk τ hkM.le, ∀ y ∉ perturbedTopk τ hkM.le, t y ≤ t x := by
    intro x hx y hy
    obtain ⟨a, rfl⟩ := (mem_perturbedTopk τ hkM.le x).mp hx
    have hbnot : τ.symm y ∉ initialSegment hkM.le := by
      intro hbmem
      apply hy
      have hbval : (τ.symm y).val < k := (mem_initialSegment hkM.le _).mp hbmem
      refine (mem_perturbedTopk τ hkM.le y).mpr ⟨⟨(τ.symm y).val, hbval⟩, ?_⟩
      have hcast : Fin.castLE hkM.le ⟨(τ.symm y).val, hbval⟩ = τ.symm y := Fin.ext rfl
      rw [hcast]
      exact Equiv.apply_symm_apply τ y
    have hbval : k ≤ (τ.symm y).val := by
      have h := (mem_initialSegment hkM.le (τ.symm y)).not.mp hbnot
      omega
    have hab : Fin.castLE hkM.le a ≤ τ.symm y := by
      show (Fin.castLE hkM.le a).val ≤ (τ.symm y).val
      have haval : (Fin.castLE hkM.le a).val = a.val := rfl
      rw [haval]
      have hak : a.val < k := a.isLt
      omega
    have hle := hτ hab
    simp only [Function.comp_apply] at hle
    rwa [Equiv.apply_symm_apply] at hle
  -- Step 3: set equality by contradiction. Both sets have card `k`; if they
  -- differed, some block crossed the boundary in each direction, contradicting
  -- Steps 1 and 2 simultaneously.
  by_contra hne
  have hcardA : (initialSegment hkM.le).card = k := card_initialSegment _
  have hcardB : (perturbedTopk τ hkM.le).card = k := card_perturbedTopk τ _
  have hnotsub : ¬ perturbedTopk τ hkM.le ⊆ initialSegment hkM.le := by
    intro hsub
    exact hne (Finset.eq_of_subset_of_card_le hsub (by rw [hcardA, hcardB]))
  obtain ⟨x, hxB, hxA⟩ := Finset.not_subset.mp hnotsub
  have hnotsub2 : ¬ initialSegment hkM.le ⊆ perturbedTopk τ hkM.le := by
    intro hsub
    exact hne (Finset.eq_of_subset_of_card_le hsub (by rw [hcardB, hcardA])).symm
  obtain ⟨y, hyA, hyB⟩ := Finset.not_subset.mp hnotsub2
  have h1 : t y ≤ t x := hBsep x hxB y hyB
  have h2 : t x < t y := hpair y hyA x hxA
  linarith

/-- **Top-512 block preservation** (specialization to the QSA budget of
512 blocks = 2048 cells per query): if the exact gap between the 512th and
513th largest block scores (1-indexed) exceeds `2 * ε` and every block score is
perturbed by at most `ε`, the selected top-512 block set is preserved exactly.
At `N = 1,048,576` tokens, `M = 262,144` blocks; `RESULTS.md` shows the margin
hypothesis fails at this scale under the iid Gaussian score model. -/
theorem topk512_set_preserved {M : ℕ} (hM : 512 < M)
    (s t : Fin M → ℝ) (ε : ℝ)
    (hanti : Antitone s)
    (hδ : ∀ i, |t i - s i| ≤ ε)
    (hmargin : 2 * ε < s ⟨511, by omega⟩ - s ⟨512, by omega⟩)
    (τ : Equiv.Perm (Fin M)) (hτ : Antitone (t ∘ τ)) :
    perturbedTopk τ (le_of_lt hM) = initialSegment (le_of_lt hM) :=
  topk_set_preserved_of_margin (by norm_num) hM s t ε hanti hδ hmargin τ hτ

/-- **Q8 indexer top-512 preservation**: combining the proved per-row Q8 score
error bound `idx_q8_score_error_bound` (with a uniform scale `s` across blocks,
e.g. `s = max_i ‖y i‖_∞ / 127`) with the deterministic margin theorem.  If the
exact 512/513 boundary gap of the indexer block scores exceeds
`2 * (s/2) * ∑_h ∑_d |q h d|`, then Q8-quantized indexer scores select exactly
the same top-512 block set as the exact scores. -/
theorem q8_topk512_preserved {H D M : ℕ} (hM : 512 < M)
    (q : Fin H → Fin D → ℝ) (y yhat : Fin M → Fin D → ℝ) (s : ℝ)
    (herr : ∀ i d, |y i d - yhat i d| ≤ s / 2)
    (hsorted : Antitone (fun i => idxBlockScore q (y i)))
    (hmargin : 2 * ((s / 2) * ∑ h : Fin H, ∑ d : Fin D, |q h d|) <
        idxBlockScore q (y ⟨511, by omega⟩) - idxBlockScore q (y ⟨512, by omega⟩))
    (τ : Equiv.Perm (Fin M))
    (hτ : Antitone ((fun i => idxBlockScore q (yhat i)) ∘ τ)) :
    perturbedTopk τ (le_of_lt hM) = initialSegment (le_of_lt hM) := by
  refine topk512_set_preserved hM (fun i => idxBlockScore q (y i))
    (fun i => idxBlockScore q (yhat i)) ((s / 2) * ∑ h : Fin H, ∑ d : Fin D, |q h d|)
    hsorted ?_ hmargin τ hτ
  intro i
  rw [abs_sub_comm]
  exact idx_q8_score_error_bound q (y i) (yhat i) s (fun d => herr i d)

end OPQ.MarginLaw
