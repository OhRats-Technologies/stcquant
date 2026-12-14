import STCQuant.PredictiveState

/-!
Worst-case response memory. A probe may pair a future query with an output
coordinate, or a continuation with a readout. Only histories must be finite
for the packing sandwich. Centers need not themselves be realizable caches.
-/
namespace STCQuant.AttentionMemory

open Finset
noncomputable section
open scoped Classical

variable {X Q Z : Type*} {F : X → Q → ℝ} {ε : ℝ}

def Covers (F : X → Q → ℝ) (ε : ℝ) (n : ℕ) : Prop :=
  ∃ c : Fin n → Q → ℝ, ∀ x, ∃ i, ∀ q, |F x q - c i q| ≤ ε

def Fits (F : X → Q → ℝ) (ε : ℝ) (b : ℕ) : Prop :=
  ∃ (e : X → Fin (2^b)) (d : Fin (2^b) → Q → ℝ), ∀ x q, |F x q - d (e x) q| ≤ ε

def Separated (F : X → Q → ℝ) (δ : ℝ) (T : Finset X) : Prop :=
  (T : Set X).Pairwise (fun x y => ∃ q, δ < |F x q - F y q|)

theorem cover_of_labels [Fintype Z] (e : X → Z) (d : Z → Q → ℝ)
    (h : ∀ x q, |F x q - d (e x) q| ≤ ε) : Covers F ε (Fintype.card Z) := by
  let f := Fintype.equivFin Z
  exact ⟨d ∘ f.symm, fun x => ⟨f (e x), fun q => by simpa using h x q⟩⟩

theorem fits_iff_cover (F : X → Q → ℝ) (ε : ℝ) (b : ℕ) :
    Fits F ε b ↔ Covers F ε (2^b) := by
  constructor
  · rintro ⟨e,d,h⟩
    exact ⟨d, fun x => ⟨e x, h x⟩⟩
  · rintro ⟨d,h⟩
    choose e he using h
    exact ⟨e,d,he⟩

theorem collision (e : X → Z) (d : Z → Q → ℝ) (h : ∀ x q, |F x q - d (e x) q| ≤ ε)
    {x y : X} (he : e x = e y) (q : Q) : |F x q - F y q| ≤ 2*ε := by
  have hx := h x q
  rw [he] at hx
  have hy := h y q
  rw [abs_le] at hx hy ⊢
  constructor <;> linarith

theorem packing_lower {T : Finset X} (ht : Separated F (2*ε) T)
    {n : ℕ} (hc : Covers F ε n) : T.card ≤ n := by
  obtain ⟨d,h⟩ := hc
  choose e he using h
  have hi : Set.InjOn e T := by
    intro x hx y hy hxy
    by_contra ne
    obtain ⟨q,hq⟩ := ht hx hy ne
    exact (collision e d he hxy q).not_gt hq
  simpa [card_image_of_injOn hi] using card_le_univ (T.image e)

section FiniteHistories
variable [Fintype X]

/-- With unrestricted scalar response centers, pairwise compatibility of
each label is sufficient: choose the lower endpoint of the highest interval. -/
theorem fits_iff_compatible (F : X → Q → ℝ) (ε : ℝ) (b : ℕ) :
    Fits F ε b ↔ ∃ e : X → Fin (2^b), ∀ x y, e x = e y →
      ∀ q, |F x q - F y q| ≤ 2*ε := by
  constructor
  · rintro ⟨e,d,h⟩
    exact ⟨e, fun _ _ he => collision e d h he⟩
  · rintro ⟨e,h⟩
    have center (i : Fin (2^b)) (q : Q) :
        ∃ a : ℝ, ∀ x, e x = i → |F x q - a| ≤ ε := by
      let t := univ.filter (fun x => e x = i)
      by_cases ht : t.Nonempty
      · obtain ⟨y,hy,hmax⟩ := exists_max_image t (fun x => F x q) ht
        refine ⟨F y q - ε, fun x hx => ?_⟩
        have lo := (abs_le.mp (h x y (hx.trans (mem_filter.mp hy).2.symm) q)).1
        have up : F x q ≤ F y q := hmax x (mem_filter.mpr ⟨mem_univ _,hx⟩)
        rw [abs_le]
        constructor <;> linarith
      · exact ⟨0, fun x hx => False.elim (ht ⟨x,mem_filter.mpr ⟨mem_univ _,hx⟩⟩)⟩
    choose d hd using center
    exact ⟨e,d,fun x q => hd _ q x rfl⟩

def covering (F : X → Q → ℝ) (ε : ℝ) := sInf {n : ℕ | Covers F ε n}

def packing (F : X → Q → ℝ) (δ : ℝ) :=
  (univ.powerset.filter (Separated F δ)).sup Finset.card

theorem covering_le_iff (hε : 0 ≤ ε) (n : ℕ) : covering F ε ≤ n ↔ Covers F ε n := by
  constructor
  · intro hn
    have existsCover : {j : ℕ | Covers F ε j}.Nonempty :=
      ⟨_, cover_of_labels (F := F) id F (fun x q => by simpa using hε)⟩
    have h : Covers F ε (covering F ε) := Nat.sInf_mem existsCover
    obtain ⟨c,hc⟩ := h
    have hi : Function.Injective (Fin.castLE hn) :=
      fun _ _ hxy => Fin.ext (congrArg (@Fin.val n) hxy)
    refine ⟨Function.extend (Fin.castLE hn) c 0, fun x => ?_⟩
    obtain ⟨i,hi'⟩ := hc x
    exact ⟨Fin.castLE hn i, by rw [hi.extend_apply]; exact hi'⟩
  · exact fun h => Nat.sInf_le (s := {j : ℕ | Covers F ε j}) h

theorem minimum_bits_iff (hε : 0 ≤ ε) (b : ℕ) :
    Fits F ε b ↔ Nat.clog 2 (covering F ε) ≤ b := by
  rw [fits_iff_cover, Nat.clog_le_iff_le_pow (by decide : 1 < 2), covering_le_iff hε]

/-- A largest separated subset is itself an internal cover at its separation
scale. The opposite inequality allows arbitrary external centers. -/
theorem packing_sandwich (F : X → Q → ℝ) (hε : 0 ≤ ε) :
    packing F (2*ε) ≤ covering F ε ∧ covering F ε ≤ packing F ε := by
  constructor
  · refine Finset.sup_le fun t ht => packing_lower (mem_filter.mp ht).2 ?_
    exact (covering_le_iff hε _).mp le_rfl
  · let family := univ.powerset.filter (Separated F ε)
    have hn : family.Nonempty := ⟨∅,by simp [family, Separated]⟩
    obtain ⟨t,ht,hmax⟩ := exists_max_image family Finset.card hn
    have sep := (mem_filter.mp ht).2
    have net (x : X) : ∃ i : ↥t, ∀ q, |F x q - F i q| ≤ ε := by
      by_contra! h
      have hx : x ∉ t := by
        intro hx
        obtain ⟨q,hq⟩ := h ⟨x,hx⟩
        simp [hε.not_gt] at hq
      have ins : Separated F ε (insert x t) := by
        unfold Separated
        rw [coe_insert, Set.pairwise_insert]
        refine ⟨sep,fun y hy _ => ?_⟩
        obtain ⟨q,hq⟩ := h ⟨y,hy⟩
        exact ⟨⟨q,hq⟩,⟨q,by rw [abs_sub_comm]; exact hq⟩⟩
      have hm := hmax (insert x t) (mem_filter.mpr ⟨mem_powerset.mpr (subset_univ _),ins⟩)
      rw [card_insert_of_notMem hx] at hm
      omega
    choose e he using net
    have hc := cover_of_labels (F := F) e (fun i => F i) he
    rw [Fintype.card_coe] at hc
    exact ((covering_le_iff hε _).mpr hc).trans (Finset.le_sup (f := Finset.card) ht)

end FiniteHistories

section Softmax
variable {I : Type*} [Fintype I] [Nonempty I]

def partition (l : I → ℝ) := ∑ i, Real.exp (l i)

def attention (l v : I → ℝ) := (∑ i, Real.exp (l i) * v i) / partition l

theorem partition_pos (l : I → ℝ) : 0 < partition l :=
  sum_pos (fun i _ => Real.exp_pos (l i)) univ_nonempty

theorem attention_unit (l v : I → ℝ) (hv : ∀ i, v i ∈ Set.Icc (0 : ℝ) 1) :
    attention l v ∈ Set.Icc (0 : ℝ) 1 := by
  have hp := partition_pos l
  constructor
  · exact div_nonneg (sum_nonneg fun i _ => mul_nonneg (Real.exp_pos _).le (hv i).1) hp.le
  · rw [attention, div_le_iff₀ hp, one_mul]
    exact sum_le_sum fun i _ => mul_le_of_le_one_right (Real.exp_pos _).le (hv i).2

private lemma odds_bound (l r v : I → ℝ) (hv : ∀ i, v i ∈ Set.Icc (0 : ℝ) 1)
    (δ : ℝ) (hd : ∀ i j, (l i - r i) - (l j - r j) ≤ δ) :
    attention l v * (1 - attention r v) ≤
      Real.exp δ * (attention r v * (1 - attention l v)) := by
  have comp (f : I → ℝ) :
      1 - attention f v = (∑ i, Real.exp (f i) * (1 - v i)) / partition f := by
    simp_rw [mul_sub, mul_one, sum_sub_distrib]
    rw [sub_div, show ∑ i, Real.exp (f i) = partition f from rfl,
      div_self (partition_pos f).ne', attention]
  rw [comp l, comp r, attention, attention, div_mul_div_comm, div_mul_div_comm,
    ← mul_div_assoc, mul_comm (partition r) (partition l)]
  refine div_le_div_of_nonneg_right ?_ (mul_pos (partition_pos l) (partition_pos r)).le
  rw [sum_mul, sum_mul, mul_sum]
  refine sum_le_sum fun i _ => ?_
  rw [mul_sum, mul_sum, mul_sum]
  refine sum_le_sum fun j _ => ?_
  have he := Real.exp_le_exp.mpr
    (show l i + r j ≤ δ + (r i + l j) by linarith [hd i j])
  simp only [Real.exp_add] at he
  have hm := mul_le_mul_of_nonneg_right he (mul_nonneg (hv i).1 (sub_nonneg.mpr (hv j).2))
  linarith only [hm]

private lemma odds_to_distance {a b t c : ℝ} (ha : a ≤ 1) (hb : 0 ≤ b)
    (ht : 0 ≤ t) (ht1 : t < 1) (hc : c * (1-t)^2 ≤ (1+t)^2)
    (ho : a*(1-b) ≤ c * (b*(1-a))) : a-b ≤ t := by
  have h₁ := mul_le_mul_of_nonneg_right ho (sq_nonneg (1-t))
  have h₂ := mul_le_mul_of_nonneg_right hc (mul_nonneg hb (sub_nonneg.mpr ha))
  have h₃ := mul_nonneg ht (sq_nonneg (1-a-b))
  have h₄ : (a-b-t)*(1-t*(a-b)) ≤ 0 := by
    linarith only [h₁,h₂,h₃]
  have hpos : 0 < 1-t*(a-b) := by nlinarith
  by_contra! h
  exact (mul_pos (sub_pos.mpr h) hpos).not_ge h₄

/-- The probe metric is the oscillation of logit differences, invariant under
adding any common offset to either score vector. For δ ≥ 0 one may choose
t = (exp(δ/2)-1)/(exp(δ/2)+1). -/
theorem softmax_oscillation (l r v : I → ℝ) (hv : ∀ i, v i ∈ Set.Icc (0 : ℝ) 1)
    {δ t : ℝ} (ht : 0 ≤ t) (ht1 : t < 1)
    (hc : Real.exp δ * (1-t)^2 ≤ (1+t)^2)
    (hd : ∀ i j, (l i - r i) - (l j - r j) ≤ δ) :
    |attention l v - attention r v| ≤ t := by
  have hl := attention_unit l v hv
  have hr := attention_unit r v hv
  rw [abs_sub_le_iff]
  exact ⟨odds_to_distance hl.2 hr.1 ht ht1 hc (odds_bound l r v hv δ hd),
    odds_to_distance hr.2 hl.1 ht ht1 hc
      (odds_bound r l v hv δ (fun i j => by linarith [hd j i]))⟩

theorem oscillation_radius {δ : ℝ} (hd : 0 ≤ δ) :
    let t := (Real.exp (δ/2)-1)/(Real.exp (δ/2)+1)
    0 ≤ t ∧ t < 1 ∧ Real.exp δ * (1-t)^2 ≤ (1+t)^2 := by
  have he := Real.exp_pos (δ/2)
  have hn := Real.one_le_exp_iff.mpr (show 0 ≤ δ/2 by linarith)
  have hs : Real.exp δ = Real.exp (δ/2)^2 := by
    rw [sq, ← Real.exp_add, show δ/2+δ/2 = δ by ring]
  dsimp
  refine ⟨div_nonneg (by linarith) (by positivity), (div_lt_iff₀ (by positivity)).mpr
    (by linarith), le_of_eq ?_⟩
  rw [hs]
  field_simp
  ring

private lemma grid (L : ℕ) (hL : 0 < L) (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) 1) :
    ∃ i : Fin L, |x - ((i.val : ℝ) + 1/2) / L| ≤ 1 / (2*(L : ℝ)) := by
  have hp : 0 < (L : ℝ) := by exact_mod_cast hL
  let k := ⌊x * L⌋₊
  have h₁ : (k : ℝ) ≤ x*L := Nat.floor_le (mul_nonneg hx.1 hp.le)
  have h₂ : x*L < (k : ℝ)+1 := Nat.lt_floor_add_one _
  have h₃ := mul_le_of_le_one_left hp.le hx.2
  have h₄ : k ≤ L := by exact_mod_cast h₁.trans h₃
  let j := min k (L-1)
  have hlo : (j : ℝ) ≤ x*L := le_trans (by exact_mod_cast min_le_left k (L-1)) h₁
  have hhi : x*L ≤ (j : ℝ)+1 := by
    by_cases hk : k < L
    · rw [show j = k from min_eq_left (by omega)]
      exact h₂.le
    · have hj : j + 1 = L := by unfold j; omega
      exact h₃.trans (by exact_mod_cast hj.ge)
  refine ⟨⟨j, by unfold j; omega⟩, ?_⟩
  change |x - ((j : ℝ) + 1/2) / L| ≤ _
  rw [abs_le]
  constructor <;> field_simp <;> linarith

/-- A finite probe net shared across histories gives a static lookup code.
Its size depends on the probe count and output precision, not the token count. -/
theorem query_net_upper {J : Type*} [Fintype J]
    (l : X → Q → I → ℝ) (v : X → I → ℝ)
    (hv : ∀ x i, v x i ∈ Set.Icc (0 : ℝ) 1)
    (probe : J → Q) (near : Q → J) {δ t : ℝ}
    (ht : 0 ≤ t) (ht1 : t < 1) (hc : Real.exp δ * (1-t)^2 ≤ (1+t)^2)
    (hd : ∀ x q i j, (l x q i - l x (probe (near q)) i) -
      (l x q j - l x (probe (near q)) j) ≤ δ)
    (L : ℕ) (hL : 0 < L) (b : ℕ) (hb : L ^ Fintype.card J ≤ 2^b) :
    Fits (fun x q => attention (l x q) (v x)) (t + 1/(2*(L : ℝ))) b := by
  have bins (x : X) (j : J) := grid L hL _ (attention_unit (l x (probe j)) (v x) (hv x))
  choose code hcode using bins
  have size : Fintype.card (J → Fin L) ≤ Fintype.card (Fin (2^b)) := by
    simpa [Fintype.card_fun] using hb
  obtain ⟨f⟩ := Function.Embedding.nonempty_iff_card_le.mpr size
  let d := fun (c : J → Fin L) (q : Q) => (((c (near q)).val : ℝ) + 1/2) / L
  refine ⟨f ∘ code, Function.extend f d 0, fun x q => ?_⟩
  rw [Function.comp_apply, f.injective.extend_apply]
  exact (abs_sub_le _ (attention (l x (probe (near q))) (v x)) _).trans
    (add_le_add (softmax_oscillation _ _ _ (hv x) ht ht1 hc (hd x q)) (hcode x (near q)))

end Softmax

section Address
/- A key per address. The score matrix is β times the identity, realizable by
coordinate queries and scaled coordinate keys. The history stores n bits. -/
variable {n : ℕ}

def ones (x : Fin n → Fin 2) : ℕ := ∑ i, (x i).val

def addressed (β : ℝ) (x : Fin n → Fin 2) (i : Fin n) : ℝ :=
  attention (fun j => if j = i then β else 0) (fun j => (x j).val)

theorem addressed_formula (β : ℝ) (x : Fin n → Fin 2) (i : Fin n) :
    addressed β x i =
      ((ones x : ℝ) + (Real.exp β - 1) * (x i).val) / (n + (Real.exp β - 1)) := by
  have hw (j : Fin n) : Real.exp (if j = i then β else 0) =
      1 + (if j = i then Real.exp β - 1 else 0) := by
    split <;> simp
  unfold addressed attention partition ones
  simp_rw [hw, add_mul, ite_mul, zero_mul, sum_add_distrib]
  simp

private lemma one_diff (x y : Fin n → Fin 2) (hne : x ≠ y) (hle : ones y ≤ ones x) :
    ∃ i, (x i).val = 1 ∧ (y i).val = 0 := by
  by_contra! h
  have hxy (i : Fin n) : (x i).val ≤ (y i).val := by
    have := h i
    omega
  obtain ⟨j,hj⟩ := Function.ne_iff.mp hne
  have hlt : (x j).val < (y j).val :=
    lt_of_le_of_ne (hxy j) (fun e => hj (Fin.ext e))
  exact (sum_lt_sum (fun i _ => hxy i) ⟨j,mem_univ _,hlt⟩).not_ge hle

def contrast (n : ℕ) (β : ℝ) := (Real.exp β - 1) / (n + (Real.exp β - 1))

private lemma address_gap {β : ℝ} (hβ : 0 ≤ β)
    (x y : Fin n → Fin 2) (hne : x ≠ y) (hle : ones y ≤ ones x) :
    ∃ i, contrast n β ≤ addressed β x i - addressed β y i := by
  obtain ⟨i,hx,hy⟩ := one_diff x y hne hle
  have hb : 0 ≤ Real.exp β - 1 := sub_nonneg.mpr (Real.one_le_exp_iff.mpr hβ)
  refine ⟨i, ?_⟩
  rw [addressed_formula, addressed_formula, hx, hy, ← sub_div]
  unfold contrast
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  push_cast
  linarith [show (ones y : ℝ) ≤ ones x by exact_mod_cast hle]

theorem addressed_packing {β δ : ℝ} (hβ : 0 ≤ β) (hd : δ < contrast n β) :
    Separated (addressed (n := n) β) δ univ := by
  intro x _ y _ hne
  rcases le_total (ones y) (ones x) with h | h
  · obtain ⟨i,hi⟩ := address_gap hβ x y hne h
    exact ⟨i, hd.trans_le (hi.trans (le_abs_self _))⟩
  · obtain ⟨i,hi⟩ := address_gap hβ y x (Ne.symm hne) h
    exact ⟨i, by rw [abs_sub_comm]; exact hd.trans_le (hi.trans (le_abs_self _))⟩

/-- Below half the contrast no deterministic summary saves even one bit. -/
theorem addressed_bits_iff {β : ℝ} (hβ : 0 ≤ β) (hε : 0 ≤ ε)
    (hd : 2*ε < contrast n β) (b : ℕ) :
    Fits (addressed (n := n) β) ε b ↔ n ≤ b := by
  rw [fits_iff_cover]
  constructor
  · intro hc
    have hcard := packing_lower (addressed_packing hβ hd) hc
    simp only [card_univ, Fintype.card_fun, Fintype.card_fin] at hcard
    exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp hcard
  · intro h
    apply (covering_le_iff hε _).mp
    have hc := cover_of_labels (F := addressed (n := n) β) (ε := ε)
      id (addressed β) (fun x q => by simpa using hε)
    apply ((covering_le_iff hε _).mpr hc).trans
    simpa [Fintype.card_fun] using Nat.pow_le_pow_right (by decide : 0 < 2) h

private lemma ones_le (x : Fin n → Fin 2) : ones x ≤ n := by
  simpa [ones] using (sum_le_sum (s := univ) (fun i _ => Nat.le_of_lt_succ (x i).isLt))

private lemma midpoint_error {β : ℝ} (hc : 0 ≤ contrast n β) (x : Fin n → Fin 2) (i : Fin n) :
    |addressed β x i - ((ones x : ℝ) / (n + (Real.exp β - 1)) + contrast n β / 2)| ≤
      contrast n β / 2 := by
  rw [addressed_formula, add_div]
  have he : (x i).val = 0 ∨ (x i).val = 1 := by omega
  unfold contrast at *
  rcases he with h | h <;> rw [h, abs_le] <;>
    simp only [Nat.cast_zero, Nat.cast_one, mul_zero, zero_div, mul_one] <;>
    constructor <;> linarith

/-- At and above half the contrast the count alone suffices, even when the
decoder is asked about a particular address. -/
theorem addressed_count_cover {β : ℝ} (hβ : 0 ≤ β) (hd : contrast n β ≤ 2*ε) :
    Covers (addressed (n := n) β) ε (n+1) := by
  have hb : 0 ≤ Real.exp β - 1 := sub_nonneg.mpr (Real.one_le_exp_iff.mpr hβ)
  have hn : 0 ≤ contrast n β := by unfold contrast; positivity
  exact ⟨fun i _ => (i.val : ℝ) / (n + (Real.exp β - 1)) + contrast n β / 2, fun x =>
    ⟨⟨ones x, Nat.lt_succ_of_le (ones_le x)⟩, fun i => (midpoint_error hn x i).trans (by linarith)⟩⟩

/-- Rounding the common term gives a constant-size cover when there is
slack above the half-contrast threshold. -/
theorem addressed_grid_cover {β : ℝ} (hβ : 0 ≤ β) (L : ℕ) (hL : 0 < L) :
    Covers (addressed (n := n) β) (contrast n β / 2 + 1 / (2*(L : ℝ))) L := by
  have hb : 0 ≤ Real.exp β - 1 := sub_nonneg.mpr (Real.one_le_exp_iff.mpr hβ)
  have hc : 0 ≤ contrast n β := by unfold contrast; positivity
  refine ⟨fun i _ => ((i.val : ℝ) + 1/2) / L, fun x => ?_⟩
  have hn : (ones x : ℝ) ≤ n := by exact_mod_cast ones_le x
  let mid := (ones x : ℝ) / (n + (Real.exp β - 1)) + contrast n β / 2
  have hr : mid ∈ Set.Icc (0 : ℝ) 1 := by
    refine ⟨by unfold mid; positivity, ?_⟩
    have h : (ones x : ℝ) / (n + (Real.exp β - 1)) + contrast n β ≤ 1 := by
      unfold contrast
      rw [← add_div]
      exact div_le_one_of_le₀ (by linarith) (by positivity)
    unfold mid
    linarith
  obtain ⟨j,hj⟩ := grid L hL mid hr
  exact ⟨j, fun i => (abs_sub_le _ mid _).trans (add_le_add (midpoint_error hc x i) hj)⟩

end Address

section Streaming
/- With equal logits the scalar attention output is the average. After n
zeros and k ones it is k/(n+k). A decoder given k for free is at least as
powerful as one iterating a fixed update k times. No external prefix clock. -/

def meanAfter (n k : ℕ) : ℝ := (k : ℝ) / (n+k : ℝ)

theorem uniform_attention_mean {n k : ℕ} (v : Fin (n+k) → Fin 2) (h : ones v = k) :
    attention (fun _ : Fin (n+k) => 0) (fun i => (v i).val) = meanAfter n k := by
  unfold ones at h
  have hc : (∑ i, ((v i).val : ℝ)) = k := by exact_mod_cast h
  simp [attention, partition, meanAfter, hc]

/-- Static mean readout admits a fixed grid at all lengths. -/
theorem static_mean_cover (L : ℕ) (hL : 0 < L) :
    Covers (fun x : ℕ × ℕ => fun _ : Unit => meanAfter x.1 x.2)
      (1 / (2*(L : ℝ))) L := by
  refine ⟨fun i _ => ((i.val : ℝ) + 1/2) / L, fun x => ?_⟩
  have hr : meanAfter x.1 x.2 ∈ Set.Icc (0 : ℝ) 1 := by
    unfold meanAfter
    refine ⟨by positivity, ?_⟩
    by_cases h : (x.2 : ℝ) = 0
    · simp [h]
    · have hp : (0 : ℝ) < x.2 := lt_of_le_of_ne (by positivity) (Ne.symm h)
      rw [div_le_iff₀ (by positivity), one_mul]
      exact le_add_of_nonneg_left (by positivity)
  obtain ⟨i,hi⟩ := grid L hL _ hr
  exact ⟨i,fun _ => hi⟩

private lemma mean_gap {a b c : ℕ} (ha : 0 < a) (hc : 1 < c) (hab : c^2*a ≤ b) :
    ((c : ℝ)-1)/(c+1) ≤ meanAfter a (c*a) - meanAfter b (c*a) := by
  have ha' : (0 : ℝ) < a := by exact_mod_cast ha
  have hc' : (1 : ℝ) < c := by exact_mod_cast hc
  have hab' : (c : ℝ)^2*a ≤ b := by exact_mod_cast hab
  have he : meanAfter a (c*a) = (c : ℝ)/(c+1) := by
    unfold meanAfter
    push_cast
    field_simp
    ring
  have hb : meanAfter b (c*a) ≤ 1/((c : ℝ)+1) := by
    unfold meanAfter
    push_cast
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    linarith
  rw [he, sub_div]
  linarith

/-- Even a single uniform-attention query needs unbounded state if it must
remain accurate under every future append. Histories of geometrically
different lengths are distinguishable by a common suffix of ones. -/
theorem no_fixed_streaming_mean (hε : ε < 1/2) (b : ℕ) :
    ¬ Fits meanAfter ε b := by
  obtain ⟨c,hc⟩ := exists_nat_gt (max 1 ((1+2*ε)/(1-2*ε)))
  have hc1 : (1 : ℝ) < c := (max_lt_iff.mp hc).1
  have hc' : 1 < c := by exact_mod_cast hc1
  have ht : 2*ε < ((c : ℝ)-1)/(c+1) := by
    have hm := (max_lt_iff.mp hc).2
    rw [div_lt_iff₀ (by linarith)] at hm
    rw [lt_div_iff₀ (by positivity)]
    linarith
  rintro ⟨e,d,h⟩
  let f := fun i : ℕ => (c^2)^i
  have ne (i j : ℕ) (hij : i < j) : e (f i) ≠ e (f j) := by
    intro eq
    have hp : 0 < c := by omega
    have hstep : c^2*f i ≤ f j := by
      unfold f
      rw [← pow_succ']
      exact Nat.pow_le_pow_right (by positivity) hij
    have hg := mean_gap (a := f i) (by unfold f; positivity) hc' hstep
    exact (collision e d h eq (c*f i)).not_gt (ht.trans_le (hg.trans (le_abs_self _)))
  have hi : Function.Injective (e ∘ f) := by
    intro i j he
    exact le_antisymm (le_of_not_gt fun hji => ne j i hji he.symm)
      (le_of_not_gt fun hij => ne i j hij he)
  let _ := Finite.of_injective _ hi
  exact not_finite ℕ

/-- In particular no deterministic b-bit updater and readout achieve the
uniform guarantee, even restricted to zeros followed by ones. -/
theorem no_fixed_online_mean (hε : ε < 1/2) (b : ℕ)
    (init : Fin (2^b)) (update : Fin (2^b) → Bool → Fin (2^b)) (read : Fin (2^b) → ℝ) :
    ∃ n k : ℕ, ε < |meanAfter n k -
      read (((List.replicate n false) ++ (List.replicate k true)).foldl update init)| := by
  by_contra! h
  apply no_fixed_streaming_mean hε b
  refine ⟨fun n => (List.replicate n false).foldl update init,
    fun state k => read ((List.replicate k true).foldl update state), ?_⟩
  intro n k
  simpa only [List.foldl_append] using h n k

end Streaming

end
end STCQuant.AttentionMemory
