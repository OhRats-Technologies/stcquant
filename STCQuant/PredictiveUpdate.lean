import STCQuant.AttentionMemory
import STCQuant.AutoregressiveBound
import STCQuant.EnergyFlowMorphisms

/-! Deterministic summaries under repeated inputs. Abstract cells may overlap:
the same true state can be reached with different stored codes. -/
namespace STCQuant.PredictiveUpdate

open STCQuant.AttentionMemory

variable {X A Q Z : Type*} {ε : ℝ}

def Tracks (step : X → A → X) (read : X → Q → ℝ) (ε : ℝ) (Z : Type*) : Prop :=
  ∃ (encode : X → Z) (update : Z → A → Z) (decode : Z → Q → ℝ),
    ∀ x (w : List A) q,
      |read (w.foldl step x) q - decode (w.foldl update (encode x)) q| ≤ ε

def StableCover (step : X → A → X) (read : X → Q → ℝ) (ε : ℝ) (Z : Type*) : Prop :=
  ∃ (cell : Z → X → Prop) (update : Z → A → Z),
    (∀ x, ∃ z, cell z x) ∧
    (∀ z x a, cell z x → cell (update z a) (step x a)) ∧
    ∀ z x y, cell z x → cell z y → ∀ q, |read x q - read y q| ≤ 2*ε

/-- An exact feasibility criterion, without requiring the stored code to be
a function of the current true state after initialization. -/
theorem tracks_iff_stable_cover (step : X → A → X) (read : X → Q → ℝ) :
    Tracks step read ε Z ↔ StableCover step read ε Z := by
  constructor
  · rintro ⟨e,u,d,h⟩
    let cell := fun z x => ∃ (y : X) (w : List A), w.foldl step y = x ∧ w.foldl u (e y) = z
    refine ⟨cell,u,fun x => ⟨e x,x,[],rfl,rfl⟩,?_,?_⟩
    · rintro z x a ⟨y,w,rfl,rfl⟩
      exact ⟨y,w ++ [a],by simp,by simp⟩
    · rintro z x y ⟨i,v,rfl,hi⟩ ⟨j,w,rfl,hj⟩ q
      have h₁ := h i v q
      have h₂ := h j w q
      rw [hi,abs_le] at h₁
      rw [hj,abs_le] at h₂
      rw [abs_le]
      constructor <;> linarith
  · rintro ⟨cell,u,cover,closed,diam⟩
    choose e he using cover
    let values := fun z q => {r : ℝ | ∃ x, cell z x ∧ read x q = r}
    refine ⟨e,u,fun z q => sSup (values z q) - ε,fun x w q => ?_⟩
    have run (y : X) (z : Z) (hy : cell z y) : cell (w.foldl u z) (w.foldl step y) := by
      induction w generalizing y z with
      | nil => exact hy
      | cons a w ih => exact ih _ _ (closed z y a hy)
    have inCell := run x (e x) (he x)
    have mem : read (w.foldl step x) q ∈ values (w.foldl u (e x)) q := ⟨_,inCell,rfl⟩
    have ub : read (w.foldl step x) q + 2*ε ∈ upperBounds (values (w.foldl u (e x)) q) := by
      rintro _ ⟨y,hy,rfl⟩
      linarith [(abs_le.mp (diam _ _ _ hy inCell q)).2]
    have low := le_csSup ⟨_,ub⟩ mem
    have high := csSup_le ⟨_,mem⟩ ub
    rw [abs_le]
    constructor <;> linarith

/-- A common continuation can witness a compulsory split even between states
that give identical answers today. -/
theorem continuation_lower {step : X → A → X} {read : X → Q → ℝ} {b : ℕ}
    (h : Tracks step read ε (Fin (2^b))) (T : Finset X)
    (sep : (T : Set X).Pairwise fun x y => ∃ (w : List A) (q : Q),
      2*ε < |read (w.foldl step x) q - read (w.foldl step y) q|) :
    T.card ≤ 2^b := by
  obtain ⟨e,u,d,ok⟩ := h
  let F := fun x (p : List A × Q) => read (p.1.foldl step x) p.2
  have pack : Separated F (2*ε) T := by
    intro x hx y hy hne
    obtain ⟨w,q,hq⟩ := sep hx hy hne
    exact ⟨(w,q),hq⟩
  exact packing_lower pack ⟨fun z p => d (p.1.foldl u z) p.2,
    fun x => ⟨e x,fun p => ok x p.1 p.2⟩⟩

/-- One current binary observation fits one bit. If an update may expose
any coordinate tomorrow, then even a single future step forces n bits. -/
theorem address_update_lower {n b : ℕ} (i : Fin n) (hε : ε < 1/2)
    (h : Tracks (fun (x : Fin n → Fin 2) (a : Fin n) _ => x a)
      (fun x (_ : Unit) => ((x i).val : ℝ)) ε (Fin (2^b))) : n ≤ b := by
  apply (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
  suffices (Finset.univ : Finset (Fin n → Fin 2)).card ≤ 2^b by
    simpa [Fintype.card_fun] using this
  apply continuation_lower h
  intro x _ y _ ne
  obtain ⟨j,hj⟩ := Function.ne_iff.mp ne
  refine ⟨[j],(),?_⟩
  change 2*ε < |((x j).val : ℝ) - (y j).val|
  have hn : (x j).val ≠ (y j).val := fun he => hj (Fin.ext he)
  rcases lt_or_gt_of_ne hn with hl | hl
  · have ht : ((x j).val : ℝ)+1 ≤ (y j).val := by exact_mod_cast hl
    linarith [neg_le_abs (((x j).val : ℝ) - (y j).val)]
  · have ht : ((y j).val : ℝ)+1 ≤ (x j).val := by exact_mod_cast hl
    linarith [le_abs_self (((x j).val : ℝ) - (y j).val)]

section Drift
variable [PseudoMetricSpace X]

/-- Nonuniform composition: the gain and fresh error may depend on the input.
The local defect is tested only at decoded representatives. -/
theorem rollout_bound (step : X → A → X) (u : Z → A → Z) (d : Z → X) (g η : A → ℝ)
    (hg : ∀ a, 0 ≤ g a)
    (lipschitz : ∀ x y a, dist (step x a) (step y a) ≤ g a * dist x y)
    (defect : ∀ z a, dist (step (d z) a) (d (u z a)) ≤ η a)
    (x : X) (z : Z) (E : ℝ) (initial : dist x (d z) ≤ E) (w : List A) :
    dist (w.foldl step x) (d (w.foldl u z)) ≤ w.foldl (fun r a => g a*r + η a) E := by
  induction w generalizing x z E with
  | nil => exact initial
  | cons a w ih =>
    apply ih (step x a) (u z a) (g a*E+η a)
    exact (dist_triangle _ (step (d z) a) _).trans
      (add_le_add ((lipschitz x (d z) a).trans (mul_le_mul_of_nonneg_left initial (hg a)))
        (defect z a))

/-- A single net and a one-step inequality certify all horizons. -/
theorem net_tracks (step : X → A → X) (read : X → Q → ℝ) (e : X → Z) (d : Z → X)
    (g η E L : ℝ) (hg : 0 ≤ g) (hL : 0 ≤ L) (init : η ≤ E) (budget : g*E+η ≤ E)
    (net : ∀ x, dist x (d (e x)) ≤ η)
    (hs : ∀ x y a, dist (step x a) (step y a) ≤ g * dist x y)
    (hr : ∀ x y q, |read x q - read y q| ≤ L * dist x y) :
    Tracks step read (L*E) Z := by
  let u := fun z a => e (step (d z) a)
  refine ⟨e,u,read ∘ d,fun x w q => ?_⟩
  have le := rollout_bound step u d (fun _ => g) (fun _ => η) (fun _ => hg)
    hs (fun z a => net (step (d z) a)) x (e x) E ((net x).trans init) w
  have bound : w.foldl (fun r _ => g*r+η) E ≤ E := by
    clear le
    induction w using List.reverseRecOn with
    | nil => exact le_rfl
    | append_singleton w a ih =>
      rw [List.foldl_append]
      exact (add_le_add (mul_le_mul_of_nonneg_left ih hg) (le_refl η)).trans budget
  exact (hr _ _ q).trans (mul_le_mul_of_nonneg_left (le.trans bound) hL)

end Drift

/-- A logit error interval of radius E around any common shift gives a
conditional KL certificate. E may be supplied by the rollout bound. -/
theorem shifted_logit_kl {N : ℕ} (p Δ : Fin N → ℝ) (c E : ℝ)
    (hp : ∀ i, 0 < p i) (hn : ∑ i, p i = 1) (h : ∀ i, |Δ i - c| ≤ E) :
    let q := fun i => p i * Real.exp (Δ i) / ∑ j, p j * Real.exp (Δ j)
    ∑ i, p i * Real.log (p i / q i) ≤ E^2/2 := by
  have hΔ (i : Fin N) : c-E ≤ Δ i ∧ Δ i ≤ c+E := by
    have := abs_le.mp (h i)
    constructor <;> linarith
  exact (AutoregressiveBound.softmax_kl_exact_identity p Δ hp hn).trans_le
    ((AutoregressiveBound.hoeffding_softmax_kl_bound p Δ hp hn hΔ).trans_eq (by ring))

/-- Optimize the *upper certificate* E²/2 for additive logit error amplitudes
E = sum wᵢ aᵢ 2^(-rᵢ), not the true KL. The half-rate substitution reuses
the separable squared-error frontier. Rates are real and unconstrained. -/
theorem optimal_logit_envelope {ι : Type*} [Fintype ι] (N a : ι → ℝ) (R : ℝ)
    (hn : ∀ i, 0 < N i) (ht : 0 < ∑ i, N i) (ha : ∀ i, 0 < a i) :
    let w := fun i => N i / ∑ j, N j
    let G := ∏ i, (a i) ^ (w i)
    let radius := fun r : ι → ℝ => ∑ i, w i * a i * (4 : ℝ) ^ (-(r i / 2))
    let opt := fun i => R + 2 * (Real.log (a i / G) / Real.log 4)
    (∑ i, w i * opt i) = R ∧ radius opt = G * (4 : ℝ)^(-(R/2)) ∧
      ∀ r, (∑ i, w i * r i) = R → (radius opt)^2/2 ≤ (radius r)^2/2 := by
  intro w G radius opt
  let half := fun i => R/2 + Real.log (a i / G) / Real.log 4
  have he (i : ι) : opt i / 2 = half i := by unfold opt half; ring
  have eq := EnergyFlowMorphisms.global_kl_frontier_attains N a 1 (R/2) hn ht ha
  change (∑ i, w i * half i) = R/2 ∧
    (∑ i, w i * 1 * a i * (4 : ℝ)^(-half i)) = 1 * G * (4 : ℝ)^(-(R/2)) at eq
  simp only [mul_one,one_mul] at eq
  have hr : radius opt = G * (4 : ℝ)^(-(R/2)) := by
    simp only [radius, he]
    exact eq.2
  refine ⟨?_,hr,?_⟩
  · have h := eq.1
    simp_rw [← he, ← mul_div_assoc, ← Finset.sum_div] at h
    linarith
  · intro r h
    have hb : ∑ i, w i * (r i / 2) = R/2 := by
      simp_rw [← mul_div_assoc, ← Finset.sum_div,h]
    have lb := EnergyFlowMorphisms.global_kl_frontier_lower_bound N a (fun i => r i / 2) 1
      (R/2) hn ht ha one_pos hb
    simp only [one_mul,mul_one] at lb
    have hG : 0 < G := Finset.prod_pos fun i _ => Real.rpow_pos_of_pos (ha i) _
    rw [hr]
    exact div_le_div_of_nonneg_right (pow_le_pow_left₀ (by positivity) lb 2) (by norm_num)

section Radix

abbrev UnitState := Set.Icc (0 : ℝ) 1

noncomputable def digit {k : ℕ} (x : UnitState) (a : Fin k) : UnitState :=
  ⟨(x.val + a.val) / k, by
    have ha : (a.val : ℝ) + 1 ≤ k := by exact_mod_cast a.isLt
    have h₀ := x.property.1
    have h₁ := x.property.2
    have hk : (0 : ℝ) < k := by linarith [Nat.cast_nonneg (α := ℝ) a.val]
    exact ⟨div_nonneg (by positivity) hk.le,
      (div_le_iff₀ hk).mpr (by linarith)⟩⟩

def observe (x : UnitState) (_ : Unit) : ℝ := x.val

private lemma grid_upper {M k : ℕ} (hm : 0 < M) (he : 1 ≤ 2*(M : ℝ)*ε) :
    Tracks (@digit k) observe ε (Fin M) := by
  have hm' : (0 : ℝ) < M := by exact_mod_cast hm
  let cell := fun (i : Fin M) (x : UnitState) =>
    (i.val : ℝ) ≤ M*x.val ∧ (M : ℝ)*x.val ≤ i.val + 1
  have valid (i : Fin M) (a : Fin k) : (i.val + M*a.val) / k < M := by
    apply (Nat.div_lt_iff_lt_mul (Nat.zero_le a.val |>.trans_lt a.isLt)).mpr
    have h := Nat.mul_le_mul_left M a.isLt
    rw [Nat.mul_succ] at h
    omega
  let u := fun (i : Fin M) (a : Fin k) =>
    (⟨(i.val + M*a.val) / k,valid i a⟩ : Fin M)
  apply (tracks_iff_stable_cover _ _).mpr
  refine ⟨cell,u,?_,?_,?_⟩
  · intro x
    let t := (M : ℝ)*x.val
    have ht : 0 ≤ t := mul_nonneg hm'.le x.property.1
    have hM : t ≤ M := mul_le_of_le_one_right hm'.le x.property.2
    by_cases h : ⌊t⌋₊ < M
    · exact ⟨⟨_,h⟩,Nat.floor_le ht,(Nat.lt_floor_add_one t).le⟩
    · refine ⟨⟨M-1,by omega⟩,?_,?_⟩
      · exact (show ((M-1 : ℕ) : ℝ) ≤ ⌊t⌋₊ by exact_mod_cast (by omega : M-1 ≤ ⌊t⌋₊)).trans
          (Nat.floor_le ht)
      · exact hM.trans (by change (M : ℝ) ≤ ((M-1 : ℕ) : ℝ)+1; exact_mod_cast (by omega : M ≤ M-1+1))
  · intro i x a hx
    have hk : 0 < k := (Nat.zero_le a.val).trans_lt a.isLt
    have hk' : (0 : ℝ) < k := by exact_mod_cast hk
    have h₁ : ((u i a).val : ℝ)*k ≤ i.val + (M : ℝ)*a.val := by
      exact_mod_cast Nat.div_mul_le_self (i.val + M*a.val) k
    have h₂ : (i.val : ℝ)+M*a.val+1 ≤ ((u i a).val+1 : ℝ)*k := by
      rw [mul_comm _ (k : ℝ)]
      exact_mod_cast Nat.succ_le_of_lt (Nat.lt_mul_div_succ (i.val + M*a.val) hk)
    change _ ≤ (M : ℝ)*((x.val+a.val)/k) ∧ (M : ℝ)*((x.val+a.val)/k) ≤ _
    rw [← mul_div_assoc, le_div_iff₀ hk', div_le_iff₀ hk']
    constructor <;> linarith [hx.1,hx.2]
  · intro i x y hx hy _
    change |x.val - y.val| ≤ 2*ε
    rw [abs_le]
    constructor <;> apply (mul_le_mul_iff_right₀ hm').mp <;> linarith [hx.1,hx.2,hy.1,hy.2]

/-- A radix update has no online penalty. The static minimax radius 1/(2M)
is attained indefinitely using only integer division on M labels. -/
theorem radix_minimax (k M : ℕ) (hm : 0 < M) :
    Tracks (@digit k) observe ε (Fin M) ↔ 1 ≤ 2*(M : ℝ)*ε := by
  refine ⟨?_,fun h => grid_upper hm h⟩
  rintro ⟨e,u,d,h⟩
  have hm' : (0 : ℝ) < M := by exact_mod_cast hm
  let point := fun i : Fin (M+1) =>
    (⟨(i.val : ℝ)/M, div_nonneg (by positivity) hm'.le,
      (div_le_iff₀ hm').mpr (by rw [one_mul]; exact_mod_cast Nat.le_of_lt_succ i.isLt)⟩ : UnitState)
  have gap (i j : Fin (M+1)) (hl : i < j) (he : e (point i) = e (point j)) :
      1 ≤ 2*(M : ℝ)*ε := by
    have hb := collision (F := observe) e d (fun x q => h x [] q) he.symm ()
    change |(j.val : ℝ)/M - (i.val : ℝ)/M| ≤ 2*ε at hb
    rw [← sub_div, abs_le] at hb
    have ht : (i.val : ℝ)+1 ≤ j.val := by exact_mod_cast hl
    linarith [(div_le_iff₀ hm').mp hb.2]
  by_contra hbad
  have hi : Function.Injective (e ∘ point) := by
    intro i j he
    exact le_antisymm (le_of_not_gt fun hji => hbad (gap j i hji he.symm))
      (le_of_not_gt fun hij => hbad (gap i j hij he))
  simpa using Fintype.card_le_of_injective _ hi

end Radix
end STCQuant.PredictiveUpdate
