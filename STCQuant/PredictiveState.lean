import Mathlib

/-!
Finite predictive compression. `s x` is the distinct prediction law of history
`x` (or its complete response function). Work on the positive-probability
support. Rates are in nats. An encoder may be stochastic; it does not see the
realized future. No assumptions about coordinates, Gaussianity or trellises.
-/
namespace STCQuant.PredictiveState

open Finset
noncomputable section

variable {X S Z A B : Type*}

/-- The state is recoverable exactly iff no two histories merged by the code
have different predictions. The decoder need only be defined on used codes. -/
theorem sufficient_iff (s : X → S) (e : X → Z) :
    (∃ d : Set.range e → S, ∀ x, d (Set.rangeFactorization e x) = s x) ↔
    (∀ x y, e x = e y → s x = s y) := by
  constructor
  · rintro ⟨d, hd⟩ x y h
    rw [← hd x, ← hd y]
    exact congrArg d (Subtype.ext h)
  · intro h
    exact ⟨fun z => s z.property.choose, fun x =>
      h _ x (Set.rangeFactorization e x).property.choose_spec⟩

/-- Exact fixed-width feasibility, including achievability. -/
theorem fixed_bits_iff [Fintype S] (s : X → S) (hs : Function.Surjective s) (b : ℕ) :
    (∃ e : X → Fin (2^b), ∀ x y, e x = e y → s x = s y) ↔ Fintype.card S ≤ 2^b := by
  constructor
  · rintro ⟨e, he⟩
    have hi : Function.Injective (e ∘ Function.surjInv hs) := by
      intro a c h
      simpa only [Function.surjInv_eq] using he _ _ h
    simpa using Fintype.card_le_of_injective _ hi
  · intro h
    let f := Fintype.equivFin S
    exact ⟨fun x => Fin.castLE h (f (s x)), fun x y hxy =>
      f.injective (Fin.ext (congrArg (@Fin.val (2^b)) hxy))⟩

/-- A well-defined online update exists precisely for a right congruence. -/
theorem update_iff (s : X → S) (hs : Function.Surjective s) (step : X → A → X) :
    (∃ u : S → A → S, ∀ x a, u (s x) a = s (step x a)) ↔
    (∀ x y, s x = s y → ∀ a, s (step x a) = s (step y a)) := by
  constructor
  · rintro ⟨u, hu⟩ x y h a
    rw [← hu, ← hu, h]
  · intro h
    exact ⟨fun v a => s (step (Function.surjInv hs v) a),
      fun x a => h _ _ (Function.surjInv_eq hs (s x)) a⟩

def response (step : X → A → X) (read : X → B) (x : X) (w : List A) : B :=
  read (w.foldl step x)

/-- Equality of responses after all finite continuations is closed under updates. -/
theorem response_closed (step : X → A → X) (read : X → B) (x y : X)
    (h : response step read x = response step read y) (a : A) :
    response step read (step x a) = response step read (step y a) :=
  funext fun w => congrFun h (a :: w)

/-- Every deterministic machine preserving the readout and update distinguishes
at least the complete response classes, even if one-step readouts coincide. -/
theorem machine_lower_bound (step : X → A → X) (read : X → B) (e : X → Z)
    (u : Z → A → Z) (d : Z → B) (hu : ∀ x a, u (e x) a = e (step x a))
    (hd : ∀ x, d (e x) = read x) (x y : X) (h : e x = e y) :
    response step read x = response step read y := by
  funext w
  induction w generalizing x y with
  | nil => exact (hd x).symm.trans ((congrArg d h).trans (hd y))
  | cons a w ih =>
    exact ih (step x a) (step y a) (by rw [← hu, ← hu, h])

/-- A b-bit state machine exists iff the number of different continuation
profiles fits. No finiteness of the history type or continuation set is needed. -/
theorem online_bits_iff [Nonempty X] (step : X → A → X) (read : X → B)
    [Fintype (Set.range (response step read))] (b : ℕ) :
    (∃ (e : X → Fin (2^b)) (u : Fin (2^b) → A → Fin (2^b)) (d : Fin (2^b) → B),
        (∀ x a, u (e x) a = e (step x a)) ∧ ∀ x, d (e x) = read x) ↔
    Fintype.card (Set.range (response step read)) ≤ 2^b := by
  let s := Set.rangeFactorization (response step read)
  have hs : Function.Surjective s := Set.rangeFactorization_surjective
  constructor
  · rintro ⟨e,u,d,hu,hd⟩
    exact (fixed_bits_iff s hs b).mp ⟨e, fun x y h =>
      Subtype.ext (machine_lower_bound step read e u d hu hd x y h)⟩
  · intro h
    classical
    -- Use one representative for each reachable bit pattern. An arbitrary
    -- default is needed for the readout at unused patterns.
    let f := Fintype.equivFin (Set.range (response step read))
    let code := fun v => Fin.castLE h (f v)
    have hi : Function.Injective code := fun _ _ hv =>
      f.injective (Fin.ext (congrArg (@Fin.val (2^b)) hv))
    let repr := Function.invFun (code ∘ s)
    have same (x : X) : response step read (repr (code (s x))) = response step read x :=
      congrArg Subtype.val (hi (Function.invFun_eq (f := code ∘ s) ⟨x,rfl⟩))
    refine ⟨code ∘ s, fun c a => code (s (step (repr c) a)), fun c => read (repr c), ?_, ?_⟩
    · intro x a
      exact congrArg code (Subtype.ext (response_closed step read _ _ (same x) a))
    · exact fun x => congrFun (same x) []

variable [Fintype X] [Fintype S] [Fintype Z] [DecidableEq S]

def mass (p : X → ℝ) (s : X → S) (v : S) : ℝ :=
  ∑ x with s x = v, p x

def channel (k : X → Z → ℝ) : Prop :=
  (∀ x z, 0 ≤ k x z) ∧ ∀ x, ∑ z, k x z = 1

def pool (p : X → ℝ) (s : X → S) (k : X → Z → ℝ) (v : S) (z : Z) : ℝ :=
  ∑ x with s x = v, (p x / mass p s v) * k x z

def negH (t : ℝ) := t * Real.log t

def information (p : X → ℝ) (k : X → Z → ℝ) : ℝ :=
  ∑ z, ((∑ x, p x * negH (k x z)) - negH (∑ x, p x * k x z))

def risk (p : X → ℝ) (k : X → Z → ℝ) (loss : X → Z → ℝ) : ℝ :=
  ∑ z, ∑ x, p x * k x z * loss x z

variable {p : X → ℝ} {s : X → S} {k : X → Z → ℝ}

omit [Fintype S] in
theorem mass_pos (hp : ∀ x, 0 < p x) (hs : Function.Surjective s) (v : S) :
    0 < mass p s v := by
  obtain ⟨x,hx⟩ := hs v
  exact sum_pos (fun i _ => hp i) ⟨x, mem_filter.mpr ⟨mem_univ _, hx⟩⟩

theorem mass_normalized (p : X → ℝ) (s : X → S) (hp : ∑ x, p x = 1) :
    ∑ v, mass p s v = 1 := (sum_fiberwise univ s p).trans hp

omit [Fintype S] in
theorem pool_channel (hp : ∀ x, 0 < p x) (hs : Function.Surjective s) (hk : channel k) :
    channel (pool p s k) := by
  constructor
  · exact fun v z => sum_nonneg fun x _ =>
      mul_nonneg (div_nonneg (hp x).le (mass_pos hp hs v).le) (hk.1 x z)
  · intro v
    unfold pool
    rw [sum_comm]
    simp_rw [← mul_sum, hk.2, mul_one]
    rw [← sum_div]
    exact div_self (mass_pos hp hs v).ne'

omit [Fintype S] [Fintype Z] in
theorem pooled_joint (hp : ∀ x, 0 < p x) (hs : Function.Surjective s)
    (k : X → Z → ℝ) (v : S) (z : Z) :
    mass p s v * pool p s k v z = ∑ x with s x = v, p x * k x z := by
  unfold pool
  rw [mul_sum]
  exact sum_congr rfl fun x _ => by
    rw [← mul_assoc, mul_div_cancel₀ _ (mass_pos hp hs v).ne']

theorem pooled_risk (hp : ∀ x, 0 < p x) (hs : Function.Surjective s)
    (k : X → Z → ℝ) (loss : S → Z → ℝ) :
    risk (mass p s) (pool p s k) loss = risk p k (fun x => loss (s x)) := by
  unfold risk
  refine sum_congr rfl fun z _ => ?_
  rw [← sum_fiberwise univ s (fun x => p x * k x z * loss (s x) z)]
  refine sum_congr rfl fun v _ => ?_
  rw [pooled_joint hp hs, sum_mul]
  exact sum_congr rfl fun x hx => by rw [(mem_filter.mp hx).2]

/-- Conditional averaging over equal predictive laws cannot increase mutual
information. Jensen is applied within each fiber, including zero channel entries. -/
theorem pooled_information (hp : ∀ x, 0 < p x) (hs : Function.Surjective s)
    (hk : channel k) :
    information (mass p s) (pool p s k) ≤ information p k := by
  unfold information
  refine sum_le_sum fun z _ => ?_
  have hm : ∑ v, mass p s v * pool p s k v z = ∑ x, p x * k x z := by
    simp_rw [pooled_joint hp hs]
    exact sum_fiberwise univ s _
  rw [hm]
  refine sub_le_sub ?_ le_rfl
  rw [← sum_fiberwise univ s (fun x => p x * negH (k x z))]
  refine sum_le_sum fun v _ => ?_
  have h := mass_pos hp hs v
  have hw : ∑ x with s x = v, p x / mass p s v = 1 := by
    rw [← sum_div]
    exact div_self h.ne'
  have hj := Real.convexOn_mul_log.map_sum_le
    (p := fun x => k x z) (fun x _ => div_nonneg (hp x).le h.le) hw
    (fun x _ => hk.1 x z)
  simp only [smul_eq_mul] at hj
  refine (mul_le_mul_of_nonneg_left hj h.le).trans_eq ?_
  rw [mul_sum]
  exact sum_congr rfl fun x _ => by
    rw [← mul_assoc, mul_div_cancel₀ _ h.ne']
    rfl

theorem sum_by_state (p : X → ℝ) (s : X → S) (f : S → ℝ) :
    ∑ x, p x * f (s x) = ∑ v, mass p s v * f v := by
  rw [← sum_fiberwise univ s (fun x => p x * f (s x))]
  refine sum_congr rfl fun v _ => ?_
  unfold mass
  rw [sum_mul]
  exact sum_congr rfl fun x hx => by rw [(mem_filter.mp hx).2]

theorem lift_information (p : X → ℝ) (s : X → S) (q : S → Z → ℝ) :
    information p (q ∘ s) = information (mass p s) q := by
  unfold information
  refine sum_congr rfl fun z _ => ?_
  simp only [Function.comp_apply]
  rw [sum_by_state p s (fun v => negH (q v z)), sum_by_state p s (fun v => q v z)]

def feasible (p : X → ℝ) (loss : X → Z → ℝ) (R D : ℝ) : Prop :=
  ∃ k : X → Z → ℝ, channel k ∧ information p k ≤ R ∧ risk p k loss ≤ D

/-- Equality of the entire feasible rate-distortion regions, for every finite
reproduction alphabet and every distortion depending only on the prediction.
No assertion of attainment at a particular alphabet size is needed. -/
theorem predictive_rate_distortion (hp : ∀ x, 0 < p x) (hs : Function.Surjective s)
    (loss : S → Z → ℝ) (R D : ℝ) :
    feasible p (fun x => loss (s x)) R D ↔ feasible (mass p s) loss R D := by
  constructor
  · rintro ⟨q,hq,hr,hd⟩
    exact ⟨pool p s q, pool_channel hp hs hq, (pooled_information hp hs hq).trans hr,
      (pooled_risk hp hs q loss).trans_le hd⟩
  · rintro ⟨q,hq,hr,hd⟩
    refine ⟨q ∘ s, ⟨fun x => hq.1 (s x), fun x => hq.2 (s x)⟩,
      (lift_information p s q).trans_le hr, ?_⟩
    have he : risk p (q ∘ s) (fun x => loss (s x)) = risk (mass p s) q loss := by
      unfold risk
      refine sum_congr rfl fun z _ => ?_
      simp only [Function.comp_apply, mul_assoc]
      exact sum_by_state p s (fun v => q v z * loss v z)
    exact he.trans_le hd

def entropy (p : X → ℝ) : ℝ := ∑ x, -negH (p x)

omit [DecidableEq S] in
/-- Zero risk for a separating loss forces exact recovery at every possible
channel output on the support, not just for deterministic encoders. -/
theorem zero_risk_recovery {q : S → Z → ℝ} {π : S → ℝ}
    (hp : ∀ v, 0 < π v) (hq : channel q) (d : Z → S) (loss : S → Z → ℝ)
    (hl : ∀ v z, 0 ≤ loss v z) (hsep : ∀ v z, loss v z = 0 → d z = v)
    (hd : risk π q loss ≤ 0) (v : S) (z : Z) (h : q v z ≠ 0) : d z = v := by
  have hn : ∀ i j, 0 ≤ π i * q i j * loss i j :=
    fun i j => mul_nonneg (mul_nonneg (hp i).le (hq.1 i j)) (hl i j)
  have hle : π v * q v z * loss v z ≤ risk π q loss := by
    exact (single_le_sum (f := fun i => π i * q i z * loss i z)
      (fun i _ => hn i z) (mem_univ v)).trans
      (single_le_sum (f := fun j => ∑ i, π i * q i j * loss i j)
        (fun j _ => sum_nonneg fun i _ => hn i j) (mem_univ z))
  exact hsep v z ((mul_eq_zero.mp (le_antisymm (hle.trans hd) (hn v z))).resolve_left
    (mul_ne_zero (hp v).ne' h))

omit [DecidableEq S] in
/-- A channel with decodable input spends exactly the input entropy in mutual
information, even when it randomizes among several labels for the same state. -/
theorem recoverable_information {q : S → Z → ℝ} {π : S → ℝ}
    (hp : ∀ v, 0 < π v) (hq : channel q) (d : Z → S)
    (hd : ∀ v z, q v z ≠ 0 → d z = v) :
    information π q = entropy π := by
  have only : ∀ z (f : S → ℝ), (∀ v, q v z = 0 → f v = 0) → ∑ v, f v = f (d z) := by
    intro z f hf
    exact sum_eq_single_of_mem (d z) (mem_univ _) fun v _ hv =>
      hf v (Classical.byContradiction fun h => hv (hd v z h).symm)
  calc
    information π q = ∑ z, ∑ v, -negH (π v) * q v z := by
      unfold information
      refine sum_congr rfl fun z _ => ?_
      rw [only z (fun v => π v * negH (q v z)) (by intro v h; simp [negH,h]),
          only z (fun v => π v * q v z) (by intro v h; simp [h]),
          only z (fun v => -negH (π v) * q v z) (by intro v h; simp [h])]
      by_cases h : q (d z) z = 0
      · simp [h, negH]
      · unfold negH
        rw [Real.log_mul (hp _).ne' h]
        ring
    _ = entropy π := by
      rw [sum_comm]
      simp_rw [← mul_sum, hq.2, mul_one]
      rfl

/-- Sharp threshold at zero distortion, in nats. Every state must have a
zero-loss reproduction, and no such reproduction may denote two states. -/
theorem zero_prediction_rate_iff (hp : ∀ x, 0 < p x) (hs : Function.Surjective s)
    (d : Z → S) (loss : S → Z → ℝ) (hl : ∀ v z, 0 ≤ loss v z)
    (hsep : ∀ v z, loss v z = 0 → d z = v) (ha : ∀ v, ∃ z, loss v z = 0)
    (R : ℝ) : feasible p (fun x => loss (s x)) R 0 ↔ entropy (mass p s) ≤ R := by
  rw [predictive_rate_distortion hp hs loss]
  constructor
  · rintro ⟨q,hq,hr,hd⟩
    rw [recoverable_information (mass_pos hp hs) hq d
      (zero_risk_recovery (mass_pos hp hs) hq d loss hl hsep hd)] at hr
    exact hr
  · intro h
    classical
    choose f hf using ha
    let q : S → Z → ℝ := fun v z => if f v = z then 1 else 0
    have hq : channel q := by
      constructor
      · intro v z
        unfold q
        split <;> norm_num
      · intro v
        simp [q]
    have hd : ∀ v z, q v z ≠ 0 → d z = v := by
      intro v z hv
      by_cases hz : f v = z
      · exact hz ▸ hsep v (f v) (hf v)
      · simp [q,hz] at hv
    refine ⟨q,hq,(recoverable_information (mass_pos hp hs) hq d hd).trans_le h, ?_⟩
    unfold risk
    rw [sum_comm]
    simp [q, mul_ite, ite_mul, hf]

section Future
variable {Y : Type*} [Fintype Y]

/-- Excess expected log loss in nats. The KL statements below assume strictly
positive finite future laws, so no infinite logarithms are required. -/
def regret (f g : Y → ℝ) : ℝ :=
  ∑ y, f y * (Real.log (f y) - Real.log (g y))

theorem regret_separates (f g : Y → ℝ) (hf : ∀ y, 0 < f y) (hg : ∀ y, 0 < g y)
    (nf : ∑ y, f y = 1) (ng : ∑ y, g y = 1) :
    0 ≤ regret f g ∧ (regret f g = 0 ↔ f = g) := by
  let gap := fun y => f y * (Real.log (f y) - Real.log (g y)) - (f y - g y)
  have hsum : ∑ y, gap y = regret f g := by
    simp only [gap, sum_sub_distrib, nf, ng, sub_self, sub_zero, regret]
  have he (y : Y) : gap y =
      f y * ((g y / f y - 1) - Real.log (g y / f y)) := by
    rw [Real.log_div (hg y).ne' (hf y).ne', mul_sub, mul_sub, mul_div_cancel₀ _ (hf y).ne']
    unfold gap
    ring
  have hn (y : Y) : 0 ≤ gap y := by
    rw [he]
    exact mul_nonneg (hf y).le (sub_nonneg.mpr
      (Real.log_le_sub_one_of_pos (div_pos (hg y) (hf y))))
  refine ⟨hsum ▸ sum_nonneg (fun y _ => hn y), ?_⟩
  constructor
  · intro h
    funext y
    have hz := (sum_eq_zero_iff_of_nonneg (fun i _ => hn i)).mp (hsum.trans h) y (mem_univ _)
    by_contra hne
    have hrat : g y / f y ≠ 1 := by
      exact fun eq => hne ((div_eq_one_iff_eq (hf y).ne').mp eq).symm
    rw [he] at hz
    exact (mul_pos (hf y) (sub_pos.mpr
      (Real.log_lt_sub_one_of_pos (div_pos (hg y) (hf y)) hrat))).ne' hz
  · rintro rfl
    simp [regret]

/-- Operational specialization: the future given history x has law law(s x).
The encoder can randomize; its output names a candidate law. Exact predictive
log loss is attainable at rate R precisely when R covers the law entropy. -/
theorem future_log_loss_iff (hp : ∀ x, 0 < p x) (hs : Function.Surjective s)
    (law : S → Y → ℝ) (distinct : Function.Injective law)
    (positive : ∀ v y, 0 < law v y) (normalized : ∀ v, ∑ y, law v y = 1)
    (R : ℝ) :
    feasible p (fun x z => regret (law (s x)) (law z)) R 0 ↔
      entropy (mass p s) ≤ R := by
  have h (v z : S) := regret_separates (law v) (law z) (positive v) (positive z)
    (normalized v) (normalized z)
  exact zero_prediction_rate_iff hp hs id (fun v z => regret (law v) (law z))
    (fun v z => (h v z).1) (fun v z hz => (distinct ((h v z).2.mp hz)).symm)
    (fun v => ⟨v, (h v v).2.mpr rfl⟩) R

end Future

private lemma tangent (a b : ℝ) (ha : 0 ≤ a) (hb : 0 < b) :
    a * (Real.log b + 1) - b ≤ negH a := by
  rcases ha.eq_or_lt with h | h
  · subst a
    simp [negH, hb.le]
  have ht := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos hb h)) h.le
  rw [Real.log_div hb.ne' h.ne', mul_sub a (b / a), mul_div_cancel₀ _ h.ne'] at ht
  unfold negH
  linarith

/-- Finite rate-distortion converse. Any upper bound C on the tilted mass
of one reproduction gives a lower bound, for every nonnegative slope β.
The proof permits unused codewords and arbitrary stochastic encoders. -/
theorem tilted_converse (hp : ∀ x, 0 < p x) (hn : ∑ x, p x = 1)
    (loss : X → Z → ℝ) {β C R D : ℝ} (hb : 0 ≤ β) (hc : 0 < C)
    (ht : ∀ z, ∑ x, p x * Real.exp (-β * loss x z) ≤ C)
    (hf : feasible p loss R D) :
    -Real.log C - β * D ≤ R := by
  obtain ⟨q,hq,hr,hd⟩ := hf
  let m := fun z => ∑ x, p x * q x z
  have norm : ∑ z, m z = 1 := by
    unfold m
    rw [sum_comm]
    simp_rw [← mul_sum, hq.2, mul_one]
    exact hn
  have col (z : Z) :
      m z * (-Real.log C) - β * (∑ x, p x * q x z * loss x z) ≤
      (∑ x, p x * negH (q x z)) - negH (m z) := by
    have nn (x : X) := mul_nonneg (hp x).le (hq.1 x z)
    have hm : 0 ≤ m z := sum_nonneg fun x _ => nn x
    rcases hm.eq_or_lt with hz | hz
    · have zero (x : X) : q x z = 0 :=
        (mul_eq_zero.mp ((sum_eq_zero_iff_of_nonneg (fun i _ => nn i)).mp
          hz.symm x (mem_univ x))).resolve_left (hp x).ne'
      simp [← hz, zero, negH]
    let b := fun x => m z / C * Real.exp (-β * loss x z)
    have small : ∑ x, p x * b x ≤ m z := by
      calc
        _ = m z / C * ∑ x, p x * Real.exp (-β * loss x z) := by
          rw [mul_sum]
          exact sum_congr rfl fun x _ => by unfold b; ring
        _ ≤ m z / C * C := mul_le_mul_of_nonneg_left (ht z) (div_nonneg hm hc.le)
        _ = m z := div_mul_cancel₀ _ hc.ne'
    have lower (x : X) :
        p x * q x z * (Real.log (m z) - Real.log C + 1) -
        β * (p x * q x z * loss x z) - p x * b x ≤ p x * negH (q x z) := by
      have h := mul_le_mul_of_nonneg_left
        (tangent (q x z) (b x) (hq.1 x z) (by unfold b; positivity)) (hp x).le
      have hlog : Real.log (b x) = Real.log (m z) - Real.log C + -β * loss x z := by
        unfold b
        rw [Real.log_mul (div_pos hz hc).ne' (Real.exp_pos _).ne',
          Real.log_div hz.ne' hc.ne', Real.log_exp]
      rw [hlog] at h
      linarith
    have bound := sum_le_sum (s := univ) (fun x _ => lower x)
    rw [sum_sub_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum] at bound
    change m z * _ - _ - _ ≤ _ at bound
    unfold negH
    unfold negH at bound
    linarith
  have all := sum_le_sum (s := univ) (fun z _ => col z)
  rw [sum_sub_distrib, ← sum_mul, norm, one_mul, ← mul_sum] at all
  exact (sub_le_sub le_rfl (mul_le_mul_of_nonneg_left hd hb)).trans (all.trans hr)

end
end STCQuant.PredictiveState
