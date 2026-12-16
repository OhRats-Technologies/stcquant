import Mathlib

/-! Parallel rollout of trellis state machines.

A trellis decoder replays `s_{t+1} = f_t s_t` from stored input bits, so every step map
`f_t` is known before decoding starts. Composition is associative, hence any tree-shaped
reduction of the steps (a parallel scan, depth `log n`) returns the sequential state.

For a linear recursion `s_{t+1} = A s_t + u_t` the state splits into a free response and
a forced response, `s_n = A^n s_0 + rollout 0 u`. The STC2 sign trellis is such a recursion
over `GF(2)^4`; `stc2_rollout8_superposition` checks the eight-step table identity
`rollout(s, τ) = rollout(s, 0) xor rollout(0, τ)` used by the repack kernel. -/
namespace STCQuant.ParallelRollout

section General

variable {σ : Type*}

/-- Sequential rollout: apply the steps left to right. -/
def rollout (s : σ) (fs : List (σ → σ)) : σ := fs.foldl (fun x f => f x) s

theorem rollout_append (s : σ) (l₁ l₂ : List (σ → σ)) :
    rollout s (l₁ ++ l₂) = rollout (rollout s l₁) l₂ := by
  simp [rollout, List.foldl_append]

/-- A reduction tree over the steps; leaves in order are the step sequence. -/
inductive Tree (α : Type*)
  | leaf : α → Tree α
  | node : Tree α → Tree α → Tree α

/-- Steps of a tree in left-to-right order. -/
def Tree.toList {α : Type*} : Tree α → List α
  | .leaf a => [a]
  | .node l r => l.toList ++ r.toList

/-- Evaluate a tree by composing subtrees: left subtree first. Each `node` is one
independent combine, so a balanced tree has depth `log n`. -/
def Tree.eval : Tree (σ → σ) → σ → σ
  | .leaf f => f
  | .node l r => r.eval ∘ l.eval

/-- Any reduction tree computes the sequential rollout of its leaves. -/
theorem tree_eval_eq_rollout (t : Tree (σ → σ)) (s : σ) :
    t.eval s = rollout s t.toList := by
  induction t generalizing s with
  | leaf f => simp [Tree.eval, Tree.toList, rollout]
  | node l r ihl ihr =>
    simp only [Tree.eval, Tree.toList, Function.comp, rollout_append]
    rw [ihl, ihr]

end General

section Linear

variable {M : Type*} [AddCommGroup M] (A : AddMonoid.End M)

/-- Linear recursion with additive input: `x ↦ A x + u`. -/
def linRollout (s : M) (us : List M) : M := us.foldl (fun x u => A x + u) s

/-- Superposition: the state is the free response of the initial state plus the forced
response of the inputs from zero. The forced part does not depend on `s`, so it can be
tabulated or scanned independently of the chain. -/
theorem linRollout_superposition (s : M) (us : List M) :
    linRollout A s us = (A ^ us.length) s + linRollout A 0 us := by
  induction us generalizing s with
  | nil => simp [linRollout]
  | cons u us ih =>
    have h1 : linRollout A s (u :: us) = linRollout A (A s + u) us := rfl
    have h2 : linRollout A 0 (u :: us) = linRollout A (A 0 + u) us := rfl
    have hp : (A ^ (us.length + 1)) s = (A ^ us.length) (A s) := by
      rw [pow_succ]; rfl
    rw [h1, h2, ih (A s + u), ih (A 0 + u), map_zero, zero_add, map_add, List.length_cons, hp]
    abel

end Linear

section STC2

/-- One STC2 sign-trellis step on a 4-bit state, as in `stcquant.triton_kernels`. -/
def stc2Step (s : ℕ) (tau : Bool) : ℕ :=
  (s >>> 1) ^^^ (if s % 2 = 1 then 12 else 0) ^^^ (if tau then 7 else 0)

/-- Sign-trellis state after replaying the input bits. -/
def stc2State (s : ℕ) (bits : List Bool) : ℕ := bits.foldl stc2Step s

theorem stc2Step_lt : ∀ s : Fin 16, ∀ b : Bool, stc2Step s b < 16 := by decide

theorem stc2Step_input : ∀ s : Fin 16, ∀ b : Bool,
    stc2Step s b = stc2Step s false ^^^ stc2Step 0 b := by decide

theorem stc2Step_xor : ∀ x y : Fin 16,
    stc2Step ((x : ℕ) ^^^ y) false = stc2Step x false ^^^ stc2Step y false := by decide

theorem xor_lt16 {x y : ℕ} (hx : x < 16) (hy : y < 16) : x ^^^ y < 16 :=
  Nat.xor_lt_two_pow (n := 4) hx hy

theorem stc2State_lt (s : ℕ) (hs : s < 16) (bits : List Bool) : stc2State s bits < 16 := by
  induction bits generalizing s with
  | nil => exact hs
  | cons b bs ih => exact ih _ (stc2Step_lt ⟨s, hs⟩ b)

/-- Free response is linear in the start state. -/
theorem stc2State_free_xor (n : ℕ) (x y : ℕ) (hx : x < 16) (hy : y < 16) :
    stc2State (x ^^^ y) (List.replicate n false) =
      stc2State x (List.replicate n false) ^^^ stc2State y (List.replicate n false) := by
  induction n generalizing x y with
  | zero => rfl
  | succ n ih =>
    have e : ∀ z, stc2State z (List.replicate (n + 1) false) =
        stc2State (stc2Step z false) (List.replicate n false) := fun _ => rfl
    rw [e, e, e, stc2Step_xor ⟨x, hx⟩ ⟨y, hy⟩]
    exact ih _ _ (stc2Step_lt ⟨x, hx⟩ false) (stc2Step_lt ⟨y, hy⟩ false)

/-- Superposition for the STC2 sign trellis, any number of input bits: the state is the
free response of the start state xor the forced response of the bits from state zero.
The repack's `hs`/`ht` tables are the eight-bit case. -/
theorem stc2State_superposition (bits : List Bool) (s : ℕ) (hs : s < 16) :
    stc2State s bits =
      stc2State s (List.replicate bits.length false) ^^^ stc2State 0 bits := by
  induction bits generalizing s with
  | nil => simp [stc2State]
  | cons b bs ih =>
    have hsb := stc2Step_lt ⟨s, hs⟩ b
    have hsf := stc2Step_lt ⟨s, hs⟩ false
    have h0b := stc2Step_lt ⟨0, by norm_num⟩ b
    show stc2State (stc2Step s b) bs =
      stc2State (stc2Step s false) (List.replicate bs.length false) ^^^
        stc2State (stc2Step 0 b) bs
    rw [ih _ hsb, ih _ h0b, stc2Step_input ⟨s, hs⟩ b,
      stc2State_free_xor _ _ _ hsf (by simpa using h0b)]
    simp only at *
    rw [Nat.xor_assoc]

end STC2

end STCQuant.ParallelRollout
