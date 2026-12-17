import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-! # Chunked and parallel transition decompositions: exact depth and carry tradeoffs

## Exact objects and metrics

Fix a finite additive state group `Q` of size `2 ^ ν`, an input alphabet of
group elements `Q` (so a step is `s |-> s + a`), and a chain length `T`. A
chunk plan partitions the `T` transitions into `C` chunks with lengths
`chunkLen j` for `j : Fin C`, satisfying `sum_j chunkLen j = T`.

* The **sequential baseline** has critical-path depth `T` and stores no
  interior boundary states.
* A **parallel chunk evaluation** of critical-path depth `D` assigns each
  chunk length at most `D`, so `T <= C * D` by `chunk_depth_lower_bound`.
* A **boundary carry** at each of the `C - 1` interior chunk boundaries maps
  the exact boundary state to a `width j`-bit code. A carry is **exact** when
  there is a suffix evaluator `run j : Fin (2 ^ width j) -> List Q -> Q`
  reproducing the exact final additive state for every boundary state `s` and
  every suffix input list: `run j (carry j s) xs = xs.foldl (fun t a => t + a) s`.
  `boundary_carry_injective_of_exact` shows any such suffix-exact carry must
  be injective on `Q`. Then `boundary_bits_ge_log_state` gives `ν <= width j`
  for every interior boundary, and `boundary_carry_total_bits_ge` gives the
  total carry lower bound `(C - 1) * ν <= sum_j width j`. `chunk_carry_tradeoff`
  combines this with the depth bound `T <= C * D`.

For the algebraic decomposition, fix vector spaces `V` and `W` over `ZMod 2`
and linear maps `L : V -> V` and `B : W -> V`. The affine transition is
`affineStep L B s a = L s + B a`. `affineRollout L B xs s` is the exact state
after input list `xs`. The online/step object for a chunk `xs` is the affine map
`chunkAffine L B xs = (affineLin L xs, affineOff L B xs)` acting as
`s |-> affineLin L xs s + affineOff L B xs`.

* `affineRollout_append`: sequential rollout over `xs ++ ys` is the exact
  composition of the two rollouts.
* `affineRollout_eq_lin_add_off` and `chunkAffine_apply`: each chunk's affine
  map is exact for every incoming state, and `affineOff L B xs =
  affineRollout L B xs 0` is the local input contribution, computable from the
  chunk alone without the incoming boundary state.
* `affineEnd_comp_assoc` and `composeChunks_apply`: composing chunk affine
  maps is associative, and composing the `C` local chunk maps yields exactly
  the sequential rollout over the flattened chunk sequence. Thus chunk offsets
  can be combined without interior boundary states for the final state, at the
  cost of `C` local state-width offsets and `C - 1` associative compositions,
  while exact intermediate boundary states still incur the `C - 1` boundary
  carry lower bound above for general suffix recovery.

No wall-clock claim is made beyond these exact counts and algebraic identities. -/

namespace STCQuant.ChunkParallelBreakthrough

open scoped BigOperators

/-! ## Critical-path depth and boundary carry lower bounds -/

/-- Two natural exponents satisfy `a <= b` whenever `2 ^ a <= 2 ^ b`. -/
private lemma le_of_pow_two_le_pow_two {a b : ℕ} (h : 2 ^ a ≤ 2 ^ b) : a ≤ b := by
  by_contra hle
  have hlt : b < a := not_le.mp hle
  have hpow := Nat.pow_lt_pow_right (by norm_num : 1 < 2) hlt
  omega

/-- **Chunk-depth lower bound**: `C` chunks of depth at most `D` can cover at
most `C * D` sequential transitions, so a chain of length `T` split into `C`
chunks of depth at most `D` satisfies `T <= C * D`. -/
theorem chunk_depth_lower_bound {T C D : ℕ} (chunkLen : Fin C -> ℕ)
    (hsum : ∑ j : Fin C, chunkLen j = T)
    (hdepth : ∀ j : Fin C, chunkLen j ≤ D) :
    T ≤ C * D := by
  rw [← hsum]
  calc
    (∑ j : Fin C, chunkLen j) ≤ ∑ j : Fin C, D :=
      Finset.sum_le_sum fun j _ => hdepth j
    _ = C * D := by simp [Finset.sum_const]

/-- **Depth-one corollary**: a chunk plan with every chunk length at most one
must have at least `T` chunks. -/
theorem depth_one_requires_at_least_T_chunks {T C : ℕ}
    (chunkLen : Fin C -> ℕ) (hsum : ∑ j : Fin C, chunkLen j = T)
    (hdepth : ∀ j : Fin C, chunkLen j ≤ 1) :
    T ≤ C := by
  simpa using chunk_depth_lower_bound chunkLen hsum hdepth

/-- Sequential `foldl` of an additive transition on a list. -/
private lemma foldl_add_eq {Q : Type*} [AddCommGroup Q]
    (xs : List Q) (s : Q) :
    xs.foldl (fun t a => t + a) s = s + xs.sum := by
  induction xs generalizing s with
  | nil => simp
  | cons a xs ih =>
    simp only [List.foldl_cons, List.sum_cons]
    rw [ih (s + a)]
    abel

/-- **Boundary carry injectivity from exact suffix recovery**: if a compressed
boundary carry plus a suffix evaluator reproduces the exact additive final
state for every boundary state `s` and every suffix input list, then the carry
must be injective on the boundary-state group. -/
theorem boundary_carry_injective_of_exact {Q Carry : Type*} [AddCommGroup Q]
    (carry : Q -> Carry) (run : Carry -> List Q -> Q)
    (hexact : ∀ (s : Q) (xs : List Q),
      run (carry s) xs = xs.foldl (fun t a => t + a) s) :
    Function.Injective carry := by
  intro s1 s2 hcarry
  obtain ⟨xs⟩ : ∃ xs : List Q, xs = [] := ⟨[], rfl⟩
  have h1 := hexact s1 xs
  have h2 := hexact s2 xs
  rw [hcarry] at h1
  have heq : xs.foldl (fun t a => t + a) s1 =
      xs.foldl (fun t a => t + a) s2 := h1.symm.trans h2
  rw [foldl_add_eq, foldl_add_eq] at heq
  exact add_right_cancel heq

/-- **Per-boundary bit lower bound**: an injective carry from a state group of
size `2 ^ ν` into `Fin (2 ^ b)` requires `ν <= b`. -/
theorem boundary_bits_ge_log_state {Q : Type*} [Fintype Q] {ν b : ℕ}
    (hcard : Fintype.card Q = 2 ^ ν)
    (carry : Q -> Fin (2 ^ b)) (hcarry : Function.Injective carry) :
    ν ≤ b := by
  have hle : Fintype.card Q ≤ Fintype.card (Fin (2 ^ b)) :=
    Fintype.card_le_of_injective carry hcarry
  rw [hcard, Fintype.card_fin] at hle
  exact le_of_pow_two_le_pow_two hle

/-- **Total boundary carry lower bound**: if every one of the `C - 1` interior
boundary carries requires at least `ν` bits, their total width is at least
`(C - 1) * ν`. -/
theorem boundary_carry_total_bits_ge {ν C : ℕ}
    (width : Fin (C - 1) -> ℕ)
    (hwidth : ∀ j : Fin (C - 1), ν ≤ width j) :
    (C - 1) * ν ≤ ∑ j : Fin (C - 1), width j := by
  calc
    (C - 1) * ν = ∑ _j : Fin (C - 1), ν := by
      simp [Finset.sum_const, Nat.mul_comm]
    _ ≤ ∑ j : Fin (C - 1), width j :=
      Finset.sum_le_sum fun j _ => hwidth j

/-- **Combined chunk depth and boundary carry tradeoff**: for `C` chunks of
depth at most `D` totaling `T` additive transitions, the critical path satisfies
`T <= C * D`, while suffix-exact carries at all `C - 1` interior boundaries
satisfy `(C - 1) * ν <= sum_j width j`. -/
theorem chunk_carry_tradeoff {Q : Type*} [AddCommGroup Q] [Fintype Q]
    {T ν C D : ℕ} (hcard : Fintype.card Q = 2 ^ ν)
    (chunkLen : Fin C -> ℕ) (hsum : ∑ j : Fin C, chunkLen j = T)
    (hdepth : ∀ j : Fin C, chunkLen j ≤ D)
    (width : Fin (C - 1) -> ℕ)
    (carry : ∀ j : Fin (C - 1), Q -> Fin (2 ^ width j))
    (run : ∀ j : Fin (C - 1), Fin (2 ^ width j) -> List Q -> Q)
    (hexact : ∀ (j : Fin (C - 1)) (s : Q) (xs : List Q),
      run j (carry j s) xs = xs.foldl (fun t a => t + a) s) :
    (C - 1) * ν ≤ ∑ j : Fin (C - 1), width j ∧ T ≤ C * D := by
  have hinj : ∀ j : Fin (C - 1), Function.Injective (carry j) :=
    fun j => boundary_carry_injective_of_exact (carry j) (run j) (hexact j)
  have hbits : ∀ j : Fin (C - 1), ν ≤ width j :=
    fun j => boundary_bits_ge_log_state hcard (carry j) (hinj j)
  have hcarry : (C - 1) * ν ≤ ∑ j : Fin (C - 1), width j :=
    boundary_carry_total_bits_ge width hbits
  have hdepth' : T ≤ C * D := chunk_depth_lower_bound chunkLen hsum hdepth
  exact ⟨hcarry, hdepth'⟩

/-! ## GF(2)-affine chunk decomposition and associative composition -/

section Affine

variable {V W : Type*}
  [AddCommGroup V] [Module (ZMod 2) V]
  [AddCommGroup W] [Module (ZMod 2) W]

/-- Exact affine rollout over an input list under transition
`step s a = L s + B a`. -/
def affineRollout (L : V →ₗ[ZMod 2] V) (B : W →ₗ[ZMod 2] V) :
    List W → V → V
  | [], s => s
  | a :: xs, s => affineRollout L B xs (L s + B a)

/-- Linear part of the rolled-out affine map for an input list. -/
def affineLin (L : V →ₗ[ZMod 2] V) : List W → (V →ₗ[ZMod 2] V)
  | [] => LinearMap.id
  | _ :: xs => (affineLin L xs).comp L

/-- Input-only offset of the rolled-out affine map for an input list. -/
def affineOff (L : V →ₗ[ZMod 2] V) (B : W →ₗ[ZMod 2] V) : List W → V
  | [] => 0
  | a :: xs => affineOff L B xs + affineLin L xs (B a)

/-- **Exact affine decomposition**: the rollout from any starting state splits
into its linear map applied to the starting state plus the input-only offset. -/
theorem affineRollout_eq_lin_add_off (L : V →ₗ[ZMod 2] V) (B : W →ₗ[ZMod 2] V)
    (xs : List W) (s : V) :
    affineRollout L B xs s = affineLin L xs s + affineOff L B xs := by
  induction xs generalizing s with
  | nil => simp [affineRollout, affineLin, affineOff]
  | cons a xs ih =>
    simp only [affineRollout, affineLin, affineOff, LinearMap.comp_apply]
    rw [ih (L s + B a)]
    simp only [map_add]
    abel

/-- **Exact sequential composition of chunk rollouts**: rollout over a
concatenation of two input lists is rollout of the second list applied to the
rollout of the first list. -/
theorem affineRollout_append (L : V →ₗ[ZMod 2] V) (B : W →ₗ[ZMod 2] V)
    (xs ys : List W) (s : V) :
    affineRollout L B (xs ++ ys) s =
      affineRollout L B ys (affineRollout L B xs s) := by
  induction xs generalizing s with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.cons_append, affineRollout]
    exact ih (L s + B a)

/-- Affine endomorphism of `V` over `ZMod 2`, represented as a linear map and
an additive offset. -/
structure AffineEnd (V : Type*) [AddCommGroup V] [Module (ZMod 2) V] where
  lin : V →ₗ[ZMod 2] V
  off : V

namespace AffineEnd

/-- Identity affine endomorphism. -/
def id : AffineEnd V :=
  { lin := LinearMap.id, off := 0 }

/-- Apply an affine endomorphism to a state. -/
def apply (f : AffineEnd V) (s : V) : V :=
  f.lin s + f.off

/-- Composition of affine endomorphisms: apply `f` then `g`. -/
def comp (g f : AffineEnd V) : AffineEnd V :=
  { lin := g.lin.comp f.lin, off := g.lin f.off + g.off }

end AffineEnd

/-- Extensionality for affine endomorphisms. -/
theorem affineEnd_ext {f g : AffineEnd V}
    (hlin : f.lin = g.lin) (hoff : f.off = g.off) : f = g := by
  cases f
  cases g
  simp_all

/-- **Exact affine composition action**. -/
theorem affineEnd_comp_apply (g f : AffineEnd V) (s : V) :
    (AffineEnd.comp g f).apply s = g.apply (f.apply s) := by
  unfold AffineEnd.comp AffineEnd.apply
  simp only [LinearMap.comp_apply]
  rw [map_add]
  abel

/-- **Associativity of affine composition**: chunk composition can be
reparenthesized for a parallel associative scan without changing the map. -/
theorem affineEnd_comp_assoc (h g f : AffineEnd V) :
    AffineEnd.comp (AffineEnd.comp h g) f = AffineEnd.comp h (AffineEnd.comp g f) := by
  apply affineEnd_ext
  · ext x
    simp [AffineEnd.comp, LinearMap.comp_assoc]
  · simp only [AffineEnd.comp, LinearMap.comp_apply, map_add]
    abel

/-- Exact affine endomorphism induced by one chunk of inputs. -/
def chunkAffine (L : V →ₗ[ZMod 2] V) (B : W →ₗ[ZMod 2] V) (xs : List W) :
    AffineEnd V :=
  { lin := affineLin L xs, off := affineOff L B xs }

/-- **Chunk affine map is exact for every incoming state**. -/
theorem chunkAffine_apply (L : V →ₗ[ZMod 2] V) (B : W →ₗ[ZMod 2] V)
    (xs : List W) (s : V) :
    (AffineEnd.apply (chunkAffine L B xs) s) = affineRollout L B xs s := by
  unfold chunkAffine AffineEnd.apply
  rw [affineRollout_eq_lin_add_off L B xs s]

/-- The input-only offset of a chunk is its rollout from the zero state, hence
requires no incoming boundary state. -/
theorem chunkAffine_off_eq_rollout_zero (L : V →ₗ[ZMod 2] V) (B : W →ₗ[ZMod 2] V)
    (xs : List W) :
    affineOff L B xs = affineRollout L B xs 0 := by
  rw [affineRollout_eq_lin_add_off L B xs 0]
  simp

/-- Compose the local affine maps of a list of chunks in sequential order. -/
def composeChunks (L : V →ₗ[ZMod 2] V) (B : W →ₗ[ZMod 2] V) :
    List (List W) → AffineEnd V
  | [] => AffineEnd.id
  | chunk :: rest =>
    AffineEnd.comp (composeChunks L B rest) (chunkAffine L B chunk)

/-- **Exact chunked affine composition**: composing the independently formed
local chunk affine maps gives exactly the sequential affine rollout over the
flattened chunk sequence. -/
theorem composeChunks_apply (L : V →ₗ[ZMod 2] V) (B : W →ₗ[ZMod 2] V)
    (chunks : List (List W)) (s : V) :
    (AffineEnd.apply (composeChunks L B chunks) s) =
      affineRollout L B chunks.flatten s := by
  induction chunks generalizing s with
  | nil => simp [composeChunks, AffineEnd.id, AffineEnd.apply, affineRollout]
  | cons chunk rest ih =>
    simp only [composeChunks, List.flatten_cons]
    rw [affineEnd_comp_apply, chunkAffine_apply, ih]
    exact (affineRollout_append L B chunk rest.flatten s).symm

end Affine

end STCQuant.ChunkParallelBreakthrough
