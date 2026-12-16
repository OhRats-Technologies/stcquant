import Mathlib

/-! Controller form of the deployed STC2 feedback trellis.

The decoder trellis is `s' = (s >>> 1) xor 12 y xor 7 tau` with output `y = s & 1` and input
`tau = a xor b` (`stcquant.triton_kernels._stc2_tables`, `patches/stc2_swar_dp4a.cu`). Define
`u_t = parity (s_{t+1} AND 0b1010)` and the window `phi s` of the last four `u` bits
(bit `j` is `u_{t-1-j}`). Then `phi` is a bijection and, with `w = (phi s << 1) | u_t`,
  `tau_t = parity (w AND 0b11001)`  (`u_t xor u_{t-3} xor u_{t-4}`),
  `y_t   = parity (phi s AND 0b0111)` (`u_{t-1} xor u_{t-2} xor u_{t-3}`),
  `phi s' = w AND 15`.
Storing `(a, u)` instead of `(a, b)` is therefore a bijective relabelling of the same code:
`b = a xor tau` and `sign = y xor a` are parities of windows of stored bits. Decoding needs no
tables and no serial chain, and the distortion of every block is unchanged. -/
namespace STCQuant.ControllerForm

/-- Bit parity of a 5-bit pattern. -/
def par (x : ℕ) : Bool := ((x % 2) + (x / 2 % 2) + (x / 4 % 2) + (x / 8 % 2) + (x / 16 % 2)) % 2 = 1

/-- Deployed feedback step. -/
def fbStep (s : ℕ) (tau : Bool) : ℕ :=
  (s >>> 1) ^^^ (if s % 2 = 1 then 12 else 0) ^^^ (if tau then 7 else 0)

/-- Feedback output bit. -/
def fbOut (s : ℕ) : Bool := s % 2 = 1

/-- Internal sequence bit produced by a step. -/
def uBit (s' : ℕ) : Bool := par (s' &&& 10)

/-- Window of the last four internal bits for each state. -/
def phi (s : ℕ) : ℕ := [0, 10, 13, 7, 6, 12, 11, 1, 3, 9, 14, 4, 5, 15, 8, 2].getD s 0

theorem phi_bijective : ∀ x y : Fin 16, phi x = phi y → x = y := by decide

theorem phi_lt : ∀ s : Fin 16, phi s < 16 := by decide

/-- Window after one step: shift in the new internal bit. -/
theorem phi_step : ∀ s : Fin 16, ∀ tau : Bool,
    phi (fbStep s tau) = ((phi s <<< 1) ||| (if uBit (fbStep s tau) then 1 else 0)) &&& 15 := by
  decide

/-- The trellis input is a fixed parity of the five-bit window. -/
theorem tau_window : ∀ s : Fin 16, ∀ tau : Bool,
    tau = par (((phi s <<< 1) ||| (if uBit (fbStep s tau) then 1 else 0)) &&& 25) := by
  decide

/-- The trellis output is a fixed parity of the previous window. -/
theorem out_window : ∀ s : Fin 16, fbOut s = par (phi s &&& 7) := by decide

/-- Every window bit is reachable: for each state, the two inputs give both values of `u`. -/
theorem u_onto : ∀ s : Fin 16, uBit (fbStep s false) ≠ uBit (fbStep s true) := by decide

/-- Feedback rollout over an input list: final state and output bits. -/
def fbRun : ℕ → List Bool → ℕ × List Bool
  | s, [] => (s, [])
  | s, t :: ts => let r := fbRun (fbStep s t) ts; (r.1, fbOut s :: r.2)

/-- Internal bits along a feedback rollout. -/
def uRun : ℕ → List Bool → List Bool
  | _, [] => []
  | s, t :: ts => uBit (fbStep s t) :: uRun (fbStep s t) ts

/-- Feedforward decode from the window and the internal bits: (inputs, outputs). -/
def ffRun : ℕ → List Bool → List Bool × List Bool
  | _, [] => ([], [])
  | w, u :: us =>
    let w5 := (w <<< 1) ||| (if u then 1 else 0)
    let r := ffRun (w5 &&& 15) us
    (par (w5 &&& 25) :: r.1, par (w &&& 7) :: r.2)

/-- Block-level equivalence: replaying the stored internal bits from the start window through
the feedforward parities recovers exactly the feedback trellis inputs and outputs. -/
theorem ff_eq_fb (ts : List Bool) (s : ℕ) (hs : s < 16) :
    ffRun (phi s) (uRun s ts) = (ts, (fbRun s ts).2) := by
  induction ts generalizing s with
  | nil => simp [ffRun, uRun, fbRun]
  | cons t ts ih =>
    have hs' : fbStep s t < 16 := by
      have : ∀ s : Fin 16, ∀ t : Bool, fbStep s t < 16 := by decide
      exact this ⟨s, hs⟩ t
    simp only [uRun, ffRun, fbRun]
    rw [← phi_step ⟨s, hs⟩ t, ih _ hs', ← tau_window ⟨s, hs⟩ t, ← out_window ⟨s, hs⟩]

end STCQuant.ControllerForm
