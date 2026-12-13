# Tail-biting SS-TCQ, antipodal doubling, ray search, sign-union: verification

Scripts: `benchmarks/verify_tailbiting.py` (GF(2) algebra + WAVA-2),
`benchmarks/verify_tailbiting2.py` (exact per-s0 DP, iterative WAVA),
`benchmarks/verify_signunion.py` (rate-matched paid sign-union sweep),
`benchmarks/verify_exact_tb.py` (batched exact cyclic DP),
`benchmarks/verify_tb_hybrid.py` (WAVA+exact-miss hybrid, D=1536 spot).
Data: `benchmarks/results/verify_{tailbiting,tailbiting2,signunion,exact_tb,tb_hybrid}.json`.
All gaps vs $4^{-R}$ on sphere-normalised Gaussians (track-1 protocol) unless stated.
Formalization: `OPQ/TailBiting.lean` (20 theorems, extracted from LatticePacking §3c).

## 1. Exact finite-D spherical bound (verified)

For $M=2^{RD}$ directions on $S^{D-1}$ with optimal scaling,
$\mathrm{NMSE} \ge D^*_{\mathrm{sph}}(D,R)
= B_{x_0}(\frac{D+1}{2},\frac12)/B_{x_0}(\frac{D-1}{2},\frac12)$ with
$\frac12 I_{x_0}(\frac{D-1}{2},\frac12) = 2^{-RD}$ (antipodal version
$SphLB_2$: exponent $RD{+}1$). Recomputed in high precision against
`canonical_sstcq_3090.json` track 1: matches the claimed table to rounding.
At $S=64$, $R=3$ the gap vs $SphLB_1$ is flat in $D$: +0.290 (D64),
+0.265 (D128), +0.267 (D256), +0.281 (D1536) dB — the apparent $D$-growth
against $4^{-R}$ is the sphere-vs-Gaussian dimension mismatch ($4^{-R/(D-1)}$
factor), not encoder degradation. Vs $SphLB_1$ the gap rebounds at high $R$
for small $D$ (D64: +0.289→+0.351 dB R3→R5), pointing at the encoder leaks
below. Note $D^*_{\mathrm{sph}}$ can lie *below* $4^{-R}$ (−0.201 dB at
D64/R5): the track-1 source is sphere-normalised, so $4^{-R}$ was never the
right finite-D comparator.

## 2. Tail-biting bijection (verified algebraically and in Lean)

With branch bit $b_t = y_0(s_t) \oplus \tau(m_t)$ substituted into the LFSR
update, the state recursion is exactly $\mathbb{F}_2$-affine:
$s_{t+1} = M s_t \oplus \tau(m_t)\,\mathbf{b}$, $M = M' + E$ ($E$ = column-0
drive matrix). Closed loop $s_D = s_0$ iff $(I \oplus M^D)s_0 = s_{\mathrm{zero}}(m)$:
unique solution for every $m$ iff $\det_{\mathbb{F}_2}(I\oplus M^D)=1$, same
cardinality/ball/rate as fixed-$s_0$ (zero extra bits; pinned fallback
$s_0=s_D=0$ is a decoder-consistent subcodebook). Freshman's dream:
$(I+M)^{2^k} = I + M^{2^k}$ in char 2, so power-of-two dimensions are
invertible iff $1+M$ is. GF(2) ranks verified: deployed ν=6 and searched
ν=8 full rank (6/6, 8/8) at D ∈ {64,128,256,1536}; ν=4 Ungerboeck rank 3/4
(deficient — needs a full-rank tap pair). Bijection + energy identity tested
on random magnitude vectors. Formalized in `OPQ/TailBiting.lean`:
affine superposition lemma, closed-loop existence/uniqueness iff unit,
Freshman criterion, concrete ν=6/ν=8 inverse certificates (`decide`),
master bijection reusing `sstcq_triangular_energy_bijection`.

## 3. Measured encoder gains (ν=6, paired, zero extra bits unless stated)

Exact cyclic DP (per-$s_0$ loop, batched), N=2048 seed 999:

| Config | Base | Base+anti | TB-exact | TB-exact+anti |
|---|---|---|---|---|
| D128 R3 | +0.2841 | +0.1892 | +0.1862 | **+0.1094** |
| D128 R5 | +0.2064 | +0.1158 | +0.1034 | **+0.0338** |
| D64 R5 | +0.1584 | +0.0133 | −0.0165 | **−0.1227** |
| D256 R3 | +0.2868 | +0.2221 | +0.2360 | **+0.1779** |

- **Antipode alone** (encode ±y, sign rides in stored FP scale): −0.065…−0.145 dB.
  $\mathcal C \cap (-\mathcal C) = \emptyset$ is a trivial corollary of the
  bijection (same magnitudes ⇒ same codeword; coordinates nonzero); formalized.
- **TB boundary transient confirmed**: coordinate 0 MSE 1.65× middle at D=64.
- **Iterative WAVA is insufficient**: hit rates 0.72/0.84 (2/3 passes, D128)
  but WAVA-3+pinned-fallback nets *worse* than base (+0.331 vs +0.284 at
  D128/R3); WAVA-3+exact-on-miss hybrid captures only ~1/3 of exact gain
  (0.2513/0.1643 at R3 with/without anti). Exact cyclic DP is required.
- **D=1536** (N=512): base +0.2843, base+anti +0.2593, TB-hybrid +0.2839 —
  TB gain shrinks with boundary fraction $\nu/D$ as expected; exact TB at
  D=1536 unmeasured (expensive), expected ≲0.02 dB.

**Ray search** (standard encoder, radius grid, zero bits): D64/R5
+0.158→+0.062 (17 radii, −0.096 dB; claimed 48-radius −0.124), D128/R5
+0.206→+0.181 (−0.025 dB). Coarse-grid ray on top of exact TB+anti was
mixed (implementation-sensitive); needs proper integration (per-radius
exact encode with overflow rescue) before adoption.

**Paid sign-union sweep** (masks paid inside $K_{\max}(D,R-b/D)$, standard
encoder): monotone gains b=1..4 (e.g. D128/R3: paid b4 +0.1628 vs free
antipode +0.1892; D64/R5 paid b4 +0.0383 vs free +0.0133 — free antipode
wins at D64). Gains diminish per bit. **The claimed Cramér asymptotic
(→0.000 dB packing gap) is not credible as stated**: at $b=D$ the union is
the full cubic-lattice ball code (all sign patterns × magnitudes), whose
gap is the 1.53 dB space-filling loss, not zero — sign-flipped subcodebook
errors are not independent, so the order-statistics/rate-function derivation
does not extend. Small-$b$ gains are real; the asymptote claim is rejected.

## 4. Status / next steps

- Codebook-level results (parts 1–2) are proved (Lean) and measured; they are
  **not yet in the deployed quantizer** (`opq/sstcq.py` unchanged) or the paper.
- Kernel direction: exact cyclic DP in the Triton kernel = loop $s_0\in\{0..63\}$
  inside the kernel (64× DP passes, best-closed-path selection per row),
  antipode = second launch on $-z$ with per-row selection (2×), ray = host
  loop over radii reusing the kernel. Expected throughput cost ~128× vs
  current ν6 Triton before ray — the price of the −0.10…−0.17 dB.
- Paper numbers currently describe the fixed-$s_0$ encoder; incorporating
  TB+antipode requires regenerating tracks 1–3 with the new encoder.
