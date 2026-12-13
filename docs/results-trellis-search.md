# Trellis transversal search: is the deployed Ungerboeck trellis packing-optimal?

Scripts: `benchmarks/search_trellis_packing.py` (stage 1),
`benchmarks/search_trellis_stage2.py` (stage 2),
`benchmarks/search_trellis_stage3.py` (stage 3 fresh-seed validation),
`benchmarks/search_encoder_lagrangian.py` (exact-encoder test).
Data: `benchmarks/results/search_trellis_packing.json`,
`search_trellis_stage2.json`, `search_trellis_stage3.json`,
`search_encoder_lagrangian.json`. RTX 3090, sequential.

## Question

The SS-TCQ master theorem holds for **any** regular rate-½ Ungerboeck trellis
(parity function + next-state table, fixed `s0=0`): cardinality and exact ball
are trellis-independent. Only the packing constant `G(T_S)` depends on the
tables. The deployed tables are Ungerboeck's feedback polynomials (designed
for channel-coding free distance). Can a searched trellis beat them at the
same `(S, D, R)` — a packing breakthrough at zero rate/complexity cost?

## Method

All evaluations use the identical track-1 encoder protocol (scale to ball
radius, Viterbi, overflow bisection, `scale_lam=0`, Gaussian RMS-normalised
vectors, exact `K_max(D,R)`), differing only in the trellis tables.
Validity = in-degree exactly 2 per state. Paired per-vector diffs vs the
deployed trellis on identical samples (SEM ≈ 0.004 dB at N=2048–4096).

Stage 1 (ν=4, S=16, D=128, R=3, N=2048, seed 999): exhaustive valid LFSR tap
pairs (192 of 256), bitshift trellises, 120 random-permutation trellises,
deployed baseline. Stage 2: finalists across 4 seeds/rates/D=256; parity
variants (linear parities `lin0..15`, constants, random parity+perm, 94
candidates); ν=6 mini-search (240 sampled valid LFSR pairs of ~3072).
Stage 3: fresh seeds 2000–2003 validation of ν=4/ν=6 finalists.
Encoder test: exact Lagrangian Viterbi (per-step cost
`(z−u)² + λ·tri(m)`, per-vector λ bisection to `Σtri ≤ K_max`) vs deployed
radius+shrink encoder at ν=6.

## Results

**Structure matters enormously; taps barely.** Stage-1 gaps at (S=16, D=128,
R=3): deployed Ungerboeck 0.3579 dB; best searched LFSR (a9,b4) 0.3490 dB;
median valid LFSR 0.538 dB; worst 1.420 dB. Best random permutation 0.4378 dB
(+0.073 dB vs baseline on fresh seeds); bitshift trellises +0.67 dB. Most tap
choices are far worse — the feedback-LFSR family is the right structure, and
the deployed taps sit in its top cluster (rank 15/315).

**Fresh-seed validation (stage 3, seeds 2000–2003, paired mean diff vs
deployed):**

| ν | Candidate | Fresh mean diff | Per-seed signs |
|---|---|---|---|
| 4 | a9_b7 | −0.0041 dB | 3/4 negative (stage-2 seeds: 4/4) |
| 4 | a9_b4 | −0.0038 dB | 3/4 negative |
| 6 | a38_b25 | −0.0113 dB | 4/4 negative |
| 6 | a57_b31 | −0.0098 dB | 4/4 negative |
| 6 | a61_b31 | −0.0086 dB | 4/4 negative |
| 6 | a46_b30 | −0.0019 dB | 2/4 negative |

Parity variants (stage 2B) reach the same 0.349 dB floor, no better.
At ν=6 the deployed taps ranked 19/240 sampled; best-of-search gains
shrink from ≈0.015 dB (selection sample) to ≈0.009–0.011 dB (fresh
seeds) — real but ≤0.011 dB ≈ 0.25% MSE.

**Encoder is already effectively exact.** Lagrangian exact encoder vs
deployed at ν=6: R=3 diff −0.006/−0.005 dB (gains only on the overflow
tail; 6–7% of vectors strictly better), R=5 diff +0.002 dB. No headroom.

**Packing saturates in ν** (canonical track 1, packing = total − shaping
0.034 dB at D=128): R=3 gaps ν=4/6/8 = 0.360/0.283/0.280 dB
(packing 0.326/0.249/0.246); R=5: 0.300/0.208/0.210. Beyond S=64 the
trellis stops mattering — the residual floor is intrinsic to the
finite-dimensional quantizer, not the encoder or taps.

## Verdict

**No breakthrough found.** Across ~600 candidate trellises (exhaustive ν=4
LFSR taps, parity variants, random permutations, bitshift, sampled ν=6) and
an exact Lagrangian encoder, nothing beats the deployed Ungerboeck feedback
trellis by more than 0.011 dB (fresh-seed validated), i.e. ≤0.25% MSE at
identical rate/cardinality/complexity. The searched-tap gains are not
adopted: they are below any relevance threshold for the paper's numbers and
would churn every S=64 result for a sample-optimised constant.

What this establishes: (i) the LFSR feedback structure is load-bearing
(random/bitshift transversals lose 0.07–0.67 dB); (ii) tap choice within
the family is second-order, with the channel-coding-optimal polynomials
already near the packing optimum; (iii) all elements of the deployed
structure (half-integer grid, fixed `s0`, rate-½ cosets, ball, continuous
`K_max`, conformal scale, water-filling) are strictly needed — each removal
has a proved obstruction, and no alternative family satisfying the
invariants (exact ball ∧ exact enumeration ∧ zero-LUT decode ∧ random
access) outperforms it. The residual packing gap at finite D is the open
optimal-lattice-quantizer problem, not a missed trellis trick.

Wall times: stage 1 40.7 s, stage 2 57.9 s, stage 3 15.4 s, encoder test 2.2 s.

## Addendum: stages 4–6 — the ν≥6 "saturation" was a tap artifact (`search_trellis_stage4.py`, `search_trellis_stage5.py`, `search_trellis_stage6.py`)

Best-found LFSR gaps at D=128, R=3 (seed 999; exhaustive ν≤4, sampled
240 above; valid fraction exactly 3/4 of tap pairs at every ν):

| ν | Valid pairs | Best gap (dB) | Taps (a, b) |
|---|---|---|---|
| 2 | 12 | 0.4711 | (3, 1) |
| 3 | 48 | 0.3969 | (6, 1) |
| 4 | 192 | 0.3490 | (9, 4) |
| 5 | 768 | 0.3011 | (24, 13) |
| 6 | 3072 | 0.2689 | (61, 31) |
| 7 | 12288 | 0.2449 | (84, 35) |
| 8 | 49152 | 0.2311 | (161, 26) |
| 9 | 196608 | 0.2145 (fresh 0.2187) | (509, 69) |
| 10 | 786432 | 0.2101 (fresh 0.2109) | (692, 107) |

Fresh seeds 3000/3001 (N=4096): ν8 searched 0.2347, ν9 0.2187, ν10 0.2109
vs deployed ν6 0.2835 dB — decay continues to ν10 with diminishing
increments (−0.016, −0.008 dB). The earlier ν6→ν8 saturation reading was
confounded by baseline tap quality: Ungerboeck's ν8 polynomials are
packing-poor. Searched ν8 taps (161, 26) beat Ungerboeck ν8 taps
(142, 58) by 0.031–0.046 dB at **every** rate R=1..5 (paired SEM
≈0.003–0.006) and 0.030 dB at D=256.

**Time-varying parity is dead**: rotating/cumulative/alternating/random
per-step parity masks at ν=6 all lose 0.07–0.35 dB to the time-invariant
replication (exact, 0.2735 dB).

**Adoption decision**: ν8 searched taps `(0o503, 0o64)` adopted in
`UNGERBOECK_POLYS` for the synthetic track (which already uses the
PyTorch fallback encoder at S=256; regenerated track-1 S256 gaps at
D=128: R1–R5 = 0.507/0.345/0.232/0.180/0.153 dB). ν9/ν10 not adopted:
warm throughput at D=128/R=3 is ν6 Triton 5.15M vec/s vs ν8 fallback
43.5K (118× slower) and ν10 fallback 13.3K (387× slower) — the fused
Triton kernel supports S≤64 only, and ν9/ν10 gains over ν8 are
≤0.024 dB. ν4/ν6 taps unchanged (searched gains ≤0.011 dB not worth
churning deployed results). Stage 4–6 wall times: 102.5 s, 106.8 s,
plus stage-6 cross-rate/timing pass.
