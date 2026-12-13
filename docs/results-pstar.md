# Optimal Fisher shrinkage exponent p*: split-half derivation + KL validation

Scripts: `benchmarks/shrinkage_pstar.py`, `benchmarks/validate_pstar.py`,
`benchmarks/validate_pstar2.py`. Data: `benchmarks/results/shrinkage_pstar_3090.json`,
`benchmarks/results/shrinkage_pstar_validation_3090.json`,
`benchmarks/results/shrinkage_pstar_validation2_3090.json`. All runs on the
RTX 3090, sequential. Builds on `docs/results-shrinkage.md` (Wiener rule,
cosh law, Lean `OPQ/Shrinkage.lean`).

## Question

The deployed Fisher allocation offsets per-layer rates by
`(p/2)·(log2 γ̂_l − mean log2 γ̂)` with `γ̂` from a single-pass Fisher probe
(1024 WikiText tokens, seed 2026; `bench_canonical_sstcq.py:103,370-394`).
`p = 1` is the noiseless theorem optimum; the paper deployed `p = 0.5`
empirically. Open: derive `p*` from estimator variance.

## Sampling-noise analysis (split-half over probe chunks)

Recorded the identical estimator's per-chunk contributions over 8192 tokens
(16 chunks × 512, seed 2026; chunks 1–2 reproduce the deployed 1024-token
estimate). From the 16 chunk records, over 2000 random splits:

- `σ²` (true spread of centred log₂ sensitivities): split-half covariance
  `mean_l ũ^A_l ũ^B_l` over disjoint 8+8-chunk halves.
- `τ²` at 1024 tokens: split-half differences of disjoint 2+2-chunk halves,
  `E[(ũ^A−ũ^B)²] = 2τ²`.
- Wiener `p*_1024 = σ²/(σ²+τ²)`; `τ²` scales as `1/n_chunks`
  (8192-token values are `τ²_1024/8`).
- Direct simulation (500 trials): 2-chunk estimates vs the 8192-token oracle
  under the `docs/results-shrinkage.md` §1 allocation model; argmin of the
  mean distortion ratio = `p_sim`.

| Model | Tensor | σ² | τ² (1024 tok) | Wiener p* | p_sim | ratio p=0 / 0.5 / 1 |
|---|---|---|---|---|---|---|
| Qwen3-4B | K | 0.036 | 0.311 | 0.10 | 0.20 | 1.051 / 1.056 / 1.129 |
| Qwen3-4B | V | 0.473 | 0.216 | 0.69 | 0.70 | 1.174 / 1.085 / 1.092 |
| Qwen3-4B | pooled | 0.254 | 0.264 | 0.49 | 0.50 | 1.112 / 1.071 / 1.110 |
| Llama-3.1-8B | K | 0.901 | 0.053 | 0.94 | 0.96 | 1.255 / 1.063 / 1.011 |
| Llama-3.1-8B | V | 0.843 | 0.030 | 0.97 | 0.98 | 1.221 / 1.055 / 1.006 |
| Llama-3.1-8B | pooled | 0.872 | 0.041 | 0.95 | 0.98 | 1.238 / 1.059 / 1.009 |

At 8192 probe tokens the Wiener values rise (τ²/8): Qwen K 0.48 / V 0.95
(pooled 0.89), Llama ≈ 0.99 both tensors.

Reading: for Qwen3 the K-sensitivity spread is almost pure noise
(σ²=0.036 ≪ τ²=0.311) while V carries real spread; pooled sampling-only
`p* ≈ 0.5`. For Llama the probe looks clean (σ² ≫ τ²), sampling-only
`p* ≈ 0.95`.

## Direct KL validation (real track-3 evaluation machinery)

Arms evaluated at all three budgets per model on WT8K+GSM4K, using the
deployed 1024-token γ̂ (first two recorded chunks) and exact
`solve_waterfilling_rates` logic with scalar or per-tensor powers.
The (0.5, 0.5) arm reproduced identically across the two validation runs;
vs the canonical track-3 Fisher rows it differs within the stated
±0.004 KL run-noise floor (γ̂ differs by the bench estimator's trailing
1-token chunk).

- **Qwen3-4B:** `p = 1` worse than `p = 0.5` on all 6 WT/GSM points
  (e.g. WT KL 0.0501 vs 0.0335 at 3.10b). Per-tensor Wiener arm
  (0.15, 0.70) worse in 5/6; unconfounded arms (0.15, 0.5) and (0.5, 0.7)
  both worse on WT8K at all budgets. Scalar 0.5 retained.
- **Llama-3.1-8B:** flat/mixed. WT8K favours 0.5 at 3.07b/3.61b and higher
  p at 4.01b by <0.0004; GSM4K favours higher p at 3.07b/4.01b and 0.5 at
  3.61b; (0.65, 0.65) shows no consistent gain. Under this γ̂ realisation
  `p = 1` vs `0.5` differs by ≤0.001 KL (the earlier canonical regeneration
  recorded `p = 1` worse on 12/12 points up to +0.0145 KL,
  `docs/DEAD_ENDS.md` entry 11). Scalar 0.5 retained.

## Reconciliation and verdict

Sampling-only `p*` assumes the Fisher proxy's expectation equals the true
KL sensitivity. The real optimum must also cover proxy bias:
`τ²_eff = τ²_sampling + bias²`. Inverting the retained `p = 0.5` gives
`τ²_eff ≈ σ²`: ≈0.25 for Qwen3 pooled (bias small vs sampling 0.26), but
≈0.87 for Llama vs sampling τ²=0.041 — bias dominates by ~20×. Hence:

- **Deployed scalar `fisher_power = 0.5` is retained for both models**
  (explicit parameter, no default; bench and paper Fisher rows unchanged).
- Enlarging the probe to 8192 tokens would raise sampling-only p* to
  0.89/0.99 but cannot by itself unlock `p → 1` gains on Llama; the binding
  constraint is proxy bias. A direct per-layer KL-perturbation sensitivity
  estimator is the candidate next step.
- Per-tensor exponents are not adopted: the Wiener per-tensor arms lost to
  scalar 0.5 on WT8K for Qwen3.

Wall times: pstar measurement 43.8 s (both models), KL validation 185.8 s,
unconfounded follow-up 157.4 s.
