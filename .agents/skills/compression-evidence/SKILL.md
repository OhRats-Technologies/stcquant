---
name: compression-evidence
description: Evaluate an STCQuant implementation, exact codec, CUDA or llama.cpp transformation, or measured speed, storage and quality comparison. Use before running a benchmark or interpreting benchmark JSON. For decode kernel work also use decode-kernels.
---

# Compression evidence

Start with the decision. If a stored result already answers it, use that result.
For a new run identify one changed variable, the baseline, the expected sign of
the difference, and a result that would stop the line of work.

## Transformation or new codebook?

- For a representation change, name the preserved quantity. Check the actual
  consumer against the independent scalar oracle, including closure, signs,
  scales, padding, precision and byte order. An equivalent repack cannot
  improve reconstruction. Test a changed codebook separately.
- For predictive KV, test cold replay from stored bytes alone, prefix and
  incremental parity, no future leakage, protected rows and causal masking.
  Count auxiliary state even if it lives outside the nominal cache.
- For weight inference, verify the real exported GGUF in llama.cpp. Type 144
  uses CPU seed-42 signs; CUDA RNG differs. Check which rotations the consumer
  actually executes. Keep a standalone fast layout distinct from the deployed
  path. Do not overwrite the stock engine.

## Measure the decision

- Parallel agents: give each a file tag, one shared GPU lock
  (`flock /tmp/stcquant_gpu.lock`) and an explicit list of files it may edit.
  Agents tend to export their Lean modules to `STCQuant.lean`; after they
  finish, import every new module and run `lake build STCQuant` plus
  `./scripts/verify_lean.sh` once. The audit fails on unimported modules.

- Use one GPU job at a time. Check available VRAM and input files first. Use
  the smallest representative run; only extend it to resolve a named risk.
- Pair prompts, checkpoints, token positions, context length, rate accounting,
  hardware and warmup. Hold out evaluation data from calibration. For training
  compare equal work and equal time; charge encoding and rejected trials.
- Count bytes from live storage, not nominal payload. Report weights, KV, model
  plus scratch peak, and rate denominator. Separate allocated from reserved
  CUDA memory. Time synchronized prefill and append separately. A single append
  is not sustained generation; a weight sweep is not tokens per second.
- For comparisons against external GGUF or EXL3 checkpoints, report both
  text-only stored bytes and manifest-equivalent bytes. List included and
  excluded MTP, vision, and unquantized tensors. A text-only size win is not an
  apples-to-apples checkpoint win until both byte totals and exclusions match.
- Treat a high-rate KLD or Top-1 plateau as an unresolved bottleneck claim until
  one controlled promotion or swap separates codec NMSE, dense trunk precision,
  and upstream router flips. Report marginal KLD per added GB at matched byte
  accounting; do not attribute a plateau to the codec alone.
- Save raw per-window values, configuration and environment with the result.
  Pool perplexity as exp(total negative log likelihood / scored tokens).
  Check whether attention error covers all positions or just the final query.
  Never compare unmatched contexts as a causal intervention.

## Known traps

Lossy-code oracles: the bf16 reference drifts when the runner changes, so rerun
the baseline code in the same state before comparing. The reference NLL moved
from 1.082 to 1.104 after the expert SiLU fix, and to 0.950 after the layer-0
loader fix. A same-run reference cannot detect a bug shared by both arms.
Sanity-check the reference itself against an absolute anchor (held-out
perplexity against the published or independent bf16 model) whenever the
loader changes. On the 271-token oracle, NLL moves by about +-0.03 between
configurations (a lossy code measured below the reference). Gate on KL and
top-1 there, and use several thousand held-out tokens before trusting an NLL
difference near 0.01. A one-ulp random perturbation of
tiny linears already gives KL about 0.014 on the 271-token oracle. Treat KL near
that as the sensitivity floor, and read top-1 agreement at about 0.4 points per
token. Norm-only certificates (Cauchy-Schwarz) ignore cancellation and can be
vacuous even when the screen is informative. Measure the certificate, not only
the oracle error.

Use the native assistant suffix for non-thinking Qwen3-4B-Instruct-2507; no
injected thinking tags. Split LongBench JSONL with `split("\n")`, not
`splitlines()`. Do not duplicate full keys and values alongside a KIVI cache.
Verify the actual WikiText-103 snapshot, historically
`b08601e04326c79dfdd32d625aee71d232d685c3`. Never log credentials.
