# OPQuant Research Plan & Status

Canonical architecture: **Antipodal Tail-Biting Spherically-Shaped Conformal TCQ (`C* = {+1, -1} * C_TB`)** paired with zero-storage Conformal Symmetry transforms (`CO(D)`), exact rational conformal scaling `s*(mu)`, Dual-Split `(1 + tol_delta)`-certified cyclic Viterbi, and exact all-rate KKT reverse water-filling.

## Completed Milestones

* [x] **223 Machine-Checked Lean 4 Theorems:** Zero `sorry`s, standard axioms only across all 11 modules in `OPQ/` (including `OPQ/TailBiting.lean` with universal `D in {2^k, 3 * 2^k}` invertibility for `nu in {4, 6, 8}`, coset-reversal duality, and Joint Antipodal Dual-Split `(1 + delta)`-pruning certificates).
* [x] **Boolean-Free, Parameter-Free `opq` Python & Triton Implementation:** `opq/core.py` and `opq/sstcq.py` with dimension-generic Dual-Split Triton kernels (`S = 16, 64`), exact Theorem-2 ball boundary solver (zero `fast_radius` or heuristic floats), exact rational `s*(mu)`, `O(L log L)` all-rate KKT reverse water-filling, and `EnumerativeBallCodec`.
* [x] **From-Scratch RTX 3090 Canonical Benchmarks (Tracks 1 to 4):** All 4 tracks (synthetic, OpenAI3-1536, Qwen3-4B & Llama-3.1-8B, 1M-token scale) regenerated on canonical `C*` and saved to `benchmarks/results/canonical_sstcq_3090.json`.
* [x] **Paper & Documentation:** 8-page `paper/main.tex` + `paper/main.pdf` compiled cleanly with zero overfull boxes, updated canonical PDF figures in `paper/figures/`, and synchronized repository docs.

## Next Engineering Directions

* [ ] **Native CUDA Dual-Split Integration in Strata:** Port the dimension-generic `S=64` Dual-Split cyclic kernel to `patches/` and benchmark end-to-end long-context decode throughput alongside the Q8 indexer.
* [ ] **Direct KL Sensitivity Probe:** Replace single-pass Fisher gradient proxy with a low-cost direct KL perturbation probe to remove `fisher_power` shrinkage bias on Llama-3.1-8B.
* [ ] **K-Only Token-Haar4 Kernel Prototype:** Exploit the measured `2.50x` token-axis Haar gain on stored Keys (`docs/results-tokenhaar-sim.md`).
