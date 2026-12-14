# AGENTS.md - OPQuant (`OhRats-Technologies/opq`) Repository Memory & Playbook

This file is the authoritative operational memory for AI agents and engineers working on `OPQuant` (OhRats Pack Quantization). Read this before editing Lean proofs, CUDA patches, benchmarks, or `paper/main.tex`.

---

## 1. Core Architecture & Scientific Claim

`OPQuant` is a formally verified, hardware-exact quantization framework built on the **6-Axis Rate-Distortion-Complexity (R-D-C) Decomposition**:

1. **Axis 1 (Basis / Transform Incoherence):** Register-level orthonormal `FWHT-256` (or `FWHT-128` for `head_dim=128`), $O(d \log d)$ compute, zero stored matrices, saturating the unitary incoherence lower bound $\max_{i,j}|H_{ij}| = 1/\sqrt{D}$ (`0.00 dB` gap).
2. **Axis 2 (Tensor Rate / Reverse Water-Filling):** Asymmetric K-vs-V precision along the optimal Pareto ridge $b_K^* - b_V^* = \frac{1}{2}\log_2 \gamma(N)$. Hardware default: `K4` block-32 `q4_0` (`144 B/head`, `4.500` bpe) + `V2-Voronoi` integer-ratio `{-10, -3, +3, +10} * d` (`d = 0.15104176 * RMS`, `68 B/head`, `2.125` bpe) = **`3.3125` actual packed bpe** (`4.83x` vs. BF16/FP16). Upper ridge points: `K5/V3` (`4.125` bpe), `K6/V4` (`5.125` bpe).
3. **Axis 3 (Invariant / Gain-Shape Projection):** Decoupling the single per-vector scale slot $s(\lambda) = s_{\text{mse}}^{1-\lambda} s_{\text{ip}}^\lambda$ ($\lambda \in [0, 1]$) on any fixed code $c = Q(Hx)$ switches at zero extra bits between exact MSE optimality ($\lambda = 0$, $s_{\text{mse}} = \langle y, c\rangle / \|c\|_2^2$), exact norm preservation ($\lambda = 1/2$, $s_{\text{norm}} = \|y\|_2 / \|c\|_2$), and zero-bit unbiased inner-product estimation ($\lambda = 1$, $s_{\text{ip}} = \|y\|_2^2 / \langle y, c\rangle$), eliminating 1-bit QJL completely (`2.49x` to `4.76x` lower $D_{\text{prod}}$ than `TurboQuant_prod`).
4. **Axes 4 & 5 (Lattice Space-Filling & Variable-Rate Entropy):** Explicitly quantified Platonic gaps (`1.53 dB` space-filling $\frac{\pi e}{6}$ and `2.81 dB` shaping $\frac{3\sqrt{3}}{e}$ asymptotically; `< 1.88x` combined at 2 bits; `~0.09` bits entropy redundancy at 2 bits) traded deliberately for zero-LUT register-constant unpacking (zero softmax quantization error) and $O(1)$ random-access KV indexing.
5. **Axis 6 (Spatio-Temporal & Support Heterogeneity):** Unified by KKT non-negative reverse water-filling $b_u^* = \max(0, \frac{1}{2}\log_2(\gamma_u / \mu))$, covering both sparse support eviction ($b_u^* = 0$, implemented via per-row `Q8` sparse-indexer compression `132 B/block`, `-0.93 GiB` at 1M tokens) and layer/head sensitivity heterogeneity ($\mathrm{GM}(\gamma)/\mathrm{AM}(\gamma)$ gain).

---

## 2. Environment & Toolchains (Machine: `fernix`)

* **Hardware:** Single NVIDIA GeForce RTX 3090 (24 GiB VRAM, Ampere `sm_86`). Never launch two GPU benchmark scripts concurrently; always queue sequentially behind any active GPU PID.
* **PyTorch / HF Python venv:** `/home/fer/Projects/jepa-loop-world-model/.venv/bin/python` (has `torch`, `transformers`, `pyarrow`, `huggingface_hub`, `numpy`; does NOT have `matplotlib`).
* **Plotting Python:** `/usr/bin/python3` (has `matplotlib 3.11.2`, `numpy`). Always run `paper/scripts/generate_figures.py` with `/usr/bin/python3`.
* **Lean 4 Toolchain:** `export PATH="$HOME/.elan/bin:$PATH"` (`leanprover/lean4:v4.36.0` + Mathlib via shared workspace packages).
* **LaTeX Toolchain:** `latexmk -pdf -interaction=nonstopmode main.tex` inside `paper/` (`pdflatex`, `bibtex`, `pdfinfo`, `pdftoppm` all installed).
* **HuggingFace Auth:** Read-only token stored in `.env` (gitignored, `chmod 600`). **NEVER** commit `.env` or print the token in logs/commits.
* **Cached Local Models & Datasets:**
  * `Qwen/Qwen3-4B-Instruct-2507` (local HF cache)
  * `unsloth/Meta-Llama-3.1-8B-Instruct` (local HF cache, ungated exact-weight mirror of Llama-3.1-8B-Instruct)
  * `Qwen4-35B-A3B` (GGUF / Strata `0.1.74.2` runtime with `patches/strata_opquant.diff` + `patches/idx_q8.hpp`)
  * `THUDM/LongBench` (`data.zip` cached in `~/.cache/huggingface/hub/datasets--THUDM--LongBench/...`)
  * `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M` (shards `0..2`, 115K vectors cached)
  * WikiText-103 and GSM8K parquets (paths defined in `benchmarks/bench_qwen3_competition.py`)

---

## 3. Formal Verification Protocol (223 Lean 4 Theorems, Zero `sorry`s)

Eleven Lean 4 modules exported from `OPQ.lean` (223 theorems by `grep -c '^theorem '`, plus lemmas):
* `OPQ/SpectralWaterFilling.lean` (19 theorems): spectral AM-GM master, hierarchical water-filling, exact all-rate Pareto surface, cosh snapping law, Q8 indexer bounds + 1M certificate, shrinkage regret bound
* `OPQ/ConformalSymmetry.lean` (28 theorems): FWHT/H3 incoherence, conformal manifold, rational optimal scale `s*(mu)`, joint Pareto wall `W(R,mu)`
* `OPQ/LatticePacking.lean` (13 theorems): Zador-Gersho shaping law, lattice tower, SS-TCQ triangular-energy bijection, nested Voronoi cosets, finite-D strict Shannon gap
* `OPQ/TailBiting.lean` (45 theorems): F2-affine tail-biting closed-loop bijection, universal `2^k` and `3*2^k` invertibility across deployed `nu in {4, 6, 8}`, coset-reversal duality, antipodal disjointness, and Joint Antipodal Dual-Split `(1 + delta)`-certified Pareto pruning
* `OPQ/MetricTransformCoding.lean` (17 theorems): allocation lower bound, metric whitening, gain factorisation, band factorisation, Hadamard transform defect, wall gauge invariance, scalar defect factorisation
* `OPQ/BandSSTCQ.lean` (30 theorems): LUT-elimination invariance, band surface dominance/continuity/monotonicity, packed-bpe spectrum, three-mode chain + factorisation + collapse criterion, Pareto segment, token refinement + directory disjointness
* `OPQ/Shrinkage.lean` (15 theorems): finite-support cosh factorisation, convexity, Wiener surrogate optimum `p*=sigma^2/(sigma^2+tau^2)`
* `OPQ/TokenWavelet.lean` (17 theorems): Haar pair energy/reconstruction, depth-d tree access `O(log N)`, token gain factorisation
* `OPQ/MarginLaw.lean` (3 theorems): deterministic top-k preservation under margin `>2eps`
* `OPQ/ParetoUnify.lean` (28 theorems): wall endpoints/limit, abstract defect factorisations, tightness iff, parameter-space connectedness, exact ranges, IVT attainment
* `OPQ/DPAlloc.lean` (8 theorems): discrete greedy allocation exact optimality, regret bounds

**Verification command (must pass before any Lean or paper commit):**
```bash
export PATH="$HOME/.elan/bin:$PATH"
lake build OPQ
grep -rn "sorry" OPQ/  # must return only docstring comments, zero proof sorrys
```
Every theorem must depend strictly on standard axioms `[propext, Classical.choice, Quot.sound]`.

---

## 4. Known Pitfalls & Lessons Learned (Do Not Repeat)

1. **`Qwen3-4B-Instruct-2507` prompt formatting:** Do NOT inject `<think></think>` into RULER query suffixes for `Qwen3-4B-Instruct-2507` (non-thinking instruct model); it causes immediate EOS (`0%` on `bf16`). Use native `<|im_start|>assistant\n`.
2. **`KIVI` cache VRAM doubling:** In `QuantizedDynamicLayer._update_kivi`, never store duplicate `self.keys`/`self.values` alongside `kivi_quant_k`/`kivi_quant_v`. Already fixed in `benchmarks/bench_qwen3_competition.py`.
3. **LongBench-E JSONL parsing:** Never call `.splitlines()` on LongBench-E files; embedded Unicode line separators (`\u2028`) break JSON lines. Always use `.split("\n")`.
4. **Actual packed bpe accounting:** Always report *actual packed bits/element* including all FP16/FP32 scales and metadata (e.g., `OPQuant` = `3.313` bpe, `K4 q4_0` = `4.500`, `V2-Voronoi` = `2.125`, `TurboQuant 3.5b` = `3.625`, `PolyKV K8/V3` = `5.500`). Never compare nominal payload bits against packed bits.
5. **No fabricated numbers:** Every point in `paper/figures/` must be generated programmatically by `paper/scripts/generate_figures.py` directly from `benchmarks/results/*.json`.
6. **Writing style:** Keep prose concise, objective, and free of em dashes, emojis, or the Unicode middle dot (`·` / `U+00B7`, strictly forbidden everywhere across prose, UI, graphics, video, and code strings). Separate benchmark anchors from practitioner guidelines.
7. **Always commit and push `paper/main.pdf` with `paper/main.tex`:** Every time `paper/main.tex` is updated, recompile `paper/main.pdf` via `latexmk -pdf` and commit and push both `paper/main.tex` and `paper/main.pdf` together in the same commit.
8. **HF snapshot paths in bench scripts:** verify the exact parquet file exists (`ls`) before launching long GPU runs. A truncated snapshot hash in `bench_canonical_sstcq.py` silently broke track 3 until corrected (full hash: `b08601e04326c79dfdd32d625aee71d232d685c3`).
9. **Worktree Lean builds:** fresh git worktrees have no olean cache; `lake build` there rebuilds all ~18k Mathlib modules (tens of minutes, many workers). Symlink the main tree's `.lake/packages` or build in the main tree (incremental, seconds). Never launch a cold Mathlib rebuild in a worktree.
10. **No special constants:** every algorithm constant must be proved optimal, quantified over by its theorem, architecture-given, or an explicit caller-declared parameter with no default. Fisher shrinkage exponent is the canonical example: p=1 is the noiseless theorem optimum, p=0.5 is the KL-validated optimum for the current single-pass estimator (split-half/Wiener + direct validation, `docs/results-pstar.md`); both are now explicit at call sites.

---

## 4b. Paper Writing Guidelines (see `.agents/skills/academic-paper/SKILL.md`)

The paper is a mathematics paper, not a repository tour. In `paper/main.tex`:
- **No codebase references:** never mention Lean/proof assistants, theorem code-names (`\texttt{...}` theorem tags), file paths, module names, script names, `.md`/`.py`/`.sh` files, build commands, or formalised-theorem counts. Verification status lives here and in `README.md` only.
- Cite internal results by Theorem/Lemma/Equation number only. Every displayed claim needs a numbered statement or an appendix proof sketch. Follow the skill's section map: abstract = problem/gap/method/≤3 contextualised numbers; introduction = formalisation + numbered contributions; experiments = setup (baselines/budgets/metrics/hardware) before results; conclusion = proved vs measured vs open, no new numbers.
- Numbers only from `benchmarks/results/*.json`; regenerate JSON before updating paper numbers; state run-to-run noise where it matters.
- Failed experiments do not belong in the paper: dead ends go to `docs/DEAD_ENDS.md`, at most one compact sentence in the paper. Internal variants of our own method are not baselines: once optimality is proved, present only the deployed configuration vs published baselines at matched budgets (theorem-verification sweeps such as Track 1 may stay).
- Prefer cuts: additions must be balanced by compression elsewhere; current budget 8 pages.
- Constants in the paper must be proved optimal, quantified over, architecture-given, or declared operating choices with tradeoffs stated.
- Before landing any paper change: rebuild via Section 5 commands, confirm page count, zero undefined references, no new overfull boxes; commit `main.tex` + `main.pdf` together (pitfall 7).

## 5. Paper Build & Reproducibility Commands

```bash
# Regenerate all 5 vector PDF/PNG figures from JSON results
/usr/bin/python3 paper/scripts/generate_figures.py

# Compile paper/main.pdf
cd paper && latexmk -pdf -interaction=nonstopmode main.tex
```

---

## 6. Active & Upcoming Roadmap

* **In-progress:** `benchmarks/run_llama31_longbench.py` (6 methods x 13 LongBench-E tasks on `Llama-3.1-8B-Instruct`).
* **Queued next on `fernix`:**
  1. `benchmarks/bench_axis3_kv_scale.py`: Axis 3 (`s_mse` / `s_norm` / `s_ip`) tested directly on live `Qwen3-4B` and `Llama-3.1-8B` KV Keys (`bK = 2, 3, 4`).
  2. `benchmarks/bench_axis5_6_heterogeneity.py`: Axis 5 empirical entropy $H(p)$ of real `V2-Voronoi` streams, Axis 6 per-layer $\gamma_\ell$ sensitivity spectrum + $\mathrm{GM}/\mathrm{AM}$ ratio + two-tier layer allocation test, and context-length $\gamma(N)$ scaling probe ($N = 1\text{K}, 4\text{K}, 8\text{K}, 16\text{K}$).
* **Upcoming multi-hardware & extended tracks:**
  * Cross-architecture GPU benchmarks (Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_100`/`sm_120`, AMD CDNA/RDNA).
  * Final integration of LongBench-E + Axis 3/5/6 numbers into `paper/main.tex`, tightening `\hbox` table margins, and freezing double-blind artifact.
  * Separate follow-up note (kept outside the main LLM KV paper): IBM Quantum Heron QPU shot-complexity comparison of depth-1 $H^{\otimes 8}$ SWAP/Hadamard inner-product estimation vs. classical $b$-bit `OPQuant` $s_{\text{ip}}$.

## Latest Session State (2026-12-12)
- **Status:** All theory tracks integrated and verified; patched Strata engine built and smoke-tested; docs/paper updated. Session changes uncommitted pending landing.
- **Lean 4:** **223 theorems** across **11 modules** (`lake build OPQ` passes, zero `sorry`s, standard axioms only; `./scripts/verify_lean.sh` confirms 223). New since 2026-12-11: BandSSTCQ (band surface, three-mode chain, Pareto segment, token refinement), Shrinkage (cosh factorisation, Wiener optimum), TokenWavelet (Haar access/gain), MarginLaw (top-k preservation core), ParetoUnify (wall endpoints, defect factorisations, connectedness), DPAlloc (greedy discrete optimality), plus rational optimal scale, joint Pareto wall `W(R,mu)`, finite-D strict Shannon gap, scale-slot perturbation bound, Hadamard transform defect + wall gauge invariance in existing modules, and tail-biting SS-TCQ master theorem (F₂-affine closed-loop bijection, Freshman invertibility criterion at 2^k dims, antipodal disjointness) in new `OPQ/TailBiting.lean` (extracted from LatticePacking §3c).
- **Manuscript:** *Exact Spherical Shaping of Tail-Biting Trellis Codes* (`paper/main.tex` + `paper/main.pdf`, 8 pages, zero warnings/overfull boxes, 1 Main Theorem + 4 Appendix Lemmas, 2 JSON-backed figures via `paper/scripts/generate_figures.py`, strictly 2025--2026 rotated baselines in Tables 2 and 3; repo/package/Lean names retain internal `opq`/`OPQuant`). Updated Dec 12: rational scale + joint wall in abstract/Sec.3, band/shrinkage/greedy paragraph in Sec.5, dead-end table removed (failed experiments live in `docs/DEAD_ENDS.md` only), track-3 Fisher rows regenerated (explicit shrinkage p=0.5), Lean inventory appendix removed. Paper-writing rules codified in `.agents/skills/academic-paper/SKILL.md` + Section 4b above: no codebase/Lean/file references in the paper, numbers from results JSON only, prefer cuts.
- **Key new theoretical results (Dec 12):** joint wall `W(R,mu)=4^{-R}(1+mu)/(1+mu-mu*4^{-R})` with `J*(mu)=(1-alpha)(1+mu)/(1+mu*alpha)`; band surface strict dominance iff `K_between>S(m)/S(D)` (threshold 1.0116 at D=256,m=64); token refinement monotonicity + O(1) directory; three-mode chain `G_all<=G_BK<=G_B<=mu_all` with telescoping factorisation; shrinkage regret bound linear in p (bang-bang worst case; Wiener interior optimum under noise model); greedy discrete allocation exact (DP unnecessary separable case; sharp multi-mode regret envelope derived, not formalized); wall gauge invariance + scalar Hadamard defect factorisation.
- **Key new measurements (Dec 12):** Qwen3 KV dump spectrum: K-post token Haar K_within median 2.50 @block4 (0.66 bits/elem), V marginal (~1.16, no-go); dim-axis FWHT beats split-half KLT for block-scalar (KLT dead end for deployed quantizers); Gaussian defect <=1.016 (negentropy <=0.008 nats); V2 code redundancy 0.086 bits (Axis-5 prediction confirmed); indexer margin law: exact Q8 top-k preservation dead end at scale (26x shortfall at 1M, near-tie crossings only); Fisher p=1 degrades 12/12 points vs p=0.5 (shrinkage necessary for current estimator); p* split-half/Wiener + KL validation in `docs/results-pstar.md` retains scalar p=0.5 (sampling-only p*=0.49 Qwen / 0.95 Llama, proxy bias dominates Llama).
- **Patched engine:** `patches/strata_opquant.diff` + `idx_q8.hpp` built (sm_86, q4_lite, CUDA 13) and smoke-tested live at Speed-King 262K config (coherent output, 245.8 tok/s short prompt, 21,170 MiB loaded). Binary at `/tmp/opencode/out-patched/` — NOT yet installed over stock `external/strata-q4-lite/strata` in jepa repo. Estimated filled-context limits (calibrated, reserve-intact, standalone): stock q4_0 ~270-320K, OPQ patch ~408-482K, Tier1 core + OPQ patch -> 1M resident predicted (~23.3 GiB total).
- **Benchmarks:** `canonical_sstcq_3090.json` Tracks 1 to 4 regenerated on canonical boolean-free `C* = {+1, -1} * C_TB` (`tol_delta = 0.0`, `total_wall_s = 843.0s`); parameter-free API (`make_rht_signs` fixed 2-stage, rational `s*(mu)`, all-rate KKT reverse water-filling, adaptive Theorem-2 bisection) verified via `scripts/test_sstcq.py` (6/6 pass). Older result files cited in prior state (`e8_openai3_10seed_3090.json`, `breakthrough_llm_complete_3090.json`, `gamma_verified_test_results_3090.json`, `qwen4_35b_ruler_1m...json`) are not in the current tree; do not cite without locating them.
- **Open:** Qwen4 token spectrum via strata KV dump (Qwen3 proxy used); margin measurement during real 256K run; Fisher-proxy bias vs true KL sensitivity (effective τ² beyond sampling; sampling-Wiener p* measured, scalar p=0.5 retained by KL validation, `docs/results-pstar.md`); pack(nu) decay law (best-found curve measured to nu=10 in `docs/results-trellis-search.md`: nu=8 searched taps adopted for synthetic track, nu>=8 deployment blocked by S<=64 Triton kernel — fallback 118x slower at nu=8); K_fwht(M) defect; install patched binary + 5-domain audit gate; K-only token-Haar4 kernel prototype (needs new slot formats).

## Latest Session State (2026-12-13)
- **Status:** KVarN-inspired latency morphisms implemented, formally verified in Lean 4, and verified end-to-end on RTX 5060 Ti (`puter`).
- **Lean 4 (`./scripts/verify_lean.sh`):** **266 theorems** across **13 modules**, zero `sorry`s, standard axioms `[propext, Classical.choice, Quot.sound]` only. Added 13 new morphism theorems to `STCQuant/FastMorphisms.lean`:
  - Absorbed-Hadamard attention invariance: `butterflyStage_add`, `butterflyStage_smul`, `butterflyStage_dotProduct`, `fwhtFused_dotProduct`, `fwhtFused_add`, `fwhtFused_smul`, `fwhtFused_zero`, `fwhtFused_finset_sum`, `fwhtFused_attention_invariance`.
  - Byte-aligned single-renorm rANS and 3-byte header invariant (`Q = B`, `B | L`): `rans_single_byte_renorm_enc`, `rans_single_byte_renorm_dec`.
  - Register bitwise ALU trellis transition equivalence to `tbNext`: `alu_trellis_step_equiv_nu4`, `alu_trellis_step_equiv_nu6`.
- **Kernels & Library (`stcquant/`):**
  - `gibbs_rans_soa_enc_kernel` and `gibbs_rans_soa_dec_reconstruct_kernel` (`stcquant/triton_kernels.py`, `GibbsRANSCodec.fast_kv` / `encode_gpu_soa` / `decode_reconstruct_gpu_soa` in `stcquant/ball_codec.py`): single-pass coalesced SoA `(soa_slot_bytes, N)` 24-bit Gibbs-rANS (`Q=256, L=65536`), header-packed `s0`, 1 KB packed LUT, ALU trellis transitions, direct FP16/BF16/FP32 output with `evict_first`, and signed scale fusion.
  - `absorb_hadamard_wv_wo` (`stcquant/conformal.py`): offline head-wise Hadamard absorption into `W_v` and `W_o`.
  - `_split_ws` workspace caching and Lean-certified `_encode_ball_with_sign_certified` / `encode_rotated_packed_soa` (`stcquant/quantizer.py`) backed by `radial_nn_energy_monotone`, `radial_exact_shell_optimality`, `radial_lagrangian_gap_certificate`, and `safeguarded_secant_contraction`.
- **Benchmarks on RTX 5060 Ti (`16 heads, D=128, G=128, FP16`):**
  - Dequantization vs. KVarN Triton (dual-scale fused): `4k` `64.6 us` vs `77.2 us` (`1.19x` faster, `4.99x` vs prior STCQuant); `8k` `116.0 us` vs `144.6 us` (`1.25x` faster); `16k` `238.4 us` vs `278.6 us` (`1.17x` faster); `32k` `556.0 us` vs `547.9 us` (`0.99x`, `4.64x` vs prior STCQuant).
  - Certified quantization (`2048 vecs` = 1 layer x 128 tokens, `R=2.0`): `nu=4, tol=inf, gap_tol=0.02` = `3.94 ms/layer` (`NMSE=0.06657` vs KVarN `0.24631`); `nu=6, tol=0.02, gap_tol=0.02` = `7.20 ms/layer` (`NMSE=0.06540`); `nu=6, tol=0.02, gap_tol=0.0` = `10.84 ms/layer` (`NMSE=0.06529`).
- **Tests (`scripts/test_sstcq.py`):** All 9/9 suites pass, including Suite 8 verifying bit-exact `encode_gpu_soa` / `decode_reconstruct_gpu_soa` (`FP32` and `FP16` error `0.0`) and `absorb_hadamard_wv_wo` GQA attention equivalence (`max_abs_err = 7.15e-07`).

### Follow-Up Update (2026-12-13, Zero-Materialization GQA + K=8 Homomorphism)
- **Lean 4 (`./scripts/verify_lean.sh`):** **272 theorems** across **13 modules**, zero `sorry`s, standard axioms only. Added 6 theorems to `STCQuant/FastMorphisms.lean`:
  - `aluTauStep_eq_aluNextState` (zero-multiply `M_TAP = A_TAP ^^^ B_TAP` identity), `aluTauStep_xor`, `aluTauRollout_superposition`, `aluTauRollout_chunk8_hom` (exact `K`-step / `K=8` `F_2`-superposition homomorphism for both next state and `K`-bit parity mask), and `rans_word_renorm_enc` / `rans_word_renorm_dec` (generalized single-word renormalization for any `Q | B`, `B | L`, covering 16-bit word renorm for 2-symbol rANS).
- **Zero-Materialization Fused GQA FlashDecode (`stcquant/triton_kernels.py`, `stcquant/ball_codec.py`):**
  - Added `fused_gqa_soa_stage1_kernel` / `fused_gqa_soa_stage2_kernel` and `GibbsRANSCodec.fused_gqa_decode_soa` using the proved `K=8` packed `uint16` superposition tables (`hom_s8_t`, `hom_t8_t`) to decode K and V directly into registers for `Q @ K^T`, online softmax, and `P @ V` with zero HBM materialization of decompressed K or V.
  - RTX 5060 Ti end-to-end GQA decode attention (`H_kv=8, H_q=32, D=128, FP16`, median us): `4k` `128.4 us` vs KVarN `126.1 us` (`0.98x`, `1.10x` vs unfused); `8k` `224.3 us` vs KVarN `231.3 us` (`1.03x` faster, `1.58x` vs unfused); `16k` `379.7 us` vs KVarN `434.9 us` (`1.15x` faster, `2.00x` vs unfused); `32k` `692.2 us` vs KVarN `866.8 us` (`1.25x` faster, `2.24x` vs unfused).
- **Tests (`scripts/test_sstcq.py`):** All **10/10 suites pass**, including Suite 9 verifying exhaustive `K=8` superposition (16,384/16,384 bit-exact) and `fused_gqa_decode_soa` (`max_abs_err = 2.38e-07` vs FP32 SDPA).
- **2-Symbol Word-Renorm Warp-Tiled & Zero-rANS Turbo FlashDecode (`stcquant/fused_attention.py`, 275 Lean theorems):**
  - Added 3 Lean 4 theorems to `STCQuant/FastMorphisms.lean` (`generalized_antipodal_disjoint`, `multilane4_product_invariance`, `fused_gqa_register_attention_exact`) -> **276 theorems across 13 modules**, 0 `sorry`s, standard axioms only.
  - `STCQuant2SymCodec`: exact 2-symbol 16-bit word-renorm Gibbs-rANS (`Q=2048, B=65536, L=65536`, minimax DP `46 B/vec`), warp-tiled `(N_warps, slot_u16, 32)` L1 layout, `K=8` F_2-superposition, zero-materialization GQA FlashDecode. Beats native FP16 SDPA at 16K (`162.3 us` vs `166.3 us`, `1.02x`) and 32K (`284.7 us` vs `296.8 us`, `1.04x`, `2.96x` vs KVarN) on RTX 3090 with zero shaping loss (`NMSE=0.0653`).
  - `STCQuantTurboCodec`: zero-rANS Pure-ALU Tail-Biting Trellis (`35 B/vec = 2.1875 bpe` < KVarN `36 B/vec`, `NMSE=0.0805` = `3.06x` lower than KVarN 2b), Triton `S=16` WAVA + pack/scale encode (`0.452 ms/layer` 1-sign, `0.945 ms/layer` antipodal — `1.39x-2.91x` faster than KVarN `1.315 ms/layer`), and K=8 FlashDecode (`204.6 us` at 32K = `1.45x` faster than FP16 SDPA, `4.12x` faster than KVarN).
  - `scripts/test_sstcq.py`: All **11/11 suites** PASS (Suite 10 verifies `STCQuant2SymCodec` `err=7.15e-06` and `STCQuantTurboCodec` `err=2.24e-07` against FP32 SDPA).

## Latest Session State (2026-12-14, Riemannian Auto-Compression & Hardware-Math Morphisms)
- **Lean 4 (`./scripts/verify_lean.sh`):** **309 theorems** across **15 modules**, zero `sorry`s, standard axioms `[propext, Classical.choice, Quot.sound]` only. Added `STCQuant/EnergyFlowMorphisms.lean` formalizing:
  - Morphism A (Spatial): Two-tier sparse-to-sphere water-filling lower bound, exact attainment, rate-invariant dominance iff `compactionFactor(rho, eta) * 4^{R_mask} < 1`, and isotropic obstruction (Dead End #14).
  - Morphism B (Temporal): 4-token Haar isometry (`haar4_energy_conservation`, `haar4_dot_invariance`).
  - Morphism C (Metric): Zero-storage composite butterfly orthogonality & norm preservation (`Q = U P U` for composite `n = r * B`).
  - Global Self-Auto-Compression KL-Scaling Frontier (`global_kl_frontier_lower_bound`, `global_kl_frontier_attains`, `minimum_rate_for_kl_target`, `domain_shift_kl_bound`, `analytic_bottleneck_rate_gap`).
  - Recursive Self-Auto-Compression (`recursive_self_compression_bound`, `recursive_self_compression_fixed_point`, helper `sqrt_four_rpow_neg`): two-stage `theta -> theta1 -> theta2` bound `sqrt(KL_tot) <= sqrt(kappa) * (2^{-R1} + sqrt(rho) * 2^{-R2})`, conditional on the assumed `sqrt(KL)` triangle hypothesis; exact fixed-point collapse when stage 1 is lossless.
  - Hardware-Math Morphisms: Exact 4-plane Walsh inner-product factorization (`walsh_4level_exact`, `walsh_signed_dot_factorization`) and residual-stream RMSNorm orthogonal commutation (`rmsnorm_orthogonal_commute`).
- **Verified Empirical Highlights (`Qwen3-4B-Instruct-2507` on RTX 3090, documented in `docs/riemannian_auto_compression.md` & `docs/DEAD_ENDS.md` #14-16):**
  - Zero-dataset self-auto-compression (`H_self` + `Self-Fisher` on 4,096 tokens self-sampled from `p_theta` in 8.4s, `1.250 GB <= 1.255 GB` with `4.0b` STCQuant embeddings) beats Unsloth `UD-IQ2_XXS` (`1.255 GB`, `libggml` native) on both unseen WikiText-103 (`12.88` vs `20.61` PPL, `0.386` vs `0.918` KL, `74.84%` vs `59.01%` Top-1) and out-of-domain GSM8K (`3.40` vs `4.03` PPL, `0.274` vs `0.595` KL, `86.13%` vs `76.06%` Top-1).
  - 6-rate zero-dataset scaling sweep (`R_lin = 1.25..3.00`) confirms exact `4^{-R}` KL slope above the `R = 1.50` cliff (`2.007x` WT / `2.062x` GSM8K per `+0.5` bpw), `(1 - Top1) / sqrt(KL) ~ 0.41-0.46`, and `(1 - Top_p) / KL ~ 0.29-0.33`.
  - Native CUDA `patches/stc2_walsh_gemv.cu` (`STC2-Walsh`, zero float multiplies in inner loop, `max_abs_err = 2.384e-7`) hits `6.82 ms` (`147 tok/s` linear decode) across all 36 `Qwen3-4B` layers on RTX 3090 (`1.31x` faster than native CUDA `q4_0`, `3.98x` faster than cuBLAS FP16). Residual-stream `Q_butterfly` absorption verified exact (`rel_err = 1.335e-6`, zero online rotations on 6/7 projections). Dynamic `down_proj` sparse HBM skip saves 50-65% HBM traffic at `0.013-0.044` KL.
  - Recursive bound (Sec. 7): `recursive_self_compression_bound` + `recursive_self_compression_fixed_point` (conditional on stated `sqrt(KL)` triangle hypothesis; helper `sqrt_four_rpow_neg`). Count then **309 theorems**.
  - Tiled packed GEMM formalization (Sec. 8, before kernel implementation): `walsh_batched_gemm_eq` (shared packed weights serve all rows), `dot_sum_split` (split-K additivity), `orthogonal_dot_invariance` (in-kernel RHT staging), `gauge_absorb_input` + `orthogonal_comp` (residual gauge), `packed_traffic_dominance` + `weight_reuse_traffic_dominance` (streaming traffic Pareto chain `36/128 < 2 < 8` B/w). Count then **316 theorems**.
  - Speculative decoding formalization (Sec. 9, before implementation): `spec_expected_tokens_eq` (geometric expected tokens), `spec_expected_mono`, `spec_expected_bounds` (`E` in `[1, k+1]`), `spec_speedup_mono`, `spec_optimal_depth_exists`, `spec_acceptance_of_kl` (conditional on measured `1-alpha <= c1*sqrt(KL)` law hypothesis + KL wall). Count then **322 theorems**.
  - Mixed-bit allocation (Sec. 10, Lean-first per user direction): `onebit_term_eq`, `onebit_sign_distortion_expand`, `onebit_sign_optimal` (exact 1-bit sign distortion `‖x‖²-2α∑|x|+dα²`, optimal scale `(∑|x|)/d`, factor `δ₁(x)=1-(∑|x|)²/(d‖x‖²)`), `successive_refinement_eq` (ideal two-stage = direct, rate-additive), `residual_vs_direct_iff` (residual beats direct iff `δ₁·c₂·4^{R₁} < c_dir`), `onebit_residual_vs_direct`. Count now **327 theorems**, zero sorrys, standard axioms. Empirical (Turbo 2b family): Gaussian `δ₁=0.3605` (theory `1-2/π`), Qwen3 hidden L12 `δ₁=0.9553`, post-SiLU `δ₁=0.6303`; predicted matched-rate residual/direct distortion `1.44x / 3.54x / 2.56x` worse. Conclusion: no discrete 1-bit stage; continuous-rate direct coding on the wall dominates, residual staging only via cheap sparse-support first stage (Morphism A). Documented in `docs/riemannian_auto_compression.md` Sec 3.8.
  - Self-distilled speculative experiment (draft = STC2 checkpoint §3.6, target BF16, cache-based greedy verify, 160-tok WT prompt, 96 gen): implied free-running per-token acceptance `alpha ≈ 0.79-0.81` (above teacher-forced Top-1 0.66, draft-trajectory agreement effect), tok/cycle `3.20 (k=4)` / `4.57 (k=8)` matching Sec. 9 geometric prediction; output identical to plain target greedy up to BF16 tie flips across kernel shapes (one run 96/96 exact); HF wall-clock slower (draft step 70 ms vs target 30 ms, butterfly Triton launches dominate; kernel time ~11 ms). Sign-cache fix in `apply_q_butterfly` (RNG regeneration per call removed, draft step 108 -> 69 ms). Engine-loop projection with gauge-absorbed draft: `c ≈ 0.4`, speedup ≈1.2x at k=4. Next levers: layer-truncated draft (c ≈ l/L), gauge absorption at pack time, fused engine loop.
  - Live zero-dataset CLI (`stcquant/auto_compress.py`, `scripts/auto_compress_llm.py`, `patches/strata_stc2_weights.hpp`): self-sample 4,096 tok in 8.0-8.2 s, compress 252 linears in 118.8 s (vectorized decoder; 226.8 s scalar), linear `7.267 -> 1.022 GB`, VRAM `8.04 -> 1.81 GB`, held-out WT103 PPL `17.3363` / KL `0.65774` / Top-1 `65.90%` (total checkpoint `1.800 GB` incl. BF16 tied embed). Coherent live generation; script tok/s is prefill-sweep dominated (see next bullet).
  - Kernel convention fix (2026-12-14): committed `stc2_walsh_gemv.cu` fed bit0 instead of Gray `tau = bit0 xor bit1` to `hom_t8` and swapped comb state/sign bytes vs `_build_hom8_tables`; both kernels fixed (tau8, next-state low byte, neg mask `ym xor a8`). Corrected re-benchmark (kernel-only, pre-rotated fp16): 36-layer sum `6.20 ms` (161 tok/s linear-only) vs FP16 GEMV `12.53 ms`; full module batch-1 forward `22.85 ms` (per-linear Triton RHT launch ~50-70 us dominates decode). `absorb_residual_q_butterfly` fixed for non-uniform final-norm gamma (absorb into `lm_head`, untie by snapshot clone; tied+untied exact at ~1e-6). Vectorized `_decode_stc2_block_vectorized` is bit-exact vs `decode_to_float` (0.0) and 4.3x faster per block. Prefill was slow via per-call FP32 dequantize sweep (6,624 blocks, ~1e6 launches, 14.5 GB FP32 write+reread vs 1.022 GB packed); platonic fix implemented after Sec. 8 Lean formalization: `launch_stc2_walsh_lut_rht` (in-kernel block-128 RHT staging, decreasing-stride FWHT, module batch-1 sum `22.85 -> 10.19 ms`, 98 tok/s linear-only vs FP16 83) and `launch_stc2_walsh_lut_batched` (128 rows x 8 activation rows/block, packed words decoded once per tile; gate S=2048 prefill `25.17 ms` vs `85.2 ms` dequant sweep for that linear alone; batched-vs-dequant err <=1.3e-3). Tensor-MMA packed-tile GEMM and live residual-gauge wiring remain future work. Documented in `docs/riemannian_auto_compression.md` Sec 3.6/4.2/4.3. Tests: `scripts/test_sstcq.py` all PASS (12 PASS lines, no FAIL).
  - Hyper-optimization step 1+2 (2026-12-14): plane-SoA v2 kernel templated with optional in-kernel RHT (`launch_stc2_walsh_v2[_rht]`), wired into `STC2WalshLinear` (`layout="v2"`, `_mags_to_planes`/`_planes_to_mags`/`_decode_v2_block_vectorized`, tuned split-K target ~512 blocks cap 16; `auto_compress_causal_lm` packs v2). Module batch-1 sum `9.72 ms` (Python launch floor dominates; kernel-only gains 1.15-1.28x at tuned splits, 287-308 GB/s). Strata-side kernel `strata::kernels::stc2_gemv[_rht]` + `stc2_gemv_parity` added in `external/strata-src` (engine idiom, scalar trellis reference, worst rel err `1.6e-6` PASS; built standalone with nvcc sm_86, CMake target registered in `strata_gpu_engine.cmake`); patch exported as `patches/strata_stc2_gemv.diff` (444 insertions, 4 files). Remaining: Strata pack loader/dispatch for STC2 tensors, engine speculative draft source, layer-truncated draft.
  - Standalone C++ engine prototype (`patches/stc2_engine/engine.cu` + `scripts/export_stc2_sidecar.py`): single-file CUDA decode engine over the exported sidecar (plain identity-Hessian STC2 v2 pack, 1.7 GB; signs dumped exactly as generated). Stage-by-stage debug dumps vs Python plain-pack model isolated a $1/\sqrt{512}$ constant typo (16x butterfly scale error, fixed); after fix: embed/norm/butterfly/q/layer0 outputs match Python to rounding, teacher-forced argmax agreement `141/160 = 88.1%`, gen agreement `29/32`. Speed: `38-44 tok/s` initial → `89.3` (warp-per-row lm_head) → `94.0` short / `75.2` long-context (warp-per-head attention; cooperative fused butterfly neutral). `--gauge` exporter mode (pack-time residual absorption, untied lm_head chunk, no online butterfly on q/k/v/gate/up): `104.4 / 81.6 tok/s`, engine tracks Python gauge pack teacher-forced (7/8 first positions); gauge plain pack is a different quantization draw (46% agreement vs plain pack, worse free-running stability in both implementations), plain sidecar remains reference. Versus HF harness STC2 generation (9.0 tok/s) the engine is ~10x faster; versus HF BF16 (33.6 tok/s) ~3x. Remaining: CUDA-graph step capture (~830 launches/token), Hessian-quality pack in engine format, Strata loader/dispatch + speculative draft source, layer-truncated draft.
