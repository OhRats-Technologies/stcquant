---
name: onboard-new-model
description: End-to-end checklist for onboarding any new LLM or multimodal architecture (e.g. Gemma-12B, Gemma-3n-E4B, Mistral, Qwen, LFM) into Water: structural audit, Fisher calibration, canonical packing, first-party fused CUDA-graph runtime, held-out KLD/Top-1/speed verification, and unified Hugging Face publishing.
---

# Onboarding a New Model to Water

Use this procedure whenever adding a new model family (including unseen architectures) so that byte accounting, KLD/Top-1 predictions, fused decode speed, server VRAM estimates, and Hugging Face releases are all accurate and provably calibrated.

## Architecture & Code Quality Principles

Keep the codebase decoupled, composable, and fast:
- **Pure functional math core:** All rate-distortion, SNR, Shannon gap, Everett gain, KKT gap, Pinsker bound, decode roofline, and KV sizing formulas live as stateless, side-effect-free functions in `water/planning/rd_math.py`, `water/planning/kv_math.py`, and `water/planning/size_math.py` (re-exported cleanly from `water/__init__.py`). Never duplicate or inline formulas in runners, servers, or scripts.
- **Extend the shared decoder first:** `water/runtime/decoder.py` runs every model made of attention, gated delta, short convolution and gated MLP layers. A family that only renames its modules is one row of `LAYOUTS` in `water/runtime/decoder_layout.py`. A new kind of layer is one mixer class with its state, plus its kernel in `kernels/decoder.cu`, sized by `#define`s. It then gets chunked prefill, CUDA graphs, fused norms and prefix reuse without more code.
- **Thin, modular files:** Keep each model adapter and kernel module focused and under ~500 lines; isolate architecture-specific kernels (e.g., GDN, GDP, short-conv) from generic graph capture, loading, and HTTP serving.

## Stage 1: Structural Scout & Preflight Audit (Zero GPU)

1. **Inspect config and headers:**
   - Check `config.json` (or native `params.json`) and run `water/planning/size_math.py::scan_model_tensor_specs(model_dir)` and `water/planning/kv_math.py::read_model_kv_spec(model_dir)`.
   - Record architecture traits: dense vs MoE (`num_experts`, `num_experts_per_tok`), attention mix (full, sliding, GDN/GDP/short-conv), tied vs untied `lm_head`, and CPU-offloadable towers (vision, audio, MTP, PLE/ngram).
2. **Verify preflight math:**
   - If the model uses a non-HF config (like Mistral `params.json`), add support in `water/planning/kv_math.py::read_model_kv_spec` and `compute_gpu_weight_bytes` so GPU-resident VRAM excludes CPU-offloaded towers.
   - Verify `solve_water_allocation(model_dir, target_gib=...)` classifies every linear projection cleanly and determines the exact `--exclude` regex (e.g. `lm_head`, `vision|audio|mtp`).
   - Check `df -h / /home` before downloading or packing.

## Stage 2: Unbiased True Fisher Calibration

1. Run `scripts/pack/calibrate_fisher.py` on the **first half** of WikiText-2 (strictly disjoint from the held-out evaluation split):
   ```bash
   PYTHONPATH=. .venv-qwen4/bin/python scripts/pack/calibrate_fisher.py \
     --model-dir /path/to/model \
     --out-json ~/water_cal_out/<family>/<family>_fisher.json \
     --n-seqs 16 --seq-len 256 --mc-draws 2
   ```
2. Verify:
   - Unused vision/audio/MTP towers are offloaded to CPU during calibration and `.grad` is freed via `register_post_accumulate_grad_hook`.
   - Every quantizable linear tensor has a finite, non-zero Fisher energy `sens[name] = tr(F_g) * (||W_g||_F^2 / N_g^2)`.

## Stage 3: Canonical Multi-Rate Packing (`mode=4`)

1. **Canonical naming (mandatory, per `AGENTS.md`):**
   - Dense models: `<Model>-Water/<bpw>b` (standard Pareto frontier: `4.0b`, `5.0b`, `6.0b`, `8.0b`; include `3.0b` if Top-1 >= 80%).
   - MoE models: `<Model>-Water/m<moe>d<dense>` (e.g. `m1.5d4.0`, `m2.0d4.0`, `m3.0d4.0`, `m4.0d4.0`).
   - Never use `everett-low`, `everett-mid`, `everett-high`, `u3.0`, or GiB suffixes in published names.
2. Pack with `scripts/pack/pack_trellis2d.py --mode 4 --sensitivities <fisher_json>` (or a dedicated streaming packer for non-HF formats like MXFP4).
3. Verify:
   - Exact packed size matches `solve_water_allocation` within `< 0.01 GiB`.
   - Any Everett-protected `16.0b` tensors are preserved verbatim in `manifest["passthrough"]`.

## Stage 4: Loader Parity & First-Party Fused Runtime

1. **Bit-exact loader check:** Load a restored-BF16 / `16.0b` checkpoint through `water/runtime/model_loader.py::load_water_model` and confirm `max_abs_diff == 0.0` and `100.0%` Top-1 against native HF BF16. Fix any uninitialized `meta` buffers (such as prefixed RoPE `inv_freq`) via `_reinit_module_meta_buffers`.
2. **Fused CUDA-graphed decode path:**
   - Loading the model through `GenericWaterRunner` either works at full speed or raises `UnsupportedArchitecture` with the missing part. Add that part to the shared decoder.
   - Never catch that error to run transformers, `torch.compile` or a PyTorch forward instead. A slow path nobody asked for hides a missing kernel, and a wrong one hides a bug.
   - Write a separate runner only when the model does not fit a list of (mixer, MLP) layers, as with the routed experts and wide residual of NemoChonk. Look for its kernels in the existing runners before writing one, and size them by `#define`s so the next model can use them.
   - Add the family to `tests/test_decoder_cpu.py` and to `tiny` in `tests/check_decoder_gpu.py`; both build it with random weights and compare it with transformers.
3. **Decode parity gate:** Verify single-step and 8-step decode vs `forward_logits` (`cos >= 0.9998`, `top1 >= 7/8`, zero NaNs/Infs).

## Stage 5: Held-Out Calibration & Prediction Reconciliation

1. **Check `nvidia-smi` first** (one GPU job at a time; idle GPU for all speed measurements).
2. Run held-out evaluation on the **second half** of WikiText-2 (`4,088` tokens, or `2,046` for >24 GB offloaded BF16 references) against the BF16 reference:
   - **KL scaling:** Compare `meas_kl_nats` against `pred_kl_nats = 0.5 * sum_g E_g * RATE_MSE[r_g]`. Ratio should be `~0.75x - 1.30x` across `3.0..6.0b` and strictly decreasing with rate.
   - **Top-1:** Strictly monotonic from `~80%+` up to `96-98%+` noise floor at `8.0b`, obeying Pinsker's bound `1 - sqrt(KL / 2)` on in-distribution text.
   - **Speed:** Median of 3 x 128 CUDA-graphed decode steps vs `estimate_quant_preflight` (`< 10%` error).
3. **Hard safety rule:** If ANY bug compromises quality scores (NaN, wrong scale, zeroed buffer, dropped tensor, wrong sensitivity units), STOP, fix the root cause, DELETE all affected quants, and re-pack from scratch.
4. Save `benchmarks/results/<model>_calibration.json` with consistent text-only `disk_gib` across all packs and `bf16.disk_gib` populated.

## Stage 6: Unified Hugging Face Release & NVMe Deployment

1. Add the model family to `scripts/publish/publish_hf_water.py` as **one unified repo** (`OhRats/<Model>-Water`) with clean subfolders (`4.0b/`, `5.0b/`, `6.0b/`, `8.0b/`).
2. Generate dark OhRats `pareto.png` (showing ONLY published quants on consistent text-only GiB, with `BF16 reference: X.X GiB` in the subtitle) and a concise 5-column `README.md`.
3. Upload and verify (`scripts/publish/publish_hf_water.py --only OhRats/<Model>-Water --verify`).
4. Move the flagship quant physically onto NVMe (`/models/<Model>-Water-<rate>`) and verify `water_server` reports exact GPU-resident VRAM and enables `LOAD MODEL`.

## Stage 7: Verification & Git Hygiene

1. Run `py_compile` on touched files, `PYTHONPATH=. .venv-qwen4/bin/python tests/test_water.py`, and `PYTHONPATH=. .venv-qwen4/bin/python -m water.planning.hw_bench --check`.
2. If any Lean proof or math formula changed, run `./scripts/verify_lean.sh`.
3. Commit and push code and `benchmarks/results/*.json` cleanly to `origin/main` (never commit `third_party/` or model weights).
