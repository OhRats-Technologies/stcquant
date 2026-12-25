# Water Research & Engineering Handoff

> "Water takes the shape of the memory that holds it, and gives back every drop where the curvature is steepest."

## Current State (Water-v2)

Water compresses any LLM or multimodal text backbone to an arbitrary continuous GPU VRAM
budget with one Lagrange multiplier (`lean/Water/Allocation/Lagrangian.lean`, `EnergyDensity.lean`),
pairing Hadamard preconditioning with fixed-rate 2D Bitshift-Trellis LUT (`1.0-4.0 bpw`) and
clipped scalar RHT (`5.0-8.0 bpw`) Tensor Core kernels synthesized on demand via NVRTC
(`water/codecs/codegen.py`, `water/codecs/trellis2d.py`), plus lossless `16.0 bpw` BF16 passthrough and
bit-plane KV cache compression (`water/kv/bitplane.py`, `water/planning/kv_math.py`).

- **Pure functional math core:** `water/planning/rd_math.py`, `water/planning/kv_math.py`, `water/planning/size_math.py`
  (single source of truth; re-exported from `water/__init__.py`).
- **Unified composable runtimes:** `water/unified_runtime.py`, `water/runtime/model_loader.py`,
  `water/runtime/generic_runner.py` (`flat_flash_decode_graph` with vertical `QKV`/`Gate+Up` fusion,
  `forward_from_rmsnorm` prologue, and `residual=` epilogue), plus first-party fused runners
  for `Qwen3.5` (`water/qwen3_5_runner.py`), `LFM3/d1-Omni` (`water/lfm3_runner.py`),
  `Muse-Glimmer-1.5` (`water/serving/muse.py`), `Qwen4-35B-A3B` (`water/models/qwen4_runner.py`),
  and `NemoChonk-Nano-95B` (`water/models/nemochonk_runner.py`, about 165 decode steps/s at short context, 155 at 16k).
- **Published unified Hugging Face repos (`OhRats/*-Water`):** `MiniCPM5-2B-Water`,
  `LFM3-Omni-2B-Water`, `d1-Omni-2B-Water`, `Qwen3.5-9B-Water`, `Muse-Glimmer-1.5-30B-Water`,
  `Qwen4-35B-A3B-Water` (with `Qwen3.5-{0.8B,2B,4B}-Water` onboarding).
- **Preprint:** `paper/main.tex` / `paper/main.pdf` (*Water: Optimal Mixed-Precision
  Quantization for Large Language Models*, 8 pages, zero warnings).

## Open Work

1. **SealKV comparison.** Run the KV bit-plane codec under SealKV's protocol (Qwen3-8B and
   GPT-OSS models, their task suites, vLLM decode throughput at 64K) and build the fused
   XOR plus popcount decode-attention kernel.
2. **Async pinned-host DMA staging ring for >VRAM models.** Extend `--cpu-embed` with a
   4-slot asynchronous pinned-host DMA ring to stage spilled cold projections or routed
   experts on 12-16 GB GPUs without stalling decode.
3. **NemoChonk-95B long-context KL eval.** The 4-head sparse indexer now runs past 2048
   tokens (`water/models/nemochonk_dsa.py`, activations in BF16 where the reference rounds to FP8).
   Record a matched held-out KL/Top-1 JSON beyond 2048 tokens against the MXFP4 reference.
4. **Muse-Glimmer-1.5-30B `2.5b` (12 GB tier).** Pack and publish `2.5b` (`~7.6 GiB` GPU
   weights with `--cpu-embed`) for 12 GiB cards.

5. **NemoChonk kernels.** Ranked next steps and the hardcoded constants to remove are in
   [NEMOCHONK_KERNELS.md](NEMOCHONK_KERNELS.md).

6. **Metal backend.** Muse-Glimmer-1.5-30B `3.0b` runs natively on a 16 GB M5 with DFlash-2 drafting and a K4V2 cache; its logits
   match the CPU reference with an exact cache. opencode completes a small coding task. A short file edit decodes at 56.7 tok/s,
   the same at 256k tokens at 15.5; a cold 256k prompt takes 75 minutes. MiniCPM5-2B decode,
   prefill and chat work. The CUDA checks of the backend split are open, with no NVIDIA GPU available. See [METAL.md](METAL.md).

## Required Checks

- `PYTHONPATH=. .venv-qwen4/bin/python tests/test_water.py` (codec, RHT, rANS round-trip)
- `PYTHONPATH=. .venv-qwen4/bin/python -m water.planning.hw_bench --check` (all 19 synthesized dense + MoE kernels parity + HBM calibration)
- `export PATH="$HOME/.elan/bin:$PATH" && ./scripts/verify_lean.sh` (147 theorems, zero `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only)
