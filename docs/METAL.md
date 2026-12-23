# Metal backend handoff

Written 2026-12-23. Branch `metal-backend`, not merged. Skill: [metal-backend](../.agents/skills/metal-backend/SKILL.md).
**End-to-end parity is not confirmed. Do not merge or quote speeds.**

## Goal

Agreed with the user. To resume in a clean session, paste this after `/goal`:

```text
Refactor Water so CUDA and Metal are both backends behind one interface, working on a Mac (M5), with
MiniCPM5-2B-Water/4.0b as the test model, then add measured kernel fusion on Metal. Keep all work already done.
Read docs/METAL.md first.

Done when:
1. codegen.py is split into a shared codec part and per-target code in water/targets/. The generated CUDA source
   is byte-identical before and after for every rate (SHA-256), and hand-written CUDA kernels are unchanged.
2. A backend interface covers compile, buffers, launch, graph/replay and memory probe. The CUDA backend wraps
   today's code path; the Metal backend is native Metal.
3. Metal kernels run the existing 4.0b pack without re-encoding. Each hot kernel is written as input stage,
   handwritten core and output stage, unless that measures slower. Each matches a CPU reference within a tolerance
   stated before the test.
4. MiniCPM5-2B decodes end to end on Metal with no torch in the decode loop. Logits are checked against the CPU
   reference. ms/token and GB/s (3-run medians) are reported against measured M5 copy bandwidth and MLX 4-bit on the
   same model. Save this unfused result as the baseline before starting step 5.
5. At model load, valid fusions of neighbouring kernels are proposed automatically and timed. One is kept only if the
   full decode step is faster than the baseline by more than the measured noise and the logits stay within the step 4
   tolerance. Choices are cached per model and device. Finding no faster fusion is a valid result: report it.
6. Tests that run without CUDA pass. Results are saved as JSON in benchmarks/results/. Every CUDA check still needing
   the 3090 is listed as unverified, with its command.

Constraints: hot loops handwritten per platform; no fusion kept without a measured win; no hidden constants; no
commits or pushes without asking; log failed approaches in docs/DEAD_ENDS.md.
```

| Step | State |
|---|---|
| 1 Codegen split | Done; `scripts/test_targets.py` passes |
| 2 Backend interface | Written; Metal works, `CudaBackend` has never run |
| 3 Metal kernels | Written; 52 checks passed before the `rmsnorm` fix; staged GEMV speed not settled |
| 4 End-to-end decode | Runs; parity, baseline and MLX comparison open |
| 5 Fusion | Not started |
| 6 Results and CUDA checks | No JSON saved yet |

## Host and artifacts

- Host: MacBook Air, Apple M5, 8 GPU cores, 16 GB unified memory, no CUDA. It is fanless, so watch for throttling.
- Target: `OhRats/MiniCPM5-2B-Water`, subfolder `4.0b`, one shard, 2,064,134,536 bytes.
- Baseline: `openbmb/MiniCPM5-2B-MLX`, 4-bit, group size 64. Excluded: MiniCPM5-1B and all other tiers.
- Weights read per token, projected from tensor shapes: 0.99 GB of projections plus 0.53 GB BF16 `lm_head`. This
  excludes KV, activations and the embedding table. At 128 GB/s the weights-only floor is about 12 ms per token.
- No background process is running. The `third_party/kernite` clone on the first Mac belongs to another session.

## Set up a machine

Needs macOS with Xcode command line tools (`xcrun metal`), `uv`, and about 5 GB of disk.

```bash
D=~/.cache/ohrats-water/metal-dev
uv venv --python 3.12 $D/venv
uv pip install --python $D/venv/bin/python torch numpy scipy safetensors transformers mlx mlx-lm
$D/venv/bin/python scripts/setup_metal_dev.py --dir $D
export PYTHONCASEOK=1 PYTHONPATH=. PY=$D/venv/bin/python PACK=$D/dl_pack/4.0b
$PY scripts/test_targets.py
$PY scripts/test_metal_kernels.py --pack-dir $PACK
$PY scripts/bench_metal.py --pack-dir $PACK --work-dir $D/work --tune --reference
```

Versions used: torch 2.16.0, MLX 0.33.0, mlx-lm 0.32.2. Launch shapes are cached per device in
`~/.cache/ohrats-water/metal_tuning_<device>.json`; tune again on a new machine.

## Code map

- `water/codec_emit.py`: codec ladder, pack layout, bit-stream emission. Shared by all targets.
- `water/targets/base.py`: the backend interface. `cuda*.py`: the previous CUDA path; `water/codegen.py` re-exports it.
- `water/targets/metal.py`, `kernels/metal_host.mm`: native host. `metal_synth.py`: kernels. `metal_bench.py`: tuning.
- `water/metal_decoder.py`: launch list and decode loop. `water/cpu_reference.py`: independent float32 oracle.

## Measured so far

From session logs on the M5; no JSON exists yet, so treat these as unverified until rerun.

- CPU reference against the original BF16 weights: relative MSE within about 10% of `CODEC_SPECS` at all seven rates in
  the pack (2.5 to 8.0), one tensor per rate.
- Copy and read bandwidth about 128 GB/s. Best GEMV: 65 GB/s at 2.5 bpw, 98 at 3.0, 113 at 3.5, 124 at 4.0 and 5.0,
  125 at 6.0, 130 at 8.0. The 2.5 figure was 83 in an earlier run, so re-measure it.
- `lm_head` 4.2 ms, attention 0.035 ms per layer at 1024 tokens, a 2048-point RHT about 6.5 us.

## Open bug: end-to-end parity

- **Symptom.** Mean KL 0.0125 nats and mean relative L2 0.048 over 256 tokens. Limits: 0.001 and 0.02, set in advance.
- **Ruled out.** Float32 accumulation, RHT output and KV cache, alone and together, left it at 0.0125. BF16 KV rounding
  inside the CPU reference costs only 0.000013.
- **Found and fixed.** `rmsnorm`, used before `lm_head`, read `eps` from an unbound slot. Not yet shown to be the cause.
- **After the fix.** Models truncated to 1, 2, 4, 8, 16, 24, 30, 34, 38 and 40 layers stay within 0.8% relative logit
  error on 48 tokens. 41 and 42 layers, and tokens past 48, were not checked.
- **If it still fails, suspect in order:** layers 41 and 42; growth with position past 48 tokens (cache, RoPE,
  attention); large activations in the fast-math `exp` of the SiLU stage.

## Next steps

1. **Parity.** `$PY scripts/bench_metal.py --pack-dir $PACK --work-dir $D/work --parity`.
   Pass: go to 2. Fail: `$PY scripts/scan_metal_layers.py --pack-dir $PACK --layers 40 41 42 --tokens 48`, then
   `--layers 42 --tokens 256`.
2. **Test gap.** Add an `rmsnorm` case to `scripts/test_metal_kernels.py` and rerun it. An `eps` large enough to
   change the result would have caught the bug.
3. **Speed.** One unwarmed run gave 38 tok/s (26 ms), while kernel timings project to about 16 ms. Run `--speed` on an
   idle machine. If the gap remains, compare `gpu_ms_per_token` with wall time to separate host from GPU cost.
4. **Staged GEMV.** Compare it with an unstaged version, interleaved and idle. The first 4.0 bpw comparison read 79
   against 88 GB/s with an interquartile range of 23. RHT was equal. Keep the faster form.
5. **Baseline.** `--parity --speed --mlx-dir $D/mlx4 --json benchmarks/results/minicpm5_2b_metal_m5.json`.
6. **Fusion.** Join one kernel's output stage to the next one's input stage at load, and time the whole step. RHT into
   GEMV is the obvious candidate, but each GEMV group would then need the full transform, so it may lose.

## Unverified on CUDA (needs the RTX 3090, `ferpc`)

- `PYTHONPATH=. .venv-qwen4/bin/python scripts/test_water.py`
- `PYTHONPATH=. .venv-qwen4/bin/python -m water.hw_bench --check`
- `CudaBackend` in `water/targets/cuda.py`: no test exists yet. Launch one synthesized kernel through it and through
  `get_synthesized_fn`, and compare outputs and replay time.

## Side findings

- `rel_mse` in `pack_report.json` is an estimate (`scripts/pack_trellis2d.py:348`), not a measurement.
- `water/targets/cuda_synth.py` is 983 lines, close to the 1000-line guard. Split it before adding to it.
