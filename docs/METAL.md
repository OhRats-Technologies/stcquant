# Metal backend (work in progress)

Status on 2026-12-23, branch `metal-backend`. Test model: `MiniCPM5-2B-Water/4.0b` on an Apple M5 (8 GPU cores, 16 GB).
**End-to-end parity is not confirmed yet. Do not merge or quote speeds.**

## Layout

- `water/codec_emit.py`: codec ladder, pack layout and bit-stream emission, shared by all targets.
- `water/targets/base.py`: backend interface (compile, buffers, launch, graph and replay, memory probe).
- `water/targets/cuda*.py`: the previous CUDA path. `water/codegen.py` re-exports it for existing callers.
- `water/targets/metal.py`, `kernels/metal_host.mm`: native Metal host, called through ctypes.
- `water/targets/metal_synth.py`: Metal kernels. GEMV and RHT are split into input stage, core and output stage.
- `water/targets/metal_bench.py`: measured bandwidth and launch shapes, cached per device.
- `water/metal_decoder.py`: launch list and decode loop. Torch is used only while loading.
- `water/cpu_reference.py`: float32 oracle that shares no kernel source with the targets.

## Measured

- Generated CUDA source is byte-identical for all 10 rates (`scripts/test_targets.py`); `kernels/*.cu` are unchanged.
- The reference decoder's error against the original BF16 weights matches `CODEC_SPECS` to within about 10% at the
  seven rates in the pack, one tensor per rate.
- All 52 kernel checks passed (`scripts/test_metal_kernels.py`). They predate the `rmsnorm` fix below, and no check
  covers the standalone `rmsnorm` kernel.
- Preliminary: M5 copy and read bandwidth about 128 GB/s; GEMV about 124 GB/s at 4.0 bpw and 65 to 98 GB/s at 2.5
  and 3.0 bpw. Downloads ran during part of this, so re-measure on an idle machine.

## Open

1. **Parity.** The last full run failed: mean KL 0.0125 nats over 256 tokens against a 0.001 limit set in advance.
   Float32 accumulation, RHT output and KV cache did not change it, so precision is not the cause. `rmsnorm` then
   turned out to read `eps` from an unbound buffer slot. That is fixed. With the fix, models truncated to 1 to 40
   layers stay within 0.8% relative logit error on 48 tokens. The full 42-layer, 256-token check was not rerun.
2. **Speed.** One unwarmed run gave 38 tok/s, well below what the kernel timings suggest. Not investigated.
3. Repeat the staged against unstaged GEMV comparison when idle; the first one was too noisy at 4.0 bpw.
4. Save the unfused baseline and the MLX 4-bit comparison to `benchmarks/results/`. Then add measured fusion.

## Unverified on CUDA (needs the RTX 3090)

- `PYTHONPATH=. .venv-qwen4/bin/python scripts/test_water.py`
- `PYTHONPATH=. .venv-qwen4/bin/python -m water.hw_bench --check`
- `CudaBackend` in `water/targets/cuda.py` has never been run.

## Running on a Mac

`water/` and `Water/` share one folder on a case-insensitive disk, so imports need `PYTHONCASEOK=1`:

```bash
export PYTHONCASEOK=1 PYTHONPATH=.
python scripts/test_targets.py
python scripts/test_metal_kernels.py --pack-dir <pack>
python scripts/bench_metal.py --pack-dir <pack> --work-dir <dir> --tune --reference --parity
```

Side finding: `rel_mse` in `pack_report.json` is an estimate (`scripts/pack_trellis2d.py:348`), not a measurement.
