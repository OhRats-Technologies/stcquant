<h1 align="center">Water</h1>

<p align="center">
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/preprint-PDF-2e6da4.svg" alt="preprint" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green.svg" alt="license" /></a>
  <a href="Water/"><img src="https://img.shields.io/badge/proofs-Lean%204-5b4b3a.svg" alt="Lean 4" /></a>
</p>

> **Notice (Active Schema & Kernel Update):** Water's packed checkpoint schema, joint multi-rate MoE+dense allocator, and synthesized CUDA kernels are undergoing an active update. Previous Hugging Face weight packs and earlier benchmark charts have been taken offline / removed from this README so visitors do not download incompatible weights or rely on outdated numbers. Fresh checkpoints and matched benchmarks will be published once the updated packing and evaluation pass completes.
>
> For the mathematical formulation and formally verified theorems, see the [preprint](paper/main.pdf) and [`Water/`](Water/). The earlier STCQuant project is preserved at git tag `stcquant-archive`.

Water compresses the weights of a large language model to a byte budget with one
Lagrange multiplier. Every dense fusion group and routed MoE expert tensor chooses its own
operating point at a shared slope (using either zero-dataset structural energy density or
measured Fisher sensitivity + probit route-flip terms). The same allocation rule assigns
bits across layers and between keys and values in a bit-plane KV-cache codec.

## Method

1. **Allocation.** One Lagrange multiplier `mu`: each unit independently minimizes
   `w_u * squared_error + mu * bytes` over its operating set (`Water/Allocation/Lagrangian.lean`
   and `Water/Allocation/EnergyDensity.lean`). Total bytes fall monotonically in `mu`, so
   bisection meets any GPU VRAM budget.
2. **Preconditioning & Codecs.** K-FAC diagonal preconditioning + Randomized Hadamard
   Transform (RHT), paired with either:
   - **Serving runtime (`water/trellis2d.py` + `water/codegen.py`)**: zero-materialization
     2D Bitshift-Trellis LUT Tensor Core kernels (`2.0` to `4.0` bpw dense & 3D MoE, plus
     lossless `16.0` bpw BF16 passthrough) compiled on-demand via NVRTC.
   - **Archival codec (`water/codec.py`)**: 256-state (`nu = 8`) entropy-constrained
     trellis-coded quantization (ECTCQ) with conditional rANS.
3. **KV Cache (`water/bitplane.py`, `water/kv_math.py`)**: bit-plane KV compression with
   block-mean subtraction and automatic BF16 / Water K4V2 planning from model `config.json`.

## Layout

- `water/`: allocation (`size_math.py`), parametric CUDA kernel synthesizer (`codegen.py`),
  Trellis2D runtime (`trellis2d.py`), KV planner (`kv_math.py`), GPU micro-benchmark &
  parity diagnostics (`hw_bench.py`), ECTCQ-rANS codec (`codec.py`, `pack.py`, `engine.py`),
  and serving engine (`water/serving/`).
- `water_server/` & `web/`: zero-dependency Python webserver and Bun-built MPA web UI for
  inspecting models, calibrating local GPU kernels, packing checkpoints, and serving.
- `kernels/`: NVRTC CUDA sources (`ectcq.cu`, `rans.cu`, `trellis2d.cu`).
- `Water/`: Lean 4 proofs of the allocation, codec, routing, KV, and throughput roofline results.
- `paper/`: preprint source and figure generation.
- `docs/`: [research handoff](docs/README.md), [negative results](docs/DEAD_ENDS.md),
  [theory notes](docs/PHILOSOPHY.md).

## Verify

```bash
PYTHONPATH=. .venv-qwen4/bin/python scripts/test_water.py
PYTHONPATH=. .venv-qwen4/bin/python -m water.hw_bench --check
./scripts/verify_lean.sh
```

## Citation

See [`CITATION.cff`](CITATION.cff).
