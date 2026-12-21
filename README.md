<h1 align="center">Water</h1>

<p align="center">
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/preprint-PDF-2e6da4.svg" alt="preprint" /></a>
  <a href="https://huggingface.co/OhRats"><img src="https://img.shields.io/badge/Hugging%20Face-OhRats-e07a38.svg" alt="Hugging Face" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green.svg" alt="license" /></a>
  <a href="Water/"><img src="https://img.shields.io/badge/proofs-Lean%204%20(147)-5b4b3a.svg" alt="Lean 4" /></a>
</p>

Water compresses the weights of a large language model to any continuous byte budget with
one Lagrange multiplier, pairing Everett's optimal bit allocation with warp-parallel 2D
Bitshift-Trellis LUT Tensor Core kernels (`1.0` to `8.0` bpw dense & 3D MoE, plus lossless
`16.0` bpw BF16 passthrough) and bit-plane KV compression. For the mathematical formulation
and formally verified theorems, see the [preprint](paper/main.pdf) and [`Water/`](Water/).

## Results

<p align="center">
  <img src="docs/assets/fig_wall.png" alt="Fisher KL prediction accuracy and RTX 3090 fused decode throughput" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/fig_kv.png" alt="KV cache bit-plane vs scalar INT quantization (17.8x lower KL at 2.41 bpw)" width="72%" />
  <br />
  <sub><b>KV cache compression (Qwen3-4B, 4 x 4,096 WikiText-2 tokens):</b> Water bit-plane vs matched scalar INT under the same 128-token sink + 256-token window frame (17.8x lower KL at 2.41 stored bits/value).</sub>
</p>

| Model Family | Published Quants | RTX 3090 Decode |
|---|---|---:|
| [OhRats/d1-Omni-2B-Water](https://huggingface.co/OhRats/d1-Omni-2B-Water) | `4.0b` - `8.0b` | **334 tok/s** |
| [OhRats/LFM3-Omni-2B-Water](https://huggingface.co/OhRats/LFM3-Omni-2B-Water) | `4.0b` - `8.0b` | **333 tok/s** |
| [OhRats/MiniCPM5-2B-Water](https://huggingface.co/OhRats/MiniCPM5-2B-Water) | `4.0b` - `8.0b` | **209 tok/s** |
| [OhRats/Qwen3.5-9B-Water](https://huggingface.co/OhRats/Qwen3.5-9B-Water) | `3.0b` - `8.0b` | **113 tok/s** |
| [OhRats/Muse-Glimmer-1.5-30B-Water](https://huggingface.co/OhRats/Muse-Glimmer-1.5-30B-Water) | `3.0b` - `6.0b` | **100 tok/s** (w/ DFlash-2) |
| `NemoChonk-Nano-95B` (512-expert MoE) | `m1.5d4.0` (`19.2 GiB` VRAM) | **106 tok/s** |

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
