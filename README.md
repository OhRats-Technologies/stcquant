<h1 align="center">Water</h1>

<p align="center">
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF-2e6da4.svg" alt="Paper" /></a>
  <a href="https://huggingface.co/OhRats"><img src="https://img.shields.io/badge/Hugging%20Face-OhRats-e07a38.svg" alt="Hugging Face" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-3fa97f.svg" alt="License" /></a>
  <a href="Water/"><img src="https://img.shields.io/badge/Lean%204%20Proofs-147%20verified-5b4b3a.svg" alt="Lean 4 Proofs" /></a>
</p>

Water compresses any LLM to an exact GPU memory budget using one Lagrange multiplier, Fisher-weighted mixed-precision allocation, and zero-materialization 2D Trellis Tensor Core kernels. It pairs formally verified rate-distortion bounds in Lean 4 with a bit-plane KV cache and a single-GPU OpenAI-compatible serving stack.

## Pre-Quantized Models

| Model Family | Published Quants | RTX 3090 Decode |
|---|---|---:|
| [OhRats/d1-Omni-2B-Water](https://huggingface.co/OhRats/d1-Omni-2B-Water) | `4.0b` to `8.0b` | **334 tok/s** (`4.0b`) |
| [OhRats/LFM3-Omni-2B-Water](https://huggingface.co/OhRats/LFM3-Omni-2B-Water) | `4.0b` to `8.0b` | **333 tok/s** (`4.0b`) |
| [OhRats/Qwen3.5-0.8B-Water](https://huggingface.co/OhRats/Qwen3.5-0.8B-Water) | `4.0b` to `8.0b` | **321 tok/s** (`8.0b`) |
| [OhRats/Qwen3.5-2B-Water](https://huggingface.co/OhRats/Qwen3.5-2B-Water) | `4.0b` to `8.0b` | **273 tok/s** (`4.0b`) |
| [OhRats/Qwen3.5-4B-Water](https://huggingface.co/OhRats/Qwen3.5-4B-Water) | `4.0b` to `8.0b` | **160 tok/s** (`4.0b`) |
| [OhRats/MiniCPM5-2B-Water](https://huggingface.co/OhRats/MiniCPM5-2B-Water) | `4.0b` to `8.0b` | **118 tok/s** (`4.0b`) |
| [OhRats/Qwen3.5-9B-Water](https://huggingface.co/OhRats/Qwen3.5-9B-Water) | `3.0b` to `8.0b` | **100 tok/s** (`4.0b`) |
| [OhRats/Muse-Glimmer-1.5-30B-Water](https://huggingface.co/OhRats/Muse-Glimmer-1.5-30B-Water) | `3.0b` to `6.0b` | **100 tok/s** (`3.9b`, DFlash-2) |
| [OhRats/Qwen4-35B-A3B-Water](https://huggingface.co/OhRats/Qwen4-35B-A3B-Water) | `m1.5d4.0` to `m4.0d4.0` | **49 tok/s** (`m3.0d4.0`) |
| [OhRats/NemoChonk-Nano-95B-Water](https://huggingface.co/OhRats/NemoChonk-Nano-95B-Water) | `m1.5d4.0` to `m4.0d4.0` | **106 tok/s** (`m1.5d4.0`) |

## Quick Start

Install the package from source (Python 3.10+ with CUDA and PyTorch):

```bash
git clone https://github.com/OhRats-Technologies/water.git
cd water
pip install -e .
```

Serve a packed model behind an OpenAI-compatible endpoint (add `--draft-dir` for DFlash-2 speculative decoding or `--cpu-embed` to pin token embeddings in RAM):

```bash
PYTHONPATH=. python3 scripts/serve_water.py --model-dir /path/to/model-water-4.0b --port 8000
```

Or launch the local web UI to inspect models, calibrate kernels, pack checkpoints, and manage serving:

```bash
PYTHONPATH=. python3 -m water_server
```

By default, the web UI listens on `http://127.0.0.1:8080`.

## How It Works

- **Everett allocation (`water/planning/size_math.py`, `lean/Water/Allocation/`):** A single Lagrange multiplier `mu` lets every tensor independently minimize `w_u * mse + mu * bytes`. Total size drops monotonically with `mu`, so bisection hits any target VRAM budget exactly.
- **2D Trellis LUT Tensor Core kernels (`water/codecs/trellis2d.py`, `water/codecs/codegen.py`, `kernels/`):** Weights are preconditioned with K-FAC scaling and a Randomized Hadamard Transform (RHT), then decoded directly inside warp-parallel NVRTC CUDA kernels (`1.0` to `8.0` bpw dense and 3D MoE, plus lossless `16.0` bpw BF16 passthrough) without materializing FP16 weights.
- **Bit-plane KV cache (`water/kv/bitplane.py`, `water/planning/kv_math.py`):** Block-mean-subtracted bit-plane KV compression pairs with automatic BF16 vs K4V2 memory planning derived from each model's `config.json`.

## Verification & Proofs

Run the codec tests, GPU kernel parity check, and Lean 4 axiom audit:

```bash
PYTHONPATH=. .venv-qwen4/bin/python tests/test_water.py
PYTHONPATH=. .venv-qwen4/bin/python -m water.planning.hw_bench --check
./scripts/verify_lean.sh
```

Read the full mathematical formulation in [`paper/main.pdf`](paper/main.pdf), browse all 147 verified theorems in [`lean/Water/`](lean/Water/), or check research notes in [`docs/README.md`](docs/README.md) and [`docs/DEAD_ENDS.md`](docs/DEAD_ENDS.md).

## License & Citation

Licensed under [Apache-2.0](LICENSE). Citation metadata is in [`CITATION.cff`](CITATION.cff).
