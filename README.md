<h1 align="center">Water</h1>

<p align="center">
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/preprint-PDF-2e6da4.svg" alt="preprint" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green.svg" alt="license" /></a>
  <a href="Water/"><img src="https://img.shields.io/badge/proofs-Lean%204-5b4b3a.svg" alt="Lean 4" /></a>
</p>

Water compresses the weights of a large language model to a byte budget with one
Lagrange multiplier. Every tensor, routed expert and lookup table chooses its own
operating point (prune, store exactly, or code with an entropy-constrained trellis code)
at a shared slope weighted by its measured Fisher sensitivity. A route-flip term handles
the discontinuity of top-k routing. No external calibration data enters: sensitivities
come from the model's own predictive distribution and its own weights. The same
allocation rule assigns bits across layers and between keys and values in a bit-plane
KV-cache codec.

## Results: Qwen4-35B-A3B

<p align="center">
  <img src="benchmarks/results/qwen4_water_wall.png" alt="Water vs Unsloth UD GGUF on Qwen4-35B-A3B" width="100%" />
</p>

Matched protocol: rows 1024 to 2046 of two 2,048-token WikiText-103 windows, KL and
top-1 agreement against the same stored BF16 reference logits that `llama-perplexity`
scores the Unsloth UD GGUF files against. Sizes count every byte of the text model:
codes, tables, scales, bases and the uncompressed remainder.

| Water tier | Size (GB) | KL | Top-1 | Unsloth tier with higher KL and lower top-1 | Size (GB) | KL | Top-1 |
|---|---:|---:|---:|---|---:|---:|---:|
| Water-10G | 10.19 | 0.1449 | 84.51% | UD-IQ2_XS | 24.47 | 0.1730 | 82.84% |
| Water-13.94G | 14.32 | 0.0805 | 88.22% | UD-Q2_K_XL | 27.68 | 0.1084 | 86.41% |
| Water-16.5G | 17.13 | 0.0581 | 89.69% | UD-Q3_K_XL | 30.88 | 0.0657 | 89.20% |
| Water-20.59G | 20.84 | 0.0421 | 91.40% | UD-Q4_K_XL | 36.24 | 0.0435 | 90.47% |
| Water-30.4G | 30.71 | 0.0315 | 92.47% | UD-Q6_K_XL | 52.21 | 0.0320 | 91.89% |
| Water-34.4G | 34.65 | 0.0251 | 92.82% | UD-Q8_K_XL | 62.29 | 0.0261 | 92.81% |

Two BF16 forwards on different kernels already differ by KL 0.0242 and top-1 93.35% on this
protocol, so tiers at 34.6 GB and above sit at that floor. Raw data:
[`qwen4_water_wall.json`](benchmarks/results/qwen4_water_wall.json),
[`qwen4_baselines.json`](benchmarks/results/qwen4_baselines.json).

## Method

1. **Sensitivity.** For each unit (dense tensor, each expert's projections, the Engram table),
   an isotropic weight-noise probe with routing frozen measures the Fisher trace
   `tr(F_uu)` on token contexts sampled from the model. The BF16 rounding floor is subtracted.
2. **Route flips.** Top-k routing is discontinuous, so a probit model
   `sum_L a_L mean_t Phi(-m_tL / sqrt(S_L(D)))` adds the expected flip loss; router margins
   and error transfer `G` are measured, and one flip-to-KL constant is fitted.
   Majorize-minimize tangent steps turn it into per-unit effective weights.
3. **Allocation.** One multiplier `mu`: each unit independently minimizes
   `w_u * squared_error + mu * bits` over its operating set. Total bits fall monotonically
   in `mu`, so bisection meets any byte budget.
4. **Codec.** 256-state (`nu = 8`) entropy-constrained trellis-coded quantization with
   Ungerboeck coset partitioning, after a full-row randomized Hadamard transform or an
   FP16 KLT basis, coded with conditional rANS and verified bit-exact on the GPU.

## Layout

- `water/`: ECTCQ-rANS archival codec (`codec.py`, `pack.py`, `engine.py`, `plan.py`),
  unified 2D Bitshift-Trellis LUT Tensor Core runtime (`trellis2d.py`), DFlash-2
  block-diffusion drafter (`dflash2.py`), RHT (`rht.py`), KV bit-plane codec
  (`bitplane.py`), and Qwen4 streaming harness (`qwen4.py`).
- `kernels/`: CUDA sources compiled at runtime with NVRTC (`ectcq.cu`, `rans.cu`,
  `trellis2d.cu` with fused shared-memory RHT + FP16 `mma.sync`) and the lossless BF16
  coder (`lossless_bf16_pack.cpp`).

## Serving (Water Trellis2D + DFlash-2)

Pack a dense or MoE checkpoint (`2.0`, `2.5`, `3.0`, `4.0` bpw Fisher-allocated 2D Bitshift-Trellis LUT
with 1-sided RHT, vertical QKV+Gate / Gate+Up fusion, and direct-BF16 epilogues) and serve with
CUDA-graphed `TREE16` DFlash-2 speculative decoding and cuBLAS FP16-accumulation prefill.
On a single RTX 3090 (`16.16 GB` steady VRAM), `Muse-Glimmer-1.5-30B` (`trellis2d-12g`, `3.677 bpw`,
`2x2048` WikiText-2 KL `0.04195`, Top-1 `91.69%`, Top-5 `99.76%`) reaches **`1,523.6 tok/s` prefill**
and **`124.7 tok/s` live coding decode** (`tau = 5.05`, OpenAI-compatible HTTP API).

```bash
PYTHONPATH=. .venv-qwen4/bin/python scripts/pack_trellis2d.py \
    --model-dir /models/Muse-Glimmer-1.5-30B \
    --out-dir /path/to/trellis2d-12g --target-gb 11.8 \
    --sensitivities /path/to/sensitivities.json --act-rms /path/to/act_rms.npz \
    --skip-regex "vision_tower|vision_adapter|vision_projection" --exclude "embed_tokens"

PYTHONPATH=. .venv-qwen4/bin/python scripts/serve_water.py \
    --model-dir /path/to/trellis2d-12g \
    --draft-dir /path/to/dflash2-trellis2d-3bpw \
    --host 0.0.0.0 --port 8000
```
- `benchmarks/`: runners and raw results. See [benchmarks/README.md](benchmarks/README.md).
- `scripts/`: unit statistics, slope calibration, Hugging Face jobs, tests, Lean audit.
- `Water/`: Lean 4 proofs of the allocation, codec, routing and KV results.
- `paper/`: preprint source and figure generation.
- `docs/`: [research handoff](docs/README.md), [negative results](docs/DEAD_ENDS.md),
  [theory notes](docs/PHILOSOPHY.md).

The previous project (spherical trellis codes, bit-plane weight codecs, runtimes and
papers) is preserved at the git tag `stcquant-archive`.

## Verify

```bash
PYTHONPATH=. .venv-qwen4/bin/python scripts/test_water.py
```

```bash
./scripts/verify_lean.sh
```

## Citation

See [`CITATION.cff`](CITATION.cff).
