<p align="center">
  <a href="https://stcquant.ohrats.party">
    <img src="site/assets/banner.png" alt="STCQuant" width="100%" />
  </a>
</p>

<h1 align="center">STCQuant</h1>
<p align="center">
  <strong>Exact Quantization with Spherical Tail-Biting Trellis Codes</strong>
</p>

<p align="center">
  <a href="https://stcquant.ohrats.party"><img src="https://img.shields.io/badge/website-stcquant.ohrats.party-c45b2c.svg" alt="website" /></a>
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/preprint-PDF-2e6da4.svg" alt="preprint" /></a>
  <a href="https://ohrats.party/blog/stcquant/"><img src="https://img.shields.io/badge/blog-ohrats.party-6c5ce7.svg" alt="blog" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green.svg" alt="license" /></a>
  <a href="STCQuant/"><img src="https://img.shields.io/badge/proofs-Lean%204-5b4b3a.svg" alt="Lean 4" /></a>
</p>

Online, lookup-table-free vector and KV-cache quantization built by mapping integer sequences onto closed-loop trellis paths inside a $D$-dimensional Euclidean sphere. No offline training, no dataset calibration, and fused GPU FlashDecode that runs faster than uncompressed FP16 attention at long context.

By Fernando Nogueira and Noah Sprenger (OhRats Technologies, University of Ottawa). *Preprint (work in progress):* [`paper/main.pdf`](paper/main.pdf).

---

## Results

<p align="center">
  <img src="paper/social/01_pareto.png" alt="KV-Cache Compression vs. Error" width="49%" />
  <img src="paper/social/05_flashdecode.png" alt="Fused FlashDecode Latency" width="49%" />
</p>

Matched deployed GPU byte footprints on a single RTX 3090 (`D=128`, GQA-4, FP16; Qwen3-4B 8K WikiText-103 KL / PPL):

| Method | Bytes / vec (bits/coord) | NMSE | 8K KL / PPL | Encode (128 tok) | 32K Decode vs. FP16 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Native FP16 SDPA | `256 B` (`16.00`) | `0.0000` | `0.0000 / 10.388` | - | `1.00x` |
| KVarN 2b | `36 B` (`2.250`) | `0.2458` | `0.0611 / 10.891` | `2.562 ms` | `0.48x` |
| **STCQuant 36 B** | **`36 B` (`2.250`)** | **`0.0905`** | **`0.0553 / 10.681`** | **`0.542 ms`** | **`1.54x`** |
| **STCQuant 40 B** | **`40 B` (`2.500`)** | **`0.0651`** | **`0.0299 / 10.673`** | **`0.237 ms`** | **`1.58x`** |
| **STCQuant 48 B** | **`48 B` (`3.000`)** | **`0.0329`** | **`0.0151 / 10.425`** | **`0.275 ms`** | **`1.58x`** |
| KVarN 3b | `52 B` (`3.250`) | `0.0450` | `0.0068 / 10.438` | `>2.56 ms` | `<0.48x` |

Full synthetic Gaussian sweeps, OpenAI `text-embedding-3-large` retrieval (1536D), Llama-3.1-8B KV-cache evaluations, and ablation tables are in [`paper/main.pdf`](paper/main.pdf).

## Quick Start

```python
import torch
from stcquant import SphericalTrellisQuantizer, make_rht_signs

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(1024, 128, device=device)
signs = make_rht_signs(128, seed=2026, device=device)

quant = SphericalTrellisQuantizer(nu=6, device=device)
x_mse = quant.quantize(x, rate_bpe=3.0, mu=0.0, signs=signs)          # MSE-optimal
x_ip  = quant.quantize(x, rate_bpe=3.0, mu=float("inf"), signs=signs) # Unbiased inner product
```

## Verify & Reproduce

```sh
# Python + Triton test suite
python scripts/test_sstcq.py

# Machine-checked Lean 4 proofs (zero sorrys, standard axioms only)
./scripts/verify_lean.sh

# Benchmark suites (RTX 3090)
python benchmarks/bench_canonical_sstcq.py
python benchmarks/bench_modern_baselines.py
```

## Repository Layout

- `stcquant/` - Core library (`trellis.py`, `ball_codec.py`, `conformal.py`, `quantizer.py`, `triton_kernels.py`, `fused_attention.py`).
- `STCQuant/` - Formally verified Lean 4 proofs.
- `benchmarks/` - Synthetic, OpenAI retrieval, LLM KV-cache, and GPU latency benchmarks.
- `paper/` - LaTeX preprint (`paper/main.tex`, `paper/main.pdf`) and figure generation scripts.
- `site/` - Project landing page (`https://stcquant.ohrats.party`).

## Citation

If you use STCQuant in your research, see [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@misc{nogueira2026stcquant,
  title  = {STCQuant: Exact Quantization with Spherical Tail-Biting Trellis Codes},
  author = {Nogueira, Fernando and Sprenger, Noah},
  year   = {2026},
  note   = {Preprint. Work in progress.},
  url    = {https://github.com/OhRats-Technologies/stcquant}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE).
