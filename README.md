<p align="center">
  <a href="https://stcquant.ohrats.party">
    <img src="site/assets/banner.png" alt="STCQuant" width="100%" />
  </a>
</p>

<h1 align="center">STCQuant</h1>

<p align="center">
  <a href="https://stcquant.ohrats.party"><img src="https://img.shields.io/badge/website-stcquant.ohrats.party-c45b2c.svg" alt="website" /></a>
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/preprint-PDF-2e6da4.svg" alt="preprint" /></a>
  <a href="https://ohrats.party/blog/stcquant/"><img src="https://img.shields.io/badge/blog-ohrats.party-6c5ce7.svg" alt="blog" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green.svg" alt="license" /></a>
  <a href="STCQuant/"><img src="https://img.shields.io/badge/proofs-Lean%204-5b4b3a.svg" alt="Lean 4" /></a>
</p>

STCQuant studies spherical tail-biting trellis codes for vector, weight and KV-cache compression. Start with the [research handoff](docs/README.md) for measured tradeoffs, [theory](docs/PHILOSOPHY.md) for assumptions, and [negative results](docs/DEAD_ENDS.md) for known limits.

## Results

<p align="center">
  <img src="paper/social/01_pareto.png" alt="KV-Cache Compression vs. Error" width="88%" />
</p>

<p align="center">
  <img src="paper/social/05_flashdecode.png" alt="Fused FlashDecode Latency" width="88%" />
</p>

The plots above describe specific kernels. In the [full-model predictive KV experiment](benchmarks/results/predictive_kv_3090.json), a 2,048-token Qwen3-4B cache used 70.55 MiB instead of 288 MiB, but a single append took 105.2 ms versus 24.7 ms for BF16. See the [preprint](paper/main.pdf) for the spherical code and the [separate optimizer manuscript](paper/trellis_optimization.pdf) for training experiments.

## Quick Start

```python
import torch
from stcquant import SphericalTrellisQuantizer, make_rht_signs

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(1024, 128, device=device)
signs = make_rht_signs(128, seed=2026, device=device)

quant = SphericalTrellisQuantizer(nu=6, device=device)
x_mse = quant.quantize(x, rate_bpe=3.0, mu=0.0, signs=signs)          # MSE scale for selected path
x_ip  = quant.quantize(x, rate_bpe=3.0, mu=float("inf"), signs=signs) # Self-inner-product scale
```

This throughput path approximates shape selection. For the exact triangular-ball CPU reference use `quant.quantize_rotated_exact(y, shape_bits=B)` on rotated rows. The rank budget excludes the signed scale. For a complete matrix byte budget use `quant.encode_shared(y, codec, max_bytes=budget)` with an `EnumerativeBallCodec`.

## Verify & Reproduce

```sh
# Python + Triton test suite
PYTHONPATH=. python scripts/test_sstcq.py
PYTHONPATH=. python scripts/test_predictive_kv.py  # CUDA and nvcc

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
