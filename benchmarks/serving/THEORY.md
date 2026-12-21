# Serving ceilings (RTX 3090, measured)

Measured on 2026-12-20 with idle GPU clocks warmed by the test:
- GPU-to-GPU 256 MB copy: 807 GB/s
- BF16 4096^3 GEMM: 117.5 TFLOPS

Model checkpoint bytes on disk (`*.safetensors`):
- Muse-Glimmer-1.5-30B Trellis2D target: 14.90 GB
- DFlash-2 drafter: 1.21 GB
- Target + drafter bytes per verify step: 16.11 GB

Memory-bandwidth decode ceiling using the skill formula
`bandwidth / ((target + drafter bytes) / accepted length)`:
- tau 3.9 (measured on the 40-token README check): ~195 tok/s
- tau 5.05 (published TREE16 benchmark): ~253 tok/s

This ceiling counts target+drafter weight reads only; it excludes KV reads,
attention FLOPs, sampling and CUDA launch gaps, so it is an upper bound.
