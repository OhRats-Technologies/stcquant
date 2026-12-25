# Water runners

Run one GPU job at a time; check `nvidia-smi` first. Use `.venv-qwen4/bin/python` with
`PYTHONPATH=.`. Exact BF16 forwards on different kernels differ by KL about 0.024 on the
matched protocol, so compare codec variants against the in-run BF16 path
(`matched_kl_run`) and baselines against the stored reference (`matched_kl_ref`).

## Qwen4-35B-A3B weight pipeline, in order

| Step | Command | Output |
|---|---|---|
| Unit statistics (weights only) | `scripts/pack/qwen4_unit_stats.py --quantiles Q` | `artifacts/water/unit_stats.npz` |
| ECTCQ slope calibration on N(0,1) | `scripts/pack/calibrate_ectcq_slope.py --samples --points --lam-max --lam-min --scan --iters --seed` | `results/ectcq_slope_calibration.json` |
| Lossless BF16 rate per class | `benchmarks/qwen4/lossless_bf16.py` | `results/qwen4_lossless_bf16.json` |
| Token contexts | `benchmarks/qwen4/self_sample.py` | `results/qwen4_self_tokens.npz` |
| Fisher sensitivities | `benchmarks/qwen4/fisher_probe.py --eps --eps-check --check-units --seed [--freeze-routing]` | `results/qwen4_fisher_sensitivity[_frozen].json`, `qwen4_fisher_control_*.json` |
| Route-flip model | `benchmarks/qwen4/route_flip.py --eps --eps-floor --swap-stride --swap-check-layers --check-classes --seed` | `results/qwen4_route_flip_model.{json,npz}` |
| Wall (plan, encode, evaluate) | `scripts/publish/run_wall_hf_job.sh` (H200) or `benchmarks/qwen4/wall.py` with the flags it lists | `results/qwen4_water_wall.json` |
| Pack and upload one tier | `scripts/publish/run_pack_hf_job.sh <target_gb> <repo_id> [subdir]` | Hub shards and `water_manifest.json` |
| Plots | `/usr/bin/python3 benchmarks/qwen4/plot_wall.py` | `results/qwen4_water_wall*.png`, `qwen4_water_excess_kl_wall*.png` |

`benchmarks/qwen4/wall.py` requires `--bisect-iters`, `--linearity-tol`, `--expert-slopes`
and `--em-passes`; `scripts/publish/hf_job_qwen4_wall.py` shows the values used for the published
wall (13 shared expert slopes from 0.5 to 1e-6, 8 EM passes, 4 MM iterations).

## Baselines

- `benchmarks/qwen4/llama_ref_logits.py`: converts `wt_ref_logits_3090.pt` into the
  `llama-perplexity --kl-divergence-base` file.
- `benchmarks/qwen4/unsloth_gguf_matched.py --model <gguf> --name <tier>`: one Unsloth tier,
  written to `results/qwen4_unsloth_matched_<tier>.json`. `results/qwen4_baselines.json`
  collects the tiers and the BF16 cross-kernel floor.

## KV cache

- `benchmarks/kv_bitplane_qwen3.py`: Qwen3-4B, WikiText-2, SealKV causal frame (128-token
  sink, 256-token window, 16-token sealed blocks, RHT-128, INT4 block means). Compares scalar
  INT, uniform bit-plane and cross-layer K/V water-filled bit-plane at matched stored bits.
  Output: `results/qwen3_4b_kv_bitplane.json`.
