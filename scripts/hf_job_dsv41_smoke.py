# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.10.0",
#   "triton",
#   "safetensors>=0.7.0",
#   "huggingface_hub",
#   "transformers",
#   "tokenizers",
#   "numpy",
#   "sympy",
#   "Pillow",
#   "tilelang==0.1.12",
#   "tqdm",
# ]
# ///
"""60-second H200 smoke test for DeepSeek-V4.1-Flash-1214 HF Jobs pipeline.

Verifies:
1. Read-only mount of hf://models/deepseek-ai/DeepSeek-V4.1-Flash-1214 at /model
2. Read-only mount of local ./stcquant at /stcquant + SphericalTrellisQuantizer(nu=4)
3. MXFP4 dequantization of 1 routed expert from model-00003-of-00048.safetensors
4. DeepSeek inference/model.py + tilelang==0.1.12 self-test on H200
5. Write access to OhRats/DeepSeek-V4.1-Flash-1214-STCQuant
"""
import json
import os
import subprocess
import sys
import time

import torch
from huggingface_hub import HfApi
from safetensors.torch import safe_open

t0 = time.time()
print(f"[0] GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)
print(f"[0] PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}", flush=True)

# 1. Check /model mount
model_dir = "/model"
shards = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
print(f"[1] /model mount OK: {len(shards)} safetensors shards", flush=True)

# 2. Check /stcquant mount + MXFP4 dequant + STC2 encode of 1 real routed expert
sys.path.insert(0, "/stcquant_root")
from stcquant import SphericalTrellisQuantizer, apply_transform, make_rht_signs

FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
    device="cuda",
)

def dequant_mxfp4(w_i8: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    u8 = w_i8.to("cuda").view(torch.uint8)
    low = u8 & 0x0F
    high = (u8 >> 4) & 0x0F
    x = torch.stack([FP4_TABLE[low.long()], FP4_TABLE[high.long()]], dim=-1).flatten(1)
    s = scale_e8m0.to("cuda").float().repeat_interleave(32, dim=-1)
    return x * s

shard0 = os.path.join(model_dir, "model-00003-of-00048.safetensors")
t1 = time.time()
with safe_open(shard0, framework="pt", device="cpu") as f:
    w_i8 = f.get_tensor("layers.0.ffn.experts.0.w1.weight")
    s_e8 = f.get_tensor("layers.0.ffn.experts.0.w1.scale")
w = dequant_mxfp4(w_i8, s_e8)
print(f"[2] Dequant layers.0.ffn.experts.0.w1: shape={tuple(w.shape)}, rms={w.pow(2).mean().sqrt().item():.5f} ({time.time()-t1:.2f}s)", flush=True)

# Test STCQuant nu=4 on real expert rows (block D=128)
t2 = time.time()
q = SphericalTrellisQuantizer(nu=4, device="cuda", tol_delta=0.05)
signs = make_rht_signs(128, seed=42, device="cuda")
w_blk = w.reshape(-1, 128)
w_rot = apply_transform(w_blk, signs)
w_hat_rot = q.quantize_rotated(w_rot[:4096], rate_bpe=2.0)
nmse = (w_rot[:4096] - w_hat_rot).pow(2).mean().item() / w_rot[:4096].pow(2).mean().item()
print(f"[2] STCQuant nu=4 R=2.0 on real DeepSeek-V4.1 expert: NMSE={nmse:.5f} ({time.time()-t2:.2f}s for 4096 blocks)", flush=True)

# 3. Check DeepSeek inference/model.py self-test (verifies tilelang==0.1.12 on H200)
t3 = time.time()
res = subprocess.run(
    [sys.executable, os.path.join(model_dir, "inference", "model.py")],
    capture_output=True,
    text=True,
    timeout=180,
)
print(f"[3] inference/model.py rc={res.returncode} ({time.time()-t3:.1f}s)", flush=True)
if res.stdout:
    print("    stdout:", res.stdout[-400:], flush=True)
if res.stderr:
    print("    stderr:", res.stderr[-400:], flush=True)

# 4. Check write access to OhRats/DeepSeek-V4.1-Flash-1214-STCQuant
api = HfApi()
report = {
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "shards_mounted": len(shards),
    "expert0_w1_shape": list(w.shape),
    "stc2_nmse_sample": round(nmse, 6),
    "tilelang_selftest_rc": res.returncode,
    "wall_s": round(time.time() - t0, 2),
}
with open("/tmp/smoke_report.json", "w") as f:
    json.dump(report, f, indent=2)
api.upload_file(
    path_or_fileobj="/tmp/smoke_report.json",
    path_in_repo="calibration/smoke_report.json",
    repo_id="OhRats/DeepSeek-V4.1-Flash-1214-STCQuant",
    repo_type="model",
    commit_message="HF Jobs H200 smoke test report",
)
print(f"[4] Uploaded calibration/smoke_report.json successfully! Total: {time.time()-t0:.1f}s", flush=True)
