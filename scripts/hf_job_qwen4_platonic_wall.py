# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.10.0",
#   "triton",
#   "safetensors",
#   "huggingface_hub",
#   "transformers @ git+https://github.com/huggingface/transformers.git",
#   "accelerate",
#   "datasets",
#   "tiktoken",
#   "xgrammar",
#   "numpy",
#   "scipy",
#   "flash-linear-attention",
# ]
# ///
"""Hugging Face H200 Job: One-Multiplier Probit-Margin Platonic Wall on stock Qwen/Qwen4-35B-A3B.

Runs benchmarks/run_qwen4_platonic_wall.py with floor-subtracted frozen Fisher sensitivities
and the 1-parameter Probit-Margin MM tangent solver (`STCQuant/F2BP/LagrangianWall.lean`).
Checkpoints atomically to /out/platonic_wall/latest.pt every PLATONIC_CKPT_EVERY layers.
"""
import os
import subprocess
import sys

REPO = os.environ.get("PLATONIC_REPO", "/repo")
MODEL_DIR = os.environ.get("PLATONIC_MODEL_DIR", "/model")
EVAL_DIR = os.environ.get("PLATONIC_EVAL_DIR", "/out")
ART_DIR = os.path.join(EVAL_DIR, "platonic_wall")
OUT_JSON = os.path.join(EVAL_DIR, "qwen4_platonic_wall.json")
TARGETS_GB = os.environ.get("PLATONIC_TARGETS_GB", "8,10,13.94,16.5,18.55,20.59,24.62,30.4,34.4,37.45")
BISECT_ITERS = os.environ.get("PLATONIC_BISECT_ITERS", "48")
MM_ITERS = os.environ.get("PLATONIC_MM_ITERS", "4")
LINEARITY_TOL = os.environ.get("PLATONIC_LINEARITY_TOL", "0.5")
EM_PASSES = os.environ.get("PLATONIC_EM_PASSES", "8")
CKPT_EVERY = os.environ.get("PLATONIC_CKPT_EVERY", "4")
EXPERT_SLOPES = os.environ.get(
    "PLATONIC_EXPERT_SLOPES",
    "0.5,0.2,0.08,0.03,0.01,0.003,0.001,0.0003,0.0001,3e-5,1e-5,3e-6,1e-6",
)

os.makedirs(ART_DIR, exist_ok=True)

env = os.environ.copy()
env["PYTHONPATH"] = REPO
env["TRITON_DEFAULT_FP_FUSION"] = "1"

res = os.path.join(REPO, "benchmarks", "results")
cmd = [
    sys.executable,
    os.path.join(REPO, "benchmarks", "run_qwen4_platonic_wall.py"),
    "--stats", os.path.join(REPO, "artifacts", "lagrangian_wall", "unit_stats.npz"),
    "--sensitivity", os.path.join(res, "qwen4_fisher_sensitivity_frozen.json"),
    "--control-frozen", os.path.join(res, "qwen4_fisher_control_frozen.json"),
    "--route-flip-npz", os.path.join(res, "qwen4_route_flip_model.npz"),
    "--free-sensitivity", os.path.join(res, "qwen4_fisher_sensitivity.json"),
    "--control-free",
    ",".join([
        os.path.join(res, "qwen4_fisher_control_free.json"),
        os.path.join(res, "qwen4_fisher_control_free_s7.json"),
    ]),
    "--packed-json", os.path.join(res, "qwen4_hybrid_packed_size.json"),
    "--targets-gb", TARGETS_GB,
    "--bisect-iters", BISECT_ITERS,
    "--mm-iters", MM_ITERS,
    "--linearity-tol", LINEARITY_TOL,
    "--expert-slopes", EXPERT_SLOPES,
    "--em-passes", EM_PASSES,
    "--model-dir", MODEL_DIR,
    "--eval-dir", EVAL_DIR,
    "--art-dir", ART_DIR,
    "--out-json", OUT_JSON,
    "--ckpt-every", CKPT_EVERY,
]
print("[hf_job] launching:", " ".join(cmd), flush=True)
sys.exit(subprocess.call(cmd, cwd=REPO, env=env))
