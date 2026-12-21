import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

"""Inference serving primitives for Water Trellis2D models."""

from water.serving.engine import WaterEngine, run_benchmark
from water.serving.http_api import WaterModelManager, main, start_daemon, start_server
from water.serving.kv_cache import StaticKVCache
from water.serving.muse import MuseTextCausalLM

__all__ = [
    "MuseTextCausalLM",
    "StaticKVCache",
    "WaterEngine",
    "WaterModelManager",
    "main",
    "run_benchmark",
    "start_daemon",
    "start_server",
]
