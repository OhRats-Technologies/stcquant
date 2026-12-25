#!/usr/bin/env python3
"""Unified OpenAI-compatible speculative inference server for Water Trellis2D models.

Entry point for Muse-Glimmer-1.5-30B + DFlash-2 and Qwen4-35B-A3B + DFlash-2 serving.
Implementation lives in the ``water.serving`` package:
  - ``water.kv.kv_cache``: StaticKVCache
  - ``water.serving.muse``: MuseTextCausalLM fast runner and CUDA graphs
  - ``water.serving.engine``: WaterEngine, loading, decoding, context sizing
  - ``water.serving.chat``: OpenAI chat/tool prompt and response parsing
  - ``water.serving.http_api``: HTTP server and JIT model daemon
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from water.serving.http_api import main  # noqa: E402


if __name__ == "__main__":
    main()
