#!/usr/bin/env python3
"""Unit tests for Qwen3.5 multimodal serving, image placeholder expansion, and /health metadata."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from types import SimpleNamespace

from PIL import Image


class TestQwen35Serving(unittest.TestCase):
    def test_expand_image_placeholders_qwen35_no_double_wrap(self) -> None:
        from water.serving.chat import expand_image_placeholders

        tpl = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Click Deploy<|im_end|>"
        expanded = expand_image_placeholders(
            tpl,
            [4],
            start_tok="<|vision_start|>",
            patch_tok="<|image_pad|>",
            end_tok="<|vision_end|>",
        )
        self.assertEqual(expanded.count("<|vision_start|>"), 1)
        self.assertEqual(expanded.count("<|vision_end|>"), 1)
        self.assertEqual(expanded.count("<|image_pad|>"), 4)

    def test_expand_image_placeholders_muse_default(self) -> None:
        from water.serving.chat import expand_image_placeholders

        tpl = "User: <|patch|> describe"
        expanded = expand_image_placeholders(tpl, [3])
        self.assertIn("<|image_start|><|patch|><|patch|><|patch|><|image_end|>", expanded)

    def test_preprocess_qwen35_images_geometry(self) -> None:
        import torch
        from water.serving.vision import preprocess_qwen35_images

        img = Image.new("RGB", (128, 96), color=(120, 180, 240))
        pv, grid, counts = preprocess_qwen35_images(
            [img],
            {"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2, "min_pixels": 4096, "max_pixels": 65536},
        )
        self.assertEqual(grid.shape, (1, 3))
        t_dim, gh, gw = grid[0].tolist()
        self.assertEqual(t_dim, 1)
        self.assertEqual(gh % 2, 0)
        self.assertEqual(gw % 2, 0)
        self.assertEqual(pv.shape, (gh * gw, 3 * 2 * 16 * 16))
        self.assertEqual(counts, [(gh * gw) // 4])
        self.assertTrue(torch.isfinite(pv).all())

    def test_find_qwen35_vision_source_index_and_manifest(self) -> None:
        from water.serving.vision import find_qwen35_vision_source

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "hf_src")
            packed_dir = os.path.join(tmp, "packed")
            os.makedirs(src_dir)
            os.makedirs(packed_dir)
            with open(os.path.join(src_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump({"weight_map": {"model.visual.patch_embed.proj.weight": "model-00001.safetensors"}}, f)
            with open(os.path.join(packed_dir, "water_meta.json"), "w", encoding="utf-8") as f:
                json.dump({"source_model": src_dir}, f)
            self.assertEqual(find_qwen35_vision_source(packed_dir), src_dir)

    def test_engine_qwen35_image_placeholder_tokens_property(self) -> None:
        from water.serving.engine import WaterEngine

        dummy = SimpleNamespace(_is_qwen35_vl=True, _is_muse=False, _vision_source="/tmp/src")
        self.assertTrue(WaterEngine.supports_vision.fget(dummy))
        self.assertFalse(WaterEngine.supports_video.fget(dummy))
        self.assertEqual(
            WaterEngine.image_placeholder_tokens.fget(dummy),
            ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"),
        )


if __name__ == "__main__":
    unittest.main()
