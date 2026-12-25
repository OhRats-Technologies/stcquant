#!/usr/bin/env python3
"""Checks of Qwen3.5 image inputs that need Pillow but no GPU.

  PYTHONCASEOK=1 PYTHONPATH=. python scripts/test_serving_multimodal.py
"""
import base64
import io
import os
import sys
import threading
import types
from unittest import mock

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
package = types.ModuleType("water.serving")  # without its __init__, which loads the engine
package.__path__ = [os.path.join(ROOT, "water", "serving")]
sys.modules["water.serving"] = package
for name in ("triton", "triton.language", "cuda", "cuda.bindings"):
    sys.modules.setdefault(name, mock.MagicMock())

from water.serving import media  # noqa: E402
from water.serving.vision_qwen35 import preprocess_qwen35_images  # noqa: E402

# preprocessor_config.json of the published packs
CONFIG = {"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
          "image_mean": [0.5] * 3, "image_std": [0.5] * 3}


def picture(w: int, h: int, seed: int) -> Image.Image:
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))


def data_uri(image: Image.Image) -> str:
    out = io.BytesIO()
    image.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def test_preprocess() -> None:
    pixels, grid, counts = preprocess_qwen35_images([picture(320, 256, 0), picture(40, 40, 1)], CONFIG)
    assert grid.tolist() == [[1, 16, 20], [1, 16, 16]], grid  # the small one grows to the least size
    assert counts == [80, 64] and pixels.shape == (16 * 20 + 16 * 16, 3 * 2 * 16 * 16)
    image = np.asarray(picture(320, 256, 0), dtype=np.float32) / 127.5 - 1
    # the second patch is right of the first, and the third starts the next row of the merged square
    for row, (y, x) in enumerate(((0, 0), (0, 16), (16, 0), (16, 16), (0, 32))):
        want = torch.from_numpy(image[y : y + 16, x : x + 16].transpose(2, 0, 1).copy())
        got = pixels[row].view(3, 2, 16, 16)
        assert torch.allclose(got[:, 0], want, atol=1e-5) and torch.equal(got[:, 0], got[:, 1]), row


def test_images_are_encoded_once() -> None:
    calls = []

    class Encoder:
        proc_cfg, merge_size = CONFIG, 2

        def encode(self, pixels, grid, target_device, target_dtype):
            calls.append(len(grid))
            return pixels.view(pixels.shape[0] // 4, -1)[:, :8].to(target_dtype)

    enc = media.MediaEncoder(media.QWEN35, Encoder, torch.device("cpu"), torch.bfloat16, threading.Lock())
    a, b = data_uri(picture(320, 256, 0)), data_uri(picture(320, 256, 1))
    both = enc.images([a, b, a])
    assert calls == [2] and both.counts == [80] * 3 and both.grids == [(8, 10)] * 3 and both.embeds.shape == (240, 8)
    assert both.content[0] == both.content[2] != both.content[1] and max(both.content) < 0
    again = enc.images([b])
    assert calls == [2] and torch.equal(again.embeds, both.embeds[80:160])
    ids = again.content_ids([1] + [9] * 80 + [2], 9)
    assert ids == [1] + [both.content[1]] * 80 + [2]


if __name__ == "__main__":
    test_preprocess()
    test_images_are_encoded_once()
    print("all image input checks passed")
