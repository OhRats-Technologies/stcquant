"""Image and video inputs of a request: loading, encoding with a host-RAM cache, and prompt bookkeeping."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch

from water.serving.vision import load_image_source, preprocess_muse_images, preprocess_muse_videos
from water.serving.vision_qwen35 import preprocess_qwen35_images

CACHE_ENTRIES = 16
CACHE_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class VisionFamily:
    """What differs between models with a vision tower."""

    image_tokens: Tuple[str, str, str]  # start, one slot, end
    preprocess_images: Callable[..., Tuple[torch.Tensor, torch.Tensor, List[int]]]
    preprocess_videos: Optional[Callable[..., Tuple[torch.Tensor, torch.Tensor, List[dict]]]] = None


MUSE = VisionFamily(("<|image_start|>", "<|patch|>", "<|image_end|>"), preprocess_muse_images, preprocess_muse_videos)
QWEN35 = VisionFamily(("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"), preprocess_qwen35_images)


@dataclass(frozen=True)
class EncodedImage:
    embeds: torch.Tensor  # (tokens, hidden) in host RAM
    grid: Tuple[int, int]  # rows and columns of merged patches
    content_id: int  # negative, derived from the embeddings


@dataclass(frozen=True)
class ImageInputs:
    """The images of one request in prompt order."""

    embeds: torch.Tensor  # (total tokens, hidden)
    counts: List[int]
    grids: List[Tuple[int, int]]
    content: List[int]

    def content_ids(self, prompt_ids: Sequence[int], slot_id: int) -> List[int]:
        """`prompt_ids` with each image slot replaced by its image's content id."""
        slots = iter([c for c, n in zip(self.content, self.counts) for _ in range(n)])
        return [next(slots) if t == slot_id else t for t in prompt_ids]


def _content_id(embeds: torch.Tensor, grid: Tuple[int, int]) -> int:
    digest = hashlib.sha256(repr(grid).encode())
    digest.update(embeds.view(torch.uint8).numpy().tobytes())
    return -1 - int.from_bytes(digest.digest()[:8], "big")


class MediaEncoder:
    """Encodes media with a tower that `load_encoder` creates on first use."""

    def __init__(
        self,
        family: VisionFamily,
        load_encoder: Callable[[], Any],
        device: torch.device,
        dtype: torch.dtype,
        gpu_lock: threading.Lock,
    ) -> None:
        self.family = family
        self.device = device
        self.dtype = dtype
        self._load_encoder = load_encoder
        self._encoder: Any = None
        self._load_lock = threading.Lock()
        self._gpu_lock = gpu_lock
        self._cache: "OrderedDict[str, EncodedImage]" = OrderedDict()
        self._cache_lock = threading.Lock()

    @property
    def encoder(self) -> Any:
        with self._load_lock:
            if self._encoder is None:
                self._encoder = self._load_encoder()
            return self._encoder

    def _cached(self, key: str) -> Optional[EncodedImage]:
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            return self._cache.get(key)

    def _store(self, key: str, image: EncodedImage) -> None:
        with self._cache_lock:
            self._cache[key] = image
            self._cache.move_to_end(key)
            while len(self._cache) > CACHE_ENTRIES or sum(i.embeds.nbytes for i in self._cache.values()) > CACHE_BYTES:
                self._cache.popitem(last=False)

    def _encode(self, pixels: torch.Tensor, grid_thw: torch.Tensor, expected: int) -> torch.Tensor:
        with self._gpu_lock:
            out = self.encoder.encode(pixels, grid_thw, target_device=self.device, target_dtype=self.dtype)
        if out.shape[0] != expected:
            raise RuntimeError(f"Vision encoder returned {out.shape[0]} tokens, expected {expected}.")
        return out

    @torch.no_grad()
    def images(self, sources: List[str]) -> ImageInputs:
        keys = ["sha256:" + hashlib.sha256(s.strip().encode("utf-8")).hexdigest() for s in sources]
        found = {k: self._cached(k) for k in keys}
        missing = {k: s for k, s in zip(keys, sources) if found[k] is None}
        if missing:
            loaded = [load_image_source(s) for s in missing.values()]
            pixels, grid_thw, counts = self.family.preprocess_images(loaded, self.encoder.proc_cfg)
            encoded = self._encode(pixels, grid_thw, sum(counts)).cpu()
            merge = self.encoder.merge_size
            for key, embeds, (_t, h, w) in zip(missing, encoded.split(counts), grid_thw.tolist()):
                grid = (h // merge, w // merge)
                embeds = embeds.clone()  # not a view of the whole batch
                found[key] = EncodedImage(embeds, grid, _content_id(embeds, grid))
                self._store(key, found[key])
        parts = [found[k] for k in keys]
        return ImageInputs(
            embeds=torch.cat([p.embeds for p in parts]).to(device=self.device, dtype=self.dtype),
            counts=[p.embeds.shape[0] for p in parts],
            grids=[p.grid for p in parts],
            content=[p.content_id for p in parts],
        )

    @torch.no_grad()
    def videos(self, sources: List[str]) -> Tuple[torch.Tensor, List[dict]]:
        """Embeddings of all videos and the frame metadata of each."""
        pixels, grid_thw, metas = self.family.preprocess_videos(sources, self.encoder.proc_cfg)
        return self._encode(pixels, grid_thw, sum(int(m["total_tokens"]) for m in metas)), metas
