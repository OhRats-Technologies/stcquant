"""The serving engine: one loaded model, its drafter and media encoder, and the session that generates on them."""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from water.codecs.trellis2d.kernels import release_prompt_scratch
from water.runtime.base_checkpoint import base_weight_maps
from water.runtime.drafting import Drafter
from water.runtime.prefix_session import PrefixSession
from water.runtime.sampling import SamplingParams
from water.serving.chat import reply_opening_token
from water.serving.loaders import open_drafter, open_model
from water.serving.media import MUSE, QWEN35, ImageInputs, MediaEncoder, content_id
from water.serving.vision import MuseVisionEncoder, find_muse_vision_source
from water.serving.vision_qwen35 import Qwen35VisionEncoder, image_positions, load_qwen4_tower


def _generation_defaults(model_dir: str) -> Dict[str, float]:
    """Sampling settings of the checkpoint's generation_config.json, for requests that omit them."""
    path = os.path.join(model_dir, "generation_config.json")
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    keys = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")
    return {k: cfg[k] for k in keys if cfg.get(k) is not None}


class WaterEngine:
    """Generates for one request at a time. `WaterContinuousScheduler` queues requests and batches them."""

    def __init__(
        self,
        model_dir: str,
        draft_dir: Optional[str],
        device: torch.device,
        max_seq_len: int = 0,
        use_selector: bool = False,
        use_tree: bool = True,
        kv_quant_bits_k: int = -1,
        kv_quant_bits_v: int = -1,
        enable_prefix_cache: bool = True,
        cpu_embed: bool = False,
        source_dir: Optional[str] = None,
    ):
        """`source_dir` holds the original checkpoint, for tensors that a pack leaves out."""
        started = time.time()
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
        self.device, self.dtype = device, torch.bfloat16
        self.enable_prefix_cache = enable_prefix_cache
        self.lock = threading.Lock()  # held by whoever uses the GPU
        self.sampling_defaults = _generation_defaults(model_dir)

        opened = open_model(model_dir, device, max_seq_len, (kv_quant_bits_k, kv_quant_bits_v), cpu_embed, source_dir)
        self.runner, self.tokenizer, self.model_type, self.eos_ids = opened.runner, opened.tokenizer, opened.model_type, opened.stop_ids
        drafter = None
        if draft_dir:
            selects = use_selector or self.model_type == "qwen4_moe"  # Qwen4's drafter is trained with its selector
            drafter = Drafter(open_drafter(draft_dir, device, selects), self.runner, use_tree, selects)
        self.session = PrefixSession(self.runner, self.eos_ids, drafter)
        self.runner.capture_decode_graph()
        self.max_seq_len = self.runner.max_seq_len
        self._reply_token = reply_opening_token(self.tokenizer)  # opens a reply in the chat template
        self._image_token_id = self._video_token_id = -1
        self.media = self._open_media(model_dir, source_dir, opened.config)
        self._warm_up()
        print(
            f"[engine] {self.model_type} ready in {time.time() - started:.1f}s: context {self.max_seq_len}, "
            f"{'drafter' if drafter is not None else 'no drafter'}, {'vision' if self.media is not None else 'text only'}, "
            f"{torch.cuda.memory_allocated(device) / 1e9:.2f} GB on the GPU",
            flush=True,
        )

    def _open_media(self, model_dir: str, source_dir: Optional[str], config) -> Optional[MediaEncoder]:
        """The encoder of images and videos, if the checkpoint has one. Its weights wait in host memory."""
        if self.model_type == "muse_glimmer":
            source = find_muse_vision_source(model_dir, source_dir)
            family, load = MUSE, lambda: MuseVisionEncoder(source, config, dtype=self.dtype)
            if source is None:
                print("[engine] vision weights not found, serving text only", flush=True)
                return None
            self._video_token_id = int(config.video_token_id)
        elif self.model_type == "qwen3_5":
            visual = getattr(self.runner.model.model, "visual", None)
            if visual is None or any(p.is_meta for p in visual.parameters()):
                print("[engine] vision weights not found, serving text only", flush=True)
                return None
            family, load = QWEN35, lambda: Qwen35VisionEncoder(model_dir, visual, self.dtype)
            visual.to("cpu")
        elif self.model_type == "qwen4_moe":
            maps = base_weight_maps(model_dir, source_dir)
            found = next(((d, m) for d, m in maps if any(k.startswith("model.visual.") for k in m)), None)
            if found is None:
                print("[engine] vision weights not found, serving text only", flush=True)
                return None
            family, load = QWEN35, lambda: Qwen35VisionEncoder(found[0], load_qwen4_tower(*found, config, self.dtype), self.dtype)
        else:
            return None
        self._image_token_id = int(config.image_token_id)
        return MediaEncoder(family, load, self.device, self.dtype, self.lock)

    def _warm_up(self) -> None:
        """Answer a short prompt and a second turn, so that what loads on first use does so now, and forget them."""
        for end in (1020, 1027):
            for _ in self.generate_stream(list(range(1000, end)), max_new_tokens=8):
                pass
        self.session.clear()

    # -- what the model takes -------------------------------------------------------------------
    @property
    def decode_backend(self) -> str:
        return self.runner.decode_backend

    @property
    def supports_vision(self) -> bool:
        return self.media is not None

    @property
    def supports_video(self) -> bool:
        return self.media is not None and self.media.family.preprocess_videos is not None

    # -- generation -----------------------------------------------------------------------------
    def _media_rows(
        self, prompt_ids: Sequence[int], images: Optional[ImageInputs], video_embeds: Optional[torch.Tensor]
    ) -> Tuple[List[int], Callable[[torch.Tensor, int], None]]:
        """The prompt with a content id in every media slot, and what writes the media into the embeddings of a chunk."""
        keys, prompt = list(prompt_ids), torch.tensor(prompt_ids)
        media: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for name, token, rows in (("image", self._image_token_id, images and images.embeds), ("video", self._video_token_id, video_embeds)):
            if rows is None:
                continue
            slots = (prompt == token).nonzero()[:, 0]
            if len(slots) != rows.shape[0]:
                raise ValueError(f"The prompt has {len(slots)} {name} slots for {rows.shape[0]} {name} embeddings.")
            media.append((slots, rows.to(self.device, self.dtype)))
        if images is not None:
            keys = images.content_ids(keys, self._image_token_id)
        if video_embeds is not None:
            video = content_id(video_embeds.cpu(), ())
            keys = [video if t == self._video_token_id else t for t in keys]

        def fill(embeds: torch.Tensor, position: int) -> None:
            for slots, rows in media:
                a, b = (int((slots < p).sum()) for p in (position, position + embeds.shape[1]))
                if b > a:
                    embeds[0, (slots[a:b] - position).to(self.device)] = rows[a:b]

        return keys, fill

    def generate_stream(
        self,
        prompt_ids: List[int],
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.0,
        sampling: Optional[SamplingParams] = None,
        images: Optional[ImageInputs] = None,
        video_embeds: Optional[torch.Tensor] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Tuple[List[int], dict]]:
        """Yield (new tokens, stats) after each step, reusing the prefix shared with an earlier request."""
        if not prompt_ids:
            raise ValueError("Prompt is empty.")
        if len(prompt_ids) > self.max_seq_len:
            raise ValueError(f"Prompt has {len(prompt_ids)} tokens, exceeding server context limit {self.max_seq_len}.")
        if (images is not None and not self.supports_vision) or (video_embeds is not None and not self.supports_video):
            kind = "Video" if video_embeds is not None else "Image"
            raise ValueError(f"{kind} inputs are not supported for model_type {self.model_type!r}.")
        limit = int(max_new_tokens or 0) if int(max_new_tokens or 0) > 0 else max(1, self.max_seq_len - len(prompt_ids))
        params = sampling if sampling is not None else SamplingParams(temperature=float(temperature))
        reply_start = None
        if self._reply_token in prompt_ids:
            reply_start = len(prompt_ids) - 1 - prompt_ids[::-1].index(self._reply_token)
        with self.lock:
            if not self.enable_prefix_cache:
                self.session.clear()
            decoder = getattr(self.runner, "decoder", None)
            turns_in_space = decoder is not None and bool(decoder.layout.mrope_section)
            if turns_in_space:
                decoder.set_positions(None if images is None else image_positions(prompt_ids, self._image_token_id, images.grids))
            keys, prefill = prompt_ids, None
            if images is not None or video_embeds is not None:
                # The slots of all media share one token id, so prefixes are compared by content.
                keys, fill = self._media_rows(prompt_ids, images, video_embeds)

                def prefill(start: int, end: int, on_chunk: Callable[[int], bool]) -> Optional[torch.Tensor]:
                    return self.runner.prefill(prompt_ids[start:end], pos0=start, on_chunk=on_chunk, fill=fill)

            yield from self.session.generate(keys, limit, params, cancel=cancel_event, prefill=prefill, reply_start=reply_start)

    def release_request_memory(self) -> None:
        """Give back the scratch of long prompts, so that an idle server holds the model and its caches only."""
        torch.cuda.synchronize()
        release_prompt_scratch()
        torch.cuda.empty_cache()


def run_benchmark(engine: WaterEngine, max_new_tokens: int = 128) -> None:
    """Print the speed and the text of one answer."""
    question = "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, with type hints."
    text = engine.tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
    prompt = engine.tokenizer.encode(text, add_special_tokens=False)
    out: List[int] = []
    stats: Dict[str, float] = {}
    for tokens, stats in engine.generate_stream(prompt, max_new_tokens=max_new_tokens):
        out.extend(tokens)
    steps, seconds = max(1, stats["steps"]), stats["decode_s"]
    print(
        f"\n{torch.cuda.get_device_name(engine.device)}, {engine.model_type}\n"
        f"  prompt     {len(prompt)} tokens in {stats['prefill_ms']:.1f} ms\n"
        f"  decode     {stats['decode_tok_s']} tok/s: {len(out)} tokens in {steps} steps of {1000 * seconds / steps:.2f} ms\n"
        f"  accepted   {(len(out) - 1) / steps:.2f} tokens per step\n"
        f"  peak VRAM  {torch.cuda.max_memory_allocated() / 1e9:.2f} GB\n\n{engine.tokenizer.decode(out, skip_special_tokens=True)}"
    )
