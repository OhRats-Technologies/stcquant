"""Opens a checkpoint for serving: the runner of its architecture, its tokenizer, its stop tokens and its drafter."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Optional, Set, Tuple

import torch
from transformers import AutoConfig, AutoTokenizer

from water.codecs.trellis2d.load import load_trellis2d_into_model
from water.runtime.dflash2 import DFlash2DraftModel, RotaryEmbedding
from water.runtime.generic_runner import GenericWaterRunner
from water.runtime.model_loader import read_config_json


@dataclass
class OpenModel:
    """A loaded checkpoint."""

    runner: Any  # what PrefixSession runs
    tokenizer: Any
    model_type: str
    stop_ids: Set[int]
    config: Any = None


def _load_tokenizer(model_dir: str) -> Any:
    try:
        return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    except (ImportError, OSError):
        compatible = os.path.join(model_dir, "tokenizer-compat")
        if not os.path.isdir(compatible):
            raise
        return AutoTokenizer.from_pretrained(compatible)


def _stop_ids(model_dir: str, config: Any, tokenizer: Any) -> Set[int]:
    """Every token that the checkpoint names as the end of a text or of a chat turn."""
    path = os.path.join(model_dir, "generation_config.json")
    generation = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            generation = json.load(f)
    found: Set[int] = set()
    text = getattr(config, "text_config", None)
    for ids in (getattr(config, "eos_token_id", None), getattr(text, "eos_token_id", None), generation.get("eos_token_id"), tokenizer.eos_token_id):
        found.update(int(t) for t in (ids if isinstance(ids, (list, tuple)) else [ids]) if t is not None)
    return found


def _is_mistral_pack(model_dir: str) -> bool:
    path = os.path.join(model_dir, "trellis2d_manifest.json")
    if not os.path.isfile(path) or not os.path.isfile(os.path.join(model_dir, "params.json")):
        return False
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("format") == "water_trellis2d_mistral_mxfp4"


def open_model(
    model_dir: str, device: torch.device, max_seq_len: int, kv_bits: Tuple[int, int], cpu_embed: bool, source_dir: Optional[str]
) -> OpenModel:
    """Load the checkpoint in `model_dir`. `max_seq_len` 0 takes the largest context that fits."""
    if _is_mistral_pack(model_dir):
        from water.models.nemochonk_runner import NemoChonkRunner

        runner = NemoChonkRunner(model_dir, max_seq_len=max_seq_len, device=device, cpu_embed=True)
        return OpenModel(runner, runner.tokenizer, "nemochonk", {runner.tokenizer.eos_token_id})
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    tokenizer = _load_tokenizer(model_dir)
    model_type = getattr(config, "model_type", "")
    runner = GenericWaterRunner(
        model_dir, device=str(device), max_seq_len=max_seq_len, cpu_embed=cpu_embed, kv_bits=kv_bits,
        cpu_passthrough_regex=r"^model\.visual\." if model_type == "qwen3_5" else None,
        text_only=model_type == "qwen4_moe", source_dir=source_dir,
    )
    return OpenModel(runner, tokenizer, model_type, _stop_ids(model_dir, config, tokenizer), config)


def open_drafter(draft_dir: str, device: torch.device, keep_selector: bool) -> DFlash2DraftModel:
    """Load a DFlash-2 drafter, packed or in BF16."""
    if not os.path.isfile(os.path.join(draft_dir, "trellis2d_manifest.json")):
        return DFlash2DraftModel.from_pretrained_bf16(draft_dir, device=device)
    config = read_config_json(draft_dir)
    with torch.device("meta"):
        model = DFlash2DraftModel(config)
    load_trellis2d_into_model(model, draft_dir, device=device)
    theta = config.get("rope_parameters", {}).get("rope_theta", config.get("rope_theta", 500000.0))
    model.rotary_emb = RotaryEmbedding(config["head_dim"], theta=theta).to(device)
    model.fuse_layers()
    if not keep_selector:
        model.candidate_selector = None
    torch.cuda.empty_cache()
    return model.eval()
