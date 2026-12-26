"""Tokenizers of checkpoints, from a folder or from Hugging Face."""

from __future__ import annotations

from typing import Any

from transformers import AutoTokenizer


def load_tokenizer(name: str, trust_remote_code: bool = False) -> Any:
    """The tokenizer of `name`. Qwen4 has a second copy in `tokenizer-compat`, for when the first needs packages that are missing."""
    try:
        return AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    except (ImportError, OSError, ValueError) as reason:
        try:
            return AutoTokenizer.from_pretrained(name, subfolder="tokenizer-compat")
        except (OSError, ValueError):
            raise reason
