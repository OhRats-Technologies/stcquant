#!/usr/bin/env python3
"""A checkpoint that runs one layer at a time against the whole model, on the CPU: PYTHONPATH=. python tests/test_streamed.py"""

import os
import sys
import tempfile

import torch
import transformers

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.test_decoder_cpu import tiny, tiny_muse, tiny_qwen4, tiny_qwen35  # noqa: E402
from water.runtime.streamed import StreamedModel  # noqa: E402


FAILED = []


@torch.no_grad()
def check(name: str, model) -> None:
    tables = [p for n, p in model.named_parameters() if "ngram_embedding" in n]
    for p in tables:
        p.copy_(p.to(torch.bfloat16))
    ids = torch.randint(3, 90, (4, 40))
    whole = getattr(model.model, "language_model", model.model)
    want = whole(input_ids=ids).last_hidden_state
    with tempfile.TemporaryDirectory() as folder:
        for p in tables:  # the reader takes BF16 tables
            p.data = p.data.to(torch.bfloat16)
        model.save_pretrained(folder, max_shard_size="100KB")
        streamed = StreamedModel(folder, ids, 2, torch.device("cpu"), tables=folder, dtype=torch.float32)
        for _, _, run in streamed.steps():
            assert sum(run()) == ids.numel()
        got = torch.cat(list(streamed.outputs()))
    worst = float((got - want).abs().max() / want.abs().max())
    print(f"{name}: differs by {worst:.1e}")
    if worst >= 1e-5:
        FAILED.append(name)


if __name__ == "__main__":
    transformers.logging.set_verbosity_error()
    check("Qwen3.5", tiny_qwen35())
    check("Muse", tiny_muse())
    check("Llama", tiny("Llama"))
    check("LFM3", tiny("Lfm3", layer_types=["conv", "sliding_attention", "conv", "full_attention"], sliding_window=24, rope_parameters={k: dict(rope_type="default", rope_theta=10000.0) for k in ("full_attention", "sliding_attention")}))
    check("Qwen4", tiny_qwen4(False))
    print(f"FAILED: {FAILED}" if FAILED else "all checks passed")
    sys.exit(bool(FAILED))
