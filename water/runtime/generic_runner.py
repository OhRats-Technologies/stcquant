"""Loads a checkpoint and runs it on the shared decoder (`water/runtime/decoder.py`) with a captured decode graph.

A model whose layers have no Water kernel raises `UnsupportedArchitecture`. There is no slower path behind it.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from water.runtime.decoder import PREFILL_CHUNK, Decoder, UnsupportedArchitecture
from water.planning.kv_math import HEADROOM_BYTES, max_context_for_budget, read_model_kv_spec, static_kv_bytes
from water.runtime.model_loader import load_water_model
from water.planning.rd_math import predict_decode_tok_s
from water.planning.size_math import is_speculative_drafter, read_moe_config, scan_model_tensor_specs
from water.runtime.decode_graph import CUDAGraphRunner


def _dir_safetensors_bytes(model_dir: str) -> int:
    return sum(
        os.path.getsize(os.path.join(model_dir, name))
        for name in os.listdir(model_dir)
        if name.endswith(".safetensors")
    )


class GenericWaterRunner:
    """Static-cache inference for Water packs and BF16 checkpoints of any supported architecture."""

    def __init__(
        self,
        model_dir: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_seq_len: int = 2048,
        cpu_passthrough_regex: Optional[str] = None,
    ) -> None:
        self.model_dir = model_dir
        self.device = torch.device(device)
        self.dtype = dtype
        self.kv_spec = read_model_kv_spec(model_dir)
        self.n_experts, self.n_experts_per_tok = read_moe_config(model_dir)
        self.is_drafter = is_speculative_drafter(model_dir)
        self.active_weight_bytes = self._estimate_active_weight_bytes()

        self.model, self.cfg, self.text_cfg, self.is_water, self.load_stats = load_water_model(
            model_dir, self.device, dtype=dtype, cpu_passthrough_regex=cpu_passthrough_regex
        )

        native = int(self.kv_spec["max_position_embeddings"])
        if int(max_seq_len) > 0:
            self.max_seq_len = min(int(max_seq_len), native)
        else:
            # No explicit context: the largest one that fits beside the loaded weights.
            torch.cuda.empty_cache()
            free_b, _total_b = torch.cuda.mem_get_info(self.device)
            self.max_seq_len, _ = max_context_for_budget(
                native, int(free_b) - HEADROOM_BYTES,
                self.kv_spec["num_kv_heads"], self.kv_spec["head_dim"],
                self.kv_spec["layer_types"], self.kv_spec["sliding_window"],
            )
            if self.max_seq_len <= 0:
                raise RuntimeError(f"No VRAM left for the KV cache: {free_b / 1024 ** 3:.2f} GiB free after loading the weights")

        self.decode_backend = "uninitialized"
        self.kv_cache_bytes = static_kv_bytes(
            self.max_seq_len,
            self.kv_spec["num_kv_heads"],
            self.kv_spec["head_dim"],
            self.kv_spec["layer_types"],
            self.kv_spec["sliding_window"],
        )
        self.decoder: Optional[Decoder] = None
        self._graph = CUDAGraphRunner(self.device)

    def _estimate_active_weight_bytes(self) -> int:
        total = _dir_safetensors_bytes(self.model_dir)
        if self.n_experts > 1 and self.n_experts_per_tok > 0:
            specs = scan_model_tensor_specs(self.model_dir)
            if any(len(sh) == 3 and "experts" in n for n, sh, _ in specs):
                inactive_frac = max(0.0, 1.0 - float(self.n_experts_per_tok) / float(self.n_experts))
                return int(round(total * (1.0 - 0.75 * inactive_frac)))
        return total

    @torch.no_grad()
    def capture_decode_graph(self) -> str:
        """Build the decoder and capture its one-token step. The transformers modules cannot run afterwards."""
        if self.decoder is None:
            self.decoder = Decoder(
                self.model, self.text_cfg, self.kv_spec["layer_types"], self.kv_spec["sliding_window"],
                self.max_seq_len, self.device, self.dtype,
            )
            buffers = self._graph.buffers
            self._graph.capture(lambda: self.decoder.step(buffers.tok_buf, buffers.pos0_i32), self.decoder.reset)
            self.decoder.warm_up()
            self.decode_backend = "decoder_graph"
        return self.decode_backend

    def _ready(self) -> Decoder:
        self.capture_decode_graph()
        return self.decoder

    @property
    def attention_kv(self) -> Optional[torch.Tensor]:
        return self._ready().attention_kv

    def recurrent_state(self) -> Tuple[torch.Tensor, ...]:
        return self._ready().recurrent_state()

    def reset_state(self) -> None:
        self._ready().reset()

    @torch.no_grad()
    def embed_tokens(self, ids: List[int]) -> torch.Tensor:
        """Token embeddings `(1, len(ids), H)`."""
        return self._ready().layout.embed(torch.tensor([ids], device=self.device))

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Logits `(B, T, V)` of whole sequences, computed by the kernels that serve. Overwrites the caches."""
        return self._ready().forward_logits(input_ids)

    def prefill(
        self,
        ids: List[int],
        pos0: int = 0,
        chunk_size: int = PREFILL_CHUNK,
        on_chunk: Optional[Callable[[int], bool]] = None,
    ) -> Optional[torch.Tensor]:
        """Logits `(1, V)` after `ids`, or None when `on_chunk(end)` stopped it."""
        return self._ready().prefill(self.embed_tokens(ids), pos0, chunk_size, on_chunk)

    @torch.no_grad()
    def decode_step(self, token_id: int, pos: int) -> torch.Tensor:
        """Logits `(1, 1, V)` after `token_id` at `pos`. The next step overwrites them."""
        self._ready()
        return self._graph.replay(token_id, pos)

    def benchmark_decode(self, n_steps: int = 128, warmup: int = 16) -> Tuple[float, float]:
        """`(tokens per second, milliseconds per token)` of steady one-token decode."""
        return self._graph.benchmark(self._ready().reset, n_steps, warmup)

    @torch.no_grad()
    def check_single_step_parity(self, token_id: int = 1) -> Dict[str, float]:
        """Compare single-token decode logits against full `forward_logits` at pos=0."""
        ref = self.forward_logits(torch.tensor([[token_id]], dtype=torch.long))[0, 0].float()
        self.reset_state()
        got = self.decode_step(token_id, 0)[0, -1].float()
        diff = (ref - got).abs()
        return {
            "max_abs_diff": float(diff.max().item()),
            "mean_abs_diff": float(diff.mean().item()),
            "cosine_sim": float(F.cosine_similarity(ref.unsqueeze(0), got.unsqueeze(0)).item()),
            "top1_match": float(ref.argmax().item() == got.argmax().item()),
        }

    def describe(self, hbm_gb_s: float = 936.0) -> Dict[str, Any]:
        """Return runner metadata, exact KV bytes, and roofline tok/s prediction."""
        return {
            "model_dir": self.model_dir,
            "model_type": self.kv_spec["model_type"],
            "is_water": self.is_water,
            "is_drafter": self.is_drafter,
            "decode_backend": self.decode_backend,
            "max_seq_len": self.max_seq_len,
            "num_layers": self.kv_spec["num_layers"],
            "kv_cache_bytes": self.kv_cache_bytes,
            "active_weight_bytes": self.active_weight_bytes,
            "roofline_tok_s": round(
                predict_decode_tok_s(self.active_weight_bytes, self.kv_spec["num_layers"], hbm_gb_s), 1
            ),
            "load_stats": self.load_stats,
        }


__all__ = ["GenericWaterRunner", "UnsupportedArchitecture", "load_water_model"]
