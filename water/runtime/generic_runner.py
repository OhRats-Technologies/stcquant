"""Loads a checkpoint and runs it on the shared decoder (`water/decoder`) with captured graphs.

A model whose layers have no Water kernel raises `UnsupportedArchitecture`. There is no slower path behind it.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from water.decoder.block import BatchGraph, TokenGraph
from water.decoder.caches import SlotRows
from water.decoder.layout import Embedding, read_layout
from water.decoder.parts import Span, Workspace
from water.decoder.decoder import PREFILL_CHUNK, Decoder, UnsupportedArchitecture
from water.kv.kv_cache import SlotKVCache, StaticKVCache
from water.models.nemochonk import is_nemochonk_pack, read_nemochonk_layout
from water.planning.kv_math import HEADROOM_BYTES, RING_EXTRA, choose_optimal_kv_plan, max_context_for_budget, read_model_kv_spec, static_kv_bytes
from water.runtime.base_checkpoint import attach_ngram_tables
from water.runtime.model_loader import load_water_model
from water.planning.rd_math import predict_decode_tok_s
from water.planning.size_math import is_speculative_drafter, read_moe_config, scan_model_tensor_specs
from water.runtime.prefix_session import RunnerCaches


def _dir_safetensors_bytes(model_dir: str) -> int:
    return sum(
        os.path.getsize(os.path.join(model_dir, name))
        for name in os.listdir(model_dir)
        if name.endswith(".safetensors")
    )


class GenericWaterRunner:
    """Water packs and BF16 checkpoints of every architecture the shared decoder knows.

    A model with attention only keeps its keys and values in a `StaticKVCache`, which drafts, packed keys and
    batches of requests build on. Recurrent layers keep their state in the decoder.
    """

    def __init__(
        self,
        model_dir: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_seq_len: int = 2048,
        cpu_passthrough_regex: Optional[str] = None,
        cpu_embed: bool = False,
        kv_bits: Tuple[int, int] = (0, 0),
        text_only: bool = False,
        source_dir: Optional[str] = None,
    ) -> None:
        """`max_seq_len` 0 takes the largest context that fits. `kv_bits` are those of packed keys and values:
        0 for BF16, -1 to pack them where BF16 leaves too little context. `source_dir` holds what a pack leaves out."""
        self.model_dir = model_dir
        self.device = torch.device(device)
        self.dtype = dtype
        self.kv_spec = read_model_kv_spec(model_dir)
        self.n_experts, self.n_experts_per_tok = read_moe_config(model_dir)
        self.is_drafter = is_speculative_drafter(model_dir)
        self.active_weight_bytes = self._estimate_active_weight_bytes()
        in_host_memory = [r for r in (cpu_passthrough_regex, r"embed_tokens" if cpu_embed else None) if r]
        if is_nemochonk_pack(model_dir):
            self.model = self.cfg = self.text_cfg = None
            self.is_water, self.load_stats = True, {}
            layout = read_nemochonk_layout(model_dir, self.device)
        else:
            self.model, self.cfg, self.text_cfg, self.is_water, self.load_stats = load_water_model(
                model_dir, self.device, dtype=dtype, cpu_passthrough_regex="|".join(in_host_memory) or None, text_only=text_only
            )
            attach_ngram_tables(self.model, getattr(self.text_cfg, "ple_layer_ids", None) or [], model_dir, source_dir, self.device)
            layout = read_layout(self.model, self.text_cfg, self.kv_spec["layer_types"], self.kv_spec["sliding_window"], self.device, dtype)
        self.decoder = Decoder(layout, self.device, dtype)
        self.max_seq_len = int(max_seq_len)
        self._kv_bits = kv_bits
        self.decode_backend = "uninitialized"
        self.pending: List[int] = []
        self._caches = None
        self._step: Optional[TokenGraph] = None
        self._block: Optional[TokenGraph] = None
        self._drafter = None
        self._batch: Optional[BatchGraph] = None
        self._last_slots: List[SlotKVCache] = []

    def allocate(self) -> None:
        """Make the caches, in the memory that the weights of this model and of any drafter leave free."""
        spec, native = self.kv_spec, int(self.kv_spec["max_position_embeddings"])
        torch.cuda.empty_cache()
        budget = max(0, torch.cuda.mem_get_info(self.device)[0] - HEADROOM_BYTES - self.decoder.layout.prompt_bytes)
        sizes = (spec["num_kv_heads"], spec["head_dim"], spec["layer_types"], spec["sliding_window"])
        attention_only = all(t in ("full_attention", "sliding_attention") for t in spec["layer_types"])
        bits, wanted = (0, 0), min(self.max_seq_len, native)
        if self._kv_bits != (0, 0):
            if not attention_only or spec["head_dim"] != 128:
                if min(self._kv_bits) > 0:
                    raise UnsupportedArchitecture("packed keys and values need attention layers with heads of 128")
            else:
                plan = choose_optimal_kv_plan(native, budget, *sizes, spec["model_type"], wanted, *self._kv_bits, supports_quant_kv=True)
                bits, wanted = (plan["kv_bits_k"], plan["kv_bits_v"]), plan["context"]
        if wanted <= 0:
            wanted, _ = max_context_for_budget(native, budget, *sizes, *bits)
        self.kv_cache_bytes = static_kv_bytes(max(1, wanted), *sizes, RING_EXTRA, *bits)
        if wanted <= 0 or self.kv_cache_bytes > budget:
            raise RuntimeError(f"A context of {wanted} tokens needs {self.kv_cache_bytes / 2**30:.2f} GiB; {budget / 2**30:.2f} GiB are free")
        self._make_caches(wanted, bits, attention_only)
        how = f"packed to {bits[0]} and {bits[1]} bits" if min(bits) > 0 else "BF16"
        print(f"[runner] context of {wanted} tokens, keys and values in {how}, {self.kv_cache_bytes / 2**30:.2f} GiB", flush=True)

    def _make_caches(self, context: int, bits: Tuple[int, int], attention_only: bool) -> None:
        lay = self.decoder.layout
        self.max_seq_len, self.kv = context, None
        if attention_only:
            self.kv = StaticKVCache(
                len(lay.layers), lay.kv_heads, lay.head_dim, context, self.device, self.dtype, lay.sliding_window,
                [layer.kind for layer in lay.layers], RING_EXTRA, min(bits) > 0, *bits,
            )
        self.decoder.allocate(context, self.kv)
        self._caches = self.kv if self.kv is not None else RunnerCaches(self)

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
        """Capture the one-token step, unless drafts take its place, and compile what prompts use. Clears the caches."""
        if self.decode_backend == "uninitialized":
            self._ready()
            if self._block is None:
                self._step = TokenGraph(self.decoder, 1)
                self._step.capture()
            self.decoder.warm_up()
            self.decode_backend = "decoder_graph"
        return self.decode_backend

    def _ready(self) -> Decoder:
        if self._caches is None:
            self.allocate()
        return self.decoder

    @property
    def caches(self):
        """What `PrefixSession` cuts, copies and restores."""
        self._ready()
        return self._caches

    @property
    def attention_rows(self) -> Tuple[torch.Tensor, ...]:
        return self.decoder.attention_rows

    def recurrent_state(self) -> Tuple[torch.Tensor, ...]:
        return self.decoder.recurrent_state()

    def reset_state(self) -> None:
        self._ready().reset()

    @torch.no_grad()
    def embed_tokens(self, ids: List[int]) -> torch.Tensor:
        """Token embeddings `(1, len(ids), H)`."""
        return self.decoder.layout.embed(torch.tensor([ids], device=self.device))

    @property
    def raw_embeddings(self) -> Embedding:
        """The embeddings as a drafter reads them: without the model's own norm."""
        return self.decoder.layout.embed

    @property
    def lm_head(self) -> Callable[[torch.Tensor], torch.Tensor]:
        return self.decoder.layout.lm_head

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Logits `(B, T, V)` of whole sequences, computed by the kernels that serve. Overwrites the caches."""
        return self._ready().forward_logits(input_ids)

    @torch.no_grad()
    def prefill(
        self,
        ids: List[int],
        pos0: int = 0,
        chunk_size: int = PREFILL_CHUNK,
        on_chunk: Optional[Callable[[int], bool]] = None,
        fill: Optional[Callable[[torch.Tensor, int], None]] = None,
    ) -> Optional[torch.Tensor]:
        """Logits `(1, V)` after `ids`, or None when `on_chunk(end)` stopped it.

        `fill(embeds, position)` may overwrite embeddings of a chunk, as images do.
        """
        def embed(start: int, end: int) -> torch.Tensor:
            embeds = self.embed_tokens(ids[start:end])
            if fill is not None:
                embeds = embeds.clone()
                fill(embeds, pos0 + start)
            return embeds

        self.capture_decode_graph()  # clears the caches, so it comes before the first prompt
        taps = self._drafter.layers if self._drafter is not None else ()
        start, h = 0, None
        for end, h, tapped in self.decoder.chunks(embed, ids, pos0, chunk_size, taps):
            if taps and end > len(ids) - self._drafter.window:
                self._drafter.ingest(pos0 + start, torch.cat([tapped[i] for i in taps], dim=-1))
            start = end
            if on_chunk is not None and not on_chunk(pos0 + end):
                return None
        return self.lm_head(h[:, -1:])[0]

    @torch.no_grad()
    def decode_step(self, token_id: int, pos: int) -> torch.Tensor:
        """Logits `(1, V)` after `token_id` at `pos`. The next step overwrites them."""
        self.capture_decode_graph()
        logits = self._step.run([token_id], pos)
        if self.kv is not None:
            self.kv.compact_accepted(pos, [0])
        return logits

    # -- drafts ---------------------------------------------------------------------------------
    def enable_drafts(self, drafter) -> None:
        """Capture the check of `drafter.width` tokens, which then takes the place of the one-token step."""
        self._ready()
        self.decoder.allow_drafts(drafter.width)
        self._drafter = drafter
        self._block = TokenGraph(self.decoder, drafter.width, drafted=True, taps=drafter.layers)
        self._block.capture()
        self.decoder.reset()

    def check(self, draft, pos: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Best tokens, logits and drafter features of a drafted tree whose root is the token at `pos`."""
        self._block.run(draft.tokens, pos, draft.depths, draft.mask, self.pending)
        self.pending = []
        return self._block.best, self._block.logits, self._block.features

    def accept(self, pos: int, nodes: List[int], tokens: List[int]) -> None:
        """Keep the cache rows of these nodes and drop the rest. Recurrent state reads them with the next block."""
        if self.kv is not None:
            self.kv.compact_accepted(pos, nodes)
        else:
            self.pending = list(tokens)

    # -- several requests at once ----------------------------------------------------------------
    @torch.no_grad()
    def forward_slots(
        self, ids: List[int], slots: Sequence[SlotKVCache], lengths: Sequence[int],
        shared: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Append `lengths[i]` of the `ids` to `slots[i]`. Logits `(len(slots), V)` after the last token of each."""
        positions = [slot.seq_len + j for slot, n in zip(slots, lengths) for j in range(n)]
        rows = torch.tensor(positions, device=self.device, dtype=torch.int32)
        caches = {i: SlotRows(i, slots, lengths, shared) for i in range(len(self.decoder.mixers))}
        h = self.decoder.forward(self.embed_tokens(ids), Span(rows, Workspace(self.device, len(ids)), caches=caches))
        for slot, n in zip(slots, lengths):
            slot.seq_len += n
        last = torch.tensor(lengths, device=self.device).cumsum(0) - 1
        return self.lm_head(h[:, last])[0]

    @torch.no_grad()
    def step_slots(
        self, ids: List[int], slots: Sequence[SlotKVCache], shared: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Append one token to each slot. Logits `(len(slots), V)`, which the next step overwrites.

        A capture takes the time of two to three steps that are launched one kernel at a time, and saves it within about
        six, so it waits until the same slots step twice in a row.
        """
        if self._batch is None or not self._batch.serves(slots):
            self._batch = None
            again = len(slots) == len(self._last_slots) and all(a is b for a, b in zip(slots, self._last_slots))
            self._last_slots = list(slots)
            if not again or not self._own_prefixes(slots, shared):
                return self.forward_slots(ids, slots, [1] * len(slots), shared)
            self._batch = BatchGraph(self.decoder, slots, ids)
        return self._batch.run(ids)

    def _own_prefixes(self, slots: Sequence[SlotKVCache], shared) -> bool:
        """Give each slot its own copy of a shared prefix, as a graph needs. False if they do not fit."""
        need = sum(slot.own_prefix_bytes() for slot in slots)
        if need and need + HEADROOM_BYTES > torch.cuda.mem_get_info(self.device)[0]:
            return False
        for slot in slots:
            slot.own_prefix(shared)
        return True

    def forget_slots(self) -> None:
        """Let go of the slots of the last batch."""
        self._batch, self._last_slots = None, []

    def benchmark_decode(self, n_steps: int = 128, warmup: int = 16) -> Tuple[float, float]:
        """`(tokens per second, milliseconds per token)` of steady one-token decode."""
        self.capture_decode_graph()
        self.reset_state()
        return self._step.benchmark(n_steps, warmup)

    @torch.no_grad()
    def check_single_step_parity(self, token_id: int = 1) -> Dict[str, float]:
        """Compare single-token decode logits against full `forward_logits` at pos=0."""
        ref = self.forward_logits(torch.tensor([[token_id]], dtype=torch.long))[0, 0].float()
        self.reset_state()
        got = self.decode_step(token_id, 0)[0].float()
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
            "kv_cache_bytes": getattr(self, "kv_cache_bytes", 0),
            "active_weight_bytes": self.active_weight_bytes,
            "roofline_tok_s": round(
                predict_decode_tok_s(self.active_weight_bytes, self.kv_spec["num_layers"], hbm_gb_s), 1
            ),
            "load_stats": self.load_stats,
        }


__all__ = ["GenericWaterRunner", "UnsupportedArchitecture", "load_water_model"]
