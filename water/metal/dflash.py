"""DFlash-2 drafting on Apple GPUs for `MetalMuse`.

The drafter guesses a whole block at once: the last token followed by mask tokens goes through five layers that attend
to projected hidden states of the model (`ingest`) and to each other. It shares the model's scratch buffers and head.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from water.codecs.cpu_reference import PackReader
from water.metal.muse import MetalMuse, Packed, tune_shapes, write_positions
from water.targets.base import Buffer, Graph, Launch
from water.targets.metal_muse_synth import QUERY_ROWS, attention_name, synthesize_batch_attention, synthesize_drafter

_u32, _f32 = ctypes.c_uint32, ctypes.c_float


@dataclass(frozen=True)
class Conv:
    predict: Packed
    taps: Tuple[Buffer, Buffer]  # before and after the sublayer


@dataclass(frozen=True)
class DraftLayer:
    norms: Tuple[Buffer, Buffer]
    convs: Tuple[Conv, Conv]
    q: Packed
    kv: Tuple[Packed, Packed]
    o: Packed
    mlp_in: Tuple[Packed, Packed]
    down: Packed
    q_norm: Buffer
    k_norm: Buffer
    k_cache: Buffer
    v_cache: Buffer


@dataclass(frozen=True)
class Positions:
    base: Buffer
    cos: Buffer
    sin: Buffer


class MetalDFlash:
    def __init__(self, pack_dir: str, model: MetalMuse, tuning_cache: str) -> None:
        pack = PackReader(pack_dir)
        self.cfg, self.model, self.be, self.ops = pack.config, model, model.be, model.ops
        c, draft = self.cfg, self.cfg["dflash_config"]
        if list(draft["target_layer_ids"]) != model.taps:
            raise ValueError(f"the drafter reads layers {draft['target_layer_ids']}, the model captures {model.taps}")
        self.block, self.mask, self.rows = draft["block_size"], draft["mask_token_id"], model.ring_rows
        if self.block != model.check.tokens:
            raise ValueError(f"the drafter writes {self.block} tokens, the model checks {model.check.tokens}")
        self.group = draft["conv_group_size"]
        self.ranks = self.cfg["dflash_config"]["selector_top_k"]  # guesses returned per position
        self._kernels = self.be.compile(synthesize_drafter(self.ranks))

        def weights(name: str) -> Buffer:
            return self.ops.put(pack.passthrough(name).float())

        def load(name: str) -> Packed:
            return self.ops.load(pack, name)

        def conv(name: str) -> Conv:
            taps = pack.passthrough(f"{name}.base_kernel").float()
            return Conv(load(f"{name}.kernel_projection"), (self.ops.put(taps[0]), self.ops.put(taps[1])))

        size = 2 * c["num_key_value_heads"] * self.rows * c["head_dim"]
        self.layers: List[DraftLayer] = []
        for i in range(c["num_hidden_layers"]):
            pre = f"layers.{i}."
            self.layers.append(DraftLayer(
                (weights(pre + "input_layernorm.weight"), weights(pre + "post_attention_layernorm.weight")),
                (conv(pre + "attention_conv"), conv(pre + "mlp_conv")), load(pre + "self_attn.q_proj"),
                (load(pre + "self_attn.k_proj"), load(pre + "self_attn.v_proj")), load(pre + "self_attn.o_proj"),
                (load(pre + "mlp.gate_proj"), load(pre + "mlp.up_proj")), load(pre + "mlp.down_proj"),
                weights(pre + "self_attn.q_norm.weight"), weights(pre + "self_attn.k_norm.weight"),
                self.be.alloc(size), self.be.alloc(size)))
        self.fc, self.context_norm, self.norm = load("fc"), weights("hidden_norm.weight"), weights("norm.weight")
        every = [self.fc] + [m for x in self.layers for m in (x.q, *x.kv, x.o, *x.mlp_in, x.down, *(v.predict for v in x.convs))]
        self.ops.shapes.update(tune_shapes(self.be, every, (model.check.tokens, model.prompt.tokens), tuning_cache, model.log))
        largest = model.prompt.tokens
        self._wide = self.be.alloc(2 * largest * self.fc.k)
        self._delta = self.be.alloc(2 * self.block * 4 * (c["hidden_size"] // self.group))
        self._mixed = self.be.alloc(4 * self.block * c["hidden_size"])
        # The k and v projections of the context for all layers, which overlap on the GPU.
        self._context_kv = [self.be.alloc(2 * largest * c["num_key_value_heads"] * c["head_dim"]) for _ in range(2 * len(self.layers))]
        self._guesses, self._scores = (self.be.alloc(4 * self.block * self.ranks) for _ in range(2))
        self._draft_at, self._draft = self._positions(self.block), None
        self._draft = self.be.capture(self._draft_launches())
        self._ingest: Dict[int, Tuple[Positions, Graph]] = {}
        for batch in (model.check, model.tree, model.prompt):
            at = self._positions(batch.tokens)
            self._ingest[id(batch)] = (at, self.be.capture(self._ingest_launches(batch, at)))

    def _positions(self, t: int) -> Positions:
        d = self.cfg["head_dim"]
        return Positions(self.be.alloc(4), self.be.alloc(2 * t * d), self.be.alloc(2 * t * d))

    def _go(self, name: str, args: Sequence[Any], t: int, wait: bool = True) -> Launch:
        return Launch(self.be.kernel(self._kernels, name), tuple(args), (t, 1, 1), (32, 1, 1), wait=wait)

    def _store(self, layer: DraftLayer, k: Buffer, v: Buffer, at: Positions, t: int, wait: bool) -> Launch:
        n_kv = self.cfg["num_key_value_heads"]
        return self.model._go("store_kv", (k, v, at.cos, at.sin, at.base, layer.k_cache, layer.v_cache, layer.k_norm, _u32(n_kv),
                                           _u32(self.rows), _u32(t), _u32(1), _f32(1.0), _f32(self.cfg["rms_norm_eps"])),
                              (n_kv, t, 1), wait=wait)

    def _draft_launches(self) -> List[Launch]:
        c, b, ops, t, at = self.cfg, self.model._scratch, self.ops, self.block, self._draft_at
        hidden, d, eps = c["hidden_size"], c["head_dim"], _f32(c["rms_norm_eps"])
        n_h, n_kv, groups = c["num_attention_heads"], c["num_key_value_heads"], hidden // self.group
        h, factor, out = b["h"], b["factor"], []
        attend = self.be.kernel(self.be.compile(synthesize_batch_attention(d, t, "block")), attention_name(t, "block"))
        half_delta = 2 * 2 * groups  # bytes of one token's two taps; the prediction holds `before` then `after`

        def before(conv: Conv, norm: Buffer) -> None:
            out.append(self.model._go("row_factor", (h, factor, _u32(hidden), eps), (t, 1, 1)))
            out.extend(ops.project([conv.predict], "scaled", (h, norm, factor), (self._delta,), t, b["x"]))
            out.append(self._go("conv_in", (h, norm, factor, self._delta, conv.taps[0], self._mixed, _u32(hidden), _u32(groups)), t))

        def after(conv: Conv) -> None:
            delta = self._delta.view(half_delta, self._delta.nbytes - half_delta)
            out.append(self._go("conv_out", (b["y"], delta, conv.taps[1], h, _u32(hidden), _u32(groups)), t))

        for x in self.layers:
            before(x.convs[0], x.norms[0])
            out += ops.project((x.q, *x.kv), "plain", (self._mixed,), (b["q"], self._context_kv[0], self._context_kv[1]), t, b["x"])
            out.append(self.model._go("prepare_q", (b["q"], at.cos, at.sin, b["queries"], x.q_norm, _u32(n_h), _u32(0), _u32(t), _u32(1),
                                                    _f32(1.0), eps), (n_h, t, 1)))
            out.append(self._store(x, self._context_kv[0], self._context_kv[1], at, t, wait=False))
            out.append(Launch(attend, (b["queries"], x.k_cache, x.v_cache, at.base, b["attn"], _u32(n_h), _u32(n_h // n_kv),
                                       _u32(self.rows), _u32(c["sliding_window"])), (n_kv, n_h // n_kv * t // QUERY_ROWS, 1), (32, 1, 1)))
            out += ops.project([x.o], "plain", (b["attn"],), (b["y"],), t, b["x"])
            after(x.convs[0])
            before(x.convs[1], x.norms[1])
            out += ops.project(x.mlp_in, "plain", (self._mixed,), (b["g"], b["u"]), t, b["x"])
            out += ops.project([x.down], "silu_mul", (b["g"], b["u"]), (b["y"],), t, b["x"])
            after(x.convs[1])
        vocab, logits = self.model.cfg["vocab_size"], self.model.check.logits
        out.append(self.model._go("row_factor", (h, factor, _u32(hidden), eps), (t, 1, 1)))
        out += ops.project([self.model.head], "scaled", (h, self.norm, factor), (logits,), t, b["x"])
        threads = 128
        out.append(Launch(self.be.kernel(self._kernels, "best_rows"), (logits, self._guesses, self._scores, _u32(vocab)), (t, 1, 1), (threads, 1, 1),
                          shared_bytes=8 * self.ranks * threads))
        return out

    def _ingest_launches(self, batch: Any, at: Positions) -> List[Launch]:
        c, b, t = self.cfg, self.model._scratch, batch.tokens
        out = self.ops.project([self.fc], "plain_half", (batch.taps,), (b["y"],), t, [self._wide])
        out.append(self._go("row_factor_half", (b["y"], b["factor"], _u32(c["hidden_size"]), _f32(c["rms_norm_eps"])), t))
        out += self.ops.project([m for x in self.layers for m in x.kv], "scaled_half", (b["y"], self.context_norm, b["factor"]),
                                self._context_kv, t, b["x"])
        return out + [self._store(x, self._context_kv[2 * i], self._context_kv[2 * i + 1], at, t, wait=i == 0)
                      for i, x in enumerate(self.layers)]

    # -- running -----------------------------------------------------------------------------------
    def ingest(self, batch: Any, base: int, nodes: Sequence[int]) -> None:
        """Queue the hidden states of rows `nodes` of the last `batch` as context at positions base, base + 1, ..."""
        at, graph = self._ingest[id(batch)]
        if list(nodes) != list(range(len(nodes))):
            taps = np.frombuffer(self.be.host_view(batch.taps), np.uint16).reshape(batch.tokens, -1)
            taps[: len(nodes)] = taps[list(nodes)]
        write_positions(self.be, at, base, np.arange(batch.tokens), self.cfg)
        graph.replay()

    def draft(self, token: int, base: int) -> Tuple[np.ndarray, np.ndarray]:
        """The best guesses for each position after `token`, which sits at `base`, and their logits. Row i is position base + i.

        These are the logits before the output multiplier and soft cap of the target model. The capped ones are far too flat
        to be read as probabilities of a guess.
        """
        self.be.write(self.model._scratch["h"], self.model.embedding.raw([token] + [self.mask] * (self.block - 1)).reshape(-1).view(np.uint8))
        write_positions(self.be, self._draft_at, base, np.arange(self.block), self.cfg)
        self._draft.replay()
        self.be.synchronize()
        ids = np.frombuffer(self.be.host_view(self._guesses), np.uint32).reshape(self.block, self.ranks)
        return ids, np.frombuffer(self.be.host_view(self._scores), np.float32).reshape(self.block, self.ranks)
