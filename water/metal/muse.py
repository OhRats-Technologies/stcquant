"""Muse Glimmer (text) from a Water pack on Apple GPUs.

One launch list covers a batch of T tokens. Small batches check drafted tokens and return logits; larger ones fill the
cache with a prompt. The host writes the normalized embeddings and the position data of a batch, so the 2.5 GiB embedding
table stays on disk and out of GPU memory.
"""

from __future__ import annotations

import ctypes
import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from water.codecs.emit import CODEC_SPECS
from water.codecs.cpu_reference import PackReader, load_codebooks
from water.codecs.trellis2d.embedding import PackedEmbedding
from water.codecs.rht import get_rht_perm, get_rht_signs, largest_pow2_divisor
from water.targets.base import Buffer, Graph, Launch
from water.targets.metal import MetalBackend
from water.targets.metal_kv_synth import (
    BLOCK,
    CHUNK,
    SEAL,
    SEGMENTS,
    SINK,
    level_table,
    pack_layout,
    packed_attention_name,
    signs,
    synthesize_attention_part,
    synthesize_codec,
    synthesize_packed_attention,
)
from water.targets.metal_muse_synth import QUERY_ROWS, attention_name, synthesize_batch_attention, synthesize_blocks
from water.targets.metal_narrow_synth import OPERAND_COLUMN, RegisterShape, register_gemm_name, synthesize_layout_probe, synthesize_register_gemm
from water.targets.metal_prefill_synth import KEY_BLOCK
from water.targets.metal_synth import rht_name, synthesize_rht

_u32, _f32 = ctypes.c_uint32, ctypes.c_float
PREFIX = "model.language_model."


@dataclass(frozen=True)
class Packed:
    """One packed projection on the GPU."""

    rate: float
    n: int
    k: int
    seed: int
    words: Buffer
    row_scale: Buffer
    col_inv: Optional[torch.Tensor]

    @property
    def block(self) -> int:
        return largest_pow2_divisor(self.k)

    @property
    def input_key(self) -> Tuple[int, int, bytes]:
        """Layers with equal keys see the same transformed input and share one RHT launch."""
        return self.k, self.seed, b"" if self.col_inv is None else self.col_inv.numpy().tobytes()


class PackedOps:
    """Packed projections and the launches that apply them to a batch. Shared by the model and its drafter."""

    def __init__(self, be: MetalBackend, shapes: Dict[Tuple[float, int], RegisterShape]) -> None:
        self.be, self.shapes = be, shapes
        self._raw = load_codebooks()
        self._codebooks: Dict[float, Buffer] = {}
        self._tables: Dict[Any, Tuple[Buffer, Buffer, Buffer]] = {}
        self.weight_bytes = 0

    def put(self, t: Any) -> Buffer:
        if isinstance(t, torch.Tensor):
            t = (t.contiguous().view(torch.uint16) if t.dtype == torch.bfloat16 else t.contiguous()).numpy()
        arr = np.ascontiguousarray(t)
        buf = self.be.alloc(arr.nbytes)
        self.be.write(buf, arr.reshape(-1).view(np.uint8))
        return buf

    def load(self, pack: PackReader, name: str) -> Packed:
        p = pack.packed(name + ".weight")
        if int(p["mode"]) != 4:
            raise NotImplementedError(f"{name}: pack mode {int(p['mode'])}")
        n, k, seed = (int(v) for v in p["shape"].tolist())
        words, scale = self.put(p["W_packed"]), self.put(p["row_eff_scale"].float())
        self.weight_bytes += words.nbytes + scale.nbytes
        return Packed(float(p["rate"]), n, k, seed, words, scale, 1.0 / p["col_scale"].float() if "col_scale" in p else None)

    def codebook(self, rate: float) -> Buffer:
        if rate not in self._codebooks:
            self._codebooks[rate] = self.put(self._raw.get(rate, np.zeros((1, 2), np.float16)))
        return self._codebooks[rate]

    def _rht_tables(self, m: Packed) -> Tuple[Buffer, Buffer, Buffer]:
        if m.input_key not in self._tables:
            cpu = torch.device("cpu")
            perm = get_rht_perm(m.k, cpu, m.seed + 31)[0]
            s1, s2 = get_rht_signs(m.block, cpu, m.seed)
            pre = s1.repeat(m.k // m.block)
            pre = pre if m.col_inv is None else pre * m.col_inv[perm]
            self._tables[m.input_key] = (self.put(perm.int()), self.put(pre), self.put(s2 / m.block))
        return self._tables[m.input_key]

    def gemm(self, m: Packed, x: Buffer, y: Buffer, tokens: int, wait: bool, shape: Optional[RegisterShape] = None) -> Launch:
        shape = shape or self.shapes[(m.rate, tokens)]
        kernel = self.be.kernel(self.be.compile(synthesize_register_gemm(m.rate, tokens, shape)), register_gemm_name(m.rate, tokens))
        cb = self.codebook(m.rate)
        local = shape.codebook_space == "threadgroup" and CODEC_SPECS[m.rate].codec == "trellis2d"
        return Launch(kernel, (m.words, cb, x, m.row_scale, y, _u32(m.n), _u32(-(-m.k // 128))),
                      (-(-m.n // (16 * shape.half_tiles * shape.simdgroups)), 1, 1), (32 * shape.simdgroups, 1, 1),
                      shared_bytes=cb.nbytes if local else 0, wait=wait)

    def project(self, mods: Sequence[Packed], source: str, inputs: Sequence[Any], outs: Sequence[Buffer], tokens: int,
                scratch: Sequence[Buffer]) -> List[Launch]:
        """RHTs of the distinct inputs of `mods`, then their GEMMs, overlapping within each stage."""
        moved: Dict[Any, Buffer] = {}
        out: List[Launch] = []
        for m in mods:
            if m.input_key not in moved:
                moved[m.input_key] = scratch[len(moved)]
                blocks = m.k // m.block
                kernel = self.be.kernel(self.be.compile(synthesize_rht(source, m.block, blocks, OPERAND_COLUMN)), rht_name(source, m.block))
                out.append(Launch(kernel, (*self._rht_tables(m), moved[m.input_key], *inputs), (tokens * blocks, 1, 1),
                                  (m.block // 16, 1, 1), shared_bytes=4 * m.block, wait=not out))
        return out + [self.gemm(m, moved[m.input_key], y, tokens, wait=i == 0) for i, (m, y) in enumerate(zip(mods, outs))]


REGISTER_SHAPES = [RegisterShape(sg, h, space) for sg in (2, 4) for h in (1, 2) for space in ("constant", "threadgroup")]


def check_layout(be: MetalBackend) -> None:
    """The register kernels rely on where the matrix units keep their operands, which a new GPU or macOS may change."""
    for rows, transposed in ((16, True), (32, True), (32, False)):
        wrong = be.alloc(4)
        be.launch(Launch(be.kernel(be.compile(synthesize_layout_probe(rows, 128, transposed)), "probe_layout"), (wrong,), (1, 1, 1), (32, 1, 1)))
        be.synchronize()
        if np.frombuffer(be.read(wrong), np.uint32)[0]:
            raise NotImplementedError(f"{be.arch()} keeps a {rows}-row operand (transposed={transposed}) in another register order")


def tune_shapes(be: MetalBackend, mods: Sequence[Packed], batch_sizes: Sequence[int], cache: str, log) -> Dict[Tuple[float, int], RegisterShape]:
    """The fastest GEMM shape per rate and batch size on this device, measured once on a real layer and saved."""
    key = f"{be.arch()}/register-gemm-float-2"
    saved = json.load(open(cache)) if os.path.exists(cache) else {}
    known = saved.setdefault(key, {})
    ops, out = PackedOps(be, {}), {}
    largest = {m.rate: m for m in sorted(mods, key=lambda m: m.n * m.k)}
    for rate, m in sorted(largest.items()):
        for t in batch_sizes:
            name = f"{rate}/{t}"
            if name not in known:
                x, y = be.alloc(2 * t * m.k), be.alloc(2 * t * m.n)
                graphs = [be.capture([ops.gemm(m, x, y, t, True, shape)]) for shape in REGISTER_SHAPES]
                times: List[List[float]] = [[] for _ in graphs]
                for _ in range(6):
                    for graph, row in zip(graphs, times):
                        graph.replay()
                        be.synchronize()
                        row.append(be.last_gpu_seconds)
                best = int(np.argmin([np.median(row[1:]) for row in times]))
                known[name] = asdict(REGISTER_SHAPES[best])
                log(f"tuned rate {rate}, {t} tokens: {REGISTER_SHAPES[best]}")
            out[(rate, t)] = RegisterShape(**known[name])
    with open(cache, "w") as f:
        json.dump(saved, f, indent=1)
    return out


@dataclass(frozen=True)
class Layer:
    attn_in: Tuple[Packed, ...]  # q, k, v, gate
    attn_out: Packed
    mlp_in: Tuple[Packed, ...]  # gate, up
    mlp_out: Packed
    norms: Tuple[Buffer, Buffer, Buffer, Buffer]
    rope: bool
    window: int  # visible positions; at most `rows`, so position + window never overflows
    rows: int  # cache rows
    k_cache: Buffer
    v_cache: Buffer
    packed: Tuple[Buffer, ...] = ()  # the packed rows of k and v, for a full-attention layer with a packed cache
    sinks: Tuple[Buffer, ...] = ()  # the exact first rows of k and v


@dataclass
class Batch:
    """The graph of T tokens and the buffers the host fills before a replay."""

    tokens: int
    graph: Graph
    launches: List[Launch]
    h: Buffer
    base: Buffer
    cos: Buffer
    sin: Buffer
    ancestors: Optional[Buffer]
    depths: Optional[Buffer]
    logits: Optional[Buffer]
    top3: Optional[Buffer]
    taps: Optional[Buffer]


class Embedding:
    """Rows of the token embeddings: BF16 read from the pack through the page cache, or packed rows decoded on the CPU."""

    def __init__(self, pack: PackReader, eps: float) -> None:
        name = PREFIX + "embed_tokens.weight"
        self._eps = eps
        self._packed = None
        if name in pack.manifest["quantized"]:
            self._packed = PackedEmbedding(pack.packed(name), torch.float32, torch.device("cpu"))
            self.shape = self._packed.num_embeddings, self._packed.embedding_dim
            return
        path = os.path.join(pack.dir, pack.manifest["passthrough"][name])
        with open(path, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            info = json.loads(f.read(size))[name]
        self.shape = tuple(info["shape"])
        self._table = np.memmap(path, np.uint16, "r", 8 + size + info["data_offsets"][0], self.shape)

    def raw(self, ids: Sequence[int]) -> np.ndarray:
        if self._packed is not None:
            return self._packed.rows(torch.as_tensor(np.asarray(ids, np.int64))).numpy()
        return (self._table[np.asarray(ids, np.int64)].astype(np.uint32) << 16).view(np.float32)

    def normalized(self, ids: Sequence[int]) -> np.ndarray:
        x = self.raw(ids)
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self._eps)


class PackedScratch:
    """Buffers of `packed_attention`: two decoded chunks, and the sums of each segment."""

    def __init__(self, be: MetalBackend, tokens: int, heads: int, kv_heads: int, head_dim: int, chunk: int) -> None:
        self.chunk = chunk  # rows
        self.chunks = [[be.alloc(2 * chunk * kv_heads * head_dim) for _ in "kv"] for _ in range(2)]
        self.sums = be.alloc(4 * tokens * heads * head_dim * SEGMENTS), be.alloc(8 * tokens * heads * SEGMENTS)


def packed_attention(be: MetalBackend, codec: int, t: int, view: str, queries: Buffer, rings: Sequence[Buffer], sinks: Sequence[Buffer],
                     packed: Sequence[Buffer], state: Buffer, tables: Buffer, scratch: PackedScratch, out: Buffer, extra: Sequence[Buffer],
                     heads: int, kv_heads: int, ring_rows: int, rows: int) -> List[Launch]:
    """Attention of one layer: each chunk of packed rows is decoded while the one before it is added up, then the exact rows."""
    blocks, shape = heads // kv_heads * t // QUERY_ROWS, (_u32(heads), _u32(heads // kv_heads))
    decode = be.kernel(codec, "decode_rows")
    part = be.kernel(be.compile(synthesize_attention_part(t, SEGMENTS, scratch.chunk)), "attention_part")
    attend = be.kernel(be.compile(synthesize_packed_attention(t, view, SEGMENTS)), packed_attention_name(t, view))
    launches, chunks = [], -(-rows // scratch.chunk)
    for chunk in range(chunks + 1):
        if chunk:
            launches.append(Launch(part, (queries, *scratch.chunks[(chunk - 1) % 2], state, *scratch.sums, *shape, _u32(scratch.chunk), _u32(chunk - 1)),
                                   (kv_heads, blocks, SEGMENTS), (32, 1, 1)))
        if chunk < chunks:
            launches.append(Launch(decode, (*packed, *sinks, state, tables, *scratch.chunks[chunk % 2], _u32(kv_heads), _u32(rows), _u32(chunk)),
                                   (scratch.chunk // 32, kv_heads, 1), (32, 1, 1), wait=chunk == 0))
    launches.append(Launch(attend, (queries, *rings, state, *scratch.sums, out, *extra, *shape, _u32(ring_rows), _u32(0)), (kv_heads, blocks, 1), (32, 1, 1)))
    return launches


def write_positions(be: MetalBackend, batch: Any, base: int, depths: np.ndarray, cfg: dict) -> None:
    """The first cache position of a batch and the rotation of each row."""
    d = cfg["head_dim"]
    inv = 1.0 / cfg["rope_parameters"]["rope_theta"] ** (np.arange(0, d, 2, dtype=np.float64) / d)
    angle = np.outer(base + depths.astype(np.float64), inv)
    for buf, value in ((batch.base, np.array([base], np.uint32)), (batch.cos, np.cos(angle).astype(np.float32)),
                       (batch.sin, np.sin(angle).astype(np.float32))):
        be.write(buf, value.reshape(-1).view(np.uint8))


class MetalMuse:
    def __init__(self, pack_dir: str, context: int, *, check_tokens: int, prompt_tokens: int, ring_rows: int,
                 packed_cache: bool, taps: Sequence[int], tuning_cache: str, log=print) -> None:
        """`check_tokens` and `prompt_tokens` are the batch sizes; `ring_rows` the exact cache rows of a sliding layer.

        `packed_cache` gives the full-attention layers the same ring and packs older tokens with K4V2; otherwise they keep
        every token exact. `taps` are the layers whose output the drafter reads.
        """
        self.pack = PackReader(pack_dir)
        self.cfg = c = self.pack.config.get("text_config", self.pack.config)
        if c["model_type"] != "muse_glimmer_text":
            raise NotImplementedError(c["model_type"])
        self.window = c["sliding_window"]
        least = self.window + SEAL + prompt_tokens + KEY_BLOCK
        if ring_rows % SEAL or ring_rows < least:
            raise ValueError(f"ring_rows {ring_rows}: need a multiple of {SEAL} from {least}")
        self.be, self.context, self.ring_rows = MetalBackend(), int(context), min(ring_rows, self._rows(context + prompt_tokens))
        self.rows = -(-(context + prompt_tokens) // SEAL) * SEAL
        self.packed_cache = packed_cache and self.rows > self.ring_rows
        self.sealed = 0  # tokens whose packed rows (or exact sink) are valid
        self.high = 0  # end of the cache rows written since the last reset
        self.oldest = 0  # first position whose exact rows are still in the rings
        check_layout(self.be)
        self.ops = PackedOps(self.be, {})
        self.embedding = Embedding(self.pack, c["rms_norm_eps"])
        self.taps, self.log = list(taps), log
        if self.packed_cache:
            if c["num_key_value_heads"] != 2 or c["head_dim"] != 128:
                raise NotImplementedError("the packed attention kernel covers two key/value heads of 128 elements")
            self._kv_tables = self.ops.put(np.concatenate([signs().reshape(-1), level_table()]))
            self._codec = self.be.compile(synthesize_codec(CHUNK))
            self._seal_first = self.be.alloc(4)
        self.layers = [self._layer(i) for i in range(c["num_hidden_layers"])]
        self.norm = self.ops.put(self.pack.passthrough(PREFIX + "norm.weight").float())
        self.head = self.ops.load(self.pack, "lm_head")
        mods = [m for layer in self.layers for m in (*layer.attn_in, layer.attn_out, *layer.mlp_in, layer.mlp_out)] + [self.head]
        self.ops.shapes = tune_shapes(self.be, mods, (check_tokens, prompt_tokens), tuning_cache, log)
        self._blocks = self.be.compile(synthesize_blocks(c["head_dim"]))
        self._ones = self.ops.put(np.ones(c["head_dim"], np.float32))
        self._scratch = self._buffers(max(check_tokens, prompt_tokens))
        self._seal = self.be.capture(self._seal_launches()) if self.packed_cache else None
        self.check = self._batch(check_tokens, tree=False, head=True)
        self.tree = self._batch(check_tokens, tree=True, head=True)
        self.prompt = self._batch(prompt_tokens, tree=False, head=False)
        self._moves = self.be.alloc(8 * check_tokens)
        self._compact = self.be.capture([
            self._go("compact_kv", (cache, self.tree.base, self._moves, _u32(c["num_key_value_heads"]), _u32(layer.rows),
                                    _u32(check_tokens)), (c["num_key_value_heads"], 1, 1), wait=False)
            for layer in self.layers for cache in (layer.k_cache, layer.v_cache)])

    @staticmethod
    def _rows(n: int) -> int:
        return -(-n // KEY_BLOCK) * KEY_BLOCK

    def _layer(self, i: int) -> Layer:
        c, pre = self.cfg, f"{PREFIX}layers.{i}."
        sliding = c["layer_types"][i] == "sliding_attention"
        rows = self.ring_rows if sliding or self.packed_cache else self.rows
        size = 2 * c["num_key_value_heads"] * rows * c["head_dim"]

        def load(names: str) -> Tuple[Packed, ...]:
            return tuple(self.ops.load(self.pack, pre + n) for n in names.split())

        norms = tuple(self.ops.put(1.0 + self.pack.passthrough(f"{pre}{n}_layernorm.weight").float())
                      for n in ("input", "post_attention", "pre_feedforward", "post_feedforward"))
        return Layer(load("self_attn.q_proj self_attn.k_proj self_attn.v_proj self_attn.gate_proj"), load("self_attn.o_proj")[0],
                     load("mlp.gate_proj mlp.up_proj"), load("mlp.down_proj")[0], norms, bool(c["layer_rope_theta"][i]),
                     self.window if sliding else rows, rows, self.be.alloc(size), self.be.alloc(size),
                     *([] if sliding or not self.packed_cache else self._packed_side_buffers()))

    def _packed_side_buffers(self) -> Tuple[Tuple[Buffer, ...], Tuple[Buffer, ...]]:
        n_kv, d = self.cfg["num_key_value_heads"], self.cfg["head_dim"]
        return (tuple(self.be.alloc(pack_layout(self.rows, n_kv, side)[3]) for side in "kv"),
                tuple(self.be.alloc(2 * n_kv * SINK * d) for _ in "kv"))

    def _seal_launches(self) -> List[Launch]:
        out, n_kv, tables = [], self.cfg["num_key_value_heads"], self._kv_tables
        for layer in self.layers:
            for side, cache, packed in zip("kv", (layer.k_cache, layer.v_cache), layer.packed):
                at = pack_layout(self.rows, n_kv, side)
                views = [packed.view(at[i], at[i + 1] - at[i]) for i in range(3)]
                out.append(Launch(self.be.kernel(self._codec, f"seal_{side}"),
                                  (cache, self._seal_first, *views, tables, tables.view(2048, 1024), _u32(n_kv), _u32(layer.rows), _u32(self.rows)),
                                  (n_kv, SEAL // BLOCK, 1), (BLOCK, 1, 1), wait=False))
        return out

    # -- graphs ------------------------------------------------------------------------------------
    def _go(self, name: str, args: Sequence[Any], groups: Tuple[int, int, int], threads: int = 32, wait: bool = True,
            shared: int = 0) -> Launch:
        return Launch(self.be.kernel(self._blocks, name), tuple(args), groups, (threads, 1, 1), shared_bytes=shared, wait=wait)

    def _buffers(self, t: int) -> Dict[str, Any]:
        c, be = self.cfg, self.be
        hidden, inner, d = c["hidden_size"], c["intermediate_size"], c["head_dim"]
        heads, kv = c["num_attention_heads"] * d, c["num_key_value_heads"] * d
        half = {"q": heads, "k": kv, "v": kv, "gate": heads, "queries": heads, "g": inner, "u": inner, "y": hidden}
        out = {name: be.alloc(2 * t * width) for name, width in half.items()}
        out.update(attn=be.alloc(4 * t * heads), factor=be.alloc(4 * t), h=be.alloc(4 * t * hidden),
                   x=[be.alloc(2 * t * max(hidden, inner, heads)) for _ in range(4)])
        if self.packed_cache:
            out["kv"] = PackedScratch(be, t, c["num_attention_heads"], c["num_key_value_heads"], d, CHUNK)
        return out

    def _batch(self, t: int, tree: bool, head: bool) -> Batch:
        c, be, b = self.cfg, self.be, self._scratch
        hidden, d, eps, post = c["hidden_size"], c["head_dim"], _f32(c["rms_norm_eps"]), _f32(c["post_norm_eps"])
        n_h, n_kv = c["num_attention_heads"], c["num_key_value_heads"]
        base, cos, sin = be.alloc(8), be.alloc(4 * t * d // 2), be.alloc(4 * t * d // 2)
        ancestors, depths = (be.alloc(4 * t), be.alloc(4 * t)) if tree else (None, None)
        taps = be.alloc(2 * t * hidden * len(self.taps)) if self.taps else None
        view = "tree" if tree else "chain"
        attend = be.kernel(be.compile(synthesize_batch_attention(d, t, view)), attention_name(t, view))
        if n_h // n_kv * t % QUERY_ROWS:
            raise ValueError(f"{t} tokens do not fill whole groups of {QUERY_ROWS} query rows")
        h, factor, out = b["h"], b["factor"], []

        def norm_factor() -> Launch:
            return self._go("row_factor", (h, factor, _u32(hidden), eps), (t, 1, 1))

        def head_params(heads: int, rows: int, rope: bool, scale: float) -> Tuple[Any, ...]:
            return _u32(heads), _u32(rows), _u32(t), _u32(rope), _f32(scale), eps

        for i, layer in enumerate(self.layers):
            out.append(norm_factor())
            out += self.ops.project(layer.attn_in, "scaled", (h, layer.norms[0], factor), (b["q"], b["k"], b["v"], b["gate"]), t, b["x"])
            out.append(self._go("prepare_q", (b["q"], cos, sin, b["queries"], self._ones, *head_params(n_h, 0, layer.rope, c["qk_scale_factor"])), (n_h, t, 1)))
            out.append(self._go("store_kv", (b["k"], b["v"], cos, sin, base, layer.k_cache, layer.v_cache, self._ones,
                                             *head_params(n_kv, layer.rows, layer.rope, 1.0)), (n_kv, t, 1), wait=False))
            extra = (ancestors, depths) if tree else ()
            if layer.packed:
                out += packed_attention(be, self._codec, t, view, b["queries"], (layer.k_cache, layer.v_cache), layer.sinks, layer.packed, base,
                                        self._kv_tables, b["kv"], b["attn"], extra, n_h, n_kv, layer.rows, self.rows)
            else:
                out.append(Launch(attend, (b["queries"], layer.k_cache, layer.v_cache, base, b["attn"], *extra,
                                           _u32(n_h), _u32(n_h // n_kv), _u32(layer.rows), _u32(layer.window)),
                                  (n_kv, n_h // n_kv * t // QUERY_ROWS, 1), (32, 1, 1)))
            out += self.ops.project([layer.attn_out], "sigmoid_mul", (b["attn"], b["gate"]), (b["y"],), t, b["x"])
            out.append(self._go("add_normed", (b["y"], layer.norms[1], h, _u32(hidden), post), (t, 1, 1)))
            out.append(norm_factor())
            out += self.ops.project(layer.mlp_in, "scaled", (h, layer.norms[2], factor), (b["g"], b["u"]), t, b["x"])
            out += self.ops.project([layer.mlp_out], "silu_mul", (b["g"], b["u"]), (b["y"],), t, b["x"])
            out.append(self._go("add_normed", (b["y"], layer.norms[3], h, _u32(hidden), post), (t, 1, 1)))
            if i in self.taps:
                out.append(self._go("capture_rows", (h, taps, _u32(hidden), _u32(len(self.taps)), _u32(self.taps.index(i))), (t, 1, 1)))
        logits = top3 = None
        if head:
            vocab = c["vocab_size"]
            logits, top3 = be.alloc(2 * t * vocab), be.alloc(12 * t)
            out.append(norm_factor())
            out += self.ops.project([self.head], "scaled", (h, self.norm, factor), (logits,), t, b["x"])
            out.append(self._go("top3_rows", (logits, top3, _u32(vocab)), (t, 1, 1), threads=256, shared=32 * 256))
        return Batch(t, be.capture(out), out, h, base, cos, sin, ancestors, depths, logits, top3, taps)

    # -- running -----------------------------------------------------------------------------------
    def _write(self, batch: Batch, tokens: Sequence[int], base: int, depths: np.ndarray) -> None:
        if not 0 < len(tokens) <= batch.tokens or not 0 <= base < self.context:  # guesses may run past the end: the cache has room
            raise ValueError(f"{len(tokens)} tokens at {base} in a {self.context}-token cache")
        rows = np.zeros((batch.tokens, self.cfg["hidden_size"]), np.float32)
        rows[: len(tokens)] = self.embedding.normalized(tokens)
        self.be.write(batch.h, rows.reshape(-1).view(np.uint8))
        packed = self._seal_before(base) if self.packed_cache else 0
        write_positions(self.be, batch, base, depths, self.cfg)
        self.be.write(batch.base.view(4, 4), np.array([packed], np.uint32).view(np.uint8))
        self.high = max(self.high, base + batch.tokens)
        self.oldest = max(self.oldest, self.high - self.ring_rows)

    # -- cache -------------------------------------------------------------------------------------
    @property
    def exact_tail(self) -> int:
        """Tokens right before a batch that stay exact: what a sliding layer sees, and one group of the packer."""
        return self.window + SEAL

    def can_continue_at(self, base: int) -> bool:
        return base == 0 or base <= self.high and (self.oldest == 0 or base - self.window >= self.oldest)

    def rewind(self, base: int) -> None:
        """Forget the tokens from `base` on. Packed rows are kept up to the last whole group before it."""
        if not self.can_continue_at(base):
            raise ValueError(f"cannot continue at {base}: the rings hold {self.oldest} to {self.high}")
        self.sealed = min(self.sealed, base // SEAL * SEAL)
        if base == 0:
            self.high = self.oldest = 0

    def _seal_before(self, base: int) -> int:
        """Pack what leaves the exact part of the ring; returns the end of the packed rows for a batch at `base`."""
        end = max(0, (base - self.exact_tail) // SEAL * SEAL, -(-self.oldest // SEAL) * SEAL)
        while self.sealed < end:
            if self.sealed == 0:  # the first tokens stay exact, in their own buffer
                for layer in self.layers:
                    for cache, sink in zip((layer.k_cache, layer.v_cache), layer.sinks):
                        source = np.frombuffer(self.be.host_view(cache), np.uint16).reshape(self.cfg["num_key_value_heads"], layer.rows, -1)
                        self.be.write(sink, np.ascontiguousarray(source[:, :SINK]).reshape(-1).view(np.uint8))
            else:
                self.be.write(self._seal_first, np.array([self.sealed], np.uint32).view(np.uint8))
                self._seal.replay()
                self.be.synchronize()
            self.sealed += SEAL
        return end

    def run(self, batch: Batch, tokens: Sequence[int], base: int) -> None:
        """A chain of up to T tokens at positions base, base + 1, ... Rows after them hold unused entries."""
        self._write(batch, tokens, base, np.arange(batch.tokens))
        batch.graph.replay()
        self.be.synchronize()

    def run_tree(self, tokens: Sequence[int], base: int, parents: Sequence[int]) -> None:
        """A tree of T tokens rooted at `base`. Node i has parent parents[i] < i; the root has parent -1."""
        batch, masks, depths = self.tree, [], []
        for i, parent in enumerate(parents):
            masks.append((1 << i) | (masks[parent] if parent >= 0 else 0))
            depths.append(depths[parent] + 1 if parent >= 0 else 0)
        self._write(batch, tokens, base, np.array(depths))
        self.be.write(batch.ancestors, np.array(masks, np.uint32).view(np.uint8))
        self.be.write(batch.depths, np.array(depths, np.uint32).view(np.uint8))
        batch.graph.replay()
        self.be.synchronize()

    def keep_path(self, nodes: Sequence[int]) -> None:
        """After `run_tree`, move the cache rows of the accepted path to consecutive positions."""
        if list(nodes) == list(range(len(nodes))):
            return
        moves = np.zeros((self.tree.tokens, 2), np.uint32)
        moves[: len(nodes), 0], moves[: len(nodes), 1] = nodes, np.arange(len(nodes))
        self.be.write(self._moves, moves.reshape(-1).view(np.uint8))
        self._compact.replay()
        self.be.synchronize()

    def raw_logits(self, batch: Batch, row: int) -> np.ndarray:
        vocab = self.cfg["vocab_size"]
        return np.frombuffer(self.be.host_view(batch.logits), np.float16, vocab, 2 * vocab * row).astype(np.float32)

    def softcap(self, raw: np.ndarray) -> np.ndarray:
        cap = self.cfg["final_logit_softcapping"]
        return np.tanh(raw * (self.cfg["output_multiplier"] / cap)) * cap

    def top3(self, batch: Batch) -> np.ndarray:
        return np.frombuffer(self.be.host_view(batch.top3), np.uint32).reshape(-1, 3)
