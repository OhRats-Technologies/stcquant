"""First-party Water Trellis2D inference runner for NemoChonk-Nano-95B-A7B-Preview.

Runs Water-packed NemoChonk-Nano-95B (`NemoChonk-Nano-95B-Water-m1.5d4.0`) on a single 24 GB GPU:
- Text+MoE weights on GPU (~19.26 GiB with tok_embeddings pinned on CPU).
- Vision encoder and MTP draft head excluded from GPU memory.
- Vertical fusion of dense mode-4 Trellis2DLinear layers (wq/wk/wv/wo_gate, gate/down).
- 3D MoE routed experts at 1.5 bpw via synthesized water_moe_r15_bf16 + fused expert_relu2_rht_bf16.
- Bucketless single-token CUDA Graph decode with GPU-resident pos_buf.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

from water.models import nemochonk_kernels as nk
from water.kv.flash_decode import attention_lengths, causal_attention
from water.codecs.codegen import (
    get_moe_grouped_prefill_fn,
    get_moe_grouped_prefill_i8_fn,
    get_synthesized_fn,
    quantize_codebook_i8,
)
from water.models.tekken import TekkenTokenizer
from water.planning.kv_math import HEADROOM_BYTES, max_context_for_budget, read_model_kv_spec
from water.models.nemochonk_dsa import PART_FLOATS, SparseIndexer, attend_selected_prefill, decode_selected
from water.models.nemochonk_fast import quantize_head
from water.codecs.trellis2d import (
    Trellis2DLinear,
    _get_cuda_fns,
    _get_dispatch_lib,
    get_universal_codebooks,
)


@dataclass
class NemoChonkConfig:
    dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden_dim: int
    vocab_size: int
    norm_eps: float
    pattern: str
    gdp_n_heads: int
    gdp_qk_dim: int
    gdp_v_dim: int
    gdp_r: int
    moe_num_experts: int
    moe_top_k: int
    moe_routed_scale: float
    moe_latent_dim: int
    moe_expert_hidden_dim: int
    dsa_top_k: int
    dsa_index_heads: int
    dsa_index_dim: int
    dsa_norm_eps: float
    max_position_embeddings: int = 1048576

    @classmethod
    def from_params(cls, path: str) -> "NemoChonkConfig":
        with open(path, "r", encoding="utf-8") as f:
            p = json.load(f)
        g = p["gdp"]
        m = p["moe"]
        a = p["dsa"]
        return cls(
            dim=int(p["dim"]),
            n_heads=int(p["n_heads"]),
            n_kv_heads=int(p["n_kv_heads"]),
            head_dim=int(p["head_dim"]),
            hidden_dim=int(p["hidden_dim"]),
            vocab_size=int(p["vocab_size"]),
            norm_eps=float(p["norm_eps"]),
            pattern=str(p["hybrid_layer_pattern"]),
            gdp_n_heads=int(g["n_qk_heads"]),
            gdp_qk_dim=int(g["qk_head_dim"]),
            gdp_v_dim=int(g["v_head_dim"]),
            gdp_r=int(g["num_householder"]),
            moe_num_experts=int(m["num_experts"]),
            moe_top_k=int(m["num_experts_per_tok"]),
            moe_routed_scale=float(m["routed_scale"]),
            moe_latent_dim=int(m["expert_latent_dim"]),
            moe_expert_hidden_dim=int(m["expert_hidden_dim"]),
            dsa_top_k=int(a["topk"]),
            dsa_index_heads=int(a["n_heads"]),
            dsa_index_dim=int(a["head_dim"]),
            dsa_norm_eps=float(a["norm_eps"]),
            max_position_embeddings=int(
                p.get("max_position_embeddings")
                or p.get("max_seq_len")
                or (p.get("yarn") or {}).get("max_position_embeddings")
                or 1048576
            ),
        )


@dataclass
class _Block:
    idx: int
    kind: str  # "M", "*", "-"
    state_idx: int = -1
    has_moe: bool = False
    # Connections (wide residual)
    attn_read: Optional[torch.Tensor] = None
    attn_write: Optional[torch.Tensor] = None
    attn_ret: Optional[torch.Tensor] = None
    attn_norm: Optional[torch.Tensor] = None
    ffn_read: Optional[torch.Tensor] = None
    ffn_write: Optional[torch.Tensor] = None
    ffn_ret: Optional[torch.Tensor] = None
    ffn_norm: Optional[torch.Tensor] = None
    # GDP mixer
    qkvg: Optional[Trellis2DLinear] = None
    wq: Optional[Trellis2DLinear] = None
    wk: Optional[Trellis2DLinear] = None
    wv: Optional[Trellis2DLinear] = None
    wo_gate: Optional[Trellis2DLinear] = None
    wo: Optional[Trellis2DLinear] = None
    q_conv: Optional[torch.Tensor] = None
    k_conv: Optional[torch.Tensor] = None
    v_conv: Optional[torch.Tensor] = None
    wb_wd: Optional[torch.Tensor] = None  # fused [w_beta; w_decay]
    a_log: Optional[torch.Tensor] = None
    dt_bias: Optional[torch.Tensor] = None
    o_norm: Optional[torch.Tensor] = None
    # DSA mixer
    qkv: Optional[Trellis2DLinear] = None
    indexer: Optional[SparseIndexer] = None
    # Dense FFN
    ffn_w1: Optional[Trellis2DLinear] = None
    ffn_w2: Optional[Trellis2DLinear] = None
    # Shortcut MoE
    shortcut_read: Optional[torch.Tensor] = None
    shortcut_pre_norm: Optional[torch.Tensor] = None
    gate_down: Optional[Trellis2DLinear] = None
    gate_lin: Optional[Trellis2DLinear] = None
    down_lin: Optional[Trellis2DLinear] = None
    router_bias: Optional[torch.Tensor] = None
    latent_norm: Optional[torch.Tensor] = None
    up_proj: Optional[Trellis2DLinear] = None
    shared_w1: Optional[Trellis2DLinear] = None
    shared_w2: Optional[Trellis2DLinear] = None
    # 3D MoE raw Trellis2D 1.5 bpw tensors
    w1_W: Optional[torch.Tensor] = None
    w1_rs: Optional[torch.Tensor] = None
    w1_s1: Optional[torch.Tensor] = None
    w1_s2: Optional[torch.Tensor] = None
    w1_meta: Optional[List[int]] = None
    w2_W: Optional[torch.Tensor] = None
    w2_rs: Optional[torch.Tensor] = None
    w2_s1: Optional[torch.Tensor] = None
    w2_s2: Optional[torch.Tensor] = None
    w2_meta: Optional[List[int]] = None


# 2048-token chunks need this much scratch and allocator slack beyond the shared headroom.
PREFILL_RESERVE = 512 << 20


def _read_ahead(path: str) -> None:
    """Ask the kernel to bring the file into the page cache."""
    fd = os.open(path, os.O_RDONLY)
    try:
        size, step = os.fstat(fd).st_size, 32 << 20
        for off in range(0, size, step):
            os.posix_fadvise(fd, off, step, os.POSIX_FADV_WILLNEED)
    finally:
        os.close(fd)


class NemoChonkRunner:
    """Fused Trellis2D CUDA-graphed runner for NemoChonk-Nano-95B."""

    def __init__(
        self,
        model_dir: str,
        max_seq_len: int = 0,
        device: str | torch.device = "cuda",
        cpu_embed: bool = True,
        verbose: bool = True,
    ) -> None:
        t0 = time.time()
        self.model_dir = model_dir
        self.dev = torch.device(device)
        self.cpu_embed = bool(cpu_embed)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = True

        self.cfg = NemoChonkConfig.from_params(os.path.join(model_dir, "params.json"))
        with open(os.path.join(model_dir, "trellis2d_manifest.json"), "r", encoding="utf-8") as f:
            manifest = json.load(f)

        # Disk reads and the tokenizer build run beside the GPU uploads.
        shards = [os.path.join(model_dir, fn) for fn in sorted(os.listdir(model_dir)) if fn.endswith(".safetensors")]
        loader = ThreadPoolExecutor(max_workers=len(shards) + 1, thread_name_prefix="nemochonk-load")
        for path in shards:
            loader.submit(_read_ahead, path)
        self._handles: Dict[str, object] = {}
        self._key_to_shard: Dict[str, str] = {}
        for path in shards:
            fn = os.path.basename(path)
            h = safe_open(path, framework="pt", device="cpu")
            self._handles[fn] = h
            for k in h.keys():
                self._key_to_shard[k] = fn
        tok_future = loader.submit(TekkenTokenizer, os.path.join(model_dir, "tekken.json"))
        self._nk = nk.get_kernels(self.dev)
        self._t2d_fns = _get_cuda_fns()
        self._dispatch = _get_dispatch_lib()
        self._fn_pre_p = int(self._t2d_fns["rht_pre_gemm_bf16"])
        self._fn_moe_r15_p = int(get_synthesized_fn(1.5, "water_moe_r15_bf16", device=self.dev))
        self._fn_moe_r15_grouped = get_moe_grouped_prefill_fn(1.5, device=self.dev)
        self._fn_moe_r15_grouped_i8 = get_moe_grouped_prefill_i8_fn(1.5, device=self.dev)
        self._fn_relu2_rht_p = int(self._nk["expert_relu2_rht_bf16"])
        self._fn_conv_qkv = self._nk["causal_conv1d_qkv_silu_t1_bf16"]

        cbs = get_universal_codebooks(self.dev)
        self._moe_cb_u32 = cbs[1.5].to(torch.float16).contiguous().view(torch.uint32).reshape(-1)
        self._moe_cb_p = self._moe_cb_u32.data_ptr()
        self._moe_cb_i8_u16, self._moe_cb_scale = quantize_codebook_i8(self._moe_cb_u32)

        self._load_weights(manifest, verbose=verbose)
        self.tokenizer = tok_future.result()
        loader.shutdown(wait=False, cancel_futures=True)
        self._handles.clear()
        self.max_seq_len = self._context_capacity(int(max_seq_len or 0))
        self._alloc_state_and_scratch()
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._graph_logits: Optional[torch.Tensor] = None
        self.decode_backend = "eager"

        if verbose:
            alloc_gib = torch.cuda.memory_allocated(self.dev) / (1024 ** 3)
            print(
                f"[nemochonk] Loaded {len(self.blocks)} fused blocks "
                f"({self._n_gdp} GDP, {self._n_dsa} DSA, {self._n_moe} MoE) "
                f"in {time.time() - t0:.1f}s | GPU alloc: {alloc_gib:.2f} GiB | context: {self.max_seq_len} tokens"
            )

    def _context_capacity(self, requested: int) -> int:
        """Largest context the model and the VRAM left after the weights allow, up to `requested` if positive."""
        spec = read_model_kv_spec(self.model_dir)
        torch.cuda.empty_cache()
        free_b, _total_b = torch.cuda.mem_get_info(self.dev)
        native = int(self.cfg.max_position_embeddings)
        limit = min(requested, native) if requested > 0 else native
        tokens, _ = max_context_for_budget(
            limit, int(free_b) - HEADROOM_BYTES - PREFILL_RESERVE,
            spec["num_kv_heads"], spec["head_dim"], spec["layer_types"], spec["sliding_window"],
        )
        if tokens <= 0:
            raise RuntimeError(
                f"No VRAM left for the KV cache: {free_b / 1024 ** 3:.2f} GiB free after loading the weights, "
                f"{(HEADROOM_BYTES + PREFILL_RESERVE) / 1024 ** 3:.2f} GiB needed for prefill and decode scratch"
            )
        if requested > tokens:
            print(f"[nemochonk] context {requested} requested, {tokens} fits in {free_b / 1024 ** 3:.2f} GiB of free VRAM")
        return tokens

    def _get_tensor(self, shard: str, key: str) -> torch.Tensor:
        actual = self._key_to_shard.get(key, shard)
        h = self._handles.get(actual)
        if h is None:
            h = safe_open(os.path.join(self.model_dir, actual), framework="pt", device="cpu")
            self._handles[actual] = h
        return h.get_tensor(key)

    def _load_dense(self, manifest: dict, name: str) -> Trellis2DLinear:
        entry = manifest["quantized"][name]
        packed = {pk: self._get_tensor(entry["shard"], fk) for pk, fk in entry["keys"].items()}
        return Trellis2DLinear(packed, bias=None, dtype=torch.bfloat16, device=self.dev)

    def _load_pass(self, manifest: dict, name: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        shard = manifest["passthrough"][name]
        t = self._get_tensor(shard, name)
        if dtype is not None:
            t = t.to(dtype)
        return t.to(self.dev, non_blocking=True).contiguous()

    def _load_moe(self, manifest: dict, name: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
        entry = manifest["moe_quantized"][name]
        ks = entry["keys"]
        sh = entry["shard"]
        w = self._get_tensor(sh, ks["W_packed"]).to(self.dev, non_blocking=True).contiguous()
        rs = self._get_tensor(sh, ks["row_inv"]).to(self.dev, dtype=torch.float32, non_blocking=True).contiguous()
        s1 = self._get_tensor(sh, ks["s1_k"]).to(self.dev, dtype=torch.float32, non_blocking=True).contiguous()
        s2 = self._get_tensor(sh, ks["s2_k"]).to(self.dev, dtype=torch.float32, non_blocking=True).contiguous()
        meta = [int(x) for x in self._get_tensor(sh, ks["meta"]).tolist()]
        return w, rs, s1, s2, meta

    def _try_fuse(self, mods: List[Trellis2DLinear]) -> Optional[Trellis2DLinear]:
        if Trellis2DLinear.can_fuse_vertical(mods):
            fused = Trellis2DLinear.fuse_vertical(mods)
            return fused
        return None

    def _load_weights(self, manifest: dict, verbose: bool) -> None:
        pat = self.cfg.pattern
        # On the host the embedding stays in the mapped file (1.50 GiB of VRAM saved). The driver stages
        # copies this small itself, so pinned memory would only add a second to the load.
        emb = self._get_tensor(manifest["passthrough"]["tok_embeddings.weight"], "tok_embeddings.weight").to(torch.bfloat16)
        if self.cpu_embed:
            self.tok_embeddings_cpu: Optional[torch.Tensor] = emb
            self.tok_embeddings_gpu: Optional[torch.Tensor] = None
        else:
            self.tok_embeddings_cpu = None
            self.tok_embeddings_gpu = emb.to(self.dev).contiguous()

        self.head_w8, self.head_scale = quantize_head(self._get_tensor(manifest["passthrough"]["output.weight"], "output.weight"), self.dev)
        self.final_norm = self._load_pass(manifest, "norm.weight", torch.bfloat16)
        self.readout_logit = self._load_pass(manifest, "wide_residual_readout.read_logit", torch.bfloat16)

        self.blocks: List[_Block] = []
        n_gdp = n_dsa = n_moe = 0
        for i, ch in enumerate(pat):
            if ch == "E":
                continue
            p = f"layers.{i}"
            blk = _Block(idx=i, kind=ch)
            if ch == "-":
                blk.ffn_read = self._load_pass(manifest, f"{p}.ffn_connection.reader.read_logit", torch.bfloat16)
                blk.ffn_write = self._load_pass(manifest, f"{p}.ffn_connection.writer.write_logit", torch.bfloat16)
                blk.ffn_ret = self._load_pass(manifest, f"{p}.ffn_connection.writer.discount.retention_logit", torch.bfloat16)
                blk.ffn_norm = self._load_pass(manifest, f"{p}.ffn_norm.weight", torch.bfloat16)
                blk.ffn_w1 = self._load_dense(manifest, f"{p}.ffn.ffn.w1.weight")
                blk.ffn_w2 = self._load_dense(manifest, f"{p}.ffn.ffn.w2.weight")
                self.blocks.append(blk)
                continue

            blk.attn_read = self._load_pass(manifest, f"{p}.attention_connection.reader.read_logit", torch.bfloat16)
            blk.attn_write = self._load_pass(manifest, f"{p}.attention_connection.writer.write_logit", torch.bfloat16)
            blk.attn_ret = self._load_pass(manifest, f"{p}.attention_connection.writer.discount.retention_logit", torch.bfloat16)
            blk.attn_norm = self._load_pass(manifest, f"{p}.attention_norm.weight", torch.bfloat16)

            if ch == "M":
                blk.state_idx = n_gdp
                n_gdp += 1
                wq = self._load_dense(manifest, f"{p}.attention.wq.weight")
                wk = self._load_dense(manifest, f"{p}.attention.wk.weight")
                wv = self._load_dense(manifest, f"{p}.attention.wv.weight")
                wg = self._load_dense(manifest, f"{p}.attention.wo_gate.weight")
                fused = self._try_fuse([wq, wk, wv, wg])
                if fused is not None:
                    blk.qkvg = fused
                    del wq, wk, wv, wg
                else:
                    blk.wq, blk.wk, blk.wv, blk.wo_gate = wq, wk, wv, wg
                blk.wo = self._load_dense(manifest, f"{p}.attention.wo.weight")
                blk.q_conv = self._load_pass(manifest, f"{p}.attention.q_conv1d.weight", torch.bfloat16)
                blk.k_conv = self._load_pass(manifest, f"{p}.attention.k_conv1d.weight", torch.bfloat16)
                blk.v_conv = self._load_pass(manifest, f"{p}.attention.v_conv1d.weight", torch.bfloat16)
                wb = self._load_pass(manifest, f"{p}.attention.w_beta.weight", torch.bfloat16)
                wd = self._load_pass(manifest, f"{p}.attention.w_decay.weight", torch.bfloat16)
                blk.wb_wd = torch.cat([wb, wd], dim=0).contiguous()
                blk.a_log = self._load_pass(manifest, f"{p}.attention.decay.A_log", torch.bfloat16)
                blk.dt_bias = self._load_pass(manifest, f"{p}.attention.decay.dt_bias", torch.bfloat16)
                blk.o_norm = self._load_pass(manifest, f"{p}.attention.o_norm.weight", torch.bfloat16)
            elif ch == "*":
                blk.state_idx = n_dsa
                n_dsa += 1
                wq = self._load_dense(manifest, f"{p}.attention.wq.weight")
                wk = self._load_dense(manifest, f"{p}.attention.wk.weight")
                wv = self._load_dense(manifest, f"{p}.attention.wv.weight")
                fused = self._try_fuse([wq, wk, wv])
                if fused is not None:
                    blk.qkv = fused
                    del wq, wk, wv
                else:
                    blk.wq, blk.wk, blk.wv = wq, wk, wv
                blk.wo = self._load_dense(manifest, f"{p}.attention.wo.weight")
                ix = f"{p}.attention.indexer"
                blk.indexer = SparseIndexer(
                    wk=self._load_dense(manifest, f"{ix}.wk.weight"),
                    wq=self._load_dense(manifest, f"{ix}.wq_b.weight"),
                    head_weights=self._load_pass(manifest, f"{ix}.weights_proj.weight", torch.bfloat16),
                    k_norm=(self._load_pass(manifest, f"{ix}.k_norm.weight", torch.float32),
                            self._load_pass(manifest, f"{ix}.k_norm.bias", torch.float32)),
                    q_norm=(self._load_pass(manifest, f"{ix}.q_input_norm.weight", torch.float32),
                            self._load_pass(manifest, f"{ix}.q_input_norm.bias", torch.float32)),
                    eps=self.cfg.dsa_norm_eps,
                )

            if i + 1 < len(pat) and pat[i + 1] == "E":
                blk.has_moe = True
                n_moe += 1
                blk.ffn_read = self._load_pass(manifest, f"{p}.ffn_connection.reader.read_logit", torch.bfloat16)
                blk.ffn_write = self._load_pass(manifest, f"{p}.ffn_connection.writer.write_logit", torch.bfloat16)
                blk.ffn_ret = self._load_pass(manifest, f"{p}.ffn_connection.writer.discount.retention_logit", torch.bfloat16)
                blk.ffn_norm = self._load_pass(manifest, f"{p}.ffn_norm.weight", torch.bfloat16)
                blk.shortcut_read = self._load_pass(manifest, f"{p}.shortcut_moe_reader.read_logit", torch.bfloat16)
                blk.shortcut_pre_norm = self._load_pass(manifest, f"{p}.shortcut_moe_pre_norm.weight", torch.bfloat16)
                gl = self._load_dense(manifest, f"{p}.gate.weight")
                dl = self._load_dense(manifest, f"{p}.routed_expert_down_proj.weight")
                fused_gd = self._try_fuse([gl, dl])
                if fused_gd is not None:
                    blk.gate_down = fused_gd
                    del gl, dl
                else:
                    blk.gate_lin, blk.down_lin = gl, dl
                blk.router_bias = self._load_pass(manifest, f"{p}.router_biases", torch.float32)
                blk.latent_norm = self._load_pass(manifest, f"{p}.routed_expert_norm.weight", torch.bfloat16)
                blk.up_proj = self._load_dense(manifest, f"{p}.routed_expert_up_proj.weight")
                blk.shared_w1 = self._load_dense(manifest, f"{p}.shared_experts.w1.weight")
                blk.shared_w2 = self._load_dense(manifest, f"{p}.shared_experts.w2.weight")
                blk.w1_W, blk.w1_rs, blk.w1_s1, blk.w1_s2, blk.w1_meta = self._load_moe(manifest, f"{p}.experts.w1.weight")
                blk.w2_W, blk.w2_rs, blk.w2_s1, blk.w2_s2, blk.w2_meta = self._load_moe(manifest, f"{p}.experts.w2.weight")
                if verbose and n_moe % 7 == 0:
                    gib = torch.cuda.memory_allocated(self.dev) / (1024 ** 3)
                    print(f"  [load] {n_moe}/28 MoE layers loaded ({gib:.2f} GiB VRAM)")
            self.blocks.append(blk)

        self._n_gdp, self._n_dsa, self._n_moe = n_gdp, n_dsa, n_moe

    def _alloc_state_and_scratch(self) -> None:
        c = self.cfg
        H, d = c.dim, self.dev
        top_k = c.moe_top_k
        lat = c.moe_latent_dim
        ew = c.moe_expert_hidden_dim

        self._aux_stream = torch.cuda.Stream(device=d)
        self._side_stream = torch.cuda.Stream(device=d)
        self._gdp_state = torch.zeros((self._n_gdp, c.gdp_n_heads, c.gdp_v_dim, c.gdp_qk_dim), device=d, dtype=torch.float32)
        self._gdp_conv_q = torch.zeros((self._n_gdp, 3, 3072), device=d, dtype=torch.bfloat16)
        self._gdp_conv_k = torch.zeros((self._n_gdp, 3, 9216), device=d, dtype=torch.bfloat16)
        self._gdp_conv_v = torch.zeros((self._n_gdp, 3, 4608), device=d, dtype=torch.bfloat16)
        # Row: key 256, value 256, index key 128. Rows at or past the current position are never read.
        self._kv_w = 2 * c.n_kv_heads * c.head_dim + c.dsa_index_dim
        self._dsa_kv = torch.zeros((self._n_dsa, self.max_seq_len, self._kv_w), device=d, dtype=torch.bfloat16)
        self._g_scores = torch.empty((-(-self.max_seq_len // 4) * 4,), device=d, dtype=torch.float32)
        self._g_part = torch.empty((PART_FLOATS,), device=d, dtype=torch.float32)
        self._g_sel = torch.empty((c.dsa_top_k,), device=d, dtype=torch.int32)
        self._pos_buf = torch.zeros((1,), device=d, dtype=torch.int32)

        # Static single-token decode buffers (100% CUDA-Graph-safe)
        self._g_emb = torch.empty((1, H), device=d, dtype=torch.bfloat16)
        self._g_res = torch.empty((1, 3, H), device=d, dtype=torch.float32)
        self._g_x = torch.empty((1, H), device=d, dtype=torch.bfloat16)
        self._g_routed_in = torch.empty((1, H), device=d, dtype=torch.bfloat16)
        self._g_xf = torch.empty((1, H), device=d, dtype=torch.bfloat16)
        self._g_gdp_out = torch.empty((1, c.gdp_n_heads * c.gdp_v_dim), device=d, dtype=torch.bfloat16)
        self._g_attn_out = torch.empty((16, 256), device=d, dtype=torch.bfloat16)

        # Shared MoE scratch
        self._xp_w1 = torch.empty((1, lat), device=d, dtype=torch.float16)
        self._h_out = torch.empty((top_k, ew), device=d, dtype=torch.bfloat16)
        self._xp_w2 = torch.empty((top_k, ew), device=d, dtype=torch.float16)
        self._p_out = torch.empty((top_k, lat), device=d, dtype=torch.bfloat16)
        self._z_f32 = torch.zeros((lat,), device=d, dtype=torch.float32)
        self._e_ids = torch.empty((1, top_k), device=d, dtype=torch.int32)
        self._e_wts = torch.empty((1, top_k), device=d, dtype=torch.float32)
        self._t_ids = torch.zeros((top_k,), device=d, dtype=torch.int32)
        self._lat_sum = torch.empty((1, lat), device=d, dtype=torch.bfloat16)
        # Wave-aware Split-K for routed w2 (N=latent, K=expert_hidden_dim, 4 warps/CTA).
        sm_count = torch.cuda.get_device_properties(d).multi_processor_count
        n_m32_w2 = (lat + 31) // 32
        n_m_blks_w2 = (n_m32_w2 + 3) // 4
        n_k128_w2 = max(1, ew // 128)
        base_ctas = top_k * n_m_blks_w2
        target_ctas = max(base_ctas, sm_count * 6)
        ks_raw = max(1, (target_ctas + base_ctas - 1) // base_ctas)
        self._w2_k_splits = max(1, min(ks_raw, n_k128_w2 // 4, 8))
        self._w2_grid = (base_ctas * self._w2_k_splits, 1, 1)

    def reset_state(self) -> None:
        self._gdp_state.zero_()
        self._gdp_conv_q.zero_()
        self._gdp_conv_k.zero_()
        self._gdp_conv_v.zero_()
        self._pos_buf.zero_()
        self._z_f32.zero_()

    def _routed_branch(self, blk: _Block) -> torch.Tensor:
        """Router, routed experts and up-projection of one token, on the current stream."""
        c, k = self.cfg, self._nk
        st = torch.cuda.current_stream(self.dev).cuda_stream
        if blk.gate_down is not None:
            gd = blk.gate_down(self._g_routed_in)
            r_logits = gd[..., :c.moe_num_experts].contiguous()
            down_in = gd[..., c.moe_num_experts:].contiguous()
        else:
            r_logits = blk.gate_lin(self._g_routed_in)  # type: ignore[misc]
            down_in = blk.down_lin(self._g_routed_in)  # type: ignore[misc]
        nk.launch(
            k["route_norm_sigmoid_top10"], (1, 1, 1), (512, 1, 1),
            (r_logits, blk.router_bias, self._e_ids, self._e_wts, 1, c.moe_routed_scale),
            stream=st,
        )
        # 3D routed experts (1.5 bpw water_moe_r15_bf16 + fused exact expert_relu2_rht_bf16)
        m1, m2 = blk.w1_meta, blk.w2_meta  # type: ignore[assignment]
        self._dispatch.water_moe_r3_bf16(
            self._fn_pre_p, self._fn_moe_r15_p,
            down_in.data_ptr(), blk.w1_s1.data_ptr(), blk.w1_s2.data_ptr(), self._xp_w1.data_ptr(),  # type: ignore[union-attr]
            blk.w1_W.data_ptr(), self._moe_cb_p, blk.w1_rs.data_ptr(),  # type: ignore[union-attr]
            self._e_ids.data_ptr(), self._t_ids.data_ptr(), self._h_out.data_ptr(),
            1, c.moe_top_k, m1[1], m1[2], m1[3], st,  # type: ignore[index]
        )
        nk.launch(
            k["expert_relu2_rht_bf16"], (c.moe_top_k, 1, 1), (256, 1, 1),
            (self._h_out, blk.w2_s1, blk.w2_s2, self._xp_w2, c.moe_top_k, m2[2], m2[3]),
            smem=m2[3] * 4, stream=st,
        )
        nk.launch(
            k["water_moe_r15_splitk_f32"], self._w2_grid, (128, 1, 1),
            (blk.w2_W, self._moe_cb_u32, blk.w2_rs, self._xp_w2,
             self._e_ids, self._e_wts, self._z_f32,
             c.moe_top_k, m2[1], m2[2], self._w2_k_splits),
            stream=st,
        )
        nk.launch(
            k["combine_latent_rmsnorm_f32_bf16"], (1, 1, 1), (256, 1, 1),
            (self._z_f32, blk.latent_norm, self._lat_sum, c.moe_latent_dim),
            stream=st,
        )
        y_routed = blk.up_proj(self._lat_sum)  # type: ignore[misc]
        return y_routed

    def _run_decode_body(self) -> torch.Tensor:
        c = self.cfg
        H = c.dim
        k = self._nk
        main, aux, side = torch.cuda.current_stream(self.dev), self._aux_stream, self._side_stream
        st = main.cuda_stream
        res = self._g_res
        nk.launch(k["wide_init_bf16"], ((H + 255) // 256, 1, 1), (256, 1, 1), (self._g_emb, res, 1, H), stream=st)

        pending: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None
        for blk in self.blocks:
            pw, pret, pupd, pext = pending if pending is not None else (None, None, None, None)
            has_w = 1 if pending is not None else 0

            if blk.has_moe:
                nk.launch(
                    k["wide_step_h3072_bf16"], (1, 1, 1), (768, 1, 1),
                    (res, pw, pret, pupd, pext,
                     blk.shortcut_read, blk.shortcut_pre_norm, self._g_routed_in,
                     blk.attn_read, blk.attn_norm, self._g_x,
                     has_w, 2, 1, H),
                    stream=st,
                )
                # The routed branch reads only `_g_routed_in`, so it overlaps the mixer and the shared experts.
                aux.wait_stream(main)
                with torch.cuda.stream(aux):
                    y_routed = self._routed_branch(blk)
            elif blk.kind == "-":
                nk.launch(
                    k["wide_step_h3072_bf16"], (1, 1, 1), (768, 1, 1),
                    (res, pw, pret, pupd, pext,
                     blk.ffn_read, blk.ffn_norm, self._g_x, None, None, None,
                     has_w, 1, 1, H),
                    stream=st,
                )
            else:
                nk.launch(
                    k["wide_step_h3072_bf16"], (1, 1, 1), (768, 1, 1),
                    (res, pw, pret, pupd, pext,
                     blk.attn_read, blk.attn_norm, self._g_x, None, None, None,
                     has_w, 1, 1, H),
                    stream=st,
                )

            if blk.kind == "M":
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    bd = F.linear(self._g_x, blk.wb_wd)  # (1, 96)
                if blk.qkvg is not None:
                    qkvg = blk.qkvg(self._g_x)
                    q = qkvg[:, :3072].contiguous()
                    kk = qkvg[:, 3072:12288].contiguous()
                    v = qkvg[:, 12288:16896].contiguous()
                    g = qkvg[:, 16896:].contiguous()
                else:
                    q = blk.wq(self._g_x)  # type: ignore[misc]
                    kk = blk.wk(self._g_x)  # type: ignore[misc]
                    v = blk.wv(self._g_x)  # type: ignore[misc]
                    g = blk.wo_gate(self._g_x)  # type: ignore[misc]
                beta_raw = bd[:, :72].contiguous()
                decay_raw = bd[:, 72:].contiguous()

                si = blk.state_idx
                nk.launch(
                    self._fn_conv_qkv, (66, 1, 1), (256, 1, 1),
                    (q, blk.q_conv, self._gdp_conv_q[si],
                     kk, blk.k_conv, self._gdp_conv_k[si],
                     v, blk.v_conv, self._gdp_conv_v[si]),
                    stream=st,
                )
                gdp_out = self._g_gdp_out
                main.wait_stream(side)
                nk.launch(
                    k["gdp_step_bf16"], (c.gdp_v_dim // 8, c.gdp_n_heads, 1), (256, 1, 1),
                    (q, kk, v, beta_raw, decay_raw, blk.a_log, blk.dt_bias, self._gdp_state[si], gdp_out, 1, c.gdp_n_heads, c.gdp_v_dim),
                    stream=st,
                )
                nk.launch(k["mamba2_gate_rmsnorm_bf16"], (c.gdp_n_heads, 1, 1), (c.gdp_v_dim, 1, 1), (gdp_out, g, blk.o_norm, 1, c.gdp_n_heads, c.gdp_v_dim), stream=st)
                y_mix = blk.wo(gdp_out)  # type: ignore[misc]
                pending = (blk.attn_write, blk.attn_ret, y_mix, None)  # type: ignore[assignment]
            elif blk.kind == "*":
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    idx_k = blk.indexer.keys(self._g_x)
                    idx_q, idx_w = blk.indexer.queries(self._g_x)
                if blk.qkv is not None:
                    qkv = blk.qkv(self._g_x)
                    q = qkv[:, :4096].contiguous()
                    kk = qkv[:, 4096:4352].contiguous()
                    v = qkv[:, 4352:].contiguous()
                else:
                    q = blk.wq(self._g_x)  # type: ignore[misc]
                    kk = blk.wk(self._g_x)  # type: ignore[misc]
                    v = blk.wv(self._g_x)  # type: ignore[misc]
                si = blk.state_idx
                main.wait_stream(side)
                nk.launch(
                    k["dsa_store_kv_bf16"], (1, 1, 1), (256, 1, 1),
                    (kk, v, idx_k, self._dsa_kv[si], self._pos_buf, 0, self.max_seq_len, self._kv_w),
                    stream=st,
                )
                decode_selected(
                    k, q, idx_q, idx_w, self._dsa_kv[si],
                    self._pos_buf, self._g_scores, self._g_sel, self._g_part, self._g_attn_out, st,
                )
                y_mix = blk.wo(self._g_attn_out.view(1, 4096))  # type: ignore[misc]
                pending = (blk.attn_write, blk.attn_ret, y_mix, None)  # type: ignore[assignment]
            else:
                h_ffn = blk.ffn_w1(self._g_x)  # type: ignore[misc]
                nk.launch(k["relu2_clamp_bf16"], ((h_ffn.numel() + 255) // 256, 1, 1), (256, 1, 1), (h_ffn, h_ffn.numel()), stream=st)
                y_ffn = blk.ffn_w2(h_ffn)  # type: ignore[misc]
                pending = (blk.ffn_write, blk.ffn_ret, y_ffn, None)  # type: ignore[assignment]

            if blk.has_moe:
                pw, pret, pupd, pext = pending  # type: ignore[misc]
                nk.launch(
                    k["wide_step_h3072_bf16"], (1, 1, 1), (768, 1, 1),
                    (res, pw, pret, pupd, pext,
                     blk.ffn_read, blk.ffn_norm, self._g_xf, None, None, None,
                     1, 1, 1, H),
                    stream=st,
                )
                sh_h = blk.shared_w1(self._g_xf)  # type: ignore[misc]
                nk.launch(k["relu2_clamp_bf16"], ((sh_h.numel() + 255) // 256, 1, 1), (256, 1, 1), (sh_h, sh_h.numel()), stream=st)
                y_shared = blk.shared_w2(sh_h)  # type: ignore[misc]

                main.wait_stream(aux)
                pending = (blk.ffn_write, blk.ffn_ret, y_shared, y_routed)  # type: ignore[assignment]

        pw, pret, pupd, pext = pending  # type: ignore[misc]
        nk.launch(
            k["wide_step_h3072_bf16"], (1, 1, 1), (768, 1, 1),
            (res, pw, pret, pupd, pext,
             self.readout_logit, self.final_norm, self._g_x, None, None, None,
             1, 1, 1, H),
            stream=st,
        )
        return self._head(self._g_x)

    def _head(self, x: torch.Tensor) -> torch.Tensor:
        """Next-token logits [1, vocab] in FP32 from one final hidden row."""
        v, h = self.head_w8.shape
        out = torch.empty((1, v), device=self.dev, dtype=torch.float32)
        st = torch.cuda.current_stream(self.dev).cuda_stream
        nk.launch(self._nk["lm_head_i8"], (v // 128, 1, 1), (256, 1, 1), (x, self.head_w8, self.head_scale, out, v, h), stream=st)
        return out

    def _stage_embed(self, token_id: int) -> None:
        if self.tok_embeddings_cpu is not None:
            self._g_emb.copy_(self.tok_embeddings_cpu[token_id:token_id + 1], non_blocking=True)
        else:
            self._g_emb.copy_(self.tok_embeddings_gpu[token_id:token_id + 1])  # type: ignore[index]

    @torch.no_grad()
    def capture_decode_graph(self) -> None:
        self.reset_state()
        self._stage_embed(self.tokenizer.bos_token_id)
        self._pos_buf.fill_(0)
        # Warmup outside capture.
        _ = self._run_decode_body()
        torch.cuda.synchronize(self.dev)
        self.reset_state()
        self._stage_embed(self.tokenizer.bos_token_id)
        self._pos_buf.fill_(0)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._graph_logits = self._run_decode_body()
        torch.cuda.synchronize(self.dev)
        self._graph = g
        self.decode_backend = "cuda_graph"
        # Compile every attention kernel a prompt can need. Longer prompts select their keys with kernels that exist by now.
        for n in attention_lengths(16, 1, 256, min(2048, self.cfg.dsa_top_k, self.max_seq_len)):
            self.prefill([0] * n)
        self.reset_state()

    @torch.no_grad()
    def decode_step(self, token_id: int, pos: int) -> torch.Tensor:
        self._stage_embed(int(token_id))
        self._pos_buf.fill_(int(pos))
        if self._graph is not None and self._graph_logits is not None:
            self._graph.replay()
            return self._graph_logits
        return self._run_decode_body()

    @torch.no_grad()
    def _prefill_chunk(
        self,
        chunk_ids: List[int],
        pos0: int,
        return_last_logits: bool,
    ) -> Optional[torch.Tensor]:
        T = len(chunk_ids)
        c = self.cfg
        H = c.dim
        k = self._nk
        st = torch.cuda.current_stream(self.dev).cuda_stream

        if self.tok_embeddings_cpu is not None:
            idx_cpu = torch.tensor(chunk_ids, dtype=torch.long)
            emb = self.tok_embeddings_cpu[idx_cpu].to(self.dev, non_blocking=True).contiguous()
        else:
            idx_gpu = torch.tensor(chunk_ids, dtype=torch.long, device=self.dev)
            emb = self.tok_embeddings_gpu[idx_gpu].contiguous()  # type: ignore[index]

        res = torch.empty((T, 3, H), device=self.dev, dtype=torch.float32)
        x = torch.empty((T, H), device=self.dev, dtype=torch.bfloat16)
        routed_in = torch.empty((T, H), device=self.dev, dtype=torch.bfloat16)
        xf = torch.empty((T, H), device=self.dev, dtype=torch.bfloat16)
        gdp_out = torch.empty((T, c.gdp_n_heads * c.gdp_v_dim), device=self.dev, dtype=torch.bfloat16)

        gdp_prep = torch.empty((T * c.gdp_n_heads, 16), device=self.dev, dtype=torch.float32)

        P = T * c.moe_top_k
        e_ids = torch.empty((T, c.moe_top_k), device=self.dev, dtype=torch.int32)
        e_wts = torch.empty((T, c.moe_top_k), device=self.dev, dtype=torch.float32)
        xp_w1 = torch.empty((T, c.moe_latent_dim), device=self.dev, dtype=torch.float16)
        xp_w1_i8 = torch.empty((T, c.moe_latent_dim), device=self.dev, dtype=torch.int8)
        xs_w1 = torch.empty((T,), device=self.dev, dtype=torch.float32)
        h_sorted = torch.empty((P, c.moe_expert_hidden_dim), device=self.dev, dtype=torch.bfloat16)
        xp_w2_i8 = torch.empty((P, c.moe_expert_hidden_dim), device=self.dev, dtype=torch.int8)
        xs_w2 = torch.empty((P,), device=self.dev, dtype=torch.float32)
        p_out = torch.empty((P, c.moe_latent_dim), device=self.dev, dtype=torch.bfloat16)
        lat_sum = torch.empty((T, c.moe_latent_dim), device=self.dev, dtype=torch.bfloat16)
        tok_base = torch.arange(T, device=self.dev, dtype=torch.int32).repeat_interleave(c.moe_top_k)
        offsets_buf = torch.zeros((c.moe_num_experts + 1,), device=self.dev, dtype=torch.int32)

        total_len = pos0 + T
        sparse = total_len > c.dsa_top_k
        positions = torch.arange(pos0, total_len, device=self.dev, dtype=torch.int32)

        nk.launch(k["wide_init_bf16"], ((H + 255) // 256, T, 1), (256, 1, 1), (emb, res, T, H), stream=st)

        pending: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None
        for blk in self.blocks:
            pw, pret, pupd, pext = pending if pending is not None else (None, None, None, None)
            has_w = 1 if pending is not None else 0

            if blk.has_moe:
                nk.launch(
                    k["wide_step_h3072_bf16"], (T, 1, 1), (768, 1, 1),
                    (res, pw, pret, pupd, pext,
                     blk.shortcut_read, blk.shortcut_pre_norm, routed_in,
                     blk.attn_read, blk.attn_norm, x,
                     has_w, 2, T, H),
                    stream=st,
                )
                if blk.gate_down is not None:
                    gd = blk.gate_down(routed_in)
                    r_logits = gd[..., :c.moe_num_experts].contiguous()
                    down_in = gd[..., c.moe_num_experts:].contiguous()
                else:
                    r_logits = blk.gate_lin(routed_in)  # type: ignore[misc]
                    down_in = blk.down_lin(routed_in)  # type: ignore[misc]
                nk.launch(
                    k["route_norm_sigmoid_top10"], (T, 1, 1), (512, 1, 1),
                    (r_logits, blk.router_bias, e_ids, e_wts, T, c.moe_routed_scale),
                    stream=st,
                )
            elif blk.kind == "-":
                nk.launch(
                    k["wide_step_h3072_bf16"], (T, 1, 1), (768, 1, 1),
                    (res, pw, pret, pupd, pext,
                     blk.ffn_read, blk.ffn_norm, x, None, None, None,
                     has_w, 1, T, H),
                    stream=st,
                )
            else:
                nk.launch(
                    k["wide_step_h3072_bf16"], (T, 1, 1), (768, 1, 1),
                    (res, pw, pret, pupd, pext,
                     blk.attn_read, blk.attn_norm, x, None, None, None,
                     has_w, 1, T, H),
                    stream=st,
                )

            if blk.kind == "M":
                if blk.qkvg is not None:
                    qkvg = blk.qkvg(x)
                    q, kk, v = qkvg[:, :3072], qkvg[:, 3072:12288], qkvg[:, 12288:16896]
                    g = qkvg[:, 16896:].contiguous()
                else:
                    q = blk.wq(x)  # type: ignore[misc]
                    kk = blk.wk(x)  # type: ignore[misc]
                    v = blk.wv(x)  # type: ignore[misc]
                    g = blk.wo_gate(x)  # type: ignore[misc]
                bd = F.linear(x, blk.wb_wd)  # (T, 96)
                beta_raw = bd[:, :72].contiguous()
                decay_raw = bd[:, 72:].contiguous()

                si = blk.state_idx
                qi, ki, vi = q, kk, v
                stride = 0 if blk.qkvg is None else qkvg.shape[1]
                q, kk, v = (torch.empty(t.shape, device=self.dev, dtype=torch.bfloat16) for t in (qi, ki, vi))
                hist = (self._gdp_conv_q[si], self._gdp_conv_k[si], self._gdp_conv_v[si])
                nk.launch(
                    k["conv_qkv_prefill_bf16"], (66, (T + 15) // 16, 1), (256, 1, 1),
                    (qi, blk.q_conv, hist[0], q, ki, blk.k_conv, hist[1], kk, vi, blk.v_conv, hist[2], v, T, stride),
                    stream=st,
                )
                for h_prev, src in zip(hist, (qi, ki, vi)):
                    h_prev.copy_(src[-3:] if T >= 3 else torch.cat([h_prev, src])[-3:])
                nk.launch(
                    k["gdp_prep_bf16"], (T, 1, 1), (32 * c.gdp_n_heads, 1, 1),
                    (q, kk, beta_raw, decay_raw, blk.a_log, blk.dt_bias, gdp_prep, T, c.gdp_n_heads),
                    stream=st,
                )
                nk.launch(
                    k["gdp_scan_bf16"], (c.gdp_v_dim // 4, c.gdp_n_heads, 1), (128, 1, 1),
                    (q, kk, v, gdp_prep, self._gdp_state[si], gdp_out, T, c.gdp_n_heads, c.gdp_v_dim),
                    stream=st,
                )
                nk.launch(
                    k["mamba2_gate_rmsnorm_bf16"], (T * c.gdp_n_heads, 1, 1), (c.gdp_v_dim, 1, 1),
                    (gdp_out, g, blk.o_norm, T, c.gdp_n_heads, c.gdp_v_dim),
                    stream=st,
                )
                y_mix = blk.wo(gdp_out)  # type: ignore[misc]
                pending = (blk.attn_write, blk.attn_ret, y_mix, None)  # type: ignore[assignment]
            elif blk.kind == "*":
                if blk.qkv is not None:
                    qkv = blk.qkv(x)
                    q = qkv[:, :4096].contiguous()
                    kk = qkv[:, 4096:4352].contiguous()
                    v = qkv[:, 4352:].contiguous()
                else:
                    q = blk.wq(x)  # type: ignore[misc]
                    kk = blk.wk(x)  # type: ignore[misc]
                    v = blk.wv(x)  # type: ignore[misc]
                si = blk.state_idx
                self._dsa_kv[si, pos0:total_len, :256].copy_(kk)
                self._dsa_kv[si, pos0:total_len, 256:512].copy_(v)
                self._dsa_kv[si, pos0:total_len, 512:].copy_(blk.indexer.keys(x))
                if sparse:
                    attn_out = attend_selected_prefill(
                        k, q, *blk.indexer.queries(x), self._dsa_kv[si], pos0, c.dsa_top_k, st
                    )
                else:
                    cache = self._dsa_kv[si, None, None]
                    attn_out = torch.empty((T, 4096), device=self.dev, dtype=torch.bfloat16)
                    causal_attention(
                        q.view(1, T, 16, 256).transpose(1, 2), cache[..., :256], cache[..., 256:512], positions, 0.0625,
                        out=attn_out.view(1, T, 16, 256).transpose(1, 2),
                    )
                y_mix = blk.wo(attn_out)  # type: ignore[misc]
                pending = (blk.attn_write, blk.attn_ret, y_mix, None)  # type: ignore[assignment]
            else:
                h_ffn = blk.ffn_w1(x)  # type: ignore[misc]
                nk.launch(k["relu2_clamp_bf16"], ((h_ffn.numel() + 255) // 256, 1, 1), (256, 1, 1), (h_ffn, h_ffn.numel()), stream=st)
                y_ffn = blk.ffn_w2(h_ffn)  # type: ignore[misc]
                pending = (blk.ffn_write, blk.ffn_ret, y_ffn, None)  # type: ignore[assignment]

            if blk.has_moe:
                pw, pret, pupd, pext = pending  # type: ignore[misc]
                nk.launch(
                    k["wide_step_h3072_bf16"], (T, 1, 1), (768, 1, 1),
                    (res, pw, pret, pupd, pext,
                     blk.ffn_read, blk.ffn_norm, xf, None, None, None,
                     1, 1, T, H),
                    stream=st,
                )
                sh_h = blk.shared_w1(xf)  # type: ignore[misc]
                nk.launch(k["relu2_clamp_bf16"], ((sh_h.numel() + 255) // 256, 1, 1), (256, 1, 1), (sh_h, sh_h.numel()), stream=st)
                y_shared = blk.shared_w2(sh_h)  # type: ignore[misc]

                # Grouped 1.5 bpw Tensor Core MoE: sort token-expert pairs by expert_id
                m1, m2 = blk.w1_meta, blk.w2_meta  # type: ignore[assignment]
                e_flat = e_ids.reshape(-1)
                sorted_e, perm = torch.sort(e_flat)
                perm_i32 = perm.to(torch.int32)
                sorted_tok = tok_base[perm]
                counts = torch.bincount(sorted_e, minlength=c.moe_num_experts)
                offsets_buf[1:].copy_(torch.cumsum(counts, dim=0, dtype=torch.int32))

                n_blks_k1 = m1[2] // m1[3]  # type: ignore[index]
                nt_k1 = max(32, min(256, m1[3] // 2))  # type: ignore[index]
                nk.launch(
                    self._t2d_fns["rht_pre_gemm_bf16"], (T * n_blks_k1, 1, 1), (nt_k1, 1, 1),
                    (down_in, None, None, blk.w1_s1, blk.w1_s2, xp_w1, T, m1[2], m1[2], m1[3]),  # type: ignore[index]
                    smem=m1[3] * 4, stream=st,  # type: ignore[index]
                )
                nk.launch(
                    self._t2d_fns["fp16_to_i8_row_quant"], (T, 1, 1), (256, 1, 1),
                    (xp_w1, xp_w1_i8, xs_w1, T, m1[2]),  # type: ignore[index]
                    stream=st,
                )
                n_m_blks_1 = (((m1[1] + 31) // 32) + 3) // 4  # type: ignore[index]
                nk.launch(
                    self._fn_moe_r15_grouped_i8, (n_m_blks_1, c.moe_num_experts, 1), (128, 1, 1),
                    (blk.w1_W, self._moe_cb_i8_u16, blk.w1_rs, xp_w1_i8, xs_w1, float(self._moe_cb_scale),
                     sorted_tok, None, offsets_buf, h_sorted,
                     m1[1], m1[2], c.moe_num_experts),  # type: ignore[index]
                    stream=st,
                )
                nk.launch(
                    k["expert_relu2_rht_i8"], (P, 1, 1), (256, 1, 1),
                    (h_sorted, blk.w2_s1, blk.w2_s2, xp_w2_i8, xs_w2, P, m2[2], m2[3]),  # type: ignore[index]
                    smem=m2[3] * 4, stream=st,  # type: ignore[index]
                )
                n_m_blks_2 = (((m2[1] + 31) // 32) + 3) // 4  # type: ignore[index]
                nk.launch(
                    self._fn_moe_r15_grouped_i8, (n_m_blks_2, c.moe_num_experts, 1), (128, 1, 1),
                    (blk.w2_W, self._moe_cb_i8_u16, blk.w2_rs, xp_w2_i8, xs_w2, float(self._moe_cb_scale),
                     None, perm_i32, offsets_buf, p_out,
                     m2[1], m2[2], c.moe_num_experts),  # type: ignore[index]
                    stream=st,
                )
                nk.launch(
                    k["combine_latent_rmsnorm_bf16"], (T, 1, 1), (256, 1, 1),
                    (p_out, e_wts, blk.latent_norm, lat_sum, T, c.moe_top_k, c.moe_latent_dim),
                    stream=st,
                )
                y_routed = blk.up_proj(lat_sum)  # type: ignore[misc]
                pending = (blk.ffn_write, blk.ffn_ret, y_shared, y_routed)  # type: ignore[assignment]

        if not return_last_logits:
            return None
        pw, pret, pupd, pext = pending  # type: ignore[misc]
        nk.launch(
            k["wide_step_h3072_bf16"], (1, 1, 1), (768, 1, 1),
            (res[-1:], pw, pret, pupd[-1:], None if pext is None else pext[-1:],
             self.readout_logit, self.final_norm, x[-1:], None, None, None,
             1, 1, 1, H),
            stream=st,
        )
        return self._head(x[-1:])

    @torch.no_grad()
    def prefill(
        self,
        ids: List[int],
        pos0: int = 0,
        chunk_size: int = 2048,
        on_chunk: Optional[Callable[[int], bool]] = None,
    ) -> Optional[torch.Tensor]:
        """Logits after `ids`. `on_chunk(end)` runs after each chunk; False stops and returns None."""
        if len(ids) == 0:
            raise ValueError("prefill requires at least 1 token")
        end_all = pos0 + len(ids)
        if end_all > self.max_seq_len:
            raise ValueError(f"{end_all} tokens exceed the {self.max_seq_len}-token KV capacity")
        if len(ids) == 1:
            return self.decode_step(ids[0], pos0)
        logits: Optional[torch.Tensor] = None
        pos = pos0
        while pos < end_all:
            end = min(end_all, pos + chunk_size)
            # Dense attention holds up to top_k keys and selection starts after them.
            if pos < self.cfg.dsa_top_k < end:
                end = self.cfg.dsa_top_k
            logits = self._prefill_chunk(ids[pos - pos0:end - pos0], pos, return_last_logits=end == end_all)
            pos = end
            if on_chunk is not None and not on_chunk(pos):
                return None
        self._pos_buf.fill_(end_all - 1)
        return logits

    @property
    def attention_kv(self) -> torch.Tensor:
        return self._dsa_kv

    def recurrent_state(self) -> Tuple[torch.Tensor, ...]:
        """State that cannot be rolled back by position. The attention cache is append-only."""
        return self._gdp_state, self._gdp_conv_q, self._gdp_conv_k, self._gdp_conv_v

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
    ) -> Tuple[str, Dict[str, float]]:
        ids = self.tokenizer.encode(prompt, add_bos=True)
        self.reset_state()
        t_pre0 = time.perf_counter()
        if len(ids) > 1:
            logits = self.prefill(ids)
        else:
            logits = self.decode_step(ids[0], 0)
        torch.cuda.synchronize(self.dev)
        t_pre = time.perf_counter() - t_pre0

        gen_ids: List[int] = []
        t_dec0 = time.perf_counter()
        cur_pos = len(ids)
        for _ in range(max_new_tokens):
            if cur_pos >= self.max_seq_len:
                break
            assert logits is not None
            if temperature <= 0.0:
                nxt = int(torch.argmax(logits[0].float()).item())
            else:
                probs = torch.softmax(logits[0].float() / temperature, dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
            gen_ids.append(nxt)
            if nxt == self.tokenizer.eos_token_id:
                break
            logits = self.decode_step(nxt, cur_pos)
            cur_pos += 1
        torch.cuda.synchronize(self.dev)
        t_dec = time.perf_counter() - t_dec0

        stats = {
            "prompt_tokens": len(ids),
            "generated_tokens": len(gen_ids),
            "prefill_s": round(t_pre, 3),
            "decode_s": round(t_dec, 3),
            "decode_tok_s": round(len(gen_ids) / max(t_dec, 1e-6), 2),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated(self.dev) / (1024 ** 3), 2),
            "backend": self.decode_backend,
        }
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True), stats
