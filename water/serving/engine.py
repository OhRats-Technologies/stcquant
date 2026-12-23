"""Water inference engine: model loading, KV allocation, speculative decode, and auto context sizing."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from typing import Dict, Iterator, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from water.dflash2 import DFlash2DraftModel, RotaryEmbedding, TREE16_DEPTHS, TREE16_PARENTS, build_tree_ancestor_mask
from water.kv_math import HEADROOM_BYTES, RING_EXTRA, choose_optimal_kv_plan
from water.qwen4_runner import Qwen4FastRunner
from water.serving.kv_cache import StaticKVCache
from water.serving.loaders import OnDemandNgramEmbedding
from water.serving.muse import MuseTextCausalLM
from water.serving.vision import (
    MuseVisionEncoder,
    Qwen35VisionEncoder,
    find_muse_vision_source,
    find_qwen35_vision_source,
    load_image_source,
    preprocess_muse_images,
    preprocess_muse_videos,
    preprocess_qwen35_images,
)
from water.serving.sampling import (
    SamplingParams,
    make_generator,
    sample_token,
    verify_block_sampled,
    verify_tree_sampled,
)
from water.trellis2d import load_trellis2d_into_model


def _auto_context_len(
    device: torch.device,
    model_max_positions: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    layer_types: Optional[List[str]] = None,
    sliding_window: int = 0,
    ring_extra: int = RING_EXTRA,
    headroom_bytes: int = HEADROOM_BYTES,
) -> Tuple[int, int, int, int]:
    """Pick the largest power-of-two context that fits free VRAM after reserving scratch headroom."""
    free_bytes, _total = torch.cuda.mem_get_info(device)
    usable = max(0, free_bytes - int(headroom_bytes))
    types = list(layer_types or [])
    n_total = len(types) if types else int(num_layers)
    n_slide = sum(1 for t in types if t == "sliding_attention") if types else 0
    n_full = n_total - n_slide
    per_layer_tok = 2 * int(num_kv_heads) * int(head_dim) * 2  # K+V bf16 bytes per token per layer
    window = int(sliding_window or 0)

    def kv_bytes(ctx: int) -> int:
        if n_slide > 0 and window > 0 and ctx > window:
            ring_cap = min(ctx, window + max(16, int(ring_extra)))
            return (n_slide * ring_cap + n_full * ctx) * per_layer_tok
        return n_total * ctx * per_layer_tok

    cap = max(1, int(model_max_positions))
    cand = 1 << (cap.bit_length() - 1)
    while cand >= 1:
        need = kv_bytes(cand)
        if need <= usable:
            return int(cand), int(need), int(free_bytes), int(usable)
        cand >>= 1
    raise RuntimeError(
        f"No context fits VRAM: available {free_bytes/(1024**3):.2f} GiB, "
        f"reserved headroom {headroom_bytes/(1024**3):.2f} GiB, KV needs {kv_bytes(2048)/(1024**2):.1f} MiB at 2048."
    )




def _max_cpu_snapshot_slots(kv_bytes: int) -> int:
    """Derive CPU KV snapshot slot cap from available host RAM (overridable via WATER_CPU_SNAPSHOTS)."""
    env_v = os.environ.get("WATER_CPU_SNAPSHOTS")
    if env_v is not None:
        try:
            return max(0, int(env_v))
        except ValueError:
            pass
    avail = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except Exception:
        pass
    if avail <= 0:
        try:
            avail = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_AVPHYS_PAGES"))
        except Exception:
            avail = 8 * (1024 ** 3)
    slot_bytes = max(int(kv_bytes), 256 * (1024 ** 2))
    return max(1, min(4, int((avail * 0.15) // slot_bytes)))


class WaterEngine:
    """Unified VRAM-resident Water Trellis2D + DFlash-2 speculative decoding engine."""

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
    ):
        self.device = device
        self.dtype = torch.bfloat16
        self._kv_quant_bits_k = int(kv_quant_bits_k)
        self._kv_quant_bits_v = int(kv_quant_bits_v)
        self._requested_max_seq_len = int(max_seq_len)
        self.max_seq_len = int(max_seq_len)
        self.enable_prefix_cache = bool(enable_prefix_cache)
        self.cpu_embed = bool(cpu_embed)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        if hasattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation'):
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
        self.use_selector = use_selector
        self.use_tree = use_tree
        self._lock = threading.Lock()
        self.kv: Optional[StaticKVCache] = None
        self._cached_ids: List[int] = []
        self._active_session_id: Optional[str] = None
        self._kv_has_images: bool = False
        self._is_qwen35_vl: bool = False
        self._kv_snapshots: List[Tuple[Optional[str], List[int], Dict[str, object]]] = []
        self._prefill_chunk: int = 2048
        self._vision_source: Optional[str] = None
        self._vision_encoder: Optional[Union[MuseVisionEncoder, Qwen35VisionEncoder]] = None
        self._config = None
        self._image_token_id: int = -1
        self._video_token_id: int = -1
        # Bounded CPU-RAM LRU cache for encoded image embeddings (zero extra VRAM)
        self._img_cache: "OrderedDict[str, Tuple[torch.Tensor, int]]" = OrderedDict()
        self._img_cache_bytes: int = 0
        self._img_cache_max_entries: int = 16
        self._img_cache_max_bytes: int = 256 * 1024 * 1024

        t0 = time.time()
        manifest_path = os.path.join(model_dir, "trellis2d_manifest.json")
        if os.path.isfile(manifest_path) and os.path.isfile(os.path.join(model_dir, "params.json")):
            import json as _json
            with open(manifest_path, "r", encoding="utf-8") as _mf:
                _mfmt = _json.load(_mf).get("format", "")
            if _mfmt == "water_trellis2d_mistral_mxfp4":
                from water.nemochonk_runner import NemoChonkRunner
                nc = NemoChonkRunner(model_dir, max_seq_len=min(max_seq_len, 2048), device=device, cpu_embed=True)
                self.tokenizer = nc.tokenizer
                self.model_type = "nemochonk"
                self.eos_ids = {nc.tokenizer.eos_token_id}
                self.generic_runner = nc
                self.target = None
                self._is_muse = False
                self.q4_runner = None
                self.drafter = None
                self.kv = None
                nc.capture_decode_graph()
                print(
                    f"[engine] NemoChonkRunner ready (backend={nc.decode_backend}) in {time.time() - t0:.2f}s",
                    flush=True,
                )
                return
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        except (ImportError, OSError):
            compat_dir = os.path.join(model_dir, "tokenizer-compat")
            if not os.path.isdir(compat_dir):
                raise
            self.tokenizer = AutoTokenizer.from_pretrained(compat_dir)
        cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        self._config = cfg
        self.model_type = getattr(cfg, "model_type", "")
        self.generic_runner = None

        if self.model_type not in ("muse_glimmer", "qwen4_moe"):
            from water.generic_runner import GenericWaterRunner
            if max_seq_len <= 0:
                max_seq_len = 8192
            self.max_seq_len = int(max_seq_len)
            eos = getattr(cfg, "eos_token_id", None)
            if eos is None and hasattr(cfg, "text_config"):
                eos = getattr(cfg.text_config, "eos_token_id", None)
            self.eos_ids = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))
            self.generic_runner = GenericWaterRunner(
                model_dir,
                device=str(device),
                dtype=self.dtype,
                max_seq_len=max_seq_len,
            )
            self.target = self.generic_runner.model
            self._is_muse = False
            self.q4_runner = None
            self.drafter = None
            self.kv = None
            if self.model_type in ("qwen3_5", "qwen3_5_text") and getattr(cfg, "vision_config", None) is not None:
                self._image_token_id = int(getattr(cfg, "image_token_id", 248056))
                self._vision_source = find_qwen35_vision_source(model_dir)
                if self._vision_source is not None:
                    self._is_qwen35_vl = True
                    print(
                        f"[engine] Qwen3.5 vision support enabled (lazy CPU-resident encoder from {self._vision_source})",
                        flush=True,
                    )
            self.generic_runner.capture_decode_graph()
            print(
                f"[engine] GenericWaterRunner ready for {self.model_type!r} "
                f"(backend={self.generic_runner.decode_backend}) in {time.time() - t0:.2f}s",
                flush=True,
            )
            return

        if self.model_type == "muse_glimmer":
            self._image_token_id = int(getattr(cfg, "image_token_id", 200092))
            self._video_token_id = int(getattr(cfg, "video_token_id", 200091))
            self._vision_source = find_muse_vision_source(model_dir)
            if self._vision_source is not None:
                print(
                    f"[engine] Vision support enabled (lazy CPU-resident encoder from {self._vision_source})",
                    flush=True,
                )
            else:
                print("[engine] Vision weights not found; serving Muse-Glimmer text-only", flush=True)
            from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextRotaryEmbedding
            tc = cfg.text_config
            eos = tc.eos_token_id
            self.eos_ids = set(eos if isinstance(eos, list) else [eos, 200001, 200008])
            with torch.device("meta"):
                self.target = MuseTextCausalLM(cfg)
            cpu_rx = r"(embed_tokens|tok_embeddings|word_embeddings)" if self.cpu_embed else None
            info_t = load_trellis2d_into_model(
                self.target, model_dir, device=device, dtype=self.dtype, cpu_passthrough_regex=cpu_rx
            )
            if self.cpu_embed:
                emb_w = self.target.model.language_model.embed_tokens.weight
                try:
                    self.target.model.language_model.embed_tokens.weight = nn.Parameter(
                        emb_w.contiguous().pin_memory(), requires_grad=False
                    )
                except Exception:
                    pass
                print(
                    f"[engine] CPU-RAM offload enabled: embed_tokens pinned on CPU "
                    f"({emb_w.numel() * emb_w.element_size() / (1024 ** 3):.2f} GiB saved)",
                    flush=True,
                )
            self.target.model.language_model.rotary_emb = MuseGlimmerTextRotaryEmbedding(config=tc).to(device)
            n_qkvg, n_gu = self.target.fuse_layers()
            if n_qkvg or n_gu:
                torch.cuda.empty_cache()
                print(f"[engine] Vertically fused {n_qkvg} QKV+Gate and {n_gu} Gate+Up layers!", flush=True)
            self.target.eval()
            self._muse_tc = tc
            self._is_muse = True
            self.q4_runner = None
        else:
            # Generic CausalLM (e.g., Qwen4-35B-A3B or Qwen3)
            eos = getattr(cfg, "eos_token_id", None)
            self.eos_ids = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))
            if self.model_type == "qwen4_moe":
                try:
                    from water.triton_causal_conv1d import install_triton_causal_conv1d
                    install_triton_causal_conv1d()
                except Exception:
                    pass
            with torch.device("meta"):
                self.target = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
            cpu_rx = r"(embed_tokens|tok_embeddings|word_embeddings)" if self.cpu_embed else None
            info_t = load_trellis2d_into_model(
                self.target,
                model_dir,
                device=device,
                dtype=self.dtype,
                key_prefix_replace=("model.language_model.", "model.") if self.model_type == "qwen4_moe" else None,
                cpu_passthrough_regex=cpu_rx,
            )
            if self.model_type == "qwen4_moe":
                from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

                tc = cfg.text_config
                eos_set = {int(x) for x in (tc.eos_token_id if isinstance(tc.eos_token_id, list) else [tc.eos_token_id]) if x is not None}
                gen_cfg_path = os.path.join(model_dir, "generation_config.json")
                if os.path.isfile(gen_cfg_path):
                    with open(gen_cfg_path) as gf:
                        geos = json.load(gf).get("eos_token_id")
                    if isinstance(geos, list):
                        eos_set.update(int(x) for x in geos)
                    elif geos is not None:
                        eos_set.add(int(geos))
                tok_eos = getattr(self.tokenizer, "eos_token_id", None)
                if tok_eos is not None:
                    eos_set.add(int(tok_eos))
                self.eos_ids = eos_set

                self.target.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=self.target.config).to(device)

                manifest_path = os.path.join(model_dir, "trellis2d_manifest.json")
                manifest = {}
                if os.path.isfile(manifest_path):
                    with open(manifest_path) as mf:
                        manifest = json.load(mf)
                source_dir = manifest.get("source_model") or model_dir
                index_path = os.path.join(source_dir, "model.safetensors.index.json")
                if not os.path.isfile(index_path):
                    raise RuntimeError(
                        f"Qwen4 PLE ngram table needs source_model shards; missing {index_path}"
                    )
                with open(index_path) as xf:
                    weight_map = json.load(xf)["weight_map"]
                for ple_layer_num in (tc.ple_layer_ids or []):
                    ple_num = int(ple_layer_num)
                    layer_idx = ple_num - 1
                    ple_emb = self.target.model.layers[layer_idx].ple.ple_embedding
                    old_ng = ple_emb.ngram_embedding
                    total_rows = int(old_ng.num_embeddings)
                    emb_dim = int(old_ng.embedding_dim)
                    key_prefix = (
                        f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_"
                    )
                    shard_keys = [
                        k for k in weight_map
                        if k.startswith(key_prefix) and k.endswith(".weight")
                    ]
                    n_shards = len(shard_keys)
                    if n_shards == 0 or total_rows % n_shards != 0:
                        raise RuntimeError(
                            f"Cannot map Qwen4 ngram table ({total_rows} rows) over {n_shards} source shards"
                        )
                    rows_per_shard = total_rows // n_shards
                    key_template = (
                        f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_{{shard}}.weight"
                    )
                    ple_emb.ngram_embedding = OnDemandNgramEmbedding(
                        source_dir=source_dir,
                        weight_map=weight_map,
                        key_template=key_template,
                        num_embeddings=total_rows,
                        embedding_dim=emb_dim,
                        rows_per_shard=rows_per_shard,
                        device=device,
                        dtype=torch.bfloat16,
                    )
                    print(
                        f"[engine] Qwen4 PLE layer {layer_idx}: on-demand ngram rows "
                        f"{total_rows} x {emb_dim} over {n_shards} source shards",
                        flush=True,
                    )
            self.target.eval()
            self.kv = None
            self._is_muse = False
            if max_seq_len <= 0:
                tc = cfg.text_config if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "num_hidden_layers") else cfg
                max_pos = int(getattr(tc, "max_position_embeddings", 0) or (1 << 20))
                tok_max = int(getattr(self.tokenizer, "model_max_length", max_pos) or max_pos)
                if 0 < tok_max < max_pos:
                    max_pos = tok_max
                n_layers = int(getattr(tc, "num_hidden_layers", 1) or 1)
                raw_lt = list(getattr(tc, "layer_types", None) or [])
                lt = [raw_lt[i] if i < len(raw_lt) else "full_attention" for i in range(n_layers)]
                free_b, _ = torch.cuda.mem_get_info(device)
                usable_b = max(0, free_b - HEADROOM_BYTES)
                plan = choose_optimal_kv_plan(
                    model_max_positions=max_pos,
                    kv_budget_bytes=usable_b,
                    H=int(getattr(tc, "num_key_value_heads", 1) or 1),
                    D=int(getattr(tc, "head_dim", 128) or 128),
                    layer_types=lt,
                    sliding_window=int(getattr(tc, "sliding_window", 0) or 0),
                    model_type=self.model_type,
                    requested_ctx=0,
                    kv_bits_k=0,
                    kv_bits_v=0,
                )
                chosen = int(plan["context"])
                kv_b = int(plan["kv_bytes"])
                max_seq_len = chosen
                self.max_seq_len = chosen
                print(
                    f"[engine] Auto plan: {chosen} tokens | {plan['kv_label']} (KV {kv_b/(1024**3):.2f} GiB; "
                    f"free {free_b/(1024**3):.2f} GiB)",
                    flush=True,
                )
            self.q4_runner = Qwen4FastRunner(self.target, max_seq_len=max_seq_len, block_size=8, device=device) if self.model_type == 'qwen4_moe' else None

        vram_t = torch.cuda.memory_allocated(device) / 1e9
        print(
            f"[engine] Target ({self.model_type}) loaded in {time.time()-t0:.1f}s: "
            f"{info_t['quantized']} Trellis2D linears, {info_t['passthrough']} passthrough | VRAM={vram_t:.2f} GB",
            flush=True,
        )

        self.drafter: Optional[DFlash2DraftModel] = None
        if draft_dir:
            td = time.time()
            with open(os.path.join(draft_dir, "config.json")) as f:
                d_cfg = json.load(f)
            if os.path.isfile(os.path.join(draft_dir, "trellis2d_manifest.json")):
                with torch.device("meta"):
                    self.drafter = DFlash2DraftModel(d_cfg)
                info_d = load_trellis2d_into_model(self.drafter, draft_dir, device=device, dtype=self.dtype)
                rope_theta = d_cfg.get("rope_parameters", {}).get("rope_theta", d_cfg.get("rope_theta", 500000.0))
                self.drafter.rotary_emb = RotaryEmbedding(d_cfg["head_dim"], theta=rope_theta).to(device)
                dn_qkv, dn_gu = self.drafter.fuse_layers()
                if dn_qkv or dn_gu:
                    torch.cuda.empty_cache()
                    print(f"[engine] Vertically fused DFlash-2: {dn_qkv} QKV/KV and {dn_gu} Gate+Up layers!", flush=True)
                if not self.use_selector and self.model_type != "qwen4_moe" and getattr(self.drafter, "candidate_selector", None) is not None:
                    self.drafter.candidate_selector = None
                    torch.cuda.empty_cache()
                self.drafter.eval()
                print(
                    f"[engine] DFlash-2 Trellis2D drafter loaded in {time.time()-td:.1f}s: "
                    f"{info_d['quantized']} Trellis2D linears | total VRAM={torch.cuda.memory_allocated(device)/1e9:.2f} GB",
                    flush=True,
                )
            else:
                self.drafter = DFlash2DraftModel.from_pretrained_bf16(draft_dir, device=device)
                print(
                    f"[engine] DFlash-2 BF16 drafter loaded in {time.time()-td:.1f}s | "
                    f"total VRAM={torch.cuda.memory_allocated(device)/1e9:.2f} GB",
                    flush=True,
                )

            if self._is_muse:
                self._allocate_muse_kv(device)
                tg = time.time()
                self.target.capture_verify_graph(
                    self.kv, self.drafter.target_layer_ids, self.drafter.block_size, device=device
                )
                self.drafter.capture_draft_graph(
                    embed_fn=self._embed_fn(), lm_head_fn=self._lm_head_fn(), device=device, dtype=self.dtype
                )
                graph_note = "target + DFlash-2 CUDA Graphs (K4V2)" if self.kv.has_quantized_full else "target + DFlash-2 CUDA Graphs"
                print(f"[engine] Captured {graph_note} in {time.time()-tg:.2f}s!", flush=True)
            else:
                self._captured: Dict[int, torch.Tensor] = {}
                self._hook_handles = []
                lm_layers = self.target.model.layers
                for lid in self.drafter.target_layer_ids:
                    def _make_hook(layer_id: int):
                        def _hook(_mod, _inp, out):
                            self._captured[layer_id] = out[0] if isinstance(out, tuple) else out
                        return _hook
                    if self.model_type == "qwen4_moe":
                        # Qwen4 DFlash taps the attention-read mixed stream (hidden_size, not hc_count*hidden_size).
                        target_mod = lm_layers[lid].attn_hyper_connection
                    else:
                        target_mod = lm_layers[lid]
                    self._hook_handles.append(target_mod.register_forward_hook(_make_hook(lid)))
                tg = time.time()
                if self.model_type == "qwen4_moe":
                    # Qwen4 DFlash taps the mixed residual output AFTER layers [19,23,27,31,35],
                    # which is the attn_hyper_connection mixed input of layers [20,24,28,32,36].
                    self._q4_capture_ids = [lid + 1 for lid in self.drafter.target_layer_ids]
                    if self.drafter.candidate_selector is not None:
                        self.use_selector = True
                else:
                    self._q4_capture_ids = None
                self.drafter.capture_draft_graph(
                    embed_fn=self._embed_fn(),
                    lm_head_fn=self._lm_head_fn(),
                    device=device,
                    dtype=self.dtype,
                    use_selector=self.use_selector,
                )
                if self.q4_runner is not None:
                    self.q4_runner.capture_verify_graphs(capture_ids=self._q4_capture_ids)
                print(f"[engine] Captured Qwen4 + DFlash-2 CUDA Graphs in {time.time()-tg:.2f}s!", flush=True)
        if self._is_muse and self.kv is None:
            self._allocate_muse_kv(device)

    def _allocate_muse_kv(self, device: torch.device) -> None:
        tc = self._muse_tc
        layer_types = list(getattr(tc, "layer_types", []) or [])
        window = int(getattr(tc, "sliding_window", 0) or 0)
        layer_types = [
            layer_types[i] if i < len(layer_types)
            else ("sliding_attention" if window > 0 else "full_attention")
            for i in range(int(tc.num_hidden_layers))
        ]
        max_pos = int(getattr(tc, "max_position_embeddings", 0) or (1 << 20))
        tok_max = int(getattr(self.tokenizer, "model_max_length", max_pos) or max_pos)
        if 0 < tok_max < max_pos:
            max_pos = tok_max
        free_b, _ = torch.cuda.mem_get_info(device)
        usable_b = max(0, free_b - HEADROOM_BYTES)
        plan = choose_optimal_kv_plan(
            model_max_positions=max_pos,
            kv_budget_bytes=usable_b,
            H=int(tc.num_key_value_heads),
            D=int(tc.head_dim),
            layer_types=layer_types,
            sliding_window=window,
            model_type=self.model_type,
            requested_ctx=self._requested_max_seq_len,
            kv_bits_k=self._kv_quant_bits_k,
            kv_bits_v=self._kv_quant_bits_v,
            ring_extra=RING_EXTRA,
        )
        if not plan["fits"] or int(plan["context"]) <= 0:
            raise RuntimeError(f"KV plan does not fit VRAM: {plan['reason']} (free {free_b/(1024**3):.2f} GiB)")
        self.max_seq_len = int(plan["context"])
        eff_k = int(plan["kv_bits_k"])
        eff_v = int(plan["kv_bits_v"])
        self._kv_quant_bits_k = eff_k
        self._kv_quant_bits_v = eff_v
        print(
            f"[engine] Auto plan: {self.max_seq_len} tokens | {plan['kv_label']} "
            f"(KV {plan['kv_bytes']/(1024**3):.2f} GiB; free {free_b/(1024**3):.2f} GiB)",
            flush=True,
        )
        self.kv = StaticKVCache(
            num_layers=int(tc.num_hidden_layers),
            num_kv_heads=int(tc.num_key_value_heads),
            head_dim=int(tc.head_dim),
            max_seq_len=self.max_seq_len,
            device=device,
            dtype=self.dtype,
            sliding_window=window,
            layer_types=layer_types,
            ring_extra=RING_EXTRA,
            quantize_full=(eff_k > 0 and eff_v > 0),
            kv_bits_k=eff_k,
            kv_bits_v=eff_v,
        )
        total_b, quant_b = self.kv.memory_bytes()
        print(
            f"[engine] KV cache: {self.max_seq_len} context, ring={self.kv.ring_cap} "
            f"(extra {self.kv.ring_chunk}), {total_b/(1024**2):.0f} MiB total"
            + (
                f" ({quant_b/(1024**2):.0f} MiB packed bit-plane blocks K={self._kv_quant_bits_k} V={self._kv_quant_bits_v})"
                if self.kv.has_quantized_full else ""
            ),
            flush=True,
        )

    def _target_step(
        self,
        input_ids: torch.Tensor,
        cache,
        capture_ids: Optional[List[int]],
        capture_tail: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self._is_muse:
            last_h, cap = self.target.forward_fast(
                input_ids, self.kv, capture_layer_ids=capture_ids, capture_tail=capture_tail
            )
            logits = self.target.project_logits(last_h)
            cat_h = torch.cat([cap[lid] for lid in capture_ids], dim=-1) if capture_ids else None
            return logits, cat_h
        out = self.target(input_ids=input_ids, cache=cache, use_cache=True)
        cat_h = (
            torch.cat([self._captured[lid] for lid in capture_ids], dim=-1)
            if capture_ids else None
        )
        return out.logits, cat_h

    def _embed_fn(self):
        emb = self.target.model.language_model.embed_tokens if self._is_muse else self.target.get_input_embeddings()
        if self.cpu_embed and hasattr(emb, "weight") and emb.weight.device.type == "cpu":
            def _cpu_emb(ids: torch.Tensor) -> torch.Tensor:
                ids_cpu = ids if ids.device.type == "cpu" else ids.detach().cpu()
                return F.embedding(ids_cpu, emb.weight).to(device=self.device, dtype=self.dtype, non_blocking=False)
            _cpu_emb._is_cpu_embed = True  # type: ignore[attr-defined]
            _cpu_emb._emb_dim = int(emb.weight.shape[1])  # type: ignore[attr-defined]
            return _cpu_emb
        return emb

    def _lm_head_fn(self):
        return self.target.project_logits if self._is_muse else self.target.lm_head

    def release_request_memory(self) -> None:
        """Release large prefill scratch tensors so idle VRAM stays near model + KV footprint."""
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            from water import trellis2d as t2d
            t2d._SCRATCH_XP_PREFILL.clear()
            t2d._SCRATCH_W_DEQ.clear()
            t2d._SCRATCH_W_I8.clear()
            t2d._SCRATCH_X_I8.clear()
            t2d._SCRATCH_X_SC.clear()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    @property
    def supports_vision(self) -> bool:
        return (self._is_muse or self._is_qwen35_vl) and self._vision_source is not None

    @property
    def supports_video(self) -> bool:
        return self._is_muse and self._vision_source is not None

    @property
    def image_placeholder_tokens(self) -> Tuple[str, str, str]:
        if self._is_qwen35_vl:
            return ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
        return ("<|image_start|>", "<|patch|>", "<|image_end|>")

    def _get_vision_encoder(self) -> Union[MuseVisionEncoder, Qwen35VisionEncoder]:
        if not self.supports_vision:
            raise RuntimeError(f"Model {self.model_type!r} does not have vision weights available.")
        if self._vision_encoder is None:
            if self._is_qwen35_vl:
                self._vision_encoder = Qwen35VisionEncoder(
                    self._vision_source, self._config, dtype=self.dtype
                )
            else:
                self._vision_encoder = MuseVisionEncoder(
                    self._vision_source, self._config, dtype=self.dtype
                )
        return self._vision_encoder

    def _image_cache_key(self, src: str) -> str:
        s = src.strip()
        if s.startswith("data:") or len(s) > 512:
            return "sha256:" + hashlib.sha256(s.encode("utf-8")).hexdigest()
        return "url:" + s

    def _img_cache_get(self, key: str) -> Optional[Tuple[torch.Tensor, int]]:
        hit = self._img_cache.get(key)
        if hit is None:
            return None
        self._img_cache.move_to_end(key)
        return hit

    def _img_cache_put(self, key: str, emb_cpu: torch.Tensor, n_tokens: int) -> None:
        sz = emb_cpu.numel() * emb_cpu.element_size()
        if sz > self._img_cache_max_bytes:
            return
        old = self._img_cache.pop(key, None)
        if old is not None:
            self._img_cache_bytes -= old[0].numel() * old[0].element_size()
        while self._img_cache and (
            len(self._img_cache) >= self._img_cache_max_entries
            or self._img_cache_bytes + sz > self._img_cache_max_bytes
        ):
            _, (ev_t, _) = self._img_cache.popitem(last=False)
            self._img_cache_bytes -= ev_t.numel() * ev_t.element_size()
        self._img_cache[key] = (emb_cpu, n_tokens)
        self._img_cache_bytes += sz

    @torch.no_grad()
    def prepare_images(self, image_sources: List[str]) -> Tuple[torch.Tensor, List[int]]:
        """Load, preprocess, and encode image inputs with CPU-RAM LRU caching."""
        enc = self._get_vision_encoder()
        results: List[Optional[Tuple[torch.Tensor, int]]] = [None] * len(image_sources)
        miss_indices: List[int] = []
        miss_keys: List[str] = []
        miss_images = []
        for idx, src in enumerate(image_sources):
            key = self._image_cache_key(src)
            hit = self._img_cache_get(key)
            if hit is not None:
                results[idx] = hit
            else:
                miss_indices.append(idx)
                miss_keys.append(key)
                miss_images.append(load_image_source(src))

        if miss_images:
            if self._is_qwen35_vl:
                pixel_values, image_grid_thw, miss_counts = preprocess_qwen35_images(miss_images, enc.proc_cfg)
            else:
                pixel_values, image_grid_thw, miss_counts = preprocess_muse_images(miss_images, enc.proc_cfg)
            with self._lock:
                encoded = enc.encode(
                    pixel_values, image_grid_thw, target_device=self.device, target_dtype=self.dtype
                )
            expected = sum(miss_counts)
            if encoded.shape[0] != expected:
                raise RuntimeError(
                    f"Vision encoder returned {encoded.shape[0]} tokens, expected {expected}."
                )
            cursor = 0
            for idx, key, cnt in zip(miss_indices, miss_keys, miss_counts):
                sl = encoded[cursor : cursor + cnt].detach().to("cpu", non_blocking=False).contiguous()
                cursor += cnt
                self._img_cache_put(key, sl, cnt)
                results[idx] = (sl, cnt)

        embeds_parts = [r[0] for r in results if r is not None]
        token_counts = [r[1] for r in results if r is not None]
        image_embeds = torch.cat(embeds_parts, dim=0).to(device=self.device, dtype=self.dtype)
        return image_embeds, token_counts

    @torch.no_grad()
    def prepare_videos(self, video_sources: List[str]) -> Tuple[torch.Tensor, List[dict]]:
        """Decode, preprocess, and encode video inputs into LLM embeddings and frame metadata."""
        enc = self._get_vision_encoder()
        pixel_values, video_grid_thw, metas = preprocess_muse_videos(video_sources, enc.proc_cfg)
        with self._lock:
            video_embeds = enc.encode(
                pixel_values, video_grid_thw, target_device=self.device, target_dtype=self.dtype
            )
        expected = sum(int(m["total_tokens"]) for m in metas)
        if video_embeds.shape[0] != expected:
            raise RuntimeError(
                f"Video encoder returned {video_embeds.shape[0]} tokens, expected {expected}."
            )
        return video_embeds, metas

    @torch.no_grad()
    def _save_kv_snapshot_locked(self, saved_sid: Optional[str], saved_ids: List[int]) -> None:
        """Save current GPU KV state into the bounded CPU snapshot ring (caller holds self._lock)."""
        snap_cpu = self.kv.snapshot_cpu()
        self._kv_snapshots = [
            (sid_s, ids_s, sn) for (sid_s, ids_s, sn) in self._kv_snapshots
            if not (
                (saved_sid is not None and sid_s == saved_sid)
                or (saved_sid is None and sid_s is None and len(ids_s) == len(saved_ids) and ids_s == saved_ids)
            )
        ]
        self._kv_snapshots.append((saved_sid, saved_ids, snap_cpu))
        kv_b = self.kv.memory_bytes()[0] if self.kv is not None else 0
        max_snaps = _max_cpu_snapshot_slots(kv_b)
        while len(self._kv_snapshots) > max_snaps:
            # Prefer keeping pinned system-prefix snapshots over older session snapshots
            evict_idx = 0
            for idx_k, (sid_k, _ids_k, _sn_k) in enumerate(self._kv_snapshots):
                if sid_k != "__system_prefix__":
                    evict_idx = idx_k
                    break
            self._kv_snapshots.pop(evict_idx)

    @torch.no_grad()
    def prepare_shared_prefix_locked(self, prefix_ids: List[int]) -> int:
        """Ensure `self.kv` holds `prefix_ids` (reusing GPU/CPU cache if possible). Caller holds `self._lock`."""
        if not self._is_muse or not prefix_ids:
            return 0
        dev = self.device
        ring_margin = (self.kv.ring_cap - self.kv.sliding_window) if self.kv.ring_cap > 0 else self.max_seq_len

        def _ring_safe_lcp(cached_seq: List[int], target_seq: List[int]) -> int:
            lcp_n = 0
            lim_n = min(len(cached_seq), len(target_seq))
            while lcp_n < lim_n and cached_seq[lcp_n] == target_seq[lcp_n]:
                lcp_n += 1
            if lcp_n >= 64 and (len(cached_seq) - lcp_n) <= ring_margin:
                return lcp_n
            return 0

        prefix_reuse = 0
        if self.enable_prefix_cache and not self._kv_has_images:
            if self._cached_ids and self.kv.seq_len == len(self._cached_ids):
                lcp = _ring_safe_lcp(self._cached_ids, prefix_ids)
                if lcp >= 64:
                    eff_lcp = self.kv.truncate_prefix(lcp)
                    if eff_lcp >= 64 and (len(self._cached_ids) - eff_lcp) <= ring_margin:
                        prefix_reuse = eff_lcp
                        self._cached_ids = self._cached_ids[:eff_lcp]
            if prefix_reuse == 0:
                best_idx = -1
                best_lcp = 0
                for idx_s, (_sid_s, ids_s, _sn) in enumerate(self._kv_snapshots):
                    cand_lcp = _ring_safe_lcp(ids_s, prefix_ids)
                    if cand_lcp > best_lcp:
                        best_lcp = cand_lcp
                        best_idx = idx_s
                if best_idx >= 0:
                    _sid_s, ids_s, sn = self._kv_snapshots[best_idx]
                    self.kv.restore_cpu(sn)
                    eff_lcp = self.kv.truncate_prefix(best_lcp)
                    if eff_lcp >= 64 and (len(ids_s) - eff_lcp) <= ring_margin:
                        prefix_reuse = eff_lcp
                        self._cached_ids = ids_s[:eff_lcp]
                        self._kv_has_images = False
        if prefix_reuse == 0:
            self.kv.reset()
            self._cached_ids = []
            self._kv_has_images = False

        chunk_sz = self._prefill_chunk
        total_len = len(prefix_ids)
        for s_pos in range(prefix_reuse, total_len, chunk_sz):
            e_pos = min(total_len, s_pos + chunk_sz)
            inp_c = torch.tensor([prefix_ids[s_pos:e_pos]], device=dev, dtype=torch.long)
            self.target.forward_fast(
                inp_c,
                self.kv,
                commit_quant=self.kv.has_quantized_full,
            )
            del inp_c
        self._cached_ids = list(prefix_ids)
        self._active_session_id = "__system_prefix__"
        if self.enable_prefix_cache and total_len >= 256:
            self._save_kv_snapshot_locked("__system_prefix__", list(prefix_ids))
        return total_len

    def generate_stream(
        self,
        prompt_ids: List[int],
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.0,
        sampling: Optional[SamplingParams] = None,
        image_embeds: Optional[torch.Tensor] = None,
        video_embeds: Optional[torch.Tensor] = None,
        session_id: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Tuple[List[int], dict]]:
        with self._lock:
            dev = self.device
            r_prev = 0
            has_images = image_embeds is not None
            has_videos = video_embeds is not None
            has_media = has_images or has_videos
            if not prompt_ids:
                raise ValueError("Prompt is empty.")
            if len(prompt_ids) > self.max_seq_len:
                raise ValueError(
                    f"Prompt has {len(prompt_ids)} tokens, exceeding server context limit {self.max_seq_len}."
                )
            if has_videos and not self.supports_video:
                raise ValueError(f"Video inputs are not supported for model_type {self.model_type!r}.")
            if has_images and not self.supports_vision:
                raise ValueError(f"Multimodal inputs are not supported for model_type {self.model_type!r}.")
            if max_new_tokens is None or int(max_new_tokens) <= 0:
                max_new_tokens = max(1, self.max_seq_len - len(prompt_ids))
            if cancel_event is not None and cancel_event.is_set():
                return
            if self.generic_runner is not None:
                if hasattr(self.generic_runner, "reset_state"):
                    self.generic_runner.reset_state()
                t_start = time.perf_counter()
                gen_tokens: List[int] = []
                if has_images:
                    ids_t = torch.tensor([prompt_ids], device=dev, dtype=torch.long)
                    inputs_embeds = self.generic_runner.embed_tokens(ids_t)
                    img_mask = ids_t[0] == self._image_token_id
                    n_slots = int(img_mask.sum().item())
                    if n_slots != int(image_embeds.shape[0]):
                        raise ValueError(
                            f"Image token count mismatch: prompt has {n_slots} slots for token "
                            f"{self._image_token_id}, but vision encoder produced {int(image_embeds.shape[0])}."
                        )
                    inputs_embeds = inputs_embeds.clone()
                    inputs_embeds[0, img_mask] = image_embeds.to(device=dev, dtype=inputs_embeds.dtype)
                    logits = self.generic_runner.prefill_embeds(inputs_embeds)
                else:
                    logits = self.generic_runner.prefill_tokens(prompt_ids)
                t_prefill = time.perf_counter() - t_start
                cur_pos = len(prompt_ids)
                for _step in range(int(max_new_tokens)):
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    if cur_pos >= self.max_seq_len or logits is None:
                        break
                    last_logits = logits[0, -1] if logits.ndim == 3 else logits[-1]
                    if temperature <= 0.0:
                        nxt = int(last_logits.argmax().item())
                    else:
                        probs = torch.softmax(last_logits.float() / float(temperature), dim=-1)
                        nxt = int(torch.multinomial(probs, 1).item())
                    gen_tokens.append(nxt)
                    elapsed = max(time.perf_counter() - t_start - t_prefill, 1e-6)
                    yield [nxt], {
                        "prefill_ms": round(t_prefill * 1000.0, 2),
                        "decode_tok_s": round(len(gen_tokens) / elapsed, 1),
                        "n_generated": len(gen_tokens),
                        "backend": self.generic_runner.decode_backend,
                    }
                    if nxt in self.eos_ids:
                        break
                    logits = self.generic_runner.decode_step(nxt, cur_pos)
                    cur_pos += 1
                return
            prefix_reuse = 0
            if self._is_muse:
                # Exact ring-safe prefix caching with session-aware CPU RAM snapshot backup (zero extra VRAM)
                ring_margin = (self.kv.ring_cap - self.kv.sliding_window) if self.kv.ring_cap > 0 else self.max_seq_len

                def _ring_safe_lcp(cached_seq: List[int], target_seq: List[int]) -> int:
                    lcp_n = 0
                    lim_n = min(len(cached_seq), len(target_seq)) - 1
                    while lcp_n < lim_n and cached_seq[lcp_n] == target_seq[lcp_n]:
                        lcp_n += 1
                    if lcp_n >= 64 and (len(cached_seq) - lcp_n) <= ring_margin:
                        return lcp_n
                    return 0

                use_cache = self.enable_prefix_cache and not has_media and not self._kv_has_images
                same_session = (session_id is None and self._active_session_id is None) or (
                    session_id is not None and self._active_session_id == session_id
                )
                gpu_lcp = 0
                if use_cache and self._cached_ids and self.kv.seq_len == len(self._cached_ids):
                    gpu_lcp = _ring_safe_lcp(self._cached_ids, prompt_ids)

                # Check if any CPU snapshot has a strictly longer ring-safe prefix match than live GPU KV
                best_idx = -1
                best_lcp = 0
                best_same_sid = False
                if self.enable_prefix_cache and not has_media:
                    for idx_s, (sid_s, ids_s, _sn) in enumerate(self._kv_snapshots):
                        cand_lcp = _ring_safe_lcp(ids_s, prompt_ids)
                        if cand_lcp < 64:
                            continue
                        is_same = (session_id is not None and sid_s == session_id)
                        if cand_lcp > best_lcp or (cand_lcp == best_lcp and is_same and not best_same_sid):
                            best_lcp = cand_lcp
                            best_idx = idx_s
                            best_same_sid = is_same

                if gpu_lcp >= 64 and (gpu_lcp >= best_lcp or (same_session and gpu_lcp + 64 >= best_lcp)):
                    # Save outgoing session to CPU RAM before truncating if switching sessions
                    if (
                        not same_session
                        and len(self._cached_ids) >= 256
                        and self.kv.seq_len == len(self._cached_ids)
                    ):
                        self._save_kv_snapshot_locked(self._active_session_id, list(self._cached_ids))
                    eff_lcp = self.kv.truncate_prefix(gpu_lcp)
                    if eff_lcp >= 64 and (len(self._cached_ids) - eff_lcp) <= ring_margin:
                        prefix_reuse = eff_lcp
                        self._cached_ids = self._cached_ids[:eff_lcp]
                        self._active_session_id = session_id

                if prefix_reuse == 0:
                    # Save current long text-only session to CPU RAM before switching
                    if (
                        self.enable_prefix_cache
                        and not self._kv_has_images
                        and len(self._cached_ids) >= 256
                        and self.kv.seq_len == len(self._cached_ids)
                    ):
                        self._save_kv_snapshot_locked(self._active_session_id, list(self._cached_ids))

                    if best_idx >= 0 and best_idx < len(self._kv_snapshots):
                        sid_s, ids_s, sn = self._kv_snapshots[best_idx]
                        # Keep shared system-prefix or cross-session snapshots so other subagents can also reuse them
                        if sid_s is not None and sid_s == session_id:
                            self._kv_snapshots.pop(best_idx)
                        self.kv.restore_cpu(sn)
                        eff_lcp = self.kv.truncate_prefix(best_lcp)
                        if eff_lcp >= 64 and (len(ids_s) - eff_lcp) <= ring_margin:
                            prefix_reuse = eff_lcp
                            self._cached_ids = ids_s[:eff_lcp]
                            self._kv_has_images = False
                            self._active_session_id = session_id
                        else:
                            self.kv.reset()
                            self._cached_ids = []
                            self._kv_has_images = False
                            self._active_session_id = session_id
                    else:
                        self.kv.reset()
                        self._cached_ids = []
                        self._kv_has_images = False
                        self._active_session_id = session_id
                if has_media:
                    self._kv_has_images = True
                cache = self.kv
            elif self.q4_runner is not None:
                self.q4_runner.reset()
                self._cached_ids = []
                cache = None
            else:
                raise RuntimeError(f"Unsupported serving model_type {self.model_type!r}")
            if self.drafter is not None:
                self.drafter.reset_cache()

            capture_ids = self.drafter.target_layer_ids if self.drafter is not None else None
            t_prefill = time.perf_counter()
            if self.q4_runner is not None:
                logits, cat_h = self.q4_runner.prefill(prompt_ids, capture_ids=self._q4_capture_ids or capture_ids)
                last_logits = logits[0, -1]
            elif self._is_muse:
                # Chunked prefill (2048 tokens) caps peak activation & KV-encode VRAM regardless of prompt length
                chunk_sz = self._prefill_chunk
                capture_tail = self.drafter._buf_cap if self.drafter is not None else None
                total_len = len(prompt_ids)
                cap_buf: Dict[int, List[torch.Tensor]] = {lid: [] for lid in (capture_ids or [])}
                last_h = None
                img_cursor = 0
                vid_cursor = 0
                for s in range(prefix_reuse, total_len, chunk_sz):
                    if cancel_event is not None and cancel_event.is_set():
                        self.kv.reset()
                        self._cached_ids = []
                        self._kv_has_images = False
                        return
                    e = min(total_len, s + chunk_sz)
                    inp_c = torch.tensor([prompt_ids[s:e]], device=dev, dtype=torch.long)
                    emb_c = None
                    if has_media:
                        img_mask_c = (inp_c == self._image_token_id) if (has_images and image_embeds is not None) else None
                        vid_mask_c = (inp_c == self._video_token_id) if (has_videos and video_embeds is not None) else None
                        any_img = bool(img_mask_c is not None and img_mask_c.any())
                        any_vid = bool(vid_mask_c is not None and vid_mask_c.any())
                        if any_img or any_vid:
                            safe_ids = inp_c
                            if any_img:
                                safe_ids = safe_ids.masked_fill(img_mask_c, 0)
                            if any_vid:
                                safe_ids = safe_ids.masked_fill(vid_mask_c, 0)
                            emb_c = self._embed_fn()(safe_ids)
                            if any_img:
                                n_img_c = int(img_mask_c.sum().item())
                                if img_cursor + n_img_c > image_embeds.shape[0]:
                                    raise RuntimeError(
                                        f"Image token count mismatch: prompt has more than {image_embeds.shape[0]} image tokens."
                                    )
                                emb_c = emb_c.masked_scatter(
                                    img_mask_c.unsqueeze(-1).expand_as(emb_c),
                                    image_embeds[img_cursor : img_cursor + n_img_c],
                                )
                                img_cursor += n_img_c
                            if any_vid:
                                n_vid_c = int(vid_mask_c.sum().item())
                                if vid_cursor + n_vid_c > video_embeds.shape[0]:
                                    raise RuntimeError(
                                        f"Video token count mismatch: prompt has more than {video_embeds.shape[0]} video tokens."
                                    )
                                emb_c = emb_c.masked_scatter(
                                    vid_mask_c.unsqueeze(-1).expand_as(emb_c),
                                    video_embeds[vid_cursor : vid_cursor + n_vid_c],
                                )
                                vid_cursor += n_vid_c
                    need_cap = bool(capture_ids) and (capture_tail is None or e > total_len - capture_tail)
                    c_ids = capture_ids if need_cap else None
                    c_tail = capture_tail if (need_cap and e == total_len and s == prefix_reuse) else None
                    h_c, cap_c = self.target.forward_fast(
                        inp_c,
                        self.kv,
                        capture_layer_ids=c_ids,
                        capture_tail=c_tail,
                        commit_quant=self.kv.has_quantized_full,
                        inputs_embeds=emb_c,
                    )
                    if need_cap:
                        for lid in capture_ids:
                            cap_buf[lid].append(cap_c[lid])
                    if e == total_len:
                        last_h = h_c[:, -1:, :]
                    del h_c, cap_c, inp_c, emb_c
                if has_images and image_embeds is not None and img_cursor != image_embeds.shape[0]:
                    raise RuntimeError(
                        f"Image token count mismatch: scattered {img_cursor} of {image_embeds.shape[0]} image embeddings."
                    )
                if has_videos and video_embeds is not None and vid_cursor != video_embeds.shape[0]:
                    raise RuntimeError(
                        f"Video token count mismatch: scattered {vid_cursor} of {video_embeds.shape[0]} video embeddings."
                    )
                last_logits = self.target.project_logits(last_h)[0, 0]
                if capture_ids:
                    cat_parts = []
                    for lid in capture_ids:
                        cat_l = torch.cat(cap_buf[lid], dim=1) if len(cap_buf[lid]) > 1 else cap_buf[lid][0]
                        if capture_tail and cat_l.shape[1] > capture_tail:
                            cat_l = cat_l[:, -capture_tail:, :].contiguous()
                        cat_parts.append(cat_l)
                    cat_h = torch.cat(cat_parts, dim=-1)
                else:
                    cat_h = None
                self._cached_ids = list(prompt_ids)
            else:
                inp = torch.tensor([prompt_ids], device=dev, dtype=torch.long)
                logits, cat_h = self._target_step(inp, cache, capture_ids)
                last_logits = logits[0, -1]
            sp = sampling if sampling is not None else SamplingParams(temperature=float(temperature))
            rng = None if sp.is_greedy else make_generator(dev, sp.seed)
            tok_counts: Optional[Dict[int, int]] = None
            if sp.has_penalties:
                tok_counts = {}
                for tid in prompt_ids:
                    tok_counts[tid] = tok_counts.get(tid, 0) + 1
            anchor = sample_token(last_logits, sp, token_counts=tok_counts, generator=rng)
            if tok_counts is not None:
                tok_counts[anchor] = tok_counts.get(anchor, 0) + 1

            if self.drafter is not None and cat_h is not None:
                if self._is_muse:
                    self.drafter._ctx_len = max(0, len(prompt_ids) - cat_h.shape[1])
                self.drafter.ingest_target_features(cat_h)

            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t_prefill) * 1000.0

            generated = [anchor]
            stats = {
                "prefill_ms": round(prefill_ms, 2),
                "steps": 0,
                "total_tokens": 1,
                "accepted_drafts": 0,
                "decode_s": 0.0,
            }
            stats["prefix_cached_tokens"] = prefix_reuse
            yield [anchor], stats
            if anchor in self.eos_ids or max_new_tokens <= 1:
                return

            t_dec0 = time.perf_counter()
            embed_fn = self._embed_fn()
            lm_head_fn = self._lm_head_fn()

            while len(generated) < max_new_tokens:
                if cancel_event is not None and cancel_event.is_set():
                    break
                if self._is_muse:
                    block_need = self.drafter.block_size if self.drafter is not None else 1
                    if self.kv.seq_len + block_need > self.kv.max_seq_len:
                        break
                elif self.q4_runner is not None:
                    block_need = 8 if self.drafter is not None else 1
                    if self.q4_runner.seq_len + block_need > self.q4_runner.max_seq_len:
                        break
                if self.drafter is None:
                    step_inp = torch.tensor([[anchor]], device=dev, dtype=torch.long)
                    logits, _ = self._target_step(step_inp, cache, None)
                    if self._is_muse:
                        self._cached_ids.append(anchor)
                        if self.kv.has_quantized_full:
                            self.kv.commit_pending(1)
                    nxt = sample_token(logits[0, 0], sp, token_counts=tok_counts, generator=rng)
                    if tok_counts is not None:
                        tok_counts[nxt] = tok_counts.get(nxt, 0) + 1
                    generated.append(nxt)
                    anchor = nxt
                    stats["steps"] += 1
                    stats["total_tokens"] = len(generated)
                    stats["decode_s"] = time.perf_counter() - t_dec0
                    yield [nxt], stats
                    if nxt in self.eos_ids:
                        break
                    continue

                can_tree = (
                    self.use_tree
                    and self._is_muse
                    and self.drafter.block_size == 16
                    and (hasattr(self.target, "_verify_graph") or self.kv.has_quantized_full)
                    and (self.kv.seq_len + 16 <= self.kv.max_seq_len)
                )
                if can_tree:
                    pos0 = self.kv.seq_len
                    tree_ids = self.drafter.draft_tree(
                        anchor, embed_fn=embed_fn, lm_head_fn=lm_head_fn
                    )
                    preds, cat_h = self.target.verify_tree_graphed(tree_ids, self.kv)
                    # Build children map once on engine
                    if not hasattr(self, "_tree_children"):
                        ch: Dict[int, List[int]] = {i: [] for i in range(16)}
                        for idx, par in enumerate(TREE16_PARENTS):
                            if par >= 0:
                                ch[par].append(idx)
                        self._tree_children = ch
                    if sp.is_greedy:
                        cur = 0
                        accepted_nodes = [0]
                        acc_toks: List[int] = []
                        while True:
                            nxt_pred = preds[cur]
                            matched = None
                            for child in self._tree_children[cur]:
                                if tree_ids[child] == nxt_pred:
                                    matched = child
                                    break
                            if matched is None:
                                break
                            accepted_nodes.append(matched)
                            acc_toks.append(tree_ids[matched])
                            cur = matched
                        n_acc = len(acc_toks)
                        bonus_tok = preds[cur]
                    else:
                        accepted_nodes, acc_toks, bonus_tok = verify_tree_sampled(
                            self.target._verify_logits_out,
                            tree_ids,
                            self._tree_children,
                            sp,
                            token_counts=tok_counts,
                            generator=rng,
                        )
                        n_acc = len(acc_toks)
                    new_toks = acc_toks + [bonus_tok]
                    if tok_counts is not None:
                        for t in new_toks:
                            tok_counts[t] = tok_counts.get(t, 0) + 1
                    self.kv.compact_accepted(pos0, accepted_nodes)
                    self._cached_ids.extend(tree_ids[n] for n in accepted_nodes)
                    if cat_h is not None:
                        if accepted_nodes == list(range(len(accepted_nodes))):
                            self.drafter.ingest_target_features(cat_h[:, : len(accepted_nodes), :])
                        else:
                            idx_t = torch.tensor(accepted_nodes, device=dev, dtype=torch.long)
                            self.drafter.ingest_target_features(cat_h.index_select(1, idx_t))
                else:
                    draft_toks = self.drafter.draft_block(
                        anchor, embed_fn=embed_fn, lm_head_fn=lm_head_fn, use_selector=self.use_selector
                    )
                    block_ids = [anchor] + draft_toks
                    v_logits = None
                    if self._is_muse and hasattr(self.target, "_verify_graph") and (self.kv.seq_len + len(block_ids) <= self.kv.max_seq_len):
                        preds, cat_h = self.target.verify_step_graphed(block_ids, self.kv)
                        if not sp.is_greedy:
                            v_logits = getattr(self.target, "_verify_logits_out", None)
                    elif self.q4_runner is not None and (self.q4_runner.seq_len + len(block_ids) <= self.q4_runner.max_seq_len):
                        preds, cat_h = self.q4_runner.verify_step_graphed(block_ids, r_prev=r_prev)
                        if not sp.is_greedy:
                            v_logits = getattr(self.q4_runner, "_verify_logits_out", None)
                    else:
                        if not self._is_muse and cache is not None:
                            cache.activate_past_recording(recurrent_states_to_keep=len(block_ids))
                        block_t = torch.tensor([block_ids], device=dev, dtype=torch.long)
                        block_logits, cat_h = self._target_step(block_t, cache, capture_ids)
                        v_logits = block_logits[0]
                        preds = v_logits.argmax(dim=-1).tolist()

                    if sp.is_greedy or v_logits is None:
                        n_acc = 0
                        for k in range(len(draft_toks)):
                            if preds[k] == draft_toks[k]:
                                n_acc += 1
                            else:
                                break
                        bonus_tok = preds[n_acc]
                    else:
                        n_acc, bonus_tok = verify_block_sampled(
                            v_logits, draft_toks, sp, token_counts=tok_counts, generator=rng
                        )
                    new_toks = draft_toks[:n_acc] + [bonus_tok]
                    if tok_counts is not None:
                        for t in new_toks:
                            tok_counts[t] = tok_counts.get(t, 0) + 1

                    n_reject = len(draft_toks) - n_acc
                    if self.q4_runner is not None:
                        self.q4_runner.commit_accepted(block_ids[: n_acc + 1])
                        r_prev = n_acc + 1
                    elif not self._is_muse:
                        # Also shrinks recorded conv/recurrent/compressed states back to their working size.
                        cache.crop(-n_reject)
                    elif n_reject > 0:
                        cache.crop(-n_reject)
                    if self._is_muse:
                        self._cached_ids.extend(block_ids[: n_acc + 1])
                        if self.kv.has_quantized_full:
                            self.kv.commit_pending(n_acc + 1)
                    if cat_h is not None:
                        self.drafter.ingest_target_features(cat_h[:, : n_acc + 1, :])

                emitted = []
                hit_eos = False
                for tok in new_toks:
                    if len(generated) >= max_new_tokens:
                        break
                    generated.append(tok)
                    emitted.append(tok)
                    if tok in self.eos_ids:
                        hit_eos = True
                        break

                anchor = bonus_tok
                stats["steps"] += 1
                stats["accepted_drafts"] += n_acc
                stats["total_tokens"] = len(generated)
                stats["decode_s"] = time.perf_counter() - t_dec0
                yield emitted, stats
                if hit_eos:
                    break


def run_benchmark(engine: WaterEngine, max_new_tokens: int = 128):
    prompt = "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, with type hints."
    messages = [{"role": "user", "content": prompt}]
    try:
        text_in = engine.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        text_in = prompt
    prompt_ids = engine.tokenizer.encode(text_in, add_special_tokens=False)
    print(f"\n[bench] Prompt tokens={len(prompt_ids)}, max_new_tokens={max_new_tokens}", flush=True)

    # Warmup 16 tokens
    for _ in engine.generate_stream(prompt_ids, max_new_tokens=16):
        pass
    torch.cuda.synchronize()

    out_ids: List[int] = []
    last_stats = {}
    t0 = time.perf_counter()
    for toks, st in engine.generate_stream(prompt_ids, max_new_tokens=max_new_tokens):
        out_ids.extend(toks)
        last_stats = st
    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    dec_s = max(last_stats.get("decode_s", total_s), 1e-6)
    steps = max(last_stats.get("steps", 1), 1)
    tau = (len(out_ids) - 1) / steps if steps > 0 else 1.0
    tok_s = (len(out_ids) - 1) / dec_s
    step_ms = (dec_s * 1000.0) / steps

    print(f"\n=== LIVE BENCHMARK RESULT (RTX 3090, Water Trellis2D + DFlash-2) ===")
    print(f"  Prefill:        {last_stats.get('prefill_ms', 0):.1f} ms ({len(prompt_ids)} prompt tokens)")
    print(f"  Generated:      {len(out_ids)} tokens in {steps} verify steps ({dec_s:.3f} s)")
    print(f"  Mean accept tau:{tau:.2f} tokens/step (step latency = {step_ms:.2f} ms)")
    print(f"  LIVE SPEED:     {tok_s:.1f} tok/s")
    print(f"  Peak VRAM:      {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print("\n--- Generated Output ---")
    print(engine.tokenizer.decode(out_ids, skip_special_tokens=True))
