"""Pure-stdlib KV memory, auto-context, and optimal attention/KV plan math.

Shared as a single source of truth by water.serving (runtime) and water_server (pre-load UI estimator).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SINK = 128
WINDOW = 256
BLOCK_B = 16
RING_CAP = WINDOW + 2 * BLOCK_B
RING_EXTRA = 2048
HEADROOM_BYTES = int(1.5 * (1024 ** 3))
HEADROOM_GB = HEADROOM_BYTES / (1024.0 ** 3)
RUNTIME_OVERHEAD_GB = 1.2
AUTO_PREFERRED_BF16_MIN_CTX = 32768


def stage_plan(rate_bits: int) -> list[int]:
    if rate_bits <= 0:
        return []
    return [2] * (rate_bits // 2) + ([1] if rate_bits % 2 else [])


def side_block_bytes(rate_bits: int, H: int, D: int) -> int:
    """Exact persistent packed bytes for one 16-token block of one side (K or V)."""
    if rate_bits <= 0:
        return 0
    stages = len(stage_plan(rate_bits))
    rows = H * BLOCK_B
    code = rows * D * rate_bits // 8
    scales = stages * rows * 2
    meta = H * 2 + H * (D // 2)  # BF16 m per head + packed 4-bit u per D
    return code + scales + meta


def quant_full_layer_bytes(max_seq_len: int, H: int, D: int, rate_k: int, rate_v: int) -> int:
    max_blocks = max(0, (max_seq_len - SINK) // BLOCK_B)
    per_block = side_block_bytes(rate_k, H, D) + side_block_bytes(rate_v, H, D)
    fixed = 4 * H * D * (SINK + RING_CAP)  # BF16 sink + recent-window ring, K and V
    return max_blocks * per_block + fixed


def static_kv_bytes(
    max_seq_len: int,
    H: int,
    D: int,
    layer_types: list[str],
    sliding_window: int,
    ring_extra: int = RING_EXTRA,
    quant_bits_k: int = 0,
    quant_bits_v: int = 0,
) -> int:
    if max_seq_len <= 0:
        return 0
    n_slide = sum(1 for t in layer_types if t == "sliding_attention")
    n_linear = sum(1 for t in layer_types if t in ("linear_attention", "gdn"))
    n_full = max(0, len(layer_types) - n_slide - n_linear)
    per_token = 4 * H * D  # K+V BF16 per token per layer
    if n_slide and sliding_window > 0 and max_seq_len > sliding_window:
        ring_cap = min(max_seq_len, sliding_window + max(16, int(ring_extra)))
        ring_bytes = n_slide * ring_cap * per_token
    else:
        ring_bytes = n_slide * max_seq_len * per_token
    if quant_bits_k > 0 and quant_bits_v > 0 and n_full > 0:
        full_bytes = n_full * quant_full_layer_bytes(max_seq_len, H, D, quant_bits_k, quant_bits_v)
    else:
        full_bytes = n_full * max_seq_len * per_token
    return int(ring_bytes + full_bytes)


def max_context_for_budget(
    model_max_positions: int,
    kv_budget_bytes: int,
    H: int,
    D: int,
    layer_types: list[str],
    sliding_window: int,
    quant_bits_k: int = 0,
    quant_bits_v: int = 0,
    ring_extra: int = RING_EXTRA,
    align: int = BLOCK_B,
    power_of_two: bool = False,
) -> tuple[int, int]:
    """Largest context <= model max whose static KV fits kv_budget_bytes. Returns (tokens, bytes)."""
    cap = max(1, int(model_max_positions))
    if kv_budget_bytes <= 0:
        return 0, 0
    if power_of_two:
        cand = 1 << (cap.bit_length() - 1)
        while cand >= 1:
            need = static_kv_bytes(cand, H, D, layer_types, sliding_window, ring_extra, quant_bits_k, quant_bits_v)
            if need <= kv_budget_bytes:
                return int(cand), int(need)
            cand >>= 1
        return 0, 0
    full_need = static_kv_bytes(cap, H, D, layer_types, sliding_window, ring_extra, quant_bits_k, quant_bits_v)
    if full_need <= kv_budget_bytes:
        best_tokens, best_bytes = cap, full_need
    else:
        best_tokens, best_bytes = 0, 0
        lo, hi = 1, cap
        while lo <= hi:
            mid = (lo + hi) // 2
            need = static_kv_bytes(mid, H, D, layer_types, sliding_window, ring_extra, quant_bits_k, quant_bits_v)
            if need <= kv_budget_bytes:
                best_tokens, best_bytes = mid, need
                lo = mid + 1
            else:
                hi = mid - 1
    if align > 1 and best_tokens > 0:
        best_tokens = (best_tokens // align) * align
        if best_tokens <= 0:
            return 0, 0
        best_bytes = static_kv_bytes(best_tokens, H, D, layer_types, sliding_window, ring_extra, quant_bits_k, quant_bits_v)
    return int(best_tokens), int(best_bytes)


def read_model_kv_spec(model_dir: str) -> Dict[str, Any]:
    """Read model KV architecture parameters from config.json or Mistral params.json (zero torch dependency)."""
    cfg_p = Path(model_dir) / "config.json"
    params_p = Path(model_dir) / "params.json"
    if not cfg_p.is_file() and params_p.is_file():
        p = json.loads(params_p.read_text(encoding="utf-8"))
        num_layers = int(p.get("n_layers") or 32)
        num_kv_heads = int(p.get("n_kv_heads") or p.get("n_heads") or 1)
        head_dim = int(p.get("head_dim") or 256)
        max_pos = int(p.get("max_position_embeddings") or 131072)
        pat = str(p.get("hybrid_layer_pattern") or "")
        dsa_sharing = str((p.get("dsa") or {}).get("sharing") or "")
        if dsa_sharing:
            n_full = sum(1 for tok in dsa_sharing.split(",") if tok.strip() == "full")
        elif pat:
            n_full = pat.count("*")
        else:
            n_full = num_layers
        n_full = max(1, min(num_layers, n_full))
        layer_types = ["full_attention"] * n_full + ["linear_attention"] * (num_layers - n_full)
        return {
            "model_type": "nemochonk_mistral",
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "sliding_window": 0,
            "layer_types": layer_types,
            "max_position_embeddings": max_pos,
            "supports_quant_kv": False,
        }
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) and (
        "num_hidden_layers" in cfg["text_config"] or "hidden_size" in cfg["text_config"]
    ) else cfg
    model_type = str(cfg.get("model_type", tc.get("model_type", "unknown")))
    num_layers = int(tc.get("num_hidden_layers") or tc.get("n_layer") or tc.get("num_layers") or 32)
    num_attn_heads = int(tc.get("num_attention_heads") or tc.get("n_head") or 0)
    hidden_size = int(tc.get("hidden_size") or tc.get("n_embd") or tc.get("d_model") or 0)
    num_kv_heads = int(
        tc.get("num_key_value_heads")
        or tc.get("num_kv_heads")
        or tc.get("n_head_kv")
        or num_attn_heads
        or 2
    )
    derived_head_dim = (hidden_size // num_attn_heads) if (hidden_size > 0 and num_attn_heads > 0) else 128
    head_dim = int(tc.get("head_dim") or tc.get("kv_head_dim") or derived_head_dim)
    sliding_window = int(tc.get("sliding_window") or 0)
    max_pos = int(
        tc.get("max_position_embeddings")
        or cfg.get("max_position_embeddings")
        or tc.get("max_seq_len")
        or tc.get("n_positions")
        or tc.get("seq_length")
        or 131072
    )

    raw_types = tc.get("layer_types")
    if isinstance(raw_types, list) and len(raw_types) >= num_layers:
        layer_types = [str(t) for t in raw_types[:num_layers]]
    else:
        default_t = "sliding_attention" if sliding_window > 0 else "full_attention"
        layer_types = [default_t] * num_layers

    n_slide = sum(1 for t in layer_types if t == "sliding_attention")
    n_linear = sum(1 for t in layer_types if t in ("linear_attention", "gdn"))
    n_full = max(0, len(layer_types) - n_slide - n_linear)
    supports_quant_kv = (n_full > 0) and (head_dim % 2 == 0)
    return {
        "model_type": model_type,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "sliding_window": sliding_window,
        "layer_types": layer_types,
        "max_position_embeddings": max_pos,
        "supports_quant_kv": supports_quant_kv,
    }


def _describe_kv_plan(model_type: str, layer_types: List[str], kv_bits_k: int, kv_bits_v: int) -> Tuple[str, str]:
    n_slide = sum(1 for t in layer_types if t == "sliding_attention")
    n_lin = sum(1 for t in layer_types if t in ("linear_attention", "gdn"))
    n_full = max(0, len(layer_types) - n_slide - n_lin)
    if kv_bits_k > 0 and kv_bits_v > 0:
        return f"water_k{kv_bits_k}v{kv_bits_v}", f"Water K{kv_bits_k}V{kv_bits_v} Packed ({n_full} full + {n_slide} ring) + CUDA Graph"
    if n_lin > 0:
        return "bf16", f"BF16 Hybrid GDN ({n_lin} recurrent + {n_full} full) + CUDA Graph"
    if n_slide > 0:
        return "bf16", f"BF16 Ring + Full ({n_slide} ring + {n_full} full) + CUDA Graph"
    return "bf16", f"BF16 Full ({n_full} layers) + CUDA Graph"


def choose_optimal_kv_plan(
    model_max_positions: int,
    kv_budget_bytes: int,
    H: int,
    D: int,
    layer_types: List[str],
    sliding_window: int,
    model_type: str = "unknown",
    requested_ctx: int = 0,
    kv_bits_k: int = -1,
    kv_bits_v: int = -1,
    ring_extra: int = RING_EXTRA,
    supports_quant_kv: Optional[bool] = None,
) -> Dict[str, Any]:
    """Automatically select the optimal (context, KV precision, CUDA graph) configuration.

    Policy:
    - Prefer BF16 static KV + CUDA Graphs whenever the target context fits VRAM headroom.
    - Automatically engage Water K4V2 packed bit-plane KV when BF16 cannot fit the requested
      context (or when auto-mode BF16 cannot reach 32K tokens on a smaller GPU).
    """
    n_slide = sum(1 for t in layer_types if t == "sliding_attention")
    n_lin = sum(1 for t in layer_types if t in ("linear_attention", "gdn"))
    n_full = max(0, len(layer_types) - n_slide - n_lin)
    supports_quant = (
        bool(supports_quant_kv)
        if supports_quant_kv is not None
        else ((n_full > 0) and (D % 2 == 0))
    )
    auto_quant = (kv_bits_k < 0 or kv_bits_v < 0)
    explicit_quant = (kv_bits_k > 0 and kv_bits_v > 0 and supports_quant)
    auto_cap = max(1, int(model_max_positions))

    # 1. Explicit requested context length
    if requested_ctx > 0:
        ctx = min(int(requested_ctx), int(model_max_positions))
        if explicit_quant:
            need = static_kv_bytes(ctx, H, D, layer_types, sliding_window, ring_extra, kv_bits_k, kv_bits_v)
            mode, label = _describe_kv_plan(model_type, layer_types, kv_bits_k, kv_bits_v)
            return {
                "context": ctx,
                "kv_bytes": need,
                "kv_bits_k": kv_bits_k,
                "kv_bits_v": kv_bits_v,
                "kv_mode": mode,
                "kv_label": label,
                "cuda_graph": True,
                "fits": need <= kv_budget_bytes,
                "reason": "Explicit Water packed KV requested.",
            }

        bf16_need = static_kv_bytes(ctx, H, D, layer_types, sliding_window, ring_extra, 0, 0)
        if bf16_need <= kv_budget_bytes or not (auto_quant and supports_quant):
            mode, label = _describe_kv_plan(model_type, layer_types, 0, 0)
            return {
                "context": ctx,
                "kv_bytes": bf16_need,
                "kv_bits_k": 0,
                "kv_bits_v": 0,
                "kv_mode": mode,
                "kv_label": label,
                "cuda_graph": True,
                "fits": bf16_need <= kv_budget_bytes,
                "reason": (
                    f"{ctx:,} tokens fit in BF16 with CUDA Graphs enabled."
                    if bf16_need <= kv_budget_bytes
                    else f"{ctx:,} tokens exceed available VRAM budget."
                ),
            }

        q_need = static_kv_bytes(ctx, H, D, layer_types, sliding_window, ring_extra, 4, 2)
        mode, label = _describe_kv_plan(model_type, layer_types, 4, 2)
        return {
            "context": ctx,
            "kv_bytes": q_need,
            "kv_bits_k": 4,
            "kv_bits_v": 2,
            "kv_mode": mode,
            "kv_label": label,
            "cuda_graph": True,
            "fits": q_need <= kv_budget_bytes,
            "reason": (
                f"Auto-selected Water K4V2 packed KV to fit {ctx:,} tokens in VRAM."
                if q_need <= kv_budget_bytes
                else f"Even Water K4V2 needs {q_need/(1024**3):.2f} GiB at {ctx:,} tokens."
            ),
        }

    # 2. Auto context length (requested_ctx == 0)
    if explicit_quant:
        q_ctx, q_bytes = max_context_for_budget(
            auto_cap, kv_budget_bytes, H, D, layer_types, sliding_window, kv_bits_k, kv_bits_v, ring_extra, power_of_two=True
        )
        mode, label = _describe_kv_plan(model_type, layer_types, kv_bits_k, kv_bits_v)
        return {
            "context": q_ctx,
            "kv_bytes": q_bytes,
            "kv_bits_k": kv_bits_k,
            "kv_bits_v": kv_bits_v,
            "kv_mode": mode,
            "kv_label": label,
            "cuda_graph": True,
            "fits": q_ctx > 0,
            "reason": f"Explicit Water K{kv_bits_k}V{kv_bits_v} packed KV.",
        }

    bf16_ctx, bf16_bytes = max_context_for_budget(
        auto_cap, kv_budget_bytes, H, D, layer_types, sliding_window, 0, 0, ring_extra, power_of_two=True
    )
    if bf16_ctx >= min(auto_cap, AUTO_PREFERRED_BF16_MIN_CTX) or not (auto_quant and supports_quant):
        mode, label = _describe_kv_plan(model_type, layer_types, 0, 0)
        return {
            "context": bf16_ctx,
            "kv_bytes": bf16_bytes,
            "kv_bits_k": 0,
            "kv_bits_v": 0,
            "kv_mode": mode,
            "kv_label": label,
            "cuda_graph": True,
            "fits": bf16_ctx > 0,
            "reason": (
                f"{bf16_ctx:,} tokens fit in BF16 ({bf16_bytes/(1024**3):.2f} GiB KV) with CUDA Graphs."
                if bf16_ctx > 0
                else "Insufficient VRAM headroom for static KV cache."
            ),
        }

    # BF16 couldn't reach 32K on a VRAM-tight GPU -> check if Water K4V2 unlocks larger context
    q_ctx, q_bytes = max_context_for_budget(
        auto_cap, kv_budget_bytes, H, D, layer_types, sliding_window, 4, 2, ring_extra, power_of_two=True
    )
    if q_ctx > bf16_ctx:
        mode, label = _describe_kv_plan(model_type, layer_types, 4, 2)
        return {
            "context": q_ctx,
            "kv_bytes": q_bytes,
            "kv_bits_k": 4,
            "kv_bits_v": 2,
            "kv_mode": mode,
            "kv_label": label,
            "cuda_graph": True,
            "fits": q_ctx > 0,
            "reason": f"Auto-selected Water K4V2 packed KV to extend context from {bf16_ctx:,} to {q_ctx:,} tokens.",
        }

    mode, label = _describe_kv_plan(model_type, layer_types, 0, 0)
    return {
        "context": bf16_ctx,
        "kv_bytes": bf16_bytes,
        "kv_bits_k": 0,
        "kv_bits_v": 0,
        "kv_mode": mode,
        "kv_label": label,
        "cuda_graph": True,
        "fits": bf16_ctx > 0,
        "reason": f"Best fit: {bf16_ctx:,} tokens in BF16.",
    }


def _dir_weights_gb(path: Optional[str]) -> float:
    if not path or not os.path.isdir(path):
        return 0.0
    total = 0
    try:
        for entry in Path(path).iterdir():
            if entry.is_file() and entry.suffix == ".safetensors":
                total += entry.stat().st_size
    except OSError:
        pass
    return total / (1024.0 ** 3)


def estimate_model_load(
    model_dir: str,
    drafter_dir: Optional[str],
    vram_total_gb: float,
    vram_used_gb: float,
    requested_ctx: int = 0,
    ignore_current_used: bool = False,
) -> Dict[str, Any]:
    """Pre-load VRAM & optimal KV plan estimator for the web UI."""
    spec = read_model_kv_spec(model_dir)
    model_gb = _dir_weights_gb(model_dir)
    drafter_gb = _dir_weights_gb(drafter_dir)
    # Runtime overhead: CUDA context + PyTorch caching allocator + fused buffers (~1.2 GiB)
    runtime_overhead_gb = RUNTIME_OVERHEAD_GB
    weights_gb = model_gb + drafter_gb + runtime_overhead_gb

    base_free_gb = max(0.0, vram_total_gb - min(vram_used_gb, 2.0)) if ignore_current_used else max(0.0, vram_total_gb - vram_used_gb)
    headroom_gb = HEADROOM_GB
    kv_budget_gb = max(0.0, base_free_gb - weights_gb - headroom_gb)
    kv_budget_bytes = int(kv_budget_gb * (1024 ** 3))

    plan = choose_optimal_kv_plan(
        model_max_positions=spec["max_position_embeddings"],
        kv_budget_bytes=kv_budget_bytes,
        H=spec["num_kv_heads"],
        D=spec["head_dim"],
        layer_types=spec["layer_types"],
        sliding_window=spec["sliding_window"],
        model_type=spec["model_type"],
        requested_ctx=requested_ctx,
        kv_bits_k=-1,
        kv_bits_v=-1,
    )

    kv_gb = plan["kv_bytes"] / (1024.0 ** 3)
    total_gb = weights_gb + kv_gb
    margin_gb = base_free_gb - total_gb
    if not plan["fits"] or total_gb > base_free_gb:
        fits = "exceeds"
    elif margin_gb < 2.0:
        fits = "tight"
    else:
        fits = "fits"

    native_max = int(spec["max_position_embeddings"])
    bf16_max_ctx, _ = max_context_for_budget(
        native_max, kv_budget_bytes, spec["num_kv_heads"], spec["head_dim"],
        spec["layer_types"], spec["sliding_window"], 0, 0,
    )
    if spec["supports_quant_kv"]:
        q_max_ctx, _ = max_context_for_budget(
            native_max, kv_budget_bytes, spec["num_kv_heads"], spec["head_dim"],
            spec["layer_types"], spec["sliding_window"], 4, 2,
        )
        max_fittable = max(bf16_max_ctx, q_max_ctx)
    else:
        max_fittable = bf16_max_ctx

    return {
        "model_type": spec["model_type"],
        "weights_gb": round(model_gb + drafter_gb, 2),
        "runtime_gb": round(runtime_overhead_gb, 2),
        "kv_gb": round(kv_gb, 2),
        "total_gb": round(total_gb, 2),
        "vram_total_gb": round(vram_total_gb, 2),
        "vram_free_gb": round(base_free_gb, 2),
        "max_context": native_max,
        "native_max_context": native_max,
        "max_fittable_context": int(max_fittable),
        "chosen_context": int(plan["context"]),
        "kv_mode": plan["kv_mode"],
        "kv_label": plan["kv_label"],
        "cuda_graph": bool(plan["cuda_graph"]),
        "fits": fits,
        "reason": plan["reason"],
    }
