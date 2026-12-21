"""Shared CUDA-Graph-safe decode primitives for first-party Water runners.

Provides composable, zero-duplication helpers for:
- Static single-token / position / GPU scalar buffers (`DecodeBuffers`)
- Side-stream warmup, CUDA Graph capture, replay, and timing (`CUDAGraphRunner`)
- Vertical `Trellis2DLinear` projection fusion (`fuse_vertical_group`)
- RoPE table precomputation and static/ring KV cache allocation
- Multi-step decode parity verification against an eager/HF reference
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from water.kv_math import RING_EXTRA
from water.trellis2d import Trellis2DLinear


class DecodeBuffers:
    """Static GPU buffers reused across CUDA Graph capture and replay."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.tok_buf = torch.zeros((1, 1), device=device, dtype=torch.long)
        self.pos_buf = torch.zeros((1,), device=device, dtype=torch.long)
        self.pos_buf_2d = torch.zeros((1, 1), device=device, dtype=torch.long)
        self.pos0_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self.q_pos_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self.tree_mask_u8 = torch.ones((1, 1), device=device, dtype=torch.uint8)

    def set_step(self, token_id: int, pos: int, q_pos: Optional[int] = None) -> None:
        """Update all static input scalars before replay (zero host-device sync)."""
        self.tok_buf.fill_(token_id)
        self.pos_buf.fill_(pos)
        self.pos_buf_2d.fill_(pos)
        self.pos0_i32.fill_(pos)
        self.q_pos_i32.fill_(pos if q_pos is None else q_pos)


class CUDAGraphRunner:
    """Warmup, capture, replay, and benchmark a single-token decode callable."""

    def __init__(
        self,
        device: torch.device,
        buffers: Optional[DecodeBuffers] = None,
    ) -> None:
        self.device = device
        self.buffers = buffers if buffers is not None else DecodeBuffers(device)
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._logits_buf: Optional[torch.Tensor] = None

    @property
    def is_captured(self) -> bool:
        return self._graph is not None

    def clear(self) -> None:
        self._graph = None
        self._logits_buf = None

    @torch.no_grad()
    def capture(
        self,
        step_fn: Callable[[], torch.Tensor],
        reset_fn: Callable[[], None],
        n_warmup: int = 3,
    ) -> None:
        """Warm up on a side stream, capture `step_fn`, and leave caches clean."""
        reset_fn()
        self.buffers.set_step(1, 0, q_pos=0)

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(n_warmup):
                _ = step_fn()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        reset_fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._logits_buf = step_fn()
        torch.cuda.synchronize(self.device)
        self._graph = graph
        reset_fn()

    @torch.no_grad()
    def replay(self, token_id: int, pos: int, q_pos: Optional[int] = None) -> torch.Tensor:
        """Replay the captured graph at `(token_id, pos)` and return static logits."""
        if self._graph is None or self._logits_buf is None:
            raise RuntimeError("CUDAGraphRunner.capture() must be called before replay()")
        self.buffers.set_step(token_id, pos, q_pos=q_pos)
        self._graph.replay()
        return self._logits_buf

    @torch.no_grad()
    def benchmark(
        self,
        reset_fn: Callable[[], None],
        n_steps: int = 128,
        warmup: int = 16,
        q_pos_eq_pos0: bool = True,
    ) -> Tuple[float, float]:
        """Return `(tok_per_sec, ms_per_tok)` for steady-state CUDA Graph replay."""
        if self._graph is None or self._logits_buf is None:
            raise RuntimeError("CUDAGraphRunner.capture() must be called before benchmark()")
        reset_fn()

        tok = 1
        for i in range(warmup):
            logits = self.replay(tok, i, q_pos=i if q_pos_eq_pos0 else 0)
            tok = int(logits[0, -1].argmax().item())
        torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        for i in range(warmup, warmup + n_steps):
            self.buffers.set_step(tok, i, q_pos=i if q_pos_eq_pos0 else 0)
            self._graph.replay()
        torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        return n_steps / dt, (dt / n_steps) * 1000.0


def fuse_vertical_group(
    parent: nn.Module,
    attr_names: Sequence[str],
    fused_attr: str,
    splits_attr: Optional[str] = None,
    delete_originals: bool = False,
) -> Optional[List[int]]:
    """Vertically fuse sibling mode-4 `Trellis2DLinear` modules sharing one input.

    Returns the output-width splits list on success, or `None` if already fused or
    if any member is missing or incompatible.
    """
    if hasattr(parent, fused_attr):
        return getattr(parent, splits_attr) if splits_attr else None
    if not all(hasattr(parent, name) for name in attr_names):
        return None
    mods = [getattr(parent, name) for name in attr_names]
    if not Trellis2DLinear.can_fuse_vertical(mods):
        return None
    setattr(parent, fused_attr, Trellis2DLinear.fuse_vertical(mods))
    splits = [m.N for m in mods]
    if splits_attr:
        setattr(parent, splits_attr, splits)
    if delete_originals:
        for name in attr_names:
            delattr(parent, name)
    return splits


def drop_fused_originals(
    parent: nn.Module,
    fused_attr: str,
    orig_attrs: Sequence[str],
) -> bool:
    """Delete original sibling linears once a fused replacement is active."""
    if not hasattr(parent, fused_attr):
        return False
    dropped = False
    for name in orig_attrs:
        if hasattr(parent, name):
            delattr(parent, name)
            dropped = True
    return dropped


def clear_fused_attrs(parent: nn.Module, attrs: Sequence[str]) -> None:
    """Remove temporary fused attributes (used on fallback paths)."""
    for name in attrs:
        if hasattr(parent, name):
            delattr(parent, name)


def precompute_rope_tables(
    inv_freq: torch.Tensor,
    max_seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    attention_scaling: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute `(max_seq_len, head_dim)` RoPE cos/sin tables in `dtype`."""
    inv_f = inv_freq.to(device=device, dtype=torch.float32)
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_f)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = (emb.cos() * attention_scaling).to(dtype).contiguous()
    sin = (emb.sin() * attention_scaling).to(dtype).contiguous()
    return cos, sin


def allocate_kv_caches(
    layer_types: Sequence[str],
    n_kv_heads: int,
    head_dim: int,
    max_seq_len: int,
    sliding_window: int,
    device: torch.device,
    dtype: torch.dtype,
    ring_extra: int = RING_EXTRA,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], List[bool]]:
    """Allocate static BF16/ring KV caches aligned with `layer_types`.

    Non-attention layers (e.g. `conv`, `linear_attention`) receive `None` slots.
    Sliding-window layers allocate a ring buffer of `min(max_seq_len, sw + ring_extra)`.
    """
    k_caches: List[Optional[torch.Tensor]] = []
    v_caches: List[Optional[torch.Tensor]] = []
    is_ring: List[bool] = []
    for lt in layer_types:
        if lt not in ("full_attention", "sliding_attention"):
            k_caches.append(None)
            v_caches.append(None)
            is_ring.append(False)
            continue
        ring = lt == "sliding_attention" and sliding_window > 0 and max_seq_len > sliding_window
        cap = min(max_seq_len, sliding_window + ring_extra) if ring else max_seq_len
        kc = torch.zeros((1, n_kv_heads, cap, head_dim), device=device, dtype=dtype)
        k_caches.append(kc)
        v_caches.append(torch.zeros_like(kc))
        is_ring.append(ring)
    return k_caches, v_caches, is_ring


@torch.no_grad()
def verify_decode_parity(
    ref_logits_fn: Callable[[torch.Tensor], torch.Tensor],
    step_fn: Callable[[int, int], torch.Tensor],
    reset_fn: Callable[[], None],
    token_ids: Sequence[int],
    min_cos: float = 0.9998,
) -> Dict[str, object]:
    """Compare sequential single-token decode against a full-sequence reference.

    Returns per-step and aggregate cosine similarity, max abs diff, and top-1 match.
    """
    ids_t = torch.tensor([list(token_ids)], dtype=torch.long)
    ref_all = ref_logits_fn(ids_t)[0].float()
    assert ref_all.shape[0] == len(token_ids), (ref_all.shape, len(token_ids))

    reset_fn()
    steps: List[Dict[str, object]] = []
    min_c = 1.0
    max_d = 0.0
    n_match = 0
    for pos, tok in enumerate(token_ids):
        got = step_fn(int(tok), pos)[0, -1].float()
        ref = ref_all[pos]
        assert got.shape == ref.shape, (got.shape, ref.shape)
        cos = float(F.cosine_similarity(ref.unsqueeze(0), got.unsqueeze(0)).item())
        mad = float((ref - got).abs().max().item())
        top1_ref = int(ref.argmax().item())
        top1_got = int(got.argmax().item())
        ok = top1_ref == top1_got
        if ok:
            n_match += 1
        min_c = min(min_c, cos)
        max_d = max(max_d, mad)
        steps.append(
            {
                "pos": pos,
                "token_id": int(tok),
                "cos": cos,
                "max_abs_diff": mad,
                "top1_ref": top1_ref,
                "top1_got": top1_got,
                "top1_match": ok,
            }
        )

    n = len(token_ids)
    passed = (min_c >= min_cos) and (n_match == n)
    return {
        "n_steps": n,
        "min_cos": min_c,
        "max_abs_diff": max_d,
        "top1_matches": n_match,
        "top1_total": n,
        "passed": passed,
        "steps": steps,
    }


__all__ = [
    "DecodeBuffers",
    "CUDAGraphRunner",
    "fuse_vertical_group",
    "drop_fused_originals",
    "clear_fused_attrs",
    "precompute_rope_tables",
    "allocate_kv_caches",
    "verify_decode_parity",
]
