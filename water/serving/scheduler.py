"""Zero-config continuous-batching scheduler and Lean-optimal slot allocator for Water.

Design:
- B == 1 (or multimodal / non-Muse requests): bypasses batching and runs the exact
  CUDA-graphed DFlash-2 TREE16 path in `WaterEngine.generate_stream` (zero regression).
- B >= 2 (concurrent subagent bursts): automatically computes live VRAM headroom,
  prefills or reuses the shared system+tools prefix ONCE in `engine.kv`, forks
  lightweight `SlotKVCache` instances (0 extra VRAM for full-layer shared prefix),
  prefills only each request's private suffix, and amortizes all 208 Trellis2D weight
  GEMMs across all active requests in `MuseTextCausalLM.forward_batched_decode`.
- `allocate_slots_greedy` implements the global greedy max-heap proved optimal by
  `batched_slot_exchange_dominance` in `Water/Speculative/ThroughputWall.lean`.
"""

from __future__ import annotations

import heapq
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from water.serving.kv_cache import SLOT_RING_EXTRA, SlotKVCache
from water.serving.sampling import SamplingParams, make_generator, sample_token

if TYPE_CHECKING:
    from water.serving.media import ImageInputs


def allocate_slots_greedy(
    frontier_scores: Sequence[Sequence[float]],
    budget: int = 16,
    weights: Optional[Sequence[float]] = None,
) -> List[int]:
    """Allocate `budget` verification rows across `B` active requests via global max-heap.

    Each request `i` receives 1 mandatory root slot (`r_i >= 1`). Remaining `budget - B`
    slots are assigned to the highest `w_i * p_{i,k}` frontier scores across all requests,
    which is provably optimal at fixed step latency `T_step(budget)` by
    `Water.Speculative.ThroughputWall.batched_slot_exchange_dominance`.
    """
    B = len(frontier_scores)
    if B == 0:
        return []
    if budget <= B:
        return [1] * B

    alloc = [1] * B
    heap: List[Tuple[float, int, int]] = []
    for i, scores in enumerate(frontier_scores):
        w_i = 1.0 if weights is None else float(weights[i])
        if scores:
            heapq.heappush(heap, (-w_i * float(scores[0]), i, 0))

    rem = budget - B
    while rem > 0 and heap:
        neg_val, i, idx = heapq.heappop(heap)
        if neg_val >= 0.0:
            break
        alloc[i] += 1
        rem -= 1
        nxt = idx + 1
        if nxt < len(frontier_scores[i]):
            w_i = 1.0 if weights is None else float(weights[i])
            heapq.heappush(heap, (-w_i * float(frontier_scores[i][nxt]), i, nxt))
    return alloc


def _longest_common_prefix(seqs: Sequence[Sequence[int]], min_len: int = 64) -> List[int]:
    if not seqs:
        return []
    first = seqs[0]
    if len(seqs) == 1:
        return list(first[:-1]) if len(first) > min_len else []
    lim = min(len(s) for s in seqs) - 1
    if lim < min_len:
        return []
    n = 0
    while n < lim:
        tok = first[n]
        if all(s[n] == tok for s in seqs[1:]):
            n += 1
        else:
            break
    return list(first[:n]) if n >= min_len else []


def _estimate_slot_vram_bytes(engine) -> int:
    """Estimate VRAM per active SlotKVCache (sliding rings + initial private full suffix)."""
    kv = getattr(engine, "kv", None)
    if kv is None:
        return 128 * 1024 * 1024
    num_ring = sum(1 for r in kv.is_ring if r)
    num_full = len(kv.is_ring) - num_ring
    h_kv = getattr(engine.target, "num_kv_heads", 2)
    d = getattr(engine.target, "head_dim", 128)
    sw_cap = min(kv.max_seq_len, kv.sliding_window + SLOT_RING_EXTRA) if kv.sliding_window > 0 else kv.max_seq_len
    elem_b = 2  # BF16
    ring_b = num_ring * 2 * h_kv * sw_cap * d * elem_b
    priv_b = num_full * 2 * h_kv * 2048 * d * elem_b
    return max(32 * 1024 * 1024, ring_b + priv_b)


@dataclass
class _ScheduledRequest:
    prompt_ids: List[int]
    max_new_tokens: int
    sampling: SamplingParams
    images: Optional[ImageInputs] = None
    video_embeds: Optional[torch.Tensor] = None
    session_id: Optional[str] = None
    cancel_event: Optional[threading.Event] = None
    out_q: "queue.Queue[object]" = field(default_factory=queue.Queue)
    done: bool = False

    @property
    def is_text_only(self) -> bool:
        return self.images is None and self.video_embeds is None

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()


@dataclass
class _ActiveSlot:
    req: _ScheduledRequest
    slot: SlotKVCache
    next_tok: int
    gen_count: int
    steps: int
    t_decode_start: float
    prefill_ms: float
    prefix_cached_tokens: int
    rng: Optional[torch.Generator]
    tok_counts: Optional[Dict[int, int]]
    ids: List[int] = field(default_factory=list)  # tokens held in `slot`, 1:1 with slot.seq_len


_SENTINEL_DONE = object()


class WaterContinuousScheduler:
    """Single-GPU adaptive scheduler: B=1 CUDA-graphed TREE16, B>=2 continuous batching."""

    def __init__(
        self,
        engine,
        max_batch_cap: int = 16,
        coalesce_s: float = 0.005,
        queue_timeout_s: float = 600.0,
    ):
        self.engine = engine
        self.max_batch_cap = max(2, min(16, int(max_batch_cap)))
        self.coalesce_s = max(0.0, float(coalesce_s))
        self.queue_timeout_s = float(queue_timeout_s)

        # WATER_SESSION_SLOTS > 0: every text request runs in its own BF16 slot, and up to that many
        # finished slots are kept so the next turn of a conversation prefills only its new tokens.
        self.session_slots = max(0, int(os.environ.get("WATER_SESSION_SLOTS", "0")))
        self._idle: List[Tuple[List[int], SlotKVCache]] = []  # least recently used first
        # WATER_SERIAL=1: requests run one after another, so each one uses the CUDA graphs and the drafter.
        self.serial = os.environ.get("WATER_SERIAL", "0") == "1"

        self._cond = threading.Condition()
        self._pending: List[_ScheduledRequest] = []
        self._in_flight: int = 0
        self._stopped = False
        self._worker = threading.Thread(target=self._run_loop, name="water-scheduler", daemon=True)
        self._worker.start()

    @property
    def depth(self) -> int:
        with self._cond:
            return len(self._pending) + self._in_flight

    @property
    def is_alive(self) -> bool:
        return self._worker.is_alive()

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()

    def submit_stream(
        self,
        prompt_ids: List[int],
        max_new_tokens: int,
        sampling: SamplingParams,
        images: Optional[ImageInputs] = None,
        video_embeds: Optional[torch.Tensor] = None,
        session_id: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Tuple[List[int], dict]]:
        req = _ScheduledRequest(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            sampling=sampling,
            images=images,
            video_embeds=video_embeds,
            session_id=session_id,
            cancel_event=cancel_event,
        )
        with self._cond:
            self._pending.append(req)
            self._cond.notify_all()

        try:
            while True:
                item = req.out_q.get()
                if item is _SENTINEL_DONE:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            if cancel_event is not None:
                cancel_event.set()
            req.done = True

    def _compute_max_batch(self) -> int:
        """Dynamically size max concurrent slots from live free VRAM (zero user config)."""
        try:
            free_b, _total_b = torch.cuda.mem_get_info(self.engine.device)
        except Exception:
            return 4
        reserve_b = 384 * 1024 * 1024
        avail_b = max(0, int(free_b) - reserve_b)
        slot_b = _estimate_slot_vram_bytes(self.engine)
        return max(2, min(self.max_batch_cap, avail_b // slot_b))

    def _can_batch_req(self, req: _ScheduledRequest) -> bool:
        return bool(
            not self.serial
            and getattr(self.engine, "_is_muse", False)
            and req.is_text_only
            and getattr(self.engine, "kv", None) is not None
        )

    def _run_loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self._stopped:
                    self._cond.wait(timeout=0.5)
                if self._stopped:
                    return
                # Tiny coalesce window on wake-from-idle so simultaneous Promise.all
                # subagent fan-outs enter batched mode on step 0 without hurting B=1 TTFT.
                if len(self._pending) == 1 and self.coalesce_s > 0.0 and self._can_batch_req(self._pending[0]):
                    self._cond.wait(timeout=self.coalesce_s)

                # Prune already-cancelled requests
                live: List[_ScheduledRequest] = []
                for r in self._pending:
                    if r.is_cancelled:
                        r.out_q.put(_SENTINEL_DONE)
                    else:
                        live.append(r)
                self._pending = live
                if not self._pending:
                    continue

                # If only 1 request (or head request is multimodal / non-Muse), run exact B=1 fast path
                if (len(self._pending) == 1 and not self.session_slots) or not self._can_batch_req(self._pending[0]):
                    req = self._pending.pop(0)
                    self._in_flight = 1
                    run_single = True
                    batch_init: List[_ScheduledRequest] = []
                else:
                    max_b = self._compute_max_batch()
                    batch_init = []
                    rest: List[_ScheduledRequest] = []
                    for r in self._pending:
                        if len(batch_init) < max_b and self._can_batch_req(r):
                            batch_init.append(r)
                        else:
                            rest.append(r)
                    self._pending = rest
                    if len(batch_init) == 1 and not self.session_slots:
                        req = batch_init[0]
                        self._in_flight = 1
                        run_single = True
                    else:
                        req = None
                        self._in_flight = len(batch_init)
                        run_single = False

            if run_single and req is not None:
                self._execute_single(req)
            elif batch_init:
                self._execute_batch(batch_init)

            with self._cond:
                self._in_flight = 0

    def _execute_single(self, req: _ScheduledRequest) -> None:
        """Exact B=1 path: delegates to CUDA-graphed DFlash-2 TREE16 with zero overhead."""
        gen = None
        try:
            gen = self.engine.generate_stream(
                req.prompt_ids,
                max_new_tokens=req.max_new_tokens,
                sampling=req.sampling,
                images=req.images,
                video_embeds=req.video_embeds,
                session_id=req.session_id,
                cancel_event=req.cancel_event,
            )
            for chunk in gen:
                if req.is_cancelled:
                    break
                req.out_q.put(chunk)
        except Exception as exc:
            req.out_q.put(exc)
        finally:
            if gen is not None:
                try:
                    gen.close()
                except Exception:
                    pass
            self.engine.release_request_memory()
            req.out_q.put(_SENTINEL_DONE)

    def _take_idle_slot(self, prompt_ids: List[int]) -> Optional[SlotKVCache]:
        """Pop the idle slot with the longest reusable prefix of `prompt_ids`, cut back to that prefix."""
        best, best_len = -1, 63
        for i, (ids, slot) in enumerate(self._idle):
            lim = min(len(ids), len(prompt_ids) - 1)
            n = 0
            while n < lim and ids[n] == prompt_ids[n]:
                n += 1
            # Cutting drops `cut` tokens. The ring must still hold the window before them, and a slot that
            # shares only a system prompt belongs to another conversation: leave it unless most of it is kept.
            cut = len(ids) - n
            if n > best_len and cut < n and cut <= slot.sw_cap - slot.sliding_window:
                best, best_len = i, n
        if best < 0:
            return None
        _ids, slot = self._idle.pop(best)
        slot.seq_len = best_len
        return slot

    def _retire(self, act: "_ActiveSlot") -> None:
        """Keep a finished slot for the conversation's next turn, or free it."""
        if self.session_slots and len(act.ids) == act.slot.seq_len:
            self._idle.append((act.ids, act.slot))
            while len(self._idle) > self.session_slots:
                self._idle.pop(0)[1].release()
        else:
            act.slot.release()

    @torch.no_grad()
    def _init_slot(
        self,
        req: _ScheduledRequest,
        shared_ids: List[int],
        shared_prefix_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
        eos_ids: set,
        t_shared_ms: float,
    ) -> Optional[_ActiveSlot]:
        eng = self.engine
        dev = eng.device
        t0 = time.perf_counter()

        # Check if this request matches the active shared prefix in eng.kv
        s_len = len(shared_ids)
        matches_shared = (
            s_len >= 64
            and len(req.prompt_ids) > s_len
            and req.prompt_ids[:s_len] == shared_ids
        )
        use_shared = s_len if matches_shared else 0
        slot = self._take_idle_slot(req.prompt_ids) if self.session_slots else None
        if slot is not None:
            use_shared = slot.seq_len
        else:
            slot = SlotKVCache.fork_from_static(eng.kv, use_shared)

        suffix = req.prompt_ids[use_shared:]
        chunk_sz = getattr(eng, "_prefill_chunk", 2048)
        last_logits = None
        for s_pos in range(0, len(suffix), chunk_sz):
            if req.is_cancelled:
                slot.release()
                return None
            e_pos = min(len(suffix), s_pos + chunk_sz)
            inp_c = torch.tensor([suffix[s_pos:e_pos]], device=dev, dtype=torch.long)
            last_logits = eng.target.forward_slot_prefill(
                inp_c, slot, shared_prefix_cache=shared_prefix_cache if slot.shared_len > 0 else None
            )
            del inp_c

        sp = req.sampling
        rng = None if sp.is_greedy else make_generator(dev, sp.seed)
        tok_counts: Optional[Dict[int, int]] = None
        if sp.has_penalties:
            tok_counts = {}
            for tid in req.prompt_ids:
                tok_counts[tid] = tok_counts.get(tid, 0) + 1

        first_tok = sample_token(last_logits, sp, token_counts=tok_counts, generator=rng)
        if tok_counts is not None:
            tok_counts[first_tok] = tok_counts.get(first_tok, 0) + 1

        prefill_ms = t_shared_ms + (time.perf_counter() - t0) * 1000.0
        st = {
            "prefill_ms": round(prefill_ms, 1),
            "prefix_cached_tokens": use_shared,
            "decode_s": 0.0,
            "steps": 0,
            "batched": True,
        }
        req.out_q.put(([first_tok], st))

        act = _ActiveSlot(
            req=req,
            slot=slot,
            next_tok=first_tok,
            gen_count=1,
            steps=0,
            t_decode_start=time.perf_counter(),
            prefill_ms=prefill_ms,
            prefix_cached_tokens=use_shared,
            rng=rng,
            tok_counts=tok_counts,
            ids=list(req.prompt_ids),
        )
        if first_tok in eos_ids or req.max_new_tokens <= 1:
            self._retire(act)
            req.out_q.put(_SENTINEL_DONE)
            return None
        return act

    @torch.no_grad()
    def _execute_batch(self, batch_init: List[_ScheduledRequest]) -> None:
        """Continuous-batching multi-agent loop with shared-prefix KV reuse."""
        eng = self.engine
        dev = eng.device
        eos_ids = set(getattr(eng, "eos_ids", ()))
        active: List[_ActiveSlot] = []
        shared_prefix_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
        shared_ids: List[int] = []

        with eng._lock:
            try:
                t_sh0 = time.perf_counter()
                if not self.session_slots:
                    shared_ids = _longest_common_prefix([r.prompt_ids for r in batch_init], min_len=64)
                if shared_ids:
                    eff_len = eng.prepare_shared_prefix_locked(shared_ids)
                    shared_ids = shared_ids[:eff_len]
                    if eng.kv.has_quantized_full and eff_len > 0:
                        # Predecode quantized full-layer prefix once if it fits comfortably in VRAM
                        n_full = len(eng.kv.quant_layers)
                        h_kv = eng.target.num_kv_heads
                        d = eng.target.head_dim
                        need_b = n_full * 2 * h_kv * eff_len * d * 2
                        try:
                            free_b, _ = torch.cuda.mem_get_info(dev)
                        except Exception:
                            free_b = 0
                        if free_b > need_b + 512 * 1024 * 1024:
                            shared_prefix_cache = eng.kv.predecode_full_layers(eff_len)
                t_shared_ms = (time.perf_counter() - t_sh0) * 1000.0

                for r in batch_init:
                    if r.is_cancelled:
                        r.out_q.put(_SENTINEL_DONE)
                        continue
                    try:
                        act = self._init_slot(r, shared_ids, shared_prefix_cache, eos_ids, t_shared_ms)
                        if act is not None:
                            active.append(act)
                    except Exception as exc:
                        r.out_q.put(exc)
                        r.out_q.put(_SENTINEL_DONE)

                # Continuous batched decode loop
                while active:
                    # 1. Drop cancelled slots immediately
                    next_active: List[_ActiveSlot] = []
                    for act in active:
                        if act.req.is_cancelled:
                            self._retire(act)
                            act.req.out_q.put(_SENTINEL_DONE)
                        else:
                            next_active.append(act)
                    active = next_active
                    if not active:
                        break

                    # 2. Admit newly arrived text-only requests dynamically up to live VRAM cap
                    admit: List[_ScheduledRequest] = []
                    max_b = self._compute_max_batch()
                    if len(active) < max_b:
                        with self._cond:
                            if self._pending:
                                rest: List[_ScheduledRequest] = []
                                for r in self._pending:
                                    if r.is_cancelled:
                                        r.out_q.put(_SENTINEL_DONE)
                                    elif len(active) + len(admit) < max_b and self._can_batch_req(r):
                                        admit.append(r)
                                    else:
                                        rest.append(r)
                                self._pending = rest
                                self._in_flight = len(active) + len(admit)
                    for r in admit:
                        try:
                            act = self._init_slot(r, shared_ids, shared_prefix_cache, eos_ids, 0.0)
                            if act is not None:
                                active.append(act)
                        except Exception as exc:
                            r.out_q.put(exc)
                            r.out_q.put(_SENTINEL_DONE)
                    if not active:
                        break

                    # 3. Run ONE amortized forward_batched_decode step across all active slots
                    B_cur = len(active)
                    in_ids = torch.tensor([[a.next_tok for a in active]], device=dev, dtype=torch.long)
                    pos_ids = torch.tensor([[a.slot.seq_len for a in active]], device=dev, dtype=torch.long)
                    slots = [a.slot for a in active]
                    slot_lens = [1] * B_cur
                    logits_all = eng.target.forward_batched_decode(
                        in_ids, pos_ids, slots, slot_lens, shared_prefix_cache=shared_prefix_cache
                    )

                    # 4. Sample & stream one token per active slot
                    now = time.perf_counter()
                    survivors: List[_ActiveSlot] = []
                    for idx, act in enumerate(active):
                        act.ids.append(act.next_tok)
                        tok = sample_token(
                            logits_all[idx],
                            act.req.sampling,
                            token_counts=act.tok_counts,
                            generator=act.rng,
                        )
                        if act.tok_counts is not None:
                            act.tok_counts[tok] = act.tok_counts.get(tok, 0) + 1
                        act.next_tok = tok
                        act.gen_count += 1
                        act.steps += 1
                        st = {
                            "prefill_ms": round(act.prefill_ms, 1),
                            "prefix_cached_tokens": act.prefix_cached_tokens,
                            "decode_s": now - act.t_decode_start,
                            "steps": act.steps,
                            "batched": True,
                            "batch_size": B_cur,
                        }
                        act.req.out_q.put(([tok], st))

                        finished = (
                            tok in eos_ids
                            or act.gen_count >= act.req.max_new_tokens
                            or act.slot.seq_len + 1 >= eng.max_seq_len
                            or act.req.is_cancelled
                        )
                        if finished:
                            self._retire(act)
                            act.req.out_q.put(_SENTINEL_DONE)
                        else:
                            survivors.append(act)
                    active = survivors
                    with self._cond:
                        self._in_flight = len(active)
            finally:
                for act in active:
                    try:
                        act.slot.release()
                    except Exception:
                        pass
                    act.req.out_q.put(_SENTINEL_DONE)
                shared_prefix_cache = None
                eng.release_request_memory()
