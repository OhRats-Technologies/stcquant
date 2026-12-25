"""GPU-accelerated sampling, exact speculative rejection verification, and streaming stop filters.

Greedy decoding (temperature <= 0 and no penalties) bypasses this module's
probability path entirely so CUDA-graphed argmax decode incurs zero overhead.
When top_k > 0 or min_p > 0, filtering and top_p sorting run strictly on the
small surviving candidate set instead of sorting the full 200K+ vocabulary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    seed: Optional[int] = None
    stop: Tuple[str, ...] = ()

    @property
    def has_penalties(self) -> bool:
        return (
            self.repetition_penalty != 1.0
            or self.frequency_penalty != 0.0
            or self.presence_penalty != 0.0
        )

    @property
    def is_greedy(self) -> bool:
        return self.temperature <= 0.0 and not self.has_penalties

    @classmethod
    def from_openai_body(cls, body: dict) -> "SamplingParams":
        raw_stop = body.get("stop")
        stops: List[str] = []
        if isinstance(raw_stop, str) and raw_stop:
            stops = [raw_stop]
        elif isinstance(raw_stop, (list, tuple)):
            stops = [s for s in raw_stop if isinstance(s, str) and s]

        def _f(key: str, default: float) -> float:
            v = body.get(key)
            return default if v is None else float(v)

        def _i(key: str, default: int) -> int:
            v = body.get(key)
            return default if v is None else int(v)

        seed_raw = body.get("seed")
        seed = None if seed_raw is None else int(seed_raw)
        return cls(
            temperature=max(0.0, _f("temperature", 1.0)),
            top_p=min(1.0, max(0.0, _f("top_p", 1.0))),
            top_k=max(0, _i("top_k", 0)),
            min_p=min(1.0, max(0.0, _f("min_p", 0.0))),
            repetition_penalty=max(0.01, _f("repetition_penalty", 1.0)),
            frequency_penalty=_f("frequency_penalty", 0.0),
            presence_penalty=_f("presence_penalty", 0.0),
            seed=seed,
            stop=tuple(stops),
        )


def make_generator(device: torch.device, seed: Optional[int]) -> Optional[torch.Generator]:
    if seed is None:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


@torch.no_grad()
def apply_penalties_inplace(
    logits_f32: torch.Tensor,
    token_counts: Optional[Dict[int, int]],
    params: SamplingParams,
) -> torch.Tensor:
    """Apply repetition, frequency, and presence penalties in-place on 1D FP32 logits."""
    if not token_counts or not params.has_penalties:
        return logits_f32
    dev = logits_f32.device
    ids = torch.tensor(list(token_counts.keys()), device=dev, dtype=torch.long)
    vals = logits_f32.index_select(0, ids)
    if params.repetition_penalty != 1.0:
        rp = params.repetition_penalty
        vals = torch.where(vals > 0.0, vals / rp, vals * rp)
    if params.frequency_penalty != 0.0 or params.presence_penalty != 0.0:
        cnts = torch.tensor(list(token_counts.values()), device=dev, dtype=torch.float32)
        if params.frequency_penalty != 0.0:
            vals = vals - params.frequency_penalty * cnts
        if params.presence_penalty != 0.0:
            vals = vals - params.presence_penalty
    logits_f32.index_copy_(0, ids, vals)
    return logits_f32


@torch.no_grad()
def _filter_sorted_candidates(
    vals: torch.Tensor,
    idx: torch.Tensor,
    params: SamplingParams,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply softmax, min_p, and top_p to already-sorted descending (vals, idx)."""
    probs = torch.softmax(vals, dim=-1)
    if params.min_p > 0.0:
        keep = probs >= (params.min_p * probs[0])
        probs = torch.where(keep, probs, torch.zeros_like(probs))
    if 0.0 < params.top_p < 1.0:
        cum_p = torch.cumsum(probs, dim=-1)
        remove = (cum_p - probs) >= params.top_p
        remove[0] = False
        probs = torch.where(remove, torch.zeros_like(probs), probs)
    p_sum = probs.sum()
    if float(p_sum.item()) <= 0.0:
        probs = torch.zeros_like(probs)
        probs[0] = 1.0
    else:
        probs.div_(p_sum)
    return probs, idx


@torch.no_grad()
def _logits_to_sparse_or_dense(
    logits_1d: torch.Tensor,
    params: SamplingParams,
    token_counts: Optional[Dict[int, int]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Return (probs, cand_ids). If cand_ids is not None, probs is sparse over cand_ids."""
    lf = logits_1d.float().clone() if (token_counts and params.has_penalties) else logits_1d.float()
    if token_counts and params.has_penalties:
        apply_penalties_inplace(lf, token_counts, params)

    if params.temperature <= 0.0:
        top1 = torch.argmax(lf).view(1)
        return torch.ones((1,), device=lf.device, dtype=torch.float32), top1

    lf = lf / params.temperature
    v_size = lf.shape[0]

    # Fast sparse path when top_k is active (avoids 200K-vocab softmax & sort!)
    if 0 < params.top_k < v_size:
        top_vals, top_idx = torch.topk(lf, k=params.top_k, largest=True, sorted=True)
        probs, idx = _filter_sorted_candidates(top_vals, top_idx, params)
        return probs, idx

    # Full-vocab softmax; if min_p > 0, prune to tiny surviving set before sorting for top_p
    probs = torch.softmax(lf, dim=-1)
    if params.min_p > 0.0:
        thresh = params.min_p * probs.max()
        cand_idx = torch.nonzero(probs >= thresh, as_tuple=False).squeeze(-1)
        if cand_idx.numel() == 0:
            top1 = torch.argmax(lf).view(1)
            return torch.ones((1,), device=lf.device, dtype=torch.float32), top1
        cand_p = probs.index_select(0, cand_idx)
        if 0.0 < params.top_p < 1.0 and cand_p.numel() > 1:
            sorted_p, order = torch.sort(cand_p, descending=True)
            cand_idx = cand_idx.index_select(0, order)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            remove = (cum_p - sorted_p) >= params.top_p
            remove[0] = False
            cand_p = torch.where(remove, torch.zeros_like(sorted_p), sorted_p)
        p_sum = cand_p.sum()
        if float(p_sum.item()) > 0.0:
            cand_p = cand_p / p_sum
        else:
            cand_p = torch.zeros_like(cand_p)
            cand_p[0] = 1.0
        return cand_p, cand_idx

    if 0.0 < params.top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        remove = (cum_p - sorted_p) >= params.top_p
        remove[0] = False
        sorted_p = torch.where(remove, torch.zeros_like(sorted_p), sorted_p)
        p_sum = sorted_p.sum()
        if float(p_sum.item()) > 0.0:
            sorted_p = sorted_p / p_sum
        else:
            sorted_p = torch.zeros_like(sorted_p)
            sorted_p[0] = 1.0
        return sorted_p, sorted_idx

    return probs, None


@torch.no_grad()
def logits_to_probs(
    logits_1d: torch.Tensor,
    params: SamplingParams,
    token_counts: Optional[Dict[int, int]] = None,
) -> torch.Tensor:
    """Convert 1D logits (V,) to a dense filtered FP32 probability distribution."""
    probs, cand_idx = _logits_to_sparse_or_dense(logits_1d, params, token_counts=token_counts)
    if cand_idx is None:
        return probs
    dense = torch.zeros((logits_1d.shape[0],), device=logits_1d.device, dtype=torch.float32)
    dense.scatter_(0, cand_idx, probs)
    return dense


@torch.no_grad()
def sample_token(
    logits_1d: torch.Tensor,
    params: SamplingParams,
    token_counts: Optional[Dict[int, int]] = None,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Sample a single token ID from 1D logits according to SamplingParams."""
    if params.is_greedy:
        return int(logits_1d.argmax().item())
    if params.temperature <= 0.0:
        lf = logits_1d.float().clone()
        apply_penalties_inplace(lf, token_counts, params)
        return int(lf.argmax().item())
    if params.top_p >= 1.0 and params.top_k <= 0 and not params.has_penalties:
        # Gumbel-max: argmax(logits / T - log E), E ~ Exp(1), has the softmax distribution without
        # normalizing it. min_p compares p with p_max, so it is a threshold on the logits.
        lf = logits_1d.float() / params.temperature
        noisy = lf - torch.empty_like(lf).exponential_(generator=generator).log_()
        if params.min_p > 0.0:
            noisy.masked_fill_(lf < lf.max() + math.log(params.min_p), float("-inf"))
        return int(noisy.argmax().item())
    probs, cand_idx = _logits_to_sparse_or_dense(logits_1d, params, token_counts=token_counts)
    pick = int(torch.multinomial(probs, 1, generator=generator).item())
    if cand_idx is not None:
        return int(cand_idx[pick].item())
    return pick


def _rand_u(device: torch.device, generator: Optional[torch.Generator]) -> float:
    return float(torch.rand((), device=device, generator=generator).item())


@torch.no_grad()
def verify_tree_sampled(
    logits: torch.Tensor,
    tree_ids: Sequence[int],
    children_map: Dict[int, List[int]],
    params: SamplingParams,
    token_counts: Optional[Dict[int, int]] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[List[int], List[int], int]:
    """Exact rejection-sampling verification over a speculative token tree.

    Preserves the exact target marginal distribution p for any temperature,
    top_k, top_p, min_p, and penalty settings. Uses sparse candidate lists
    whenever top_k or min_p is active to avoid full-vocabulary sorting.
    """
    dev = logits.device
    counts = dict(token_counts) if token_counts is not None else None
    cur = 0
    accepted_nodes = [0]
    acc_toks: List[int] = []

    while True:
        probs, cand_idx = _logits_to_sparse_or_dense(logits[cur], params, token_counts=counts)
        matched = None
        tested_tokens: set[int] = set()

        if cand_idx is not None and cand_idx.numel() <= 1024:
            # Tiny candidate list: bring once to CPU for zero extra GPU syncs in child loop!
            c_ids = cand_idx.tolist()
            c_probs = probs.tolist()
            id_to_pos = {tid: pos for pos, tid in enumerate(c_ids)}
            rem = 1.0
            for child in children_map.get(cur, ()):
                d_tok = int(tree_ids[child])
                if d_tok in tested_tokens:
                    continue
                tested_tokens.add(d_tok)
                pos = id_to_pos.get(d_tok)
                p_d = (c_probs[pos] / rem) if (pos is not None and rem > 1e-12) else 0.0
                if p_d >= 1.0 or (p_d > 0.0 and _rand_u(dev, generator) < p_d):
                    matched = child
                    break
                if pos is not None:
                    rem -= c_probs[pos]
                    c_probs[pos] = 0.0
                    if rem <= 1e-12:
                        break
            if matched is not None:
                tok = int(tree_ids[matched])
                accepted_nodes.append(matched)
                acc_toks.append(tok)
                if counts is not None:
                    counts[tok] = counts.get(tok, 0) + 1
                cur = matched
                continue
            if rem > 1e-12:
                p_t = torch.tensor(c_probs, device=dev, dtype=torch.float32)
                p_t.div_(p_t.sum())
                pick = int(torch.multinomial(p_t, 1, generator=generator).item())
                bonus_tok = int(c_ids[pick])
            else:
                bonus_tok = int(c_ids[0])
            return accepted_nodes, acc_toks, bonus_tok

        # Dense fallback (top_k=0, min_p=0)
        if cand_idx is not None:
            dense = torch.zeros((logits.shape[1],), device=dev, dtype=torch.float32)
            dense.scatter_(0, cand_idx, probs)
            probs = dense
        for child in children_map.get(cur, ()):
            d_tok = int(tree_ids[child])
            if d_tok in tested_tokens:
                continue
            tested_tokens.add(d_tok)
            p_d = float(probs[d_tok].item())
            if p_d >= 1.0 or (p_d > 0.0 and _rand_u(dev, generator) < p_d):
                matched = child
                break
            probs[d_tok] = 0.0
            rem = float(probs.sum().item())
            if rem <= 1e-12:
                break
            probs.div_(rem)

        if matched is not None:
            tok = int(tree_ids[matched])
            accepted_nodes.append(matched)
            acc_toks.append(tok)
            if counts is not None:
                counts[tok] = counts.get(tok, 0) + 1
            cur = matched
            continue

        rem = float(probs.sum().item())
        if rem > 1e-12:
            probs.div_(rem)
            bonus_tok = int(torch.multinomial(probs, 1, generator=generator).item())
        else:
            bonus_tok = int(logits[cur].argmax().item())
        return accepted_nodes, acc_toks, bonus_tok


@torch.no_grad()
def verify_block_sampled(
    logits: torch.Tensor,
    draft_toks: Sequence[int],
    params: SamplingParams,
    token_counts: Optional[Dict[int, int]] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[int, int]:
    """Exact rejection-sampling verification over a linear draft block."""
    dev = logits.device
    counts = dict(token_counts) if token_counts is not None else None
    n_acc = 0
    for k, d_tok in enumerate(draft_toks):
        d_tok = int(d_tok)
        probs, cand_idx = _logits_to_sparse_or_dense(logits[k], params, token_counts=counts)
        if cand_idx is not None and cand_idx.numel() <= 1024:
            c_ids = cand_idx.tolist()
            c_probs = probs.tolist()
            pos = c_ids.index(d_tok) if d_tok in c_ids else -1
            p_d = c_probs[pos] if pos >= 0 else 0.0
            if p_d >= 1.0 or (p_d > 0.0 and _rand_u(dev, generator) < p_d):
                n_acc += 1
                if counts is not None:
                    counts[d_tok] = counts.get(d_tok, 0) + 1
                continue
            if pos >= 0:
                c_probs[pos] = 0.0
            s_rem = sum(c_probs)
            if s_rem > 1e-12:
                p_t = torch.tensor(c_probs, device=dev, dtype=torch.float32)
                p_t.div_(s_rem)
                pick = int(torch.multinomial(p_t, 1, generator=generator).item())
                return n_acc, int(c_ids[pick])
            return n_acc, int(c_ids[0])

        if cand_idx is not None:
            dense = torch.zeros((logits.shape[1],), device=dev, dtype=torch.float32)
            dense.scatter_(0, cand_idx, probs)
            probs = dense
        p_d = float(probs[d_tok].item())
        if p_d >= 1.0 or (p_d > 0.0 and _rand_u(dev, generator) < p_d):
            n_acc += 1
            if counts is not None:
                counts[d_tok] = counts.get(d_tok, 0) + 1
        else:
            probs[d_tok] = 0.0
            rem = float(probs.sum().item())
            if rem > 1e-12:
                probs.div_(rem)
                bonus_tok = int(torch.multinomial(probs, 1, generator=generator).item())
            else:
                bonus_tok = int(logits[k].argmax().item())
            return n_acc, bonus_tok

    bonus_tok = sample_token(logits[len(draft_toks)], params, token_counts=counts, generator=generator)
    return n_acc, bonus_tok


class StopSequenceFilter:
    """Streaming holdback filter for OpenAI-compatible string stop sequences."""

    def __init__(self, stop_seqs: Sequence[str]):
        self.stops: Tuple[str, ...] = tuple(s for s in stop_seqs if s)
        self.max_len: int = max((len(s) for s in self.stops), default=0)
        self._buf: str = ""
        self.stopped: bool = False

    def feed(self, text: str) -> Tuple[str, bool]:
        """Feed newly decoded text. Returns (safe_to_emit, hit_stop)."""
        if self.stopped:
            return "", True
        if not self.stops:
            return text, False
        self._buf += text
        earliest = -1
        for s in self.stops:
            pos = self._buf.find(s)
            if pos >= 0 and (earliest < 0 or pos < earliest):
                earliest = pos
        if earliest >= 0:
            emit = self._buf[:earliest]
            self._buf = ""
            self.stopped = True
            return emit, True
        hold = self.max_len - 1
        if len(self._buf) <= hold:
            return "", False
        emit = self._buf[:-hold]
        self._buf = self._buf[-hold:]
        return emit, False

    def flush(self) -> str:
        if self.stopped:
            return ""
        emit = self._buf
        self._buf = ""
        return emit
