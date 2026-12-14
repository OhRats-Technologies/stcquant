"""Qwen3 prefill and single-token decode, with no retained attention diagnostic tensors."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
from types import MethodType

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from stcquant import STCQuantTurboCodec
from stcquant.conformal import apply_transform
from stcquant.predictive_kv import PredictiveKernel, basis, coefficients
from stcquant.query_kv import _indices, _rotate


def materialize(kernel, anchors, records, weights):
    """Same packed bytes, explicit full-cache reconstruction for a latency control."""
    n = len(records)
    mask = records[:, 0].long() | (records[:, 1].long() << 8)
    data = records[:, 2:].reshape(n, -1, 35)
    base = kernel._decode(data[:, :16]).flatten(1, 2)
    count = data.shape[1] - 16
    corrections = data[:, 16:].reshape(-1, 35)
    # The row decoder takes groups of 16; pad only the final incomplete group.
    corr = kernel._decode(F.pad(corrections, (0, 0, 0, (-len(corrections)) % 16))).reshape(-1, 128)
    base.scatter_add_(
        1, _indices(mask, count)[..., None].expand(-1, -1, 128), corr[: n * count].view(n, count, 128)
    )
    suffix = apply_transform(base.view(n, 2, 8, 128))
    if weights is not None:
        suffix += (weights.float() @ anchors.flatten(1).float()).view_as(suffix)
    return torch.cat((anchors, suffix.bfloat16()))


class Trial:
    def __init__(self, kernel, mode, slots, protected):
        self.kernel, self.mode, self.slots, self.m = kernel, mode, slots, protected
        self.cache = []
        self.append = False
        self.previous = None
        self.ranks = []
        self.outputs = []
        self.unfused = False

    def packed(self, i, kv):
        m = self.m
        cross = i > 0 and self.mode != "direct"
        if not self.append:
            anchors = kv[:m].clone()
            current = kv[m:]
        else:
            anchors, records, coeff = self.cache[i]
            current = kv
        w = None
        if cross:
            fit = basis(self.cache[i - 1][0], anchors, self.mode == "adaptive")
            w = coefficients(fit, self.previous)
            if not self.append:
                self.ranks.append(fit[2])
        packet, decoded = self.kernel.encode(current, anchors, w, self.slots - int(cross))
        self.previous = decoded if self.mode != "direct" else None
        if self.append:
            records[-1:] = packet
            if cross:
                coeff[-1:] = w
            return None
        records = packet.new_empty((len(packet) + 1, packet.shape[1]))
        records[:-1] = packet
        coeff = None
        if cross:
            coeff = w.new_empty((len(w) + 1, m))
            coeff[:-1] = w
        self.cache.append((anchors, records, coeff))
        return torch.cat((anchors, decoded))

    def attention(self, module, hidden_states, position_embeddings, **kwargs):
        i = module.layer_idx
        n = hidden_states.shape[1]
        shape = (n, -1, 128)
        q = module.q_norm(module.q_proj(hidden_states).view(shape))
        k = module.k_norm(module.k_proj(hidden_states).view(shape))
        v = module.v_proj(hidden_states).view(shape)
        cos, sin = (a[0] for a in position_embeddings)
        q = _rotate(q, cos, sin)
        if self.append and i == 0:
            self.positions = tuple(torch.cat((a[:-1], b)) for a, b in zip(self.positions, (cos, sin)))
        if not self.append and i == 0:
            self.positions = tuple(torch.cat((a, a[:1])) for a in (cos, sin))
        if self.mode == "bf16":
            k = _rotate(k, cos, sin)
            if not self.append:
                cache = k.new_empty((n + 1, 2, 8, 128))
                cache[:-1, 0], cache[:-1, 1] = k, v
                self.cache.append((cache,))
            else:
                (cache,) = self.cache[i]
                cache[-1, 0], cache[-1, 1] = k[0], v[0]
                k, v = cache.unbind(1)
        else:
            reconstructed = self.packed(i, torch.stack([k, v], 1))
            if self.append and not self.unfused:
                out = self.kernel.attend(q[0], *self.cache[i], *self.positions)
                self.outputs.append(out)
                return module.o_proj(out.view(1, 1, -1)), None
            if self.append:
                reconstructed = materialize(self.kernel, *self.cache[i])
                cos, sin = self.positions
            k, v = reconstructed.unbind(1)
            k = _rotate(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            k.transpose(0, 1)[None],
            v.transpose(0, 1)[None],
            is_causal=not self.append,
            enable_gqa=True,
        )
        if self.append:
            self.outputs.append(out[0, :, 0])
        return module.o_proj(out.transpose(1, 2).reshape(1, n, -1)), None

    def size(self):
        return sum(x.untyped_storage().nbytes() for group in self.cache for x in group if x is not None)


def timed(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, (perf_counter() - start) * 1000, torch.cuda.max_memory_allocated()


def trial(model, ids, run, reference, compare):
    for layer in model.model.layers:
        layer.self_attn.forward = MethodType(run.attention, layer.self_attn)

    def prefill():
        hidden = model.model(ids[:, :-2], use_cache=False).last_hidden_state
        return hidden, model.lm_head(hidden[:, -1:])

    (hidden, logits), ms, peak = timed(prefill)
    # Chunk held-out scoring outside generation latency and peak measurements.
    losses = []
    for i in range(0, hidden.size(1) - 1, 128):
        chunk = hidden[0, i : min(i + 128, hidden.size(1) - 1)]
        losses.append(
            F.cross_entropy(model.lm_head(chunk).float(), ids[0, i + 1 : i + 1 + len(chunk)], reduction="sum")
        )
    losses.append(F.cross_entropy(logits[0].float(), ids[0, -2:-1]))
    del hidden, chunk, logits
    run.previous = None
    run.append = True
    pos = ids.new_tensor([[ids.shape[1] - 2]])

    def step():
        return model(ids[:, -2:-1], position_ids=pos, use_cache=False).logits

    last, latency, step_peak = timed(step)
    losses.append(F.cross_entropy(last[0].float(), ids[0, -1:]))
    nll = float(torch.stack(losses).sum()) / (ids.shape[1] - 1)
    out = torch.stack(run.outputs).float()
    if reference is None:
        reference = out
    stats = dict(
        cache_bytes=run.size(),
        prefill_ms=ms,
        append_ms=latency,
        prefill_peak=peak,
        append_peak=step_peak,
        nll=nll,
        ppl=math.exp(nll),
        last_attention_nmse=float((out - reference).square().sum() / reference.square().sum()),
        ranks=[int(r) for r in run.ranks],
    )
    if compare:
        run.outputs.clear()
        run.previous = None
        run.unfused = True
        explicit, slow, slow_peak = timed(step)
        stats.update(
            materialized_ms=slow,
            materialized_peak=slow_peak,
            materialized_top1_match=bool(explicit.argmax() == last.argmax()),
        )
    run.cache.clear()
    run.outputs.clear()
    run.previous = None
    return stats, reference


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--offsets", type=int, nargs="+", required=True)
    p.add_argument("--protected", type=int, required=True)
    p.add_argument("--slots", type=int, nargs="+", required=True)
    a = p.parse_args()
    assert 2 <= a.protected <= 17 and a.tokens > a.protected + 1 and all(2 <= s <= 16 for s in a.slots)
    assert all(j - i > a.tokens for i, j in zip([0] + a.offsets, a.offsets))
    name = "Qwen/Qwen3-4B-Instruct-2507"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    text = "\n".join(pq.read_table(a.parquet, columns=["text"])["text"].to_pylist())
    tokens = tok.encode(text, add_special_tokens=False)
    model = (
        AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
    )
    kernel = PredictiveKernel(STCQuantTurboCodec(D=128, nu=4, device="cuda"))
    report = dict(
        model=name,
        device=torch.cuda.get_device_name(),
        tokens=a.tokens,
        offsets=a.offsets,
        protected=a.protected,
        slots=a.slots,
        source=a.parquet.name,
        results={},
        summary={},
    )
    modes = [("bf16", 0)] + [(method, s) for s in a.slots for method in ("direct", "full", "adaptive")]
    for index, t in enumerate([0] + a.offsets):
        ids = torch.tensor([tokens[t : t + a.tokens + 1]], device="cuda")
        assert ids.shape[1] == a.tokens + 1
        ref = None
        for mode, s in modes:
            stats, ref = trial(model, ids, Trial(kernel, mode, s, a.protected), ref, mode == "adaptive")
            if index:
                label = f"{mode}_{s}"
                report["results"].setdefault(label, []).append(stats)
                print(t, label, round(stats["ppl"], 4), round(stats["append_ms"], 2), flush=True)
    for label, rows in report["results"].items():
        ranks = [r for x in rows for r in x["ranks"]]
        summary = dict(
            ppl=math.exp(sum(x["nll"] for x in rows) / len(rows)),
            bpe=rows[0]["cache_bytes"] * 8 / (36 * 2048 * a.tokens),
            rank_mean=sum(ranks) / len(ranks) if ranks else None,
        )
        for k in (
            "prefill_ms",
            "append_ms",
            "materialized_ms",
            "last_attention_nmse",
            "cache_bytes",
            "append_peak",
            "prefill_peak",
            "materialized_peak",
        ):
            if k in rows[0]:
                summary[k] = (max if "peak" in k else median)(x[k] for x in rows)
        report["summary"][label] = summary
        print(label, summary, flush=True)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
