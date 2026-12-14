"""Qwen3 batch-one causal KV prefill and cold packed-cache next-token latency."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import MethodType

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from stcquant.cross_layer import MODES, append_token, encode_layer, decode_layer
from stcquant import EnumerativeBallCodec
from stcquant.exact_ball import _ball_dp


class Run:
    def __init__(self, mode, codec, packet_bytes):
        self.mode = mode
        self.codec = codec
        self.packet_bytes = packet_bytes
        self.cache = []
        self.previous = None
        self.outputs = []
        self.incremental = False

    def attention(self, module, hidden_states, position_embeddings, **kwargs):
        shape = (1, hidden_states.shape[1], -1, module.head_dim)
        q = module.q_norm(module.q_proj(hidden_states).view(shape)).transpose(1, 2)
        k = module.k_norm(module.k_proj(hidden_states).view(shape))
        v = module.v_proj(hidden_states).view(shape)
        kv = torch.stack([k[0], v[0]], dim=1)
        i = module.layer_idx
        if hasattr(self, "packed_kv"):
            kv = self.packed_kv(i, kv, q[0].transpose(0, 1), position_embeddings)
        elif self.mode == "bf16":
            if self.incremental:
                kv = torch.cat([self.cache[i], kv])
                self.cache[i] = kv
            else:
                self.cache.append(kv)
        else:
            if self.incremental:
                decoded, self.cache[i] = append_token(
                    self.cache[i], kv.cpu(), self.previous, packet_bytes=self.packet_bytes
                )
            else:
                decoded, stream = encode_layer(
                    kv.cpu(), self.previous, self.codec, mode=self.mode, packet_bytes=self.packet_bytes
                )
                self.cache.append(stream)
            self.previous = decoded if self.mode == "cross" else None
            kv = decoded.to(hidden_states.device)
        key, value = kv.permute(1, 2, 0, 3).unbind()
        cos, sin = position_embeddings
        if self.incremental:
            # Rotate the new query at its actual absolute position; apply the
            # original prefix positions to the replayed pre-RoPE keys.
            cos = torch.cat((self.positions[0], cos), dim=1)
            sin = torch.cat((self.positions[1], sin), dim=1)
            _, key = apply_rotary_pos_emb(key[None], key[None], cos, sin)
            q, _ = apply_rotary_pos_emb(q, q, *position_embeddings)
        else:
            self.positions = position_embeddings
            q, key = apply_rotary_pos_emb(q, key[None], cos, sin)
        out = F.scaled_dot_product_attention(
            q, key, value[None], is_causal=not self.incremental, enable_gqa=True, scale=module.scaling
        )
        self.outputs.append(out)
        out = out.transpose(1, 2).reshape(1, hidden_states.shape[1], -1)
        return module.o_proj(out), None

    def size(self):
        return sum(x.nbytes if torch.is_tensor(x) else len(x) for x in self.cache)


def timed(fn):
    torch.cuda.synchronize()
    start = perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, perf_counter() - start


def evaluate(model, ids, run, reference, native):
    for layer in model.model.layers:
        layer.self_attn.forward = MethodType(run.attention, layer.self_attn)
    prefix = ids[:, :-2]
    logits, prefill = timed(lambda: model(prefix, use_cache=False).logits)
    before = run.size()
    run.previous = None
    run.incremental = True
    pos = torch.tensor([[prefix.shape[1]]], device=ids.device)
    last, step = timed(lambda: model(ids[:, -2:-1], position_ids=pos, use_cache=False).logits)
    forward_peak = torch.cuda.max_memory_allocated()
    logits = torch.cat([logits, last], 1).float()
    losses = F.cross_entropy(logits[0], ids[0, 1:], reduction="none")
    layers = len(model.model.layers)
    outputs = torch.stack([torch.cat([run.outputs[i], run.outputs[i + layers]], 2) for i in range(layers)])
    if reference is None:
        reference = outputs
    err = (outputs.float() - reference.float()).square().flatten(1).sum(1)
    norm = reference.float().square().flatten(1).sum(1)
    if run.mode != "bf16" and not hasattr(run, "packed_kv"):
        # Independent reconstruction from serialized bytes, including append.
        prev = None
        for stream in run.cache:
            prev = decode_layer(stream, prev if run.mode == "cross" else None)
        if run.mode == "cross":
            assert torch.equal(prev, run.previous)
    total = run.size()
    elements = layers * 2 * model.config.num_key_value_heads * model.config.head_dim * losses.numel()
    native_top1 = native.argmax(-1) if native.ndim == 3 else native
    metrics = dict(
        peak_cuda_bytes=forward_peak,
        bytes=total,
        prefix_bytes=before,
        packed_bpe=8 * total / elements,
        attention_nmse=float(err.sum() / norm.sum()),
        layer_nmse=(err / norm).tolist(),
        ppl=float(losses.mean().exp()),
        nll=losses.tolist(),
        prefill_s=prefill,
        cold_append_s=step,
        total_s=prefill + step,
        native_top1_agreement=float((logits.argmax(-1) == native_top1).float().mean()),
    )
    return metrics, reference


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--offset", type=int, required=True)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--energy", type=int, required=True)
    p.add_argument("--nu", type=int, required=True)
    p.add_argument("--packet-bytes", type=int, required=True)
    args = p.parse_args()
    assert args.tokens >= 2 and args.offset >= 0 and _ball_dp is not None
    torch.set_num_threads(1)
    name = "Qwen/Qwen3-4B-Instruct-2507"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    text = "\n".join(pq.read_table(args.parquet, columns=["text"])["text"].to_pylist())
    tokens = tok.encode(text, add_special_tokens=False)[args.offset : args.offset + args.tokens + 1]
    assert len(tokens) == args.tokens + 1
    ids = torch.tensor([tokens], device="cuda")
    model = (
        AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
    )
    codec = EnumerativeBallCodec(model.config.head_dim, args.energy, args.nu)
    native = model(ids[:, :-1], use_cache=False).logits.float()
    report = dict(
        model=name,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        source=args.parquet.name,
        offset=args.offset,
        tokens=args.tokens,
        nu=args.nu,
        energy=args.energy,
        packet_bytes=args.packet_bytes,
        native_ppl=float(F.cross_entropy(native[0], ids[0, 1:]).exp()),
        results={},
    )
    print("Native PPL", report["native_ppl"], flush=True)
    reference = None
    for mode in ("bf16", *MODES):
        run = Run(mode, codec, args.packet_bytes)
        metrics, reference = evaluate(model, ids, run, reference, native)
        report["results"][mode] = metrics
        print(mode, {k: v for k, v in metrics.items() if not isinstance(v, list)}, flush=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
