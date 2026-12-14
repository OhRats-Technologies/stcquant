"""Test token identity as a correspondence before and after RoPE on Qwen3."""

import argparse
import json
from pathlib import Path
import struct

import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


def dictionary(ids, k, v):
    # First occurrence only: no future latent participates in a reconstruction.
    seen = {}
    first, indices = [], []
    for t, token in enumerate(ids):
        if token not in seen:
            seen[token] = len(first)
            first.append(t)
        indices.append(seen[token])
    entries = torch.stack([k[first], v[first]]).contiguous()
    n, h, d = k.shape
    stream = (
        struct.pack("<IIII", n, h, d, len(first))
        + struct.pack(f"<{n}H", *indices)
        + entries.view(torch.uint8).cpu().numpy().tobytes()
    )
    return stream, first


def decode(stream, device):
    n, h, d, u = struct.unpack_from("<IIII", stream)
    idx = torch.tensor(struct.unpack_from(f"<{n}H", stream, 16), device=device)
    entries = torch.frombuffer(bytearray(stream[16 + 2 * n :]), dtype=torch.bfloat16).reshape(2, u, h, d)
    return entries.to(device)[:, idx], idx


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--parquet", type=Path, required=True)
    args = parser.parse_args()
    model_id = "Qwen/Qwen3-4B-Instruct-2507"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    text = "\n".join(
        next(pq.ParquetFile(args.parquet).iter_batches(batch_size=args.tokens, columns=["text"]))[
            "text"
        ].to_pylist()
    )
    ids = tok.encode(text, add_special_tokens=False)[: args.tokens]
    assert len(ids) == args.tokens and len(set(ids)) <= 65536
    model = AutoModel.from_pretrained(model_id, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
    ids_t = torch.tensor([ids], device="cuda")
    records = []
    values = {}

    def capture(name):
        def hook(module, inputs, output):
            values[name] = output[0]

        return hook

    def evaluate(module, inputs, output):
        k = values["k"]
        v = values["v"].reshape_as(k)
        q = values["q"].transpose(0, 1)[None]
        stream, first = dictionary(ids, k, v)
        (reused, reused_v), idx = decode(stream, k.device)
        cos, sin = values["rotation"]

        def rotate(keys):
            return apply_rotary_pos_emb(q, keys.transpose(0, 1)[None], cos, sin)

        queries, keys = rotate(k)
        _, aligned = rotate(reused)
        wrong = keys[:, :, first][:, :, idx]

        def attend(key, val):
            return torch.nn.functional.scaled_dot_product_attention(
                queries, key, val.transpose(0, 1)[None], is_causal=True, enable_gqa=True
            ).float()

        ref = attend(keys, v)

        def error(a, b):
            return float((a.float() - b.float()).square().sum() / b.float().square().sum())

        matched = attend(aligned, reused_v)
        records.append(
            dict(
                layer=len(records),
                unique=len(first),
                bytes=len(stream),
                dense_bytes=2 * k.numel() * k.element_size(),
                exact=torch.equal(keys, aligned) and torch.equal(v, reused_v),
                key_nmse=error(aligned, keys),
                value_nmse=error(reused_v, v),
                unaligned_key_nmse=error(wrong, keys),
                attention_nmse=error(matched, ref),
                unaligned_attention_nmse=error(attend(wrong, reused_v), ref),
            )
        )

    def rotation(module, inputs, output):
        values["rotation"] = output

    model.rotary_emb.register_forward_hook(rotation)
    for layer in model.layers:
        attn = layer.self_attn
        for name, projection in (("k", attn.k_norm), ("q", attn.q_norm), ("v", attn.v_proj)):
            projection.register_forward_hook(capture(name))
        attn.register_forward_hook(evaluate)
    model(ids_t, use_cache=False)
    assert records[0]["exact"] and records[0]["attention_nmse"] == 0
    for r in records:
        if r["layer"] in (0, 1, 12, 24, 35):
            print(r)
    args.output.write_text(
        json.dumps(
            dict(
                model=model_id,
                tokens=len(ids),
                source=args.parquet.name,
                gpu=torch.cuda.get_device_name(),
                layers=records,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
