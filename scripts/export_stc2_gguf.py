"""Export self-calibrated Qwen3 projections to llama.cpp GGUF type 144.

Run with PYTHONPATH=.:external/llama.cpp-stc2/gguf-py. Supply a GGUF from
the same checkpoint for the tokenizer, norms and tied embedding. Its embedding
precision is preserved. The optional packed cache is specific to that checkpoint.
"""
import argparse
from pathlib import Path

import gguf
import torch

from stcquant.auto_compress import STC2WalshLinear, auto_compress_causal_lm


PROJECTIONS = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def calibrate(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    )
    if model.config.model_type != "qwen3" or not model.config.tie_word_embeddings:
        raise ValueError("Expected dense Qwen3 with tied embeddings")
    auto_compress_causal_lm(model, tokenizer, n_self_seqs=args.sequences,
                            seq_len=args.length, antipodal=True, gguf_basis=True,
                            down_only=args.down_only)
    packed = {}
    for name, mod in model.named_modules():
        if isinstance(mod, STC2WalshLinear):
            words = torch.cat([mod.HDR_u32[:, None, :], mod.A_u32, mod.B_u32], dim=1)
            packed[name] = words.permute(2, 0, 1).contiguous().view(torch.uint8).flatten(1).cpu()
    return packed


def write_gguf(template, output, packed, *, down_only=False):
    reader = gguf.GGUFReader(template)
    arch = reader.get_field("general.architecture").contents()
    if arch != "qwen3" or any(t.name == "output.weight" for t in reader.tensors):
        raise ValueError("Expected a tied Qwen3 GGUF")
    if reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("Only little-endian GGUF is supported")
    writer = gguf.GGUFWriter(output, arch)
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name in ("general.architecture", "general.file_type"):
            continue
        kind = field.types[0]
        subtype = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), kind, sub_type=subtype)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_STC2)
    used = set()
    for t in reader.tensors:
        parts = t.name.split(".")
        if len(parts) == 4 and parts[0] == "blk" and parts[2] in PROJECTIONS and parts[3] == "weight":
            if down_only and parts[2] != "ffn_down":
                if t.tensor_type != gguf.GGMLQuantizationType.STC2:
                    raise ValueError("--down-only requires a template with STC2 projections")
                writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
                continue
            key = f"model.layers.{parts[1]}.{PROJECTIONS[parts[2]]}"
            buf = packed[key].numpy()
            k, m = map(int, t.shape)
            if k % 128 or buf.shape != (m, k//128 * 36) or buf.dtype.name != "uint8":
                raise ValueError(f"Incompatible packed tensor: {key}")
            writer.add_tensor(t.name, buf, raw_dtype=gguf.GGMLQuantizationType.STC2)
            used.add(key)
        else:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    expected = {k for k in packed if not down_only or k.endswith(".mlp.down_proj")}
    if used != expected or len(used) != (1 if down_only else 7) * reader.get_field("qwen3.block_count").contents():
        raise ValueError("Incomplete projection mapping")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{output}: replaced {len(used)} projections, {output.stat().st_size} bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("template", type=Path)
    p.add_argument("output", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Local HF model ID or directory")
    source.add_argument("--packed", type=Path, help="Reuse a GGUF-basis packed tensor cache")
    p.add_argument("--save-packed", type=Path)
    p.add_argument("--down-only", action="store_true", help="Replace only the MLP down projections in an STC2 GGUF")
    p.add_argument("--sequences", type=int)
    p.add_argument("--length", type=int)
    args = p.parse_args()
    if args.output.exists() or (args.save_packed and (args.save_packed.exists() or
                                                     args.save_packed.resolve() == args.output.resolve())):
        p.error("Output paths must be new and distinct")
    if args.model and (not args.sequences or not args.length or args.sequences < 1 or args.length < 2):
        p.error("Calibration needs --sequences >= 1 and --length >= 2")
    weights = (torch.load(args.packed, map_location="cpu", weights_only=True)
               if args.packed else calibrate(args))
    if args.save_packed:
        torch.save(weights, args.save_packed)
    write_gguf(args.template, args.output, weights, down_only=args.down_only)
