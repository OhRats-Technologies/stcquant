#!/usr/bin/env python3
"""Export a HuggingFace causal LM to a standalone STC2 sidecar for the C++ engine.

Packs every linear layer with the exact conventions `stcquant/auto_compress.py`
uses at inference (per-group Q_butterfly seed, per-layer block-128 RHT seed,
plane-SoA v2 layout) but with identity Hessian (plain per-block STC2 encode,
no LDLQ feedback): the sidecar is a speed/correctness vehicle for the engine
prototype, not a quality checkpoint. BF16 tensors are stored as fp16.

Layout of the output directory:
  manifest.txt        key=value lines (dims, rope theta, tensor offsets)
  tensors.f16         embed_tokens + all RMSNorm weights (fp16)
  <layer>_<proj>.A    uint32 planes (nb,4,M)   -- one file per linear
  <layer>_<proj>.B    uint32 planes
  <layer>_<proj>.H    uint32 headers (nb,M)
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stcquant.auto_compress import ldlq_pack_stc2_walsh
from stcquant.fused_attention import STCQuantTurboCodec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", required=True)
    ap.add_argument("--local-files-only", action="store_true", default=True)
    ap.add_argument("--gauge", action="store_true",
                    help="Absorb Q_butterfly into the residual stream before packing "
                         "(residual-input projections then need no online butterfly).")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", local_files_only=args.local_files_only
    ).eval()
    cfg = model.config
    codec = STCQuantTurboCodec(D=128, device=dev)
    if args.gauge:
        from stcquant.auto_compress import absorb_residual_q_butterfly

        absorb_residual_q_butterfly(model, seed=2026, block_b=512)
        print("absorbed residual Q_butterfly gauge (lm_head untied if tied)")

    # fp16 dump: embed + norms in fixed order
    chunks = []

    def add(name, t):
        chunks.append((name, t.detach().to(torch.float16).cpu().contiguous()))

    add("embed", model.model.embed_tokens.weight)
    rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))
    lines = [
        f"vocab={cfg.vocab_size}",
        f"hidden={cfg.hidden_size}",
        f"intermediate={cfg.intermediate_size}",
        f"layers={cfg.num_hidden_layers}",
        f"q_heads={cfg.num_attention_heads}",
        f"kv_heads={cfg.num_key_value_heads}",
        f"head_dim={cfg.head_dim}",
        f"rope_theta={rope_theta:.10g}",
        f"eps={cfg.rms_norm_eps:.10g}",
        "layout=v2",
    ]
    proj_specs = [
        ("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"),
        ("self_attn", "o_proj"), ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"),
    ]
    with torch.no_grad():
        for li, layer in enumerate(model.model.layers):
            add(f"l{li}_in_norm", layer.input_layernorm.weight)
            add(f"l{li}_post_norm", layer.post_attention_layernorm.weight)
            add(f"l{li}_q_norm", layer.self_attn.q_norm.weight)
            add(f"l{li}_k_norm", layer.self_attn.k_norm.weight)
            for sub, pname in proj_specs:
                lin = getattr(getattr(layer, sub), pname)
                W = lin.weight.detach().float().to(dev)
                n_in = W.shape[1]
                seed_q = 777 + li * 10 + (n_in % 97)
                block_b = 512 if (n_in % 512 == 0) else 128
                from stcquant.auto_compress import apply_q_butterfly

                # In gauge mode, residual-input projections are already rotated
                # by absorption: pack them without an online butterfly.
                residual_in = pname in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
                use_bf = seed_q if not (args.gauge and residual_in) else None
                W_rot = apply_q_butterfly(W, block_b=block_b, seed=seed_q, inverse=False) if use_bf else W
                C = torch.eye(n_in, device=dev)
                mod = ldlq_pack_stc2_walsh(
                    W_rot, C, codec=codec, rht128_seed=500 + li,
                    input_butterfly_seed=use_bf, input_butterfly_block=block_b,
                    antipodal=True, bias=None, layout="v2",
                )
                seed_q = use_bf if use_bf is not None else 0
                tag = f"l{li}_{pname}"
                # Dump exact RHT sign arrays (torch CUDA RNG output) once per seed.
                from stcquant.auto_compress import _butterfly_signs
                from stcquant.conformal import make_rht_signs

                bf1, bf2 = _butterfly_signs(block_b, seed_q, torch.device(dev))
                bf_path = os.path.join(args.out, f"bf_{seed_q}_{block_b}.bin")
                if not os.path.exists(bf_path):
                    torch.cat([bf1[0], bf1[1], bf2[0], bf2[1]]).cpu().numpy().tofile(bf_path)
                rht_path = os.path.join(args.out, f"rht_{500 + li}.bin")
                if not os.path.exists(rht_path):
                    r1, r2 = make_rht_signs(128, seed=500 + li, device=dev)
                    torch.cat([r1, r2]).cpu().numpy().tofile(rht_path)
                mod.A_u32.cpu().numpy().tofile(os.path.join(args.out, tag + ".A"))
                mod.B_u32.cpu().numpy().tofile(os.path.join(args.out, tag + ".B"))
                mod.HDR_u32.cpu().numpy().tofile(os.path.join(args.out, tag + ".H"))
                lines.append(f"tensor {tag} out={mod.out_features} in={n_in} seed_q={seed_q} block_b={block_b} rht_seed={500 + li}")
                if li == 0 and pname == "q_proj":
                    print(f"packed layer0 q_proj: A {tuple(mod.A_u32.shape)} split_k={mod.split_k}")
                del mod, W, W_rot
            if li % 9 == 0:
                print(f"exported layer {li}")
        if args.gauge:
            add("lm_head", model.lm_head.weight)
        add("final_norm", model.model.norm.weight)

    off = 0
    with open(os.path.join(args.out, "tensors.f16"), "wb") as f:
        for name, t in chunks:
            t.numpy().tofile(f)
            lines.append(f"dense {name} off={off} numel={t.numel()}")
            off += t.numel() * 2
    with open(os.path.join(args.out, "manifest.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote sidecar to {args.out}: {len(chunks)} dense chunks, {off/1e6:.1f} MB fp16 dense")


if __name__ == "__main__":
    main()
