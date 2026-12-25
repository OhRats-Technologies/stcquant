"""Float32 CPU reference of the Muse Glimmer text model on a Water pack, one layer in memory at a time.

  PYTHONPATH=. python water/models/muse_reference.py --pack-dir P --ids ids.npy --out logits.npz --keep 64
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Callable, Dict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.cpu_reference import PackReader, ReferenceLinear, apply_rope, load_codebooks, rms_norm, rope_tables  # noqa: E402

PREFIX = "model.language_model."


def packed_product(pack: PackReader, name: str, codebooks: Dict[float, np.ndarray], x: torch.Tensor) -> torch.Tensor:
    """x @ W.T of one packed layer, decoding 64 half tile strips at a time."""
    full = pack.packed(name + ".weight")
    n = int(full["shape"][0])
    head = ReferenceLinear({**full, "shape": torch.tensor([0, *full["shape"][1:].tolist()]), "W_packed": full["W_packed"][:0]}, codebooks)
    moved, out = head.transform(x), torch.empty(*x.shape[:-1], n)
    for tile in range(0, full["W_packed"].shape[0], 64):
        rows = slice(tile * 32, min(n, (tile + 64) * 32))
        part = {**full, "shape": torch.tensor([rows.stop - rows.start, *full["shape"][1:].tolist()]),
                "W_packed": full["W_packed"][tile:tile + 64]}
        out[..., rows] = moved @ ReferenceLinear(part, codebooks).code.T
    return out * full["row_eff_scale"].float()


def softcap(cfg: dict, logits: torch.Tensor) -> torch.Tensor:
    cap = float(cfg["final_logit_softcapping"])
    return torch.tanh(logits * float(cfg["output_multiplier"]) / cap) * cap


@torch.no_grad()
def reference(pack: PackReader, ids: torch.Tensor, keep: torch.Tensor, log: Callable[[str], None]) -> Dict[str, np.ndarray]:
    """Logits at positions `keep`, and the residual stream there after every layer."""
    cfg, books = pack.config.get("text_config", pack.config), load_codebooks()
    n_h, n_kv, d, t = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], len(ids)
    eps, post_eps, window = float(cfg["rms_norm_eps"]), float(cfg["post_norm_eps"]), cfg["sliding_window"]
    cos, sin = rope_tables({"head_dim": d, "rope_theta": cfg["rope_parameters"]["rope_theta"]}, t)
    ones = torch.ones(())
    h = rms_norm(pack.passthrough(PREFIX + "embed_tokens.weight")[ids].float(), ones, eps)
    age = torch.arange(t)[:, None] - torch.arange(t)[None]
    masks = {"full_attention": age >= 0, "sliding_attention": (age >= 0) & (age < window)}
    streams = []
    for li, kind in enumerate(cfg["layer_types"]):
        start, pre = time.time(), f"{PREFIX}layers.{li}."

        def norm(name: str) -> torch.Tensor:
            return 1.0 + pack.passthrough(f"{pre}{name}_layernorm.weight").float()

        def lin(name: str, x: torch.Tensor) -> torch.Tensor:
            return packed_product(pack, pre + name, books, x)

        x = rms_norm(h, norm("input"), eps)
        q = rms_norm(lin("self_attn.q_proj", x).view(t, n_h, d).transpose(0, 1), ones, eps) * float(cfg["qk_scale_factor"])
        k = rms_norm(lin("self_attn.k_proj", x).view(t, n_kv, d).transpose(0, 1), ones, eps)
        v = lin("self_attn.v_proj", x).view(t, n_kv, d).transpose(0, 1)
        if cfg["layer_rope_theta"][li]:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k, v = (z.repeat_interleave(n_h // n_kv, dim=0) for z in (k, v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=masks[kind]).transpose(0, 1).reshape(t, n_h * d)
        a = lin("self_attn.o_proj", a * torch.sigmoid(lin("self_attn.gate_proj", x)))
        h = h + rms_norm(a, norm("post_attention"), post_eps)
        x = rms_norm(h, norm("pre_feedforward"), eps)
        m = lin("mlp.down_proj", F.silu(lin("mlp.gate_proj", x)) * lin("mlp.up_proj", x))
        h = h + rms_norm(m, norm("post_feedforward"), post_eps)
        streams.append(h[keep].half().numpy())
        log(f"reference layer {li + 1}/{len(cfg['layer_types'])}: {time.time() - start:.1f} s")
    h = rms_norm(h[keep], pack.passthrough(PREFIX + "norm.weight"), eps)
    return {"logits": softcap(cfg, packed_product(pack, "lm_head", books, h)).numpy(), "streams": np.stack(streams)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--ids", required=True, help="npy file of token ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=int, required=True, help="number of evenly spaced positions to keep, the last included")
    args = ap.parse_args()
    ids = torch.from_numpy(np.load(args.ids).astype(np.int64))
    keep = torch.linspace(0, len(ids) - 1, args.keep).round().long().unique()
    got = reference(PackReader(args.pack_dir), ids, keep, lambda line: print(line, flush=True))
    np.savez(args.out, ids=ids.numpy(), keep=keep.numpy(), **got)
    print(f"saved {args.out}: {len(keep)} positions of {len(ids)}")


if __name__ == "__main__":
    main()
