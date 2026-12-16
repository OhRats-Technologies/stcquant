#!/usr/bin/env python3
"""Single-GPU runner for the experimental 6 GB DeepSeek-V4.1-Flash-1214 STCQuant student.

Loads the stc-6gb checkpoint (mode "pack") through scripts/hf_job_dsv41_6gb_common.build_net,
greedy-generates text with a KV cache, and measures load time, peak VRAM, prefill tok/s
(512-token prompt) and batch-1 decode tok/s (128 tokens).

Usage:
  PYTHONPATH=. /home/fer/Projects/jepa-loop-world-model/.venv/bin/python \
      scripts/run_dsv41_6gb_local.py --model-dir ~/models/DeepSeek-V4.1-Flash-1214-STCQuant-6GB-exp/stc-6gb \
      --prompt "The history of the Roman aqueducts begins with" --n-new 64
  ... --bench            # prefill 512 / decode 128 measurements, then exit
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hf_job_dsv41_6gb_common as C  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
import hf_job_dsv41_eval_e2e as E  # noqa: E402
from safetensors.torch import safe_open  # noqa: E402
from stcquant.fixed_codes import FixedCodes  # noqa: E402
from stcquant.ball_codec import GibbsRANSCodec, find_kmax_for_rate  # noqa: E402
from stcquant.conformal import make_rht_signs  # noqa: E402

FIXED = {"on": False}

BENCH_TEXT = (
    "Spherical trellis quantization stores each block of weights as a point on a low-rate "
    "codebook. The decoder rebuilds the block from a bit stream, applies the inverse random "
    "Hadamard transform, and multiplies by a per-block scale. "
)


class ResidentMoE(E.LazyMoEWrapper):
    """Routed experts whose packed rANS tensors stay on the GPU.

    The stock LazyMoEWrapper reads each selected expert from the safetensors file and copies it
    host-to-device on every token. Here the kept experts of one layer are copied once at load.
    A forward decodes only the experts selected by the router and needs one host sync per layer.
    """

    def __init__(self, layer_id, orig_moe, shard_path, mode, cache, codec=None, signs=None, block_dim=256):
        super().__init__(layer_id, orig_moe, shard_path, mode, cache, codec=codec, signs=signs, block_dim=block_dim)
        self.device = torch.device("cuda")
        keys = [k for k in self.handle.keys() if k.startswith(f"layers.{layer_id}.ffn.experts.") and k.endswith(".w1.rans_slots")]
        self.packed = {}
        for k in sorted(keys):
            eid = int(k.split(".")[4])
            entry = {}
            for p in ("w1", "w2", "w3"):
                base = f"layers.{layer_id}.ffn.experts.{eid}.{p}"
                sl = self.handle.get_tensor(f"{base}.rans_slots").to(self.device)
                sc = self.handle.get_tensor(f"{base}.rans_scale").to(self.device)
                sh = tuple(self.handle.get_tensor(f"{base}.shape").tolist())
                entry[p] = (sl, sc, sh)
            self.packed[eid] = entry
        self.max_blocks = max(v[0].shape[0] for e in self.packed.values() for v in e.values())
        self.ones = torch.ones((self.max_blocks,), dtype=torch.int8, device=self.device)
        self.fixed = {}
        if FIXED["on"]:
            for eid, entry in self.packed.items():
                self.fixed[eid] = [FixedCodes.from_rans(self.codec, sl, sc, sh, self.signs, total_bits=2)
                                   for (sl, sc, sh) in (entry["w1"], entry["w2"], entry["w3"])]
            self.packed = {}

    @torch.no_grad()
    def _decode(self, eid):
        ws = []
        for p in ("w1", "w2", "w3"):
            sl, sc, sh = self.packed[eid][p]
            dec = self.codec.decode_reconstruct_gpu(sl, self.ones[: sl.shape[0]], sc)
            ws.append(E.apply_inverse_transform(dec, self.signs).reshape(sh[0], sh[1]).to(torch.bfloat16))
        return ws

    @torch.no_grad()
    def forward(self, x, image_mask=None):
        shape = x.size()
        x2 = x.reshape(-1, self.dim)
        weights, indices = self.gate(x2, None if image_mask is None else image_mask.flatten())
        y = torch.zeros_like(x2, dtype=torch.float32)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        for i in range(self.n_routed_experts):
            if counts[i] == 0:
                continue
            idx, top = torch.where(indices == i)
            xi = x2[idx].to(torch.bfloat16)
            if self.fixed:
                f1, f2, f3 = self.fixed[i]
                gate = f1.matmul(xi)
                up = f3.matmul(xi)
            else:
                w1, w2, w3 = self._decode(i)
                gate = F.linear(xi, w1).float()
                up = F.linear(xi, w3).float()
            if self.swiglu_limit > 0:
                up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
                gate = torch.clamp(gate, max=self.swiglu_limit)
            h = F.silu(gate) * up
            h = weights[idx, top, None] * h
            if self.fixed:
                y[idx] += f2.matmul(h)
            else:
                y[idx] += F.linear(h.to(torch.bfloat16), w2).float()
        y += self.shared_experts(x2).float()
        return y.type_as(x).view(shape)


def chunked_sparse_attn(attn_batch: int = 1, attn_rows: int = 128):
    """Replace the shim sparse_attn with a version that also tiles the query axis.

    Each query row attends independently, so tiling over batch and query rows returns the same
    values as one call. The shim gathers [b, m, topk, d] in fp32; for a 512-token prefill that is
    about 0.7 GB per layer. Tiling caps it near attn_rows / m of that.
    """
    import kernel as _kernel
    orig = _kernel.sparse_attn

    def wrapper(q, kv, attn_sink, topk_idxs, softmax_scale):
        outs = []
        for b0 in range(0, q.shape[0], attn_batch):
            b1 = min(b0 + attn_batch, q.shape[0])
            rows = []
            for m0 in range(0, q.shape[1], attn_rows):
                m1 = min(m0 + attn_rows, q.shape[1])
                rows.append(orig(q[b0:b1, m0:m1], kv[b0:b1], attn_sink, topk_idxs[b0:b1, m0:m1], softmax_scale))
            outs.append(torch.cat(rows, dim=1))
        return torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]

    _kernel.sparse_attn = wrapper


def install_resident_moe():
    """Route build_net's pack-mode MoE construction to ResidentMoE."""
    E.LazyMoEWrapper = ResidentMoE


_orig_decode_dense = E._decode_dense_tensor


def _skip_dense_decode(handle, base_key, mode, device, dense_codec=None, dense_signs=None):
    """During build, return a placeholder for weights that transcode_dense replaces."""
    if base_key in ("embed", "head") or base_key.endswith(".engram.wkv"):
        return torch.empty(0, device=device)
    if (base_key.startswith("layers.") and ".engram" not in base_key
            and f"{base_key}.rans_slots" in handle.keys()):
        return torch.empty(0, device=device)
    return _orig_decode_dense(handle, base_key, mode, device, dense_codec, dense_signs)


def _fixed_forward(self, x):
    return self.fc.matmul(x).to(x.dtype)


def _fixed_embed_forward(self, x):
    rows = self.fc.decode_rows(x.reshape(-1))
    return rows.reshape(*x.shape, self.fc.shape[1])


def _fixed_head_forward(self, x, full_logits=False):
    if not full_logits:
        x = x[:, -1]
    return self.fc.matmul(x)


def _fixed_attn_forward(self, x, start_pos):
    """Attention.forward from the checkpoint inference model, with the wo_a einsum segment
    replaced by per-group fixed-code products (self.wo_a_fixed). All other segments are
    unchanged; helpers and constants are looked up on the model module at call time."""
    ds = sys.modules["model"]
    bsz, seqlen, _ = x.size()
    freqs_cis = self.freqs_cis[start_pos:start_pos + seqlen]
    rd = self.rope_head_dim
    qr = self.q_norm(self.wq_a(x))
    q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
    ds.apply_rotary_emb(q[..., -rd:], freqs_cis)
    kv, topk_idxs = self._window_kv(x, freqs_cis, start_pos)
    if self.compress_ratio:
        compress_kv, compress_idxs = self._compress_kv(x, qr, start_pos, kv.size(1))
        kv = torch.cat([kv, compress_kv], dim=1)
        topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
    o = ds.sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
    ds.apply_rotary_emb(o[..., -rd:], freqs_cis, True)
    o = o.view(bsz, seqlen, self.n_local_groups, -1)
    ds.act_quant(o, ds.fp8_block_size, ds.scale_fmt, ds.scale_dtype, True)
    odt = o.dtype
    o = torch.stack([fc.matmul(o[:, :, g, :]) for g, fc in enumerate(self.wo_a_fixed)], dim=2).to(odt)
    x = self.wo_b(o.flatten(2))
    return x


@torch.no_grad()
def transcode_dense(net, model_dir, device):
    """Replace every rANS-packed dense weight by fixed codes: layer Linears (incl. wo_a) at
    4 bits, engram wkv at 4 bits, and embed/head at 4 bits. Experts are transcoded separately
    in ResidentMoE at 2 bits; the engram hot table stays coded via HOT_ENGRAM_CODED."""
    import types
    ds_model = sys.modules["model"]
    K_d, _ = find_kmax_for_rate(C.ROUTED_BLOCK, 2.50)
    codec = GibbsRANSCodec(C.ROUTED_BLOCK, K_d, nu=4, q_bits=8, l_bits=16, device=device)
    signs = make_rht_signs(C.ROUTED_BLOCK, seed=42, device=device)
    n_mod, nbytes, nw = 0, 0, 0

    def install(mod, shard_path, base, forward):
        nonlocal n_mod, nbytes, nw
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            if f"{base}.rans_slots" not in set(f.keys()):
                return False
            sl = f.get_tensor(f"{base}.rans_slots").to(device)
            sc = f.get_tensor(f"{base}.rans_scale").to(device)
            sh = tuple(f.get_tensor(f"{base}.shape").tolist())
        mod.fc = FixedCodes.from_rans(codec, sl, sc, sh, signs, total_bits=4)
        del sl
        mod.forward = types.MethodType(forward, mod)
        n_mod += 1
        nbytes += mod.fc.nbytes
        nw += sh[0] * sh[1]
        return True

    for lid, layer in enumerate(net.layers):
        shard = os.path.join(model_dir, C.shard_name(lid + 3))
        with safe_open(shard, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            targets = []
            for sub, mod in list(layer.named_modules()):
                if not isinstance(mod, ds_model.Linear) or ".experts." in f".{sub}." or sub.startswith("engram") or sub.endswith("wo_a"):
                    continue
                base = f"layers.{lid}.{sub}"
                if f"{base}.rans_slots" in keys:
                    targets.append((mod, base))
        for mod, base in targets:
            install(mod, shard, base, _fixed_forward)
            mod.weight = None
        eng = getattr(layer, "engram", None)
        if eng is not None and hasattr(eng, "wkv"):
            eshard = os.path.join(model_dir, C.engram_shard_for_layer(lid))
            if install(eng.wkv, eshard, f"layers.{lid}.engram.wkv", _fixed_forward):
                eng.wkv.weight = None
        attn = layer.attn
        wbase = f"layers.{lid}.attn.wo_a"
        if f"{wbase}.rans_slots" in keys:
            with safe_open(shard, framework="pt", device="cpu") as f:
                sl = f.get_tensor(f"{wbase}.rans_slots").to(device)
                sc = f.get_tensor(f"{wbase}.rans_scale").to(device)
                sh = tuple(f.get_tensor(f"{wbase}.shape").tolist())
            fc_full = FixedCodes.from_rans(codec, sl, sc, sh, signs, total_bits=4)
            del sl
            G, R = attn.n_local_groups, attn.o_lora_rank
            assert sh[0] == G * R, f"wo_a rows {sh[0]} != groups*rank {G * R}"
            groups = []
            for g in range(G):
                r0, r1 = g * R, (g + 1) * R
                mask = (fc_full.esc_row >= r0) & (fc_full.esc_row < r1)
                groups.append(FixedCodes(fc_full.codes[r0:r1], fc_full.scale[r0:r1],
                                         (fc_full.esc_row[mask] - r0).contiguous(),
                                         fc_full.esc_col[mask].contiguous(),
                                         fc_full.esc_delta[mask].contiguous(),
                                         (R, sh[1]), signs, total_bits=4))
            attn.wo_a_fixed = groups
            attn.forward = types.MethodType(_fixed_attn_forward, attn)
            attn.wo_a.weight = None
            n_mod += 1
            nbytes += fc_full.nbytes
            nw += sh[0] * sh[1]
        torch.cuda.empty_cache()
    install(net.embed, os.path.join(model_dir, C.shard_name(2)), "embed", _fixed_embed_forward)
    install(net.head, os.path.join(model_dir, C.shard_name(43)), "head", _fixed_head_forward)
    torch.cuda.empty_cache()
    return {"fixed_modules": n_mod, "fixed_GB": round(nbytes / 1e9, 3),
            "fixed_bits_per_weight": round(nbytes * 8 / max(nw, 1), 3)}


def sync():
    torch.cuda.synchronize()


def make_prompt_ids(tok, text: str, n: int):
    ids = tok(text, add_special_tokens=True)["input_ids"]
    while len(ids) < n:
        ids = ids + tok(text, add_special_tokens=False)["input_ids"]
    return ids[:n]


@torch.no_grad()
def prefill(net, ids, device):
    """Reset caches, run one prompt forward at start_pos 0, return the first greedy token id."""
    C.zero_caches(net)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.device(device):
        out, _, _ = net.forward(inp, start_pos=0)
    return int(out[0].item())


@torch.no_grad()
def decode_steps(net, tok_id: int, pos: int, n: int, device, eos_id: int):
    """Greedy decode of up to n tokens from position pos. Returns the list of generated ids."""
    gen = []
    cur = tok_id
    for _ in range(n):
        gen.append(cur)
        if cur == eos_id:
            break
        with torch.device(device):
            out, _, _ = net.forward(torch.tensor([[cur]], dtype=torch.long, device=device), start_pos=pos)
        cur = int(out[0].item())
        pos += 1
    return gen


def generate(net, tok, prompt: str, n_new: int, device, chat: bool = False):
    if chat:
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
    else:
        ids = tok(prompt, add_special_tokens=True)["input_ids"]
    first = prefill(net, ids, device)
    gen = decode_steps(net, first, len(ids), n_new, device, tok.eos_token_id)
    return tok.decode(gen, skip_special_tokens=True)


def bench(net, tok, device, n_prefill: int, n_decode: int, reps: int):
    ids = make_prompt_ids(tok, BENCH_TEXT, n_prefill)
    # Warm-up: one short prefill and a few decode steps (allocator, Triton JIT, caches).
    first = prefill(net, ids[:64], device)
    decode_steps(net, first, 64, 4, device, -1)
    sync()

    pre_times = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        first = prefill(net, ids, device)
        sync()
        pre_times.append(time.perf_counter() - t0)
    pre_best = min(pre_times)

    dec_times = []
    for _ in range(reps):
        first = prefill(net, ids, device)
        sync()
        t0 = time.perf_counter()
        decode_steps(net, first, n_prefill, n_decode, device, -1)
        sync()
        dec_times.append(time.perf_counter() - t0)
    dec_best = min(dec_times)

    res = {
        "prefill_tokens": n_prefill,
        "prefill_s_all": [round(x, 3) for x in pre_times],
        "prefill_tok_s": round(n_prefill / pre_best, 2),
        "decode_tokens": n_decode,
        "decode_s_all": [round(x, 3) for x in dec_times],
        "decode_tok_s": round(n_decode / dec_best, 2),
        "decode_ms_per_tok": round(1000 * dec_best / n_decode, 2),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.expanduser(
        "~/models/DeepSeek-V4.1-Flash-1214-STCQuant-6GB-exp/stc-6gb"))
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--n-new", type=int, default=64)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--cache-entries", type=int, default=0,
                    help="decoded BF16 routed experts kept in VRAM (LRU); 0 decodes every use")
    ap.add_argument("--expert-mode", choices=["resident", "stream"], default="resident",
                    help="resident: packed experts on GPU; stream: read experts per token (reference)")
    ap.add_argument("--fixed", type=int, default=1, help="1: lossless 4-bit fixed-width codes (fast path)")
    ap.add_argument("--engram-mode", choices=["coded", "stream", "table"], default="coded",
                    help="hot engram residency on the fixed path: coded (STC2 codes in VRAM), "
                         "stream (codes read from disk per lookup), table (decoded BF16 table)")
    ap.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-prefill", type=int, default=512)
    ap.add_argument("--bench-decode", type=int, default=128)
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    torch.cuda.reset_peak_memory_stats()

    FIXED["on"] = bool(args.fixed)
    if args.fixed:
        E._decode_dense_tensor = _skip_dense_decode
        C.HOT_ENGRAM_CODED = args.engram_mode == "coded"
        C.HOT_ENGRAM_STREAM = args.engram_mode == "stream"
    if args.expert_mode == "resident":
        install_resident_moe()
    C.chunk_sparse_attn = chunked_sparse_attn
    t0 = time.perf_counter()
    net, cache = C.build_net(args.model_dir, args.model_dir, args.model_dir, "pack", tok, device,
                             max_seq_len=args.max_seq_len, max_batch=1,
                             cache_entries=args.cache_entries, rate_bpe=0.80, dense_rate=2.50)
    sync()
    extra = transcode_dense(net, args.model_dir, device) if args.fixed else {}
    sync()
    load_s = time.perf_counter() - t0
    report = {**extra,
        "load_s": round(load_s, 1),
        "peak_at_load_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "vram_after_load_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "vram_reserved_after_load_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
        "gpu": torch.cuda.get_device_name(0),
    }
    print(f"[load] {report['load_s']} s, VRAM allocated {report['vram_after_load_gb']} GB", flush=True)

    if args.bench:
        res = bench(net, tok, device, args.bench_prefill, args.bench_decode, args.reps)
        report.update(res)
        report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        report["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        report["expert_cache_hits_misses"] = [cache.hits, cache.misses]
        print("[bench] " + json.dumps(report), flush=True)
        return

    prompts = [args.prompt] if args.prompt else C.GEN_PROMPTS
    for p in prompts:
        t1 = time.perf_counter()
        text = generate(net, tok, p, args.n_new, device, chat=args.chat)
        sync()
        print(f"[gen {time.perf_counter() - t1:.1f} s] prompt={p!r}\n{text!r}", flush=True)
    report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    report["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    print("[report] " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
