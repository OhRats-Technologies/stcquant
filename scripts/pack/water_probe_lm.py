#!/usr/bin/env python3
"""O(1)-pass Rademacher-Score Fisher sensitivity probe + Cauchy-Schwarz activation RMS capture.

Zero external data: self-samples contexts from the model's own predictive distribution
(cached to `self_tokens.pt`), captures per-channel input RMS `act_rms.npz` for every
quantizable linear layer, and estimates exact per-tensor Fisher-Rao sensitivity
`w_per_weight = 0.5 * tr(F_u) / numel` simultaneously across all 2D weight matrices in
`n_draws` backward passes (`Water.Allocation.Lagrangian.rademacher_score_fisher_trace_unbiased`).

Uses the exact Gram-matrix trace identity:
  ||G_y^T X||_F^2 = tr((G_y G_y^T)(X X^T))
which requires ZERO weight gradient memory and works seamlessly with CPU/disk offloaded
(`meta`) parameters under `accelerate` `device_map="auto"`. Checkpoints after every draw
to `<out>.partial.json` for full resumability.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


def load_model_generic(model_dir: str, dtype: torch.dtype = torch.bfloat16, gpu_gib: int = 12, cpu_gib: int = 54):
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    archs = getattr(cfg, "architectures", []) or []
    is_vlm = any("ConditionalGeneration" in a or "Vision" in a for a in archs)
    os.makedirs("/tmp/water_probe_offload", exist_ok=True)
    kwargs = dict(
        dtype=dtype,
        device_map="auto",
        max_memory={0: f"{gpu_gib}GiB", "cpu": f"{cpu_gib}GiB"},
        offload_folder="/tmp/water_probe_offload",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if is_vlm and AutoModelForImageTextToText is not None:
        return AutoModelForImageTextToText.from_pretrained(model_dir, **kwargs)
    return AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)


def _input_device(model) -> torch.device:
    try:
        emb = model.get_input_embeddings()
        if emb is not None and emb.weight.device.type in ("cuda", "cpu"):
            return emb.weight.device
    except Exception:
        pass
    for p in model.parameters():
        if p.device.type in ("cuda", "cpu"):
            return p.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def self_sample_contexts(
    model, tokenizer, n_seqs: int, seq_len: int, seed: int, cache_path: str,
) -> torch.Tensor:
    if cache_path and os.path.isfile(cache_path):
        ctx = torch.load(cache_path, map_location="cpu", weights_only=True)
        if tuple(ctx.shape) == (n_seqs, seq_len):
            print(f"[probe] Reusing cached self-sampled tokens {tuple(ctx.shape)} from {cache_path}", flush=True)
            return ctx
    dev = _input_device(model)
    bos = tokenizer.bos_token_id
    if bos is None:
        bos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    t0 = time.time()
    print(f"[probe] Self-sampling {n_seqs}x{seq_len} tokens from model distribution ...", flush=True)
    inp = torch.full((n_seqs, 1), int(bos), dtype=torch.long, device=dev)
    out = model.generate(
        input_ids=inp,
        max_new_tokens=seq_len - 1,
        min_new_tokens=seq_len - 1,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        use_cache=True,
        pad_token_id=int(bos),
    )
    ctx = out[:, :seq_len].detach().cpu()
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save(ctx, cache_path)
    print(f"[probe] Self-sampled {tuple(ctx.shape)} in {time.time()-t0:.1f}s -> {cache_path}", flush=True)
    return ctx


@torch.no_grad()
def capture_act_rms(model, ctx: torch.Tensor, exclude_regex: str | None, out_npz: str) -> int:
    excl = re.compile(exclude_regex) if exclude_regex else None
    s2_acc: Dict[str, torch.Tensor] = {}
    cnt_acc: Dict[str, int] = {}
    hooks = []

    def _make_hook(wname: str):
        def fn(_mod, inp):
            x = inp[0].detach().float()
            x2d = x.reshape(-1, x.shape[-1])
            s2 = x2d.pow(2).sum(dim=0).cpu()
            if wname not in s2_acc:
                s2_acc[wname] = s2
                cnt_acc[wname] = x2d.shape[0]
            else:
                s2_acc[wname] += s2
                cnt_acc[wname] += x2d.shape[0]
        return fn

    for mname, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            wname = f"{mname}.weight"
            if excl is not None and excl.search(wname) is not None:
                continue
            hooks.append(mod.register_forward_pre_hook(_make_hook(wname)))

    dev = _input_device(model)
    for si in range(ctx.shape[0]):
        _ = model(input_ids=ctx[si:si + 1].to(dev), use_cache=False)
    for h in hooks:
        h.remove()
    if emb_direct and emb is not None:
        emb.weight.requires_grad_(False)
        emb.weight.grad = None

    rms_dict = {
        wname: np.sqrt(np.maximum((s2_acc[wname] / max(cnt_acc[wname], 1)).numpy(), 1e-30)).astype(np.float32)
        for wname in s2_acc
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez(out_npz, **rms_dict)
    return len(rms_dict)


def estimate_rademacher_fisher(
    model,
    ctx: torch.Tensor,
    exclude_regex: str | None,
    min_dim: int,
    n_draws: int,
    seed: int,
    ckpt_path: str | None = None,
    grad_rms_out: str | None = None,
) -> Dict[str, dict]:
    """Run `n_draws` Rademacher-score backward passes using the exact Gram-matrix hook.

    Works identically for GPU, CPU, and `meta`-offloaded parameters with zero weight grad memory.
    """
    excl = re.compile(exclude_regex) if exclude_regex else None
    dev = _input_device(model)

    for p in model.parameters():
        p.requires_grad_(False)

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    fisher_sum: Dict[str, float] = {}
    numel_map: Dict[str, int] = {}
    gram_x: Dict[str, torch.Tensor] = {}
    grad_s2_sum: Dict[str, torch.Tensor] = {}
    grad_tok_cnt: Dict[str, int] = {}
    hooks = []

    # 1. Input embedding hook: differentiate directly through emb.weight so any internal
    #    embed_norm / embed_scale (e.g. MuseGlimmerTextNormedEmbedding) is included in the Jacobian.
    emb = model.get_input_embeddings()
    emb_wname = None
    for mname, mod in model.named_modules():
        if mod is emb:
            emb_wname = f"{mname}.weight" if mname else "weight"
            break
    emb_inputs = {}
    emb_direct = False
    if emb is not None and emb_wname is not None:
        ew = emb.weight
        track_emb = ew.ndim == 2 and ew.shape[0] >= min_dim and ew.shape[1] >= min_dim and (excl is None or excl.search(emb_wname) is None)
        if track_emb:
            fisher_sum[emb_wname] = 0.0
            numel_map[emb_wname] = int(ew.numel())

        if ew.device.type != "meta":
            emb_direct = True
            ew.requires_grad_(True)

            def _emb_grad_hook(param: torch.Tensor):
                if param.grad is not None:
                    if emb_wname in fisher_sum:
                        fisher_sum[emb_wname] += float(param.grad.detach().float().pow(2).sum().item())
                    param.grad = None

            hooks.append(ew.register_post_accumulate_grad_hook(_emb_grad_hook))
        else:
            def _emb_fwd(_mod, inp, out):
                emb_inputs["ids"] = inp[0].detach().cpu().reshape(-1)
                return out.detach().requires_grad_(True)

            def _emb_bwd(_mod, _gi, go):
                if emb_wname in fisher_sum:
                    g = go[0].detach().float().reshape(-1, go[0].shape[-1])
                    ids = emb_inputs["ids"].to(g.device)
                    uniq, inv = torch.unique(ids, return_inverse=True)
                    acc = torch.zeros((uniq.shape[0], g.shape[-1]), device=g.device, dtype=torch.float32)
                    acc.index_add_(0, inv, g)
                    fisher_sum[emb_wname] += float(acc.pow(2).sum().item())

            hooks.append(emb.register_forward_hook(_emb_fwd))
            hooks.append(emb.register_full_backward_hook(_emb_bwd))

    # 2. All quantizable nn.Linear modules via exact Gram contraction tr((G_y G_y^T)(X X^T))
    for mname, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            wname = f"{mname}.weight"
            w = mod.weight
            if w.ndim != 2 or w.shape[0] < min_dim or w.shape[1] < min_dim:
                continue
            if excl is not None and excl.search(wname) is not None:
                continue
            fisher_sum[wname] = 0.0
            numel_map[wname] = int(w.numel())

            def _make_fwd(wn: str):
                def _fn(_m, inp):
                    x = inp[0].detach().float()
                    x2d = x.reshape(-1, x.shape[-1])
                    gram_x[wn] = (x2d @ x2d.T).cpu()
                return _fn

            def _make_bwd(wn: str):
                def _fn(_m, _gi, go):
                    g = go[0].detach().float()
                    g2d = g.reshape(-1, g.shape[-1])
                    gg = g2d @ g2d.T
                    xx = gram_x.pop(wn).to(gg.device)
                    fisher_sum[wn] += float((gg * xx).sum().item())
                    if grad_rms_out is not None:
                        gs2 = g2d.pow(2).sum(dim=0).cpu()
                        if wn not in grad_s2_sum:
                            grad_s2_sum[wn] = gs2
                            grad_tok_cnt[wn] = g2d.shape[0]
                        else:
                            grad_s2_sum[wn] += gs2
                            grad_tok_cnt[wn] += g2d.shape[0]
                return _fn

            hooks.append(mod.register_forward_pre_hook(_make_fwd(wname)))
            hooks.append(mod.register_full_backward_hook(_make_bwd(wname)))

    # Resume from partial checkpoint if present
    start_draw = 0
    if ckpt_path and os.path.isfile(ckpt_path):
        ck = json.load(open(ckpt_path))
        if ck.get("n_draws_target") == n_draws and set(ck.get("fisher_sum", {}).keys()) == set(fisher_sum.keys()):
            start_draw = int(ck.get("completed_draws", 0))
            for k, v in ck["fisher_sum"].items():
                fisher_sum[k] = float(v)
            print(f"[fisher] Resumed from {ckpt_path} at draw {start_draw}/{n_draws}", flush=True)

    n_seqs, seq_len = ctx.shape
    total_pred_tokens = n_seqs * (seq_len - 1)
    inv_sqrt_n = 1.0 / math.sqrt(float(total_pred_tokens))

    for d in range(start_draw, n_draws):
        tD = time.time()
        gen = torch.Generator(device=dev).manual_seed(seed + 101 + d * 1009)
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            for si in range(n_seqs):
                gram_x.clear()
                inp = ctx[si:si + 1].to(dev)
                out = model(input_ids=inp, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                log_probs = F.log_softmax(logits, dim=-1)
                with torch.no_grad():
                    probs = log_probs.detach().exp().reshape(-1, log_probs.shape[-1])
                    y = torch.multinomial(probs, 1, generator=gen).reshape(1, seq_len - 1)
                    z = (torch.randint(0, 2, (1, seq_len - 1), device=logits.device, generator=gen) * 2 - 1).float()
                lp_y = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)
                loss = (z * lp_y).sum() * inv_sqrt_n
                loss.backward()
                del out, logits, log_probs, lp_y, loss
        gram_x.clear()
        torch.cuda.empty_cache()

        if ckpt_path:
            with open(ckpt_path + ".tmp", "w") as f:
                json.dump(
                    {
                        "completed_draws": d + 1,
                        "n_draws_target": n_draws,
                        "fisher_sum": fisher_sum,
                    },
                    f,
                )
            os.replace(ckpt_path + ".tmp", ckpt_path)
        nz = sum(1 for v in fisher_sum.values() if v > 0)
        print(
            f"  [fisher] draw {d+1:02d}/{n_draws:02d} done in {time.time()-tD:.1f}s "
            f"({nz}/{len(fisher_sum)} tensors nonzero, peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB)",
            flush=True,
        )

    for h in hooks:
        h.remove()

    if grad_rms_out is not None and grad_s2_sum:
        grms_dict = {
            wn: np.sqrt(np.maximum((grad_s2_sum[wn] / max(grad_tok_cnt[wn], 1)).numpy(), 1e-30)).astype(np.float32)
            for wn in grad_s2_sum
        }
        os.makedirs(os.path.dirname(os.path.abspath(grad_rms_out)), exist_ok=True)
        np.savez(grad_rms_out, **grms_dict)
        print(f"[probe] Saved two-sided K-FAC grad_rms for {len(grms_dict)} linear layers -> {grad_rms_out}", flush=True)

    tensors_out: Dict[str, dict] = {}
    for name, numel in numel_map.items():
        tr_f = fisher_sum[name] / float(max(n_draws, 1))
        w_per_weight = 0.5 * tr_f / float(max(numel, 1))
        tensors_out[name] = {
            "numel": numel,
            "fisher_trace": tr_f,
            "w_per_weight": w_per_weight,
        }
    return tensors_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True, help="Output sensitivities.json path")
    ap.add_argument("--act-rms-out", default=None, help="Output act_rms.npz path (default: sibling of --out)")
    ap.add_argument("--grad-rms-out", default=None, help="Output grad_rms.npz path for two-sided K-FAC (default: sibling of --out)")
    ap.add_argument("--tokens-cache", default=None, help="Path to cache self_tokens.pt")
    ap.add_argument("--exclude", default=None, help="Regex for parameters to exclude (e.g. vision_tower)")
    ap.add_argument("--min-dim", type=int, default=128)
    ap.add_argument("--n-seqs", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--n-draws", type=int, default=6, help="Number of Rademacher-score backward draws")
    ap.add_argument("--gpu-gib", type=int, default=12)
    ap.add_argument("--cpu-gib", type=int, default=54)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    tok_cache = args.tokens_cache or os.path.join(out_dir, "self_tokens.pt")
    act_rms_out = args.act_rms_out or os.path.join(out_dir, "act_rms.npz")
    grad_rms_out = args.grad_rms_out or os.path.join(out_dir, "grad_rms.npz")
    ckpt_path = args.out + ".partial.json"

    print(f"[probe] Loading {args.model_dir} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = load_model_generic(args.model_dir, gpu_gib=args.gpu_gib, cpu_gib=args.cpu_gib)
    model.eval()

    ctx = self_sample_contexts(model, tok, args.n_seqs, args.seq_len, args.seed, tok_cache)

    if not os.path.isfile(act_rms_out):
        tA = time.time()
        n_act = capture_act_rms(model, ctx, args.exclude, act_rms_out)
        print(f"[probe] Captured Cauchy-Schwarz act_rms for {n_act} linear layers in {time.time()-tA:.1f}s -> {act_rms_out}", flush=True)
    else:
        print(f"[probe] Reusing existing {act_rms_out}", flush=True)

    print(f"[probe] Running O(1)-pass Gram-hook Rademacher-Score Fisher ({args.n_draws} draws) ...", flush=True)
    tensors_out = estimate_rademacher_fisher(
        model, ctx, args.exclude, args.min_dim, args.n_draws, args.seed,
        ckpt_path=ckpt_path, grad_rms_out=grad_rms_out,
    )

    payload = {
        "model": args.model_dir,
        "method": "rademacher_score_fisher",
        "n_seqs": args.n_seqs,
        "seq_len": args.seq_len,
        "n_draws": args.n_draws,
        "act_rms": act_rms_out,
        "grad_rms": grad_rms_out,
        "tensors": tensors_out,
        "prefixes": {},
        "seconds": round(time.time() - t0, 1),
    }
    with open(args.out + ".tmp", "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(args.out + ".tmp", args.out)
    if os.path.isfile(ckpt_path):
        os.remove(ckpt_path)
    print(f"[DONE] Wrote per-tensor sensitivities ({len(tensors_out)} tensors) -> {args.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
