#!/usr/bin/env python3
"""Measure the optimal Fisher shrinkage exponent p* (docs/results-shrinkage.md).

Protocol
--------
The deployed track-3 estimator (bench_canonical_sstcq.compute_single_pass_fisher_gamma)
sums per-chunk Fisher contributions over 1024 probe tokens (2 chunks of 512).
This script records the same per-chunk contributions over 8192 tokens
(16 chunks, seed 2026 as in track 3; the first two chunks therefore reproduce
the deployed estimate), then:

  * sigma^2 (true spread of centred log2 sensitivities) by split-half
    covariance: Cov(u~^A, u~^B) over disjoint chunk halves;
  * tau^2 at the deployed 1024-token size by split-half differences:
    E[(u~^A_l - u~^B_l)^2] = 2 tau^2 for disjoint 2-chunk halves;
  * Wiener rule p* = sigma^2 / (sigma^2 + tau^2);
  * direct simulation: 2-chunk estimates vs the 8192-token oracle under the
    docs/results-shrinkage.md Sec.1 allocation model, minimising the mean
    high-rate distortion ratio over p (per tensor and pooled K+V).

Output: benchmarks/results/shrinkage_pstar_3090.json
Run with the torch venv python (see AGENTS.md). GPU-sequential: one model at
a time.
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

BENCH_DIR = Path(__file__).resolve().parent
OPQ_DIR = BENCH_DIR.parent
RES_DIR = BENCH_DIR / "results"
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(OPQ_DIR))

from bench_canonical_sstcq import (  # noqa: E402
    LLAMA31_MODEL_ID,
    QWEN3_MODEL_ID,
    load_wikitext_tokens,
)

dev = torch.device("cuda:0")
CHUNK = 512
N_CHUNKS = 16            # 8192 probe tokens
DEPLOY_CHUNKS = 2        # track-3 estimator size (1024 tokens)
SEED = 2026              # same seed as track 3, set immediately before Fisher


def fisher_per_chunk(model, val_ids, num_layers):
    """Identical estimator to bench_canonical_sstcq.compute_single_pass_fisher_gamma,
    but records each chunk's contribution: returns FK, FV of shape [n_chunks, L]."""
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    k_caps, v_caps, hooks = {}, {}, []
    for li, layer in enumerate(model.model.layers):
        def mk_hook(store, idx):
            def fn(_mod, _inp, out):
                out.requires_grad_(True)
                out.retain_grad()
                store[idx] = out
                return out
            return fn
        hooks.append(layer.self_attn.k_proj.register_forward_hook(mk_hook(k_caps, li)))
        hooks.append(layer.self_attn.v_proj.register_forward_hook(mk_hook(v_caps, li)))
    FK = np.zeros((N_CHUNKS, num_layers), dtype=np.float64)
    FV = np.zeros((N_CHUNKS, num_layers), dtype=np.float64)
    T = val_ids.shape[1] - 1
    assert T == N_CHUNKS * CHUNK, T
    try:
        for ci, st in enumerate(range(0, T, CHUNK)):
            en = min(st + CHUNK, T)
            k_caps.clear(); v_caps.clear()
            out = model(input_ids=val_ids[:, st:en], use_cache=False)
            logits = out.logits.float()
            with torch.no_grad():
                probs = F.softmax(logits, dim=-1)
                y_samp = torch.multinomial(
                    probs.reshape(-1, probs.shape[-1]), 1
                ).reshape(logits.shape[0], logits.shape[1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_samp.reshape(-1))
            loss.backward()
            for li in range(num_layers):
                kd, kg = k_caps[li].detach().float(), k_caps[li].grad.detach().float()
                vd, vg = v_caps[li].detach().float(), v_caps[li].grad.detach().float()
                FK[ci, li] = ((kd ** 2).mean(dim=-1) * (kg ** 2).sum(dim=-1)).sum().item()
                FV[ci, li] = ((vd ** 2).mean(dim=-1) * (vg ** 2).sum(dim=-1)).sum().item()
            del out, logits, probs, y_samp, loss
            k_caps.clear(); v_caps.clear()
            torch.cuda.empty_cache()
            print(f"  chunk {ci+1}/{N_CHUNKS} done", flush=True)
    finally:
        for h in hooks:
            h.remove()
    return FK, FV


def centred_log2(gamma):
    x = np.log2(np.maximum(gamma, 1e-300))
    return x - x.mean()


def analyse_tensor(F, rng, n_trials=2000):
    """F: [16, L] per-chunk Fisher sums for one tensor (K or V)."""
    C, L = F.shape
    gamma_full = F.sum(axis=0)

    # sigma^2 by split-half covariance (disjoint 8+8 chunk halves)
    covs = []
    for _ in range(n_trials):
        perm = rng.permutation(C)
        uA = centred_log2(F[perm[: C // 2]].sum(axis=0))
        uB = centred_log2(F[perm[C // 2:]].sum(axis=0))
        covs.append(float(np.mean(uA * uB)))
    sigma2 = float(np.mean(covs))

    # tau^2 at deployed size (2 chunks) by split-half differences (2+2 disjoint)
    msds = []
    for _ in range(n_trials):
        perm = rng.permutation(C)
        uA = centred_log2(F[perm[:DEPLOY_CHUNKS]].sum(axis=0))
        uB = centred_log2(F[perm[DEPLOY_CHUNKS:2 * DEPLOY_CHUNKS]].sum(axis=0))
        msds.append(float(np.mean((uA - uB) ** 2)))
    tau2_1024 = float(np.mean(msds) / 2.0)
    tau2_full = tau2_1024 * DEPLOY_CHUNKS / C  # variance ~ 1/n_chunks

    # Direct subsample simulation at deployed size; oracle = all 16 chunks.
    u_full = centred_log2(gamma_full)
    off_oracle = 0.5 * u_full
    den = float(np.mean(gamma_full * 4.0 ** (-off_oracle)))
    p_grid = np.arange(0.0, 1.0001, 0.02)
    ratios = np.zeros(len(p_grid))
    n_sim = 500
    for _ in range(n_sim):
        idx = rng.choice(C, size=DEPLOY_CHUNKS, replace=False)
        u_hat = centred_log2(F[idx].sum(axis=0))
        # offsets[p, l] = (p/2) * u_hat_l ; distortion mean_l gamma_l 4^{-off}
        offs = 0.5 * p_grid[:, None] * u_hat[None, :]
        ratios += np.mean(gamma_full[None, :] * 4.0 ** (-offs), axis=1) / den
    ratios /= n_sim
    i_best = int(np.argmin(ratios))

    def ratio_at(p):
        j = int(round(p / 0.02))
        return float(ratios[j])

    return {
        "L": int(L),
        "sigma2_split_cov": sigma2,
        "tau2_1024": tau2_1024,
        "tau2_8192": float(tau2_full),
        "p_wiener_1024": float(sigma2 / (sigma2 + tau2_1024)) if sigma2 > 0 else None,
        "p_wiener_8192": float(sigma2 / (sigma2 + tau2_full)) if sigma2 > 0 else None,
        "p_sim_1024": float(p_grid[i_best]),
        "sim_ratio_at_0": ratio_at(0.0),
        "sim_ratio_at_0.5": ratio_at(0.5),
        "sim_ratio_at_1": ratio_at(1.0),
        "sim_curve": {f"{p:.2f}": float(r) for p, r in zip(p_grid, ratios)},
        "gamma_full_sum": gamma_full.tolist(),
        "per_chunk": F.tolist(),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(12345)
    out = {"protocol": {
        "seed": SEED, "chunk": CHUNK, "n_chunks": N_CHUNKS,
        "deploy_chunks": DEPLOY_CHUNKS,
        "tokens_offset": 16384,
        "note": "oracle gamma = sum over all 16 chunks (8192 tokens); "
                "first 2 chunks reproduce the track-3 1024-token estimate",
    }, "models": {}}
    specs = [("Qwen3-4B", QWEN3_MODEL_ID), ("Llama-3.1-8B", LLAMA31_MODEL_ID)]
    for mname, mid in specs:
        print(f"=== {mname} ({mid}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            mid, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        ).eval()
        nl = model.config.num_hidden_layers
        val_ids = torch.tensor(
            [load_wikitext_tokens(tok, 16384, N_CHUNKS * CHUNK)], dtype=torch.long, device=dev
        )
        torch.manual_seed(SEED)
        with torch.enable_grad():
            FK, FV = fisher_per_chunk(model, val_ids, nl)
        del val_ids, model
        gc.collect()
        torch.cuda.empty_cache()

        resK = analyse_tensor(FK, rng)
        resV = analyse_tensor(FV, rng)
        # pooled single-p simulation is per-tensor above; pooled Wiener from pooled moments
        s2 = 0.5 * (resK["sigma2_split_cov"] + resV["sigma2_split_cov"])
        t2 = 0.5 * (resK["tau2_1024"] + resV["tau2_1024"])
        pooled_sim = {}
        for pk in resK["sim_curve"]:
            pooled_sim[pk] = 0.5 * (resK["sim_curve"][pk] + resV["sim_curve"][pk])
        p_pool_sim = min(pooled_sim, key=pooled_sim.get)
        out["models"][mname] = {
            "num_layers": int(nl),
            "K": resK, "V": resV,
            "pooled": {
                "sigma2": float(s2), "tau2_1024": float(t2),
                "p_wiener_1024": float(s2 / (s2 + t2)),
                "p_sim_1024": float(p_pool_sim),
                "sim_ratio_at_0": pooled_sim["0.00"],
                "sim_ratio_at_0.5": pooled_sim["0.50"],
                "sim_ratio_at_1": pooled_sim["1.00"],
                "sim_ratio_min": float(pooled_sim[p_pool_sim]),
            },
        }
        print(json.dumps({
            "model": mname,
            "K": {k: resK[k] for k in ("sigma2_split_cov", "tau2_1024", "p_wiener_1024", "p_sim_1024")},
            "V": {k: resV[k] for k in ("sigma2_split_cov", "tau2_1024", "p_wiener_1024", "p_sim_1024")},
            "pooled": out["models"][mname]["pooled"],
        }, indent=2), flush=True)

    out["wall_s"] = round(time.time() - t0, 1)
    res_path = RES_DIR / "shrinkage_pstar_3090.json"
    res_path.write_text(json.dumps(out, indent=2))
    print(f"saved {res_path} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
