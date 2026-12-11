#!/usr/bin/env python3
"""
STAGE 1 (PREREGISTRATION ONLY): Multi-Model Zero-Shot Gamma Calibration & Prediction
====================================================================================
STRICT ZERO-LEAKAGE PROTOCOL:
  - Reads ONLY WikiText-103 `validation` split (2,048 tokens). NEVER touches `test`.
  - Runs 4 isolated single-tensor probes per model:
      K3 (V=BF16), K4 (V=BF16), V2 (K=BF16), V3 (K=BF16)
  - Directly tests the 4^-b scaling assumption via empirical bit-decay slopes:
      beta_K = log2(KL_K3 / KL_K4),   beta_V = log2(KL_V2 / KL_V3)   (theory: 2.0)
  - Computes gamma_hat under:
      (a) Canonical 2-probe 4^-b law (K4, V2): gamma_42 = 16 * KL_K4 / KL_V2
      (b) Small-noise 2-probe 4^-b law (K4, V3): gamma_43 = 4 * KL_K4 / KL_V3
      (c) Empirical-slope 4-probe law: KL_hat(bK, bV) = AK_emp * 2^(-beta_K * bK) + AV_emp * 2^(-beta_V * bV)
  - Freezes explicit predictions BEFORE Stage 2 runs:
      * Predicted winning split at B=6 (3.125 bpe: K2/V4, K3/V3, K4/V2)
      * Predicted winning split at B=8 (4.125 bpe: K3/V5, K4/V4, K5/V3, K6/V2)
      * Predicted quantitative KL ratios between EVERY split and the predicted winner
      * Exact orthogonal transform used per model (FWHT-128, FWHT-64, or 3x FWHT-32)
      * Explicit preregistered pass/fail rule and Null 1 (symmetric) / Null 2 (fixed 2-bit gap) comparisons.
This JSON artifact is committed and pushed to git BEFORE Stage 2 executes.
"""

import gc
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "gamma_preregistered_predictions.json"
WT_VAL = Path("/home/fer/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/validation-00000-of-00001.parquet")

sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq
from bench_predictive_gamma_law import GeneralSplitQuantizer, eval_kl_ppl, predict_best_split

MODELS = [
    ("Qwen3-4B-Instruct", "Qwen/Qwen3-4B-Instruct-2507"),
    ("Qwen2.5-3B", "Qwen/Qwen2.5-3B"),
    ("Llama-3.1-8B-Instruct", "unsloth/Meta-Llama-3.1-8B-Instruct"),
    ("Mistral-7B-Instruct-v0.3", "mistralai/Mistral-7B-Instruct-v0.3"),
    ("SmolLM2-1.7B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    ("Phi-3.5-mini-instruct", "microsoft/Phi-3.5-mini-instruct"),
]

B6_CANDS = [(2, 4), (3, 3), (4, 2)]
B8_CANDS = [(3, 5), (4, 4), (5, 3), (6, 2)]


def transform_name(head_dim: int) -> str:
    if (head_dim & (head_dim - 1)) == 0:
        return f"FWHT-{head_dim} (exact full-head)"
    tile = 1
    while (head_dim % (tile * 2)) == 0:
        tile *= 2
    return f"{head_dim // tile}x FWHT-{tile} (block-tiled, non-pow2 D={head_dim})"


class FourProbeQuantizer(GeneralSplitQuantizer):
    def quantize_chunk(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int):
        if self.spec == "probe_K3":
            dt = k.dtype
            kh = self._lm_head(k.float() @ self.H, 3) @ self.H
            return kh.to(dt), v
        return super().quantize_chunk(k, v, layer_idx)


@torch.no_grad()
def eval_probe(model, input_ids, spec, hd, nl, device, ref_lp=None, chunk=512):
    seq_len = input_ids.shape[1] - 1
    q = FourProbeQuantizer(spec, hd, device)
    c = bq.QuantizedDynamicCache(q, nl)
    nll = 0.0
    clp = []
    for st in range(0, seq_len, chunk):
        en = min(st + chunk, seq_len)
        out = model(input_ids=input_ids[:, st:en], past_key_values=c, use_cache=True)
        lp = F.log_softmax(out.logits.float(), dim=-1)
        nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), input_ids[:, st + 1:en + 1].reshape(-1), reduction="sum").item()
        clp.append(lp.squeeze(0).half().cpu())
        del out, lp
    ppl = math.exp(nll / seq_len)
    if ref_lp is None:
        del c, q
        torch.cuda.empty_cache()
        return ppl, 0.0, clp
    ks = 0.0
    for lrh, lhh in zip(ref_lp, clp):
        lr = lrh.to(device=device, dtype=torch.float32)
        lh = lhh.to(device=device, dtype=torch.float32)
        ks += (lr.exp() * (lr - lh)).sum(dim=-1).sum().item()
        del lr, lh
    del clp, c, q
    torch.cuda.empty_cache()
    return ppl, ks / seq_len, None


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    print(f"=== STAGE 1: PREREGISTERING GAMMA PREDICTIONS (VAL SPLIT ONLY) {datetime.now()} ===", flush=True)

    val_rows = pq.read_table(WT_VAL).to_pylist()
    val_text = "\n\n".join(r["text"] for r in val_rows if r["text"].strip())

    protocol = {
        "preregistered_at_utc": datetime.utcnow().isoformat() + "Z",
        "calibration_dataset": "WikiText-103 validation split (first 2,048 tokens)",
        "test_dataset_reserved": "WikiText-103 test split (first 4,096 tokens, 16x256-token chunks for paired bootstrap CIs)",
        "primary_predictor": "2-probe 4^-b law from (K4, V2): gamma_42 = 16 * KL(K4,V_BF16) / KL(K_BF16,V2); delta_b* = 0.5 * log2(gamma_42)",
        "secondary_predictors": [
            "Small-noise 2-probe 4^-b law from (K4, V3): gamma_43 = 4 * KL(K4,V_BF16) / KL(K_BF16,V3)",
            "Empirical-slope 4-probe law: AK*2^(-beta_K*bK) + AV*2^(-beta_V*bV) fitted from (K3,K4,V2,V3)",
        ],
        "null_baselines": {
            "null_1_symmetric": {"B6": "K3/V3", "B8": "K4/V4"},
            "null_2_fixed_2bit_gap": {"B6": "K4/V2", "B8": "K5/V3"},
        },
        "pass_fail_criteria": {
            "sole_primary_predictor": "gamma_42 (2-probe 4^-b law from K4 & V2). gamma_43 and emp_slope are strictly secondary diagnostics and do NOT count toward primary pass/fail.",
            "three_outcome_verdict_rule": {
                "PASS_ADAPTIVE": "Primary predictor gamma_42 achieves (a) >= 10/12 hit-or-tie AND >= 8/12 strict Top-1 exact hits, (b) strictly lower mean & max regret than Null 1 (symmetric), AND (c) strictly lower mean or max regret than Null 2 (fixed 2-bit gap) OR strictly lower median relative error on within-cell non-anchor KL ratios than a fixed gamma=16 (2-bit gap) surrogate.",
                "INCONCLUSIVE_VS_FIXED_GAP": "Primary predictor gamma_42 meets (a) and (b) (beating symmetric) but ties Null 2 (fixed 2-bit gap) on both split regret and within-cell ratio error because tested models fall in a homogeneous ~2-bit-gap regime.",
                "FALSIFIED": "Primary predictor gamma_42 fails (a) (< 10/12 hit-or-tie or < 8/12 exact hits), OR fails (b) (loses to symmetric), OR has strictly worse mean regret than Null 2 (fixed 2-bit gap)."
            },
            "within_cell_ratio_metric": "Compute Spearman rho WITHIN each of the 12 (model, budget) cells and average (never pooled raw KLs across budgets/models), and compute median relative error on the 30 non-anchor within-cell KL ratios (KL_split / KL_cell_best, excluding the trivial 1.0 anchor per cell), comparing gamma_42 directly against a fixed gamma=16 surrogate.",
            "tie_transparency": "Report BOTH strict Top-1 exact hits AND 95%-CI tie-inclusive hits for gamma_42, Null 1 (symmetric), and Null 2 (fixed 2-bit gap) side by side.",
            "slope_audit": "Report empirical decay exponents (beta_K, beta_V) vs theoretical 2.0 (4^-b) across all 6 models."
        },
    }

    preds = {}
    for short_name, repo_id in MODELS:
        tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        )
        model.eval()
        cfg = model.config
        nl = cfg.num_hidden_layers
        hd = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
        hq = cfg.num_attention_heads
        hkv = getattr(cfg, "num_key_value_heads", hq)
        has_qk_norm = any("q_norm" in n or "k_norm" in n for n, _ in model.named_modules())
        tf_name = transform_name(hd)

        val_ids = torch.tensor([tok.encode(val_text, add_special_tokens=False)[:2049]], dtype=torch.long, device=device)
        t_c = time.perf_counter()
        bf16_ppl, _, val_ref = eval_probe(model, val_ids, "bf16", hd, nl, device)
        _, kl_k3, _ = eval_probe(model, val_ids, "probe_K3", hd, nl, device, ref_lp=val_ref)
        _, kl_k4, _ = eval_probe(model, val_ids, "probe_K4", hd, nl, device, ref_lp=val_ref)
        _, kl_v2, _ = eval_probe(model, val_ids, "probe_V2", hd, nl, device, ref_lp=val_ref)
        _, kl_v3, _ = eval_probe(model, val_ids, "probe_V3", hd, nl, device, ref_lp=val_ref)
        cal_s = time.perf_counter() - t_c

        del val_ref, val_ids, model, tok
        gc.collect()
        torch.cuda.empty_cache()

        # Empirical bit-decay slopes (4^-b predicts beta = 2.0)
        beta_K = math.log2(max(kl_k3, 1e-12) / max(kl_k4, 1e-12))
        beta_V = math.log2(max(kl_v2, 1e-12) / max(kl_v3, 1e-12))

        # 4^-b estimates
        AK_42, AV_42 = kl_k4 * (4.0 ** 4), kl_v2 * (4.0 ** 2)
        gamma_42 = AK_42 / max(AV_42, 1e-12)
        delta_b_42 = 0.5 * math.log2(max(gamma_42, 1e-9))

        AK_43, AV_43 = kl_k4 * (4.0 ** 4), kl_v3 * (4.0 ** 3)
        gamma_43 = AK_43 / max(AV_43, 1e-12)
        delta_b_43 = 0.5 * math.log2(max(gamma_43, 1e-9))

        # Empirical-slope model anchored at (K4, V3)
        AK_emp = kl_k4 * (2.0 ** (beta_K * 4.0))
        AV_emp = kl_v3 * (2.0 ** (beta_V * 3.0))

        def pred_kl_42(bk, bv):
            return AK_42 * (4.0 ** (-bk)) + AV_42 * (4.0 ** (-bv))

        def pred_kl_43(bk, bv):
            return AK_43 * (4.0 ** (-bk)) + AV_43 * (4.0 ** (-bv))

        def pred_kl_emp(bk, bv):
            return AK_emp * (2.0 ** (-beta_K * bk)) + AV_emp * (2.0 ** (-beta_V * bv))

        pred_b6_42 = predict_best_split(delta_b_42, B6_CANDS)
        pred_b8_42 = predict_best_split(delta_b_42, B8_CANDS)
        pred_b6_43 = predict_best_split(delta_b_43, B6_CANDS)
        pred_b8_43 = predict_best_split(delta_b_43, B8_CANDS)
        pred_b6_emp = min(B6_CANDS, key=lambda kv: pred_kl_emp(kv[0], kv[1]))
        pred_b8_emp = min(B8_CANDS, key=lambda kv: pred_kl_emp(kv[0], kv[1]))

        # Quantitative predicted KL ratios relative to predicted winner (Theorem 1 test!)
        base_b6 = pred_kl_42(*pred_b6_42)
        base_b8 = pred_kl_42(*pred_b8_42)
        base_b6_emp = pred_kl_emp(*pred_b6_emp)
        base_b8_emp = pred_kl_emp(*pred_b8_emp)

        ratios_b6_42 = {f"K{bk}/V{bv}": round(pred_kl_42(bk, bv) / base_b6, 4) for bk, bv in B6_CANDS}
        ratios_b8_42 = {f"K{bk}/V{bv}": round(pred_kl_42(bk, bv) / base_b8, 4) for bk, bv in B8_CANDS}
        ratios_b6_emp = {f"K{bk}/V{bv}": round(pred_kl_emp(bk, bv) / base_b6_emp, 4) for bk, bv in B6_CANDS}
        ratios_b8_emp = {f"K{bk}/V{bv}": round(pred_kl_emp(bk, bv) / base_b8_emp, 4) for bk, bv in B8_CANDS}

        preds[short_name] = {
            "repo_id": repo_id,
            "arch": cfg.architectures[0] if getattr(cfg, "architectures", None) else cfg.model_type,
            "L": nl, "Hq": hq, "Hkv": hkv, "D": hd,
            "has_qk_norm": has_qk_norm,
            "transform": tf_name,
            "val_bf16_ppl": round(bf16_ppl, 4),
            "cal_wall_s": round(cal_s, 2),
            "probes_val_2k": {
                "kl_k3": round(kl_k3, 6),
                "kl_k4": round(kl_k4, 6),
                "kl_v2": round(kl_v2, 6),
                "kl_v3": round(kl_v3, 6),
                "beta_K_emp": round(beta_K, 3),
                "beta_V_emp": round(beta_V, 3),
            },
            "estimates": {
                "gamma_42": round(gamma_42, 3),
                "delta_b_42": round(delta_b_42, 3),
                "gamma_43": round(gamma_43, 3),
                "delta_b_43": round(delta_b_43, 3),
            },
            "preregistered_predictions": {
                "B6_gamma42": f"K{pred_b6_42[0]}/V{pred_b6_42[1]}",
                "B8_gamma42": f"K{pred_b8_42[0]}/V{pred_b8_42[1]}",
                "B6_gamma43": f"K{pred_b6_43[0]}/V{pred_b6_43[1]}",
                "B8_gamma43": f"K{pred_b8_43[0]}/V{pred_b8_43[1]}",
                "B6_emp_slope": f"K{pred_b6_emp[0]}/V{pred_b6_emp[1]}",
                "B8_emp_slope": f"K{pred_b8_emp[0]}/V{pred_b8_emp[1]}",
                "predicted_ratios_B6_42": ratios_b6_42,
                "predicted_ratios_B8_42": ratios_b8_42,
                "predicted_ratios_B6_emp": ratios_b6_emp,
                "predicted_ratios_B8_emp": ratios_b8_emp,
            },
        }
        print(
            f"  [{short_name:26s}] ({tf_name:24s}) | beta_K={beta_K:.2f}, beta_V={beta_V:.2f} | "
            f"gamma42={gamma_42:6.2f} (db={delta_b_42:+.2f}b) -> B6={preds[short_name]['preregistered_predictions']['B6_gamma42']}, "
            f"B8={preds[short_name]['preregistered_predictions']['B8_gamma42']} | "
            f"gamma43={gamma_43:6.2f} (db={delta_b_43:+.2f}b) | {cal_s:.1f}s",
            flush=True,
        )

    out = {"protocol": protocol, "models": preds, "wall_min": round((time.time() - t0) / 60.0, 2)}
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Stage 1 preregistered predictions to {OUT_PATH} in {out['wall_min']} min.", flush=True)


if __name__ == "__main__":
    main()
