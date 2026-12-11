#!/usr/bin/env python3
"""
STAGE 2 (HELD-OUT TEST VERIFICATION): Evaluates Stage-1 Preregistered Predictions
=================================================================================
- Loads the already-committed `gamma_preregistered_predictions.json` and logs its git SHA.
- Evaluates ALL splits on DISJOINT WikiText-103 `test` split (4,096 tokens = 16 x 256-token chunks).
- Computes 16-chunk paired bootstrap 95% CIs (seed=2026, 10,000 resamples) to distinguish
  statistically significant wins from ties.
- Evaluates the preregistered 3-outcome verdict strictly on the SOLE primary predictor (`gamma_42`),
  reporting exact hits AND 95%-CI tie hits for `gamma_42`, Null 1 (symmetric), and Null 2 (fixed 2-bit gap),
  within-cell Spearman rho (averaged across the 12 cells, never pooled raw KLs), and non-anchor
  KL ratio error vs. a fixed `gamma = 16` (constant 2-bit gap) surrogate.
"""

import gc
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
PRED_PATH = OPQ_DIR / "benchmarks" / "results" / "gamma_preregistered_predictions.json"
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "gamma_verified_test_results_3090.json"
WT_TEST = Path("/home/fer/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/test-00000-of-00001.parquet")

sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq
from bench_predictive_gamma_law import GeneralSplitQuantizer

B6_SPECS = [("K2/V4", "split_k2_v4", 2, 4), ("K3/V3", "split_k3_v3", 3, 3), ("K4/V2", "split_k4_v2", 4, 2)]
B8_SPECS = [("K3/V5", "split_k3_v5", 3, 5), ("K4/V4", "split_k4_v4", 4, 4), ("K5/V3", "split_k5_v3", 5, 3), ("K6/V2", "split_k6_v2", 6, 2)]
EXTRA_SPECS = [("K4(q4_0)/V2", "k4q40_v2"), ("K3(blk32)/V3(blk32)", "sym_k3blk32_v3blk32")]


def spearman_rho(x, y):
    rx = np.argsort(np.argsort(np.asarray(x, dtype=np.float64))).astype(np.float64)
    ry = np.argsort(np.argsort(np.asarray(y, dtype=np.float64))).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


@torch.no_grad()
def eval_test_chunked(model, input_ids, spec, hd, nl, device, ref_lp=None, chunk=256):
    seq_len = input_ids.shape[1] - 1
    q = GeneralSplitQuantizer(spec, hd, device)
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
        return ppl, 0.0, 1.0, np.zeros(len(clp), dtype=np.float64), clp
    chunk_kls = []
    ag = 0
    for lrh, lhh in zip(ref_lp, clp):
        lr = lrh.to(device=device, dtype=torch.float32)
        lh = lhh.to(device=device, dtype=torch.float32)
        chunk_kls.append(float((lr.exp() * (lr - lh)).sum(dim=-1).mean().item()))
        ag += int((lr.argmax(dim=-1) == lh.argmax(dim=-1)).sum().item())
        del lr, lh
    del clp, c, q
    torch.cuda.empty_cache()
    ck = np.array(chunk_kls, dtype=np.float64)
    return ppl, float(ck.mean()), ag / seq_len, ck, None


def paired_ci_diff(ck_a: np.ndarray, ck_b: np.ndarray, seed: int = 2026, n_boot: int = 10000):
    rng = np.random.default_rng(seed)
    diffs = ck_a - ck_b
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    pred_data = json.loads(PRED_PATH.read_text())
    git_sha = subprocess.check_output(["git", "-C", str(OPQ_DIR), "rev-parse", "HEAD"], text=True).strip()
    print(f"=== STAGE 2: HELD-OUT TEST VERIFICATION (git HEAD={git_sha[:8]}) {datetime.now()} ===", flush=True)

    test_rows = pq.read_table(WT_TEST).to_pylist()
    test_text = "\n\n".join(r["text"] for r in test_rows if r["text"].strip())

    results = {}
    cell_rhos_42, cell_rhos_emp, cell_rhos_fix16 = [], [], []
    non_anchor_rel_err_42, non_anchor_rel_err_emp, non_anchor_rel_err_fix16 = [], [], []

    for short_name, pinfo in pred_data["models"].items():
        repo_id = pinfo["repo_id"]
        tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        )
        model.eval()
        nl, hd = pinfo["L"], pinfo["D"]
        print(f"\n>>> [TEST 4K] {short_name} ({pinfo['transform']})", flush=True)

        test_ids = torch.tensor([tok.encode(test_text, add_special_tokens=False)[:4097]], dtype=torch.long, device=device)
        bf16_ppl, _, _, _, test_ref = eval_test_chunked(model, test_ids, "bf16", hd, nl, device)

        splits_out = {"bf16": {"ppl": round(bf16_ppl, 4), "mean_kl": 0.0, "top1_agree": 1.0}}
        chunk_kls = {}
        for item in [(l, s) for l, s, _, _ in B6_SPECS + B8_SPECS] + EXTRA_SPECS:
            label, sp = item
            ppl, mkl, top1, ck, _ = eval_test_chunked(model, test_ids, sp, hd, nl, device, ref_lp=test_ref)
            splits_out[label] = {
                "ppl": round(ppl, 4),
                "mean_kl": round(mkl, 6),
                "se_kl_16chunk": round(float(ck.std(ddof=1) / math.sqrt(len(ck))), 6),
                "top1_agree": round(top1, 5),
            }
            chunk_kls[label] = ck
            print(f"    {label:20s} | PPL={ppl:8.4f} | KL={mkl:.5f} +/- {splits_out[label]['se_kl_16chunk']:.5f} | Top1={top1*100:6.2f}%", flush=True)

        del test_ref, test_ids, model, tok
        gc.collect()
        torch.cuda.empty_cache()

        gamma_42 = float(pinfo["estimates"]["gamma_42"])
        ver = {}
        for bname, specs, sym_lbl, fix_lbl, pkey42, pkey43, pkey_emp, rkey42, rkey_emp in [
            ("B6", B6_SPECS, "K3/V3", "K4/V2", "B6_gamma42", "B6_gamma43", "B6_emp_slope", "predicted_ratios_B6_42", "predicted_ratios_B6_emp"),
            ("B8", B8_SPECS, "K4/V4", "K5/V3", "B8_gamma42", "B8_gamma43", "B8_emp_slope", "predicted_ratios_B8_42", "predicted_ratios_B8_emp"),
        ]:
            labels = [lbl for lbl, _, _, _ in specs]
            emp_best = min(labels, key=lambda l: splits_out[l]["mean_kl"])
            pred42 = pinfo["preregistered_predictions"][pkey42]
            pred43 = pinfo["preregistered_predictions"][pkey43]
            pred_emp = pinfo["preregistered_predictions"][pkey_emp]

            ties = [emp_best]
            ci_vs_best = {}
            for lbl in labels:
                if lbl == emp_best:
                    ci_vs_best[lbl] = [0.0, 0.0]
                else:
                    md, lo, hi = paired_ci_diff(chunk_kls[lbl], chunk_kls[emp_best])
                    ci_vs_best[lbl] = [round(lo, 6), round(hi, 6)]
                    if lo <= 0.0 <= hi:
                        ties.append(lbl)

            # Within-cell ratios relative to EACH CELL'S EMPIRICAL BEST (excluding the trivial 1.0 anchor)
            meas_best_kl = splits_out[emp_best]["mean_kl"]
            meas_vs_best = {lbl: splits_out[lbl]["mean_kl"] / max(meas_best_kl, 1e-12) for lbl in labels}

            pr42_raw = pinfo["preregistered_predictions"][rkey42]
            premp_raw = pinfo["preregistered_predictions"][rkey_emp]
            # Re-normalize predicted ratios to emp_best for exact apple-to-apple comparison against fixed gamma=16
            pr42_vs_best = {lbl: pr42_raw[lbl] / max(pr42_raw[emp_best], 1e-12) for lbl in labels}
            premp_vs_best = {lbl: premp_raw[lbl] / max(premp_raw[emp_best], 1e-12) for lbl in labels}
            fix16_raw = {lbl: 16.0 * (4.0 ** (-bk)) + (4.0 ** (-bv)) for lbl, _, bk, bv in specs}
            fix16_vs_best = {lbl: fix16_raw[lbl] / max(fix16_raw[emp_best], 1e-12) for lbl in labels}

            # Within-cell Spearman rho (never pooled across budgets/models!)
            rho_42 = spearman_rho([pr42_raw[l] for l in labels], [splits_out[l]["mean_kl"] for l in labels])
            rho_emp = spearman_rho([premp_raw[l] for l in labels], [splits_out[l]["mean_kl"] for l in labels])
            rho_fix16 = spearman_rho([fix16_raw[l] for l in labels], [splits_out[l]["mean_kl"] for l in labels])
            cell_rhos_42.append(rho_42)
            cell_rhos_emp.append(rho_emp)
            cell_rhos_fix16.append(rho_fix16)

            # Non-anchor relative errors (excluding emp_best where both = 1.0 identically)
            for lbl in labels:
                if lbl == emp_best:
                    continue
                mval = meas_vs_best[lbl]
                non_anchor_rel_err_42.append(abs(pr42_vs_best[lbl] - mval) / max(mval, 1e-9))
                non_anchor_rel_err_emp.append(abs(premp_vs_best[lbl] - mval) / max(mval, 1e-9))
                non_anchor_rel_err_fix16.append(abs(fix16_vs_best[lbl] - mval) / max(mval, 1e-9))

            ver[bname] = {
                "emp_best": emp_best,
                "stat_ties_95ci": ties,
                "ci_vs_best": ci_vs_best,
                "pred_gamma42": pred42,
                "hit_exact_42": pred42 == emp_best,
                "hit_or_tie_42": pred42 in ties,
                "regret_gamma42": round(splits_out[pred42]["mean_kl"] / max(meas_best_kl, 1e-12), 4),
                "null1_sym_exact": sym_lbl == emp_best,
                "null1_sym_hit_or_tie": sym_lbl in ties,
                "regret_null1_sym": round(splits_out[sym_lbl]["mean_kl"] / max(meas_best_kl, 1e-12), 4),
                "null2_fix2b_exact": fix_lbl == emp_best,
                "null2_fix2b_hit_or_tie": fix_lbl in ties,
                "regret_null2_fix2b": round(splits_out[fix_lbl]["mean_kl"] / max(meas_best_kl, 1e-12), 4),
                "secondary_pred_gamma43": pred43,
                "secondary_hit_or_tie_43": pred43 in ties,
                "secondary_regret_gamma43": round(splits_out[pred43]["mean_kl"] / max(meas_best_kl, 1e-12), 4),
                "secondary_pred_emp_slope": pred_emp,
                "secondary_hit_or_tie_emp": pred_emp in ties,
                "secondary_regret_emp_slope": round(splits_out[pred_emp]["mean_kl"] / max(meas_best_kl, 1e-12), 4),
                "within_cell_rho_42": round(rho_42, 4),
                "within_cell_rho_fix16": round(rho_fix16, 4),
                "meas_ratios_vs_emp_best": {l: round(v, 4) for l, v in meas_vs_best.items()},
                "pred42_ratios_vs_emp_best": {l: round(v, 4) for l, v in pr42_vs_best.items()},
                "fix16_ratios_vs_emp_best": {l: round(v, 4) for l, v in fix16_vs_best.items()},
            }
            print(
                f"  [VER {short_name} {bname}] pred42={pred42} emp={emp_best} ties={ties} | "
                f"regret: pred42={ver[bname]['regret_gamma42']:.3f}x, sym={ver[bname]['regret_null1_sym']:.2f}x, "
                f"fix2b={ver[bname]['regret_null2_fix2b']:.3f}x | rho42={rho_42:.2f}",
                flush=True,
            )

        md_b32, lo_b32, hi_b32 = paired_ci_diff(chunk_kls["K4(q4_0)/V2"], chunk_kls["K3(blk32)/V3(blk32)"])
        ver["block32_check"] = {
            "k4q40_v2_kl": splits_out["K4(q4_0)/V2"]["mean_kl"],
            "sym_k3blk32_kl": splits_out["K3(blk32)/V3(blk32)"]["mean_kl"],
            "ratio_sym_over_opq": round(splits_out["K3(blk32)/V3(blk32)"]["mean_kl"] / max(splits_out["K4(q4_0)/V2"]["mean_kl"], 1e-12), 3),
            "diff_opq_minus_sym_95ci": [round(lo_b32, 6), round(hi_b32, 6)],
        }
        results[short_name] = {"splits_test_4k": splits_out, "verification": ver}

    checks = [results[m]["verification"][b] for m in results for b in ("B6", "B8")]
    g42_exact = sum(int(c["hit_exact_42"]) for c in checks)
    g42_tie = sum(int(c["hit_or_tie_42"]) for c in checks)
    sym_exact = sum(int(c["null1_sym_exact"]) for c in checks)
    sym_tie = sum(int(c["null1_sym_hit_or_tie"]) for c in checks)
    fix_exact = sum(int(c["null2_fix2b_exact"]) for c in checks)
    fix_tie = sum(int(c["null2_fix2b_hit_or_tie"]) for c in checks)

    mean_reg_42 = float(np.mean([c["regret_gamma42"] for c in checks]))
    max_reg_42 = float(np.max([c["regret_gamma42"] for c in checks]))
    mean_reg_sym = float(np.mean([c["regret_null1_sym"] for c in checks]))
    max_reg_sym = float(np.max([c["regret_null1_sym"] for c in checks]))
    mean_reg_fix = float(np.mean([c["regret_null2_fix2b"] for c in checks]))
    max_reg_fix = float(np.max([c["regret_null2_fix2b"] for c in checks]))

    med_err_42 = float(np.median(non_anchor_rel_err_42))
    med_err_emp = float(np.median(non_anchor_rel_err_emp))
    med_err_fix16 = float(np.median(non_anchor_rel_err_fix16))

    cond_a = (g42_tie >= 10) and (g42_exact >= 8)
    cond_b = (mean_reg_42 < mean_reg_sym) and (max_reg_42 < max_reg_sym)
    worse_than_fix = mean_reg_42 > mean_reg_fix + 1e-6
    beats_fix = (mean_reg_42 < mean_reg_fix - 1e-6) or (max_reg_42 < max_reg_fix - 1e-6) or (med_err_42 < med_err_fix16 - 1e-4)

    if (not cond_a) or (not cond_b) or worse_than_fix:
        verdict = "FALSIFIED"
    elif beats_fix:
        verdict = "PASS_ADAPTIVE"
    else:
        verdict = "INCONCLUSIVE_VS_FIXED_GAP"

    summary = {
        "preregistered_commit_sha": git_sha,
        "verified_at_utc": datetime.utcnow().isoformat() + "Z",
        "preregistered_verdict": verdict,
        "n_models": len(results),
        "n_checks": len(checks),
        "primary_gamma42": {
            "exact_hits": g42_exact,
            "hit_or_tie_95ci": g42_tie,
            "mean_regret": round(mean_reg_42, 4),
            "max_regret": round(max_reg_42, 4),
            "mean_within_cell_spearman_rho": round(float(np.mean(cell_rhos_42)), 4),
            "median_non_anchor_ratio_rel_err": round(med_err_42, 4),
        },
        "null1_symmetric": {
            "exact_hits": sym_exact,
            "hit_or_tie_95ci": sym_tie,
            "mean_regret": round(mean_reg_sym, 4),
            "max_regret": round(max_reg_sym, 4),
        },
        "null2_fixed_2bit_gap": {
            "exact_hits": fix_exact,
            "hit_or_tie_95ci": fix_tie,
            "mean_regret": round(mean_reg_fix, 4),
            "max_regret": round(max_reg_fix, 4),
            "mean_within_cell_spearman_rho_gamma16": round(float(np.mean(cell_rhos_fix16)), 4),
            "median_non_anchor_ratio_rel_err_gamma16": round(med_err_fix16, 4),
        },
        "secondary_diagnostics": {
            "gamma43_hit_or_tie": sum(int(c["secondary_hit_or_tie_43"]) for c in checks),
            "gamma43_mean_regret": round(float(np.mean([c["secondary_regret_gamma43"] for c in checks])), 4),
            "emp_slope_hit_or_tie": sum(int(c["secondary_hit_or_tie_emp"]) for c in checks),
            "emp_slope_mean_regret": round(float(np.mean([c["secondary_regret_emp_slope"] for c in checks])), 4),
            "emp_slope_mean_within_cell_rho": round(float(np.mean(cell_rhos_emp)), 4),
            "emp_slope_median_non_anchor_ratio_rel_err": round(med_err_emp, 4),
        },
        "wall_min": round((time.time() - t0) / 60.0, 2),
    }

    OUT_PATH.write_text(json.dumps({"summary": summary, "models": results}, indent=2))
    print(f"\n=== STAGE 2 COMPLETE: VERDICT = {verdict} ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
