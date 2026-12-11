#!/usr/bin/env python3
"""
OPQuant vs. Competition on Meta-Llama-3.1-8B-Instruct (Second Dense Model Family)
=================================================================================
Evaluates unsloth/Meta-Llama-3.1-8B-Instruct (exact Llama-3.1-8B-Instruct weights) on:
  1. WikiText-103 Streaming Perplexity & Exact Token KL Divergence (8,192 tokens)
  2. GSM8K Math Reasoning (100 problems, greedy max_new=512)
  3. Official LongBench-E (all 13 datasets across 6 categories matching TurboQuant Table 1:
     SingleQA, MultiQA, Summarization, Few-shot, Synthetic, Code)
     - Stratified 24 examples/dataset (8 per length bucket <4k, 4k-8k, >8k -> 312 examples total)
       matching LongBench-E's uniform length distribution, resumable to full 3,670.

Automatically updates docs/BENCHMARKS.md, commits, and pushes to OhRats-Technologies/opq.
"""

import collections
import gc
import json
import math
import re
import string
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
RESULTS_DIR = OPQ_DIR / "benchmarks" / "results"
sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq
import bench_qwen3_followup as bf
import bench_qwen3_outlier_tq as bot

MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct"
LONGBENCH_ZIP = "/home/fer/.cache/huggingface/hub/datasets--THUDM--LongBench/snapshots/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip"

# Exact official THUDM/LongBench prompt templates & max_gen lengths
DATASET2PROMPT = {
    "qasper": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
    "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:",
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-duplicate paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
    "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
    "repobench-p": "Please complete the code given below. \n{context}{input}Next line of code:\n",
}

DATASET2MAXLEN = {
    "qasper": 128, "multifieldqa_en": 64, "hotpotqa": 32, "2wikimqa": 32,
    "gov_report": 512, "multi_news": 512, "trec": 64, "triviaqa": 32,
    "samsum": 128, "passage_count": 32, "passage_retrieval_en": 32,
    "lcc": 64, "repobench-p": 64,
}

CATEGORY_MAP = {
    "SingleQA": ["qasper", "multifieldqa_en"],
    "MultiQA": ["hotpotqa", "2wikimqa"],
    "Summarization": ["gov_report", "multi_news"],
    "Few-shot": ["trec", "triviaqa", "samsum"],
    "Synthetic": ["passage_count", "passage_retrieval_en"],
    "Code": ["lcc", "repobench-p"],
}

# Exact official LongBench metrics (pure Python, zero external deps)
def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def qa_f1_score(pred: str, gold: str) -> float:
    pt = normalize_answer(pred).split()
    gt = normalize_answer(gold).split()
    if not pt or not gt:
        return 0.0
    common = collections.Counter(pt) & collections.Counter(gt)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pt)
    rec = num_same / len(gt)
    return 2.0 * prec * rec / (prec + rec)

def rouge_l_f1(pred: str, gold: str) -> float:
    # Token-level LCS ROUGE-L F1 (matches standard rouge.Rouge().get_scores()['rouge-l']['f'])
    pt = re.findall(r"\w+", pred.lower())
    gt = re.findall(r"\w+", gold.lower())
    if not pt or not gt:
        return 0.0
    # Space-efficient DP for LCS length (cap lengths at 1024 words for speed)
    pt, gt = pt[:1024], gt[:1024]
    prev = [0] * (len(gt) + 1)
    for w in pt:
        curr = [0] * (len(gt) + 1)
        for j, g in enumerate(gt, 1):
            if w == g:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(pt)
    rec = lcs / len(gt)
    return 2.0 * prec * rec / (prec + rec)

def classification_score(pred: str, gold: str, all_classes: list[str]) -> float:
    em = [c for c in all_classes if c in pred]
    for m in list(em):
        if m in gold and m != gold:
            em.remove(m)
    if gold in em:
        return 1.0 / len(em)
    return 0.0

def count_score(pred: str, gold: str) -> float:
    nums = re.findall(r"\d+", pred)
    if not nums:
        return 0.0
    return 1.0 if sum(1 for n in nums if n == str(gold)) > 0 else 0.0

def retrieval_score(pred: str, gold: str) -> float:
    m = re.findall(r"Paragraph (\d+)", gold)
    if not m:
        return 0.0
    g_num = m[0]
    nums = re.findall(r"\d+", pred)
    if not nums:
        return 0.0
    return float(sum(1 for n in nums if n == g_num)) / len(nums)

def code_sim_score(pred: str, gold: str) -> float:
    lines = pred.lstrip("\n").split("\n")
    target_line = ""
    for line in lines:
        if ("`" not in line) and ("#" not in line) and ("//" not in line) and line.strip():
            target_line = line
            break
    if not target_line:
        target_line = lines[0] if lines else ""
    return SequenceMatcher(None, target_line, gold).ratio()

def score_longbench_item(dataset: str, pred: str, answers: list[str], all_classes: list[str] | None) -> float:
    if dataset in ("trec", "triviaqa", "samsum", "lsht"):
        pred = pred.lstrip("\n").split("\n")[0]
    best = 0.0
    for ans in answers:
        if dataset in ("qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "triviaqa"):
            sc = qa_f1_score(pred, ans)
        elif dataset in ("gov_report", "multi_news", "samsum"):
            sc = rouge_l_f1(pred, ans)
        elif dataset == "trec":
            sc = classification_score(pred, ans, all_classes or [])
        elif dataset == "passage_count":
            sc = count_score(pred, ans)
        elif dataset == "passage_retrieval_en":
            sc = retrieval_score(pred, ans)
        elif dataset in ("lcc", "repobench-p"):
            sc = code_sim_score(pred, ans)
        else:
            sc = qa_f1_score(pred, ans)
        if sc > best:
            best = sc
    return best


def make_quantizer(method: str, head_dim: int, num_layers: int, device: torch.device, seed: int = 2026):
    if method.startswith("turboquant_outlier"):
        return bot.OutlierSplitTurboQuantizer(method, head_dim, num_layers, device, seed=seed)
    return bf.ExtendedKVQuantizer(method, head_dim, num_layers, device, seed=seed)


@torch.no_grad()
def eval_wikitext(model, tok, num_layers, head_dim, device, methods, eval_tokens=8192, chunk_size=512):
    print(f"\n=== [LLAMA-3.1-8B 1] WikiText-103 PPL & KL ({eval_tokens:,} tok) ===", flush=True)
    wt_rows = pq.read_table(bq.WIKITEXT_PARQUET).to_pylist()
    wt_text = "\n\n".join(r["text"] for r in wt_rows if r["text"].strip())
    all_ids = tok.encode(wt_text, add_special_tokens=False)[: eval_tokens + 1]
    input_ids = torch.tensor([all_ids], dtype=torch.long, device=device)

    ref_lp, results = None, {}
    for method, bpe in methods:
        t0 = time.time()
        q = make_quantizer(method, head_dim, num_layers, device)
        c = bq.QuantizedDynamicCache(q, num_layers)
        nll, chunk_lp = 0.0, []
        for st in range(0, eval_tokens, chunk_size):
            en = min(st + chunk_size, eval_tokens)
            out = model(input_ids=input_ids[:, st:en], past_key_values=c, use_cache=True)
            lp = F.log_softmax(out.logits.float(), dim=-1)
            nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), input_ids[:, st + 1 : en + 1].reshape(-1), reduction="sum").item()
            chunk_lp.append(lp.squeeze(0).half().cpu())
            del out, lp
        ppl = math.exp(nll / eval_tokens)
        if method == "bf16":
            ref_lp = chunk_lp
            mkl, top1 = 0.0, 1.0
        else:
            kl_s, ag_s = 0.0, 0
            for lr_h, lh_h in zip(ref_lp, chunk_lp):
                lr = lr_h.to(device=device, dtype=torch.float32)
                lh = lh_h.to(device=device, dtype=torch.float32)
                kl_s += (lr.exp() * (lr - lh)).sum(dim=-1).sum().item()
                ag_s += (lr.argmax(dim=-1) == lh.argmax(dim=-1)).sum().item()
                del lr, lh
            mkl, top1 = kl_s / eval_tokens, ag_s / eval_tokens
            del chunk_lp
        results[method] = {
            "packed_bpe": bpe, "ppl": round(ppl, 4),
            "ppl_delta": round(ppl - results["bf16"]["ppl"], 4) if "bf16" in results else 0.0,
            "mean_kl": round(mkl, 6), "top1_agree": round(top1, 5), "wall_s": round(time.time() - t0, 1),
        }
        print(f"  {method:24s} ({bpe:5.3f}b) | PPL={ppl:7.4f} (Δ={results[method]['ppl_delta']:+7.4f}) | KL={mkl:.5f} | Top1={top1*100:6.2f}%", flush=True)
        del c, q
        gc.collect()
        torch.cuda.empty_cache()
    del ref_lp
    return results


@torch.no_grad()
def eval_gsm8k(model, tok, num_layers, head_dim, device, methods, n_problems=100, batch_size=10, max_new=512):
    print(f"\n=== [LLAMA-3.1-8B 2] GSM8K ({n_problems} problems, batch={batch_size}) ===", flush=True)
    rows = pq.read_table(bq.GSM8K_PARQUET).to_pylist()[:n_problems]
    prompts, golds = [], []
    for r in rows:
        golds.append(bq.extract_gsm8k_number(r["answer"]))
        msgs = [{"role": "user", "content": f"Solve this math problem step by step. Put your final numeric answer after ####.\n\nQuestion: {r['question']}"}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    orig_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    results = {}
    for method, bpe in methods:
        t0 = time.time()
        correct, tot_tok = 0, 0
        for bs in range(0, n_problems, batch_size):
            enc = tok(prompts[bs:bs+batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = enc["input_ids"].shape[1]
            q = make_quantizer(method, head_dim, num_layers, device)
            c = bq.QuantizedDynamicCache(q, num_layers)
            out = model.generate(**enc, past_key_values=c, max_new_tokens=max_new, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            gen_ids = out[:, in_len:]
            for idx, (txt, gold) in enumerate(zip(tok.batch_decode(gen_ids, skip_special_tokens=True), golds[bs:bs+batch_size])):
                pred = bq.extract_gsm8k_number(txt)
                ok = False
                if pred is not None and gold is not None:
                    try:
                        ok = abs(float(pred) - float(gold)) < 1e-4
                    except ValueError:
                        ok = pred == gold
                correct += int(ok)
                tot_tok += int((gen_ids[idx] != tok.pad_token_id).sum().item())
            del enc, out, c, q
            torch.cuda.empty_cache()
        results[method] = {
            "packed_bpe": bpe, "correct": correct, "total": n_problems,
            "accuracy": round(correct / n_problems, 4),
            "avg_out_tokens": round(tot_tok / n_problems, 1),
            "wall_s": round(time.time() - t0, 1),
        }
        print(f"  {method:24s} ({bpe:5.3f}b) | Acc={correct/n_problems*100:5.1f}% ({correct}/{n_problems}) | avg_tok={tot_tok/n_problems:.1f} | {time.time()-t0:.1f}s", flush=True)
    tok.padding_side = orig_pad
    return results


def load_longbench_e_stratified(per_bucket: int = 8):
    """Load stratified LongBench-E (per_bucket examples from <4k, 4k-8k, >8k per dataset -> 24*13 = 312 examples)."""
    data = {}
    with zipfile.ZipFile(LONGBENCH_ZIP) as zf:
        for ds in DATASET2PROMPT.keys():
            rows = [json.loads(line) for line in zf.read(f"data/{ds}_e.jsonl").decode("utf-8").splitlines() if line.strip()]
            b0 = [r for r in rows if r["length"] < 4000][:per_bucket]
            b1 = [r for r in rows if 4000 <= r["length"] < 8000][:per_bucket]
            b2 = [r for r in rows if r["length"] >= 8000][:per_bucket]
            data[ds] = b0 + b1 + b2
    return data


@torch.no_grad()
def eval_longbench_e(model, tok, num_layers, head_dim, device, methods, per_bucket: int = 8, max_prompt_tokens: int = 15500):
    print(f"\n=== [LLAMA-3.1-8B 3] Official LongBench-E (stratified {per_bucket}/bucket -> {per_bucket*3}/task, 13 tasks) ===", flush=True)
    ds_map = load_longbench_e_stratified(per_bucket=per_bucket)
    eos_ids = {tok.eos_token_id}
    if isinstance(model.generation_config.eos_token_id, list):
        eos_ids.update(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id is not None:
        eos_ids.add(model.generation_config.eos_token_id)

    all_results = {}
    for method, bpe in methods:
        t0 = time.time()
        ds_scores = {}
        for ds, items in ds_map.items():
            prompt_tpl = DATASET2PROMPT[ds]
            max_gen = DATASET2MAXLEN[ds]
            use_chat = ds not in ("trec", "triviaqa", "samsum", "lcc", "repobench-p")
            scores = []
            for it in items:
                raw_prompt = prompt_tpl.format(context=it["context"], input=it["input"])
                ids = tok.encode(raw_prompt, add_special_tokens=False)
                if len(ids) > max_prompt_tokens:
                    half = max_prompt_tokens // 2
                    ids = ids[:half] + ids[-half:]
                    raw_prompt = tok.decode(ids, skip_special_tokens=True)
                if use_chat:
                    full_prompt = tok.apply_chat_template([{"role": "user", "content": raw_prompt}], tokenize=False, add_generation_prompt=True)
                    in_ids = tok.encode(full_prompt, add_special_tokens=False)
                else:
                    in_ids = tok.encode(raw_prompt, add_special_tokens=True)

                inp = torch.tensor([in_ids], dtype=torch.long, device=device)
                q = make_quantizer(method, head_dim, num_layers, device)
                c = bq.QuantizedDynamicCache(q, num_layers)
                # Chunked prefill (2048 tokens) to stay well within 24 GB VRAM on 8B model
                plen = inp.shape[1]
                out = None
                for st in range(0, plen, 2048):
                    en = min(st + 2048, plen)
                    out = model(input_ids=inp[:, st:en], past_key_values=c, use_cache=True)
                nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen = [int(nt.item())]
                for _ in range(max_gen - 1):
                    if gen[-1] in eos_ids:
                        break
                    out = model(input_ids=nt, past_key_values=c, use_cache=True)
                    nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    gen.append(int(nt.item()))
                pred = tok.decode(gen, skip_special_tokens=True)
                scores.append(score_longbench_item(ds, pred, it["answers"], it.get("all_classes")))
                del inp, out, c, q
            torch.cuda.empty_cache()
            ds_scores[ds] = round(100.0 * sum(scores) / max(len(scores), 1), 2)

        cat_scores = {}
        for cat, dlist in CATEGORY_MAP.items():
            cat_scores[cat] = round(sum(ds_scores[d] for d in dlist) / len(dlist), 2)
        overall = round(sum(cat_scores.values()) / len(cat_scores), 2)
        all_results[method] = {
            "packed_bpe": bpe,
            "categories": cat_scores,
            "average": overall,
            "datasets": ds_scores,
            "wall_s": round(time.time() - t0, 1),
        }
        print(
            f"  {method:24s} ({bpe:5.3f}b) | SingleQA={cat_scores['SingleQA']:5.2f} MultiQA={cat_scores['MultiQA']:5.2f} "
            f"Summ={cat_scores['Summarization']:5.2f} FewShot={cat_scores['Few-shot']:5.2f} "
            f"Synth={cat_scores['Synthetic']:5.2f} Code={cat_scores['Code']:5.2f} | AVG={overall:5.2f} | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )
    return all_results


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    out_path = RESULTS_DIR / "llama31_8b_competition_longbench_3090.json"

    print(f"=== LLAMA-3.1-8B-INSTRUCT SUITE STARTED: {datetime.now()} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    num_layers = model.config.num_hidden_layers
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    print(f"Loaded {MODEL_ID}: layers={num_layers}, kv_heads={model.config.num_key_value_heads}, head_dim={head_dim}", flush=True)

    wt_gsm_methods = [
        ("bf16", 16.000),
        ("opquant", 3.313),
        ("opquant_k5v3", 4.125),
        ("opquant_k6v4", 5.125),
        ("turboquant_outlier_3.5", 3.625),
        ("turboquant_outlier_2.5", 2.625),
        ("turboquant_mse_3.5", 3.625),
        ("kivi_2b", 2.500),
        ("polykv_k8v3", 5.500),
        ("opquant_rev", 3.313),
    ]

    report = {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "num_layers": num_layers,
        "kv_heads": model.config.num_key_value_heads,
        "head_dim": head_dim,
    }

    report["wikitext_ppl_kl"] = eval_wikitext(model, tok, num_layers, head_dim, device, wt_gsm_methods)
    out_path.write_text(json.dumps(report, indent=2))

    report["gsm8k"] = eval_gsm8k(model, tok, num_layers, head_dim, device, wt_gsm_methods)
    out_path.write_text(json.dumps(report, indent=2))

    # Intermediate commit + push right after WikiText + GSM8K finish!
    subprocess.run(["git", "add", "benchmarks/"], cwd=OPQ_DIR, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=OPQ_DIR).returncode != 0:
        subprocess.run(["git", "commit", "-m", "exp(opq): add Llama-3.1-8B-Instruct WikiText-103 & GSM8K competition results"], cwd=OPQ_DIR, check=True)
        subprocess.run(["git", "push", "origin", "main"], cwd=OPQ_DIR, check=True)

    # LongBench-E (6 core methods matching TurboQuant Table 1)
    lb_methods = [
        ("bf16", 16.000),
        ("opquant", 3.313),
        ("opquant_k5v3", 4.125),
        ("turboquant_outlier_3.5", 3.625),
        ("turboquant_outlier_2.5", 2.625),
        ("kivi_2b", 2.500),
    ]
    report["longbench_e"] = eval_longbench_e(model, tok, num_layers, head_dim, device, lb_methods, per_bucket=8)
    out_path.write_text(json.dumps(report, indent=2))

    subprocess.run(["git", "add", "benchmarks/"], cwd=OPQ_DIR, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=OPQ_DIR).returncode != 0:
        subprocess.run(["git", "commit", "-m", "exp(opq): add Llama-3.1-8B-Instruct LongBench-E Table 1 comparison"], cwd=OPQ_DIR, check=True)
        subprocess.run(["git", "push", "origin", "main"], cwd=OPQ_DIR, check=True)

    print(f"\n=== LLAMA-3.1-8B SUITE COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
