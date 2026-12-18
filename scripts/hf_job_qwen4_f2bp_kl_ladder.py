# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.10.0",
#   "triton",
#   "safetensors",
#   "huggingface_hub",
#   "transformers @ git+https://github.com/huggingface/transformers.git",
#   "accelerate",
#   "datasets",
#   "tiktoken",
#   "xgrammar",
#   "numpy",
# ]
# ///
"""H200 WikiText KL/top-1 ladder for F2BP residual-stage variants.

Runs on one H200 (112 GB BF16 model fits only in H200-class VRAM). Evaluates
F2BP residual stages S in F2BP_STAGES (default 1,2,3,4) on visible,
pretrained stock Qwen/Qwen4-35B-A3B and prints/saves rows matching the
Unsloth size/quality plot axes.

Cache layout in F2BP_CACHE_DIR (default /out, mounted rw from HF bucket):
  wt_ids.pt              WikiText-103 test ids, 4096 tokens (2 x 2048 chunks)
  wt_ref_logits.pt       cached stock BF16 reference logits
  f2bp_ladder_results.json
  stage_<S>_probe.json   optional future per-stage encoding cache metadata
The BF16 reference forward is skipped when wt_ref_logits.pt is present.
Launch with scripts/run_f2bp_ladder_job.sh; plot with
/usr/bin/python3 benchmarks/plot_f2bp_ladder.py --ours <results.json>.
"""
import gc, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText

REPO = os.environ.get('F2BP_REPO', '/repo')
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'benchmarks'))
import bench_f2bp_vs_stc2 as bv
from stcquant.f2bp_codec import encode_reconstruct_f2bp

def largest_pow2_divisor(n: int, cap: int = 2048) -> int:
    b = n & -n
    while b > cap:
        b //= 2
    return b

@torch.no_grad()
def fwht_gpu(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    out = x
    h = 1
    while h < n:
        out = out.view(*x.shape[:-1], -1, 2, h)
        a = out[..., 0, :]
        b = out[..., 1, :]
        out = torch.stack((a + b, a - b), dim=-2).reshape_as(x)
        h *= 2
    return out * (n ** -0.5)

_RHT_SIGNS = {}

def get_rht_signs(n: int, device: torch.device, seed_offset: int = 0):
    key = (n, str(device), seed_offset)
    if key not in _RHT_SIGNS:
        gen = torch.Generator(device='cpu').manual_seed(7 + n + seed_offset)
        s1 = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        s2 = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        _RHT_SIGNS[key] = (s1, s2)
    return _RHT_SIGNS[key]

@torch.no_grad()
def rht_fwd(w: torch.Tensor, b: int, seed_offset: int = 0) -> torch.Tensor:
    s1, s2 = get_rht_signs(b, w.device, seed_offset)
    y = w.reshape(-1, b)
    y = fwht_gpu(y * s1)
    y = fwht_gpu(y * s2)
    return y.reshape_as(w)

@torch.no_grad()
def rht_inv(y: torch.Tensor, b: int, seed_offset: int = 0) -> torch.Tensor:
    s1, s2 = get_rht_signs(b, y.device, seed_offset)
    w = y.reshape(-1, b)
    w = fwht_gpu(w) * s2
    w = fwht_gpu(w) * s1
    return w.reshape_as(y)

@torch.no_grad()
def encode_f2bp_chunked_ac(Wr: torch.Tensor, kern, D_c: int):
    import triton
    N, K = Wr.shape
    assert K % D_c == 0 and D_c % 128 == 0
    C_chunks = K // D_c
    KB = K // 128
    k, nw, y0t, lvt = kern
    rms = Wr.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    Xn = (Wr / rms).reshape(N * C_chunks, D_c).contiguous()
    Nc = N * C_chunks
    NS = Nc + 32 if (Nc % 512 == 0) else Nc
    ZT = torch.empty((D_c, NS), dtype=torch.float32, device=Wr.device)
    ZT[:, :Nc] = Xn.t()
    code = torch.empty((D_c, NS), dtype=torch.uint8, device=Wr.device)
    yo = torch.empty((D_c, NS), dtype=torch.uint8, device=Wr.device)
    bp = torch.empty((D_c * nw, NS), dtype=torch.int32, device=Wr.device)
    zu = torch.empty(Nc, dtype=torch.float32, device=Wr.device)
    uu = torch.empty(Nc, dtype=torch.float32, device=Wr.device)
    bn = 64
    k[(triton.cdiv(Nc, bn),)](ZT, y0t, lvt, code, yo, bp, zu, uu, Nc, NS, D_c, BLOCK_N=bn, num_warps=2)
    U = lvt[yo[:, :Nc].t().long()].reshape(N, K)
    sc = (Wr * U).sum(dim=1) / U.pow(2).sum(dim=1).clamp_min(1e-12)
    return sc.to(torch.float16).float(), U

@torch.no_grad()
def reconstruct_inplace(
    param_cpu, param_gpu, kind, stages, kern6, dev,
    rot_mode='fresh', balanced=True, joint_ls=True, alt_row_sign=True,
):
    if balanced or joint_ls or alt_row_sign:
        R = int(stages) * 2 if int(stages) <= 4 and os.environ.get('F2BP_RATE_MODE', 'stages') == 'stages' else int(stages)
        if kind == 'routed':
            E, M, K = param_cpu.shape
            b_rht = largest_pow2_divisor(K, cap=2048)
            D_use = min(512, b_rht)
            e_step = max(1, min(E, 131072 // (M * (K // D_use))))
            for e0 in range(0, E, e_step):
                e1 = min(E, e0 + e_step)
                ne = e1 - e0
                w = param_cpu[e0:e1].to(dev, dtype=torch.float32).reshape(ne * M, K)
                wh = encode_reconstruct_f2bp(
                    w, R, b_rht=b_rht, D_c=D_use, rot_mode=rot_mode,
                    joint_ls=joint_ls, balanced=balanced, alt_row_sign=alt_row_sign,
                ).to(torch.bfloat16).reshape(ne, M, K)
                param_gpu[e0:e1].copy_(wh)
                del w, wh
        else:
            N, K = param_cpu.shape
            assert K == 128
            for r0 in range(0, N, 262144):
                r1 = min(N, r0 + 262144)
                w = param_cpu[r0:r1].to(dev, dtype=torch.float32)
                wh = encode_reconstruct_f2bp(
                    w, R, b_rht=128, D_c=128, rot_mode=rot_mode,
                    joint_ls=joint_ls, balanced=balanced, alt_row_sign=alt_row_sign,
                ).to(torch.bfloat16)
                param_gpu[r0:r1].copy_(wh)
                del w, wh
        torch.cuda.synchronize()
        return
    fresh = rot_mode == 'fresh'
    if kind == 'routed':
        E, M, K = param_cpu.shape
        b_rht = largest_pow2_divisor(K, cap=2048)
        D_use = min(512, b_rht)
        e_step = max(1, min(E, 131072 // (M * (K // D_use))))
        for e0 in range(0, E, e_step):
            e1 = min(E, e0 + e_step)
            ne = e1 - e0
            w = param_cpu[e0:e1].to(dev, dtype=torch.float32).reshape(ne * M, K)
            if fresh:
                res = w
                rec = torch.zeros_like(w)
                for s in range(1, stages + 1):
                    seed_offset = 100003 * s
                    Wr = rht_fwd(res, b_rht, seed_offset)
                    sc, U = encode_f2bp_chunked_ac(Wr, kern6, D_use)
                    delta = rht_inv(sc[:, None] * U, b_rht, seed_offset)
                    rec = rec + delta
                    res = res - delta
                    del Wr, sc, U, delta
                W_hat = rec.to(torch.bfloat16).reshape(ne, M, K)
            else:
                Wr = rht_fwd(w, b_rht)
                res = Wr
                rec = torch.zeros_like(Wr)
                for _ in range(stages):
                    sc, U = encode_f2bp_chunked_ac(res, kern6, D_use)
                    delta = sc[:, None] * U
                    rec = rec + delta
                    res = res - delta
                W_hat = rht_inv(rec, b_rht).to(torch.bfloat16).reshape(ne, M, K)
            param_gpu[e0:e1].copy_(W_hat)
            del w, res, rec, W_hat
    else:
        N, K = param_cpu.shape
        assert K == 128
        row_step = 262144
        for r0 in range(0, N, row_step):
            r1 = min(N, r0 + row_step)
            w = param_cpu[r0:r1].to(dev, dtype=torch.float32)
            if fresh:
                res = w
                rec = torch.zeros_like(w)
                for s in range(1, stages + 1):
                    seed_offset = 100003 * s
                    Wr = rht_fwd(res, 128, seed_offset)
                    sc, U = encode_f2bp_chunked_ac(Wr, kern6, 128)
                    delta = rht_inv(sc[:, None] * U, 128, seed_offset)
                    rec = rec + delta
                    res = res - delta
                    del Wr, sc, U, delta
                W_hat = rec.to(torch.bfloat16)
            else:
                Wr = rht_fwd(w, 128)
                res = Wr
                rec = torch.zeros_like(Wr)
                for _ in range(stages):
                    sc, U = encode_f2bp_chunked_ac(res, kern6, 128)
                    delta = sc[:, None] * U
                    rec = rec + delta
                    res = res - delta
                W_hat = rht_inv(rec, 128).to(torch.bfloat16)
            param_gpu[r0:r1].copy_(W_hat)
            del w, res, rec, W_hat
    torch.cuda.synchronize()

def eval_metrics(ref_logits, q_logits, targets):
    kls, top1, top5, topp_list, nll_r, nll_q = [], [], [], [], [], []
    for ref, q, tgt in zip(ref_logits, q_logits, targets):
        rf = ref.float(); qf = q.float()
        lr = F.log_softmax(rf, dim=-1); lq = F.log_softmax(qf, dim=-1)
        pr = lr.exp(); pq = lq.exp()
        kls.append((pr * (lr - lq)).sum(-1))
        ar = rf.argmax(-1); aq = qf.argmax(-1)
        top1.append((ar == aq).float())
        top5.append((qf.topk(5, dim=-1).indices == ar[:, None]).any(-1).float())
        # Top-p (p=0.95) probability overlap matching Unsloth metric
        sp, si = pr.sort(dim=-1, descending=True)
        cs = sp.cumsum(dim=-1)
        mask = (cs - sp) < 0.95
        pq_s = pq.gather(1, si)
        topp_list.append((torch.minimum(sp, pq_s) * mask).sum(-1) / (sp * mask).sum(-1).clamp_min(1e-12))
        nll_r.append(-lr.gather(1, tgt[:, None]).squeeze(1))
        nll_q.append(-lq.gather(1, tgt[:, None]).squeeze(1))
    kl = torch.cat(kls); t1 = torch.cat(top1); t5 = torch.cat(top5); tp = torch.cat(topp_list)
    nr = torch.cat(nll_r); nq = torch.cat(nll_q)
    return {
        'tokens': int(kl.numel()),
        'kl_mean': float(kl.mean()),
        'kl_p99': float(kl.quantile(0.99)),
        'kl_max': float(kl.max()),
        'top1_agreement': float(t1.mean()),
        'top5_agreement': float(t5.mean()),
        'topp_agreement': float(tp.mean()),
        'nll_ref': float(nr.mean()),
        'nll_quant': float(nq.mean()),
        'ppl_ref': float(math.exp(float(nr.mean()))),
        'ppl_quant': float(math.exp(float(nq.mean()))),
    }

@torch.no_grad()
def forward_chunks(model, ids_chunks):
    out = []
    for ids in ids_chunks:
        out.append(model(input_ids=ids.to('cuda')).logits[0, :-1].to(torch.bfloat16).cpu())
        torch.cuda.empty_cache()
    return out

def main():
    t0 = time.time()
    print('[job] GPU', torch.cuda.get_device_name(0),
          'vram_gb', torch.cuda.get_device_properties(0).total_memory / 1e9, flush=True)
    d = json.load(open(os.path.join(REPO, 'benchmarks/results/f2bp_vs_stc2_structured.json')))
    c6 = {r['code']: r for r in d['uncoded_viterbi_confirm']['results']}['nu6_400']
    m6 = np.array(c6['masks'], dtype=np.uint32)
    lv6 = np.array(c6['levels'], dtype=np.float64)
    kern6 = bv.uncoded_triton_kernel(m6, lv6, 14)
    manifest = json.load(open(os.environ.get('F2BP_MANIFEST', '/repo/f2bp_manifest.json')))
    cache_dir = os.environ.get('F2BP_CACHE_DIR', '/out')
    os.makedirs(cache_dir, exist_ok=True)

    ids_cache = os.path.join(cache_dir, 'wt_ids.pt')
    if os.path.exists(ids_cache):
        ids = torch.load(ids_cache, map_location='cpu')
    elif os.path.exists(os.path.join(REPO, 'wt_ids.pt')):
        ids = torch.load(os.path.join(REPO, 'wt_ids.pt'), map_location='cpu')
        torch.save(ids, ids_cache)
    else:
        from datasets import load_dataset
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained('/model', trust_remote_code=True)
        wt_ds = load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='test')
        wt_texts = [t for t in wt_ds['text'] if len(t.strip()) > 100]
        ids = tok('\n\n'.join(wt_texts[:320]), return_tensors='pt',
                  truncation=True, max_length=4096)['input_ids']
        torch.save(ids, ids_cache)
    chunks = [ids[:, 0:2048], ids[:, 2048:4096]]
    print('[job] wikitext tokens', int(ids.shape[1]), flush=True)

    model = AutoModelForImageTextToText.from_pretrained(
        '/model', dtype=torch.bfloat16, device_map='cuda:0', trust_remote_code=True)
    model.eval()
    torch.cuda.synchronize()
    print(f'[job] loaded BF16 model at {time.time()-t0:.1f}s vram={torch.cuda.memory_allocated()/1e9:.2f}GB', flush=True)

    cache_path = os.path.join(cache_dir, 'wt_ref_logits.pt')
    if os.path.exists(cache_path):
        ref = torch.load(cache_path, map_location='cpu', weights_only=False)
        print(f'[job] loaded cached ref logits at {time.time()-t0:.1f}s', flush=True)
    else:
        ref = forward_chunks(model, chunks)
        torch.save(ref, cache_path)
        print(f'[job] ref logits computed and cached at {time.time()-t0:.1f}s', flush=True)
    targets = [ids[0, 1:2048], ids[0, 2049:4096]]

    targets_params = []
    for name, p in model.named_parameters():
        if 'visual' in name or name.startswith('mtp.'):
            continue
        if '.mlp.experts.' in name and 'shared_expert' not in name and p.ndim == 3:
            targets_params.append((name, p, 'routed'))
        elif 'ngram_embedding' in name and p.ndim == 2 and p.shape[1] == 128:
            targets_params.append((name, p, 'engram'))
    print('[job] target params', len(targets_params),
          'routed', sum(1 for x in targets_params if x[2]=='routed'),
          'engram', sum(1 for x in targets_params if x[2]=='engram'), flush=True)
    orig_cpu = {name: p.detach().cpu().clone() for name, p, _ in targets_params}
    print(f'[job] backed up targets at {time.time()-t0:.1f}s', flush=True)

    routed_bytes = manifest['routed_bytes']
    engram_bytes = manifest['engram_bytes']
    rot_mode = os.environ.get('F2BP_ROT_MODE', 'fresh')
    balanced = os.environ.get('F2BP_BALANCED', '1') != '0'
    joint_ls = os.environ.get('F2BP_JOINT_LS', '1') != '0'
    alt_row_sign = os.environ.get('F2BP_ALT_ROW_SIGN', '1') != '0'
    results_name = os.environ.get('F2BP_RESULTS_NAME', 'f2bp_ladder_results.json')
    print(f'[job] rot_mode={rot_mode} results_name={results_name}', flush=True)
    results = []
    stage_ladder = [int(x) for x in os.environ.get('F2BP_STAGES', '1,2,3,4').split(',') if x]
    results_path = os.path.join(cache_dir, results_name)
    for stages in stage_ladder:
        ts = time.time()
        for name, p, kind in targets_params:
            reconstruct_inplace(orig_cpu[name], p.data, kind, stages, kern6,
                                torch.device('cuda'), rot_mode=rot_mode,
                                balanced=balanced, joint_ls=joint_ls, alt_row_sign=alt_row_sign)
        q = forward_chunks(model, chunks)
        m = eval_metrics(ref, q, targets)
        size_gb = (manifest['total_bytes'] +
                   (stages - 1) * (routed_bytes + engram_bytes)) / 1e9
        m.update({
            'name': f'F2BP-{rot_mode}-S{stages}',
            'stages': stages,
            'rot_mode': rot_mode,
            'size_gb': size_gb,
            'eval_s': time.time() - ts,
        })
        print('F2BP_LADDER_JSON:' + json.dumps(m), flush=True)
        results.append(m)
        json.dump(results, open(results_path, 'w'), indent=1)
        del q
        gc.collect(); torch.cuda.empty_cache()
        print(f'[job] finished S={stages} at {time.time()-t0:.1f}s', flush=True)
    print('F2BP_LADDER_ALL:' + json.dumps(results), flush=True)
    print(f'[job] done in {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
