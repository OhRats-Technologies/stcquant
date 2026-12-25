"""Qwen4-35B-A3B streaming harness and matched evaluation metrics.

The harness keeps the non-routed text trunk resident on the GPU, streams routed experts
from the checkpoint layer by layer, and loads only the Engram rows touched by the
evaluation chunks. Engram rows are coded row-independently, so coding the touched rows
gives the same logits as coding the full table.

`eval_matched_2046` scores rows 1024..2046 of each 2,048-token chunk, the subset that
`llama-perplexity --kl-divergence` scores, so GGUF baselines and Water tiers share one
protocol and one reference logits file.
"""
import json
import math
import os
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

MODEL_DIR = "/models/Qwen4-35B-A3B"
# Local cache of the WikiText ids, BF16 reference logits and touched Engram rows.
EVAL_DIR = "/models/Qwen4-35B-A3B-f2bp-eval"

# Exact Qwen4-35B-A3B constants (verified from model.safetensors.index.json)
NUM_LAYERS = 40
NUM_EXPERTS = 256
ENGRAM_SHARDS = 128
ENGRAM_ROWS_PER_SHARD = 1250028
ENGRAM_TOTAL_ROWS = ENGRAM_SHARDS * ENGRAM_ROWS_PER_SHARD  # 160,003,584
ENGRAM_DIM = 128
ENGRAM_NUMEL = ENGRAM_TOTAL_ROWS * ENGRAM_DIM  # 20,480,458,752
ROUTED_GU_SHAPE = (256, 1024, 2048)
ROUTED_DN_SHAPE = (256, 2048, 512)


def eval_metrics_rich(ref_logits: List[torch.Tensor], q_logits: List[torch.Tensor], targets: List[torch.Tensor]) -> Dict:
    """KL(ref || quant), top-1, top-5, top-p (90% nucleus mass retention), NLL and PPL."""
    kls, top1, top5, topp, nll_r, nll_q = [], [], [], [], [], []
    for ref, q, tgt in zip(ref_logits, q_logits, targets):
        T = ref.shape[0]
        for st in range(0, T, 256):
            rf = ref[st : st + 256].float()
            qf = q[st : st + 256].float()
            tt = tgt[st : st + 256]
            lr = F.log_softmax(rf, dim=-1)
            lq = F.log_softmax(qf, dim=-1)
            pr = lr.exp()
            pq = lq.exp()
            kls.append((pr * (lr - lq)).sum(-1))
            ar = rf.argmax(-1)
            aq = qf.argmax(-1)
            top1.append((ar == aq).float())
            top5.append((qf.topk(5, dim=-1).indices == ar[:, None]).any(-1).float())
            # 90% nucleus mass retention
            vals, idx = pr.topk(64, dim=-1)
            csum = vals.cumsum(dim=-1)
            in_nuc = (csum - vals) < 0.90
            q_in_nuc = (torch.gather(pq, -1, idx) * in_nuc.float()).sum(dim=-1)
            r_in_nuc = (vals * in_nuc.float()).sum(dim=-1).clamp(min=1e-6)
            topp.append((q_in_nuc / r_in_nuc).clamp(max=1.0))
            nll_r.append(-lr.gather(1, tt[:, None]).squeeze(1))
            nll_q.append(-lq.gather(1, tt[:, None]).squeeze(1))
    kl = torch.cat(kls)
    t1 = torch.cat(top1)
    t5 = torch.cat(top5)
    tp = torch.cat(topp)
    nr = torch.cat(nll_r)
    nq = torch.cat(nll_q)
    return {
        "tokens": int(kl.numel()),
        "kl_mean": float(kl.mean()),
        "kl_p99": float(kl.quantile(0.99)),
        "kl_max": float(kl.max()),
        "top1_agreement": float(t1.mean()),
        "top5_agreement": float(t5.mean()),
        "topp_agreement": float(tp.mean()),
        "nll_ref": float(nr.mean()),
        "nll_quant": float(nq.mean()),
        "ppl_ref": float(math.exp(float(nr.mean()))),
        "ppl_quant": float(math.exp(float(nq.mean()))),
    }


def eval_matched_2046(ref_logits: List[torch.Tensor], q_logits: List[torch.Tensor],
                      targets: List[torch.Tensor]) -> Dict[str, float]:
    """Matched llama.cpp protocol: rows 1024..2046 of each 2,048-token chunk."""
    m = eval_metrics_rich([r[1024:2047] for r in ref_logits], [q[1024:2047] for q in q_logits],
                          [t[1024:2047] for t in targets])
    return {
        "matched_tokens": m["tokens"],
        "matched_kl_mean": m["kl_mean"],
        "matched_kl_p99": m["kl_p99"],
        "matched_top1_agreement": m["top1_agreement"],
        "matched_top5_agreement": m["top5_agreement"],
        "matched_topp_agreement": m["topp_agreement"],
        "matched_ppl_ref": m["ppl_ref"],
        "matched_ppl_quant": m["ppl_quant"],
    }


class Qwen4StreamingHarness:
    def __init__(self, model_dir: str = MODEL_DIR, eval_dir: str = EVAL_DIR, device: str = "cuda",
                 chunks: Optional[List[torch.Tensor]] = None):
        t0 = time.time()
        self.model_dir = model_dir
        self.device = torch.device(device)
        self.weight_map = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        self._handles: Dict[str, object] = {}

        if chunks is None:
            # Load cached WikiText ids and H200 reference logits
            self.ids = torch.load(os.path.join(eval_dir, "wt_ids.pt"), map_location="cpu")
            self.chunks = [self.ids[:, 0:2048], self.ids[:, 2048:4096]]
            self.targets = [self.ids[0, 1:2048], self.ids[0, 2049:4096]]
            ref_3090 = os.path.join(eval_dir, "wt_ref_logits_3090.pt")
            ref_path = ref_3090 if os.path.exists(ref_3090) else os.path.join(eval_dir, "wt_ref_logits.pt")
            self.ref_logits = torch.load(ref_path, map_location="cpu", weights_only=False)
            self.ref_path = ref_path
        else:
            self.chunks = [ch.detach().cpu().long() for ch in chunks]
            self.ids = torch.cat([ch.reshape(1, -1) for ch in self.chunks], dim=1)
            self.targets = []
            self.ref_logits = []
            self.ref_path = ""

        # Build meta Qwen4MoeForCausalLM (text-only) and populate trunk on GPU
        cfg = AutoConfig.from_pretrained(model_dir)
        self.text_cfg = cfg.text_config
        with torch.device("meta"):
            self.model = Qwen4MoeForCausalLM(self.text_cfg)
        self.model.eval()

        # Assign all non-routed, non-Engram text weights onto GPU
        params = dict(self.model.named_parameters())
        buffers = dict(self.model.named_buffers())
        self.trunk_orig_cpu: Dict[str, torch.Tensor] = {}
        self.dense_linear_names: List[str] = []
        self.embed_lmhead_names: List[str] = []
        self.other_unquant_bytes = 0
        self.visual_mtp_bf16_bytes = 0

        # Audit visual + mtp bytes from index
        for k, sh in self.weight_map.items():
            if k.startswith("model.visual.") or k.startswith("mtp."):
                h = self._get_handle(sh)
                sl = h.get_slice(k)
                n = 1
                for s in sl.get_shape():
                    n *= s
                dt = str(sl.get_dtype())
                bpe = 2 if ("BF16" in dt or "F16" in dt) else (4 if "F32" in dt else 1)
                self.visual_mtp_bf16_bytes += n * bpe

        def _assign(mod_root, dotted, tensor, is_param):
            parts = dotted.split(".")
            parent = mod_root
            for p in parts[:-1]:
                parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
            if is_param:
                setattr(parent, parts[-1], torch.nn.Parameter(tensor, requires_grad=False))
            else:
                setattr(parent, parts[-1], tensor)

        loaded_bytes = 0
        for ckpt_k, sh in self.weight_map.items():
            if ckpt_k.startswith("model.visual.") or ckpt_k.startswith("mtp."):
                continue
            if ".mlp.experts." in ckpt_k and "shared_expert" not in ckpt_k:
                continue
            if "ngram_embedding" in ckpt_k:
                continue
            # Map checkpoint key -> Qwen4MoeForCausalLM key
            if ckpt_k.startswith("model.language_model."):
                mk = "model." + ckpt_k[len("model.language_model.") :]
            else:
                mk = ckpt_k
            t = self._get_handle(sh).get_tensor(ckpt_k)
            if mk in params:
                dt = torch.bfloat16 if ("norm" not in mk and "sink" not in mk and t.dtype in (torch.bfloat16, torch.float16)) else params[mk].dtype
                if mk.endswith("A_log") or mk.endswith("dt_bias") or "norm" in mk:
                    dt = t.dtype
                else:
                    dt = torch.bfloat16 if t.dtype == torch.bfloat16 else t.dtype
                t_gpu = t.to(device=self.device, dtype=dt)
                _assign(self.model, mk, t_gpu, True)
                loaded_bytes += t_gpu.numel() * t_gpu.element_size()
                if mk in ("model.embed_tokens.weight", "lm_head.weight"):
                    self.embed_lmhead_names.append(mk)
                    self.trunk_orig_cpu[mk] = t.clone()
                elif t.ndim == 2 and t.shape[1] >= 128 and t.shape[0] >= 128 and "mlp.gate.weight" not in mk:
                    self.dense_linear_names.append(mk)
                    self.trunk_orig_cpu[mk] = t.clone()
                else:
                    self.other_unquant_bytes += t.numel() * t.element_size()
            elif mk in buffers:
                t_gpu = t.to(device=self.device)
                _assign(self.model, mk, t_gpu, False)
                loaded_bytes += t_gpu.numel() * t_gpu.element_size()
                self.other_unquant_bytes += t.numel() * t.element_size()

        # Re-initialize rotary_emb on GPU (inv_freq is computed, not stored in checkpoint)
        rot_cls = type(self.model.model.rotary_emb)
        self.model.model.rotary_emb = rot_cls(config=self.text_cfg).to(self.device)

        # Precompute exact unique Engram row ids touched by self.chunks
        ple_emb = self.model.model.layers[1].ple.ple_embedding
        self.engram_chunk_ids: List[torch.Tensor] = []
        all_ids = []
        for ch in self.chunks:
            nids = self._compute_ngram_ids(ple_emb, ch.to(self.device))
            self.engram_chunk_ids.append(nids.cpu())
            all_ids.append(nids.reshape(-1).cpu())
        uniq_ids, _ = torch.sort(torch.unique(torch.cat(all_ids)))
        self.engram_uniq_ids = uniq_ids  # (U,) int64
        # Map chunk ngram_ids into compact 0..U-1 indices
        self.engram_compact_chunk_ids = [
            torch.searchsorted(uniq_ids, nids).to(self.device) for nids in self.engram_chunk_ids
        ]
        # Load only those U rows (use verified cache in eval_dir when present to avoid 40 GB FUSE reads)
        U = uniq_ids.numel()
        cache_eng = os.path.join(eval_dir, "engram_active_rows.pt") if eval_dir else ""
        engram_rows = None
        if cache_eng and os.path.isfile(cache_eng):
            c_obj = torch.load(cache_eng, map_location="cpu", weights_only=False)
            if isinstance(c_obj, dict) and "uniq_ids" in c_obj and torch.equal(c_obj["uniq_ids"], uniq_ids):
                engram_rows = c_obj["rows"].to(torch.bfloat16)
        if engram_rows is None:
            engram_rows = torch.empty((U, ENGRAM_DIM), dtype=torch.bfloat16)
            shard_ids = uniq_ids // ENGRAM_ROWS_PER_SHARD
            local_rows = uniq_ids % ENGRAM_ROWS_PER_SHARD
            for s_idx in range(ENGRAM_SHARDS):
                mask = shard_ids == s_idx
                if not mask.any():
                    continue
                k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"
                h = self._get_handle(self.weight_map[k])
                t_sh = h.get_tensor(k)
                engram_rows[mask] = t_sh[local_rows[mask]]
            if cache_eng:
                try:
                    tmp_e = cache_eng + ".tmp"
                    torch.save({"uniq_ids": uniq_ids, "rows": engram_rows}, tmp_e)
                    os.replace(tmp_e, cache_eng)
                except OSError:
                    pass
        self.engram_orig_cpu = engram_rows  # (U, 128) bf16
        self.engram_active_gpu = engram_rows.to(self.device)
        self._active_chunk_idx = 0

        # Patch ple_embedding.forward to read from compact self.engram_active_gpu
        harness = self

        def _compact_engram_fwd(self_mod, input_ids, cache=None, **kwargs):
            cids = harness.engram_compact_chunk_ids[harness._active_chunk_idx]
            return harness.engram_active_gpu[cids].flatten(-2)

        ple_emb.forward = _compact_engram_fwd.__get__(ple_emb, type(ple_emb))

        print(
            f"[harness] ready in {time.time()-t0:.1f}s | trunk_vram={loaded_bytes/1e9:.2f}GB "
            f"| dense_linears={len(self.dense_linear_names)} | active_engram_rows={U} "
            f"| other_unquant={self.other_unquant_bytes/1e6:.1f}MB | vis+mtp={self.visual_mtp_bf16_bytes/1e9:.2f}GB",
            flush=True,
        )

    def _get_handle(self, shard_name: str):
        if shard_name not in self._handles:
            self._handles[shard_name] = safe_open(
                os.path.join(self.model_dir, shard_name), framework="pt", device="cpu"
            )
        return self._handles[shard_name]

    @torch.no_grad()
    def _compute_ngram_ids(self, ple_emb, input_ids: torch.Tensor) -> torch.Tensor:
        input_ids = input_ids.long()
        previous_context = input_ids.new_full((input_ids.shape[0], ple_emb.context_len), ple_emb.eos_token_id)
        token_history = torch.cat([previous_context, input_ids], dim=-1)
        shifted_tokens = [ple_emb._shift_right_ignore_eos(token_history, shift) for shift in range(ple_emb.ngram_size)]
        blocks = []
        for ngram in range(2, ple_emb.ngram_size + 1):
            start_idx = (ngram - 2) * ple_emb.heads_per_ngram
            end_idx = start_idx + ple_emb.heads_per_ngram
            mixed_ids = shifted_tokens[0] * ple_emb.layer_multipliers[0]
            for pos in range(1, ngram):
                mixed_ids = torch.bitwise_xor(mixed_ids, shifted_tokens[pos] * ple_emb.layer_multipliers[pos])
            hvs = ple_emb.ngram_heads_vocab_sizes[start_idx:end_idx]
            hof = ple_emb.ngram_heads_offsets[start_idx:end_idx]
            nids = torch.remainder(mixed_ids.unsqueeze(-1), hvs.view(1, 1, -1))
            blocks.append(nids + hof.view(1, 1, -1))
        return torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]

    def _set_trunk_param(self, mk: str, tensor_gpu: torch.Tensor):
        parts = mk.split(".")
        parent = self.model
        for p in parts[:-1]:
            parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
        setattr(parent, parts[-1], torch.nn.Parameter(tensor_gpu, requires_grad=False))
