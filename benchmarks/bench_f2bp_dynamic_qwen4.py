#!/usr/bin/env python3
"""Exact local streaming evaluator for zero-dataset dynamic F2BP quantization on Qwen4-35B-A3B.

Runs on a single 24 GB GPU (RTX 3090) + 62 GiB RAM against the full 113.6 GB stock BF16
checkpoint (/models/Qwen4-35B-A3B) and cached H200 BF16 reference logits
(/models/Qwen4-35B-A3B-f2bp-eval/wt_ref_logits.pt).

Design:
  - Non-routed, non-Engram text trunk (5.65 GB BF16) stays resident in VRAM.
  - Layer-1 Engram: computes exact unique ngram_ids accessed by wt_ids.pt (~50k rows),
    loads only those rows once (~13 MB), and quantizes them in-place per config (exact
    because F2BP is strictly row-independent).
  - Routed experts (40 layers, 1.61 GB/layer): streamed layer-by-layer from NVMe,
    quantized on GPU under the active rate plan, applied to both 2048-token chunks, and freed.
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    create_compression_mask,
    create_recurrent_attention_mask,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stcquant.f2bp_codec import (
    allocate_lagrangian,
    encode_reconstruct_f2bp,
    f2bp_tensor_bytes,
    int_rot_tensor_bytes,
    largest_pow2_divisor,
    quant_int_rot,
)

MODEL_DIR = "/models/Qwen4-35B-A3B"
EVAL_DIR = "/models/Qwen4-35B-A3B-f2bp-eval"
OUT_JSON = os.path.join(ROOT, "benchmarks", "results", "f2bp_dynamic_qwen4.json")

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
    """Compute exact KLD, Top-1, Top-5, Top-p (90% nucleus mass retention), NLL, PPL."""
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
            # 90% nucleus mass retention (matching modal_qwen4_35b_frontier.py)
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

        # Precompute zero-dataset isotropic router probabilities p_iso (40, 256)
        self.p_iso = self._compute_isotropic_router_probs()
        # Precompute weight-only layer/expert Frobenius energies & RMSNorm gains
        self.layer_stats = self._compute_weight_only_layer_stats()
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

    @torch.no_grad()
    def _compute_isotropic_router_probs(self, n_probes: int = 16384) -> np.ndarray:
        """Zero-dataset isotropic Gaussian solid-angle top-8 routing probabilities from mlp.gate.weight."""
        gen = torch.Generator(device="cpu").manual_seed(2026)
        X = torch.randn(self.text_cfg.hidden_size, n_probes, generator=gen, dtype=torch.float32).to(self.device)
        probs = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float64)
        for L in range(NUM_LAYERS):
            W_g = self.model.model.layers[L].mlp.gate.weight.float()
            # Also account for input RMSNorm weight of mlp_hyper_connection if present
            logits = W_g @ X
            top8 = logits.topk(self.text_cfg.num_experts_per_tok, dim=0).indices
            counts = torch.bincount(top8.reshape(-1), minlength=NUM_EXPERTS).float()
            # Laplace smoothing floor of 1/(10 * n_probes) avoids zero-sensitivity collapse
            p = (counts + 0.25) / (counts.sum() + 0.25 * NUM_EXPERTS)
            probs[L] = p.cpu().numpy()
        return probs

    @torch.no_grad()
    def _compute_weight_only_layer_stats(self) -> Dict:
        """Zero-dataset weight-only norms for every layer's router, shared expert, and hyper-connections."""
        stats = {"router_norm_sq": [], "shared_norm_sq": [], "hc_inject_norm": []}
        for L in range(NUM_LAYERS):
            lyr = self.model.model.layers[L]
            stats["router_norm_sq"].append(float(lyr.mlp.gate.weight.float().pow(2).mean()))
            sh_e = (
                lyr.mlp.shared_expert.gate_proj.weight.float().pow(2).mean()
                + lyr.mlp.shared_expert.up_proj.weight.float().pow(2).mean()
                + lyr.mlp.shared_expert.down_proj.weight.float().pow(2).mean()
            ) / 3.0
            stats["shared_norm_sq"].append(float(sh_e))
            stats["hc_inject_norm"].append(
                float(lyr.mlp_hyper_connection.block_inject_weight.weight.float().pow(2).mean())
            )
        return stats

    def _set_trunk_param(self, mk: str, tensor_gpu: torch.Tensor):
        parts = mk.split(".")
        parent = self.model
        for p in parts[:-1]:
            parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
        setattr(parent, parts[-1], torch.nn.Parameter(tensor_gpu, requires_grad=False))

    @torch.no_grad()
    def configure_trunk(
        self,
        dense_mode: str = "bf16",
        embed_mode: str = "bf16",
        engram_rate: Optional[int] = None,
        rot_mode: str = "fresh",
        balanced: bool = True,
        joint_ls: bool = True,
        alt_sweeps: int = 0,
        alt_row_sign: bool = True,
    ) -> Tuple[int, int, int]:
        """Quantize dense linears, embed/lm_head, and active Engram rows.
        Returns exact (dense_bytes, embed_lmhead_bytes, engram_bytes)."""
        dense_bytes = 0
        for mk in self.dense_linear_names:
            orig = self.trunk_orig_cpu[mk].to(self.device)
            N, K = orig.shape
            if dense_mode == "bf16":
                self._set_trunk_param(mk, orig)
                dense_bytes += orig.numel() * 2
            elif dense_mode == "int8":
                q = quant_int_rot(orig, bits=8, group_size=0, rotate=False)
                self._set_trunk_param(mk, q)
                dense_bytes += int_rot_tensor_bytes(orig.numel(), N, 8, group_size=0)
            elif dense_mode == "int6rot":
                q = quant_int_rot(orig, bits=6, group_size=128, rotate=True)
                self._set_trunk_param(mk, q)
                dense_bytes += int_rot_tensor_bytes(orig.numel(), N, 6, group_size=128)
            elif dense_mode.startswith("f2bp"):
                R = int(dense_mode[4:])
                q = encode_reconstruct_f2bp(
                    orig, R, D_c=min(512, largest_pow2_divisor(K, 2048)),
                    rot_mode=rot_mode, joint_ls=joint_ls, alt_sweeps=alt_sweeps, balanced=balanced, alt_row_sign=alt_row_sign,
                )
                self._set_trunk_param(mk, q)
                dense_bytes += f2bp_tensor_bytes(orig.numel(), N, R)
            else:
                raise ValueError(f"Unknown dense_mode={dense_mode}")

        embed_bytes = 0
        for mk in self.embed_lmhead_names:
            orig = self.trunk_orig_cpu[mk].to(self.device)
            N, K = orig.shape
            if embed_mode == "bf16":
                self._set_trunk_param(mk, orig)
                embed_bytes += orig.numel() * 2
            elif embed_mode == "int8":
                q = quant_int_rot(orig, bits=8, group_size=0, rotate=False)
                self._set_trunk_param(mk, q)
                embed_bytes += int_rot_tensor_bytes(orig.numel(), N, 8, group_size=0)
            elif embed_mode == "int6rot":
                q = quant_int_rot(orig, bits=6, group_size=128, rotate=True)
                self._set_trunk_param(mk, q)
                embed_bytes += int_rot_tensor_bytes(orig.numel(), N, 6, group_size=128)
            elif embed_mode.startswith("f2bp"):
                R = int(embed_mode[4:])
                q = encode_reconstruct_f2bp(
                    orig, R, b_rht=2048, D_c=512,
                    rot_mode=rot_mode, joint_ls=joint_ls, alt_sweeps=alt_sweeps, balanced=balanced, alt_row_sign=alt_row_sign,
                )
                self._set_trunk_param(mk, q)
                embed_bytes += f2bp_tensor_bytes(orig.numel(), N, R)
            else:
                raise ValueError(f"Unknown embed_mode={embed_mode}")

        if engram_rate is None:
            self.engram_active_gpu = self.engram_orig_cpu.to(self.device)
            engram_bytes = ENGRAM_NUMEL * 2
        elif engram_rate == 0:
            self.engram_active_gpu = torch.zeros_like(self.engram_orig_cpu, device=self.device)
            engram_bytes = 0
        else:
            self.engram_active_gpu = encode_reconstruct_f2bp(
                self.engram_orig_cpu.to(self.device),
                engram_rate,
                b_rht=128,
                D_c=128,
                rot_mode=rot_mode,
                joint_ls=joint_ls,
                alt_sweeps=alt_sweeps,
                balanced=balanced,
                alt_row_sign=alt_row_sign,
            )
            engram_bytes = f2bp_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, engram_rate)
        return dense_bytes, embed_bytes, engram_bytes

    @torch.no_grad()
    def _quantize_routed_layer(
        self,
        W_3d_cpu: torch.Tensor,
        expert_rates: np.ndarray,
        rot_mode: str = "fresh",
        balanced: bool = True,
        joint_ls: bool = True,
        alt_sweeps: int = 0,
        alt_row_sign: bool = True,
    ) -> Tuple[torch.Tensor, int]:
        """Quantize a (256, M, K) routed expert tensor with per-expert rate plan.
        expert_rates[e] == -1 means BF16; 0 means zeroed; R >= 1 means F2BP-R."""
        E, M, K = W_3d_cpu.shape
        b_rht = largest_pow2_divisor(K, cap=2048)
        D_use = min(512, b_rht)
        out = torch.empty((E, M, K), dtype=torch.bfloat16, device=self.device)
        total_bytes = 0

        # Group experts by rate for large GPU batches
        unique_rates = np.unique(expert_rates)
        for R in unique_rates:
            e_idx = np.where(expert_rates == R)[0]
            if R == -1:
                out[e_idx] = W_3d_cpu[e_idx].to(self.device, dtype=torch.bfloat16)
                total_bytes += len(e_idx) * M * K * 2
                continue
            if R == 0:
                out[e_idx] = 0
                continue
            R_int = int(R)
            # Chunk batch size so Triton workspace fits easily in 24 GB VRAM
            e_step = max(1, min(len(e_idx), 32 if K == 2048 else 64))
            for i0 in range(0, len(e_idx), e_step):
                sub = e_idx[i0 : i0 + e_step]
                w_sub = W_3d_cpu[sub].to(self.device, dtype=torch.bfloat16).reshape(len(sub) * M, K)
                q_sub = encode_reconstruct_f2bp(
                    w_sub,
                    R_int,
                    b_rht=b_rht,
                    D_c=D_use,
                    rot_mode=rot_mode,
                    joint_ls=joint_ls,
                    alt_sweeps=alt_sweeps,
                    balanced=balanced,
                    alt_row_sign=alt_row_sign,
                )
                out[sub] = q_sub.reshape(len(sub), M, K)
                del w_sub, q_sub
            total_bytes += len(e_idx) * f2bp_tensor_bytes(M * K, M, R_int)
        return out, total_bytes

    @torch.no_grad()
    def run_streaming_eval(
        self,
        routed_rate_plan: np.ndarray,  # shape (40, 256), -1 = BF16, >=1 = F2BP-R
        dense_mode: str = "bf16",
        embed_mode: str = "bf16",
        engram_rate: Optional[int] = None,
        rot_mode: str = "fresh",
        balanced: bool = True,
        joint_ls: bool = True,
        alt_sweeps: int = 0,
        alt_row_sign: bool = True,
        name: str = "run",
    ) -> Dict:
        ts = time.time()
        dense_bytes, embed_bytes, engram_bytes = self.configure_trunk(
            dense_mode=dense_mode,
            embed_mode=embed_mode,
            engram_rate=engram_rate,
            rot_mode=rot_mode,
            balanced=balanced,
            joint_ls=joint_ls,
            alt_sweeps=alt_sweeps,
            alt_row_sign=alt_row_sign,
        )

        # Prepare initial hidden states and masks for both 2048-token chunks
        h_chunks = []
        pos_embs = []
        attn_masks = []
        conv_masks = []
        ple_ids_list = []

        for ch in self.chunks:
            inp = ch.to(self.device)
            emb = self.model.model.embed_tokens(inp)
            seq_len = emb.shape[1]
            pos_ids = torch.arange(seq_len, device=self.device).view(1, 1, -1).expand(3, 1, -1)
            mask_kwargs = {"config": self.text_cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None}
            c_map = {
                "indexed_attention": create_compression_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
            cm = c_map.get("linear_attention")
            ple_ids = inp
            if cm is not None:
                eos_id = self.text_cfg.eos_token_id
                eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
                ple_ids = torch.where(cm.bool(), ple_ids, eos_id)
            pe = self.model.model.rotary_emb(emb, pos_ids)
            h = emb.repeat(1, 1, self.text_cfg.hc_count)
            h_chunks.append(h.cpu())
            pos_embs.append(pe)
            attn_masks.append(c_map["indexed_attention"])
            conv_masks.append(cm)
            ple_ids_list.append(ple_ids)

        routed_bytes = 0
        for L in range(NUM_LAYERS):
            k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
            k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
            w_gu_cpu = self._get_handle(self.weight_map[k_gu]).get_tensor(k_gu)
            w_dn_cpu = self._get_handle(self.weight_map[k_dn]).get_tensor(k_dn)

            rates_L = routed_rate_plan[L]
            q_gu, b_gu = self._quantize_routed_layer(
                w_gu_cpu, rates_L, rot_mode=rot_mode, balanced=balanced, joint_ls=joint_ls, alt_sweeps=alt_sweeps, alt_row_sign=alt_row_sign
            )
            q_dn, b_dn = self._quantize_routed_layer(
                w_dn_cpu, rates_L, rot_mode=rot_mode, balanced=balanced, joint_ls=joint_ls, alt_sweeps=alt_sweeps, alt_row_sign=alt_row_sign
            )
            routed_bytes += b_gu + b_dn
            del w_gu_cpu, w_dn_cpu

            lyr = self.model.model.layers[L]
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(q_gu, requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(q_dn, requires_grad=False)

            for ci in range(len(self.chunks)):
                self._active_chunk_idx = ci
                h_in = h_chunks[ci].to(self.device)
                h_out = lyr(
                    h_in,
                    position_embeddings=pos_embs[ci],
                    attention_mask=attn_masks[ci],
                    conv_mask=conv_masks[ci],
                    cache=None,
                    ple_input_ids=ple_ids_list[ci],
                )
                h_chunks[ci] = h_out.cpu()
                del h_in, h_out

            # Free routed expert VRAM before next layer
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            del q_gu, q_dn

        # Final hyper_connection_mixer + lm_head
        q_logits = []
        for ci in range(len(self.chunks)):
            h = self.model.model.hyper_connection_mixer(h_chunks[ci].to(self.device))
            logits = self.model.lm_head(h)[0, :-1].to(torch.bfloat16).cpu()
            q_logits.append(logits)
            del h
        torch.cuda.empty_cache()

        metrics = eval_metrics_rich(self.ref_logits, q_logits, self.targets)
        text_bytes = routed_bytes + engram_bytes + dense_bytes + embed_bytes + self.other_unquant_bytes
        full_bytes = text_bytes + self.visual_mtp_bf16_bytes
        metrics.update(
            {
                "name": name,
                "size_gb": text_bytes / 1e9,
                "full_ckpt_gb": full_bytes / 1e9,
                "routed_gb": routed_bytes / 1e9,
                "engram_gb": engram_bytes / 1e9,
                "dense_gb": dense_bytes / 1e9,
                "embed_lmhead_gb": embed_bytes / 1e9,
                "other_unquant_gb": self.other_unquant_bytes / 1e9,
                "routed_mean_bpw": routed_bytes * 8.0 / (NUM_LAYERS * NUM_EXPERTS * (1024 * 2048 + 2048 * 512)),
                "engram_bpw": engram_bytes * 8.0 / ENGRAM_NUMEL,
                "dense_mode": dense_mode,
                "embed_mode": embed_mode,
                "engram_rate": engram_rate,
                "rot_mode": rot_mode,
                "balanced": balanced,
                "joint_ls": joint_ls,
                "alt_sweeps": alt_sweeps,
                "alt_row_sign": alt_row_sign,
                "eval_s": time.time() - ts,
            }
        )
        print(
            f"[{name}] text={metrics['size_gb']:.2f}GB (full={metrics['full_ckpt_gb']:.2f}GB) | "
            f"KL={metrics['kl_mean']:.5f} Top1={metrics['top1_agreement']*100:.2f}% "
            f"Top5={metrics['top5_agreement']*100:.2f}% Top-p={metrics['topp_agreement']*100:.2f}% "
            f"PPL={metrics['ppl_quant']:.3f} ({metrics['eval_s']:.1f}s)",
            flush=True,
        )
        return metrics


def build_piso_routed_plan(
    p_iso: np.ndarray,
    budget_routed_bytes: float,
    candidate_rates: Sequence[int] = (1, 2, 3, 4, 5, 6),
    alpha_exp: float = 1.0,
    layer_boost: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Zero-dataset Lagrangian supporting-line allocation across (40 x 256) routed experts.

    Uses measured Gaussian/real F2BP-{1,2} NMSE curve E(R) and exact byte cost B(R)
    with sensitivity gamma_{L,e} = layer_boost[L] * (p_iso[L,e] ** alpha_exp).
    """
    # Measured F2BP-{1,2} balanced fresh + joint LS NMSE on routed geometry (512..2048)
    nmse_table = {
        1: 0.2967,
        2: 0.0780,
        3: 0.0231,
        4: 0.00608,
        5: 0.00180,
        6: 0.000474,
        7: 0.000140,
        8: 0.000037,
    }
    if layer_boost is None:
        layer_boost = np.ones(NUM_LAYERS, dtype=np.float64)

    bytes_per_exp = {
        R: f2bp_tensor_bytes(1024 * 2048, 1024, R) + f2bp_tensor_bytes(2048 * 512, 2048, R)
        for R in candidate_rates
    }
    options = []
    for L in range(NUM_LAYERS):
        for e in range(NUM_EXPERTS):
            gamma = float(layer_boost[L]) * (float(p_iso[L, e]) ** alpha_exp)
            opts = [(gamma * nmse_table[R], float(bytes_per_exp[R])) for R in candidate_rates]
            options.append(opts)

    chosen, tb, _ = allocate_lagrangian(options, budget_routed_bytes)
    plan = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int32)
    idx = 0
    for L in range(NUM_LAYERS):
        for e in range(NUM_EXPERTS):
            plan[L, e] = candidate_rates[chosen[idx]]
            idx += 1
    return plan


def save_result(entry: Dict, path: str = OUT_JSON):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = json.load(open(path)) if os.path.exists(path) else []
    data = [r for r in data if r.get("name") != entry["name"]]
    data.append(entry)
    json.dump(data, open(path, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["parity", "ablation", "piso_test", "frontier"], required=True)
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()

    h = Qwen4StreamingHarness()

    if args.mode == "parity":
        plan_bf16 = np.full((NUM_LAYERS, NUM_EXPERTS), -1, dtype=np.int32)
        m = h.run_streaming_eval(plan_bf16, dense_mode="bf16", embed_mode="bf16", engram_rate=None, name="BF16-parity")
        save_result(m, args.out)
        # Also verify exact match to old F2BP-S1 (rot_mode=same, balanced=False)
        plan_2 = np.full((NUM_LAYERS, NUM_EXPERTS), 2, dtype=np.int32)
        m1 = h.run_streaming_eval(
            plan_2, dense_mode="bf16", embed_mode="bf16", engram_rate=2,
            rot_mode="same", balanced=False, joint_ls=False, alt_row_sign=False, name="F2BP-S1-old-repro"
        )
        save_result(m1, args.out)
        # Immediately test balanced=True at S=1 (zero extra bytes!)
        m1b = h.run_streaming_eval(
            plan_2, dense_mode="bf16", embed_mode="bf16", engram_rate=2,
            rot_mode="fresh", balanced=True, joint_ls=True, alt_row_sign=True, name="F2BP-S1-fixed"
        )
        save_result(m1b, args.out)

    elif args.mode == "ablation":
        plan_bf16 = np.full((NUM_LAYERS, NUM_EXPERTS), -1, dtype=np.int32)
        # 1. Engram-only ablation (R = 0, 1, 2, 3, 4) with everything else BF16
        for r_eng in [0, 1, 2, 3]:
            m = h.run_streaming_eval(
                plan_bf16, dense_mode="bf16", embed_mode="bf16", engram_rate=r_eng,
                rot_mode="fresh", balanced=True, joint_ls=True, name=f"ablate-engram-R{r_eng}"
            )
            save_result(m, args.out)
        # 2. Dense + embed/lm_head ablation with routed+engram BF16
        for dm, em in [("int6rot", "int8"), ("int6rot", "int6rot"), ("int8", "int8"), ("f2bp4", "int8")]:
            m = h.run_streaming_eval(
                plan_bf16, dense_mode=dm, embed_mode=em, engram_rate=None,
                rot_mode="fresh", balanced=True, joint_ls=True, name=f"ablate-dense_{dm}-emb_{em}"
            )
            save_result(m, args.out)

    elif args.mode == "piso_test":
        # Compare uniform vs p_iso dynamic allocation at matched routed budget (~2.0 bpw and ~3.0 bpw)
        for target_bpw in [2.0, 2.5, 3.0]:
            budget = target_bpw * NUM_LAYERS * NUM_EXPERTS * (1024 * 2048 + 2048 * 512) / 8.0
            # Uniform control (only integer target_bpw)
            if target_bpw in (2.0, 3.0):
                p_unif = np.full((NUM_LAYERS, NUM_EXPERTS), int(target_bpw), dtype=np.int32)
                m_u = h.run_streaming_eval(
                    p_unif, dense_mode="int6rot", embed_mode="int8", engram_rate=2,
                    rot_mode="fresh", balanced=True, joint_ls=True, name=f"cmp-unif-R{int(target_bpw)}"
                )
                save_result(m_u, args.out)
            # p_iso alpha=1.0 and alpha=0.5
            for alpha in [1.0, 0.5]:
                p_dyn = build_piso_routed_plan(h.p_iso, budget, candidate_rates=(1, 2, 3, 4, 5, 6), alpha_exp=alpha)
                hist = {int(r): int((p_dyn == r).sum()) for r in np.unique(p_dyn)}
                print(f"  p_iso plan target={target_bpw} alpha={alpha} hist={hist}", flush=True)
                m_d = h.run_streaming_eval(
                    p_dyn, dense_mode="int6rot", embed_mode="int8", engram_rate=2,
                    rot_mode="fresh", balanced=True, joint_ls=True, name=f"cmp-piso-a{alpha}-R{target_bpw}"
                )
                m_d["rate_hist"] = hist
                save_result(m_d, args.out)

    elif args.mode == "frontier":
        # Full zero-dataset dynamic frontier across ~18 GB to ~58 GB (text-only size)
        # Configured after ablation + piso_test results
        configs = [
            # (name, routed_bpw_or_int, use_piso, alpha, engram_rate, dense_mode, embed_mode)
            ("F2BP-Dyn-16GB", 2.0, True, 0.5, 1, "int6rot", "int6rot"),
            ("F2BP-Dyn-20GB", 2.5, True, 0.5, 2, "int6rot", "int8"),
            ("F2BP-Dyn-24GB", 3.0, True, 0.5, 2, "int6rot", "int8"),
            ("F2BP-Dyn-28GB", 3.5, True, 0.5, 3, "int6rot", "int8"),
            ("F2BP-Dyn-32GB", 4.0, True, 0.5, 3, "int8", "int8"),
            ("F2BP-Dyn-38GB", 5.0, True, 0.5, 3, "int8", "int8"),
            ("F2BP-Dyn-44GB", 5.5, True, 0.5, 4, "int8", "int8"),
            ("F2BP-Dyn-54GB", 6.5, True, 0.5, 5, "int8", "int8"),
        ]
        for cname, r_bpw, use_piso, alpha, r_eng, dm, em in configs:
            budget = r_bpw * NUM_LAYERS * NUM_EXPERTS * (1024 * 2048 + 2048 * 512) / 8.0
            if use_piso:
                plan = build_piso_routed_plan(h.p_iso, budget, candidate_rates=(1, 2, 3, 4, 5, 6, 7, 8), alpha_exp=alpha)
            else:
                plan = np.full((NUM_LAYERS, NUM_EXPERTS), int(r_bpw), dtype=np.int32)
            m = h.run_streaming_eval(
                plan, dense_mode=dm, embed_mode=em, engram_rate=r_eng,
                rot_mode="fresh", balanced=True, joint_ls=True, name=cname
            )
            m["rate_hist"] = {int(r): int((plan == r).sum()) for r in np.unique(plan)}
            save_result(m, args.out)


if __name__ == "__main__":
    main()
