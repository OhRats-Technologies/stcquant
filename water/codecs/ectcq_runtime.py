"""VRAM-resident compressed Water-v1 inference runtime.

Keeps packed rANS + ECTCQ weight streams permanently in GPU VRAM (~8.7 GB for
Muse-Glimmer-1.5-30B `water-12g` text weights, ~12.6 GB with BF16 vision) and
executes each linear layer via on-the-fly GPU rANS decode + activation-space
orthogonal RHT (avoiding O(N*K) weight-space inverse FWHT completely).
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

from water.codecs.rans import _get_rans_lib, _k_lut, unpack_rht_ectcq
from water.codecs.rht import get_rht_perm, largest_pow2_divisor, rht_fwd, rht_inv


class WaterLinear(nn.Module):
    """Drop-in replacement for `nn.Linear` storing compressed Water-v1 streams in VRAM."""

    def __init__(
        self,
        packed: Dict[str, torch.Tensor],
        bias: Optional[torch.Tensor],
        dtype: torch.dtype,
        device: torch.device,
    ):
        super().__init__()
        self.dtype = dtype
        self.dev = device
        self.mode = int(packed["mode"].item())
        self.N, self.K, self.T, self.kmax, self.lanes, self.seed_offset = [
            int(x) for x in packed["shape"].tolist()
        ]
        self.in_features = self.K
        self.out_features = self.N
        self.b_k = largest_pow2_divisor(self.K)
        self.b_n = largest_pow2_divisor(self.N)

        if bias is not None:
            self.register_buffer("bias", bias.to(device=device, dtype=dtype), persistent=False)
        else:
            self.bias = None

        if self.mode == 0:
            return
        if self.mode == 1:
            self.register_buffer("raw", packed["raw"].to(device=device, dtype=dtype), persistent=False)
            return

        delta, sc = [float(x) for x in packed["scalars"].tolist()]
        self.delta = delta
        self.sc = sc
        self.k_bits = int(packed["k_bits"].item()) if "k_bits" in packed else 12
        freq_k_np = packed["freq_k"].cpu().numpy().astype(np.int64).astype(np.int32)
        self.stride_k = int(freq_k_np.shape[1])
        cum_k_np = np.zeros_like(freq_k_np)
        cum_k_np[:, 1:] = np.cumsum(freq_k_np, axis=1)[:, :-1]
        lut_k_np = _k_lut(freq_k_np, self.k_bits)

        self.register_buffer("freq_u0", packed["freq_u0"].to(device), persistent=False)
        self.register_buffer("freq_k", torch.from_numpy(freq_k_np).to(device), persistent=False)
        self.register_buffer("cum_k", torch.from_numpy(cum_k_np).to(device), persistent=False)
        self.register_buffer("lut_k", torch.from_numpy(lut_k_np).to(device), persistent=False)
        self.register_buffer("payload", packed["payload"].to(device), persistent=False)
        self.register_buffer("lane_offs", packed["lane_offs"].to(device), persistent=False)
        self.register_buffer("lane_states", packed["lane_states"].to(device), persistent=False)

        if "col_scale" in packed:
            self.register_buffer(
                "col_inv", (1.0 / packed["col_scale"].to(device, dtype=torch.float32)), persistent=False
            )
        else:
            self.col_inv = None

        if "row_scale" in packed:
            self.register_buffer(
                "row_inv", (1.0 / packed["row_scale"].to(device, dtype=torch.float32)), persistent=False
            )
        else:
            self.row_inv = None

        if self.mode == 2:
            row_sign = torch.where((torch.arange(self.N, device=device) & 1) == 0, 1.0, -1.0)
            self.register_buffer("row_sign", row_sign, persistent=False)
        else:
            self.row_sign = None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == 0:
            out = torch.zeros((*x.shape[:-1], self.N), device=x.device, dtype=x.dtype)
            return out + self.bias if self.bias is not None else out
        if self.mode == 1:
            return F.linear(x, self.raw, self.bias)

        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, self.K).float()
        if self.col_inv is not None:
            xf = xf * self.col_inv

        # Decode U into reusable-size scratch tensor (M, T) -> (N, K)
        M = (self.N * self.K) // self.T
        U = torch.empty((M, self.T), device=self.dev, dtype=torch.float32)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        _get_rans_lib().launch_decode(
            self.payload.data_ptr(), self.lane_offs.data_ptr(), self.lane_states.data_ptr(),
            M, self.T, self.kmax, self.stride_k, self.k_bits, self.lanes, self.delta,
            self.freq_u0.data_ptr(), self.freq_k.data_ptr(), self.cum_k.data_ptr(), self.lut_k.data_ptr(),
            U.data_ptr(), stream,
        )
        U_mat = U.reshape(self.N, self.K)

        if self.mode == 3:
            _, inv_n = get_rht_perm(self.N, self.dev, self.seed_offset + 17)
            perm_k, _ = get_rht_perm(self.K, self.dev, self.seed_offset + 31)
            # x_rot = rht_fwd(x_col[:, perm_k], b_k)
            x_rot = rht_fwd(xf.index_select(1, perm_k), self.b_k, self.seed_offset)
            # Matmul in BF16 Tensor Cores (fast) or FP32; match BF16 unpacked weight precision
            y_rot = F.linear(x_rot.to(self.dtype), U_mat.to(self.dtype)).float() * self.sc
            del U, U_mat
            y = rht_inv(y_rot, self.b_n, self.seed_offset + 1).index_select(1, inv_n)
            if self.row_inv is not None:
                y = y * self.row_inv
        else:
            # mode == 2: W = row_sign * row_inv * rht_inv(sc * U) * col_inv
            x_rot = rht_fwd(xf, self.b_k, self.seed_offset)
            y = F.linear(x_rot.to(self.dtype), U_mat.to(self.dtype)).float() * self.sc
            del U, U_mat
            y = y * self.row_sign
            if self.row_inv is not None:
                y = y * self.row_inv

        out = y.reshape(*orig_shape, self.N).to(x.dtype)
        if self.bias is not None:
            out = out + self.bias
        return out


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module):
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


@torch.no_grad()
def load_water_model_vram(
    water_dir: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    load_vision: bool = False,
    embed_on_cpu: bool = True,
    config_dir: Optional[str] = None,
):
    """Load a Water-v1 checkpoint directly into VRAM with zero full-BF16 expansion."""
    t0 = time.time()
    dev = torch.device(device)
    cfg_src = config_dir or (water_dir if os.path.isfile(os.path.join(water_dir, "config.json")) else json.load(open(os.path.join(water_dir, "water_manifest.json"))).get("source", water_dir))
    cfg = AutoConfig.from_pretrained(cfg_src, trust_remote_code=True)
    archs = getattr(cfg, "architectures", []) or []
    is_vlm = any("ConditionalGeneration" in a or "Vision" in a for a in archs)
    cls = AutoModelForImageTextToText if (is_vlm and AutoModelForImageTextToText is not None) else AutoModelForCausalLM

    # Instantiate skeleton on meta device (0 bytes RAM/VRAM)
    with torch.device("meta"):
        model = cls.from_config(cfg, trust_remote_code=True)
    model.eval()

    manifest = json.load(open(os.path.join(water_dir, "water_manifest.json")))
    wmap: Dict[str, str] = manifest["weight_map"]
    tmeta: Dict[str, dict] = manifest["tensors"]

    by_shard: Dict[str, list] = {}
    for name, sh in wmap.items():
        by_shard.setdefault(sh, []).append(name)

    # Track linear modules so we replace nn.Linear -> WaterLinear
    linear_modules = {mname for mname, mod in model.named_modules() if isinstance(mod, nn.Linear)}
    pending_biases: Dict[str, torch.Tensor] = {}
    water_linears: Dict[str, WaterLinear] = {}

    for sh, names in sorted(by_shard.items()):
        with safe_open(os.path.join(water_dir, sh), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for name in names:
                meta = tmeta.get(name, {})
                mode = meta.get("mode", "raw")
                is_vision = any(tok in name for tok in ("vision_tower", "visual", "vision_adapter", "vision_projection"))
                if is_vision and not load_vision:
                    continue
                target_dev = dev

                if mode == "raw":
                    t = f.get_tensor(name)
                    if name.endswith(".bias") and name[:-5] in linear_modules:
                        mpath = name[:-5]
                        if mpath in water_linears:
                            water_linears[mpath].register_buffer("bias", t.to(device=dev, dtype=dtype), persistent=False)
                        else:
                            pending_biases[mpath] = t
                        continue
                    # Materialize non-compressed parameter/buffer directly on target_dev
                    parts = name.split(".")
                    parent = model
                    for p in parts[:-1]:
                        parent = getattr(parent, p)
                    attr = parts[-1]
                    if attr in parent._parameters:
                        parent._parameters[attr] = nn.Parameter(t.to(device=target_dev, dtype=t.dtype), requires_grad=False)
                    else:
                        parent.register_buffer(attr, t.to(device=target_dev, dtype=t.dtype))
                else:
                    prefix = f"{name}.__water__."
                    packed = {k[len(prefix):]: f.get_tensor(k) for k in keys if k.startswith(prefix)}
                    if name.endswith(".weight") and name[:-7] in linear_modules:
                        mpath = name[:-7]
                        bias = pending_biases.pop(mpath, None)
                        wl = WaterLinear(packed, bias, dtype=dtype, device=dev)
                        _set_submodule(model, mpath, wl)
                        water_linears[mpath] = wl
                    else:
                        # Embedding table: unpack once; place on CPU for O(1) lookup with 0 VRAM
                        rec = unpack_rht_ectcq(packed, dtype=dtype, device=dev)
                        parts = name.split(".")
                        parent = model
                        for p in parts[:-1]:
                            parent = getattr(parent, p)
                        attr = parts[-1]
                        emb_dev = torch.device("cpu") if embed_on_cpu else dev
                        parent._parameters[attr] = nn.Parameter(rec.to(emb_dev), requires_grad=False)
                        if emb_dev.type == "cpu":
                            # Wrap embedding forward so input_ids on GPU cleanly index CPU table and return on GPU
                            emb_mod = parent
                            orig_fwd = emb_mod.forward
                            def _cpu_emb_fwd(input_ids, _orig=orig_fwd, _dev=dev):
                                out = _orig(input_ids.cpu())
                                return out.to(_dev, non_blocking=True)
                            emb_mod.forward = _cpu_emb_fwd
                    del packed

    # Materialize any non-persistent rotary/RoPE buffers that stayed on meta
    for mname, mod in model.named_modules():
        if hasattr(mod, "inv_freq") and mod.inv_freq.device.type == "meta":
            if hasattr(mod, "compute_default_rope_parameters"):
                inv_freq, _ = mod.compute_default_rope_parameters(mod.config)
                mod.inv_freq = nn.Buffer(inv_freq.to(dev), persistent=False)
                mod.original_inv_freq = nn.Buffer(inv_freq.clone().to(dev), persistent=False)
            elif hasattr(mod, "compute_axial_rope_parameters") and load_vision:
                inv_freq, _ = mod.compute_axial_rope_parameters(mod.config)
                mod.inv_freq = nn.Buffer(inv_freq.to(dev), persistent=False)
                mod.original_inv_freq = nn.Buffer(inv_freq.clone().to(dev), persistent=False)

    for _mname, mod in model.named_modules():
        if hasattr(mod, "inv_freq") and hasattr(mod, "compute_default_rope_parameters"):
            _orig_rope = mod.forward
            def _safe_rope(x, position_ids, _orig=_orig_rope):
                return _orig(x, position_ids.to(x.device))
            mod.forward = _safe_rope

    torch.cuda.empty_cache()
    vram_gb = torch.cuda.memory_allocated(dev) / 1e9
    print(
        f"[water.codecs.ectcq_runtime] Loaded {len(water_linears)} WaterLinear layers in {time.time()-t0:.1f}s | "
        f"VRAM allocated = {vram_gb:.2f} GB",
        flush=True,
    )
    return model
