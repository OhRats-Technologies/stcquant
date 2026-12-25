"""Launch of the Qwen4 kernels (`kernels/qwen4_fast.cu`), compiled with NVRTC like every other kernel."""

from __future__ import annotations

from ctypes import c_float, c_int32, c_uint64
from typing import Callable, Dict, Tuple

import torch

from water.targets.cuda_load import compile_file, launch, module_fns

# Argument types in kernel order (p pointer, f float, i int), and `(blocks, rows, threads)` as a function
# of the arguments. The tensor core kernels take the number of K splits after their own arguments.
_KERNELS: Dict[str, Tuple[str, Callable[..., Tuple[int, int, int]]]] = {
    "hc_norm": ("pppfi", lambda *a: (a[4] * 4, 1, 256)),
    "hc_mix": ("pppi", lambda *a: (a[3] * 8, 1, 256)),
    "hc_inj_proj": ("pppi", lambda *a: (a[3] * 4, 1, 256)),
    "hc_inject": ("pppi", lambda *a: (a[3] * 32, 1, 256)),
    "hc_inject_preact": ("pppi", lambda *a: (a[3] * 32, 1, 256)),
    "gdn_conv_gate_deferred": ("p" * 13 + "ii", lambda *a: (33, 1, 256)),
    "gdn_recurrent_deferred_fusednorm": ("p" * 13 + "fpfii", lambda *a: (32, 1, 256)),
    "attn_qkv_prep": ("p" * 10 + "fiii", lambda *a: (a[11] * 18, 1, 256)),
    "attn_gate_out": ("pppi", lambda *a: (a[3] * 16, 1, 256)),
    "ple_conv_deferred": ("p" * 7 + "ii", lambda *a: (32, 1, 256)),
    "moe_accum_shared": ("p" * 5 + "i", lambda *a: (a[5] * 8, 1, 256)),
    "gdn_ab_proj": ("pppi", lambda *a: (a[3] * 8, 1, 256)),
    "router_top8": ("pppii", lambda *a: (a[4], 1, 256)),
    "hc_prep_tc": ("p" * 7 + "i", lambda *a: (17 if a[2] else 16, a[8], 128)),
    "hc_prep_i8tc": ("p" * 8 + "i", lambda *a: (17 if a[3] else 16, a[9], 128)),
    "hc_up_mixed_tc": ("ppppi", lambda *a: (128, 1, 128)),
    "hc_up_mixed_i8tc": ("pppppi", lambda *a: (128, 1, 128)),
}
_SOURCE_NAMES = {"hc_prep_tc": "hc_prep_tc_splitk", "hc_prep_i8tc": "hc_prep_i8tc_splitk"}
_CTYPES = {"p": c_uint64, "f": c_float, "i": c_int32}


class Qwen4Kernels:
    """One method per kernel, `launch_qwen4_<name>(*arguments, stream)`; the stream must be the current one."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        symbols = [f"qwen4_{_SOURCE_NAMES.get(name, name)}_kernel" for name in _KERNELS]
        fns = module_fns(compile_file("qwen4_fast", device, fast_math=False), symbols)
        for (name, (types, grid)), fn in zip(_KERNELS.items(), fns.values()):
            setattr(self, f"launch_qwen4_{name}", self._launcher(fn, [_CTYPES[t] for t in types], grid))

    def _launcher(self, fn, types, grid):
        def run(*args) -> None:
            blocks, rows, threads = grid(*args)
            launch(fn, blocks, threads, [t(int(a) if t is not c_float else a) for t, a in zip(types, args)], self.device, rows)

        return run


__all__ = ["Qwen4Kernels"]
