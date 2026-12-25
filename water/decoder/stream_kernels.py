"""Launch of the kernels in `kernels/streams.cu`: residual streams, n-gram memory and routed experts."""
from __future__ import annotations

import functools
from typing import Callable, Dict, Tuple

import torch

from water.targets.cuda_load import compile_file, launch, module_fns

# The sizes these kernels are written for.
STREAMS, WIDTH, RANK, ROUTED, EXPERTS = 4, 2048, 256, 8, 256
BLOCK_TOKENS = 8  # the tensor core kernels of the mix take up to this many tokens

# Blocks, rows of blocks and threads for `tokens` tokens. The tensor core kernels split their input over `SPLITS` rows.
SPLITS = 8
_GRIDS: Dict[str, Callable[[int], Tuple[int, int, int]]] = {
    "hc_norm": lambda t: (t * STREAMS, 1, 256),
    "hc_mix": lambda t: (t * 8, 1, 256),
    "hc_inj_proj": lambda t: (t * STREAMS, 1, 256),
    "hc_inject": lambda t: (t * 32, 1, 256),
    "hc_inject_preact": lambda t: (t * 32, 1, 256),
    "hc_prep": lambda t: (17, SPLITS, 128),
    "hc_up_mixed": lambda t: (128, 1, 128),
    "ple_conv_deferred": lambda t: (32, 1, 256),
    "moe_accum_shared": lambda t: (t * 8, 1, 256),
    "router_top8": lambda t: (t, 1, 256),
}


@functools.lru_cache(maxsize=None)
def _kernels(device: torch.device) -> Dict[str, object]:
    fns = module_fns(compile_file("streams", device, fast_math=False), [f"{name}_kernel" for name in _GRIDS])
    return dict(zip(_GRIDS, fns.values()))


def run_stream_kernel(name: str, tokens: int, *args) -> None:
    """Launch `name` on tensors, integers and FP32 numbers, in the order of the kernel's arguments."""
    device = next(a.device for a in args if isinstance(a, torch.Tensor))
    blocks, rows, threads = _GRIDS[name](tokens)
    launch(_kernels(device)[name], blocks, threads, args, device, rows=rows)
