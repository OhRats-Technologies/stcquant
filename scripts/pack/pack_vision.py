#!/usr/bin/env python3
"""Pack the matrices of an image tower. The result goes to `--source-dir`, like the tensors of the original.

  PYTHONPATH=. python scripts/pack/pack_vision.py --original REPO --prefix model.vision_ --rate 6 --out FOLDER

The tower runs dense: its matrices are unpacked when it is loaded, so this makes the download smaller and not the memory.
"""

import argparse
import os
import shutil
import sys

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.trellis2d.encode import pack_tensor_trellis2d  # noqa: E402
from water.runtime.hub_tensors import HubTensors  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", required=True, help="Hugging Face repository")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hub, tensors, before = HubTensors(args.original), {}, 0
    for name in sorted(k for k in hub.files if k.startswith(args.prefix)):
        t = hub.read(name)
        before += t.numel() * t.element_size()
        if t.ndim == 2 and min(t.shape) >= 128 and "embed" not in name:
            for part, v in pack_tensor_trellis2d(t, args.rate, device).items():
                tensors[f"{name}::{part}"] = v.contiguous()
        else:
            tensors[name] = t.contiguous()
    os.makedirs(args.out)
    save_file(tensors, os.path.join(args.out, "model.safetensors"))
    for file in ("preprocessor_config.json", "processor_config.json"):
        try:
            shutil.copy(hf_hub_download(args.original, file), os.path.join(args.out, file))
        except EntryNotFoundError:
            pass  # a model has one of them or both
    after = sum(v.numel() * v.element_size() for v in tensors.values())
    print(f"{before / 1e9:.2f} GB to {after / 1e9:.2f} GB in {args.out}")


if __name__ == "__main__":
    main()
