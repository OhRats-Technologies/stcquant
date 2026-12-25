#!/usr/bin/env python3
"""CUDA-free check: the synthesized CUDA sources are byte-identical to those before the codegen split."""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.codecs.codegen import synthesize_rate_cuda  # noqa: E402

SHA256 = {
    1.0: "ebb2399abaf86893be2dd8d7beea34c2f9d7ce772f3a7063b5b3b632514bcb87",
    1.5: "489a7f5f6c79488439d8437890a33c60f2652e6974fce1246d69dc492f1a0366",
    2.0: "a4e7ff7af34f7226e74397b1e3a69bd47cdc13de9088fd84f89f51cf9e3d2964",
    2.5: "8ba5519a744d26fd971fce29ec6197a58bf79201b09eb360648b028ea0736301",
    3.0: "0ef13e92f55f04c4eab4f92cc9c9e87436b96e66424030f98c3f28774e2bdf33",
    3.5: "76079061dccc6566b8aa7905dc3f90afafcdc5fad85287951e222bba9d84d4c3",
    4.0: "fa573a57d83ef03b9af2d9c9ea33bb3b0b85b5d44ef6acb5f4ea147288d6fc3a",
    5.0: "bf0b2a98a68c4a39acd65de72da464eb87ff128095716813e78c272c8d2b21ea",
    6.0: "27f06da9130f56e5d64b7330615600a60f6c9249f96bf61b3aa8d2cf899a85fa",
    8.0: "982ce05f1d2cf11e563727e3077721a19281d3a332fdfa945800c40a5cec0f3a",
}

for rate, want in SHA256.items():
    got = hashlib.sha256(synthesize_rate_cuda(rate).encode()).hexdigest()
    assert got == want, f"rate {rate}: generated CUDA source changed ({got})"
print(f"[ok] {len(SHA256)} synthesized CUDA sources unchanged")
