#!/usr/bin/env python3
"""CUDA-free check: the synthesized CUDA sources are byte-identical to those before the codegen split."""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.codecs.codegen import synthesize_rate_cuda  # noqa: E402

SHA256 = {
    1.0: "2d1edebbc857405e3be56a7d94f5cf322fe31c1eaaa243e80d366799656d54d4",
    1.5: "8f06eb73f641bd009320c1f8c6c579a3a09a8923cd8d1b1ea529f3e74851e8b2",
    2.0: "7b76b9fe348906a4c12a19c0f0b998b9a535accc788227028455a051b67db01c",
    2.5: "bf5deced2ab39d7dd43bf51f9416be37c33560058a0cfac7fa4691337ba67552",
    3.0: "07e4915f903b917ddde83f5279662b96787c22f90ba47dfa570ae458dc96b387",
    3.5: "aae63bba41f17dafea9b192150675afc36d0703652e4c5d6449bc0bbba500ca4",
    4.0: "6832ea3fe367e4906e6b6c3b5c59d6b151bcbe02c17f1eb1513d7b9310b420b5",
    5.0: "ca8b8a3b2d285a398ddc43ed81dfb5983d4cc7bd15e49c47ad68f973f6945496",
    6.0: "9132d6101187e1011f40438c61f4888aeb563a086d0bd5e6326d9a7d97d7422d",
    8.0: "ce71c88f7e7af570bcd6f8c6f5cb9624514d6d06c13254cc29de8fa11cb7fdce",
}

for rate, want in SHA256.items():
    got = hashlib.sha256(synthesize_rate_cuda(rate).encode()).hexdigest()
    assert got == want, f"rate {rate}: generated CUDA source changed ({got})"
print(f"[ok] {len(SHA256)} synthesized CUDA sources unchanged")
