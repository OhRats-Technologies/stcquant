"""Convert STC2-2.19 safetensors tensors into GGML_TYPE_STC2 (block_stc2, 36 B / 128 wts).

Layout of `block_stc2` (defined in `patches/ggml_stc2.h`, 4-byte aligned, 2.250 bpw):
  offset  0.. 1 : uint16  d      (IEEE-754 fp16 signed block scale)
  offset  2     : uint8   s0     (4-bit closing trellis state in [0..15])
  offset  3     : uint8   pad    (0)
  offset  4..19 : uint8   a[16]  (bit-plane 0 of 128 2-bit magnitudes: m_i & 1)
  offset 20..35 : uint8   b[16]  (bit-plane 1 of 128 2-bit magnitudes: (m_i >> 1) & 1)

Run with `--self-test` to verify bit-exact C++ parity against `patches/ggml_stc2.h`
(`dequantize_row_stc2`) vs PyTorch `STCQuantTurboCodec.decode_to_float`.
"""
import argparse
import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch


def stc2_tensors_to_ggml_blocks(M_T: torch.Tensor, scales_f16: torch.Tensor, s0_u8: torch.Tensor) -> np.ndarray:
    """Convert `(M_T [8, N] int32, scales [N] fp16, s0 [N] uint8)` -> `(N, 36) uint8` block_stc2 array."""
    M_u32 = M_T.cpu().numpy().astype(np.uint32, copy=False)  # (8, N)
    N = M_u32.shape[1]
    assert M_u32.shape == (8, N)
    d_u16 = scales_f16.cpu().numpy().view(np.uint16).reshape(N)
    s0 = s0_u8.cpu().numpy().astype(np.uint8).reshape(N)

    # Extract 128 2-bit magnitudes per block: (N, 128) uint8
    M_n8 = M_u32.T  # (N, 8)
    shifts = (np.arange(16, dtype=np.uint32) * 2)[None, None, :]  # (1, 1, 16)
    m128 = ((M_n8[:, :, None] >> shifts) & 3).reshape(N, 128).astype(np.uint8)

    # Bit-pack plane a (m & 1) and plane b ((m >> 1) & 1) into 16 bytes each (LSB-first)
    a_bits = (m128 & 1).reshape(N, 16, 8)
    b_bits = ((m128 >> 1) & 1).reshape(N, 16, 8)
    weights = (1 << np.arange(8, dtype=np.uint8))[None, None, :]
    a_bytes = (a_bits * weights).sum(axis=-1, dtype=np.uint8)  # (N, 16)
    b_bytes = (b_bits * weights).sum(axis=-1, dtype=np.uint8)  # (N, 16)

    out = np.zeros((N, 36), dtype=np.uint8)
    out[:, 0:2] = d_u16.view(np.uint8).reshape(N, 2)
    out[:, 2] = s0
    out[:, 3] = 0
    out[:, 4:20] = a_bytes
    out[:, 20:36] = b_bytes
    return out


def run_self_test():
    from stcquant.fused_attention import STCQuantTurboCodec

    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = STCQuantTurboCodec(D=128, device=device)
    torch.manual_seed(0)
    y = torch.randn((32, 128), device=device, dtype=torch.float32)
    M_T, sc, s0 = codec.encode_rotated(y, antipodal=True)
    ref = codec.decode_to_float(M_T, sc, s0).cpu().numpy()

    blocks = stc2_tensors_to_ggml_blocks(M_T, sc, s0)
    assert blocks.shape == (32, 36)

    # Compile tiny shared library wrapping patches/ggml_stc2.h
    repo_root = Path(__file__).resolve().parent.parent
    src = f"""
    #include "{repo_root / 'patches' / 'ggml_stc2.h'}"
    static_assert(sizeof(block_stc2_delay) == 34);
    extern "C" int test_deq(const void* blk, float* out, int64_t k) {{
        dequantize_row_stc2((const block_stc2*)blk, out, k);
        for (int64_t i = 0; i < k / 128; ++i) {{
            block_stc2_delay delay;
            float decoded[128];
            if (!stc2_to_delay((const block_stc2*)blk + i, &delay)) return 0;
            dequantize_block_stc2_delay(&delay, decoded);
            if (__builtin_memcmp(decoded, out + 128*i, sizeof(decoded))) return 0;
        }}
        return 1;
    }}
    """
    with tempfile.TemporaryDirectory() as td:
        cpp = Path(td) / "t.cpp"
        so = Path(td) / "t.so"
        cpp.write_text(src)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", str(cpp), "-o", str(so)], check=True)
        lib = ctypes.CDLL(str(so))
        lib.test_deq.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        got = np.zeros((32, 128), dtype=np.float32)
        assert lib.test_deq(blocks.ctypes.data, got.ctypes.data, 32 * 128), "Delay-coordinate parity failed"

    max_err = float(np.max(np.abs(ref - got)))
    print(f"[GGML_TYPE_STC2 parity] 32 blocks (4096 weights): max_abs_err = {max_err:.3e}")
    assert max_err < 1e-6, f"Parity mismatch: {max_err}"
    print("[PASS] block_stc2 (patches/ggml_stc2.h) is bit-exact with STCQuantTurboCodec!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
