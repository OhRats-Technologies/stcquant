"""Repack safetensors STC2 Turbo tensors into the SWAR kernel A/B/H layout.

Input per tensor: ``stc2_m`` uint32 words with shape ``(M, KB, 8)`` (KB = cols/128 blocks,
8 words per block), ``stc2_scale`` fp16 ``(M, KB)``, ``stc2_s0`` uint8 ``(M, KB)``, and the
original matrix ``shape`` (M, KB*128). Output arrays for `patches/stc2_swar_dp4a.cu`:

- ``A``, ``B``: uint32 ``(KB, 4, M)``; word ``w`` byte ``c`` bit ``j`` is the a/b plane bit of
  element ``w*32 + c*8 + j`` within the block. Magnitude index bit0 is the a plane, bit1 the
  b plane (level LUT {12, 41, 72, 127} in the kernel).
- ``H``: uint32 ``(KB, M)``; low 16 bits are the fp16 block scale, bits 16-19 the initial
  trellis state ``s0 & 15``.

Signs are not stored: the kernel reconstructs them from the trellis rollout over a XOR b,
which the torch decoder computes as the identical Gray-code fold (verified numerically).
"""
from __future__ import annotations

import numpy as np


def repack_stc2(m_words: np.ndarray, scale: np.ndarray, s0: np.ndarray):
    """Vectorized repack. m_words: uint32 (M, KB, 8); scale: fp16 (M, KB); s0: uint8 (M, KB)."""
    m_words = np.asarray(m_words, dtype=np.uint32)
    if m_words.ndim != 3 or m_words.shape[2] != 8:
        raise ValueError(f"expected stc2_m shape (M, KB, 8), got {m_words.shape}")
    M, KB, _ = m_words.shape
    # halves: (M, KB, wi=8, half=2) -> 16-bit chunk per (wi, half), 8 elements each
    halves = np.stack([m_words & 0xFFFF, (m_words >> 16) & 0xFFFF], axis=-1)
    # m2: (M, KB, wi, half, j) -> (M, KB, 128) in element order wi*16 + half*8 + j
    shifts = (2 * np.arange(8, dtype=np.uint32)).reshape(1, 1, 1, 1, 8)
    m2 = ((halves[..., None] >> shifts) & 3).reshape(M, KB, 128).astype(np.uint8)
    a_bits = (m2 & 1).reshape(M, KB, 4, 4, 8)   # (w, c, bitpos)
    b_bits = ((m2 >> 1) & 1).reshape(M, KB, 4, 4, 8)
    bitpos_w = (8 * np.arange(4, dtype=np.uint32)).reshape(1, 1, 1, 4, 1)
    byte_w = np.arange(8, dtype=np.uint32).reshape(1, 1, 1, 1, 8)
    A = ((a_bits.astype(np.uint32) << (bitpos_w + byte_w)).sum(axis=(3, 4))).transpose(1, 2, 0).astype(np.uint32)
    B = ((b_bits.astype(np.uint32) << (bitpos_w + byte_w)).sum(axis=(3, 4))).transpose(1, 2, 0).astype(np.uint32)
    scale_bits = np.asarray(scale, dtype=np.float16).view(np.uint16).astype(np.uint32)
    s0v = (np.asarray(s0).astype(np.uint32) & 15) << np.uint32(16)
    H = (scale_bits | s0v).T.copy()              # (KB, M)
    return np.ascontiguousarray(A), np.ascontiguousarray(B), np.ascontiguousarray(H)


def repack_tensor(tensors: dict):
    """Repack one packed tensor given its stc2_m/stc2_scale/stc2_s0/shape entries."""
    m = tensors['stc2_m']
    scale = tensors['stc2_scale']
    s0 = tensors['stc2_s0']
    shape = tuple(int(x) for x in tensors['shape'])
    rows, cols = shape
    if cols % 128:
        raise ValueError(f"cols {cols} not divisible by 128")
    kb = cols // 128
    m = np.asarray(m).reshape(rows, kb, 8)
    scale = np.asarray(scale).reshape(rows, kb)
    s0 = np.asarray(s0).reshape(rows, kb)
    A, B, H = repack_stc2(m, scale, s0)
    return {'A': A, 'B': B, 'H': H, 'shape': shape}
