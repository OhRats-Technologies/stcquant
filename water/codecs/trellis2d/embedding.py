"""Token embeddings that stay packed: only the rows of the tokens asked for are decoded.

The bytes are those of any packed matrix. The trellis state is the previous symbol of the lane, which is stored, so every
weight can be decoded from two neighbouring symbols and a row needs nothing from other rows but its lanes.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from water.codecs.cpu_reference import lane_rows_cols, load_codebooks
from water.codecs.emit import CODEC_SPECS
from water.codecs.rht import get_rht_perm, get_rht_signs, largest_pow2_divisor, rht_inv


class PackedEmbedding(nn.Module):
    """Rows of a packed matrix by token id, on the device that holds the bytes."""

    def __init__(self, packed: Dict[str, torch.Tensor], dtype: torch.dtype, device: torch.device, norm: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.num_embeddings, self.embedding_dim, self.seed = (int(v) for v in packed["shape"])
        self.rate, self.dtype = float(packed["rate"]), dtype
        self.spec = CODEC_SPECS[self.rate]
        words = packed["W_packed"]
        if self.rate == 4.0:  # (m, k, halves, half tiles, lanes, 4) -> (m, k, half tiles, lanes, 8)
            words = words.permute(0, 1, 3, 4, 2, 5).flatten(-2)
        elif self.rate != 2.0:
            words = words.transpose(-1, -2)
        self.register_buffer("words", words.contiguous().view(torch.int32).to(device), persistent=False)
        self.register_buffer("scale", packed["row_eff_scale"].float().to(device), persistent=False)
        self.register_buffer("columns", 1.0 / packed["col_scale"].float().to(device) if "col_scale" in packed else None, persistent=False)
        table = load_codebooks()[self.rate] if self.spec.codec == "trellis2d" else None
        self.register_buffer("table", None if table is None else torch.from_numpy(table.astype(np.float32)).to(device), persistent=False)

        # Where the 64 column pairs of each of the 16 rows of a half tile are: 4 lanes with 16 steps each.
        rows, cols = lane_rows_cols()
        where = np.empty((16, 64, 2), dtype=np.int64)
        lanes, steps = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
        where[rows, cols] = np.stack([lanes, steps], axis=-1)
        self.register_buffer("lanes", torch.from_numpy(where[:, 0:4, 0].copy()).to(device), persistent=False)
        own = np.stack([np.searchsorted(where[r, 0:4, 0], where[r, :, 0]) for r in range(16)])
        self.register_buffer("lane_of", torch.from_numpy(own).to(device), persistent=False)
        self.register_buffer("step_of", torch.from_numpy(where[:, :, 1].copy()).to(device), persistent=False)
        self.register_buffer("bit", torch.arange(32, device=device) * self.spec.bits_per_pair, persistent=False)
        self.register_buffer("unpermute", get_rht_perm(self.embedding_dim, device, self.seed + 31)[1], persistent=False)
        self.block = largest_pow2_divisor(self.embedding_dim)
        get_rht_signs(self.block, device, self.seed)
        self.embed_norm = norm

    @property
    def packed_bytes(self) -> int:
        return self.words.numel() * 4 + self.scale.numel() * 4

    @torch.no_grad()
    def rows(self, ids: torch.Tensor) -> torch.Tensor:
        """The matrix rows `ids`, without the model's norm."""
        flat = ids.reshape(-1).to(self.words.device)
        half, row = (flat >> 4) & 1, flat & 15
        lanes = self.lanes[row]  # (n, 4)
        words = self.words[flat >> 5, :, half].gather(2, lanes[:, None, :, None].expand(-1, self.words.shape[1], -1, self.words.shape[-1]))
        words = words.long() & 0xFFFFFFFF
        words = torch.cat([words, torch.zeros_like(words[..., :1])], dim=-1)
        at, shift = self.bit >> 5, self.bit & 31
        symbols = ((words[..., at] | (words[..., at + 1] << 32)) >> shift) & ((1 << self.spec.bits_per_pair) - 1)
        if self.table is not None:
            before = torch.cat([torch.zeros_like(symbols[..., :1]), symbols[..., :-1]], dim=-1)
            pairs = self.table[(before & (self.spec.n_states - 1)) * self.spec.n_branches + symbols]
        else:
            bits = self.spec.bits_per_weight
            pairs = torch.stack([symbols & ((1 << bits) - 1), symbols >> bits], dim=-1)
            pairs = (((pairs + (1 << (bits - 1))) & ((1 << bits) - 1)) - (1 << (bits - 1))).float() / float(1 << (bits - 1))
        order = (self.lane_of[row] * 32 + self.step_of[row])[:, None, :, None].expand(-1, pairs.shape[1], -1, 2)
        code = pairs.flatten(2, 3).gather(2, order).reshape(flat.shape[0], -1)[:, : self.embedding_dim]
        plain = rht_inv(code * self.scale[flat, None], self.block, self.seed).index_select(1, self.unpermute)
        if self.columns is not None:
            plain = plain * self.columns
        return plain.to(self.dtype).reshape(*ids.shape, self.embedding_dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        rows = self.rows(ids)
        return rows if self.embed_norm is None else self.embed_norm(rows)
