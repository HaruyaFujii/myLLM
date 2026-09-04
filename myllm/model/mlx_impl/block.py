"""Transformer ブロック(Pre-Norm)。`torch_ref/block.py` の移植 + KV Cache の受け渡し。"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from myllm.inference.kv_cache import KVCache
from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.attention import CausalSelfAttention
from myllm.model.mlx_impl.mlp import build_mlp
from myllm.model.mlx_impl.norm import build_norm


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = build_norm(config)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = build_norm(config)
        self.mlp = build_mlp(config)
        self.dropout = nn.Dropout(config.dropout)

    def __call__(self, x: mx.array, cache: KVCache | None = None) -> mx.array:
        x = x + self.attn(self.attn_norm(x), cache=cache)
        x = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return x
