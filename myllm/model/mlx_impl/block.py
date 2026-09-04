"""Transformer ブロック(Pre-Norm)。`torch_ref/block.py` の忠実な移植。

    x = x + Attention(Norm(x))
    x = x + MLP(Norm(x))

Pre-Norm と残差接続の理屈はそちらの docstring を参照。
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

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

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return x
