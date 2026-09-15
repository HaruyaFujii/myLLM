"""Transformer ブロック(Pre-Norm)。`torch_ref/block.py` の移植 + KV Cache の受け渡し。"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from myllm.inference.kv_cache import KVCache
from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.attention import CausalSelfAttention
from myllm.model.mlx_impl.mlp import build_mlp
from myllm.model.mlx_impl.moe import MoEMLP
from myllm.model.mlx_impl.norm import build_norm


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = build_norm(config)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = build_norm(config)
        self.mlp = build_mlp(config)
        self.dropout = nn.Dropout(config.dropout)

    def __call__(self, x: mx.array, cache: KVCache | None = None, return_aux: bool = False):
        """return_aux=True なら (x, MoE の負荷分散損失) を返す(dense ブロックでは 0)。"""
        x = x + self.attn(self.attn_norm(x), cache=cache)
        h = self.mlp_norm(x)
        if return_aux and isinstance(self.mlp, MoEMLP):
            out, aux = self.mlp(h, return_aux=True)
        else:
            out, aux = self.mlp(h), mx.array(0.0)
        x = x + self.dropout(out)
        return (x, aux) if return_aux else x
