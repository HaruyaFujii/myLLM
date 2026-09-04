"""Transformer ブロック(Pre-Norm)。

    x = x + Attention(Norm(x))
    x = x + MLP(Norm(x))

残差接続(x + …)があるので、各サブ層は「x に何を足すか」だけを学べばよい。
恒等写像が初期状態で成り立つため、深く積んでも勾配が届く(Phase 1 §7 の深い MLP との違い)。
Pre-Norm(サブ層の入力を正規化)は Post-Norm(出力を正規化)より学習が安定し、GPT-2 以降の標準。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from myllm.model.config import ModelConfig
from myllm.model.torch_ref.attention import CausalSelfAttention
from myllm.model.torch_ref.mlp import build_mlp
from myllm.model.torch_ref.norm import build_norm


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = build_norm(config)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = build_norm(config)
        self.mlp = build_mlp(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return x
