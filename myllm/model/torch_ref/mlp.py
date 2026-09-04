"""Transformer ブロックの MLP(位置ごとの 2 層フィードフォワード)。

Attention が「トークン間で情報を混ぜる」層なら、MLP は「各トークンの表現を個別に変換する」層。
パラメータの大半はここにある(d → d_ff → d、d_ff は d の 2.7〜4 倍)。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from myllm.model.config import ModelConfig


class GELUMLP(nn.Module):
    """GPT-2 型:down(gelu(up(x)))。"""

    def __init__(self, d_model: int, d_ff: int, bias: bool) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, d_ff, bias=bias)
        self.down = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


class SwiGLU(nn.Module):
    """Llama 型:down(silu(gate(x)) · up(x))(Shazeer 2020「GLU Variants Improve Transformer」)。

    活性化 silu(gate(x)) が「どの成分を通すか」のゲートになり、up(x) の値を選択的に通す。
    行列が 3 つになるので、同じパラメータ数にするには d_ff を GELU 版の 2/3 にする(config の既定)。
    """

    def __init__(self, d_model: int, d_ff: int, bias: bool) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=bias)
        self.up = nn.Linear(d_model, d_ff, bias=bias)
        self.down = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def build_mlp(config: ModelConfig) -> nn.Module:
    assert config.d_ff is not None
    if config.activation == "gelu":
        return GELUMLP(config.d_model, config.d_ff, config.bias)
    return SwiGLU(config.d_model, config.d_ff, config.bias)
