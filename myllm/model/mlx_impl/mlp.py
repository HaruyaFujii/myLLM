"""Transformer ブロックの MLP(位置ごとの 2 層フィードフォワード)。

`torch_ref/mlp.py` の忠実な移植。GELU / SwiGLU の理屈はそちらの docstring を参照。
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from myllm.model.config import ModelConfig


class GELUMLP(nn.Module):
    """GPT-2 型:down(gelu(up(x)))。"""

    def __init__(self, d_model: int, d_ff: int, bias: bool) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, d_ff, bias=bias)
        self.down = nn.Linear(d_ff, d_model, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down(nn.gelu(self.up(x)))


class SwiGLU(nn.Module):
    """Llama 型:down(silu(gate(x)) · up(x))(Shazeer 2020「GLU Variants Improve Transformer」)。"""

    def __init__(self, d_model: int, d_ff: int, bias: bool) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=bias)
        self.up = nn.Linear(d_model, d_ff, bias=bias)
        self.down = nn.Linear(d_ff, d_model, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down(nn.silu(self.gate(x)) * self.up(x))


def build_mlp(config: ModelConfig) -> nn.Module:
    assert config.d_ff is not None
    if config.moe_experts > 0:
        from myllm.model.mlx_impl.moe import MoEMLP

        if config.activation != "swiglu" or config.bias:
            raise ValueError("MoE は SwiGLU・bias なしのみ対応")
        return MoEMLP(config.d_model, config.d_ff, config.moe_experts, config.moe_top_k)
    if config.activation == "gelu":
        return GELUMLP(config.d_model, config.d_ff, config.bias)
    return SwiGLU(config.d_model, config.d_ff, config.bias)
