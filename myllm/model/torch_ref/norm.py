"""正規化層:LayerNorm と RMSNorm(学習用実装)。

深い残差ネットで各層の入力のスケールを揃え、勾配消失・爆発を防ぐ(Phase 1 §7 の深い MLP が
学習できなかった問題への対策)。Pre-Norm(残差に足す前に正規化)で使う。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from myllm.model.config import ModelConfig


class LayerNorm(nn.Module):
    """y = (x − mean) / sqrt(var + eps) · weight + bias(最後の次元で正規化)。GPT-2 型。"""

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # 母分散(N で割る)
        y = (x - mean) * torch.rsqrt(var + self.eps) * self.weight
        return y + self.bias if self.bias is not None else y


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x²) + eps) · weight。平均を引かない・bias もない LayerNorm の簡略版。

    Zhang & Sennrich (2019)。中心化を省いても性能が落ちず、計算が 1 割ほど軽い。Llama / Qwen が採用。
    統計量は float32 で計算する(bf16 で x² の和を取ると精度が足りない)。
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 半精度(fp16 / bf16)なら float32 に上げて統計量を計算する。float32 / float64 はそのまま
        xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        rms_inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms_inv).to(x.dtype) * self.weight


def build_norm(config: ModelConfig) -> nn.Module:
    if config.norm_type == "layernorm":
        return LayerNorm(config.d_model, config.norm_eps, bias=config.bias)
    return RMSNorm(config.d_model, config.norm_eps)
