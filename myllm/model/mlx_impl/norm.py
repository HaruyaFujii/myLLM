"""正規化層:LayerNorm と RMSNorm(MLX 実装)。

`torch_ref/norm.py` の忠実な移植。理論的な背景(Pre-Norm、RMSNorm が中心化を省く理由など)は
そちらの docstring を参照。
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from myllm.model.config import ModelConfig


class LayerNorm(nn.Module):
    """y = (x − mean) / sqrt(var + eps) · weight + bias(最後の次元で正規化)。GPT-2 型。"""

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))
        if bias:
            self.bias = mx.zeros((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        mean = mx.mean(x, axis=-1, keepdims=True)
        var = mx.var(x, axis=-1, keepdims=True)  # ddof=0 が既定 = 母分散(N で割る)
        y = (x - mean) * mx.rsqrt(var + self.eps) * self.weight
        return y + self.bias if "bias" in self else y


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x²) + eps) · weight。平均を引かない・bias もない LayerNorm の簡略版。

    Zhang & Sennrich (2019)。Llama / Qwen が採用。
    統計量は float32 で計算する(bf16 で x² の和を取ると精度が足りない)。
    """

    def __init__(self, dim: int, eps: float = 1e-5, fast: bool = False) -> None:
        super().__init__()
        self.eps = eps
        self.fast = (
            fast  # True なら Metal の融合カーネル mx.fast.rms_norm(自作版と一致をテスト済み)
        )
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        if self.fast:
            return mx.fast.rms_norm(x, self.weight, self.eps)
        # 半精度(fp16 / bf16)なら float32 に上げて統計量を計算する。float32 はそのまま
        xf = x.astype(mx.float32) if x.dtype in (mx.float16, mx.bfloat16) else x
        rms_inv = mx.rsqrt(mx.mean(xf**2, axis=-1, keepdims=True) + self.eps)
        return (xf * rms_inv).astype(x.dtype) * self.weight


def build_norm(config: ModelConfig) -> nn.Module:
    if config.norm_type == "layernorm":
        return LayerNorm(config.d_model, config.norm_eps, bias=config.bias)
    return RMSNorm(config.d_model, config.norm_eps, fast=config.fast_kernels)
