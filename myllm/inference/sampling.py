"""次トークンのサンプリング(PyTorch テンソル版)。

モデルは logits(語彙サイズ分のスコア)を出す。そこから 1 つのトークンを選ぶ方法が
生成テキストの性格を決める。Phase 2 では greedy / temperature / top-k、Phase 5 で top-p を足す。
"""

from __future__ import annotations

import torch

from myllm.training.losses import softmax


def greedy(logits: torch.Tensor) -> torch.Tensor:
    """最も確率の高いトークンを選ぶ。決定的だが同じ表現を繰り返しやすい。"""
    return logits.argmax(dim=-1)


def sample_with_temperature(
    logits: torch.Tensor, temperature: float = 1.0, generator: torch.Generator | None = None
) -> torch.Tensor:
    """logits / T を softmax して 1 つ引く。

    T < 1 で分布が尖り(greedy に近づく)、T > 1 で平らになる(ランダムに近づく)。
    T → 0 は greedy と同じ。T = 0 は 0 除算になるので greedy に振り分ける。
    """
    if temperature <= 0.0:
        return greedy(logits)
    probs = softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def top_k(
    logits: torch.Tensor, k: int, temperature: float = 1.0, generator: torch.Generator | None = None
) -> torch.Tensor:
    """上位 k 個以外の logits を −inf にしてから temperature サンプリングする。

    確率の低い「変な」トークンを引く事故を防ぐ。k = 1 で greedy と同じ。
    """
    if k <= 0:
        raise ValueError("k は 1 以上")
    k = min(k, logits.shape[-1])
    kth_value = torch.topk(logits, k, dim=-1).values[..., -1:]
    masked = logits.masked_fill(logits < kth_value, float("-inf"))
    return sample_with_temperature(masked, temperature, generator)
