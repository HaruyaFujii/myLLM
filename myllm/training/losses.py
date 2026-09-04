"""softmax / log_softmax / cross_entropy の自作(PyTorch テンソル版)。

`torch.nn.functional` にも同じものがあるが、Phase 2 ではまず自分で書き、
数値安定化(log-sum-exp トリック)がなぜ必要かを確かめる。
すべて torch の基本演算だけで組んであるので、autograd はそのまま通る。

理論は notes/phase02_charlm.md を参照。
"""

from __future__ import annotations

import torch


def softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """softmax(z)_i = exp(z_i) / Σ_j exp(z_j)。

    そのまま exp すると z が 100 を超えたあたりで float32 がオーバーフローする。
    softmax は定数シフトに不変(分子分母で打ち消す)なので、最大値を引いてから exp する。
    """
    shifted = logits - logits.max(dim=dim, keepdim=True).values
    exp = shifted.exp()
    return exp / exp.sum(dim=dim, keepdim=True)


def log_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """log softmax(z)_i = z_i − log Σ_j exp(z_j)。

    softmax を取ってから log すると、確率が 0 に近い要素で log(0) = −inf になる。
    先に最大値 m を引き、log Σ exp(z_j − m) + m の形(log-sum-exp)で計算すると安定する。
    """
    shifted = logits - logits.max(dim=dim, keepdim=True).values
    return shifted - shifted.exp().sum(dim=dim, keepdim=True).log()


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """多クラス交差エントロピー(平均)。

    logits: (..., V)、targets: (...) の整数ラベル。
    正解クラスの log 確率を取り出して符号を反転し、平均する。
    負の対数尤度(NLL)と同じもの。一様分布のときの値は ln V。
    """
    log_probs = log_softmax(logits, dim=-1)
    picked = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return -picked.mean()


def bits_per_token(loss_nats: float) -> float:
    """自然対数の loss を bit 単位に変換する(loss / ln 2)。

    文字モデルなら bits per character。1 文字を符号化するのに平均何ビット要るか。
    """
    return loss_nats / torch.log(torch.tensor(2.0)).item()
