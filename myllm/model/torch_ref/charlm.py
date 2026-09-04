"""文字レベル言語モデル 3 種(Phase 2、PyTorch)。

言語モデル = 「直前の文脈から次の文字の確率分布を出す」もの。
  1. BigramCount : 直前 1 文字 → 次の文字の出現回数を数えるだけ(学習なし、最尤推定)
  2. BigramNN    : 同じ bigram を、1 層のニューラルネット(Embedding が直接 logits)で学習する
  3. MLPLM       : 直前 k 文字を Embedding → 連結 → 隠れ層 → logits(Bengio et al. 2003)

3 つとも `forward(idx) -> logits` の形を揃え、同じ学習ループ・同じ生成コードで扱う。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BigramCount:
    """カウントに基づく bigram。P(next | prev) = (count[prev, next] + α) / Σ_next (count + α)。

    α はスムージング(ラプラス平滑化)。学習データに一度も出なかった組を確率 0 にすると
    評価データで log(0) = −inf になるので、少しだけ確率を残す。
    """

    context_size = 1

    def __init__(self, vocab_size: int, alpha: float = 1.0) -> None:
        self.vocab_size = vocab_size
        self.alpha = alpha
        self.counts = torch.zeros(vocab_size, vocab_size, dtype=torch.float64)

    def fit(self, ids: torch.Tensor) -> None:
        """ids: 1 次元のトークン列。隣り合う (prev, next) の組を数える。"""
        pairs = torch.stack([ids[:-1], ids[1:]], dim=1)
        flat = pairs[:, 0] * self.vocab_size + pairs[:, 1]
        self.counts += torch.bincount(flat, minlength=self.vocab_size**2).reshape(
            self.vocab_size, self.vocab_size
        )

    def log_probs(self) -> torch.Tensor:
        smoothed = self.counts + self.alpha
        return (smoothed / smoothed.sum(dim=1, keepdim=True)).log()

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (B, 1) → logits (B, V)。log 確率をそのまま logits として返す(softmax すると元の確率)。"""
        return self.log_probs()[idx[:, -1]].float()

    __call__ = forward


class BigramNN(nn.Module):
    """1 層のニューラル bigram。Embedding(V, V) の第 prev 行がそのまま次文字の logits。

    one-hot(prev) @ W と同じ計算。学習が収束すると BigramCount の log 確率に近づく
    (交差エントロピーの最小化 = 最尤推定 だから)。
    """

    context_size = 1

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)
        nn.init.zeros_(self.table.weight)  # 初期状態は一様分布(loss = ln V)から始める

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.table(idx[:, -1])


class MLPLM(nn.Module):
    """Bengio (2003) 型の n-gram ニューラル言語モデル。

    idx (B, k) → Embedding (B, k, d) → 連結 (B, k·d) → Linear → tanh → Linear → logits (B, V)

    文脈長 k を増やしても Embedding は共有されるので、n-gram カウントのように組合せ爆発しない。
    これが「分散表現」の利点で、Transformer に至るまで変わらない基本形。
    """

    def __init__(self, vocab_size: int, context_size: int, emb_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.context_size = context_size
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.hidden = nn.Linear(context_size * emb_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        batch = idx.shape[0]
        emb = self.embedding(idx)  # (B, k, d)
        h = torch.tanh(self.hidden(emb.reshape(batch, -1)))  # (B, hidden)
        return self.output(h)  # (B, V)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
