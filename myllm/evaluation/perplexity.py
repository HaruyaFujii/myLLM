"""ドメイン別 perplexity(Phase 7)。

val の .bin を先頭から重複しない窓で流し、平均 cross-entropy を測る。
  perplexity     = exp(loss)      … 「次トークンの候補が実質何個に絞れているか」
  bits per token = loss / ln 2
  bits per byte  = 総ビット / 総バイト … トークナイザに依存しない比較用(日英・他モデルと比べるときはこれ)
Trainer の途中評価(ランダム窓 20 バッチ)より正確で、実験間の比較に使う。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from myllm.data.tokenize import load_bin
from myllm.tokenizer.bpe import BPETokenizer
from myllm.training.losses_mlx import cross_entropy


@dataclass(frozen=True)
class PerplexityResult:
    name: str
    n_tokens: int
    loss: float
    perplexity: float
    bits_per_token: float
    bits_per_byte: float | None

    def row(self) -> str:
        bpb = f"{self.bits_per_byte:.3f}" if self.bits_per_byte is not None else "-"
        return f"{self.name:<18} {self.n_tokens:>10,} {self.loss:>7.4f} {self.perplexity:>9.2f} {self.bits_per_token:>8.3f} {bpb:>8}"


def token_byte_lengths(tok: BPETokenizer) -> np.ndarray:
    """ID → そのトークンのバイト数(bits/byte 用の索引)。特殊トークンは 0 バイト扱い。"""
    lengths = np.zeros(tok.vocab_size, dtype=np.int64)
    for i, b in tok.vocab.items():
        lengths[i] = len(b)
    return lengths


def evaluate_bin(
    model,
    path: Path,
    seq_len: int,
    name: str | None = None,
    batch_size: int = 16,
    max_tokens: int | None = None,
    tokenizer: BPETokenizer | None = None,
) -> PerplexityResult:
    data = load_bin(path)
    n_windows = (len(data) - 1) // seq_len
    if max_tokens is not None:
        n_windows = min(n_windows, max(1, max_tokens // seq_len))
    if n_windows < 1:
        raise ValueError(f"{path} が seq_len より短い")
    byte_lengths = token_byte_lengths(tokenizer) if tokenizer is not None else None

    total_loss, total_tokens, total_bytes = 0.0, 0, 0
    for start in range(0, n_windows, batch_size):
        idx = np.arange(start, min(start + batch_size, n_windows)) * seq_len
        window = np.stack([data[i : i + seq_len + 1].astype(np.int32) for i in idx])
        x, y = mx.array(window[:, :-1]), mx.array(window[:, 1:])
        loss = cross_entropy(model(x), y)
        mx.eval(loss)
        n = y.size
        total_loss += loss.item() * n
        total_tokens += n
        if byte_lengths is not None:
            total_bytes += int(byte_lengths[window[:, 1:]].sum())
    mean = total_loss / total_tokens
    bpb = (total_loss / math.log(2)) / total_bytes if total_bytes else None
    return PerplexityResult(
        name or path.stem, total_tokens, mean, math.exp(mean), mean / math.log(2), bpb
    )


HEADER = f"{'source':<18} {'tokens':>10} {'loss':>7} {'ppl':>9} {'bits/tok':>8} {'bits/B':>8}"
