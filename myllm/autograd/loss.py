"""スカラー autograd 用の損失関数。"""

from __future__ import annotations

from collections.abc import Sequence

from myllm.autograd.value import Value


def mse(preds: Sequence[Value], targets: Sequence[float]) -> Value:
    """平均二乗誤差 (1/n) Σ (pred − target)²。回帰用。"""
    if len(preds) != len(targets):
        raise ValueError("preds と targets の長さが違います")
    total = sum(((p - t) ** 2 for p, t in zip(preds, targets, strict=True)), Value(0.0))
    return total / len(preds)


def binary_cross_entropy(
    probs: Sequence[Value], targets: Sequence[float], eps: float = 1e-7
) -> Value:
    """二値分類の交差エントロピー −(1/n) Σ [t log p + (1−t) log(1−p)]。

    p は確率(sigmoid の出力)。log(0) を避けるため p を [eps, 1−eps] に押し込むが、
    if 文で切ると微分が途切れるので、アフィン変換 p' = p(1−2eps) + eps で滑らかに縮める。
    """
    if len(probs) != len(targets):
        raise ValueError("probs と targets の長さが違います")
    total = Value(0.0)
    for p, t in zip(probs, targets, strict=True):
        p_safe = p * (1.0 - 2.0 * eps) + eps
        total = total + (-(t * p_safe.log() + (1.0 - t) * (1.0 - p_safe).log()))
    return total / len(probs)
