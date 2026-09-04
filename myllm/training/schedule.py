"""学習率スケジュール。

warmup:最初の数百ステップは lr を 0 から線形に上げる。初期の勾配は大きく方向も不安定で、
        いきなり大きな lr を使うと発散する(Adam の v̂ がまだ小さく更新が大きくなる問題も緩和)。
cosine:その後 cos 曲線で min_lr まで下げる。終盤に小さな lr で「谷底に降りる」。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LRSchedule:
    peak_lr: float
    warmup_steps: int
    total_steps: int
    min_lr_ratio: float = 0.1  # min_lr = peak_lr × これ
    kind: str = "cosine"  # "cosine" | "linear" | "constant"

    def __call__(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.peak_lr * (step + 1) / self.warmup_steps
        if self.kind == "constant":
            return self.peak_lr
        progress = min(
            1.0, (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        )
        min_lr = self.peak_lr * self.min_lr_ratio
        if self.kind == "linear":
            return self.peak_lr + (min_lr - self.peak_lr) * progress
        return min_lr + 0.5 * (self.peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
