"""スカラー autograd 用の optimizer(学習用)。

SGD → Momentum → Adam → AdamW の順に、更新式がどう積み上がるかを見る。
式は notes/phase01_backprop.md §4 を参照。
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from myllm.autograd.value import Value


class Optimizer:
    def __init__(self, params: Iterable[Value], lr: float) -> None:
        self.params = list(params)
        self.lr = lr
        self.t = 0  # 何回 step したか(Adam のバイアス補正に使う)

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = 0.0

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """p ← p − lr · g。momentum > 0 なら速度 v を持ち、v ← μv + g, p ← p − lr · v。"""

    def __init__(self, params: Iterable[Value], lr: float = 1e-2, momentum: float = 0.0) -> None:
        super().__init__(params, lr)
        self.momentum = momentum
        self.velocity = [0.0] * len(self.params)

    def step(self) -> None:
        self.t += 1
        for i, p in enumerate(self.params):
            if self.momentum > 0.0:
                self.velocity[i] = self.momentum * self.velocity[i] + p.grad
                p.data -= self.lr * self.velocity[i]
            else:
                p.data -= self.lr * p.grad


class Adam(Optimizer):
    """Adam(Kingma & Ba 2014)。

    m ← β1 m + (1−β1) g          … 勾配の移動平均(一次モーメント)
    v ← β2 v + (1−β2) g²         … 勾配の二乗の移動平均(二次モーメント)
    m̂ = m / (1−β1^t),  v̂ = v / (1−β2^t)   … 初期値 0 に引きずられる分の補正
    p ← p − lr · m̂ / (√v̂ + ε)

    weight_decay > 0 のときは L2 正則化として g に λp を足す(これが元の Adam の作法)。
    """

    def __init__(
        self,
        params: Iterable[Value],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [0.0] * len(self.params)
        self.v = [0.0] * len(self.params)

    def step(self) -> None:
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad + self.weight_decay * p.data  # L2 正則化(勾配に足す)
            self._adam_update(i, p, g)

    def _adam_update(self, i: int, p: Value, g: float) -> None:
        self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
        self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g
        m_hat = self.m[i] / (1.0 - self.beta1**self.t)
        v_hat = self.v[i] / (1.0 - self.beta2**self.t)
        p.data -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)


class AdamW(Adam):
    """AdamW(Loshchilov & Hutter 2017)。

    重み減衰を勾配に混ぜず、パラメータに直接掛ける(decoupled weight decay):
        p ← p − lr · λ · p        … 先に減衰
        p ← p − lr · m̂ / (√v̂ + ε) … 通常の Adam 更新
    Adam の L2 版では、勾配が大きいパラメータほど v̂ が大きくなり減衰が弱まってしまう。
    AdamW はその結合を切る。PyTorch / MLX の AdamW と同じ順序・同じ式。
    """

    def __init__(
        self,
        params: Iterable[Value],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__(params, lr, betas, eps, weight_decay)

    def step(self) -> None:
        self.t += 1
        for i, p in enumerate(self.params):
            p.data -= self.lr * self.weight_decay * p.data  # decoupled weight decay
            self._adam_update(i, p, p.grad)
