"""スカラー自動微分エンジン(学習用)。

Karpathy の micrograd と同じ設計。1 つの数値(スカラー)を包む `Value` が、
「自分がどの演算から、どの入力で作られたか」を覚えておき、`backward()` で
計算グラフを逆順にたどって連鎖律を適用する。

PyTorch の Tensor と同じ「状態を持つ autograd」の作法:
    loss.backward() を呼ぶと、グラフ上の各 Value の .grad に d(loss)/d(value) が溜まる。

理論は notes/phase01_backprop.md を参照。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

Number = int | float


class Value:
    """計算グラフのノード。値 `data` と、損失に対する勾配 `grad` を持つ。"""

    def __init__(self, data: Number, _children: Iterable[Value] = (), _op: str = "") -> None:
        self.data = float(data)
        self.grad = 0.0
        # このノードの grad を入力ノードの grad へ伝える関数。演算ごとに forward 時に登録する。
        self._backward: Callable[[], None] = lambda: None
        self._prev: set[Value] = set(_children)
        self._op = _op  # 表示・デバッグ用

    # ------------------------------------------------------------------
    # 二項演算。forward で値を計算し、同時に「局所勾配の伝え方」を登録する。
    # 同じノードが複数の場所で使われることがあるので、grad は必ず += で累積する。
    # ------------------------------------------------------------------

    def __add__(self, other: Value | Number) -> Value:
        other = _as_value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            # d(a+b)/da = 1, d(a+b)/db = 1
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: Value | Number) -> Value:
        other = _as_value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            # d(ab)/da = b, d(ab)/db = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, exponent: Number) -> Value:
        """定数べき。指数は Value ではなく数値のみ(x ** 2, x ** -1 など)。"""
        if isinstance(exponent, Value):
            raise TypeError("指数には数値のみ使えます(Value 同士のべき乗は未対応)")
        out = Value(self.data**exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            # d(x^n)/dx = n x^(n-1)
            self.grad += exponent * self.data ** (exponent - 1) * out.grad

        out._backward = _backward
        return out

    # ------------------------------------------------------------------
    # 単項関数
    # ------------------------------------------------------------------

    def exp(self) -> Value:
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward() -> None:
            # d(e^x)/dx = e^x = out.data
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self) -> Value:
        out = Value(math.log(self.data), (self,), "log")

        def _backward() -> None:
            # d(ln x)/dx = 1/x
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            # d(tanh x)/dx = 1 - tanh(x)^2
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Value:
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward() -> None:
            # x > 0 なら 1、それ以外 0(x = 0 では 0 とする)
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> Value:
        s = 1.0 / (1.0 + math.exp(-self.data))
        out = Value(s, (self,), "sigmoid")

        def _backward() -> None:
            # d(sigmoid x)/dx = s (1 - s)
            self.grad += s * (1.0 - s) * out.grad

        out._backward = _backward
        return out

    # ------------------------------------------------------------------
    # 上の演算の組み合わせで定義できるもの(自前の backward は不要)
    # ------------------------------------------------------------------

    def __neg__(self) -> Value:
        return self * -1.0

    def __sub__(self, other: Value | Number) -> Value:
        return self + (-_as_value(other))

    def __truediv__(self, other: Value | Number) -> Value:
        return self * _as_value(other) ** -1

    def __radd__(self, other: Number) -> Value:
        return self + other

    def __rmul__(self, other: Number) -> Value:
        return self * other

    def __rsub__(self, other: Number) -> Value:
        return _as_value(other) - self

    def __rtruediv__(self, other: Number) -> Value:
        return _as_value(other) / self

    # ------------------------------------------------------------------
    # 逆伝播
    # ------------------------------------------------------------------

    def backward(self) -> None:
        """このノードを出発点(通常は損失)として、全ノードの grad を計算する。

        手順:
          1. グラフをトポロジカル順に並べる(入力側が先、このノードが最後)。
          2. 自分の grad を 1 にする(d(loss)/d(loss) = 1)。
          3. 逆順に各ノードの _backward を呼ぶ。あるノードの _backward を呼ぶ時点で、
             そのノードの grad は「下流からの寄与がすべて足し終わった状態」になっている。
             これがトポロジカル順が必要な理由。
        """
        topo: list[Value] = []
        visited: set[Value] = set()

        def build(v: Value) -> None:
            if v in visited:
                return
            visited.add(v)
            for child in v._prev:
                build(child)
            topo.append(v)  # 子をすべて追加した後に自分を追加する

        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()

    def __repr__(self) -> str:
        op = f", op={self._op!r}" if self._op else ""
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g}{op})"


def _as_value(x: Value | Number) -> Value:
    """数値なら Value に包む。Value ならそのまま返す。"""
    return x if isinstance(x, Value) else Value(x)
