"""スカラー autograd 上の最小ニューラルネット部品。

Neuron(1 個の重み付き和 + 活性化)→ Layer(Neuron を並べる)→ MLP(Layer を積む)。
PyTorch の nn.Module / nn.Linear に対応する概念を、スカラーで愚直に書いたもの。
"""

from __future__ import annotations

import math
import random
from typing import Literal

import numpy as np

from myllm.autograd.value import Value

Nonlin = Literal["tanh", "relu", "sigmoid"] | None


class Module:
    """パラメータを持つものの基底。PyTorch の nn.Module の最小版。"""

    def parameters(self) -> list[Value]:
        return []

    def zero_grad(self) -> None:
        # backward は grad を += で累積するので、毎ステップの前にゼロに戻す
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    """出力 = nonlin(Σ w_i x_i + b)。"""

    def __init__(self, n_in: int, nonlin: Nonlin, rng: random.Random) -> None:
        # PyTorch の nn.Linear と同じ初期化:U(-1/√n_in, 1/√n_in)
        bound = 1.0 / math.sqrt(n_in)
        self.w = [Value(rng.uniform(-bound, bound)) for _ in range(n_in)]
        self.b = Value(rng.uniform(-bound, bound))
        self.nonlin = nonlin

    def __call__(self, x: list[Value] | list[float]) -> Value:
        # sum の初期値に b(Value)を渡すことで、b + w0*x0 + w1*x1 + ... のグラフができる
        act = sum((wi * xi for wi, xi in zip(self.w, x, strict=True)), self.b)
        if self.nonlin == "tanh":
            return act.tanh()
        if self.nonlin == "relu":
            return act.relu()
        if self.nonlin == "sigmoid":
            return act.sigmoid()
        return act

    def parameters(self) -> list[Value]:
        return [*self.w, self.b]


class Layer(Module):
    """n_out 個の Neuron を並べたもの。nn.Linear + 活性化に相当。"""

    def __init__(self, n_in: int, n_out: int, nonlin: Nonlin, rng: random.Random) -> None:
        self.n_in, self.n_out = n_in, n_out
        self.neurons = [Neuron(n_in, nonlin, rng) for _ in range(n_out)]

    def __call__(self, x: list[Value] | list[float]) -> list[Value]:
        return [n(x) for n in self.neurons]

    def parameters(self) -> list[Value]:
        return [p for n in self.neurons for p in n.parameters()]

    def weight_matrix(self) -> np.ndarray:
        """重みを (n_out, n_in) の行列として返す。PyTorch / MLX の nn.Linear.weight と同じ形。"""
        return np.array([[w.data for w in n.w] for n in self.neurons], dtype=np.float64)

    def bias_vector(self) -> np.ndarray:
        return np.array([n.b.data for n in self.neurons], dtype=np.float64)

    def grad_matrix(self) -> np.ndarray:
        """weight_matrix と同じ形で、各重みの grad を返す。"""
        return np.array([[w.grad for w in n.w] for n in self.neurons], dtype=np.float64)

    def grad_bias(self) -> np.ndarray:
        return np.array([n.b.grad for n in self.neurons], dtype=np.float64)


class MLP(Module):
    """多層パーセプトロン。最後の層は活性化なし(回帰・ロジット出力)。"""

    def __init__(
        self,
        n_in: int,
        layer_sizes: list[int],
        nonlin: Nonlin = "tanh",
        seed: int = 0,
    ) -> None:
        rng = random.Random(seed)
        dims = [n_in, *layer_sizes]
        last = len(layer_sizes) - 1
        self.layers = [
            Layer(dims[i], dims[i + 1], nonlin if i < last else None, rng)
            for i in range(len(layer_sizes))
        ]

    def __call__(self, x: list[Value] | list[float]) -> list[Value]:
        h: list[Value] | list[float] = x
        for layer in self.layers:
            h = layer(h)
        return h  # type: ignore[return-value]

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]

    def export_weights(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """各層の (W, b) を numpy で返す。PyTorch / MLX に同じ初期値を読み込むために使う。"""
        return [(layer.weight_matrix(), layer.bias_vector()) for layer in self.layers]

    def flat_grads(self) -> np.ndarray:
        """grad を「層ごとに W(行優先)→ b」の順で 1 次元に並べる。

        PyTorch / MLX の nn.Linear のパラメータ順と揃えるための順序。
        parameters() の順序(ニューロンごとに w..., b)とは違うことに注意。
        """
        return np.concatenate(
            [
                arr
                for layer in self.layers
                for arr in (layer.grad_matrix().ravel(), layer.grad_bias())
            ]
        )

    def flat_params(self) -> np.ndarray:
        """flat_grads と同じ順序でパラメータの値を 1 次元に並べる。"""
        return np.concatenate(
            [
                arr
                for layer in self.layers
                for arr in (layer.weight_matrix().ravel(), layer.bias_vector())
            ]
        )
