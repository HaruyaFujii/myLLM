"""Phase 1:自作スカラー autograd の正しさ。

- 合成関数の値と勾配が PyTorch(float64)と一致する
- 同じノードを複数回使ったとき勾配が正しく累積する
- 有限差分と一致する(autograd に依存しない独立の検証)
- MLP のパラメータ数、Adam / AdamW の更新が PyTorch と一致する
- XOR が学習できる
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from myllm.autograd.loss import binary_cross_entropy, mse
from myllm.autograd.nn import MLP
from myllm.autograd.optim import Adam, AdamW
from myllm.autograd.value import Value


def _expr_value(a: Value, b: Value, c: Value) -> Value:
    """テスト用の合成関数。+ * / ** exp log tanh relu sigmoid をすべて通す。"""
    d = (a * b + c).tanh() * a.exp() / (b**2 + 1.0)
    e = d - a.log() * 0.5 + (c * 2.0).relu() + (b - a).sigmoid()
    return e * e + 3.0 / e


def _expr_torch(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    d = torch.tanh(a * b + c) * torch.exp(a) / (b**2 + 1.0)
    e = d - torch.log(a) * 0.5 + torch.relu(c * 2.0) + torch.sigmoid(b - a)
    return e * e + 3.0 / e


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_value_and_grad_match_torch(seed: int) -> None:
    rng = np.random.default_rng(seed)
    a0, b0, c0 = rng.uniform(0.5, 2.0, size=3)  # log(a) のため a > 0

    a, b, c = Value(a0), Value(b0), Value(c0)
    out = _expr_value(a, b, c)
    out.backward()

    at, bt, ct = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (a0, b0, c0))
    out_t = _expr_torch(at, bt, ct)
    out_t.backward()

    assert out.data == pytest.approx(out_t.item(), rel=1e-12)
    for mine, ref in ((a, at), (b, bt), (c, ct)):
        assert mine.grad == pytest.approx(ref.grad.item(), rel=1e-9, abs=1e-12)


def test_grad_accumulates_when_node_reused() -> None:
    x = Value(3.0)
    y = x * x + x  # dy/dx = 2x + 1 = 7
    y.backward()
    assert y.data == 12.0
    assert x.grad == pytest.approx(7.0)


def test_backward_twice_accumulates_without_zero_grad() -> None:
    # PyTorch と同じく、zero_grad しなければ grad は足し上がる
    x = Value(2.0)
    (x * 3.0).backward()
    (x * 3.0).backward()
    assert x.grad == pytest.approx(6.0)


def test_finite_difference_on_mlp() -> None:
    """autograd の勾配と中心差分 (f(p+h) − f(p−h)) / 2h を比較。float64 なので 1e-6 以下で一致する。"""
    model = MLP(2, [4, 3, 1], nonlin="tanh", seed=0)
    xs = [[0.3, -1.2], [1.5, 0.7], [-0.8, 0.1]]
    ys = [0.5, -0.2, 1.1]

    def loss_value() -> float:
        return mse([model(x)[0] for x in xs], ys).data

    loss = mse([model(x)[0] for x in xs], ys)
    model.zero_grad()
    loss.backward()

    h = 1e-6
    for p in model.parameters()[::5]:  # 5 個おきに抜き取って検証
        orig = p.data
        p.data = orig + h
        f_plus = loss_value()
        p.data = orig - h
        f_minus = loss_value()
        p.data = orig
        numeric = (f_plus - f_minus) / (2 * h)
        assert p.grad == pytest.approx(numeric, rel=1e-5, abs=1e-8)


def test_mlp_param_count_and_shapes() -> None:
    model = MLP(2, [16, 16, 1])
    # 2*16+16 + 16*16+16 + 16*1+1 = 48 + 272 + 17
    assert len(model.parameters()) == 337
    shapes = [(w.shape, b.shape) for w, b in model.export_weights()]
    assert shapes == [((16, 2), (16,)), ((16, 16), (16,)), ((1, 16), (1,))]
    assert len(model([0.0, 0.0])) == 1


@pytest.mark.parametrize("decoupled", [False, True])
def test_adam_matches_torch(decoupled: bool) -> None:
    """f(p) = Σ (p_i − target_i)² を 25 ステップ最適化し、PyTorch の Adam / AdamW と一致することを見る。"""
    init = [1.5, -0.7, 2.2]
    target = [0.0, 1.0, -1.0]
    lr, wd = 0.1, 0.05

    params = [Value(v) for v in init]
    opt = (AdamW if decoupled else Adam)(params, lr=lr, weight_decay=wd)

    params_t = torch.tensor(init, dtype=torch.float64, requires_grad=True)
    target_t = torch.tensor(target, dtype=torch.float64)
    opt_t = (torch.optim.AdamW if decoupled else torch.optim.Adam)(
        [params_t], lr=lr, weight_decay=wd
    )

    for _ in range(25):
        loss = sum(((p - t) ** 2 for p, t in zip(params, target, strict=True)), Value(0.0))
        opt.zero_grad()
        loss.backward()
        opt.step()

        opt_t.zero_grad()
        loss_t = torch.sum((params_t - target_t) ** 2)
        loss_t.backward()
        opt_t.step()

    for p, ref in zip(params, params_t.detach().tolist(), strict=True):
        assert p.data == pytest.approx(ref, rel=1e-9, abs=1e-10)


def test_bce_matches_torch() -> None:
    probs = [0.1, 0.7, 0.95]
    targets = [0.0, 1.0, 1.0]
    mine = binary_cross_entropy([Value(p) for p in probs], targets, eps=0.0)
    ref = torch.nn.functional.binary_cross_entropy(
        torch.tensor(probs, dtype=torch.float64), torch.tensor(targets, dtype=torch.float64)
    )
    assert mine.data == pytest.approx(ref.item(), rel=1e-10)


def test_xor_is_learnable() -> None:
    inputs = [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
    targets = [0.0, 1.0, 1.0, 0.0]
    model = MLP(2, [8, 1], nonlin="tanh", seed=0)
    opt = Adam(model.parameters(), lr=0.05)
    for _ in range(300):
        loss = binary_cross_entropy([model(x)[0].sigmoid() for x in inputs], targets)
        model.zero_grad()
        loss.backward()
        opt.step()
    assert loss.data < 0.05
    preds = [int(model(x)[0].sigmoid().data > 0.5) for x in inputs]
    assert preds == [0, 1, 1, 0]
