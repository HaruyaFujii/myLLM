"""Phase 5:MLX 版 cross_entropy、自作 AdamW、LR スケジュールの正しさ。"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as moptim
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from mlx.utils import tree_flatten

from myllm.training.losses_mlx import cross_entropy, log_softmax
from myllm.training.optimizer import AdamW
from myllm.training.schedule import LRSchedule


def test_cross_entropy_matches_torch() -> None:
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((6, 40)).astype(np.float32) * 3
    targets = rng.integers(0, 40, size=6)
    mine = cross_entropy(mx.array(logits), mx.array(targets)).item()
    ref = F.cross_entropy(torch.tensor(logits), torch.tensor(targets)).item()
    assert mine == pytest.approx(ref, rel=1e-5)
    lp = np.array(log_softmax(mx.array(logits)))
    np.testing.assert_allclose(lp, F.log_softmax(torch.tensor(logits), -1).numpy(), atol=1e-5)


def test_cross_entropy_ignore_index_and_bf16() -> None:
    logits = mx.zeros((4, 10))
    targets = mx.array([1, 2, -1, -1])
    # 有効な 2 要素は一様分布なので ln 10
    assert cross_entropy(logits, targets).item() == pytest.approx(math.log(10), rel=1e-5)
    # bf16 の logits でも float32 で計算される
    assert cross_entropy(logits.astype(mx.bfloat16), targets).item() == pytest.approx(
        math.log(10), rel=1e-3
    )


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.norm = nn.RMSNorm(8)
        self.fc2 = nn.Linear(8, 3)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(self.norm(nn.gelu(self.fc1(x))))


def _loss(model: nn.Module, x: mx.array, y: mx.array) -> mx.array:
    return cross_entropy(model(x), y)


def test_adamw_matches_mlx_reference_when_decaying_everything() -> None:
    """decay を全パラメータに掛ける設定なら、MLX 公式 AdamW(bias 補正あり)と一致する。"""
    mx.random.seed(0)
    x = mx.random.normal((16, 4))
    y = mx.random.randint(0, 3, (16,))
    a, b = TinyNet(), TinyNet()
    b.update(a.parameters())  # 同じ初期値
    mine = AdamW(
        learning_rate=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05, decay_min_ndim=0
    )
    ref = moptim.AdamW(
        learning_rate=1e-2, betas=[0.9, 0.999], eps=1e-8, weight_decay=0.05, bias_correction=True
    )
    lg = nn.value_and_grad(a, _loss)
    lg_ref = nn.value_and_grad(b, _loss)
    for _ in range(10):
        _, g = lg(a, x, y)
        mine.update(a, g)
        _, g_ref = lg_ref(b, x, y)
        ref.update(b, g_ref)
        mx.eval(a.parameters(), b.parameters())
    for (n1, p1), (n2, p2) in zip(
        tree_flatten(a.parameters()), tree_flatten(b.parameters()), strict=True
    ):
        assert n1 == n2
        np.testing.assert_allclose(np.array(p1), np.array(p2), atol=1e-6, err_msg=n1)


def test_adamw_skips_decay_on_1d_params() -> None:
    mx.random.seed(0)
    model = TinyNet()
    before = dict(tree_flatten(model.parameters()))
    opt = AdamW(
        learning_rate=0.0, weight_decay=0.5
    )  # lr = 0 → decay も 0 になる(decoupled: lr × wd)
    zero_grads = (
        mx.utils.tree_map(mx.zeros_like, model.parameters()) if hasattr(mx, "utils") else None
    )
    from mlx.utils import tree_map

    zero_grads = tree_map(mx.zeros_like, model.parameters())
    opt.update(model, zero_grads)
    after = dict(tree_flatten(model.parameters()))
    for n in before:
        np.testing.assert_array_equal(np.array(before[n]), np.array(after[n]))


def test_adamw_bf16_params_keep_fp32_master() -> None:
    """bf16 の重みでも、小さな更新が丸めで消えずに積み上がる(マスター重みは float32)。"""
    mx.random.seed(0)
    model = TinyNet()
    model.set_dtype(mx.bfloat16)
    opt = AdamW(learning_rate=1e-6, weight_decay=0.0)
    x = mx.random.normal((16, 4)).astype(mx.bfloat16)
    y = mx.random.randint(0, 3, (16,))
    lg = nn.value_and_grad(model, _loss)
    w0 = np.array(model.fc1.weight.astype(mx.float32))
    for _ in range(20):
        _, g = lg(model, x, y)
        opt.update(model, g)
    master = np.array(opt.state["fc1.weight"]["master"])
    assert opt.state["fc1.weight"]["master"].dtype == mx.float32
    assert model.fc1.weight.dtype == mx.bfloat16
    assert not np.allclose(master, w0)  # マスターは 1e-6 × 20 步ぶん動いている
    # bf16 の表現に丸めると多くの要素は変わらない(=bf16 のまま更新していたら学習が止まる状況)
    assert np.mean(np.array(model.fc1.weight.astype(mx.float32)) == w0) > 0.5


def test_adamw_state_dict_roundtrip() -> None:
    mx.random.seed(0)
    model = TinyNet()
    opt = AdamW(learning_rate=1e-3)
    from mlx.utils import tree_map

    opt.update(model, tree_map(lambda p: mx.ones_like(p) * 0.1, model.parameters()))
    sd = opt.state_dict()
    opt2 = AdamW(learning_rate=1e-3)
    opt2.load_state_dict(sd)
    assert opt2.step == 1
    assert opt.state.keys() == opt2.state.keys()
    for name in opt.state:
        for k in ("m", "v", "master"):
            np.testing.assert_array_equal(
                np.array(opt.state[name][k]), np.array(opt2.state[name][k])
            )


def test_lr_schedule_shape() -> None:
    sched = LRSchedule(peak_lr=1e-3, warmup_steps=100, total_steps=1000, min_lr_ratio=0.1)
    assert sched(0) == pytest.approx(1e-5)
    assert sched(99) == pytest.approx(1e-3)
    assert sched(100) == pytest.approx(1e-3)
    assert sched(550) == pytest.approx(0.5 * (1e-3 + 1e-4), rel=1e-6)  # cos の中点
    assert sched(1000) == pytest.approx(1e-4)
    assert sched(5000) == pytest.approx(1e-4)  # 超過しても min_lr で止まる
    lin = LRSchedule(1e-3, 0, 100, 0.0, kind="linear")
    assert lin(50) == pytest.approx(5e-4)
    const = LRSchedule(1e-3, 10, 100, kind="constant")
    assert const(50) == 1e-3
