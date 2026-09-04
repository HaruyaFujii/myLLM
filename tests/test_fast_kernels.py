"""Phase 6:mx.fast(rms_norm / rope)と mx.compile が自作版と同じ結果を出す。"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.model import MyLLM
from myllm.model.mlx_impl.norm import RMSNorm
from myllm.model.mlx_impl.rope import apply_rope, precompute_rope
from myllm.training.losses_mlx import cross_entropy

TINY = dict(vocab_size=300, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_fast_rms_norm_matches_manual(dtype) -> None:
    mx.random.seed(0)
    x = (mx.random.normal((3, 7, 64)) * 3).astype(dtype)
    manual, fast = RMSNorm(64, fast=False), RMSNorm(64, fast=True)
    w = mx.random.normal((64,))
    manual.weight = w
    fast.weight = w
    a, b = manual(x), fast(x)
    mx.eval(a, b)
    tol = 1e-5 if dtype == mx.float32 else 2e-2
    np.testing.assert_allclose(
        np.array(b.astype(mx.float32)), np.array(a.astype(mx.float32)), atol=tol, rtol=tol
    )


@pytest.mark.parametrize("offset", [0, 5])
def test_fast_rope_matches_manual(offset: int) -> None:
    mx.random.seed(1)
    hd = 16
    x = mx.random.normal((2, 4, 10, hd))
    cos, sin = precompute_rope(hd, 64, 10000.0)
    manual = apply_rope(x, cos, sin, offset)
    fast = mx.fast.rope(x, hd, traditional=False, base=10000.0, scale=1.0, offset=offset)
    mx.eval(manual, fast)
    np.testing.assert_allclose(np.array(fast), np.array(manual), atol=1e-5, rtol=1e-5)


def test_fast_kernels_model_matches_manual_model() -> None:
    mx.random.seed(2)
    slow = MyLLM(ModelConfig.llama_style(**TINY))
    fast = MyLLM(ModelConfig.llama_style(**TINY, fast_kernels=True, fast_attention=True))
    fast.update(slow.parameters())
    ids = mx.random.randint(0, 300, (2, 20))
    a, b = slow(ids), fast(ids)
    mx.eval(a, b)
    np.testing.assert_allclose(np.array(b), np.array(a), atol=1e-4, rtol=1e-4)


def test_compiled_loss_and_grad_tracks_parameter_updates() -> None:
    """compile 後もパラメータの更新が反映される(inputs=model.state の効果)。"""
    mx.random.seed(3)
    model = MyLLM(ModelConfig.llama_style(**TINY))
    raw = nn.value_and_grad(model, lambda m, x, y: cross_entropy(m(x), y))

    def fwd_bwd(x, y):
        return raw(model, x, y)

    state = [model.state]
    compiled = mx.compile(fwd_bwd, inputs=state, outputs=state)
    x = mx.random.randint(0, 300, (2, 16))
    y = mx.random.randint(0, 300, (2, 16))
    l0, g0 = compiled(x, y)
    l0_ref, _ = raw(model, x, y)
    mx.eval(l0, g0, l0_ref)
    assert abs(l0.item() - l0_ref.item()) < 1e-4
    # パラメータを大きく動かす → compiled も新しい値で計算していること
    from mlx.utils import tree_map

    model.update(tree_map(lambda p: p * 0.0 + 0.01, model.parameters()))
    l1, _ = compiled(x, y)
    l1_ref, _ = raw(model, x, y)
    mx.eval(l1, l1_ref)
    assert abs(l1.item() - l1_ref.item()) < 1e-4
    assert abs(l1.item() - l0.item()) > 1e-3  # 実際に変わっている
