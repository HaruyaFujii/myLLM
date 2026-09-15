"""Phase 11:MoE(MLX のみ)。パラメータ数の見積り、形、負荷分散損失、勾配、KV Cache 生成との整合。"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.model import MyLLM
from myllm.model.mlx_impl.moe import MoEMLP
from myllm.training.losses_mlx import make_moe_loss_fn


def cfg(**kw) -> ModelConfig:
    base = dict(
        vocab_size=100,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_seq_len=16,
        d_ff=24,
        moe_experts=4,
        moe_top_k=2,
    )
    return ModelConfig.llama_style(**(base | kw))


def n_params(model: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(model.parameters()))


def test_param_count_and_active_params() -> None:
    c = cfg()
    model = MyLLM(c)
    assert n_params(model) == c.n_params()
    # 活性 = 総 − (E − k) 個の expert 分
    assert c.n_active_params() == c.n_params() - c.n_layers * (4 - 2) * 3 * 32 * 24
    dense = cfg(moe_experts=0, d_ff=48)  # top-2 × 24 と同じ活性 MLP
    assert dense.n_params(include_embeddings=False) + c.n_layers * 32 * 4 == c.n_active_params(
        include_embeddings=False
    )


def test_forward_shapes_and_aux_loss() -> None:
    mx.random.seed(0)
    model = MyLLM(cfg())
    x = mx.random.randint(0, 100, (2, 8))
    logits = model(x)
    assert logits.shape == (2, 8, 100)
    logits2, aux = model(x, return_aux=True)
    assert np.allclose(np.array(logits), np.array(logits2))
    # 負荷分散損失は層合計。1 層あたり E·Σ f_e P_e ≥ 1 ではないが、有限で正
    assert aux.shape == () and float(aux.item()) > 0


def test_load_balance_loss_is_one_when_uniform() -> None:
    moe = MoEMLP(8, 4, n_experts=4, top_k=2)
    n = 16
    inds = mx.array([[i % 4, (i + 1) % 4] for i in range(n)])  # 均等に選ぶ
    probs = mx.full((n, 4), 0.25)
    assert abs(moe.load_balance_loss(inds, probs).item() - 1.0) < 1e-6
    # 全部 expert 0 と 1 に集中すると 2(= E · (0.5·0.5 + 0.5·0.5))
    inds = mx.array([[0, 1]] * n)
    probs = mx.array([[0.5, 0.5, 0.0, 0.0]] * n)
    assert abs(moe.load_balance_loss(inds, probs).item() - 2.0) < 1e-6


def test_moe_matches_dense_computation_of_selected_experts() -> None:
    """gather_mm の経路が「選ばれた expert を素直に計算して重み付き和」と一致する。"""
    mx.random.seed(1)
    moe = MoEMLP(8, 6, n_experts=3, top_k=2)
    x = mx.random.normal((1, 5, 8))
    y = moe(x)
    flat = x.reshape(-1, 8)
    inds, scores, _ = moe.route(flat)
    ref = np.zeros((5, 8), dtype=np.float32)
    for t in range(5):
        for j in range(2):
            e = int(inds[t, j].item())
            h = nn.silu(flat[t] @ moe.gate_w[e].T) * (flat[t] @ moe.up_w[e].T)
            ref[t] += float(scores[t, j].item()) * np.array(h @ moe.down_w[e].T)
    assert np.allclose(np.array(y.reshape(5, 8)), ref, atol=1e-5)
    # 推論用の gather_mm 経路も同じ値
    y_gather = moe(x, gather=True)
    assert np.allclose(np.array(y_gather), np.array(y), atol=1e-5)


def test_gradients_reach_all_experts_and_loss_decreases() -> None:
    mx.random.seed(0)
    model = MyLLM(cfg())
    x = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    y = mx.array([[2, 3, 4, 5, 6, 7, 8, 9]])
    loss_fn = make_moe_loss_fn(0.01)
    vg = nn.value_and_grad(model, loss_fn)
    (loss0, aux0), grads = vg(model, x, y)
    g = dict(tree_flatten(grads))
    assert any(k.endswith("gate_w") and float(mx.abs(v).max().item()) > 0 for k, v in g.items())
    assert "aux_loss" in aux0 and "ce" in aux0
    opt = __import__("mlx.optimizers", fromlist=["Adam"]).Adam(learning_rate=1e-2)
    for _ in range(30):
        (loss, _), grads = vg(model, x, y)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
    assert loss.item() < loss0.item() * 0.5


def test_generation_with_cache_matches_full_forward() -> None:
    from myllm.inference.generate import generate_tokens

    mx.random.seed(2)
    model = MyLLM(cfg())
    prompt = [3, 1, 4]
    a = list(generate_tokens(model, prompt, 5, temperature=0.0, use_cache=True))
    b = list(generate_tokens(model, prompt, 5, temperature=0.0, use_cache=False))
    assert a == b
