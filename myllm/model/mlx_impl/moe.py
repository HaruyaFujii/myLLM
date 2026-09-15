"""Mixture of Experts の MLP(Phase 11 の MyArchitecture)。

Transformer ブロックの MLP を E 個の小さな SwiGLU(expert)に分け、ルータが選んだ上位 k 個だけを計算する
(Switch Transformer: Fedus et al. 2021、Mixtral、DeepSeekMoE)。

    router:  p = softmax(W_r x)              (E 個の確率)
    select:  top-k の expert とその確率(k 個の中で再正規化)
    output:  y = Σ_{e ∈ topk} p_e · SwiGLU_e(x)

**総パラメータは E 倍近く増えるが、1 トークンあたりの計算は k 個分**(活性パラメータ)。
「同じ計算量で大きなモデル」を作る仕掛け。

実装の要点(MLX):
  - expert の重みを (E, out, in) に積み、`mx.gather_mm(x, W^T, rhs_indices=inds)` で
    トークンごとに選ばれた expert の行列だけを掛ける(mlx-lm の SwitchGLU と同じ作法)。
    E 個すべてを計算してマスクする実装より k/E 倍の計算で済む。
  - 負荷分散損失(Switch §2.2):L_aux = E · Σ_e f_e · P_e。
    f_e = expert e に振られたトークンの割合、P_e = ルータ確率の平均。均等なら最小値 1。
    これがないと少数の expert に集中し、残りが学習されない(rich get richer)。
    loss は `return_aux=True` で返し、学習ループが係数を掛けて cross-entropy に足す(`training/losses_mlx.moe_loss_fn`)。
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

INIT_STD = 0.02


class MoEMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_experts: int, top_k: int) -> None:
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError(f"top_k={top_k} は 1..n_experts={n_experts}")
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        # nn.Linear と同じ (out, in) の並びを expert 軸で積む
        self.gate_w = mx.random.normal((n_experts, d_ff, d_model), scale=INIT_STD)
        self.up_w = mx.random.normal((n_experts, d_ff, d_model), scale=INIT_STD)
        self.down_w = mx.random.normal((n_experts, d_model, d_ff), scale=INIT_STD)

    def route(self, flat: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """(N, D) → (top-k の index (N, k), 再正規化した重み (N, k), ルータ確率 (N, E))。"""
        probs = mx.softmax(self.router(flat).astype(mx.float32), axis=-1)
        inds = mx.stop_gradient(
            mx.argpartition(-probs, kth=self.top_k - 1, axis=-1)[:, : self.top_k]
        )
        scores = mx.take_along_axis(probs, inds, axis=-1)
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        return inds, scores, probs

    def load_balance_loss(self, inds: mx.array, probs: mx.array) -> mx.array:
        """E · Σ_e f_e P_e(Switch Transformer)。top-k では「選ばれた回数 / (N·k)」を f_e とする。"""
        onehot = (inds[..., None] == mx.arange(self.n_experts)).astype(mx.float32)  # (N, k, E)
        f = mx.mean(mx.sum(onehot, axis=1), axis=0) / self.top_k  # (E,)
        p = mx.mean(probs, axis=0)  # (E,)
        return self.n_experts * mx.sum(f * p)

    def __call__(self, x: mx.array, return_aux: bool = False):
        batch, seq_len, d_model = x.shape
        flat = x.reshape(-1, d_model)
        inds, scores, probs = self.route(flat)
        # gather_mm:x (N, 1, 1, D) × W^T[inds] (N, k, D, d_ff) → (N, k, 1, d_ff)
        xe = mx.expand_dims(flat, (-2, -3))
        gate = mx.gather_mm(xe, self.gate_w.swapaxes(-1, -2), rhs_indices=inds)
        up = mx.gather_mm(xe, self.up_w.swapaxes(-1, -2), rhs_indices=inds)
        hidden = nn.silu(gate) * up
        out = mx.gather_mm(hidden, self.down_w.swapaxes(-1, -2), rhs_indices=inds).squeeze(
            -2
        )  # (N, k, D)
        y = mx.sum(out * scores[..., None].astype(out.dtype), axis=1).reshape(
            batch, seq_len, d_model
        )
        if return_aux:
            return y, self.load_balance_loss(inds, probs)
        return y
