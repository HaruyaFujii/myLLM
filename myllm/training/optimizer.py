"""AdamW の自作(MLX 版、Phase 1 のスカラー版をテンソルの木に拡張)。

Phase 1 との違い:
  - パラメータは「入れ子の dict(木)」で来る。`tree_map` で葉ごとに同じ更新式を適用する
  - 重み減衰は 2 次元以上のパラメータ(行列)にだけ掛け、Norm の scale や bias(1 次元)には掛けない
  - 混合精度:モデルの重みが bf16 なら、optimizer の中に float32 の「マスター重み」を持ち、
    更新は float32 で計算してから bf16 に丸めてモデルへ戻す。bf16 のまま更新すると
    lr · m̂/√v̂ ≈ 1e-5 程度の小さな更新が丸めで消えて学習が止まる
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


class AdamW:
    def __init__(
        self,
        learning_rate: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        decay_min_ndim: int = 2,
        master_dtype: mx.Dtype = mx.float32,
    ) -> None:
        self.learning_rate = learning_rate
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.decay_min_ndim = decay_min_ndim
        self.master_dtype = master_dtype
        self.step = 0
        self.state: dict[str, Any] | None = None  # 葉ごとに {"m", "v", "master"}

    # ------------------------------------------------------------------

    def _init_leaf(self, p: mx.array) -> dict[str, mx.array]:
        master = p.astype(self.master_dtype)
        return {"m": mx.zeros_like(master), "v": mx.zeros_like(master), "master": master}

    def update(self, model, grads: dict) -> None:
        """model.parameters() と同じ木構造の grads で 1 ステップ更新し、model を書き換える。

        状態は「パラメータ名 → {m, v, master}」の平らな辞書で持つ。木のまま持つと、パラメータを
        持たないモジュール(Dropout など)の空辞書が保存・復元で消えて構造がずれるため。
        """
        flat_params = dict(tree_flatten(model.parameters()))
        flat_grads = dict(tree_flatten(grads))
        if self.state is None:
            self.state = {name: self._init_leaf(p) for name, p in flat_params.items()}
        self.step += 1
        t, lr, b1, b2 = self.step, self.learning_rate, self.beta1, self.beta2
        bias_c1, bias_c2 = 1.0 - b1**t, 1.0 - b2**t

        new_params: list[tuple[str, mx.array]] = []
        for name, p in flat_params.items():
            g = flat_grads[name].astype(self.master_dtype)
            s = self.state[name]
            master = s["master"]
            if self.weight_decay > 0.0 and p.ndim >= self.decay_min_ndim:
                master = master * (1.0 - lr * self.weight_decay)  # decoupled weight decay
            m = b1 * s["m"] + (1.0 - b1) * g
            v = b2 * s["v"] + (1.0 - b2) * g * g
            m_hat = m / bias_c1
            v_hat = v / bias_c2
            master = master - lr * m_hat / (mx.sqrt(v_hat) + self.eps)
            self.state[name] = {"m": m, "v": v, "master": master}
            new_params.append((name, master.astype(p.dtype)))
        model.update(tree_unflatten(new_params))

    # ------------------------------------------------------------------
    # checkpoint 用

    def state_dict(self) -> dict[str, Any]:
        """state を "名前.m" のような 1 段の辞書にして返す(safetensors にそのまま保存できる)。"""
        flat = {
            f"{name}.{k}": arr
            for name, leaf in (self.state or {}).items()
            for k, arr in leaf.items()
        }
        return {"step": self.step, "learning_rate": self.learning_rate, "state": flat}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.step = int(d["step"])
        self.learning_rate = float(d["learning_rate"])
        state: dict[str, dict[str, mx.array]] = {}
        for key, arr in d["state"].items():
            name, k = key.rsplit(".", 1)
            state.setdefault(name, {})[k] = arr
        self.state = state or None
