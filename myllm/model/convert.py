"""PyTorch 参照実装と MLX 主実装の間でパラメータを受け渡す。

両実装は同じ属性名を使うので、PyTorch の `named_parameters()` の名前(例 `blocks.0.attn.wq.weight`)が
そのまま MLX の `tree_flatten(model.parameters())` の名前になる。numpy 経由でコピーするだけ。
`tests/test_parity.py` がこれを使って両実装の logits が一致することを確認する。
保存形式は safetensors(フレームワーク中立)。
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from mlx.utils import tree_flatten


def torch_params_to_numpy(model: torch.nn.Module) -> dict[str, np.ndarray]:
    """名前 → numpy(float32)。tie された重みは 1 回だけ現れる。"""
    return {name: p.detach().cpu().float().numpy() for name, p in model.named_parameters()}


def mlx_params_to_numpy(model) -> dict[str, np.ndarray]:
    return {name: np.array(p, dtype=np.float32) for name, p in tree_flatten(model.parameters())}


def load_numpy_into_mlx(model, arrays: dict[str, np.ndarray]) -> None:
    """名前が完全に一致することを確認してから MLX モデルに読み込む。"""
    mlx_names = {name for name, _ in tree_flatten(model.parameters())}
    missing = mlx_names - arrays.keys()
    extra = arrays.keys() - mlx_names
    if missing or extra:
        raise KeyError(
            f"パラメータ名が一致しない。MLX にだけある: {sorted(missing)}、入力にだけある: {sorted(extra)}"
        )
    for name, arr in arrays.items():
        expected = dict(tree_flatten(model.parameters()))[name].shape
        if tuple(arr.shape) != tuple(expected):
            raise ValueError(f"{name} の形が違う: torch {arr.shape} vs mlx {expected}")
    model.load_weights([(name, mx.array(arr)) for name, arr in arrays.items()], strict=True)
    mx.eval(model.parameters())


def load_numpy_into_torch(model: torch.nn.Module, arrays: dict[str, np.ndarray]) -> None:
    state = {name: torch.from_numpy(arr.copy()) for name, arr in arrays.items()}
    # tie 時、state_dict には lm_head.weight も要求されるので補う
    if "lm_head.weight" not in state and "tok_emb.weight" in state:
        state["lm_head.weight"] = state["tok_emb.weight"]
    model.load_state_dict(state, strict=True)


def torch_to_mlx(torch_model: torch.nn.Module, mlx_model) -> None:
    load_numpy_into_mlx(mlx_model, torch_params_to_numpy(torch_model))


def save_safetensors(arrays: dict[str, np.ndarray], path: Path) -> None:
    from safetensors.numpy import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: np.ascontiguousarray(v) for k, v in arrays.items()}, str(path))


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    from safetensors.numpy import load_file

    return load_file(str(path))
