"""乱数 seed の一括固定。

Python 標準 `random`、NumPy、PyTorch、MLX の 4 系統をまとめて固定する。
再現できる実験にするため、学習・評価スクリプトの冒頭で必ず呼ぶ。
"""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    """乱数 seed を全フレームワークに設定する。

    torch と mlx は import が重いので関数内で読み込む。
    どちらかが未インストールでも、残りは固定される。
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        # CPU と MPS の両方の生成器に効く
        torch.manual_seed(seed)
    except ImportError:
        pass

    try:
        import mlx.core as mx

        mx.random.seed(seed)
    except ImportError:
        pass
