"""RoPE(Rotary Position Embedding、Su et al. 2021)の MLX 実装。

`torch_ref/rope.py` の忠実な移植。角度の定義・rotate_half の理屈はそちらの docstring を参照。
MLX の `mx.fast.rope` は使わない(CLAUDE.md §4 のブラックボックス禁止ルール)。
"""

from __future__ import annotations

import mlx.core as mx


def precompute_rope(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[mx.array, mx.array]:
    """位置ごとの cos / sin を事前計算する。戻り値はそれぞれ (max_seq_len, head_dim / 2)。"""
    if head_dim % 2 != 0:
        raise ValueError("head_dim は偶数である必要がある")
    inv_freq = 1.0 / (theta ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim))  # (hd/2,)
    positions = mx.arange(max_seq_len, dtype=mx.float32)  # (T,)
    angles = mx.outer(positions, inv_freq)  # (T, hd/2):angles[m, i] = m · θ_i
    return mx.cos(angles), mx.sin(angles)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array, start_pos: int = 0) -> mx.array:
    """x: (B, H, T, head_dim) を位置 start_pos.. で回転する。

    x = [x1 | x2](前半・後半)として、各組 (x1_i, x2_i) を角度 m·θ_i で回転:
        x1' = x1 cos − x2 sin
        x2' = x1 sin + x2 cos
    """
    seq_len = x.shape[-2]
    c = cos[start_pos : start_pos + seq_len].astype(x.dtype)  # (T, hd/2)
    s = sin[start_pos : start_pos + seq_len].astype(x.dtype)
    head_dim = x.shape[-1]
    x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2 :]
    return mx.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)
