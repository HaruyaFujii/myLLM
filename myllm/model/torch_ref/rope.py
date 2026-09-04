"""RoPE(Rotary Position Embedding、Su et al. 2021)の学習用実装。

位置 m のクエリと位置 n のキーの内積が、絶対位置ではなく **相対位置 m − n だけ** に依存するように、
Q と K の各次元ペアを位置に比例した角度で回転させる。

  head_dim を 2 個ずつの組に分け、i 番目の組を角度 θ_i · m で回転する
  θ_i = theta^(−2i / head_dim)   … 組ごとに周波数が違う(低次元は速く、高次元はゆっくり回る)

回転行列の性質 R(mθ)ᵀ R(nθ) = R((n−m)θ) により、内積 (R_m q)·(R_n k) = q·R_{n−m} k となる。
学習位置埋め込み(GPT-2)は「見たことのない位置」を扱えないが、RoPE は相対位置なので外挿の余地がある。

実装は Llama 方式(rotate_half):ベクトルを前半・後半に分けてペアにする。MLX の `mx.fast.rope`
(traditional=False)と同じ並びなので、Phase 5 のパリティで困らない。
"""

from __future__ import annotations

import torch


def precompute_rope(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """位置ごとの cos / sin を事前計算する。戻り値はそれぞれ (max_seq_len, head_dim / 2)。"""
    if head_dim % 2 != 0:
        raise ValueError("head_dim は偶数である必要がある")
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )  # (hd/2,)
    positions = torch.arange(max_seq_len, dtype=torch.float32)  # (T,)
    angles = torch.outer(positions, inv_freq)  # (T, hd/2):angles[m, i] = m · θ_i
    return angles.cos(), angles.sin()


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int = 0
) -> torch.Tensor:
    """x: (B, H, T, head_dim) を位置 start_pos.. で回転する。

    x = [x1 | x2](前半・後半)として、各組 (x1_i, x2_i) を角度 m·θ_i で回転:
        x1' = x1 cos − x2 sin
        x2' = x1 sin + x2 cos
    """
    seq_len = x.shape[-2]
    c = cos[start_pos : start_pos + seq_len].to(x.dtype)  # (T, hd/2)
    s = sin[start_pos : start_pos + seq_len].to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
