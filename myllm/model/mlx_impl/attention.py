"""Self-Attention の MLX 実装(単頭 → 多頭 → causal → GQA)。

`torch_ref/attention.py` の忠実な移植。Attention・GQA の理屈はそちらの docstring を参照。
CLAUDE.md §4 のブラックボックス禁止ルールにより `mx.fast.scaled_dot_product_attention` は使わない。
softmax は `mx.softmax` を使う(cross-entropy などと違い、ここでは自作を要求されていない)。
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.rope import apply_rope, precompute_rope


def causal_mask(seq_len: int) -> mx.array:
    """(T, T) の加算マスク。見てはいけない位置(j > i)を -inf、見てよい位置(j ≤ i)を 0 にする。"""
    idx = mx.arange(seq_len)
    allowed = idx[:, None] >= idx[None, :]  # True = 見てよい(j <= i)
    return mx.where(allowed, 0.0, float("-inf"))


def single_head_attention(
    q: mx.array, k: mx.array, v: mx.array, causal: bool = True
) -> tuple[mx.array, mx.array]:
    """最小構成。q, k, v: (T, d_k)。戻り値は (出力 (T, d_v), attention 重み (T, T))。"""
    scores = (q @ k.T) / math.sqrt(q.shape[-1])  # (T, T)
    if causal:
        scores = scores + causal_mask(q.shape[-2])
    weights = mx.softmax(scores, axis=-1)
    return weights @ v, weights


def scaled_dot_product_attention(
    q: mx.array, k: mx.array, v: mx.array, causal: bool = True
) -> tuple[mx.array, mx.array]:
    """多頭 + GQA 対応。q: (B, H, T, hd)、k, v: (B, H_kv, T, hd)。

    H_kv < H のときは、各 KV ヘッドを H / H_kv 個の Q ヘッドで共有する(`mx.repeat` で複製。
    PyTorch の `repeat_interleave(dim=1)` と同じ並びになる。`mx.tile` ではない)。
    戻り値は (出力 (B, H, T, hd), 重み (B, H, T, T))。
    """
    n_heads, n_kv = q.shape[1], k.shape[1]
    if n_kv != n_heads:
        rep = n_heads // n_kv
        k = mx.repeat(k, rep, axis=1)
        v = mx.repeat(v, rep, axis=1)
    scores = (q @ k.swapaxes(-2, -1)) / math.sqrt(q.shape[-1])  # (B, H, T, T)
    if causal:
        scores = scores + causal_mask(q.shape[-2])
    weights = mx.softmax(scores, axis=-1)
    return weights @ v, weights


class CausalSelfAttention(nn.Module):
    """Transformer ブロック内の自己注意。入力 x (B, T, d) → 出力 (B, T, d)。

    手順:x を Q, K, V に線形写像 → ヘッドに分割 → (RoPE) → attention → ヘッドを結合 → 出力写像。
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.n_kv_heads is not None
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        d, kv_dim = config.d_model, config.n_kv_heads * config.head_dim
        self.wq = nn.Linear(d, d, bias=config.bias)
        self.wk = nn.Linear(d, kv_dim, bias=config.bias)
        self.wv = nn.Linear(d, kv_dim, bias=config.bias)
        self.wo = nn.Linear(d, d, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
        self.use_rope = config.pos_encoding == "rope"
        if self.use_rope:
            cos, sin = precompute_rope(config.head_dim, config.max_seq_len, config.rope_theta)
            # 学習パラメータではないので、名前をアンダースコアで始めて tree_flatten から除外する
            # (PyTorch 版の register_buffer(persistent=False) に相当)
            self._rope_cos = cos
            self._rope_sin = sin

    def __call__(
        self, x: mx.array, return_weights: bool = False
    ) -> mx.array | tuple[mx.array, mx.array]:
        batch, seq_len, _ = x.shape
        # (B, T, d) → (B, T, H, hd) → (B, H, T, hd)
        q = self.wq(x).reshape(batch, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.wk(x).reshape(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.wv(x).reshape(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if self.use_rope:
            q = apply_rope(q, self._rope_cos, self._rope_sin)
            k = apply_rope(k, self._rope_cos, self._rope_sin)
        out, weights = scaled_dot_product_attention(q, k, v, causal=True)
        out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)  # ヘッドを結合して (B, T, d)
        out = self.dropout(self.wo(out))
        return (out, weights) if return_weights else out
