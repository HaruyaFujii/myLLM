"""Self-Attention の MLX 実装(単頭 → 多頭 → causal → GQA)+ KV Cache + 高速カーネル。

`torch_ref/attention.py` の移植に、Phase 5 で次を足した:
  - KV Cache:生成時に過去の K・V を再計算しない(`myllm/inference/kv_cache.py`)
  - fast_attention:`mx.fast.scaled_dot_product_attention`(Metal の融合カーネル)。
    自作版と数値一致することを tests/test_kv_cache.py で確認した上で使う(CLAUDE.md §4)。
softmax は `mx.softmax` を使う(cross-entropy などと違い、ここでは自作を要求されていない)。
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from myllm.inference.kv_cache import KVCache
from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.rope import apply_rope, precompute_rope


def causal_mask(q_len: int, k_len: int | None = None) -> mx.array:
    """(q_len, k_len) の加算マスク。見てよい位置 0、見てはいけない位置 -inf。

    KV Cache 使用時は k_len > q_len になる(過去 k_len − q_len トークンはすべて見てよい)。
    クエリ i(全体では位置 offset + i)はキー j ≤ offset + i を見る。
    """
    k_len = q_len if k_len is None else k_len
    offset = k_len - q_len
    qi = mx.arange(q_len)[:, None] + offset
    kj = mx.arange(k_len)[None, :]
    return mx.where(kj <= qi, 0.0, float("-inf"))


def single_head_attention(
    q: mx.array, k: mx.array, v: mx.array, causal: bool = True
) -> tuple[mx.array, mx.array]:
    """最小構成。q, k, v: (T, d_k)。戻り値は (出力 (T, d_v), attention 重み (T, T))。"""
    scores = (q @ k.T) / math.sqrt(q.shape[-1])
    if causal:
        scores = scores + causal_mask(q.shape[-2], k.shape[-2])
    weights = mx.softmax(scores, axis=-1)
    return weights @ v, weights


def scaled_dot_product_attention(
    q: mx.array, k: mx.array, v: mx.array, causal: bool = True
) -> tuple[mx.array, mx.array]:
    """多頭 + GQA 対応(自作版)。q: (B, H, Tq, hd)、k, v: (B, H_kv, Tk, hd)。

    H_kv < H のときは各 KV ヘッドを H / H_kv 個の Q ヘッドで共有する(`mx.repeat`。
    PyTorch の `repeat_interleave(dim=1)` と同じ並び)。戻り値は (出力 (B, H, Tq, hd), 重み (B, H, Tq, Tk))。
    """
    n_heads, n_kv = q.shape[1], k.shape[1]
    if n_kv != n_heads:
        rep = n_heads // n_kv
        k = mx.repeat(k, rep, axis=1)
        v = mx.repeat(v, rep, axis=1)
    scores = (q @ k.swapaxes(-2, -1)) / math.sqrt(q.shape[-1])
    if causal:
        scores = scores + causal_mask(q.shape[-2], k.shape[-2]).astype(scores.dtype)
    weights = mx.softmax(scores.astype(mx.float32), axis=-1).astype(q.dtype)
    return weights @ v, weights


def fast_attention(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
    """Metal の融合カーネル版。GQA(k のヘッド数 < q)をそのまま受け付ける。重みは返さない。"""
    mask = causal_mask(q.shape[-2], k.shape[-2]).astype(q.dtype)
    return mx.fast.scaled_dot_product_attention(
        q, k, v, scale=1.0 / math.sqrt(q.shape[-1]), mask=mask
    )


class CausalSelfAttention(nn.Module):
    """Transformer ブロック内の自己注意。入力 x (B, T, d) → 出力 (B, T, d)。"""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.n_kv_heads is not None
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.fast = config.fast_attention
        self.fast_rope = config.fast_kernels
        self.rope_theta = config.rope_theta
        d, kv_dim = config.d_model, config.n_kv_heads * config.head_dim
        self.wq = nn.Linear(d, d, bias=config.bias)
        self.wk = nn.Linear(d, kv_dim, bias=config.bias)
        self.wv = nn.Linear(d, kv_dim, bias=config.bias)
        self.wo = nn.Linear(d, d, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
        self.use_rope = config.pos_encoding == "rope"
        if self.use_rope:
            cos, sin = precompute_rope(config.head_dim, config.max_seq_len, config.rope_theta)
            # 学習パラメータではないので名前をアンダースコアで始めて tree_flatten から除外する
            self._rope_cos = cos
            self._rope_sin = sin

    def __call__(
        self,
        x: mx.array,
        cache: KVCache | None = None,
        return_weights: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        batch, seq_len, _ = x.shape
        start_pos = cache.offset if cache is not None else 0
        # (B, T, d) → (B, T, H, hd) → (B, H, T, hd)
        q = self.wq(x).reshape(batch, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.wk(x).reshape(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.wv(x).reshape(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if self.use_rope:
            # 位置はキャッシュ済みトークン数から始まる(RoPE は絶対位置で回してから内積で相対化される)
            if self.fast_rope:
                # 融合カーネル。traditional=False が自作の rotate_half 方式と同じ並び
                q = mx.fast.rope(
                    q,
                    self.head_dim,
                    traditional=False,
                    base=self.rope_theta,
                    scale=1.0,
                    offset=start_pos,
                )
                k = mx.fast.rope(
                    k,
                    self.head_dim,
                    traditional=False,
                    base=self.rope_theta,
                    scale=1.0,
                    offset=start_pos,
                )
            else:
                q = apply_rope(q, self._rope_cos, self._rope_sin, start_pos)
                k = apply_rope(k, self._rope_cos, self._rope_sin, start_pos)
        if cache is not None:
            k, v = cache.update(k, v)  # 過去の K・V に新しい分を追記し、全体を使う
        if self.fast and not return_weights:
            out, weights = fast_attention(q, k, v), None
        else:
            out, weights = scaled_dot_product_attention(q, k, v, causal=True)
        out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)
        out = self.dropout(self.wo(out))
        return (out, weights) if return_weights else out
