"""Self-Attention の学習用実装(単頭 → 多頭 → causal → GQA)。

Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V

  Q(query):「自分は何を探しているか」   K(key):「自分は何を持っているか」
  V(value):「渡す中身」
  Q Kᵀ の各要素は「トークン i がトークン j をどれだけ参照するか」のスコア。
  √d_k で割るのは、次元が増えると内積の分散が d_k に比例して大きくなり softmax が飽和するのを防ぐため。

causal(因果)マスク:言語モデルは「次のトークン」を予測するので、位置 i は i より後ろを見てはいけない。
  未来のスコアを −∞ にして softmax で確率 0 にする。

GQA(Grouped-Query Attention):K・V のヘッド数を Q より少なくし、複数の Q ヘッドで K・V を共有する。
  パラメータと KV Cache(Phase 5)が減る。n_kv_heads = n_heads なら通常の MHA、= 1 なら MQA。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from myllm.model.config import ModelConfig
from myllm.model.torch_ref.rope import apply_rope, precompute_rope
from myllm.training.losses import softmax


def causal_mask(seq_len: int, device: torch.device | None = None) -> torch.Tensor:
    """(T, T) の bool マスク。True = 見てよい(j ≤ i)。"""
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


def single_head_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """最小構成。q, k, v: (T, d_k)。戻り値は (出力 (T, d_v), attention 重み (T, T))。"""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  # (T, T)
    if causal:
        scores = scores.masked_fill(~causal_mask(q.shape[-2], q.device), float("-inf"))
    weights = softmax(scores, dim=-1)
    return weights @ v, weights


def scaled_dot_product_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """多頭 + GQA 対応。q: (B, H, T, hd)、k, v: (B, H_kv, T, hd)。

    H_kv < H のときは、各 KV ヘッドを H / H_kv 個の Q ヘッドで共有する(repeat_interleave で複製)。
    戻り値は (出力 (B, H, T, hd), 重み (B, H, T, T))。
    """
    n_heads, n_kv = q.shape[1], k.shape[1]
    if n_kv != n_heads:
        rep = n_heads // n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  # (B, H, T, T)
    if causal:
        scores = scores.masked_fill(~causal_mask(q.shape[-2], q.device), float("-inf"))
    weights = softmax(scores, dim=-1)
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
            # 学習パラメータではないが state と一緒に移動させたいので buffer にする(保存はしない)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self, x: torch.Tensor, return_weights: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = x.shape
        # (B, T, d) → (B, T, H, hd) → (B, H, T, hd)
        q = self.wq(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.use_rope:
            q = apply_rope(q, self.rope_cos, self.rope_sin)
            k = apply_rope(k, self.rope_cos, self.rope_sin)
        out, weights = scaled_dot_product_attention(q, k, v, causal=True)
        out = out.transpose(1, 2).reshape(batch, seq_len, -1)  # ヘッドを結合して (B, T, d)
        out = self.dropout(self.wo(out))
        return (out, weights) if return_weights else out
