"""KV Cache(生成時に過去トークンの K・V を再計算しないための保存領域)。

自己回帰生成では 1 トークンずつ出力を伸ばす。素朴にやると毎ステップ全系列を forward し直すので
コストが系列長の 2 乗で増える。過去の K・V は変わらない(causal なので未来に依存しない)から、
層ごとに保存しておき、新しいトークンの K・V だけ計算して連結すれば、1 ステップの計算量は
「新トークン × 過去全体」で済む。

メモリ:層数 × 2(K と V)× B × H_kv × T × head_dim × dtype バイト。
  tiny(6 層、kv 2、hd 64、bf16)で T = 512 なら 6 × 2 × 2 × 512 × 64 × 2B = 1.5MB / 系列。
  GQA で H_kv を減らすとこの量がそのまま減る(Phase 4 で GQA を選んだ理由の一つ)。

実装は最も単純な「毎回 concat」。実用実装では最大長を先に確保して書き込む(Phase 12 で検討)。
"""

from __future__ import annotations

import mlx.core as mx


class KVCache:
    """1 層分の K・V。形は (B, H_kv, T_cached, head_dim)。"""

    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None

    @property
    def offset(self) -> int:
        """キャッシュ済みトークン数 = 次に来るトークンの位置。"""
        return 0 if self.keys is None else self.keys.shape[2]

    def update(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        """新しい K・V を追記し、過去を含む全体を返す。"""
        if self.keys is None:
            self.keys, self.values = k, v
        else:
            self.keys = mx.concatenate([self.keys, k], axis=2)
            self.values = mx.concatenate([self.values, v], axis=2)
        return self.keys, self.values

    def trim(self, n_keep: int) -> None:
        """先頭 n_keep トークン分だけ残す(生成をやり直すときに使う)。"""
        if self.keys is not None:
            self.keys = self.keys[:, :, :n_keep]
            self.values = self.values[:, :, :n_keep]


def make_caches(n_layers: int) -> list[KVCache]:
    return [KVCache() for _ in range(n_layers)]
