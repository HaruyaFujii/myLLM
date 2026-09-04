"""次トークンのサンプリング(MLX 版)。Phase 2 の PyTorch 版に top-p(nucleus)を加えたもの。"""

from __future__ import annotations

import mlx.core as mx


def sample_next_token(
    logits: mx.array,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> mx.array:
    """logits (B, V) → 次トークン (B,)。

    temperature ≤ 0 なら greedy。top_k で上位 k 個以外を切り、top_p で累積確率 p までの候補に絞る
    (nucleus sampling、Holtzman et al. 2020)。top_p は「確率の裾を動的に切る」ので、
    分布が尖っているときは少数、平らなときは多数の候補を残す。top_k の固定 k より自然な文が出やすい。
    """
    logits = logits.astype(mx.float32)
    if temperature <= 0.0:
        return mx.argmax(logits, axis=-1)
    logits = logits / temperature

    if top_k is not None and top_k > 0 and top_k < logits.shape[-1]:
        # k 番目に大きい値より小さいものを -inf に
        kth = mx.sort(logits, axis=-1)[:, -top_k][:, None]
        logits = mx.where(logits < kth, -mx.inf, logits)

    if top_p is not None and 0.0 < top_p < 1.0:
        # 降順に並べ、累積確率が top_p を超えたところから先を切る(最上位 1 個は必ず残す)
        order = mx.argsort(-logits, axis=-1)
        sorted_logits = mx.take_along_axis(logits, order, axis=-1)
        probs = mx.softmax(sorted_logits, axis=-1)
        cum = mx.cumsum(probs, axis=-1)
        remove = cum - probs > top_p  # 自分を足す前の累積が p を超えていたら除外
        sorted_logits = mx.where(remove, -mx.inf, sorted_logits)
        # 元の順序に戻す
        inverse = mx.argsort(order, axis=-1)
        logits = mx.take_along_axis(sorted_logits, inverse, axis=-1)

    return mx.random.categorical(logits, axis=-1)
