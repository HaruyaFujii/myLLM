"""MLX 版の log_softmax / cross_entropy(Phase 2 の PyTorch 版と同じ式)。

logits は bf16 で来ることがあるので float32 に上げて計算する(log-sum-exp の和は精度が要る)。
"""

from __future__ import annotations

import mlx.core as mx

IGNORE_INDEX = -1  # loss から除くトークン(Phase 8 の SFT でユーザー発話を除くときに使う)


def log_softmax(logits: mx.array, axis: int = -1) -> mx.array:
    shifted = logits - mx.max(logits, axis=axis, keepdims=True)
    return shifted - mx.log(mx.sum(mx.exp(shifted), axis=axis, keepdims=True))


def cross_entropy(
    logits: mx.array, targets: mx.array, ignore_index: int = IGNORE_INDEX
) -> mx.array:
    """logits (..., V)、targets (...) → 平均 cross-entropy(スカラー)。ignore_index の位置は除く。

    −log softmax(z)_y = logsumexp(z) − z_y なので、語彙全体の log 確率 (N, V) を実体化せずに、
    logsumexp (N,) と正解位置の logit (N,) だけで計算できる。
    N = 16,384、V = 32,808 では (N, V) の float32 が 2.1GB になるので、この差は大きい
    (最初の実装は log_softmax 全体を作っていて、中間配列でメモリが溢れ 1/30 の速度だった)。
    `mx.logsumexp` は融合カーネルで、backward も softmax として一発で計算される。
    """
    logits = logits.reshape(-1, logits.shape[-1]).astype(mx.float32)
    targets = targets.reshape(-1)
    safe_targets = mx.where(targets == ignore_index, 0, targets)
    lse = mx.logsumexp(logits, axis=-1)  # (N,)
    picked = mx.take_along_axis(logits, safe_targets[:, None], axis=-1)[:, 0]  # (N,)
    mask = (targets != ignore_index).astype(mx.float32)
    return mx.sum((lse - picked) * mask) / mx.maximum(mx.sum(mask), 1.0)


def sequence_log_prob(
    logits: mx.array, targets: mx.array, ignore_index: int = IGNORE_INDEX
) -> mx.array:
    """logits (B, T, V)、targets (B, T) → (B,) 各系列の対象トークン(ignore_index 以外)の log 確率の和。

    DPO(Phase 9)で log π(y|x) を出すのに使う。cross_entropy と同じ logsumexp 形式で、
    語彙全体の log 確率は実体化しない。
    """
    n_batch, n_pos, vocab = logits.shape
    flat = logits.reshape(-1, vocab).astype(mx.float32)
    t = targets.reshape(-1)
    safe = mx.where(t == ignore_index, 0, t)
    lse = mx.logsumexp(flat, axis=-1)
    picked = mx.take_along_axis(flat, safe[:, None], axis=-1)[:, 0]
    mask = (t != ignore_index).astype(mx.float32)
    return mx.sum(((picked - lse) * mask).reshape(n_batch, n_pos), axis=-1)


def make_moe_loss_fn(aux_coef: float):
    """MoE 用:cross-entropy + aux_coef × 負荷分散損失(層合計)。Trainer の loss_fn に渡す。"""

    def loss_fn(model, x: mx.array, y: mx.array):
        logits, aux = model(x, return_aux=True)
        ce = cross_entropy(logits, y)
        return ce + aux_coef * aux, {"ce": ce, "aux_loss": aux}

    return loss_fn
