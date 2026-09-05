"""DPO(Direct Preference Optimization、Rafailov et al. 2023)の自作(Phase 9)。

選好データ (x, y_w, y_l)(w = chosen、l = rejected)から、報酬モデルを作らずに方策 π を直接学習する。

  1. Bradley-Terry:P(y_w ≻ y_l | x) = σ(r(x, y_w) − r(x, y_l))(Phase 7 のレーティングと同じ確率モデル)
  2. KL 制約付き RL の最適方策 π*(y|x) ∝ π_ref(y|x) exp(r(x, y) / β) を r について解くと
       r(x, y) = β log π*(y|x) / π_ref(y|x) + β log Z(x)
     Z(x) は y_w と y_l の差で消える。
  3. これを 1. に代入して負の対数尤度を取ると

       L_DPO = −log σ( β [log π(y_w|x) − log π_ref(y_w|x)] − β [log π(y_l|x) − log π_ref(y_l|x)] )

π_ref は学習開始時の方策(v1.0-Chat)で凍結。log π_ref は学習中変わらないので事前計算してキャッシュする。
β は参照方策からどれだけ離れてよいかの温度(小さいほど遠くまで動く)。
β(log π − log π_ref) を「暗黙の報酬」と呼び、chosen と rejected の報酬差(マージン)が正なら
モデルは chosen を好んでいる(reward accuracy)。理論の詳細は notes/phase09_preference.md。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import mlx.core as mx
import numpy as np

from myllm.posttrain.chat_template import Message, tokenize_with_mask
from myllm.posttrain.sft_dataset import iter_jsonl, pack_examples
from myllm.tokenizer.bpe import BPETokenizer
from myllm.tokenizer.special import PAD
from myllm.training.losses_mlx import sequence_log_prob

Example = tuple[np.ndarray, np.ndarray]  # (token ids, loss mask)


def dpo_loss(
    policy_chosen: mx.array,
    policy_rejected: mx.array,
    ref_chosen: mx.array,
    ref_rejected: mx.array,
    beta: float,
    label_smoothing: float = 0.0,
) -> tuple[mx.array, dict[str, mx.array]]:
    """各引数は (B,) の系列 log 確率。戻り値は (平均 loss, 補助指標)。

    −log σ(m) = log(1 + e^{−m}) = softplus(−m)。label_smoothing ε > 0 は「ラベルが確率 ε で逆」とみなす
    保守的 DPO(Mitchell 2023):ノイズの多い AI ラベルで過信を抑える。
    """
    reward_chosen = beta * (policy_chosen - ref_chosen)
    reward_rejected = beta * (policy_rejected - ref_rejected)
    margin = reward_chosen - reward_rejected
    losses = (1.0 - label_smoothing) * mx.logaddexp(0.0, -margin) + label_smoothing * mx.logaddexp(
        0.0, margin
    )
    aux = {
        "reward_chosen": mx.mean(reward_chosen),
        "reward_rejected": mx.mean(reward_rejected),
        "reward_margin": mx.mean(margin),
        "reward_accuracy": mx.mean((margin > 0).astype(mx.float32)),
        "logp_chosen": mx.mean(policy_chosen),
        "logp_rejected": mx.mean(policy_rejected),
    }
    return mx.mean(losses), aux


def make_dpo_loss_fn(beta: float, label_smoothing: float = 0.0) -> Callable[..., object]:
    """Trainer 用の loss 関数。バッチは (x, y, ref_logp)、前半 B 行が chosen、後半 B 行が rejected。"""

    def loss_fn(model, x: mx.array, y: mx.array, ref_logp: mx.array):
        logp = sequence_log_prob(model(x), y)
        n = logp.shape[0] // 2
        return dpo_loss(logp[:n], logp[n:], ref_logp[:n], ref_logp[n:], beta, label_smoothing)

    return loss_fn


def _as_messages(prompt: str | list[Message]) -> list[Message]:
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return list(prompt)


class PreferenceDataset:
    """選好 JSONL → (x, y, ref_logp) のバッチ。

    各行:{"prompt": "..." または messages のリスト, "chosen": "...", "rejected": "..."}(他のキーは無視)。
    chosen / rejected はそれぞれ prompt の続きの assistant 発話としてテンプレート化し、
    SFT と同じく assistant 部分だけを loss(ここでは log π)の対象にする。
    バッチの x, y は (2B, T) で、前半 B 行が chosen、後半 B 行が同じ順の rejected。
    ref_logp (2B,) は事前計算した参照方策の系列 log 確率(compute_reference / ensure_reference)。
    """

    def __init__(
        self,
        rows: Iterable[dict],
        tokenizer: BPETokenizer,
        seq_len: int,
        seed: int = 0,
    ) -> None:
        self.seq_len = seq_len
        self.pad_id = tokenizer.special_tokens[PAD]
        self.rng = np.random.default_rng(seed)
        self.examples: list[tuple[Example, Example]] = []
        self.ref_logp: np.ndarray | None = None  # (N, 2):[:, 0] が chosen、[:, 1] が rejected
        n_dropped = 0
        for row in rows:
            prompt = _as_messages(row["prompt"])
            pair = []
            for key in ("chosen", "rejected"):
                ids, mask = tokenize_with_mask(
                    tokenizer,
                    [*prompt, {"role": "assistant", "content": row[key]}],
                    max_len=seq_len + 1,
                )
                pair.append((np.asarray(ids, dtype=np.int32), np.asarray(mask, dtype=np.int8)))
            # どちらかに学習対象トークンが無ければ(prompt が長すぎて切れた)使えない
            if any(int(mask[1:].sum()) == 0 for _, mask in pair):
                n_dropped += 1
                continue
            self.examples.append((pair[0], pair[1]))
        self.n_dropped = n_dropped
        if not self.examples:
            raise ValueError("使える選好ペアがない")

    @classmethod
    def from_jsonl(
        cls,
        paths: Iterable[Path],
        tokenizer: BPETokenizer,
        seq_len: int,
        seed: int = 0,
        limit: int | None = None,
    ) -> PreferenceDataset:
        rows = iter_jsonl(paths)
        if limit is not None:
            rows = (r for _, r in zip(range(limit), rows, strict=False))
        return cls(rows, tokenizer, seq_len, seed)

    def __len__(self) -> int:
        return len(self.examples)

    def describe(self) -> str:
        n_tok = sum(len(c[0]) + len(r[0]) for c, r in self.examples)
        ref = "computed" if self.ref_logp is not None else "not computed"
        return f"{len(self)} pairs, {n_tok:,} tokens, {self.n_dropped} dropped, reference {ref}"

    # ------------------------------------------------------------------
    # バッチ

    def _batch_arrays(self, idx: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
        idx = list(idx)
        rows = [self.examples[i][0] for i in idx] + [self.examples[i][1] for i in idx]
        width = min(self.seq_len + 1, max(len(ids) for ids, _ in rows))
        return pack_examples(rows, width, self.pad_id)

    def sample_batch(self, batch_size: int) -> tuple[mx.array, mx.array, mx.array]:
        if self.ref_logp is None:
            raise RuntimeError("参照方策の log 確率が未計算(compute_reference / ensure_reference)")
        idx = self.rng.integers(0, len(self.examples), size=batch_size)
        x, y = self._batch_arrays(idx)
        ref = np.concatenate([self.ref_logp[idx, 0], self.ref_logp[idx, 1]]).astype(np.float32)
        return mx.array(x), mx.array(y), mx.array(ref)

    # ------------------------------------------------------------------
    # 参照方策の log 確率

    def compute_reference(self, model, batch_size: int) -> None:
        """全ペアを順に forward し、chosen / rejected の系列 log 確率を保存する(学習前の model = π_ref)。"""
        ref = np.zeros((len(self.examples), 2), dtype=np.float32)
        n_seq = max(2, batch_size) // 2  # 1 バッチに入れるペア数(chosen + rejected で 2 倍の系列)
        for start in range(0, len(self.examples), n_seq):
            idx = range(start, min(start + n_seq, len(self.examples)))
            x, y = self._batch_arrays(idx)
            logp = sequence_log_prob(model(mx.array(x)), mx.array(y))
            mx.eval(logp)
            values = np.array(logp, dtype=np.float32)
            n = len(idx)
            ref[idx.start : idx.stop, 0] = values[:n]
            ref[idx.start : idx.stop, 1] = values[n:]
        self.ref_logp = ref

    def save_reference(self, path: Path) -> None:
        if self.ref_logp is None:
            raise RuntimeError("参照方策の log 確率が未計算")
        np.savez(path, ref_logp=self.ref_logp)

    def load_reference(self, path: Path) -> None:
        ref = np.load(path)["ref_logp"]
        if ref.shape != (len(self.examples), 2):
            raise ValueError(
                f"{path} の形 {ref.shape} がデータ ({len(self.examples)}, 2) と合わない"
            )
        self.ref_logp = ref.astype(np.float32)

    def ensure_reference(self, model, batch_size: int, cache: Path | None = None) -> None:
        """キャッシュがあれば読み、なければ計算して保存する。"""
        if cache is not None and cache.exists():
            self.load_reference(cache)
            return
        self.compute_reference(model, batch_size)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            self.save_reference(cache)

    # ------------------------------------------------------------------
    # checkpoint / resume 用

    def state(self) -> dict:
        return {"rng": self.rng.bit_generator.state}

    def load_state(self, state: dict) -> None:
        self.rng.bit_generator.state = state["rng"]
