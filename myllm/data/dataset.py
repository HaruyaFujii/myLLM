"""memmap のトークン列からランダムな窓を切り出す学習用データセット(MLX 版)。

複数のソース(例:英語 / 日本語)を重み付きで混ぜる。各ステップで
  1. 重みに従ってソースを選び
  2. そのソースからランダムな開始位置を選び
  3. 長さ seq_len + 1 の窓を切り出して (入力 x, 正解 y = x を 1 つずらしたもの) にする。
Phase 5 はこのランダムサンプリングで十分(1 エポック前後しか回さない)。
Phase 6 でエポック管理(全データを 1 回ずつ見る)を足す。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from myllm.data.tokenize import load_bin


@dataclass
class Source:
    name: str
    path: Path
    weight: float


class TokenDataset:
    def __init__(self, sources: list[Source], seq_len: int, seed: int = 0) -> None:
        if not sources:
            raise ValueError("ソースが空")
        self.sources = sources
        self.seq_len = seq_len
        self.data = [load_bin(s.path) for s in sources]
        for s, d in zip(sources, self.data, strict=True):
            if len(d) <= seq_len + 1:
                raise ValueError(f"{s.name} のトークン数 {len(d)} が seq_len より短い")
        total_w = sum(s.weight for s in sources)
        self.probs = np.array([s.weight / total_w for s in sources])
        self.rng = np.random.default_rng(seed)

    @property
    def n_tokens(self) -> int:
        return sum(len(d) for d in self.data)

    def describe(self) -> str:
        return ", ".join(
            f"{s.name}: {len(d) / 1e6:.1f}M tok (w={p:.2f})"
            for s, d, p in zip(self.sources, self.data, self.probs, strict=True)
        )

    def sample_batch(self, batch_size: int) -> tuple[mx.array, mx.array]:
        """(x, y) を返す。形はどちらも (batch_size, seq_len)、dtype は int32。"""
        src_idx = self.rng.choice(len(self.data), size=batch_size, p=self.probs)
        x = np.empty((batch_size, self.seq_len), dtype=np.int32)
        y = np.empty((batch_size, self.seq_len), dtype=np.int32)
        for i, si in enumerate(src_idx):
            d = self.data[si]
            start = self.rng.integers(0, len(d) - self.seq_len - 1)
            window = d[start : start + self.seq_len + 1].astype(np.int32)
            x[i], y[i] = window[:-1], window[1:]
        return mx.array(x), mx.array(y)

    def state(self) -> dict:
        """再開のために乱数状態を保存する。"""
        return {"rng": self.rng.bit_generator.state}

    def load_state(self, state: dict) -> None:
        self.rng.bit_generator.state = state["rng"]


class EpochTokenDataset:
    """全データを「重複なく 1 回ずつ」見るデータセット(Phase 6 用)。

    `TokenDataset` の復元抽出(ランダムな開始位置)は簡単だが、1 エポック分のトークンを引いても
    ユニークな窓の約 63%(1 − 1/e)しか見ない。データが学習トークン数と同程度しかない Phase 6 では
    もったいないので、各ソースを重複しない窓に切り、エポックごとにシャッフルして順に使う。

    - ソースごとに独立したカーソルとエポック番号を持つ。バッチ内のソース選択は重みに従う
      (日本語は英語より早く 2 周目に入る)。
    - エポックが変わるたびに窓の切り出し開始位置をずらす(毎エポック同じ境界で切らないため)。
    - 状態(エポック、カーソル、乱数)を保存・復元できるので、中断・再開しても続きから読める。
    """

    def __init__(self, sources: list[Source], seq_len: int, seed: int = 0) -> None:
        if not sources:
            raise ValueError("ソースが空")
        self.sources = sources
        self.seq_len = seq_len
        self.data = [load_bin(s.path) for s in sources]
        total_w = sum(s.weight for s in sources)
        self.probs = np.array([s.weight / total_w for s in sources])
        self.seed = seed
        self.rng = np.random.default_rng(seed)  # ソース選択用
        self.epoch = [0] * len(sources)
        self.cursor = [0] * len(sources)
        self._order: list[np.ndarray] = [self._new_order(i) for i in range(len(sources))]

    def _n_windows(self, i: int) -> int:
        return (len(self.data[i]) - 1) // self.seq_len  # 各窓は seq_len + 1 トークンを読むので -1

    def _new_order(self, i: int) -> np.ndarray:
        """このエポックの窓の順序。開始オフセットを毎エポックずらす。

        (seed, ソース番号, エポック) から決定的に作るので、状態にはエポックとカーソルだけ保存すればよい
        (順序の配列そのものを保存すると v1.0 では数百万要素になる)。
        """
        n = self._n_windows(i)
        if n < 1:
            raise ValueError(f"{self.sources[i].name} が短すぎる")
        rng = np.random.default_rng([self.seed, i, self.epoch[i]])
        offset = int(rng.integers(0, self.seq_len))
        n_shifted = (len(self.data[i]) - 1 - offset) // self.seq_len
        starts = offset + np.arange(n_shifted, dtype=np.int64) * self.seq_len
        return rng.permutation(starts)

    def _next_window(self, i: int) -> np.ndarray:
        if self.cursor[i] >= len(self._order[i]):
            self.epoch[i] += 1
            self.cursor[i] = 0
            self._order[i] = self._new_order(i)
        start = int(self._order[i][self.cursor[i]])
        self.cursor[i] += 1
        return self.data[i][start : start + self.seq_len + 1].astype(np.int32)

    @property
    def n_tokens(self) -> int:
        return sum(len(d) for d in self.data)

    def progress(self) -> str:
        return ", ".join(
            f"{s.name}: epoch {e} + {c / max(len(o), 1):.0%}"
            for s, e, c, o in zip(self.sources, self.epoch, self.cursor, self._order, strict=True)
        )

    def describe(self) -> str:
        return ", ".join(
            f"{s.name}: {len(d) / 1e6:.1f}M tok (w={p:.2f})"
            for s, d, p in zip(self.sources, self.data, self.probs, strict=True)
        )

    def sample_batch(self, batch_size: int) -> tuple[mx.array, mx.array]:
        src_idx = self.rng.choice(len(self.data), size=batch_size, p=self.probs)
        x = np.empty((batch_size, self.seq_len), dtype=np.int32)
        y = np.empty((batch_size, self.seq_len), dtype=np.int32)
        for b, i in enumerate(src_idx):
            window = self._next_window(int(i))
            x[b], y[b] = window[:-1], window[1:]
        return mx.array(x), mx.array(y)

    def state(self) -> dict:
        return {"rng": self.rng.bit_generator.state, "epoch": list(self.epoch), "cursor": list(self.cursor)}

    def load_state(self, state: dict) -> None:
        self.rng.bit_generator.state = state["rng"]
        self.epoch = [int(e) for e in state["epoch"]]
        self.cursor = [int(c) for c in state["cursor"]]
        self._order = [self._new_order(i) for i in range(len(self.sources))]
