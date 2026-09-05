"""SFT 用データセット:会話 JSONL → (入力, 正解) のバッチ(Phase 8)。

各会話をテンプレート化・トークン化して loss マスクを付け、メモリに保持する。
バッチはパディングで長さをそろえる(packing は Phase 8 の実験項目)。
正解 y は入力を 1 つずらしたもので、**マスク 0 の位置とパディングは ignore_index(−1)** にする。
`Trainer` は y の −1 を loss から除くので(`losses_mlx.cross_entropy`)、学習ループ本体は事前学習と同じ。
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import mlx.core as mx
import numpy as np

from myllm.posttrain.chat_template import Message, tokenize_with_mask
from myllm.tokenizer.bpe import BPETokenizer
from myllm.tokenizer.special import PAD
from myllm.training.losses_mlx import IGNORE_INDEX


def iter_jsonl(paths: Iterable[Path]):
    for path in paths:
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def pack_examples(
    examples: list[tuple[np.ndarray, np.ndarray]], width: int, pad_id: int
) -> tuple[np.ndarray, np.ndarray]:
    """(ids, mask) の列を右パディングで (x, y) にする。y は x を 1 つずらし、mask 0 とパディングは IGNORE_INDEX。"""
    x = np.full((len(examples), width - 1), pad_id, dtype=np.int32)
    y = np.full((len(examples), width - 1), IGNORE_INDEX, dtype=np.int32)
    for b, (ids, mask) in enumerate(examples):
        ids, mask = ids[:width], mask[:width]
        x[b, : len(ids) - 1] = ids[:-1]
        # 位置 t の正解は ids[t+1]。学習対象は mask[t+1] == 1 のところだけ
        targets = np.where(mask[1:] == 1, ids[1:], IGNORE_INDEX)
        y[b, : len(targets)] = targets
    return x, y


class SFTDataset:
    def __init__(
        self,
        conversations: Iterable[list[Message]],
        tokenizer: BPETokenizer,
        seq_len: int,
        seed: int = 0,
        drop_without_target: bool = True,
    ) -> None:
        self.seq_len = seq_len
        self.pad_id = tokenizer.special_tokens[PAD]
        self.rng = np.random.default_rng(seed)
        self.examples: list[tuple[np.ndarray, np.ndarray]] = []
        n_dropped = 0
        for messages in conversations:
            ids, mask = tokenize_with_mask(tokenizer, messages, max_len=seq_len + 1)
            # y は x を 1 つずらすので、学習対象トークンが「位置 1 以降」に 1 つも無ければ使えない
            if drop_without_target and sum(mask[1:]) == 0:
                n_dropped += 1
                continue
            self.examples.append((np.asarray(ids, dtype=np.int32), np.asarray(mask, dtype=np.int8)))
        self.n_dropped = n_dropped
        if not self.examples:
            raise ValueError("使える会話がない")

    @classmethod
    def from_jsonl(
        cls,
        paths: Iterable[Path],
        tokenizer: BPETokenizer,
        seq_len: int,
        seed: int = 0,
        limit: int | None = None,
    ) -> SFTDataset:
        convs = (row["messages"] for row in iter_jsonl(paths))
        if limit is not None:
            convs = (c for _, c in zip(range(limit), convs, strict=False))
        return cls(convs, tokenizer, seq_len, seed)

    def __len__(self) -> int:
        return len(self.examples)

    @property
    def n_tokens(self) -> int:
        return sum(len(ids) for ids, _ in self.examples)

    @property
    def n_target_tokens(self) -> int:
        return int(sum(mask[1:].sum() for _, mask in self.examples))

    def describe(self) -> str:
        return f"{len(self)} conversations, {self.n_tokens:,} tokens ({self.n_target_tokens:,} targets), {self.n_dropped} dropped"

    def sample_batch(self, batch_size: int) -> tuple[mx.array, mx.array]:
        idx = self.rng.integers(0, len(self.examples), size=batch_size)
        chosen = [self.examples[i] for i in idx]
        width = min(self.seq_len + 1, max(len(ids) for ids, _ in chosen))
        x, y = pack_examples(chosen, width, self.pad_id)
        return mx.array(x), mx.array(y)

    def state(self) -> dict:
        return {"rng": self.rng.bit_generator.state}

    def load_state(self, state: dict) -> None:
        self.rng.bit_generator.state = state["rng"]
