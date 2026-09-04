"""Phase 5〜6:データセットの窓の切り出し・混合・エポック管理・状態の保存。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from myllm.data.dataset import EpochTokenDataset, Source, TokenDataset
from myllm.data.tokenize import TOKEN_DTYPE


def _bin(path: Path, n: int) -> None:
    np.arange(n, dtype=TOKEN_DTYPE).tofile(path)  # 値 = 位置(検証しやすい)


def test_random_dataset_windows_and_state(tmp_path: Path) -> None:
    _bin(tmp_path / "a.bin", 1000)
    ds = TokenDataset([Source("a", tmp_path / "a.bin", 1.0)], seq_len=8, seed=0)
    x, y = ds.sample_batch(4)
    assert x.shape == (4, 8) and y.shape == (4, 8)
    np.testing.assert_array_equal(np.array(y), np.array(x) + 1)  # y は x を 1 つずらしたもの
    st = ds.state()
    a1 = np.array(ds.sample_batch(2)[0])
    ds.load_state(st)
    a2 = np.array(ds.sample_batch(2)[0])
    np.testing.assert_array_equal(a1, a2)


def test_epoch_dataset_covers_every_token_once_per_epoch(tmp_path: Path) -> None:
    _bin(tmp_path / "a.bin", 10 * 8 + 1)  # ちょうど 10 窓ぶん
    ds = EpochTokenDataset([Source("a", tmp_path / "a.bin", 1.0)], seq_len=8, seed=0)
    n_windows = len(ds._order[0])
    seen: list[int] = []
    for _ in range(n_windows):
        x, _ = ds.sample_batch(1)
        seen.extend(np.array(x)[0].tolist())
    # 1 エポック内で同じ開始位置は 2 回出ない(重複なし)
    starts = sorted(seen[i] for i in range(0, len(seen), 8))
    assert len(starts) == len(set(starts))
    assert ds.epoch == [0]
    ds.sample_batch(1)  # 次のエポックへ
    assert ds.epoch == [1] and ds.cursor == [1]


def test_epoch_dataset_mixing_and_resume(tmp_path: Path) -> None:
    _bin(tmp_path / "a.bin", 5000)
    _bin(tmp_path / "b.bin", 500)  # 小さいソースは先に 2 周目に入る
    ds = EpochTokenDataset(
        [Source("a", tmp_path / "a.bin", 0.8), Source("b", tmp_path / "b.bin", 0.2)],
        seq_len=16,
        seed=1,
    )
    for _ in range(40):
        ds.sample_batch(8)
    assert (
        ds.epoch[1] >= 1 and ds.epoch[0] == 0
    )  # b(500 tok ≈ 31 窓)は 320 サンプルのうち約 64 個で 2 周
    st = ds.state()
    a1 = np.array(ds.sample_batch(4)[0])
    ds2 = EpochTokenDataset(
        [Source("a", tmp_path / "a.bin", 0.8), Source("b", tmp_path / "b.bin", 0.2)],
        seq_len=16,
        seed=1,
    )
    ds2.load_state(st)
    a2 = np.array(ds2.sample_batch(4)[0])
    np.testing.assert_array_equal(a1, a2)
    assert "epoch" in ds.progress()
