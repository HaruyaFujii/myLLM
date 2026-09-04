"""Phase 0:開発環境が正しく動くことの確認。

- PyTorch から MPS(Metal)が使え、CPU と同じ計算結果になる
- MLX の既定デバイスが GPU で、NumPy と同じ計算結果になる
- seed 固定で 4 系統(random / numpy / torch / mlx)の乱数が再現する
- 実験記録ディレクトリの作成・config 保存・metrics 追記が動く
"""

from __future__ import annotations

import platform

import numpy as np
import pytest

from myllm.utils.experiment import ExperimentDir
from myllm.utils.seed import set_seed

IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
apple_silicon_only = pytest.mark.skipif(not IS_APPLE_SILICON, reason="Apple Silicon 専用")


@apple_silicon_only
def test_torch_mps_available() -> None:
    import torch

    assert torch.backends.mps.is_available()
    assert torch.backends.mps.is_built()


@apple_silicon_only
def test_torch_mps_matmul_matches_cpu() -> None:
    import torch

    torch.manual_seed(0)
    a = torch.randn(64, 48)
    b = torch.randn(48, 32)
    ref = a @ b
    out = (a.to("mps") @ b.to("mps")).cpu()
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


@apple_silicon_only
def test_mlx_default_device_is_gpu() -> None:
    import mlx.core as mx

    assert mx.default_device() == mx.Device(mx.gpu)


def test_mlx_matmul_matches_numpy() -> None:
    import mlx.core as mx

    rng = np.random.default_rng(0)
    a = rng.standard_normal((64, 48), dtype=np.float32)
    b = rng.standard_normal((48, 32), dtype=np.float32)
    out = np.array(mx.array(a) @ mx.array(b))
    np.testing.assert_allclose(out, a @ b, atol=1e-3, rtol=1e-4)


def test_seed_is_reproducible() -> None:
    import random

    import mlx.core as mx
    import torch

    def draw() -> tuple[np.ndarray, ...]:
        set_seed(123)
        return (
            np.array([random.random() for _ in range(3)]),
            np.random.rand(3),
            torch.rand(3).numpy(),
            np.array(mx.random.uniform(shape=(3,))),
        )

    first, second = draw(), draw()
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)


def test_experiment_dir_roundtrip(tmp_path) -> None:
    exp = ExperimentDir.create("unit", root=tmp_path, date="20260904")
    assert exp.path.name == "20260904_unit"
    # 同名は _2 が付く
    exp2 = ExperimentDir.create("unit", root=tmp_path, date="20260904")
    assert exp2.path.name == "20260904_unit_2"

    exp.save_config({"lr": 1e-3, "model": {"d_model": 256}, "path": tmp_path})
    cfg = exp.load_config()
    assert cfg["model"]["d_model"] == 256
    assert cfg["path"] == str(tmp_path)

    exp.log_metrics(0, loss=2.0, lr=np.float32(1e-3))
    exp.log_metrics(1, loss=1.5)
    rows = exp.read_metrics()
    assert [r["step"] for r in rows] == [0, 1]
    assert rows[1]["loss"] == 1.5
    assert isinstance(rows[0]["lr"], float)
    assert "time" in rows[0]

    reopened = ExperimentDir.open(exp.path)
    assert reopened.read_metrics() == rows
    with pytest.raises(FileNotFoundError):
        ExperimentDir.open(tmp_path / "nope")
