"""Phase 5:学習ループの checkpoint / resume が中断なしの実行と一致する。"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from myllm.data.dataset import Source, TokenDataset
from myllm.data.tokenize import TOKEN_DTYPE
from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.model import MyLLM
from myllm.training.config import TrainConfig
from myllm.training.loop import Trainer, clip_grads, grad_norm
from myllm.utils.experiment import ExperimentDir

VOCAB = 300


def _make_bin(path: Path, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    rng.integers(0, VOCAB, size=n, dtype=TOKEN_DTYPE).tofile(path)


@pytest.fixture
def data(tmp_path: Path) -> tuple[TrainConfig, Path]:
    _make_bin(tmp_path / "a_train.bin", 20_000, 0)
    _make_bin(tmp_path / "b_train.bin", 5_000, 1)
    _make_bin(tmp_path / "a_val.bin", 3_000, 2)
    cfg = TrainConfig(
        run_name="unit",
        seq_len=16,
        batch_size=4,
        grad_accum_steps=2,
        total_tokens=16 * 4 * 2 * 6,  # 6 ステップ
        peak_lr=1e-3,
        warmup_steps=2,
        eval_every=3,
        eval_batches=2,
        checkpoint_every=3,
        log_every=1,
        dtype="float32",
    )
    return cfg, tmp_path


def _build(cfg: TrainConfig, root: Path, exp: ExperimentDir) -> Trainer:
    mx.random.seed(0)
    model = MyLLM(
        ModelConfig.llama_style(
            vocab_size=VOCAB, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=32
        )
    )
    train = TokenDataset(
        [Source("a", root / "a_train.bin", 0.8), Source("b", root / "b_train.bin", 0.2)],
        cfg.seq_len,
        cfg.seed,
    )
    val = {"a": TokenDataset([Source("a", root / "a_val.bin", 1.0)], cfg.seq_len, 1)}
    return Trainer(cfg, model, train, val, exp)


def _params(trainer: Trainer) -> dict[str, np.ndarray]:
    return {k: np.array(v) for k, v in tree_flatten(trainer.model.parameters())}


def test_resume_reproduces_uninterrupted_run(data: tuple[TrainConfig, Path]) -> None:
    cfg, root = data
    # A: 6 ステップ通しで学習
    exp_a = ExperimentDir.create("a", root=root / "exp")
    tr_a = _build(cfg, root, exp_a)
    tr_a.train()
    assert tr_a.step == 6
    # B: 3 ステップで止め(checkpoint_every=3 で保存される)、新しい Trainer で再開して 6 まで
    exp_b = ExperimentDir.create("b", root=root / "exp")
    tr_b1 = _build(cfg, root, exp_b)
    tr_b1.train(max_steps=3)
    assert tr_b1.step == 3
    ckpt = Trainer.latest_checkpoint(exp_b)
    assert ckpt is not None and ckpt.name == "step_0000003"
    tr_b2 = _build(cfg, root, exp_b)
    tr_b2.load_checkpoint(ckpt)
    assert tr_b2.step == 3 and tr_b2.opt.step == 3
    tr_b2.train()
    assert tr_b2.step == 6

    pa, pb = _params(tr_a), _params(tr_b2)
    for k in pa:
        np.testing.assert_allclose(pb[k], pa[k], atol=1e-6, err_msg=k)
    # 記録も残っている
    rows = exp_a.read_metrics()
    assert any("val_loss" in r for r in rows) and any("tokens_per_sec" in r for r in rows)
    assert (exp_a.checkpoints_dir / "final" / "model.safetensors").exists()


def test_loss_decreases_and_lr_schedule_applied(data: tuple[TrainConfig, Path]) -> None:
    cfg, root = data
    exp = ExperimentDir.create("c", root=root / "exp")
    tr = _build(cfg, root, exp)
    first = tr.train_step()
    for _ in range(5):
        last = tr.train_step()
    assert first["lr"] == pytest.approx(cfg.peak_lr * 1 / cfg.warmup_steps)
    assert last["loss"] < first["loss"]  # ランダムデータでも一様分布へ近づくぶん下がる


def test_clip_grads_scales_norm() -> None:
    grads = {"a": mx.ones((10,)) * 3.0, "b": {"c": mx.ones((5,)) * 4.0}}
    norm = grad_norm(grads).item()
    assert norm == pytest.approx((9 * 10 + 16 * 5) ** 0.5)
    clipped, n = clip_grads(grads, 1.0)
    assert grad_norm(clipped).item() == pytest.approx(1.0, rel=1e-4)
    assert n.item() == pytest.approx(norm)
    same, _ = clip_grads(grads, 100.0)  # 上限以下なら変えない
    np.testing.assert_allclose(np.array(same["a"]), np.array(grads["a"]))


def test_compiled_training_matches_uncompiled(data: tuple[TrainConfig, Path]) -> None:
    """compile=True でも同じ軌道になる(float32、3 ステップ)。"""
    import dataclasses

    cfg, root = data
    runs = {}
    for compile_flag in (False, True):
        c = dataclasses.replace(cfg, compile=compile_flag, eval_every=0, checkpoint_every=0)
        exp = ExperimentDir.create(f"cmp_{int(compile_flag)}", root=root / "exp")
        tr = _build(c, root, exp)
        for _ in range(3):
            tr.train_step()
        runs[compile_flag] = _params(tr)
    for k in runs[False]:
        np.testing.assert_allclose(runs[True][k], runs[False][k], atol=1e-5, err_msg=k)
