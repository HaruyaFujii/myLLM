"""Phase 10:GRPO の loss と、生成 → 報酬 → 学習の一気通貫。"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.model import MyLLM
from myllm.posttrain.grpo import GRPODataset, grpo_loss, make_grpo_loss_fn, token_log_probs
from myllm.posttrain.tasks import arithmetic
from myllm.tokenizer.bpe import BPETokenizer
from myllm.training.config import TrainConfig
from myllm.training.loop import Trainer
from myllm.training.losses_mlx import IGNORE_INDEX, sequence_log_prob
from myllm.utils.experiment import ExperimentDir


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return BPETokenizer.train(
        "What is 12 + 34? Ones: 2 + 4 = 6. Rest: 10 + 30 = 40. Total: 40 + 6 = 46. " * 100,
        vocab_size=320,
    )


def make_model(tok: BPETokenizer, seed: int = 0) -> MyLLM:
    mx.random.seed(seed)
    return MyLLM(
        ModelConfig.llama_style(
            vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=4, max_seq_len=128
        )
    )


def _grad_norm(grads: dict) -> float:
    return float(sum(mx.sum(g * g).item() for _, g in tree_flatten(grads)) ** 0.5)


def test_token_log_probs_sum_matches_sequence_log_prob() -> None:
    mx.random.seed(0)
    logits = mx.random.normal((2, 5, 7))
    targets = mx.array([[1, 2, IGNORE_INDEX, 3, 4], [IGNORE_INDEX, IGNORE_INDEX, 0, 6, 5]])
    logp, mask = token_log_probs(logits, targets)
    assert mask.tolist() == [[1, 1, 0, 1, 1], [0, 0, 1, 1, 1]]
    assert np.allclose(
        np.array(mx.sum(logp, axis=-1)), np.array(sequence_log_prob(logits, targets))
    )
    assert np.allclose(np.array(logp)[0, 2], 0.0)  # ignore の位置は 0


def test_grpo_loss_gradient_is_zero_when_advantages_are_zero() -> None:
    """全員同じ報酬(A = 0)なら方策項の勾配は 0。KL 項も π = π_ref なら 0。"""
    mx.random.seed(0)
    old = mx.random.normal((3, 4)) - 2.0
    mask = mx.ones((3, 4))

    def f(logp):
        return grpo_loss(logp, old, old, mx.zeros((3,)), mask, 0.2, 0.02)[0]

    loss, g = mx.value_and_grad(f)(old)
    assert abs(loss.item()) < 1e-6
    assert float(mx.abs(g).max().item()) < 1e-6


def test_grpo_loss_clip_stops_gradient_outside_trust_region() -> None:
    """ratio が 1 + ε を超えて A > 0 なら勾配 0(それ以上良くしない)。1 − ε より下で A < 0 も同じ。"""
    old = mx.zeros((1, 1))
    mask = mx.ones((1, 1))
    for logp_val, adv, expect_zero in [(0.5, 1.0, True), (-0.5, -1.0, True), (0.05, 1.0, False)]:

        def f(logp, adv=adv):
            return grpo_loss(logp, old, old, mx.array([adv]), mask, 0.2, 0.0)[0]

        _, g = mx.value_and_grad(f)(mx.array([[logp_val]]))
        assert (abs(g.item()) < 1e-6) == expect_zero, (logp_val, adv)
    # ratio = 1(生成直後)なら勾配は −A(方策勾配そのもの)
    _, g = mx.value_and_grad(
        lambda lp: grpo_loss(lp, old, old, mx.array([2.0]), mask, 0.2, 0.0)[0]
    )(mx.zeros((1, 1)))
    assert abs(g.item() + 2.0) < 1e-6


def test_kl_penalty_is_nonnegative_and_pulls_toward_reference() -> None:
    ref = mx.array([[-1.0, -2.0]])
    mask = mx.ones((1, 2))
    zero_adv = mx.zeros((1,))
    _, aux_same = grpo_loss(ref, ref, ref, zero_adv, mask, 0.2, 1.0)
    assert abs(aux_same["kl"].item()) < 1e-6
    far = ref - 1.0
    loss, aux_far = grpo_loss(far, far, ref, zero_adv, mask, 0.2, 1.0)
    assert aux_far["kl"].item() > 0
    _, g = mx.value_and_grad(lambda lp: grpo_loss(lp, far, ref, zero_adv, mask, 0.2, 1.0)[0])(far)
    # loss を下げる向き(−g)は log π を増やす向き = 参照に近づく向き
    assert float(g.min().item()) < 0


def test_dataset_rollout_and_trainer_end_to_end(tmp_path: Path, tok: BPETokenizer) -> None:
    model, ref = make_model(tok), make_model(tok)
    ref.freeze()
    tasks = arithmetic.generate(6, np.random.default_rng(0), "en", max_digits=1)
    ds = GRPODataset(
        tasks,
        tok,
        seq_len=100,
        group_size=4,
        max_new_tokens=8,
        seed=0,
        sample_log=tmp_path / "r.jsonl",
    )
    ds.attach(model, ref)
    x, y, old_logp, ref_logp, adv, stats = ds.sample_batch(2)
    assert x.shape[0] == 8 and y.shape == x.shape and old_logp.shape == x.shape
    assert adv.shape == (8,) and stats.shape == (4,)
    # 学習前は π = π_ref なので log 確率が一致
    assert np.allclose(np.array(old_logp), np.array(ref_logp), atol=1e-5)
    # 応答部分だけが学習対象(プロンプト部分は IGNORE)
    y_np = np.array(y)
    assert (y_np[:, :5] == IGNORE_INDEX).all() and (y_np != IGNORE_INDEX).any()
    assert (tmp_path / "r.jsonl").exists()
    # 同じ状態からは同じバッチが出る(resume と val の固定窓の前提)
    state = ds.state()
    x1, *_ = ds.sample_batch(2)
    ds.load_state(state)
    x2, *_ = ds.sample_batch(2)
    assert np.array_equal(np.array(x1), np.array(x2))

    cfg = TrainConfig(
        run_name="t",
        seq_len=100,
        batch_size=2,
        grad_accum_steps=1,
        total_tokens=200 * 3,
        peak_lr=1e-3,
        warmup_steps=1,
        eval_every=0,
        checkpoint_every=0,
        dtype="float32",
        compile=False,
        grpo_group_size=4,
    )
    exp = ExperimentDir.create("t", root=tmp_path)
    loss_fn = make_grpo_loss_fn(cfg.grpo_clip_eps, cfg.grpo_kl_coef)
    trainer = Trainer(cfg, model, ds, {"val": ds}, exp, loss_fn=loss_fn)
    before = dict(tree_flatten(model.parameters()))
    m = trainer.train_step()
    assert {"loss", "kl", "clip_frac", "reward", "correct", "format", "response_len"} <= m.keys()
    assert m["clip_frac"] == 0.0  # μ = 1 なので ratio = 1
    after = dict(tree_flatten(model.parameters()))
    changed = any(not np.allclose(np.array(before[k]), np.array(after[k])) for k in before)
    # アドバンテージが全て 0(全応答が同じ報酬)でなければ重みが動く
    assert changed or float(mx.abs(adv).max().item()) == 0.0
    ev = trainer.evaluate()
    assert "val_reward/val" in ev
    assert isinstance(model, nn.Module)
