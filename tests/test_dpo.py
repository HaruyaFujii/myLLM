"""Phase 9(準備):DPO loss・選好データセット・参照 log 確率・Trainer との結合。"""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.model import MyLLM
from myllm.posttrain.dpo import PreferenceDataset, dpo_loss, make_dpo_loss_fn
from myllm.tokenizer.bpe import BPETokenizer
from myllm.training.config import TrainConfig
from myllm.training.loop import Trainer
from myllm.training.losses_mlx import IGNORE_INDEX, cross_entropy, log_softmax, sequence_log_prob
from myllm.utils.experiment import ExperimentDir

LN2 = math.log(2.0)
SEQ_LEN = 60  # 300 語彙の Tokenizer では日本語のプロンプトが 30 トークンを超えるので余裕を持たせる(モデルの max_seq_len は 64)


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return BPETokenizer.train(
        "hello world how are you today " * 100 + "東京 大阪 京都 こんにちは " * 50, vocab_size=300
    )


def make_model(tok: BPETokenizer) -> MyLLM:
    mx.random.seed(0)
    return MyLLM(
        ModelConfig.llama_style(
            vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=4, max_seq_len=64
        )
    )


ROWS = [
    {"prompt": "hello", "chosen": " world how are you", "rejected": " 東京 大阪"},
    {
        "prompt": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "今日は"},
        ],
        "chosen": " こんにちは",
        "rejected": " hello world hello world hello world",
    },
    {"prompt": "how are you", "chosen": " today", "rejected": " 京都 京都 京都"},
]


def test_sequence_log_prob_matches_log_softmax() -> None:
    mx.random.seed(1)
    logits = mx.random.normal((2, 5, 7))
    targets = mx.array([[1, 2, IGNORE_INDEX, 4, 5], [IGNORE_INDEX, IGNORE_INDEX, 3, 3, 0]])
    lp = log_softmax(logits, axis=-1)
    expected = []
    for b in range(2):
        s = 0.0
        for t in range(5):
            y = int(targets[b, t].item())
            if y != IGNORE_INDEX:
                s += lp[b, t, y].item()
        expected.append(s)
    got = sequence_log_prob(logits, targets)
    assert got.shape == (2,)
    assert np.allclose(np.array(got), expected, atol=1e-5)
    # 平均 cross-entropy との整合:−Σ logp / 対象トークン数
    n_targets = 7
    assert cross_entropy(logits, targets).item() == pytest.approx(
        -sum(expected) / n_targets, abs=1e-5
    )


def test_dpo_loss_values_and_direction() -> None:
    ref_c, ref_r = mx.array([-10.0, -20.0]), mx.array([-12.0, -18.0])
    # 方策 = 参照:マージン 0、loss = ln 2、精度 0(マージン > 0 でない)
    loss, aux = dpo_loss(ref_c, ref_r, ref_c, ref_r, beta=0.1)
    assert loss.item() == pytest.approx(LN2)
    assert aux["reward_margin"].item() == pytest.approx(0.0)
    assert aux["reward_accuracy"].item() == 0.0
    # chosen の確率が上がり rejected が下がると loss < ln 2、マージン > 0
    loss2, aux2 = dpo_loss(ref_c + 5.0, ref_r - 5.0, ref_c, ref_r, beta=0.1)
    assert loss2.item() < LN2 and aux2["reward_margin"].item() == pytest.approx(1.0)
    assert aux2["reward_accuracy"].item() == 1.0
    assert aux2["reward_chosen"].item() == pytest.approx(0.5)
    # −log σ(m) の手計算
    assert loss2.item() == pytest.approx(-math.log(1 / (1 + math.exp(-1.0))))
    # label smoothing:ラベルが逆の項が混ざるので、同じマージンでは loss が大きくなる
    loss3, _ = dpo_loss(ref_c + 5.0, ref_r - 5.0, ref_c, ref_r, beta=0.1, label_smoothing=0.1)
    assert loss3.item() > loss2.item()


def test_preference_dataset_batches_and_reference(tok: BPETokenizer, tmp_path: Path) -> None:
    model = make_model(tok)
    ds = PreferenceDataset(ROWS, tok, seq_len=SEQ_LEN, seed=0)
    assert len(ds) == 3 and ds.n_dropped == 0
    with pytest.raises(RuntimeError):
        ds.sample_batch(2)
    ds.compute_reference(model, batch_size=4)
    assert ds.ref_logp is not None and ds.ref_logp.shape == (3, 2)
    assert np.all(ds.ref_logp < 0)
    x, y, ref = ds.sample_batch(2)
    assert x.shape[0] == 4 and y.shape == x.shape and ref.shape == (4,)
    # 学習前は方策 = 参照なので、バッチの log 確率は事前計算した値と一致する
    logp = sequence_log_prob(model(x), y)
    assert np.allclose(np.array(logp), np.array(ref), atol=1e-4)
    # y は assistant 部分だけが対象(それ以外は IGNORE_INDEX)、パディングも除外
    assert int((np.array(y) != IGNORE_INDEX).sum()) > 0
    # 保存・読み込み・キャッシュ
    cache = tmp_path / "ref.npz"
    ds.save_reference(cache)
    ds2 = PreferenceDataset(ROWS, tok, seq_len=SEQ_LEN, seed=0)
    ds2.ensure_reference(model, 4, cache)
    assert np.array_equal(ds2.ref_logp, ds.ref_logp)
    ds3 = PreferenceDataset(ROWS[:2], tok, seq_len=SEQ_LEN, seed=0)
    with pytest.raises(ValueError):
        ds3.load_reference(cache)  # ペア数が違う
    # 乱数状態の保存・復元で同じバッチ
    saved = ds.state()
    a = ds.sample_batch(2)
    ds.load_state(saved)
    b = ds.sample_batch(2)
    assert np.array_equal(np.array(a[0]), np.array(b[0]))


def test_prompt_too_long_is_dropped(tok: BPETokenizer) -> None:
    rows = [{"prompt": "hello world " * 40, "chosen": " a", "rejected": " b"}, ROWS[0]]
    ds = PreferenceDataset(rows, tok, seq_len=SEQ_LEN, seed=0)
    assert len(ds) == 1 and ds.n_dropped == 1


@pytest.mark.parametrize("compile_flag", [False, True])
def test_trainer_dpo_moves_margin_up(tok: BPETokenizer, tmp_path: Path, compile_flag: bool) -> None:
    model = make_model(tok)
    ds = PreferenceDataset(ROWS, tok, seq_len=SEQ_LEN, seed=0)
    ds.compute_reference(model, 4)
    cfg = TrainConfig(
        run_name="dpo_unit",
        seq_len=SEQ_LEN,
        batch_size=3,
        grad_accum_steps=2,
        total_tokens=SEQ_LEN * 3 * 2 * 8,  # 8 ステップ
        peak_lr=1e-3,
        warmup_steps=1,
        eval_every=0,
        eval_batches=2,
        checkpoint_every=0,
        log_every=1,
        dtype="float32",
        compile=compile_flag,
        dpo_beta=0.1,
    )
    exp = ExperimentDir.create(f"dpo_{int(compile_flag)}", root=tmp_path / "exp")
    trainer = Trainer(cfg, model, ds, {"val": ds}, exp, loss_fn=make_dpo_loss_fn(cfg.dpo_beta))
    first = trainer.train_step()
    assert first["loss"] == pytest.approx(LN2, abs=1e-3)  # 更新前の方策 = 参照
    assert {"reward_margin", "reward_accuracy", "logp_chosen", "logp_rejected"} <= set(first)
    for _ in range(7):
        last = trainer.train_step()
    assert last["loss"] < LN2 and last["reward_margin"] > 0.0
    assert last["reward_accuracy"] == 1.0
    ev = trainer.evaluate()
    assert "val_loss" in ev and "val_reward_accuracy/val" in ev and ev["val_loss"] < LN2
