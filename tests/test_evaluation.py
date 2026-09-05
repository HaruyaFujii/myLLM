"""Phase 7(先行実装):perplexity 評価、タスク形式、runner。"""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from myllm.data.tokenize import TOKEN_DTYPE
from myllm.evaluation.perplexity import evaluate_bin
from myllm.evaluation.runner import MyLLMRunner, mc_score, run_tasks
from myllm.evaluation.tasks.base import Task, load_tasks, normalize_answer, save_tasks, score_exact
from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.model import MyLLM
from myllm.tokenizer.bpe import BPETokenizer


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return BPETokenizer.train("hello world " * 200 + "東京 大阪 京都 " * 50, vocab_size=300)


@pytest.fixture(scope="module")
def model(tok: BPETokenizer) -> MyLLM:
    mx.random.seed(0)
    return MyLLM(
        ModelConfig.llama_style(
            vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=4, max_seq_len=64
        )
    )


def test_evaluate_bin_uniform_model_gives_ln_v(
    tmp_path: Path, tok: BPETokenizer, model: MyLLM
) -> None:
    ids = np.random.default_rng(0).integers(0, tok.base_vocab_size, size=1000, dtype=TOKEN_DTYPE)
    ids.tofile(tmp_path / "val.bin")
    res = evaluate_bin(model, tmp_path / "val.bin", seq_len=16, tokenizer=tok, batch_size=8)
    assert res.n_tokens == (1000 - 1) // 16 * 16
    assert abs(res.loss - math.log(tok.vocab_size)) < 0.6  # 未学習 ≈ 一様
    assert res.perplexity == pytest.approx(math.exp(res.loss))
    assert res.bits_per_byte is not None and res.bits_per_byte > 0
    assert "ppl" in res.row() or res.row()


def test_task_roundtrip_and_validation(tmp_path: Path) -> None:
    tasks = [
        Task(
            "t1",
            "en_facts",
            "en",
            "mc",
            "The capital of France is",
            "Paris",
            ("Paris", "Rome", "Berlin"),
        ),
        Task("t2", "arithmetic", "en", "exact", "12 + 30 =", "42"),
    ]
    save_tasks(tasks, tmp_path / "t.jsonl")
    loaded = load_tasks(tmp_path / "t.jsonl")
    assert loaded == tasks
    with pytest.raises(ValueError):
        Task("bad", "c", "en", "mc", "p", "x", ("a", "b"))


def test_exact_scoring_normalization() -> None:
    assert normalize_answer(" １，２３４。") == "1234"
    assert score_exact("42\nand then more text", "42") == 1.0
    assert score_exact("Paris.", "paris") == 1.0
    assert score_exact("43", "42") == 0.0


def test_runner_logprob_and_tasks(tok: BPETokenizer, model: MyLLM) -> None:
    lm = MyLLMRunner(model, tok, name="tiny")
    lp = lm.logprob_continuation("hello", " world")
    assert math.isfinite(lp) and lp < 0
    # 続きが長いほど log 確率は小さい(和なので)
    assert lm.logprob_continuation("hello", " world world world") < lp
    out = lm.generate("hello", max_tokens=5)
    assert isinstance(out, str)
    tasks = [
        Task("m1", "probe", "en", "mc", "hello", " world", (" world", " 東京")),
        Task("e1", "arith", "en", "exact", "1 + 1 =", "2", meta={"max_tokens": 3}),
    ]
    report = run_tasks(lm, tasks)
    assert set(report["accuracy"]) == {"probe", "arith"}
    assert report["chance"]["probe"] == 0.5
    assert len(report["results"]) == 2
    assert report["mc_scoring"] == "sum"
    # 長さ正規化:分母のトークン数は続きが長いほど大きい
    n1 = lm.n_continuation_tokens("hello", " world")
    n3 = lm.n_continuation_tokens("hello", " world world world")
    assert 1 <= n1 < n3
    assert lm.logprob_continuation("hello", " world world world") / n3 == pytest.approx(
        mc_score(lm, "hello", " world world world", "mean")
    )
    assert run_tasks(lm, tasks, mc_scoring="mean")["mc_scoring"] == "mean"


def test_mc_prompt_and_letter_parsing() -> None:
    from myllm.evaluation.judge.ollama import format_mc_prompt, parse_mc_letter

    p = format_mc_prompt("Capital of France?", ("Paris", "Rome"))
    assert "A) Paris" in p and "B) Rome" in p and p.endswith("Answer:")
    assert parse_mc_letter(" B) Rome", 2) == 1
    assert parse_mc_letter("The answer is A.", 2) == 0
    assert parse_mc_letter("C", 2) is None
    assert parse_mc_letter("I don't know", 2) is None


def test_generative_mc_path(tok: BPETokenizer, model: MyLLM) -> None:
    class NoLogprobLM:
        name = "gen-only"
        supports_logprobs = False

        def logprob_continuation(self, prompt: str, continuation: str) -> float:
            raise NotImplementedError

        def generate(self, prompt: str, max_tokens: int = 32, temperature: float = 0.0) -> str:
            return "B"

    task = Task("m", "probe", "en", "mc", "q", "second", ("first", "second"))
    report = run_tasks(NoLogprobLM(), [task])
    assert report["accuracy"]["probe"] == 1.0
