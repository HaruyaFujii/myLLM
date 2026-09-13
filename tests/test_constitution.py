"""Phase 9(準備):Constitution の読み込みと Judge への適用、サンプリング、選好ラベル付け。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from myllm.evaluation.judge.base import LLMJudge
from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.model import MyLLM
from myllm.posttrain.constitution import Constitution, PrincipledJudge
from myllm.posttrain.label import choose_pairs, label_prompt, label_to_jsonl, prompt_text
from myllm.posttrain.sample import prompt_messages, sample_responses, sample_to_jsonl
from myllm.tokenizer.bpe import BPETokenizer
from myllm.utils.paths import PROJECT_ROOT
from tests.test_judge_rating import LengthJudge, PositionBiasedJudge, ScriptedBackend

CONSTITUTION = PROJECT_ROOT / "configs" / "constitution.yaml"


def test_constitution_loads_and_selects() -> None:
    c = Constitution.load(CONSTITUTION)
    assert len(c.principles) >= 10 and len(set(c.ids)) == len(c.ids)
    assert "correct" in c.ids and "language" in c.ids
    sub = c.select(["language", "correct"])
    assert sub.ids == ["language", "correct"]
    assert (
        "concise" not in c.without("concise").ids
        and len(c.without("concise").ids) == len(c.ids) - 1
    )
    with pytest.raises(KeyError):
        c.select(["nope"])
    assert all(
        q.startswith(f"{p.id}: ") for p, q in zip(c.principles, c.compare_questions(), strict=True)
    )
    assert "correct:" in c.rubric()


def test_principled_judge_injects_principles() -> None:
    c = Constitution.load(CONSTITUTION).select(["correct", "concise"])
    backend = ScriptedBackend(
        [
            json.dumps({"winner": "B", "confidence": 0.7, "reason": "concise"}),
            json.dumps({"score": 6, "reason": "ok"}),
            json.dumps({"critique": "long", "revision": "short answer"}),
        ]
    )
    judge = PrincipledJudge(LLMJudge(backend), c)
    assert judge.name.endswith("+constitution[correct,concise]")
    pref = judge.compare("q", "long answer", "short")
    assert pref.winner == "b"
    assert "[Principles]" in backend.calls[0] and "- correct:" in backend.calls[0]
    assert "- concise:" in backend.calls[0]
    assert judge.score("q", "r").value == 6.0 and "correct:" in backend.calls[1]
    assert judge.critique_revise("q", "r") == "short answer"
    assert c.critique_questions()[0] in backend.calls[2]


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return BPETokenizer.train(
        "hello world how are you today " * 100 + "東京 大阪 " * 50, vocab_size=300
    )


@pytest.fixture(scope="module")
def model(tok: BPETokenizer) -> MyLLM:
    mx.random.seed(0)
    return MyLLM(
        ModelConfig.llama_style(
            vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=4, max_seq_len=128
        )
    )


def test_sampling_is_seeded_and_resumable(tok: BPETokenizer, model: MyLLM, tmp_path: Path) -> None:
    conv = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
        {"role": "user", "content": "how are you"},
        {"role": "assistant", "content": "ignored"},
    ]
    assert prompt_messages(conv) == conv[:3]
    with pytest.raises(ValueError):
        prompt_messages([{"role": "system", "content": "x"}])
    a = sample_responses(model, tok, conv[:3], n=3, max_new_tokens=8, seed=5)
    b = sample_responses(model, tok, conv[:3], n=3, max_new_tokens=8, seed=5)
    assert len(a) == 3 and a == b and all(isinstance(s, str) for s in a)
    out = tmp_path / "samples.jsonl"
    prompts = [{"id": "p0", "messages": conv}, {"id": "p1", "messages": conv[:1]}]
    assert sample_to_jsonl(model, tok, prompts, out, n=2, max_new_tokens=8) == 2
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["p0", "p1"] and all(len(r["responses"]) == 2 for r in rows)
    assert rows[0]["messages"] == conv[:3]
    # 2 回目は既にある id を飛ばす
    assert sample_to_jsonl(model, tok, prompts, out, n=2, max_new_tokens=8) == 0


def test_choose_pairs_and_labeling(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    assert choose_pairs(3, 10, rng) == [(0, 1), (0, 2), (1, 2)]
    pairs = choose_pairs(4, 2, rng)
    assert len(pairs) == 2 and len(set(pairs)) == 2 and all(i < j for i, j in pairs)
    row = {
        "id": "p0",
        "messages": [{"role": "user", "content": "q"}],
        "responses": ["a much longer answer", "short", "mid length"],
    }
    assert prompt_text(row["messages"]) == "[user] q"
    # 長い方を選ぶ Judge:chosen は常に rejected より長い
    for swap in (True, False):
        out = label_prompt(LengthJudge(), row, pairs_per_prompt=3, swap=swap, rng=rng)
        assert len(out) == 3 and all(len(r["chosen"]) > len(r["rejected"]) for r in out)
        assert all(r["swap"] is swap and r["judge"] == "length" for r in out)
    # 位置だけで選ぶ Judge:スワップすると全部食い違って引き分け → ペアなし
    assert label_prompt(PositionBiasedJudge(), row, 3, swap=True, rng=rng) == []
    # スワップなしなら位置(乱数)で決まるので何かは出る
    assert len(label_prompt(PositionBiasedJudge(), row, 3, swap=False, rng=rng)) == 3
    out_path = tmp_path / "pref.jsonl"
    samples = [row, {**row, "id": "p1"}]
    assert label_to_jsonl(
        LengthJudge(), samples, out_path, pairs_per_prompt=1, progress_every=0
    ) == (2, 2)
    assert label_to_jsonl(
        LengthJudge(), samples, out_path, pairs_per_prompt=1, progress_every=0
    ) == (0, 0)
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert {r["id"] for r in rows} == {"p0", "p1"} and all(
        "prompt" in r and "reason" in r for r in rows
    )


def test_select_prompts_dedups_filters_and_balances() -> None:
    from myllm.posttrain.sample import select_prompts

    rows = []
    for i in range(30):
        rows.append(
            {
                "id": f"en{i}",
                "lang": "en",
                "source": "s",
                "messages": [
                    {"role": "user", "content": f"question {i}"},
                    {"role": "assistant", "content": "a"},
                ],
            }
        )
    for i in range(30):
        rows.append(
            {
                "id": f"ja{i}",
                "lang": "ja",
                "source": "s",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"質問 {i}"},
                    {"role": "assistant", "content": "a"},
                    {"role": "user", "content": "more"},
                ],
            }
        )
    rows.append(
        {
            "id": "dup",
            "lang": "en",
            "source": "s",
            "messages": [{"role": "user", "content": "question  1"}],
        }
    )  # 空白違いの重複
    rows.append(
        {
            "id": "long",
            "lang": "en",
            "source": "s",
            "messages": [{"role": "user", "content": "x" * 2000}],
        }
    )
    rows.append(
        {
            "id": "short",
            "lang": "en",
            "source": "s",
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    rows.append(
        {
            "id": "other",
            "lang": "fr",
            "source": "s",
            "messages": [{"role": "user", "content": "bonjour tout le monde"}],
        }
    )
    out = select_prompts(rows, n=20, seed=0)
    assert len(out) == 20
    langs = {r["lang"] for r in out}
    assert langs == {"en", "ja"}
    assert sum(r["lang"] == "en" for r in out) == 14 and sum(r["lang"] == "ja" for r in out) == 6
    ids = {r["id"] for r in out}
    assert not ({"dup", "long", "short", "other"} & ids)
    # 1 ターン目まで(system は残る、後続の assistant / user は落ちる)
    ja = next(r for r in out if r["lang"] == "ja")
    assert [m["role"] for m in ja["messages"]] == ["system", "user"]
    assert select_prompts(rows, n=20, seed=0) == out  # seed で再現
    assert select_prompts(rows, n=20, seed=1) != out


def test_label_stats_record_position_dependence(tmp_path: Path) -> None:
    """捨てたペアの内訳が記録される(本番でスワップを省略してよいかの判断材料)。"""
    import json as _json

    from myllm.posttrain.label import stats_summary

    row = {
        "id": "p0",
        "messages": [{"role": "user", "content": "q"}],
        "responses": ["a much longer answer", "short", "mid length"],
    }
    rng = np.random.default_rng(0)
    # 長い方を選ぶ Judge(位置に依存しない)→ 全ペアが決着
    stats: Counter = Counter()
    label_prompt(LengthJudge(), row, 3, swap=True, rng=rng, stats=stats)
    s = stats_summary(stats, swap=True)
    assert s["pairs"] == 3 and s["decisive"] == 3 and s["position_dependent"] == 0
    assert s["first_slot_win_rate"] == pytest.approx(0.5)  # 不偏な Judge は必ず 50%

    # 常に先頭を選ぶ Judge → 全ペアが位置依存、勝者も逆転
    stats = Counter()
    label_prompt(PositionBiasedJudge(), row, 3, swap=True, rng=rng, stats=stats)
    s = stats_summary(stats, swap=True)
    assert s["position_dependent"] == 3 and s["reversal"] == 3 and s["decisive"] == 0
    assert s["first_slot_win_rate"] == pytest.approx(1.0)

    # スワップなしでは位置依存を測れないので、その項目は出さない
    stats = Counter()
    label_prompt(LengthJudge(), row, 3, swap=False, rng=rng, stats=stats)
    s = stats_summary(stats, swap=False)
    assert "position_dependent" not in s and s["decisive"] == 3

    # label_to_jsonl が stats を横のファイルに書く
    out = tmp_path / "pref.jsonl"
    label_to_jsonl(LengthJudge(), [row], out, pairs_per_prompt=1, progress_every=0)
    written = _json.loads((tmp_path / "pref.stats.json").read_text(encoding="utf-8"))
    assert written["pairs"] == 1 and written["swap"] is True


def test_resume_skips_prompts_that_yielded_no_pairs(tmp_path: Path) -> None:
    """全ペアが引き分けだったプロンプトも処理済みとして記録される(再判定を防ぐ)。"""

    class AlwaysTie(LengthJudge):
        name = "tie"

        def compare(self, prompt: str, a: str, b: str):
            from myllm.evaluation.judge.base import Preference

            return Preference("tie", 0.0, "same")

    rows = [
        {"id": "p0", "messages": [{"role": "user", "content": "q"}], "responses": ["aaa", "bb"]},
        {"id": "p1", "messages": [{"role": "user", "content": "q"}], "responses": ["cccc", "d"]},
    ]
    out = tmp_path / "pref.jsonl"
    # 常に引き分け → ペアは 0 件。それでも 2 件処理したと記録される
    assert label_to_jsonl(AlwaysTie(), rows, out, pairs_per_prompt=1, progress_every=0) == (2, 0)
    done = (tmp_path / "pref.done.txt").read_text(encoding="utf-8").split()
    assert done == ["p0", "p1"]
    # 2 回目は 1 件も処理しない(旧実装では JSONL が空なので全部やり直していた)
    assert label_to_jsonl(AlwaysTie(), rows, out, pairs_per_prompt=1, progress_every=0) == (0, 0)
