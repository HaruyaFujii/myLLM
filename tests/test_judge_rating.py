"""Phase 7(先行実装):Judge の JSON 解釈・位置スワップ・キャッシュ、Bradley-Terry / Elo。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from myllm.evaluation.judge.base import LLMJudge, Preference, parse_json_object
from myllm.evaluation.judge.cache import CachedBackend
from myllm.evaluation.judge.debias import (
    compare_both_orders,
    compare_debiased,
    flip_winner,
    majority_compare,
)
from myllm.evaluation.rating import Match, bradley_terry, bt_win_probability, elo, win_rate


class ScriptedBackend:
    """テスト用:呼ばれるたびに用意した応答を順に返す。"""

    name = "scripted"

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[str] = []

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        self.calls.append(user)
        return self.responses.pop(0)


class LengthJudge:
    """テスト用:長い方を常に勝ちにする決定的な Judge(位置に依存しない)。"""

    name = "length"

    def compare(self, prompt: str, a: str, b: str) -> Preference:
        if len(a) == len(b):
            return Preference("tie", 0.5, "same length")
        return Preference("a" if len(a) > len(b) else "b", 0.9, "longer")

    def score(self, prompt: str, response: str, rubric: str):
        raise NotImplementedError

    def critique_revise(self, prompt: str, response: str, principles: list[str]) -> str:
        return response


class PositionBiasedJudge(LengthJudge):
    """テスト用:常に先に提示された A を選ぶ(位置バイアスそのもの)。"""

    name = "biased"

    def compare(self, prompt: str, a: str, b: str) -> Preference:
        return Preference("a", 0.9, "first")


def test_parse_json_object_tolerates_fences_and_prose() -> None:
    assert parse_json_object('```json\n{"winner": "A"}\n```') == {"winner": "A"}
    assert parse_json_object('Sure! {"score": 7, "reason": "ok"} hope it helps') == {
        "score": 7,
        "reason": "ok",
    }
    with pytest.raises(ValueError):
        parse_json_object("no json here")


def test_llm_judge_parses_and_retries() -> None:
    backend = ScriptedBackend(
        ["garbage", json.dumps({"winner": "B", "confidence": 0.8, "reason": "more accurate"})]
    )
    judge = LLMJudge(backend, max_retries=1)
    pref = judge.compare("q", "resp a", "resp b")
    assert pref.winner == "b" and pref.confidence == 0.8
    assert len(backend.calls) == 2 and "[Response A]" in backend.calls[0]

    backend = ScriptedBackend([json.dumps({"score": 12, "reason": "x"})])
    assert LLMJudge(backend).score("q", "r", "rubric").value == 10.0  # 範囲に丸める

    backend = ScriptedBackend([json.dumps({"critique": "too vague", "revision": "better answer"})])
    assert LLMJudge(backend).critique_revise("q", "r", ["be specific"]) == "better answer"


def test_debiasing_neutralizes_position_bias() -> None:
    biased = compare_debiased(PositionBiasedJudge(), "q", "short", "a much longer answer")
    assert biased.winner == "tie"  # 位置依存の判定は引き分けに落ちる
    fair = compare_debiased(LengthJudge(), "q", "short", "a much longer answer")
    assert fair.winner == "b"
    assert majority_compare(LengthJudge(), "q", "short", "a much longer answer", n=3).winner == "b"
    assert majority_compare(PositionBiasedJudge(), "q", "x", "y", n=3).winner == "tie"


def test_compare_both_orders_keeps_raw_verdicts() -> None:
    # 位置バイアスそのものの Judge:順序 1 では a(先頭)、順序 2 では b(先頭)が勝つ → 最終は引き分け
    v = compare_both_orders(PositionBiasedJudge(), "q", "x", "y")
    assert (v.first.winner, v.second.winner, v.final.winner) == ("a", "b", "tie")
    assert v.position_dependent
    # 位置に依存しない Judge:どちらの順序でも b(長い方)が勝つ
    v = compare_both_orders(LengthJudge(), "q", "short", "a much longer answer")
    assert (v.first.winner, v.second.winner, v.final.winner) == ("b", "b", "b")
    assert not v.position_dependent
    assert v.final.confidence == pytest.approx(0.9)
    assert flip_winner("a") == "b" and flip_winner("b") == "a" and flip_winner("tie") == "tie"


def test_cached_backend_hits(tmp_path: Path) -> None:
    inner = ScriptedBackend(["first", "second"])
    cached = CachedBackend(inner, tmp_path / "judge_cache.sqlite")
    assert cached.complete("s", "u") == "first"
    assert cached.complete("s", "u") == "first"  # 2 回目はキャッシュ
    assert cached.complete("s", "other") == "second"
    assert (cached.hits, cached.misses, len(cached)) == (1, 2, 2)
    # 再オープンしても残っている
    again = CachedBackend(ScriptedBackend([]), tmp_path / "judge_cache.sqlite")
    assert again.complete("s", "u") == "first"


def test_bradley_terry_recovers_ordering() -> None:
    # strong が mid に 8-2、mid が weak に 8-2、strong が weak に 9-1
    matches = []
    matches += [Match("strong", "mid", "a")] * 8 + [Match("strong", "mid", "b")] * 2
    matches += [Match("mid", "weak", "a")] * 8 + [Match("mid", "weak", "b")] * 2
    matches += [Match("strong", "weak", "a")] * 9 + [Match("strong", "weak", "b")] * 1
    scores = bradley_terry(matches)
    assert scores["strong"] > scores["mid"] > scores["weak"]
    assert abs(sum(scores.values())) < 1e-6  # 平均 0
    p = bt_win_probability(scores, "strong", "mid")
    assert 0.7 < p < 0.9  # 実測 0.8 付近
    assert win_rate(matches, "strong", "mid") == pytest.approx(0.8)
    assert math.isnan(win_rate(matches, "strong", "nobody"))


def test_elo_moves_in_the_right_direction() -> None:
    r = elo([Match("x", "y", "a")] * 5)
    assert r["x"] > 1000 > r["y"]
    assert r["x"] + r["y"] == pytest.approx(2000.0)  # ゼロサム


def test_claude_backend_constructs_without_network(monkeypatch) -> None:
    """SDK の import とクライアント構築だけを確認する(API は呼ばない)。"""
    from myllm.evaluation.judge.claude import DEFAULT_MODEL, ClaudeBackend

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy")
    b = ClaudeBackend()
    assert b.model == DEFAULT_MODEL and b.name == f"claude/{DEFAULT_MODEL}"
    assert ClaudeBackend.credentials_available()
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert not ClaudeBackend.credentials_available()


def test_salvage_truncated_judge_output() -> None:
    """出力上限で JSON が閉じなくても winner だけ拾う(1 万回の判定で必ず起きる)。"""
    from myllm.evaluation.judge.base import JudgeOutputError, salvage_winner

    truncated = (
        '{"winner": "B", "confidence": 0.9, "reason": "Response B is correct. Wait, let\'s re-calc'
    )
    got = salvage_winner(truncated)
    assert got is not None and got["winner"] == "b" and got["confidence"] == 0.9
    assert "切れた" in got["reason"]
    assert salvage_winner('{"score": 5}') is None  # winner が無ければ救出できない
    assert salvage_winner("") is None

    # LLMJudge.compare は解釈に失敗しても救出できれば判定を返す
    backend = ScriptedBackend([truncated, truncated])
    pref = LLMJudge(backend, max_retries=1).compare("q", "a", "b")
    assert pref.winner == "b" and len(backend.calls) == 2  # 再試行してから救出

    # 救出もできなければ JudgeOutputError(呼び出し側が 1 ペアだけ飛ばせる)
    backend = ScriptedBackend(["no json at all", "still nothing"])
    with pytest.raises(JudgeOutputError) as excinfo:
        LLMJudge(backend, max_retries=1).compare("q", "a", "b")
    assert excinfo.value.raw == "still nothing"


def test_labeling_survives_unparseable_judgment(tmp_path: Path) -> None:
    """1 ペアの解釈失敗で全体を止めない(1.5 日の処理が 1 件で落ちないこと)。"""
    from collections import Counter

    import numpy as np

    from myllm.evaluation.judge.base import JudgeOutputError
    from myllm.posttrain.label import label_prompt

    class FlakyJudge(LengthJudge):
        name = "flaky"

        def __init__(self) -> None:
            self.n = 0

        def compare(self, prompt: str, a: str, b: str) -> Preference:
            self.n += 1
            if self.n == 1:
                raise JudgeOutputError("解釈できない", raw="garbage")
            return super().compare(prompt, a, b)

    row = {
        "id": "p0",
        "messages": [{"role": "user", "content": "q"}],
        "responses": ["long answer here", "short", "mid one"],
    }
    stats: Counter = Counter()
    out = label_prompt(FlakyJudge(), row, 3, swap=False, rng=np.random.default_rng(0), stats=stats)
    assert len(out) == 2  # 3 ペア中 1 つが失敗、残り 2 つは通る
    assert stats["unparseable"] == 1 and stats["pairs"] == 3
