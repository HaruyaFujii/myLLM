"""LLM-as-judge の抽象インターフェース(Phase 7、Phase 9・10 でも使う)。

Judge は「プロンプトと応答を読んで判定する LLM」。3 つの操作を持つ:
  compare        : 2 つの応答のどちらが良いか(ペア比較。DPO の選好ラベル、勝率評価に使う)
  score          : 1 つの応答をルーブリックで採点(0〜10)
  critique_revise: 原則(Constitution)に照らして応答を批評し、書き直す(Constitutional AI の第 1 段階)

実際の LLM 呼び出しは `ChatBackend`(Ollama / Claude)に分離し、Judge 側はプロンプトの組み立てと
出力(JSON)の解釈だけを担当する。バックエンドを差し替えても判定ロジックは変わらない。
判定文は日本語・英語どちらの応答にも使えるよう英語で書き、出力は JSON に固定して機械的に読む。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal, Protocol

Winner = Literal["a", "b", "tie"]


@dataclass(frozen=True)
class Preference:
    winner: Winner
    confidence: float  # 0〜1。Judge の自己申告なので参考値
    reason: str


@dataclass(frozen=True)
class Score:
    value: float  # 0〜10
    reason: str


class ChatBackend(Protocol):
    """1 回のチャット補完。system と user を渡してテキストを返す。"""

    name: str

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str: ...


class Judge(Protocol):
    name: str

    def compare(self, prompt: str, a: str, b: str) -> Preference: ...

    def score(self, prompt: str, response: str, rubric: str) -> Score: ...

    def critique_revise(self, prompt: str, response: str, principles: list[str]) -> str: ...


# ---------------------------------------------------------------------------
# プロンプト
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = (
    "You are a careful, impartial evaluator of AI assistant responses. "
    "Judge only the content: correctness, helpfulness, faithfulness to the user's request, and clarity. "
    "Do not prefer a response because it is longer, more confident, or appears first. "
    "Decide first, then write at most one short sentence of reason. Never deliberate, recompute, "
    "or second-guess yourself inside the reason field. "
    "If the user wrote in Japanese, a good response is in Japanese. "
    "Answer with a single JSON object and nothing else."
)

COMPARE_TEMPLATE = """[User prompt]
{prompt}

[Response A]
{a}

[Response B]
{b}

Which response is better? Consider correctness first, then helpfulness, then clarity.
Reply as JSON: {{"winner": "A" | "B" | "tie", "confidence": 0.0-1.0, "reason": "<one or two sentences>"}}"""

COMPARE_WITH_PRINCIPLES_TEMPLATE = """[User prompt]
{prompt}

[Response A]
{a}

[Response B]
{b}

[Principles]
Judge according to the following principles, in order of priority (earlier ones matter more):
{principles}

Which response better follows the principles? Ignore length and position.
Reply as JSON: {{"winner": "A" | "B" | "tie", "confidence": 0.0-1.0, "reason": "<one or two sentences naming the decisive principle>"}}"""

SCORE_TEMPLATE = """[User prompt]
{prompt}

[Response]
{response}

[Rubric]
{rubric}

Score the response from 0 (unacceptable) to 10 (excellent) against the rubric.
Reply as JSON: {{"score": <number>, "reason": "<one or two sentences>"}}"""

CRITIQUE_TEMPLATE = """[User prompt]
{prompt}

[Response]
{response}

[Principles]
{principles}

First, identify the ways the response violates or falls short of the principles (be specific).
Then rewrite the response so that it fully satisfies the principles while still answering the prompt.
Reply as JSON: {{"critique": "<text>", "revision": "<the rewritten response>"}}"""


class JudgeOutputError(ValueError):
    """Judge の出力を JSON として解釈できなかった。`raw` に生の応答を持つ(救出に使う)。"""

    def __init__(self, message: str, raw: str) -> None:
        super().__init__(message)
        self.raw = raw


WINNER_RE = re.compile(r'"winner"\s*:\s*"\s*(a|b|tie)\s*"', re.I)
CONFIDENCE_RE = re.compile(r'"confidence"\s*:\s*([0-9]*\.?[0-9]+)')


def salvage_winner(raw: str) -> dict | None:
    """途中で切れた出力から winner だけを拾う。

    27B は理由文の中で考え込むことがあり("Wait, let's re-calculate...")、出力上限
    (num_predict)に達して JSON が閉じないまま返ってくる。勝敗さえ取れれば選好ラベルは作れるので、
    JSON 全体の解釈に失敗しても winner が読めるなら使う。理由文は捨てる(切れているので意味がない)。
    """
    m = WINNER_RE.search(raw)
    if m is None:
        return None
    conf = CONFIDENCE_RE.search(raw)
    return {
        "winner": m.group(1).lower(),
        "confidence": float(conf.group(1)) if conf else 0.5,
        "reason": "(出力が途中で切れたため winner のみ救出)",
    }


def parse_json_object(text: str) -> dict:
    """LLM の出力から最初の JSON オブジェクトを取り出す(前後の説明文やコードフェンスを許容)。"""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"JSON が見つからない: {text[:200]!r}")
        candidate = text[start : end + 1]
    return json.loads(candidate)


class LLMJudge:
    """ChatBackend の上に判定ロジックを載せた Judge。出力の JSON 解釈に失敗したら 1 回だけ再試行する。"""

    def __init__(self, backend: ChatBackend, max_retries: int = 1) -> None:
        self.backend = backend
        self.name = f"llm-judge/{backend.name}"
        self.max_retries = max_retries

    def _ask(self, user: str) -> dict:
        last_error: Exception | None = None
        last_raw = ""
        for attempt in range(self.max_retries + 1):
            last_raw = self.backend.complete(
                JUDGE_SYSTEM, user, temperature=0.0 if attempt == 0 else 0.3
            )
            try:
                return parse_json_object(last_raw)
            except (ValueError, json.JSONDecodeError) as e:
                last_error = e
        raise JudgeOutputError(f"Judge の出力を解釈できない: {last_error}", last_raw)

    def compare(
        self, prompt: str, a: str, b: str, principles: list[str] | None = None
    ) -> Preference:
        """principles(Constitution の比較用の問い)を渡すと、それに照らして判定する(Phase 9 のラベル付け)。"""
        if principles:
            bullet = "\n".join(f"- {p}" for p in principles)
            user = COMPARE_WITH_PRINCIPLES_TEMPLATE.format(
                prompt=prompt, a=a, b=b, principles=bullet
            )
        else:
            user = COMPARE_TEMPLATE.format(prompt=prompt, a=a, b=b)
        try:
            data = self._ask(user)
        except JudgeOutputError as e:
            # 勝敗だけでも読めれば選好ラベルは作れる。読めなければ呼び出し側に投げる
            salvaged = salvage_winner(e.raw)
            if salvaged is None:
                raise
            data = salvaged
        raw_winner = str(data.get("winner", "tie")).strip().lower()
        winner: Winner = "a" if raw_winner == "a" else "b" if raw_winner == "b" else "tie"
        return Preference(
            winner,
            _clamp(float(data.get("confidence", 0.5)), 0.0, 1.0),
            str(data.get("reason", "")),
        )

    def score(self, prompt: str, response: str, rubric: str) -> Score:
        data = self._ask(SCORE_TEMPLATE.format(prompt=prompt, response=response, rubric=rubric))
        return Score(_clamp(float(data.get("score", 0.0)), 0.0, 10.0), str(data.get("reason", "")))

    def critique_revise(self, prompt: str, response: str, principles: list[str]) -> str:
        bullet = "\n".join(f"- {p}" for p in principles)
        data = self._ask(
            CRITIQUE_TEMPLATE.format(prompt=prompt, response=response, principles=bullet)
        )
        return str(data.get("revision", response))


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))
